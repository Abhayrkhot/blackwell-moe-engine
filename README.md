# blackwell-moe-engine

A complete mixture-of-experts feed-forward block for NVIDIA Blackwell Ultra (B300), in native NVFP4 and BF16, with a
PyTorch API. All experts run in one launch per GEMM, and token counts never visit the host.

![Block time](docs/block.png)

Measured on one B300 (details, all rows and caveats in [docs/RESULTS.md](docs/RESULTS.md)):

- NVFP4 block against this library's own tuned BF16 block: median 1.9x over 36 workloads, up to 2.75x, no gain for a
  single token.
- NVFP4 grouped GEMM against cuDNN 9.24: level to 1.13x faster at 65,536 token rows; slower on small batches with a cold cache
  (0.69x at worst). BF16 is mostly behind cuDNN (0.79x to 1.01x).
- Accuracy was checked on random data only (0.23 relative error for the NVFP4 block). No real model was evaluated.

## Use

```python
from bmoe.moe import MoEEngine

moe = MoEEngine(w_up, w_down)        # BF16 [E, 2I, H] (gate rows, then up rows) and [E, H, I]; quantized once
y = moe(x, expert_ids, weights)      # BF16 [T, H], int [T, k], float [T, k] -> BF16 [T, H]
moe.tune(x, expert_ids, weights)     # optional: measure the kernels for this batch size and cache the choice
```

It works inside `torch.cuda.graph` after one eager call at that size. H and I must be multiples of 64. Expert ids
outside the valid range are clamped on the GPU, because raising there is not possible.

## What makes it fast

- Each token is quantized once and written to every expert it goes to, with its own scale, in one kernel.
- SwiGLU and requantization are one kernel, with one pass over the data.
- Per-expert GEMM arguments are written by the GPU early, and kernels overlap their setup with the previous one.
- Output goes out in 32-byte stores or through TMA, whichever the tuner measures as faster.

## Build and test

```bash
scripts/build.sh          # compile for sm_103a in Docker on a build machine
scripts/test_box.sh       # quantizer, routing and block logic on an older GPU
scripts/stage.sh suite    # every test on a B300 through Modal, with a hard spending cap
python3 scripts/report.py # rebuild docs/RESULTS.md from results/*.jsonl
```

- `csrc/gemm_kernel.cuh`: CUTLASS grouped GEMM instances; `csrc/quantize.cu`: NVFP4 row kernels; `csrc/routing.cu`: sort
- `bmoe/moe.py`: the block; `bmoe/tune.py`: the autotuner; `bmoe/ref.py`: independent PyTorch reference
- `docs/RESUME.md`: status, design log, how to continue
