# blackwell-moe-engine

A complete mixture-of-experts feed-forward block for NVIDIA Blackwell (B200 and B300), in native NVFP4 and BF16, with a
PyTorch API. All experts run in one launch per GEMM, and token counts never visit the host.

![Block time](docs/block.png)

Measured on one B300 (details, all rows and caveats in [docs/RESULTS.md](docs/RESULTS.md)):

- **NVFP4 against BF16**, both from this library: median 1.9x over 36 block workloads as CUDA graphs (1.7x called eagerly), up to 2.8x,
  no gain for a single token.
- **Against FlashInfer 0.7.8**, the kernels vLLM uses: FlashInfer is faster in NVFP4. This block runs at 0.54x to 0.84x the speed
  of its best backend (median 0.76x). In BF16 they are close (median 0.95x).
- **Against cuDNN 9.24**, grouped GEMM only: NVFP4 is level on small batches (0.98x to 1.00x) and 1.09x to 1.16x at 65,536 token rows.
  BF16 is mostly behind (0.79x to 1.02x).
- **Qwen3-30B-A3B** with these blocks: perplexity 8.46 in BF16 and 8.64 in NVFP4, MMLU 77.8% and 77.0%. The whole model gets 2% to
  10% faster, since most of its time is outside the MoE blocks.
- **Two B300s** sharing the experts: median 1.18x in NVFP4 and 1.41x in BF16.

If you want the fastest NVFP4 MoE block today, use FlashInfer. This repo is a compact, readable one, with every measurement included.

## Use

```python
from bmoe.moe import MoEEngine

moe = MoEEngine(w_up, w_down)        # BF16 [E, 2I, H] (gate rows, then up rows) and [E, H, I]; quantized once
y = moe(x, expert_ids, weights)      # BF16 [T, H], int [T, k], float [T, k] -> BF16 [T, H]
moe.tune(x, expert_ids, weights)     # optional: measure the kernels for this batch size and cache the choice
```

It works inside `torch.cuda.graph` after one eager call at that size. H and I must be multiples of 64. Expert ids
outside the valid range are clamped on the GPU, because raising there is not possible.

Expert parallelism: give each GPU its own experts' weights and sum over a `torch.distributed` group.

```python
moe = MoEEngine(w_up[lo:hi], w_down[lo:hi], first=lo, group=group, experts=E)   # same x, ids and weights on every GPU
```

## What makes it fast

- Each token is quantized once and written to every expert it goes to, with its own scale, in one kernel.
- SwiGLU and requantization are one kernel, with one pass over the data.
- Per-expert GEMM arguments are written by the GPU early, and kernels overlap their setup with the previous one.
- Output goes out in 32-byte stores or through TMA, whichever the tuner measures as faster.

## Build and test

```bash
scripts/build.sh          # compile for B200 and B300 in Docker on a build machine
scripts/test_box.sh       # quantizer, routing and block logic on an older GPU
scripts/stage.sh suite    # every test on a B300 through Modal, with a hard spending cap (add "200 B200" for a B200)
scripts/stage.sh sanitize # Compute Sanitizer on the B300 kernels
python3 scripts/report.py # rebuild docs/RESULTS.md from results/*.jsonl
```

- `csrc/gemm_kernel.cuh`: CUTLASS grouped GEMM instances; `csrc/quantize.cu`: NVFP4 row kernels; `csrc/routing.cu`: sort
- `bmoe/moe.py`: the block; `bmoe/tune.py`: the autotuner; `bmoe/ref.py`: independent PyTorch reference
- `docs/RESUME.md`: status, design log, how to continue
