# blackwell-moe-engine

A complete mixture-of-experts feed-forward block for NVIDIA Blackwell (B200 and B300), in native NVFP4 and BF16, with a
PyTorch API. All experts run in one launch per GEMM, and token counts never visit the host.

![Block time](docs/block.png)

Measured on one B300 (details, all rows and caveats in [docs/RESULTS.md](docs/RESULTS.md)):

- **NVFP4 against BF16**, both from this library: median 2.1x over 36 block workloads as CUDA graphs.
- **Against FlashInfer 0.7.8** in NVFP4: about level with its best backend from 2,048 tokens up (0.94x to 1.07x the speed), behind below that
  (0.80x to 0.97x). In BF16 the median is 0.96x.
- **Inside vLLM 0.36**, serving Qwen3-30B-A3B-NVFP4: prefill is 1.3x to 1.5x faster than with vLLM's own kernels, decode is slower
  (0.72x to 0.84x). Same perplexity.
- **Expert parallelism**, each GPU with its own tokens: 1.1x to 2.1x on four B300s, 1.4x to 2.7x on eight.
- **Against cuDNN 9.24**, grouped GEMM only: NVFP4 is level on small batches (0.98x to 1.00x) and 1.09x to 1.16x at 65,536 token rows.
  BF16 is mostly behind (0.79x to 1.02x).
- **Qwen3-30B-A3B** with these blocks: perplexity 8.46 in BF16 and 8.64 in NVFP4, MMLU 77.8% and 77.1%. NVIDIA's
  calibrated weights do no better than plain rounding (8.62, 76.9%).

For decoding, which means small batches, FlashInfer is still the faster choice. The B200 build passed its tests before the fused output
stages were added and has not been tested on a B200 since.

## Use

```python
from bmoe.moe import MoEEngine

moe = MoEEngine(w_up, w_down)        # BF16 [E, 2I, H] (gate rows, then up rows) and [E, H, I]; quantized once
y = moe(x, expert_ids, weights)      # BF16 [T, H], int [T, k], float [T, k] -> BF16 [T, H]
moe.tune(x, expert_ids, weights)     # optional: measure the kernels for this batch size and cache the choice
```

It works inside `torch.cuda.graph` after one eager call at that size. H and I must be multiples of 64. Expert ids
outside the valid range are clamped on the GPU, because raising there is not possible.

Expert parallelism: every GPU holds a share of the experts and passes in its own tokens, the same number everywhere.

```python
from bmoe.parallel import ExpertParallel, share_of

lo, hi = share_of(rank, world_size, E)
moe = ExpertParallel(w_up[lo:hi], w_down[lo:hi], E, max_tokens=T, topk=k)   # needs torch.distributed and GPUs that reach each other's memory
```

vLLM 0.36 with a ModelOpt NVFP4 checkpoint: install this package next to vLLM and set `BMOE_VLLM=1`.

## What makes it fast

- Each token is quantized once and written to every expert it goes to, with its own scale, in one kernel.
- SwiGLU, requantization and the final sum over experts run inside the multiplies, on output tiles still in shared memory. (The sum uses
  atomics, so the last bits of `y` can change from run to run. `MoEEngine(..., total=False)` turns that off.)
- Between GPUs, kernels store tokens and sums straight into each other's memory and signal through flags there.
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

- `csrc/gemm_kernel.cuh`: CUTLASS grouped GEMM instances; `csrc/epilogues.cuh`: fused output stages; `csrc/quantize.cu`: NVFP4 row kernels; `csrc/routing.cu`: sort;
  `csrc/exchange.cu`: stores between GPUs
- `bmoe/moe.py`: the block; `bmoe/parallel.py`: expert parallelism; `bmoe/vllm_plugin.py`: vLLM; `bmoe/tune.py`: the autotuner; `bmoe/ref.py`: independent PyTorch reference
- `docs/RESUME.md`: status, design log, how to continue
