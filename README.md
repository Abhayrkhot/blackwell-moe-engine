# blackwell-moe-engine

Grouped GEMM for mixture-of-experts layers on NVIDIA Blackwell Ultra (B300, SM103), in native NVFP4 and BF16,
with a PyTorch API. All experts run in one launch, and token counts stay on the GPU.

**Status: in development.** See [docs/RESUME.md](docs/RESUME.md).

First B300 measurements (one run, median of 30, L2 flushed, GEMM only, `results/smoke.jsonl`):

| Token rows | Experts | N x K | Best BF16 | Best NVFP4 | Speedup |
|---:|---:|---|---:|---:|---:|
| 4096 | 8 | 4096 x 4096 | 0.132 ms | 0.052 ms | 2.5x |
| 4096 | 64 | 2048 x 2048 | 0.130 ms | 0.052 ms | 2.5x |
| 512 | 64 | 2048 x 2048 | 0.116 ms | 0.050 ms | 2.3x |
| 128 | 128 | 2048 x 2048 | 0.198 ms | 0.077 ms | 2.6x |

These are stock CUTLASS kernels under this library's API, so they are the baseline and not an optimization result.
The complete NVFP4 block is not yet faster than BF16, because launch overhead dominates it.

- `csrc/gemm_kernel.cuh`: CUTLASS 3.x grouped GEMM instances with GPU-written expert arguments
- `csrc/quantize.cu`: NVFP4 quantizer (E2M1 values, E4M3 scale per 16 values) that writes the SM103 scale layout
- `csrc/routing.cu`: stable counting sort by expert, weighted recombination
- `bmoe/moe.py`: the full block (route, up/gate, SwiGLU, down, combine)
- `modal_runner/`: resumable B300 runs with a hard spending cap
