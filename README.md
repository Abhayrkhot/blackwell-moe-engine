# blackwell-moe-engine

Grouped GEMM for mixture-of-experts layers on NVIDIA Blackwell Ultra (B300, SM103), in native NVFP4 and BF16,
with a PyTorch API. All experts run in one launch, and token counts stay on the GPU.

**Status: in development.** No B300 performance results are published yet. See [docs/RESUME.md](docs/RESUME.md).

- `csrc/gemm_kernel.cuh`: CUTLASS 3.x grouped GEMM instances with GPU-written expert arguments
- `csrc/quantize.cu`: NVFP4 quantizer (E2M1 values, E4M3 scale per 16 values) that writes the SM103 scale layout
- `csrc/routing.cu`: stable counting sort by expert, weighted recombination
- `bmoe/moe.py`: the full block (route, up/gate, SwiGLU, down, combine)
- `modal_runner/`: resumable B300 runs with a hard spending cap
