"""Phase 4, step 2: which kernel suits experts with few tokens? Correctness first, then speed."""

import torch

import bmoe
from bench.common import Rows, correct, setup, timed

R = Rows()
CASES = [("odd", [1, 130, 7, 300], 512, 1024), ("empty", [0, 64, 0, 33, 0], 1000, 2048), ("tiny", [1] * 32, 2048, 2048),
         ("edges", [63, 64, 65, 127, 128, 129, 255, 257], 768, 768), ("wide", [513, 100], 4096, 7168)]


def bandwidth():
    """Read-only HBM bandwidth from a reduction, for the lower bound on weight loading."""
    x = torch.ones(1 << 30, device="cuda")
    r = timed(lambda: x.sum(), warmup=2, iters=10)
    return dict(r, gb_s=round((4 << 30) / r["ms"] / 1e6))


def speed(kernel, rows, E, N, K):
    *_, gr, qa, qw, out = setup(kernel, [rows] * E, N, K)
    ws, fp4 = bmoe.Workspace(), kernel.startswith("fp4")
    al = (1.0 / qa.gscale / qw.gscale) if fp4 else torch.ones(E, device="cuda")
    r = timed(lambda: bmoe.grouped_gemm(kernel, qa, qw, gr, N, K, out=out, ws=ws, alpha=al, reuse=True), iters=40)
    r["tflops"] = round(2.0 * rows * E * N * K / r["ms"] / 1e9, 1)
    r["weight_gb"] = round(E * N * K * (0.5625 if fp4 else 2) / 1e9, 4)
    return r


R.run(dict(step="stages"), lambda: dict(stages=bmoe._C.stages()))
R.run(dict(step="bandwidth"), bandwidth)
for k in bmoe.kernels():
    for name, counts, N, K in CASES:
        R.run(dict(step="correct", kernel=k, case=name), lambda: correct(k, counts, N, K))
for E, N, K in [(64, 2048, 2048), (32, 4096, 4096)]:
    for rows in (1, 8, 32, 64, 128, 256, 512):
        for k in bmoe.kernels():
            R.run(dict(step="speed", kernel=k, rows=rows, E=E, N=N, K=K), lambda: speed(k, rows, E, N, K))
print("failed rows:", R.failed)
