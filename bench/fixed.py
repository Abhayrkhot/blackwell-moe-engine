"""Phase 4: where does the fixed cost of a grouped GEMM go?"""

import torch

import bmoe
from bench.common import Rows, correct, setup, timed

R = Rows()
KS = ["fp4_1sm_n256", "fp4_1sm_n128", "fp4_2sm_n256", "bf16_1sm_n256"]


def run(kernel, E, rows, N, K, mode):
    *_, gr, qa, qw, out = setup(kernel, [rows] * E if rows else [0] * (E - 1) + [1], N, K)
    ws, al = bmoe.Workspace(), torch.ones(E, device="cuda")

    def go(**kw):
        bmoe.grouped_gemm(kernel, qa, qw, gr, N, K, out=out, ws=ws, alpha=al, reuse=True, **kw)

    go()
    f = dict(all=lambda: go(), prepare=lambda: go(part=1), multiply=lambda: go(part=2), pdl=lambda: go(pdl=True))[mode]
    return timed(f, iters=60)


R.run(dict(step="events"), lambda: timed(lambda: None, iters=60))
for k in KS:
    for name, c, N, K in [("odd", [1, 130, 7, 300], 512, 1024), ("tiny", [1] * 32, 2048, 2048)]:
        R.run(dict(step="correct_pdl", kernel=k, case=name), lambda: correct(k, c, N, K, pdl=True))
    for mode in ("all", "prepare", "multiply", "pdl"):
        for E, rows, N, K in [(1, 1, 256, 768), (64, 0, 256, 768), (64, 8, 256, 768), (8, 8, 2048, 2048),
                              (16, 8, 2048, 2048), (32, 8, 2048, 2048), (64, 8, 2048, 2048), (128, 8, 2048, 2048)]:
            R.run(dict(step="time", kernel=k, mode=mode, E=E, rows=rows, N=N, K=K), lambda: run(k, E, rows, N, K, mode))
print("failed rows:", R.failed)
