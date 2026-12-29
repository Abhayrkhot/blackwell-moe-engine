"""Phase 5: SM cluster shapes. SMs of a cluster share one read of their tokens (n) or weights (m) by multicast."""

from bench.common import Rows, correct, counts_for
from bmoe import tune

R = Rows()
SHAPES = [(64, 2048, 2048), (32, 4096, 4096), (64, 2048, 1024)]
KERNELS = ["fp4_1sm_n256", "fp4_2sm_n256", "fp4_tma2sm_n256", "bf16_tma2sm_n256", "bf16_swap2sm_n64"]
CLUSTERS = [(1, 1), (2, 1), (4, 1), (2, 2), (2, 4)]


def sweep(k, E, N, K, S, skew):
    m = tune.gemm_timer(k.split("_")[0], counts_for(S, E, skew), N, K)
    return {f"{a}x{b}": round(m(dict(kernel=k, cluster=(a, b)), 15) * 1e3, 1) for a, b in CLUSTERS
            if a > 1 or "2sm" not in k}


for k in KERNELS:
    for c in ((2, 2), (4, 2), (2, 4), (4, 4)):
        R.run(dict(check=k, cluster=c), lambda: correct(k, [0, 1, 700, 3, 256, 1500, 129], 2048, 1024, cluster=c))
for E, N, K in SHAPES:
    for S in (4096, 65536):
        for skew in (0.0, 1.2):
            for k in KERNELS:
                R.run(dict(k=k, E=E, N=N, K=K, S=S, skew=skew), lambda: sweep(k, E, N, K, S, skew))
print("failed rows:", R.failed)
