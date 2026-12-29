"""Phase 5: autotuner. Tuned against default kernels on balanced and skewed experts, the cost of tuning, and what a
choice made for one distribution loses on another."""


from bench.common import Rows, correct, counts_for
from bmoe import tune


R = Rows()
tune.PATH = R.path.with_name("tune_cache.json")
SHAPES = [(64, 2048, 2048), (32, 4096, 4096), (64, 2048, 1024)]


def gemm(p, E, N, K, S):
    """Tune per distribution, then time every winner on every distribution."""
    loads = {s: counts_for(S, E, s) for s in (0.0, 0.8, 1.2)}
    res = {s: tune.tune(p, c, N, K) for s, c in loads.items()}
    row = {}
    for s, c in loads.items():
        m = tune.gemm_timer(p, c, N, K)
        t = {o: m(dict(res[o]["config"], cluster=tuple(res[o]["config"]["cluster"])), 30) for o in loads}
        row[str(s)] = dict(res[s], biggest=max(c), balanced_choice_loss=round(t[0.0] / t[s] - 1, 4))
    correct(res[1.2]["config"]["kernel"], loads[1.2] if S <= 8192 else counts_for(8192, E, 1.2), N, K,
            **{k: v for k, v in res[1.2]["config"].items() if k != "kernel"})
    return row


for p in ("fp4", "bf16"):
    for E, N, K in SHAPES:
        for S in (512, 4096, 16384, 65536):
            R.run(dict(p=p, E=E, N=N, K=K, S=S), lambda: gemm(p, E, N, K, S))
print("failed rows:", R.failed)
