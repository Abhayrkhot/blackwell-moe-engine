"""Where a grouped GEMM's time goes: sweep K with the output size fixed. The K -> 0 limit is the cost of the output."""

import torch

import bmoe
from bench.common import Rows, correct, counts_for, timed
from bench.vs_cudnn import build, public_layout
from bmoe import tune

R = Rows()
E, N = 64, 2048


def memory():
    """us to write, read and copy the 268 MB output buffer, for scale."""
    x = torch.empty(65536 * 2048, device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    return dict(write=timed(lambda: x.zero_())["ms"] * 1e3, copy=timed(lambda: y.copy_(x))["ms"] * 1e3)


def ours(p, S, K):
    m = tune.gemm_timer(p, counts_for(S, E, 0.0), N, K)
    ks = [k for k in bmoe.kernels() if k.startswith(p)]
    return {k: round(min(m(dict(kernel=k, cluster=c), 15) for c in ((1, 1), (2, 2))) * 1e3, 1) for k in ks}


def cudnn_(p, S, K):
    gr = bmoe.Groups(torch.tensor(counts_for(S, E, 0.0), device="cuda"))
    a = torch.randn(S, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(E, N, K, device="cuda", dtype=torch.bfloat16)
    if p == "fp4":
        a, w = bmoe.quantize_tokens(a, gr), bmoe.quantize_weights(w)
        a, w = (a.q, public_layout(a.sf, K // 16)), (w.q, public_layout(w.sf, K // 16))
    out = torch.empty(1, S, N, device="cuda", dtype=torch.bfloat16)
    h, g, vp = build(p, a, w, gr.offsets[:-1].reshape(E, 1, 1).contiguous(), out, E, N, K, S)
    n = g.get_execution_plan_count()
    ws = torch.empty(max(max(g.get_workspace_size_plan_at_index(i) for i in range(n)), 1), dtype=torch.uint8,
                     device="cuda")
    t = {}
    for i in range(n):
        ev = []
        for _ in range(17):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            g.execute_plan_at_index(vp, ws, i, handle=h)
            e.record()
            ev.append((s, e))
        ev[-1][1].synchronize()
        t[g.get_plan_name_at_index(i)] = round(sorted(s.elapsed_time(e) for s, e in ev[2:])[7] * 1e3, 1)
    return t


R.run(dict(what="memory"), memory)
for k in bmoe.kernels():
    if "tma" in k:
        for load in ([0, 1, 700, 3, 256, 1500, 129], [1] * 9, [0, 0, 5000, 2]):
            R.run(dict(check=k, load=load), lambda: correct(k, load, 2048, 1024))
for p in ("fp4", "bf16"):
    for S in (4096, 65536):
        for K in (128, 256, 512, 1024, 2048, 4096):
            R.run(dict(who="ours", p=p, S=S, K=K), lambda: ours(p, S, K))
            if not any('"cudnn"' in k and f'"p": "{p}", "S": {S}, "K": {K}}}' in k for k in R.done):  # not our build
                R.run(dict(who="cudnn", p=p, S=S, K=K), lambda: cudnn_(p, S, K))
print("failed rows:", R.failed)
