"""Where a small NVFP4 batch loses time when the L2 cache is cold: each launch alone, and cuDNN measured the same way."""

import statistics

import torch

import bmoe
from bench.common import Rows, counts_for
from bench.vs_cudnn import build

R = Rows()
flush = torch.empty(64 << 20, device="cuda")  # 256 MB
one = torch.zeros(1, device="cuda")

def med(fn, before=None, cold=True, n=25):
    t = []
    for i in range(n + 4):
        if before:
            before()
        if cold:
            flush.zero_()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        t.append(s.elapsed_time(e) * 1e3)
    return round(statistics.median(t[4:]), 1)

def case(E, N, K, S):
    counts = counts_for(S, E, 0.0)
    a = torch.randn(S, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(E, N, K, device="cuda", dtype=torch.bfloat16)
    gr = bmoe.Groups(torch.tensor(counts, device="cuda"))
    a, w = bmoe.quantize_tokens(a, gr), bmoe.quantize_weights(w)
    alpha, out = 1 / a.gscale / w.gscale, torch.empty(1, S, N, device="cuda", dtype=torch.bfloat16)
    row = {}

    def step(name, *args, **kw):
        try:
            row[name] = med(*args, **kw)
        except Exception as e:
            raise RuntimeError(f"step {name}: {str(e)[:80]}")

    step("tiny warm", lambda: one.add_(1), cold=False)
    step("tiny cold", lambda: one.add_(1))
    for k in [k for k in bmoe.kernels() if "1sm" in k and k[:3] == "fp4"]:
        ws = bmoe.Workspace()

        def go(reuse=True, **kw):
            bmoe.grouped_gemm(k, a, w, gr, N, K, out=out[0], ws=ws, alpha=alpha, raster_n=False, reuse=reuse, **kw)

        step(k + " warm", go, cold=False)
        step(k + " cold", go)
        step(k + " args cold", lambda: go(part=1))
        step(k + " mult cold", lambda: go(part=2), lambda: go(part=1))
    ca, cw = (a.q(a.sf, K // 16)), (w.q(w.sf, K // 16))
    h, g, vp = build("fp4", ca, cw, gr.offsets[:-1].reshape(E, 1, 1).contiguous(), out, E, N, K, S)
    n = g.get_execution_plan_count()
    ws = torch.empty(max(max(g.get_workspace_size_plan_at_index(i) for i in range(n)), 1), dtype=torch.uint8, device="cuda")
    run = lambda i: g.execute_plan_at_index(vp, ws, i, handle=h)  # noqa: E731
    for i in range(n):
        step(f"cudnn {i} {g.get_plan_name_at_index(i)} cold", lambda: run(i), n=10)
    i = min(range(n), key=lambda i: next(v for x, v in row.items() if x.startswith(f"cudnn {i} ")))
    step("cudnn warm", lambda: run(i), cold=False)
    step("cudnn cold", lambda: run(i))
    step("cudnn twice cold", lambda: (run(i), run(i)))
    return row


for E, N, K, S in ((64, 2048, 1024, 512), (64, 2048, 1024, 4096), (64, 2048, 2048, 512), (32, 4096, 4096, 512), (64, 2048, 128, 512),
                   (128, 1536, 2048, 1024), (128, 2048, 768, 1024)):  # cuDNN 9.24 crashes with one row per expert, so not S = E
    R.run(dict(E=E, N=N, K=K, S=S), lambda: case(E, N, K, S))
print("failed rows:", R.failed)
