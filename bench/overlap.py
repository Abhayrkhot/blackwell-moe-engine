"""Phase 4 and 6: overlapped launches and CUDA graph replay of the whole block; splitting experts by size."""

import torch

import bmoe
from bench.common import Rows, counts_for, setup, timed
from bmoe.moe import MoEEngine, moe_loop

R = Rows()
SHAPES = [(64, 8, 2048, 1024), (32, 4, 4096, 2048)]


def inputs(T, E, topk, H, seed):
    g = torch.Generator("cuda").manual_seed(seed)
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, generator=g)
    ids = torch.rand(T, E, device="cuda", generator=g).topk(topk, 1).indices.int()
    return x, ids, torch.softmax(torch.randn(T, topk, device="cuda", generator=g), 1)


def block(kernel, mode, T, E, topk, H, I):
    torch.manual_seed(0)
    up = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) / H**0.5
    dn = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) / I**0.5
    args = inputs(T, E, topk, H, 1)
    eng = MoEEngine(up, dn, kernel, overlap=mode != "fused")
    plain = MoEEngine(up, dn, kernel, overlap=False)
    fn = lambda: eng(*args)  # noqa: E731
    fn()
    if mode == "graph":
        graph, box = torch.cuda.CUDAGraph(), {}
        with torch.cuda.graph(graph):
            box["y"] = eng(*args)

        def fn():
            graph.replay()
            return box["y"]
    # new tokens and new routing in the same buffers: a replay must follow the data, and must equal the plain path
    for seed in range(2, 8):
        for a, b in zip(args, inputs(T, E, topk, H, seed)):
            a.copy_(b)
        if not torch.equal(fn(), plain(*args)):
            raise AssertionError(f"differs from the plain path, seed {seed}")
    want = moe_loop(*args, up, dn).float()
    err = ((fn().float() - want).norm() / want.norm()).item()
    assert err < (0.3 if kernel.startswith("fp4") else 0.02), err
    return dict(timed(fn, warmup=10, iters=60), err=err)


def split(T, E, N, K, skew, cut):
    """cut=None: one launch per kernel. Otherwise small experts on 1-SM tiles, large ones on 2-SM tiles."""
    counts = counts_for(T, E, skew)
    *_, gr, qa, qw, out = setup("fp4", counts, N, K)
    al, w = 1.0 / qa.gscale / qw.gscale, (bmoe.Workspace(), bmoe.Workspace())

    def one(k, ws, **kw):
        bmoe.grouped_gemm(k, qa, qw, gr, N, K, out=out, ws=ws, alpha=al, reuse=True, **kw)

    def both():
        one("fp4_1sm_n256", w[0], rows=(0, cut))
        one("fp4_2sm_n256", w[1], rows=(cut, 1 << 30))

    if cut:
        both()
        got = out.clone()
        one("fp4_1sm_n256", bmoe.Workspace())
        assert torch.equal(got, out), "split differs from a single launch"
        return dict(timed(both), biggest=max(counts), smallest=min(counts))
    a, b = (timed(lambda: one(k, bw)) for k, bw in zip(("fp4_1sm_n256", "fp4_2sm_n256"), w))
    return dict(ms_1sm=a["ms"], ms_2sm=b["ms"], biggest=max(counts), smallest=min(counts))


for E, topk, H, I in SHAPES:
    for T in (8, 64, 512, 2048, 8192):
        for k in ("bf16_1sm_n256", "bf16_2sm_n256", "fp4_1sm_n256", "fp4_2sm_n256"):
            for mode in ("fused", "overlap", "graph"):
                R.run(dict(step="block", kernel=k, mode=mode, T=T, E=E, topk=topk, H=H, I=I),
                      lambda: block(k, mode, T, E, topk, H, I))
for E, N, K in [(64, 2048, 2048), (128, 2048, 2048)]:
    for T in (4096, 16384, 65536):
        for skew in (0.0, 0.8, 1.2):
            for cut in (None, 129, 257):
                R.run(dict(step="split", T=T, E=E, N=N, K=K, skew=skew, cut=cut), lambda: split(T, E, N, K, skew, cut))
print("failed rows:", R.failed)
