"""Phase 4 and 6: overlapped launches and CUDA graph replay of the whole block."""

import torch

from bench.common import Rows, timed
from bench.shapes import SHAPES, inputs, weights
from bmoe.moe import MoEEngine, moe_loop

R = Rows()


def block(kernel, mode, T, E, topk, H, I):
    up, dn = weights(E, H, I)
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
    assert err < (0.3 if kernel == "auto" else 0.02), err
    return dict(timed(fn, warmup=10, iters=60), err=err)


for E, topk, H, I in SHAPES:
    for T in (8, 64, 512, 2048, 8192):
        for k in ("auto-bf16", "auto"):
            for mode in ("fused", "overlap", "graph"):
                R.run(dict(step="block", kernel=k, mode=mode, T=T, E=E, topk=topk, H=H, I=I),
                      lambda: block(k, mode, T, E, topk, H, I))
print("failed rows:", R.failed)
