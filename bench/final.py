"""Phase 7: the complete MoE block on 36 workloads. NVFP4 against BF16, both tuned, and a per-expert PyTorch loop."""

import torch

from bench.common import Rows, timed
from bmoe import tune
from bmoe.moe import MoEEngine, moe_loop

SHAPES = [(64, 8, 2048, 1024), (32, 4, 4096, 2048), (128, 4, 2880, 2880)]  # experts, top-k, hidden, intermediate
have = [None, None]


def weights(shape):
    if have[0] != shape:
        have[:] = [None, None]
        torch.cuda.empty_cache()
        E, _, H, I = shape
        torch.manual_seed(0)
        have[:] = shape, (torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) / H**0.5,
                          torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) / I**0.5)
    return have[1]


def batch(shape, T, skew):
    """Random routing. Skewed: expert popularity falls off like 1 / rank, in random order."""
    E, k, H, _ = shape
    g = torch.Generator("cuda").manual_seed(1)
    score = -torch.log(-torch.log(torch.rand(T, E, device="cuda", generator=g).clamp(1e-9, 1 - 1e-7)))
    if skew:
        score -= torch.log(torch.randperm(E, device="cuda", generator=g) + 1.0)
    return (torch.randn(T, H, device="cuda", dtype=torch.bfloat16, generator=g), score.topk(k, 1).indices.int(),
            torch.softmax(torch.randn(T, k, device="cuda", generator=g), 1))


def workload(shape, T, skew):
    w, b = weights(shape), batch(shape, T, skew)
    want = moe_loop(*b, *w).float()
    n = b[1].flatten().bincount(minlength=shape[0])
    row = dict(biggest=int(n.max()), empty=int((n == 0).sum()), loop=timed(lambda: moe_loop(*b, *w), 1, 5)["ms"])
    for name in ("auto-bf16", "auto"):
        p = "bf16" if "bf16" in name else "fp4"
        eng = MoEEngine(*w, name)
        eng(*b)
        up, down = eng.tune(*b)
        y = eng(*b)
        err = ((y.float() - want).norm() / want.norm()).item()
        assert err < (0.02 if p == "bf16" else 0.3), err
        t = timed(lambda: eng(*b), 10, 40)
        g, keep = torch.cuda.CUDAGraph(), []
        with torch.cuda.graph(g):
            keep.append(eng(*b))
        tg = timed(g.replay, 10, 40)
        assert torch.equal(keep[0], y), "graph replay differs"
        row[p] = dict(ms=t["ms"], p95=t["p95_ms"], host=t["host_ms"], graph_ms=tg["ms"], graph_p95=tg["p95_ms"],
                      graph_host=tg["host_ms"], err=round(err, 5), up=up["config"], down=down["config"])
    return row


if __name__ == "__main__":
    R = Rows()
    tune.PATH = R.path.with_name("final_tune_cache.json")
    for rep in range(2):
        for shape in SHAPES:
            for T in (1, 8, 64, 512, 2048, 8192):
                for skew in (False, True):
                    R.run(dict(zip(("E", "topk", "H", "I"), shape), T=T, skew=skew, rep=rep), lambda: workload(shape, T, skew))
    print("failed rows:", R.failed)
