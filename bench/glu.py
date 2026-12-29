"""First look at the fused SwiGLU kernels on a B300: their tests, then where the time goes, with and without fusion."""

import subprocess
import sys

import torch

from bench.common import Rows, timed
from bench.final import batch, weights
from bmoe import tune
from bmoe.moe import MoEEngine

R = Rows()
tune.PATH = R.path.with_name("glu_tune_cache.json")
SHAPES = [(128, 8, 2048, 768), (32, 4, 4096, 2048)]


def tests():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--maxfail=8", "--tb=line", "-p", "no:cacheprovider", "tests", "-k",
                        "glu or sum or engine or route or topk or first_call or graph or block"], capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(r.stdout[-450:])
    return dict(tests=r.stdout.strip().splitlines()[-1])


def one(shape, T, glu):
    b = batch(shape, T, False)
    e = MoEEngine(*weights(shape), "auto", glu=glu, total=glu)
    e(*b)
    up, down = e.tune(*b)
    t = timed(lambda: e(*b), 5, 25)
    g, keep = torch.cuda.CUDAGraph(), []
    with torch.cuda.graph(g):
        keep.append(e(*b))
    return dict(ms=t["ms"], host=t["host_ms"], graph_ms=timed(g.replay, 5, 25)["ms"], up_ms=up["ms"], down_ms=down["ms"],
                up=up["config"], down=down["config"])


class Stop(Exception):
    pass


def steps(shape, T, glu):
    """Graph replay time of the block cut off after each of its launches, cold cache, so differences are true costs in place."""
    from bmoe import _C

    b = batch(shape, T, False)
    e = MoEEngine(*weights(shape), "auto", glu=glu, total=glu)
    e(*b)
    names = ["route", "grouped_gemm", "gather_quantize", "swiglu_quantize", "combine_sorted"]
    orig, seen, stop = {n: getattr(_C, n) for n in names}, [], [99]

    def wrap(n):
        def f(*a, **k):
            r = orig[n](*a, **k)
            seen.append(n)
            if len(seen) == stop[0]:
                raise Stop
            return r
        return f

    out = {}
    try:
        for n in names:
            setattr(_C, n, wrap(n))
        e(*b)
        order = list(seen)
        for i in range(1, len(order) + 1):
            stop[0] = i
            seen.clear()
            g = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g):
                    e(*b)
            except Stop:
                pass
            out[f"{i} {order[i - 1]}"] = round(timed(g.replay, 3, 15)["ms"] * 1e3, 1)
    finally:
        for n in names:
            setattr(_C, n, orig[n])
    return out


R.run(dict(what="tests"), tests)
for shape in SHAPES:
    for T in (1, 64, 8192):
        for glu in (True, False):
            R.run(dict(steps=shape, T=T, glu=glu), lambda: steps(shape, T, glu))
for shape in SHAPES:
    for T in (1, 8, 64, 512, 2048, 8192):
        for glu in (True, False):
            R.run(dict(shape=shape, T=T, glu=glu), lambda: one(shape, T, glu))
print("failed rows:", R.failed)
