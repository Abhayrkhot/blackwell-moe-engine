"""Phase 4: GPU time of every stage of the block, measured alone (no overlap)."""

import statistics

import torch

from bench.common import Rows
from bench.shapes import SHAPES, inputs, weights
from bmoe import _C
from bmoe.moe import MoEEngine

R = Rows()


def parts(kernel, T, E, topk, H, I):
    eng = MoEEngine(*weights(E, H, I), kernel, overlap=False)
    args = inputs(T, E, topk, H, 1)
    eng(*args)
    names = ["route", "gather_quantize", "gather_bf16", "swiglu_quantize", "swiglu_bf16", "combine_sorted"]
    marks, orig, gemm = [], {n: getattr(_C, n) for n in names}, eng.gemm

    def wrap(name, f):
        def g(*a, **k):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            r = f(*a, **k)
            e.record()
            marks.append((name, s, e))
            return r
        return g

    calls = iter(())

    def timed_gemm(*a, **k):
        return wrap(next(calls), gemm)(*a, **k)

    acc = {}
    try:
        for n in names:
            setattr(_C, n, wrap(n, orig[n]))
        eng.gemm = timed_gemm
        for it in range(25):
            marks.clear()
            calls = iter(("gemm_up", "gemm_down"))
            eng(*args)
            torch.cuda.synchronize()
            if it >= 5:
                for n, s, e in marks:
                    acc.setdefault(n, []).append(s.elapsed_time(e) * 1e3)
    finally:
        for n in names:
            setattr(_C, n, orig[n])
    return {f"{n}_us": round(statistics.median(v), 1) for n, v in acc.items()}


for E, topk, H, I in SHAPES:
    for T in (8, 64, 512, 2048, 8192):
        for k in ("bf16_2sm_n256", "fp4_1sm_n256", "fp4_2sm_n256"):
            R.run(dict(kernel=k, T=T, E=E, topk=topk, H=H, I=I), lambda: parts(k, T, E, topk, H, I))
print("failed rows:", R.failed)
