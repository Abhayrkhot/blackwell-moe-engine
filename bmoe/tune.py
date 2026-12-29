"""Pick the fastest kernel for a workload by measuring, and remember it on disk.

An entry is tied to the GPU model, driver, PyTorch and compiled extension, so nothing stale is ever used. Batch sizes
fall into power-of-two buckets. Every configuration gives a correct result: tuning only changes speed.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import pathlib
import statistics
import time

import torch

import bmoe

PATH = pathlib.Path(os.environ.get("BMOE_TUNE_CACHE", "~/.cache/bmoe/tune.json")).expanduser()
KERNELS = {
    "fp4": ["fp4_k256_1sm_n128", "fp4_k256_1sm_n192", "fp4_k256_1sm_n256", "fp4_1sm_n256", "fp4_1sm_n192", "fp4_2sm_n256", "fp4_swap2sm_n128", "fp4_tma1sm_n256", "fp4_tma2sm_n256"],
    "fp4_b200": ["fp4_k256_1sm_n128", "fp4_k256_1sm_n192", "fp4_k256_1sm_n256", "fp4_k256_2sm_n256", "fp4_k256_tma2sm_n256"],
    "fp4_glu": ["fp4_glu_k256_1sm_n128", "fp4_glu_k256_1sm_n256", "fp4_glu_1sm_n256", "fp4_glu_2sm_n256"],
    "fp4_glu_b200": ["fp4_glu_k256_1sm_n128", "fp4_glu_k256_1sm_n256", "fp4_glu_k256_2sm_n256"],
    "fp4_sum": ["fp4_sum_k256_1sm_n128", "fp4_sum_k256_1sm_n256", "fp4_sum_1sm_n256", "fp4_sum_2sm_n256"],
    "fp4_sum_b200": ["fp4_sum_k256_1sm_n128", "fp4_sum_k256_1sm_n256", "fp4_sum_k256_2sm_n256"],
    "bf16": ["bf16_swap1sm_n64", "bf16_swap2sm_n64", "bf16_tma1sm_n128", "bf16_tma1sm_n256", "bf16_tma2sm_n256"],
}
_cache = None


def _set(precision):
    return precision + "_b200" if precision.startswith("fp4") and bmoe.arch() == 100 else precision  # no "ultra" kernels there


def candidates(precision):
    return [dict(kernel=k, cluster=c, raster_n=r) for k in KERNELS[_set(precision)] for c in ((1, 1), (2, 1), (2, 2), (2, 4))
            for r in (False, True) if not ("2sm" in k and c == (2, 1))]  # 2-SM tiles make (1, 1) a pair already


def default(precision, E, S, K):
    """Rule of thumb from the B300 measurements, used until a workload has been tuned."""
    if precision == "bf16":
        return dict(kernel="bf16_swap2sm_n64" if S <= 128 * E else "bf16_tma2sm_n256")
    if precision in ("fp4_glu", "fp4_sum"):
        big = precision + ("_k256_2sm_n256" if _set(precision).endswith("b200") else "_2sm_n256")
        return dict(kernel=precision + "_k256_1sm_n256") if S < 256 * E else dict(kernel=big, cluster=(2, 2))
    if _set(precision) == "fp4_b200":  # not measured in detail: tune() is worth running on a B200
        return dict(kernel="fp4_k256_1sm_n256" if S < 256 * E else "fp4_k256_2sm_n256")
    if S <= 64 * E:
        return dict(kernel="fp4_k256_1sm_n192")
    if S < 256 * E:
        return dict(kernel="fp4_1sm_n256")
    return dict(kernel="fp4_tma2sm_n256" if K <= 1024 else "fp4_2sm_n256", cluster=(2, 2))


@functools.lru_cache(1)
def _software():
    so = pathlib.Path(bmoe._C.__file__).read_bytes()
    p = torch.cuda.get_device_properties(0)
    return f"{p.name}|{p.major}.{p.minor}|{p.multi_processor_count}sm|torch{torch.__version__}|" + \
        f"{hashlib.sha256(so).hexdigest()[:12]}"


def _key(precision, E, S, N, K):
    return f"{_software()}|{precision}|E{E}|N{N}|K{K}|S{2 ** math.ceil(math.log2(max(S, 1)))}"


def reload():
    global _cache
    _cache = json.loads(PATH.read_text()) if PATH.exists() else {}


def cached(precision, E, S, N, K):
    if _cache is None:
        reload()
    return _cache.get(_key(precision, E, S, N, K))


def lookup(precision, E, S, N, K):
    """Tuned options for grouped_gemm, or the rule of thumb. No GPU work."""
    r = cached(precision, E, S, N, K)
    return dict(r["config"], cluster=tuple(r["config"]["cluster"])) if r else default(precision, E, S, K)


def _save(key, row):
    if _cache is None:
        reload()
    _cache[key] = row
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(_cache, indent=1))
    tmp.replace(PATH)  # atomic: a reader never sees half a file


def gemm_timer(precision, counts, N, K):
    """measure(config, iters) -> median GPU ms of one grouped GEMM with these tokens per expert."""
    E, T, dev = len(counts), sum(counts), "cuda"
    a = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(E, N, K, device=dev, dtype=torch.bfloat16)
    gr = bmoe.Groups(torch.tensor(counts, device=dev))
    kw = {}
    if precision.startswith("fp4"):
        a, w = bmoe.quantize_tokens(a, gr), bmoe.quantize_weights(w)
        alpha = 1 / a.gscale / w.gscale
    else:
        alpha = torch.ones(E, device=dev, dtype=torch.float32)
    out, ws = torch.empty(T, N, device=dev, dtype=torch.bfloat16), bmoe.Workspace()
    if precision == "fp4_glu":
        out = torch.empty(T, N // 4, device=dev, dtype=torch.uint8)
        sf = torch.empty((T + 127 * E + 127) // 128 * 128 * (N // 32), device=dev, dtype=torch.uint8)
        kw["glu"] = sf, torch.ones(T, device=dev, dtype=torch.float32), torch.ones(T, device=dev, dtype=torch.float32)

    if precision == "fp4_sum":
        out = out.zero_()
        kw["total"] = (torch.arange(T, device=dev) % (T // 8 + 1)).int(), torch.zeros(T, device=dev, dtype=torch.float32)  # zeros: sums stay finite

    flush = torch.empty(64 << 20, device=dev, dtype=torch.float32)  # other layers' weights push this one's out of the cache between its calls

    def measure(config, iters):
        ev = []
        for i in range(iters + 2):
            flush.zero_()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            bmoe.grouped_gemm(a=a, w=w, groups=gr, N=N, K=K, out=out, ws=ws, alpha=alpha, reuse=True, **kw, **config)
            e.record()
            ev.append((s, e))
        ev[-1][1].synchronize()
        return statistics.median(s.elapsed_time(e) for s, e in ev[2:])

    return measure


def tune(precision, counts, N, K, measure=None, quick=5, final=30, keep=4, S=None):
    """Time every candidate briefly, the best few properly, and cache the winner for this workload's bucket."""
    t0 = time.perf_counter()
    measure = measure or gemm_timer(precision, counts, N, K)
    E, S = len(counts), sum(counts) if S is None else S  # S: the size to file the result under
    cands = candidates(precision)
    base = {**dict(cluster=(1, 1), raster_n=False), **default(precision, E, S, K)}
    short = sorted(cands, key=lambda c: measure(c, quick))[:keep]
    # Two passes in opposite order, so drift during the run does not favour whoever goes first.
    runs = [base] + [c for c in short if c != base]
    ms = {i: [measure(runs[i], final)] for i in range(len(runs))}
    for i in reversed(range(len(runs))):
        ms[i].append(measure(runs[i], final))
    best = min(ms, key=lambda i: statistics.mean(ms[i]))
    row = dict(config=runs[best], ms=round(statistics.mean(ms[best]), 5), default_ms=round(statistics.mean(ms[0]), 5),
               default=base["kernel"], tried=len(cands), tune_s=round(time.perf_counter() - t0, 3))
    _save(_key(precision, E, S, N, K), row)
    return row
