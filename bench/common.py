"""Resumable benchmark rows, MoE workloads, and CUDA-event timing."""

import argparse
import hashlib
import json
import os
import pathlib
import statistics
import time

import torch

import bmoe
from bmoe import ref

SO = next(pathlib.Path(bmoe.__file__).parent.glob("_C*.so"))
PY = sorted(pathlib.Path(bmoe.__file__).parent.glob("*.py"))
BUILD = hashlib.sha256(b"".join(f.read_bytes() for f in [SO, *PY])).hexdigest()[:12]  # any code change reruns rows


class Rows:
    """Append-only JSONL. A row is identified by its key plus the build hash, and is never run twice."""

    def __init__(self):
        p = argparse.ArgumentParser()
        p.add_argument("--out", required=True)
        p.add_argument("--deadline", type=float, default=1e9)
        self.args, _ = p.parse_known_args()
        self.t0 = time.time()
        self.path = pathlib.Path(self.args.out)
        old = self.path.read_text().splitlines() if self.path.exists() else []
        self.done = {json.dumps([r["key"], r["build"]]) for r in map(json.loads, old) if "error" not in r}
        self.f = open(self.path, "a")
        self.failed = 0
        print(f"resume: {len(self.done)} rows already done, build {BUILD}", flush=True)

    def run(self, key: dict, fn):
        if json.dumps([key, BUILD]) in self.done:
            return
        left = self.args.deadline - (time.time() - self.t0)
        if left < 5:
            print("deadline: stopping, run the stage again to continue", flush=True)
            raise SystemExit(0)
        t = time.time()
        try:
            row = dict(key=key, build=BUILD, **fn())
        except Exception as e:  # keep going: one bad shape must not waste the session
            row = dict(key=key, build=BUILD, error=f"{type(e).__name__}: {e}"[:500])
            self.failed += 1
        row["row_s"] = round(time.time() - t, 2)
        self.f.write(json.dumps(row) + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())
        print(json.dumps(row), flush=True)


def counts_for(T, E, skew, seed=0):
    """T token rows over E experts. 0 is balanced; larger skew follows a Zipf-like popularity."""
    if skew == 0:
        return [T // E + (i < T % E) for i in range(E)]
    g = torch.Generator().manual_seed(seed)
    p = 1.0 / torch.arange(1, E + 1, dtype=torch.float64) ** skew
    p = p[torch.randperm(E, generator=g)]
    return torch.multinomial(p, T, replacement=True, generator=g).bincount(minlength=E).tolist()


_flush = None


def timed(fn, warmup=5, iters=30):
    """Milliseconds per call from CUDA events (L2 flushed first), and host time to submit the call."""
    global _flush
    if _flush is None:
        _flush = torch.empty(64 << 20, device="cuda")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    gpu, host = [], []
    for _ in range(iters):
        _flush.zero_()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        t = time.perf_counter()
        fn()
        host.append((time.perf_counter() - t) * 1e3)
        e.record()
        e.synchronize()
        gpu.append(s.elapsed_time(e))
    gpu.sort()
    return dict(ms=round(statistics.median(gpu), 5), p95_ms=round(gpu[int(0.95 * (len(gpu) - 1))], 5),
                host_ms=round(statistics.median(host), 5), iters=iters)


def setup(kernel, counts, N, K, seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    E, T = len(counts), sum(counts)
    a = torch.randn(T, K, device="cuda", generator=g, dtype=torch.bfloat16)
    w = torch.randn(E, N, K, device="cuda", generator=g, dtype=torch.bfloat16) / K**0.5
    gr = bmoe.Groups(torch.tensor(counts, device="cuda"))
    qa, qw = (bmoe.quantize_tokens(a, gr), bmoe.quantize_weights(w)) if kernel.startswith("fp4") else (a, w)
    # sentinel: rows the kernel forgets to write stay huge
    out = torch.full((T, N), 1e9, device="cuda", dtype=torch.bfloat16)
    return a, w, gr, qa, qw, out


def correct(kernel, counts, N, K, **kw):
    a, w, gr, qa, qw, out = setup(kernel, counts, N, K)
    ws = bmoe.Workspace()
    bmoe.grouped_gemm(kernel, qa, qw, gr, N, K, out=out, ws=ws, **kw)
    first = out.clone()
    out.fill_(1e9)
    bmoe.grouped_gemm(kernel, qa, qw, gr, N, K, out=out, ws=ws, reuse=True, **kw)
    same = bool(torch.equal(first, out))
    fp4 = kernel.startswith("fp4")
    da = ref.decode(qa.q, qa.sf, gr.sf_rows(len(a)), K) / qa.gscale if fp4 else a.float()
    n = torch.arange(N, device="cuda")
    worst, exact, r0 = 0.0, 0.0, 0
    for e, c in enumerate(counts):
        if c:
            dw = ref.decode(qw.q[e], qw.sf, e * bmoe.pad128(N) + n, K) / qw.gscale[e] if fp4 else w[e].float()
            want = da[r0:r0 + c] @ dw.T
            full = a[r0:r0 + c].float() @ w[e].float().T
            got = first[r0:r0 + c].float()
            worst = max(worst, ((got - want).norm() / want.norm()).item())
            exact = max(exact, ((got - full).norm() / full.norm()).item())
        r0 += c
    row = dict(ok=worst < 5e-3 and same, err_vs_ref=worst, err_vs_fp32=exact, reuse_identical=same)
    if not row["ok"]:
        raise AssertionError(row)
    return row
