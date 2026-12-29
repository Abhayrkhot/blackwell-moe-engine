"""Compute Sanitizer on the native kernels. Every tool first runs on a small kernel with a planted bug, and memcheck on
real GEMMs whose offsets overrun the output, because a tool that misses those proves nothing about our kernels.

    python -m bench.sanitize --out f.jsonl          runs every tool in a subprocess and records what it says
    python -m bench.sanitize --load fp4_1sm_n256    the work the tool watches
"""

import glob
import json
import os
import re
import subprocess
import sys

TOOLS = {"memcheck": [], "synccheck": [], "racecheck": ["--racecheck-report", "all"]}
EDGES = [1, 0, 127, 129, 0, 256, 3]


def load(kernel):
    import torch

    import bmoe
    from bench.common import correct, setup

    if kernel.startswith("planted"):
        bmoe._C.broken(["memcheck", "racecheck", "synccheck"].index(kernel.split("-")[1]), torch.zeros(4096, device="cuda", dtype=torch.uint8))
    elif kernel.startswith("overrun:"):  # the offsets promise 64 rows more than the output buffer holds
        k = kernel.split(":")[1]
        *_, qa, qw, out = setup(k, [100, 28], 256, 128)
        gr = bmoe.Groups(torch.tensor([100, 92], device="cuda"))
        bmoe.grouped_gemm(k, qa, qw, gr, 256, 128, out=out, ws=bmoe.Workspace())
    elif kernel.startswith("block"):
        from bmoe.moe import MoEEngine
        from tests.test_kernels import batch, weights

        w = weights(8, 256, 128)
        how = {"block-bf16": "auto-bf16", "block-fp4": "auto"}.get(kernel) or tuple(f"fp4_{o}_{kernel[6:]}" for o in ("glu", "sum"))
        for T in (3, 200):
            MoEEngine(*w, how, overlap=True)(*batch(T, 8, 2, 256))
    else:
        correct(kernel, EDGES, 256, 256)
        correct(kernel, EDGES, 256, 256, pdl=True)
    torch.cuda.synchronize()
    print("WORK DONE", flush=True)


def watch(tool, kernel, seconds=75):
    exe = sorted(glob.glob("/opt/sanitizer/*/compute-sanitizer/compute-sanitizer"))[-1]
    env = dict(os.environ, PYTORCH_NO_CUDA_MEMORY_CACHING="1")  # one allocation per tensor, so overruns are visible
    cmd = [exe, "--tool", tool, *TOOLS[tool], "--print-limit", "5", sys.executable, "-m", "bench.sanitize", "--load", kernel]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds, env=env)
        text = r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        text = ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace") + "\nTIMEOUT"
    said = [x.strip("= ") for x in text.splitlines() if x.startswith("=====")]
    total = re.findall(r"(?:ERROR|RACECHECK) SUMMARY: (.*)", text)
    row = dict(done="WORK DONE" in text, summary=total[-1] if total else None, timeout="TIMEOUT" in text)
    clean = bool(total) and re.match(r"0 (errors|hazards)", total[-1]) is not None
    if not clean or not row["done"]:
        row["report"] = "\n".join(said[:14])[:1500] or text[-600:]
    return row


if __name__ == "__main__":
    if sys.argv[1] == "--load":
        load(sys.argv[2])
        raise SystemExit
    from concurrent.futures import ThreadPoolExecutor

    import bmoe
    from bench.common import BUILD, Rows

    R = Rows()
    todo = [(t, f"planted-{t}") for t in TOOLS]
    todo += [("memcheck", f"overrun:{k}") for k in bmoe.kernels() if "1sm_n256" in k]
    fused = [k.replace("fp4_glu_", "block-") for k in bmoe.glu_kernels()]  # the whole block, with SwiGLU and sums in the multiplies
    if "--controls" not in sys.argv:
        todo += [(t, k) for t in TOOLS for k in fused]
    if "--controls" not in sys.argv and "--fused" not in sys.argv:
        todo += [(t, k) for t in TOOLS for k in [*bmoe.kernels(), "block-fp4", "block-bf16"]]
    todo = [x for x in todo if json.dumps([dict(tool=x[0], kernel=x[1]), BUILD]) not in R.done]
    with ThreadPoolExecutor(8) as pool:  # separate processes; most of the time is start-up on the host
        for (t, k), f in [(x, pool.submit(watch, *x)) for x in todo]:
            R.run(dict(tool=t, kernel=k), f.result)
    print("failed rows:", R.failed)
