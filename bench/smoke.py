"""First B300 session: identify the device, prove NVFP4 is correct, record baselines."""

import subprocess

import torch

import bmoe
from bench.common import Rows, counts_for, timed
from bmoe import ref
from bmoe.moe import MoEEngine, moe_loop

R = Rows()
SMI = "name,driver_version,memory.total,clocks.max.sm,power.limit"


def device():
    p = torch.cuda.get_device_properties(0)
    smi = subprocess.run(["nvidia-smi", f"--query-gpu={SMI}", "--format=csv,noheader"], capture_output=True, text=True)
    assert (p.major, p.minor) == (10, 3), f"not SM103: {p}"
    return dict(cc=f"{p.major}.{p.minor}", sms=p.multi_processor_count, smi=smi.stdout.strip(),
                torch=torch.__version__, cuda=torch.version.cuda, kernels=bmoe.kernels())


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


def speed(kernel, T, E, N, K, skew, reuse):
    counts = counts_for(T, E, skew)
    *_, gr, qa, qw, out = setup(kernel, counts, N, K)
    ws = bmoe.Workspace()
    al = (1.0 / qa.gscale / qw.gscale) if kernel.startswith("fp4") else torch.ones(E, device="cuda")
    r = timed(lambda: bmoe.grouped_gemm(kernel, qa, qw, gr, N, K, out=out, ws=ws, alpha=al, reuse=reuse))
    r["tflops"] = round(2.0 * T * N * K / r["ms"] / 1e9, 1)
    return r


def block(kernel, T, topk, E, H, I):
    """Whole MoE forward against the per-expert BF16 loop: accuracy and time."""
    torch.manual_seed(0)
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) / H**0.5
    dn = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) / I**0.5
    ids = torch.rand(T, E, device="cuda").topk(topk, 1).indices.int()
    p = torch.softmax(torch.randn(T, topk, device="cuda"), 1)
    eng = MoEEngine(up, dn, kernel)
    y, want = eng(x, ids, p).float(), moe_loop(x, ids, p, up, dn).float()
    r = timed(lambda: eng(x, ids, p))
    r["loop_ms"] = timed(lambda: moe_loop(x, ids, p, up, dn), warmup=1, iters=3)["ms"]
    r["err_vs_bf16_loop"] = ((y - want).norm() / want.norm()).item()
    return r


R.run(dict(step="device"), device)
for k in bmoe.kernels():
    for name, counts, N, K in [
        ("even", [128] * 4, 256, 768), ("odd", [1, 130, 7, 300], 512, 1024), ("empty", [0, 64, 0, 33, 0], 1000, 2048),
        ("tiny", [1] * 32, 2048, 2048), ("wide", [513, 100], 4096, 7168),
    ]:
        R.run(dict(step="correct", kernel=k, case=name), lambda: correct(k, counts, N, K))
for T, E, N, K in [(4096, 8, 4096, 4096), (4096, 64, 2048, 2048), (512, 64, 2048, 2048), (128, 128, 2048, 2048)]:
    for k in bmoe.kernels():
        for reuse in (False, True):
            R.run(dict(step="speed", kernel=k, T=T, E=E, N=N, K=K, skew=0, reuse=reuse),
                  lambda: speed(k, T, E, N, K, 0, reuse))
for k in ("bf16_1sm_n256", "bf16_2sm_n256", "fp4_1sm_n256", "fp4_2sm_n256"):
    for T, topk, E, H, I in [(64, 8, 64, 2048, 1024), (2048, 8, 64, 2048, 1024)]:
        R.run(dict(step="block", kernel=k, T=T, topk=topk, E=E, H=H, I=I), lambda: block(k, T, topk, E, H, I))
print("failed rows:", R.failed)
