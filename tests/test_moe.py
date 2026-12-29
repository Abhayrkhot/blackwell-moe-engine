import pytest
import torch

import bmoe
from bmoe import ref
from bmoe.moe import MoEEngine, moe_loop

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def ref_gemm(kernel, a, w, groups, N, K, *, out, ws, alpha=None, part=0, **_):
    """Stands in for the Blackwell kernel: decodes the same packed bytes, multiplies in FP32."""
    if part == 1:
        return out
    gr = groups
    off = gr.offsets.tolist()
    fp4 = kernel.startswith("fp4")
    da = ref.decode(a.q[: off[-1]], a.sf, gr.sf_rows(off[-1]), K) if fp4 else a.float()
    if alpha is None:
        alpha = 1 / a.gscale / w.gscale if fp4 else torch.ones(gr.E, device=out.device)
    n = torch.arange(N, device=out.device)
    for e in range(gr.E):
        dw = ref.decode(w.q[e], w.sf, e * bmoe.pad128(N) + n, K) if fp4 else w[e].float()
        out[off[e]:off[e + 1]] = (da[off[e]:off[e + 1]] @ dw.T * alpha[e]).to(out.dtype)
    return out


@pytest.mark.parametrize("T,topk,E", [(1, 1, 1), (17, 2, 8), (300, 8, 64), (5000, 4, 32), (20000, 8, 64)])
def test_route(T, topk, E):
    ids = torch.rand(T, E, device="cuda").topk(topk, 1).indices.int()
    p = torch.rand(T, topk, device="cuda")
    off, order, rows, sw, pad, sfr, inv = bmoe._C.route(ids, p, E, -1)
    want = torch.argsort(ids.flatten(), stable=True)
    assert torch.equal(order.long(), want)
    assert torch.equal(rows.long(), want // topk)
    assert torch.equal(sw, p.flatten()[want])
    assert torch.equal(off.diff().long(), ids.flatten().bincount(minlength=E))
    gr = bmoe.Groups(off.diff())
    assert torch.equal(pad, gr.pad_offsets)
    assert torch.equal(sfr, gr.sf_rows(T * topk))
    assert torch.equal(inv.long()[want], torch.arange(T * topk, device="cuda"))


@pytest.mark.parametrize("kernel,tol", [("bf16", 0.02), ("fp4", 0.35)])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("T,topk,E", [(1, 1, 4), (40, 2, 8), (200, 8, 32)])
def test_block(kernel, tol, fused, T, topk, E):
    torch.manual_seed(0)
    H, I = 256, 192
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) / H**0.5
    dn = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) / I**0.5
    ids = torch.rand(T, E, device="cuda").topk(topk, 1).indices
    p = torch.softmax(torch.randn(T, topk, device="cuda"), 1)
    y = MoEEngine(up, dn, kernel, gemm=ref_gemm, fused=fused)(x, ids, p).float()
    want = moe_loop(x.float(), ids, p, up.float(), dn.float())
    assert (y - want).norm() / want.norm() < tol


@pytest.mark.parametrize("topk", [1, 4])
@pytest.mark.parametrize("K", [64, 1024, 7168])
def test_gather(K, topk):
    """Every stored row equals the reference quantizer run with that row's own scale; BF16 rows are plain copies."""
    counts, E = torch.tensor([3, 0, 140, 1], device="cuda"), 4
    S = int(counts.sum())
    gr = bmoe.Groups(counts)
    x = torch.randn(S // topk, K, device="cuda") * torch.logspace(-20, 20, S // topk, device="cuda")[:, None]
    x[5] = 0
    x = x.bfloat16()
    inverse = torch.randperm(S, device="cuda").int()
    src = torch.empty(S, dtype=torch.long, device="cuda")
    src[inverse.long()] = torch.arange(S, device="cuda") // topk
    q = torch.empty(S, K // 2, dtype=torch.uint8, device="cuda")
    sf = torch.empty((S + 127 * E + 127) // 128 * 128 * (K // 16), dtype=torch.uint8, device="cuda")
    inv = torch.empty(S, device="cuda")
    bmoe._C.gather_quantize(x, inverse, gr.sf_rows(S), q, sf, inv, E, None)
    want = x[src].float()
    m = want.abs().amax(1, keepdim=True)
    g = torch.where(m > 0, torch.full_like(m, 2688) / m, torch.ones_like(m))  # not 2688 / m: that rounds twice
    v, s = ref.encode(want * g, torch.ones(1, device="cuda"))
    assert torch.equal(ref.decode(q, sf, gr.sf_rows(S), K), v * s.repeat_interleave(16, 1))
    assert torch.allclose(inv, 1 / g[:, 0], rtol=1e-6, atol=0)
    out = torch.empty(S, K, dtype=torch.bfloat16, device="cuda")
    bmoe._C.gather_bf16(x, inverse, out, None)
    assert torch.equal(out, x[src])


@pytest.mark.parametrize("I", [64, 1024, 5120])
def test_swiglu(I):
    """SwiGLU rows equal PyTorch's within the approximate exp and divide, in BF16 and as NVFP4."""
    S = 300
    gu = (torch.randn(S, 2 * I, device="cuda") * 3).bfloat16()
    gu[0, :8] = torch.tensor([-300., 300, -90, 90, 0, -0.0, 1e-30, -1e-30])
    f = gu.float()
    want = torch.nn.functional.silu(f[:, :I]) * f[:, I:]
    out = torch.empty(S, I, dtype=torch.bfloat16, device="cuda")
    bmoe._C.swiglu_bf16(gu, out, None, False)
    assert ((out.float() - want).abs() <= want.abs() * 2**-7 + 1e-6).all()
    r = torch.arange(S, device="cuda", dtype=torch.int32)
    one, post = torch.ones(S, device="cuda"), torch.empty(S, device="cuda")
    q = torch.empty(S, I // 2, dtype=torch.uint8, device="cuda")
    sf = torch.empty((S + 254) // 128 * 128 * (I // 16), dtype=torch.uint8, device="cuda")
    bmoe._C.swiglu_quantize(gu, one, one, r, q, sf, post, 1, None, False)
    got = ref.decode(q, sf, r, I) * post[:, None]
    v, s = ref.encode(want / post[:, None], torch.ones(1, device="cuda"))
    best = v * s.repeat_interleave(16, 1) * post[:, None]
    assert (got - want).norm() <= (best - want).norm() * 1.001


def test_bad_inputs():
    """Wrong device, dtype, layout or size raises instead of reading out of bounds."""
    x = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
    i = torch.arange(8, device="cuda", dtype=torch.int32)
    out = torch.empty_like(x)
    bmoe._C.gather_bf16(x, i, out, None)
    for bad in [(x.float(), i, out), (x, i.long(), out), (x, i.cpu(), out), (x, i, out[:4]), (x[:, ::2], i, out),
                (x, i[:7], out), (torch.randn(8, 129, device="cuda", dtype=torch.bfloat16)[:, 1:], i, out)]:
        with pytest.raises(RuntimeError):
            bmoe._C.gather_bf16(*bad, None)


def small_engine(E=8, H=256, I=192, **kw):
    up = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) / H**0.5
    dn = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) / I**0.5
    return MoEEngine(up, dn, "fp4", gemm=ref_gemm, **kw)


def small_batch(T, E=8, H=256, topk=2):
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    ids = torch.rand(T, E, device="cuda").topk(topk, 1).indices
    return x, ids, torch.softmax(torch.randn(T, topk, device="cuda"), 1)


def test_engine_reuse():
    """Batch sizes can change between calls, go to zero, and come from different streams."""
    eng = small_engine()
    a, b = small_batch(40), small_batch(300)
    ya = eng(*a)
    yb = eng(*b)
    assert torch.equal(eng(*a), ya)
    assert eng(*small_batch(0)).shape == (0, 256)
    with torch.cuda.stream(torch.cuda.Stream()):
        assert torch.equal(eng(*b), yb)
    assert torch.equal(eng(*a), ya)


def test_shared_scratch():
    """Two layers on the same scratch memory answer as if each had its own."""
    a = small_engine()
    torch.manual_seed(1)
    b = small_engine()
    torch.manual_seed(1)
    b2 = small_engine(share=a)
    x, y = small_batch(40), small_batch(300)
    want = [a(*x), b(*x), a(*y), b(*y)]
    assert all(torch.equal(e(*t), w) for e, t, w in zip((a, b2, a, b2), (x, x, y, y), want))


def test_engine_bad_inputs():
    eng = small_engine()
    x, ids, p = small_batch(8)
    for bad in [(x.float(), ids, p), (x[:, :128], ids, p), (x[:4], ids, p), (x, ids, p[:, :1]), (x[0], ids, p)]:
        with pytest.raises(ValueError):
            eng(*bad)
    with pytest.raises(ValueError):
        MoEEngine(torch.zeros(2, 128, 64, device="cuda"), torch.zeros(2, 64, 128, device="cuda"))


@pytest.mark.parametrize("kernel", ["fp4", "bf16"])
@pytest.mark.parametrize("cut", [(0, 3, 8), (0, 1, 2, 8), (0, 8)])
@pytest.mark.parametrize("T", [1, 40, 700])
def test_expert_parallel_shares_add_up(kernel, cut, T):
    """Splitting the experts over GPUs and summing gives the whole block's answer, garbage in unowned rows or not."""
    torch.manual_seed(0)
    H, I, E = 256, 192, 8
    up = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) / H**0.5
    dn = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) / I**0.5
    b = small_batch(T)
    whole = MoEEngine(up, dn, kernel, gemm=ref_gemm)(*b).float()
    total = torch.zeros_like(whole)
    for lo, hi in zip(cut, cut[1:]):
        eng = MoEEngine(up[lo:hi], dn[lo:hi], kernel, gemm=ref_gemm, first=lo, experts=E)
        for v in eng._buffers(T * 2, "cuda").values():
            if torch.is_tensor(v):
                v.view(torch.uint8).fill_(255)  # NaN wherever a row is read that nobody wrote
        total += eng(*b).float()
    assert (total - whole).norm() / whole.norm() < 5e-3


def test_bad_router_ids_do_not_crash():
    """Ids outside [0, E) are clamped on the GPU, where raising is not possible."""
    x, ids, p = small_batch(50)
    ids[3, 0], ids[7, 1] = -5, 10**6
    want = small_engine
    torch.manual_seed(0)
    a = want()(x, ids, p)
    torch.manual_seed(0)
    assert torch.equal(a, want()(x, ids.clamp(0, 7), p))


@pytest.mark.skipif(torch.cuda.is_available() and bmoe.arch() != 0, reason="supported GPU")
def test_unsupported_gpu_says_so():
    x = torch.zeros(1, 64, device="cuda", dtype=torch.bfloat16)
    g = bmoe.Groups(torch.tensor([1], device="cuda"))
    one = torch.ones(1, device="cuda")
    with pytest.raises(RuntimeError, match="need Blackwell"):
        bmoe._C.grouped_gemm("fp4_1sm_n256", x, None, x, None, g.offsets, g.pad_offsets, one, x, x, 64, 64, 0, 1, 1,
                             False, False, 0, False)


def test_tuner(tmp_path, monkeypatch):
    """The cache survives a reload, answers nearby sizes only, and ignores entries from another build."""
    from bmoe import tune

    monkeypatch.setattr(tune, "PATH", tmp_path / "t.json")
    tune.reload()
    cost = {c["kernel"]: 2.0 for c in tune.candidates("fp4")}
    win = tune.candidates("fp4")[-1]["kernel"]
    cost[win] = 1.0
    r = tune.tune("fp4", [100, 60], 256, 128, measure=lambda c, n: cost[c["kernel"]])
    assert r["config"]["kernel"] == win and r["default_ms"] == 2.0
    tune.reload()
    assert tune.lookup("fp4", 2, 200, 256, 128)["kernel"] == win
    assert tune.lookup("fp4", 2, 200 * 64, 256, 128) == tune.default("fp4", 2, 200 * 64, 128)
    monkeypatch.setattr(tune, "_software", lambda: "other")
    tune.reload()
    assert tune.lookup("fp4", 2, 200, 256, 128) == tune.default("fp4", 2, 200, 128)
