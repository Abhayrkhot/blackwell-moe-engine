"""The real kernels against an FP32 multiply of the same decoded values. Needs a Blackwell Ultra GPU."""

import gc
import subprocess
import sys

import pytest
import torch

import bmoe
from bench.common import correct, counts_for, setup
from bmoe import ref, tune
from bmoe.moe import MoEEngine, moe_loop

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not bmoe.arch(),
                                reason="needs a B200 or B300")

COUNTS = {
    "one_row": [1],
    "tiny": [1, 0, 2, 3, 0, 1, 7, 1],
    "edges": [127, 128, 129, 0, 255, 256, 257, 1],
    "first_last_empty": [0, 0, 300, 5, 0],
    "one_big": [0, 0, 3000, 0, 1, 0, 0, 0],
    "zipf": counts_for(4000, 32, 1.2),
    "all_empty_but_last": [0] * 63 + [9],
}
SHAPES = [(128, 128), (2048, 2048), (1008, 192), (4096, 1024), (144, 2112)]  # N, K


@pytest.mark.parametrize("N,K", SHAPES)
@pytest.mark.parametrize("load", COUNTS)
@pytest.mark.parametrize("kernel", bmoe.kernels() or ["none"])
def test_matches_reference(kernel, load, N, K):
    correct(kernel, COUNTS[load], N, K)


@pytest.mark.parametrize("opts", [dict(cluster=(2, 1)), dict(raster_n=True), dict(sm_count=40), dict(pdl=True)], ids=str)
@pytest.mark.parametrize("kernel", ["fp4_k256_1sm_n192", "fp4_1sm_n256", "fp4_2sm_n256", "bf16_swap2sm_n64"])
def test_options(kernel, opts):
    if kernel not in bmoe.kernels():
        pytest.skip("not for this GPU")
    correct(kernel, COUNTS["edges"], 2048, 1024, **opts)


def glu_run(kernel, counts, I, K, guard=0, **kw):
    """One fused up/gate multiply on random data -> decoded output, reference, and the raw buffers."""
    N, E, T = 2 * I, len(counts), sum(counts)
    a, w, gr, qa, _, _ = setup(kernel, counts, N, K)
    qw = bmoe.quantize_weights(bmoe.interleave(w))
    row_in = torch.rand(T, device="cuda", generator=torch.Generator("cuda").manual_seed(1)) + 0.5
    row_out = 2688 / (1.1 * (a.float().norm(dim=1) * row_in) ** 2 * bmoe.glu_bound(w).amax())
    q = torch.full((T + 2 * guard, I // 2), 165, dtype=torch.uint8, device="cuda")
    sf = torch.full((((T + 127 * E + 127) // 128 * 128) * (I // 16) + 2 * guard,), 165, dtype=torch.uint8, device="cuda")
    out, osf = q[guard : guard + T], sf[guard : len(sf) - guard]
    bmoe.grouped_gemm(kernel, qa, qw, gr, N, K, out=out, ws=bmoe.Workspace(), glu=(osf, row_in, row_out), **kw)
    da = ref.decode(qa.q, qa.sf, gr.sf_rows(T), K) / qa.gscale
    off, n, gu = gr.offsets.tolist(), torch.arange(N, device="cuda"), torch.empty(T, N, device="cuda")
    for e in range(E):
        dw = ref.decode(qw.q[e], qw.sf, e * bmoe.pad128(N) + n, K) / qw.gscale[e]
        gu[off[e] : off[e + 1]] = da[off[e] : off[e + 1]] @ dw.T
    v = (gu * row_in[:, None]).unflatten(1, (-1, 2, 16))
    h = (torch.nn.functional.silu(v[:, :, 0]) * v[:, :, 1]).flatten(1)
    ev, es = ref.encode(h * row_out[:, None], torch.ones(1, device="cuda"))
    best = ev * es.repeat_interleave(16, 1) / row_out[:, None]
    got = ref.decode(out, osf, gr.sf_rows(T), I) / row_out[:, None]
    return got, h, best, q, sf, gr


@pytest.mark.parametrize("I,K", [(64, 128), (1024, 2048), (768, 1024), (2880, 192), (2048, 4096)])
@pytest.mark.parametrize("load", COUNTS)
@pytest.mark.parametrize("kernel", bmoe.glu_kernels() or ["none"])
def test_glu_matches_reference(kernel, load, I, K):
    """No worse than quantizing the exact product, for every expert on its own."""
    got, h, best, _, _, gr = glu_run(kernel, COUNTS[load], I, K)
    for a, b in zip(gr.offsets.tolist(), gr.offsets.tolist()[1:]):
        if b > a:
            assert (got[a:b] - h[a:b]).norm() <= (best[a:b] - h[a:b]).norm() * 1.02 + 1e-6 * h[a:b].norm()
            assert (got[a:b] - best[a:b]).norm() <= 0.1 * h[a:b].norm()


@pytest.mark.parametrize("opts", [dict(cluster=(2, 2)), dict(raster_n=True), dict(sm_count=40), dict(pdl=True)], ids=str)
@pytest.mark.parametrize("kernel", bmoe.glu_kernels() or ["none"])
def test_glu_options(kernel, opts):
    a, b = glu_run(kernel, COUNTS["edges"], 1024, 1024), glu_run(kernel, COUNTS["edges"], 1024, 1024, **opts)
    assert torch.equal(a[0], b[0])


@pytest.mark.parametrize("kernel", bmoe.glu_kernels() or ["none"])
def test_glu_writes_stay_inside(kernel):
    counts, I, g = [1, 0, 127, 129, 3], 576, 512
    *_, q, sf, gr = glu_run(kernel, counts, I, 256, guard=g)
    assert (q[:g] == 165).all() and (q[-g:] == 165).all() and (sf[:g] == 165).all() and (sf[-g:] == 165).all()
    used = torch.zeros(len(sf) - 2 * g, dtype=torch.bool, device="cuda")
    used[bmoe.scale_index(gr.sf_rows(sum(counts)), I // 16)] = True
    assert (sf[g:-g][~used] == 165).all() and (sf[g:-g][used] < 127).all()


@pytest.mark.parametrize("opts", [{}, dict(cluster=(2, 2)), dict(raster_n=True), dict(pdl=True)], ids=str)
@pytest.mark.parametrize("load,N,K", [(k, 1024, 512) for k in COUNTS] + [("edges", 80, 128), ("edges", 4096, 256), ("edges", 720, 1024)])
@pytest.mark.parametrize("kernel", bmoe.sum_kernels() or ["none"])
def test_sum_matches_product(kernel, load, N, K, opts):
    """Adding rows up inside the multiply equals multiplying, weighting and adding, and touches no other token."""
    counts = COUNTS[load]
    a, w, gr, qa, qw, _ = setup(kernel, counts, N, K)
    S, g = sum(counts), torch.Generator("cuda").manual_seed(2)
    token, by = torch.randint(0, S // 4 + 1, (S,), device="cuda", generator=g).int(), torch.rand(S, device="cuda", generator=g)
    prod = torch.empty(S, N, device="cuda", dtype=torch.bfloat16)
    bmoe.grouped_gemm("fp4_k256_1sm_n256", qa, qw, gr, N, K, out=prod, ws=bmoe.Workspace())
    want = torch.zeros(S // 4 + 3, N, device="cuda").index_add_(0, token, prod.float() * by[:, None])
    size = torch.zeros_like(want).index_add_(0, token, (prod.float() * by[:, None]).abs())
    y = torch.zeros_like(want, dtype=torch.bfloat16)
    bmoe.grouped_gemm(kernel, qa, qw, gr, N, K, out=y, ws=bmoe.Workspace(), total=(token, by), **opts)
    n = token.bincount(minlength=len(want))[:, None]
    assert ((y.float() - want).abs() <= size * (n + 2) * 2**-8).all()
    assert (y[-2:] == 0).all()


def batch(T, E, topk, H, seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    return (torch.randn(T, H, device="cuda", dtype=torch.bfloat16, generator=g),
            torch.rand(T, E, device="cuda", generator=g).topk(topk, 1).indices.int(),
            torch.softmax(torch.randn(T, topk, device="cuda", generator=g), 1))


def weights(E, H, I):
    torch.manual_seed(0)
    return (torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) / H**0.5,
            torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) / I**0.5)


@pytest.mark.parametrize("kernel,tol", [("auto", 0.3), ("auto-bf16", 0.02), (("fp4_k256_1sm_n192", "fp4_k256_2sm_n256"), 0.3),
                                        (("fp4_glu_k256_1sm_n256", "fp4_k256_1sm_n256"), 0.3),
                                        (("fp4_glu_k256_1sm_n128", "fp4_sum_k256_1sm_n128"), 0.3)])
@pytest.mark.parametrize("overlap", [None, True, False])
@pytest.mark.parametrize("T", [1, 8, 700, 3000])
def test_engine(kernel, tol, overlap, T):
    w, b = weights(16, 1024, 512), batch(T, 16, 4, 1024)
    y, want = MoEEngine(*w, kernel, overlap=overlap)(*b).float(), moe_loop(*b, *w).float()
    assert (y - want).norm() / want.norm() < tol


def same(a, b):
    """Equal up to the rounding of additions done in a different order."""
    return (a.float() - b.float()).norm() <= 5e-3 * b.float().norm()


def test_graph_outlives_buffer_growth():
    """A captured graph keeps giving the right answer after the engine has moved to bigger buffers."""
    w = weights(16, 1024, 512)
    eng, plain = MoEEngine(*w, "auto"), MoEEngine(*w, "auto")
    b = batch(32, 16, 4, 1024)
    with pytest.raises(RuntimeError, match="before capturing"):
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            MoEEngine(*w, "auto")(*b)
    eng(*b)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = eng(*b)
    eng(*batch(2000, 16, 4, 1024))
    gc.collect()
    torch.cuda.empty_cache()
    junk = [torch.full((1 << 22,), 1e9, device="cuda") for _ in range(8)]  # would land in freed buffers
    for seed in range(1, 4):
        for dst, src in zip(b, batch(32, 16, 4, 1024, seed)):
            dst.copy_(src)
        g.replay()
        assert same(y, plain(*b))
    del junk


def test_two_streams():
    w, b = weights(16, 1024, 512), batch(500, 16, 4, 1024)
    eng = MoEEngine(*w, "auto")
    want, s = eng(*b), [torch.cuda.Stream(), torch.cuda.Stream()]
    out = []
    for i in range(20):
        with torch.cuda.stream(s[i % 2]):
            out.append(eng(*b))
    torch.cuda.synchronize()
    assert all(same(o, want) for o in out)


def test_tuned_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "PATH", tmp_path / "t.json")
    tune.reload()
    w, b = weights(16, 1024, 512), batch(256, 16, 4, 1024)
    eng = MoEEngine(*w, "auto")
    want = eng(*b)
    up, down = eng.tune(*b)
    assert up["ms"] <= up["default_ms"] and down["ms"] <= down["default_ms"]
    assert eng.plan(1024)[0]["kernel"] == up["config"]["kernel"]
    y = eng(*b)
    assert (y.float() - want.float()).norm() / want.float().norm() < 1e-2


def test_rejects_bad_input():
    a, w, gr, qa, qw, out = setup("fp4", [100, 28], 256, 128)
    kw = dict(groups=gr, ws=bmoe.Workspace())
    ok = lambda **k: bmoe.grouped_gemm(**{**dict(kernel="fp4_k256_1sm_n256", a=qa, w=qw, N=256, K=128, out=out, **kw), **k})  # noqa: E731
    ok()
    for bad in [dict(kernel="nope"), dict(N=250), dict(K=96), dict(out=out.float()), dict(out=out[:, ::2]),
                dict(w=bmoe.QTensor(qw.q[:1], qw.sf, qw.gscale)), dict(a=bmoe.QTensor(qa.q[:5], qa.sf, qa.gscale))]:
        with pytest.raises(RuntimeError):
            ok(**bad)


@pytest.mark.parametrize("kernel", ["auto", "auto-bf16"])
def test_first_call_overlapped(kernel):
    """In a new process nothing has set the kernels up yet. The other tests cannot see that."""
    code = f"""
from tests.test_kernels import *
w, b = weights(16, 1024, 512), batch(8, 16, 4, 1024)
y = MoEEngine(*w, {kernel!r}, overlap=True)(*b)
assert same(y, MoEEngine(*w, {kernel!r}, overlap=False)(*b))
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]


@pytest.mark.parametrize("kernel", bmoe.kernels() or ["none"])
def test_writes_stay_inside_the_output(kernel):
    """Guard rows around the output stay untouched. Compute Sanitizer cannot see writes made by the TMA engine."""
    counts, N, K, pad = [1, 0, 127, 129, 3], 1008, 256, 256
    a, w, gr, qa, qw, _ = setup(kernel, counts, N, K)
    T = sum(counts)
    big = torch.full((T + 2 * pad, N), 12345.0, device="cuda", dtype=torch.bfloat16)
    bmoe.grouped_gemm(kernel, qa, qw, gr, N, K, out=big[pad : pad + T], ws=bmoe.Workspace())
    assert (big[:pad] == big[0, 0]).all() and (big[pad + T :] == big[0, 0]).all()
    assert (big[pad : pad + T] != big[0, 0]).all()
