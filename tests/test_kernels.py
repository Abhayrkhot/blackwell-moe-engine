"""The real kernels against an FP32 multiply of the same decoded values. Needs a Blackwell Ultra GPU."""

import gc
import subprocess
import sys

import pytest
import torch

import bmoe
from bench.common import correct, counts_for, setup
from bmoe import tune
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


def batch(T, E, topk, H, seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    return (torch.randn(T, H, device="cuda", dtype=torch.bfloat16, generator=g),
            torch.rand(T, E, device="cuda", generator=g).topk(topk, 1).indices.int(),
            torch.softmax(torch.randn(T, topk, device="cuda", generator=g), 1))


def weights(E, H, I):
    torch.manual_seed(0)
    return (torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) / H**0.5,
            torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) / I**0.5)


@pytest.mark.parametrize("kernel,tol", [("auto", 0.3), ("auto-bf16", 0.02), (("fp4_k256_1sm_n192", "fp4_k256_2sm_n256"), 0.3)])
@pytest.mark.parametrize("overlap", [None, True, False])
@pytest.mark.parametrize("T", [1, 8, 700, 3000])
def test_engine(kernel, tol, overlap, T):
    w, b = weights(16, 1024, 512), batch(T, 16, 4, 1024)
    y, want = MoEEngine(*w, kernel, overlap=overlap)(*b).float(), moe_loop(*b, *w).float()
    assert (y - want).norm() / want.norm() < tol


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
        assert torch.equal(y, plain(*b))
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
    assert all(torch.equal(o, want) for o in out)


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
assert torch.equal(y, MoEEngine(*w, {kernel!r}, overlap=False)(*b))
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
