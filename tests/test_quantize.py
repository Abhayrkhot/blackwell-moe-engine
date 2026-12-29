"""Quantizer against the PyTorch reference. Runs on any CUDA GPU."""

import pytest
import torch

import bmoe
from bmoe import ref

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def data(kind, *shape):
    g = torch.Generator("cuda").manual_seed(0)
    x = torch.randn(*shape, device="cuda", generator=g)
    if kind == "zero":
        x.zero_()
    elif kind == "wide":
        x = x * torch.exp(4 * torch.randn(*shape, device="cuda", generator=g))
    elif kind == "tiny":
        x = x * 1e-30
    elif kind == "sparse":
        x = x * (torch.rand(*shape, device="cuda", generator=g) < 0.02)
    elif kind == "ties":
        x = torch.randint(-24, 25, shape, device="cuda", generator=g) * 0.25
    return x


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("kind", ["normal", "zero", "wide", "tiny", "sparse", "ties"])
@pytest.mark.parametrize("counts", [[128], [1], [0, 5, 130, 0, 127, 129, 0], [300, 1, 1, 1]])
@pytest.mark.parametrize("K", [64, 192, 2048])
def test_tokens(dtype, kind, counts, K):
    T = sum(counts)
    x = data(kind, T, K).to(dtype)
    gr = bmoe.Groups(torch.tensor(counts, device="cuda"))
    qt = bmoe.quantize_tokens(x, gr)
    rows = gr.sf_rows(T)
    got = ref.decode(qt.q, qt.sf, rows, K)
    v, s = ref.encode(x, qt.gscale)
    assert torch.equal(got, v * s.repeat_interleave(16, 1))
    # scale rows of different experts never share a 128-row tile
    e = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    owner = {}
    for p, o in zip((rows // 128).tolist(), e.tolist()):
        assert owner.setdefault(p, o) == o


@pytest.mark.parametrize("N", [128, 192, 1000])
def test_weights(N):
    E, K = 5, 256
    w = data("normal", E, N, K) * torch.tensor([1, 10, .1, 0, 1e3], device="cuda")[:, None, None]
    qt = bmoe.quantize_weights(w)
    n = torch.arange(N, device="cuda")
    for e in range(E):
        got = ref.decode(qt.q[e], qt.sf, e * bmoe.pad128(N) + n, K) / qt.gscale[e]
        v, s = ref.encode(w[e], qt.gscale[e])
        assert torch.equal(got, v * s.repeat_interleave(16, 1) / qt.gscale[e])
        err = (got - w[e]).norm() / w[e].norm().clamp(min=1e-9)
        assert err < 0.12


@pytest.mark.parametrize("sm", [100, 103])
@pytest.mark.parametrize("rows,K", [(128, 64), (300, 192), (1, 2048), (513, 768)])
def test_layout_matches_cutlass(rows, K, sm):
    S = K // 16
    got = bmoe.scale_index(torch.arange(rows), S)
    want = torch.tensor([[bmoe._C.sf_offset(rows, K, r, s, sm) for s in range(S)] for r in range(rows)])
    assert torch.equal(got, want)

