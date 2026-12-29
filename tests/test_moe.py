import pytest
import torch

import bmoe
from bmoe import ref
from bmoe.moe import MoEEngine, moe_loop

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def ref_gemm(kernel, a, w, gr, N, K, *, out, ws, alpha=None, **_):
    """Stands in for the Blackwell kernel: decodes the same packed bytes, multiplies in FP32."""
    off = gr.offsets.tolist()
    fp4 = kernel.startswith("fp4")
    da = ref.decode(a.q, a.sf, gr.sf_rows(off[-1]), K) if fp4 else a.float()
    if alpha is None:
        alpha = 1 / a.gscale / w.gscale if fp4 else torch.ones(gr.E, device=out.device)
    n = torch.arange(N, device=out.device)
    for e in range(gr.E):
        dw = ref.decode(w.q[e], w.sf, e * bmoe.pad128(N) + n, K) if fp4 else w[e].float()
        out[off[e]:off[e + 1]] = (da[off[e]:off[e + 1]] @ dw.T * alpha[e]).to(out.dtype)
    return out


@pytest.mark.parametrize("T,topk,E", [(1, 1, 1), (17, 2, 8), (300, 8, 64), (5000, 4, 32)])
def test_route(T, topk, E):
    ids = torch.rand(T, E, device="cuda").topk(topk, 1).indices.int()
    p = torch.rand(T, topk, device="cuda")
    off, order, rows, sw, pad, sfr, inv = bmoe._C.route(ids, p, E)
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


@pytest.mark.parametrize("K", [64, 1024, 7168])
def test_gather_quantize(K):
    """Every row equals the reference quantizer run with that row's own scale."""
    counts, E = torch.tensor([3, 0, 140, 1], device="cuda"), 4
    S = int(counts.sum())
    gr = bmoe.Groups(counts)
    x = torch.randn(S, K, device="cuda") * torch.logspace(-20, 20, S, device="cuda")[:, None]
    x[5] = 0
    x = x.bfloat16()
    rows = torch.randperm(S, device="cuda").int()
    q = torch.empty(S, K // 2, dtype=torch.uint8, device="cuda")
    sf = torch.empty((S + 127 * E + 127) // 128 * 128 * (K // 16), dtype=torch.uint8, device="cuda")
    inv = torch.empty(S, device="cuda")
    bmoe._C.gather_quantize(x, rows, gr.sf_rows(S), q, sf, inv, E)
    want = x[rows.long()].float()
    m = want.abs().amax(1, keepdim=True)
    g = torch.where(m > 0, torch.full_like(m, 2688) / m, torch.ones_like(m))  # not 2688 / m: that rounds twice
    v, s = ref.encode(want * g, torch.ones(1, device="cuda"))
    assert torch.equal(ref.decode(q, sf, gr.sf_rows(S), K), v * s.repeat_interleave(16, 1))
    assert torch.allclose(inv, 1 / g[:, 0], rtol=1e-6, atol=0)
