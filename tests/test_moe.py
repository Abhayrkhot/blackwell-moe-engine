import pytest
import torch

import bmoe
from bmoe import ref
from bmoe.moe import MoEEngine, moe_loop

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def ref_gemm(kernel, a, w, gr, N, K, *, out, ws, **_):
    """Stands in for the Blackwell kernel: decodes the same packed bytes, multiplies in FP32."""
    off = gr.offsets.tolist()
    fp4 = kernel.startswith("fp4")
    da = ref.decode(a.q, a.sf, gr.sf_rows(off[-1]), K) / a.gscale if fp4 else a.float()
    n = torch.arange(N, device=out.device)
    for e in range(gr.E):
        dw = ref.decode(w.q[e], w.sf, e * bmoe.pad128(N) + n, K) / w.gscale[e] if fp4 else w[e].float()
        out[off[e]:off[e + 1]] = (da[off[e]:off[e + 1]] @ dw.T).to(out.dtype)
    return out


@pytest.mark.parametrize("T,topk,E", [(1, 1, 1), (17, 2, 8), (300, 8, 64), (5000, 4, 32)])
def test_route(T, topk, E):
    ids = torch.rand(T, E, device="cuda").topk(topk, 1).indices.int()
    p = torch.rand(T, topk, device="cuda")
    off, order, rows, sw = bmoe._C.route(ids, p, E)
    want = torch.argsort(ids.flatten(), stable=True)
    assert torch.equal(order.long(), want)
    assert torch.equal(rows.long(), want // topk)
    assert torch.equal(sw, p.flatten()[want])
    assert torch.equal(off.diff().long(), ids.flatten().bincount(minlength=E))


@pytest.mark.parametrize("kernel,tol", [("bf16", 0.02), ("fp4", 0.35)])
@pytest.mark.parametrize("T,topk,E", [(1, 1, 4), (40, 2, 8), (200, 8, 32)])
def test_block(kernel, tol, T, topk, E):
    torch.manual_seed(0)
    H, I = 256, 192
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) / H**0.5
    dn = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) / I**0.5
    ids = torch.rand(T, E, device="cuda").topk(topk, 1).indices
    p = torch.softmax(torch.randn(T, topk, device="cuda"), 1)
    y = MoEEngine(up, dn, kernel, gemm=ref_gemm)(x, ids, p).float()
    want = moe_loop(x.float(), ids, p, up.float(), dn.float())
    assert (y - want).norm() / want.norm() < tol
