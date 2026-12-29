"""Phase 4, step 1: whole MoE block, first version against fused stages, NVFP4 and BF16."""

import torch

from bench.common import Rows, timed
from bmoe.moe import MoEEngine, moe_loop

R = Rows()
SHAPES = [(64, 8, 2048, 1024), (32, 4, 4096, 2048)]  # experts, top-k, hidden, intermediate


def block(kernel, fused, T, E, topk, H, I):
    torch.manual_seed(0)
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) / H**0.5
    dn = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) / I**0.5
    ids = torch.rand(T, E, device="cuda").topk(topk, 1).indices.int()
    p = torch.softmax(torch.randn(T, topk, device="cuda"), 1)
    eng = MoEEngine(up, dn, kernel, fused=fused)
    want = moe_loop(x, ids, p, up, dn).float()
    err = ((eng(x, ids, p).float() - want).norm() / want.norm()).item()
    if not err < (0.3 if kernel.startswith("fp4") else 0.02):
        raise AssertionError(f"error {err}")
    return dict(timed(lambda: eng(x, ids, p), warmup=10, iters=60), err=err)


for rep in range(2):
    for E, topk, H, I in SHAPES:
        for T in (8, 64, 512, 2048, 8192):
            for k in ("bf16_1sm_n256", "bf16_2sm_n256", "fp4_1sm_n256", "fp4_2sm_n256"):
                for fused in (False, True):
                    R.run(dict(kernel=k, fused=fused, T=T, E=E, topk=topk, H=H, I=I, rep=rep),
                          lambda: block(k, fused, T, E, topk, H, I))
print("failed rows:", R.failed)
