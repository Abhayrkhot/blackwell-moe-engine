"""Phase 4: the kernels between the GEMMs, timed alone. Also runs on a local GPU."""

import torch

from bench.common import Rows, timed
from bmoe import _C

R = Rows()


def stage(name, S, K):
    x = torch.randn(S // 8, K, device="cuda", dtype=torch.bfloat16)
    gu = torch.randn(S, 2 * K, device="cuda", dtype=torch.bfloat16)
    rows = torch.randperm(S, device="cuda").int()  # 8 experts per token
    sfr = torch.arange(S, device="cuda", dtype=torch.int32)
    one, post = torch.ones(S, device="cuda"), torch.empty(S, device="cuda")
    q = torch.empty(S, K // 2, device="cuda", dtype=torch.uint8)
    sf = torch.empty((S + 254) // 128 * 128 * K // 16, device="cuda", dtype=torch.uint8)
    out = torch.empty(S, K, device="cuda", dtype=torch.bfloat16)
    return timed({
        "gather_quantize": lambda: _C.gather_quantize(x, rows, sfr, q, sf, post, 1, None, False, None, None, None, -1, None, None, None),
        "swiglu_quantize": lambda: _C.swiglu_quantize(gu, one, one, sfr, q, sf, post, 1, None, False),
        "gather_bf16": lambda: _C.gather_bf16(x, rows, out, None),
        "swiglu_bf16": lambda: _C.swiglu_bf16(gu, out, None, False),
    }[name])


for S in (64, 4096, 65536):
    for K in (1024, 2048, 4096):
        for n in ("gather_quantize", "swiglu_quantize", "gather_bf16", "swiglu_bf16"):
            if S * K <= 65536 * 2048:
                R.run(dict(stage=n, S=S, K=K), lambda: stage(n, S, K))
print("failed rows:", R.failed)
