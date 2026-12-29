"""Complete MoE feed-forward block: route, up/gate GEMM, SwiGLU, down GEMM, weighted sum. No host sync."""

from __future__ import annotations

import torch

from . import Groups, Workspace, _C, grouped_gemm, quantize_tokens, quantize_weights


class MoEEngine:
    """y[t] = sum_k p[t, k] * down_e(silu(gate_e x[t]) * up_e x[t]),  e = ids[t, k].

    w_up [E, 2I, H] holds gate rows then up rows; w_down [E, H, I]. Weights are quantized once, here.
    `gemm` replaces the kernel in tests, so the block's logic can be checked without a Blackwell GPU.
    """

    def __init__(self, w_up, w_down, kernel="fp4_2sm_n256", gemm=grouped_gemm, **opts):
        self.E, two_i, self.H = w_up.shape
        self.I = two_i // 2
        if w_down.shape != (self.E, self.H, self.I):
            raise ValueError(f"w_down must be {(self.E, self.H, self.I)}, got {tuple(w_down.shape)}")
        self.fp4, self.kernel, self.gemm, self.opts = kernel.startswith("fp4"), kernel, gemm, opts
        self.up = quantize_weights(w_up) if self.fp4 else w_up
        self.down = quantize_weights(w_down) if self.fp4 else w_down
        self.ws = Workspace(), Workspace()

    def __call__(self, x, ids, probs):
        S = ids.numel()
        off, order, rows, sw = _C.route(ids.to(torch.int32).contiguous(), probs.float().contiguous(), self.E)
        gr = Groups.from_offsets(off)
        a = quantize_tokens(x, gr, rows) if self.fp4 else x[rows]
        gu = x.new_empty(S, 2 * self.I)
        self.gemm(self.kernel, a, self.up, gr, 2 * self.I, self.H, out=gu, ws=self.ws[0], reuse=True, **self.opts)
        h = torch.nn.functional.silu(gu[:, : self.I]) * gu[:, self.I :]
        h = quantize_tokens(h, gr) if self.fp4 else h
        o = x.new_empty(S, self.H)
        self.gemm(self.kernel, h, self.down, gr, self.H, self.I, out=o, ws=self.ws[1], reuse=True, **self.opts)
        return _C.gather_tokens(o, order, sw, ids.shape[1])


def moe_loop(x, ids, probs, w_up, w_down):
    """Per-expert PyTorch loop: the reference and the eager baseline."""
    I = w_up.shape[1] // 2
    y = torch.zeros_like(x)
    for e in range(w_up.shape[0]):
        t, k = torch.nonzero(ids == e, as_tuple=True)
        if t.numel():
            gu = x[t] @ w_up[e].T
            h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
            y.index_add_(0, t, (h @ w_down[e].T) * probs[t, k, None].to(x.dtype))
    return y
