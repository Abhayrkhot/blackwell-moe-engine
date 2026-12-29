"""Complete MoE feed-forward block: route, up/gate GEMM, SwiGLU, down GEMM, weighted sum. No host sync."""

from __future__ import annotations

import torch

from . import Groups, QTensor, Workspace, _C, grouped_gemm, quantize_tokens, quantize_weights


class MoEEngine:
    """y[t] = sum_k p[t, k] * down_e(silu(gate_e x[t]) * up_e x[t]),  e = ids[t, k].

    w_up [E, 2I, H] holds gate rows then up rows; w_down [E, H, I]. Weights are quantized once, here.
    fused=True runs each stage between the GEMMs as one kernel, with a global scale per token row.
    fused=False is the first version (one small kernel per operation), kept as the ablation baseline.
    Scratch buffers are reused between calls, so use one engine per CUDA stream.
    `gemm` replaces the kernel in tests, so the block's logic can be checked without a Blackwell GPU.
    """

    def __init__(self, w_up, w_down, kernel="fp4_2sm_n256", gemm=grouped_gemm, fused=True, **opts):
        self.E, two_i, self.H = w_up.shape
        self.I = two_i // 2
        if w_down.shape != (self.E, self.H, self.I):
            raise ValueError(f"w_down must be {(self.E, self.H, self.I)}, got {tuple(w_down.shape)}")
        self.fp4, self.kernel, self.gemm, self.opts = kernel.startswith("fp4"), kernel, gemm, opts
        self.up = quantize_weights(w_up) if self.fp4 else w_up
        self.down = quantize_weights(w_down) if self.fp4 else w_down
        self.ws = Workspace(), Workspace()
        self.fused, self.buf = fused, None
        dev = w_up.device
        one = torch.ones(self.E, device=dev)
        # row scales are undone after the GEMM, so alpha only has to undo the weights' scales
        self.alpha = (1 / self.up.gscale, 1 / self.down.gscale) if self.fp4 else (one, one)

    def _buffers(self, S, dev):
        if self.buf is None or self.buf["S"] != S:
            def e(*n, t=torch.bfloat16):
                return torch.empty(*n, dtype=t, device=dev)

            b = dict(S=S, gu=e(S, 2 * self.I), o=e(S, self.H))
            if self.fp4:
                u8, pad = torch.uint8, (S + 127 * self.E + 127) // 128 * 128
                b.update(qx=e(S, self.H // 2, t=u8), sx=e(pad * (self.H // 16), t=u8), ix=e(S, t=torch.float32),
                         qh=e(S, self.I // 2, t=u8), sh=e(pad * (self.I // 16), t=u8), ih=e(S, t=torch.float32))
            else:
                b.update(x=e(S, self.H), h=e(S, self.I))
            self.buf = b
        return self.buf

    def _fused(self, x, ids, probs):
        S, H, I, E = ids.numel(), self.H, self.I, self.E
        ids, probs = ids.to(torch.int32).contiguous(), probs.float().contiguous()
        off, _, rows, sw, pad, sfr, inv = _C.route(ids, probs, E)
        gr = Groups.from_offsets(off, pad)
        b = self._buffers(S, x.device)
        if self.fp4:
            _C.gather_quantize(x, rows, sfr, b["qx"], b["sx"], b["ix"], E)
            a = QTensor(b["qx"], b["sx"], None)
        else:
            _C.gather_bf16(x, rows, b["x"])
            a = b["x"]
        kw = dict(reuse=True, **self.opts)
        self.gemm(self.kernel, a, self.up, gr, 2 * I, H, out=b["gu"], ws=self.ws[0], alpha=self.alpha[0], **kw)
        if self.fp4:
            _C.swiglu_quantize(b["gu"], b["ix"], sw, sfr, b["qh"], b["sh"], b["ih"], E)
            h, scale = QTensor(b["qh"], b["sh"], None), b["ih"]
        else:
            _C.swiglu_bf16(b["gu"], b["h"])
            h, scale = b["h"], sw
        self.gemm(self.kernel, h, self.down, gr, H, I, out=b["o"], ws=self.ws[1], alpha=self.alpha[1], **kw)
        return _C.combine_sorted(b["o"], inv, scale, ids.shape[1])

    def __call__(self, x, ids, probs):
        if self.fused:
            return self._fused(x, ids, probs)
        S = ids.numel()
        off, order, rows, sw, *_ = _C.route(ids.to(torch.int32).contiguous(), probs.float().contiguous(), self.E)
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
