"""Complete MoE feed-forward block: route, up/gate GEMM, SwiGLU, down GEMM, weighted sum. No host sync."""

from __future__ import annotations

import torch

from . import Groups, QTensor, Workspace, _C, grouped_gemm, quantize_tokens, quantize_weights, tune


class MoEEngine:
    """y[t] = sum_k p[t, k] * down_e(silu(gate_e x[t]) * up_e x[t]),  e = ids[t, k].

    w_up [E, 2I, H] holds gate rows then up rows; w_down [E, H, I]. Weights are quantized once, here.
    fused=True runs each stage between the GEMMs as one kernel, with a global scale per token row.
    fused=False is the first version (one small kernel per operation), kept as the ablation baseline.
    overlap=True writes both GEMMs' arguments right after routing and lets every later kernel start its setup while
    the previous one finishes (needs SM90 or later). Default: wherever it was measured to help.
    kernel is one name, an (up, down) pair, or "auto" / "auto-bf16": the best measured choice for the batch size,
    from bmoe.tune's cache (a rule of thumb until `tune` has run).
    Scratch buffers belong to the engine and are reused; share=engine uses that engine's instead, for layers of the same
    shape that run one after another on one stream. Calls from another CUDA stream first wait for the last one.
    Capturing a CUDA graph: call once eagerly at that size first, keep the engine alive as long as the
    graph, and do not replay on one stream while calling the engine on another.
    Expert parallelism: give each GPU its own experts' weights, `first` (the id of its first expert) and `group` (a
    torch.distributed group). Every rank passes the same tokens and global ids; the results are summed over the group.
    group=None with first set returns this GPU's share only.
    `gemm` replaces the kernel in tests, so the block's logic can be checked without a Blackwell GPU.
    """

    def __init__(self, w_up, w_down, kernel="auto", gemm=grouped_gemm, fused=True, overlap=None, first=None, group=None, experts=None,
                 share=None, **opts):
        self.E, two_i, self.H = w_up.shape
        self.I = two_i // 2
        if w_down.shape != (self.E, self.H, self.I):
            raise ValueError(f"w_down must be {(self.E, self.H, self.I)}, got {tuple(w_down.shape)}")
        if first is None and group is not None:
            raise ValueError("expert parallelism needs first, the id of this GPU's first expert")
        if first is not None and (first < 0 or not fused):
            raise ValueError("expert parallelism needs first >= 0 and the fused engine")
        # experts: how many there are on all GPUs together, used to guess this GPU's share of the token rows
        self.first, self.group, self.experts = first, group, experts or self.E
        self.auto = kernel.startswith("auto") if isinstance(kernel, str) else False
        self.fp4 = kernel != "auto-bf16" if self.auto else (kernel if isinstance(kernel, str) else kernel[0])[:3] == "fp4"
        self.kernel, self.gemm, self.opts, self.plans = kernel, gemm, opts, {}
        self.up = quantize_weights(w_up) if self.fp4 else w_up
        self.down = quantize_weights(w_down) if self.fp4 else w_down
        self.scratch = share.scratch if share else dict(ws=(Workspace(), Workspace()), buf=None)
        self.ws = self.scratch["ws"]
        self.fused, self.held, self.stream = fused, [], None
        can = torch.cuda.get_device_capability(w_up.device) >= (9, 0)
        self.can_overlap, self.overlap = can, overlap
        dev = w_up.device
        one = torch.ones(self.E, device=dev)
        # row scales are undone after the GEMM, so alpha only has to undo the weights' scales
        self.alpha = (1 / self.up.gscale, 1 / self.down.gscale) if self.fp4 else (one, one)

    def plan(self, S):
        """(up options, down options, overlap) for S token rows. Host only: never looks at the routing."""
        if S not in self.plans:
            if self.auto:
                p = "fp4" if self.fp4 else "bf16"
                n = self._share(S)
                up, dn = tune.lookup(p, self.E, n, 2 * self.I, self.H), tune.lookup(p, self.E, n, self.H, self.I)
            else:
                k = (self.kernel,) * 2 if isinstance(self.kernel, str) else self.kernel
                up, dn = dict(self.opts, kernel=k[0]), dict(self.opts, kernel=k[1])
            # measured on a B300: overlap saves 2 to 10% in NVFP4 at every size; in BF16 it costs up to 8% above 4,096 rows
            lap = self.fp4 or S <= 4096 if self.overlap is None else self.overlap
            self.plans[S] = up, dn, lap and self.can_overlap
        return self.plans[S]

    def _share(self, S):
        return S if self.first is None else max(1, S * self.E // self.experts)

    def _route(self, ids, probs):
        ids, probs = ids.to(torch.int32).contiguous(), probs.float().contiguous()
        return _C.route(ids, probs, self.E, -1) if self.first is None else _C.route(ids, probs, self.E + 1, self.first)

    def tune(self, x, ids, probs, **kw):
        """Measure the kernels on this routing, cache the winners, and use them for this batch size."""
        off = self._route(ids, probs)[0][: self.E + 1]
        counts, p = off.diff().tolist(), "fp4" if self.fp4 else "bf16"
        r = [tune.tune(p, counts, N, K, S=self._share(ids.numel()), **kw) for N, K in ((2 * self.I, self.H), (self.H, self.I))]
        self.plans.clear()
        return r

    def _buffers(self, S, dev):
        capturing = torch.cuda.is_current_stream_capturing()
        buf = self.scratch["buf"]
        if buf is None or buf["S"] < S:
            if capturing:
                raise RuntimeError(f"run the engine once with {S} token rows before capturing a graph")
            def e(*n, t=torch.bfloat16):
                return torch.empty(*n, dtype=t, device=dev)

            b = dict(S=S, gu=e(S, 2 * self.I), o=e(S, self.H))
            if self.fp4:
                u8, pad = torch.uint8, (S + 127 * self.E + 127) // 128 * 128
                b.update(qx=e(S, self.H // 2, t=u8), sx=e(pad * (self.H // 16), t=u8), ix=e(S, t=torch.float32),
                         qh=e(S, self.I // 2, t=u8), sh=e(pad * (self.I // 16), t=u8), ih=e(S, t=torch.float32))
            else:
                b.update(x=e(S, self.H), h=e(S, self.I))
            buf = self.scratch["buf"] = b
        if capturing and not any(h is buf for h in self.held):
            self.held.append(buf)  # the graph keeps using these addresses even if the engine grows later
        return buf

    def _fused(self, x, ids, probs):
        S, H, I, E = ids.numel(), self.H, self.I, self.E
        off, _, _, sw, pad, sfr, inv = self._route(ids, probs)
        lim = None if self.first is None else off[E : E + 1]  # sorted rows this GPU owns; other GPUs' rows come after
        gr = Groups.from_offsets(off[: E + 1], pad[: E + 1])
        b = self._buffers(S, x.device)
        gu, o = b["gu"][:S], b["o"][:S]
        ku, kd, lap = self.plan(S)
        n = ("qx", "qh") if self.fp4 else ("x", "h")
        qx, qh = b[n[0]][:S], b[n[1]][:S]
        if self.fp4:
            qx, qh = QTensor(qx, b["sx"], None), QTensor(qh, b["sh"], None)

        def up(**k):
            self.gemm(a=qx, w=self.up, groups=gr, N=2 * I, K=H, out=gu, ws=self.ws[0], alpha=self.alpha[0], reuse=True, **ku, **k)

        def down(**k):
            self.gemm(a=qh, w=self.down, groups=gr, N=H, K=I, out=o, ws=self.ws[1], alpha=self.alpha[1], reuse=True, **kd, **k)

        run = dict(part=2, pdl=True) if lap else {}
        if lap:
            up(part=1)
            down(part=1)
        if self.fp4:
            _C.gather_quantize(x, inv, sfr, b["qx"], b["sx"], b["ix"], E, lim)
        else:
            _C.gather_bf16(x, inv, qx, lim)
        up(**run)
        if self.fp4:
            _C.swiglu_quantize(gu, b["ix"], sw, sfr, b["qh"], b["sh"], b["ih"], E, lim, lap)
        else:
            _C.swiglu_bf16(gu, qh, lim, lap)
        down(**run)
        y = _C.combine_sorted(o, inv, b["ih"] if self.fp4 else sw, ids.shape[1], lim, lap)
        if self.group is not None:
            torch.distributed.all_reduce(y, group=self.group)
        return y

    def __call__(self, x, ids, probs):
        if x.dim() != 2 or x.shape[1] != self.H or x.dtype != torch.bfloat16:
            raise ValueError(f"x must be bf16 [T, {self.H}], got {x.dtype} {tuple(x.shape)}")
        if ids.dim() != 2 or ids.shape[0] != x.shape[0] or probs.shape != ids.shape:
            raise ValueError(f"ids and probs must both be [{x.shape[0]}, topk]")
        if not torch.cuda.is_current_stream_capturing():  # a capture may not wait; torch.cuda.graph has synchronized
            now = torch.cuda.current_stream(x.device)
            if self.stream is not None and self.stream != now:
                now.wait_stream(self.stream)
            self.stream = now
        if self.fused:
            return self._fused(x.contiguous(), ids, probs)
        S = ids.numel()
        ku, kd, _ = self.plan(S)
        off, order, rows, sw, *_ = self._route(ids, probs)
        gr = Groups.from_offsets(off)
        a = quantize_tokens(x, gr, rows) if self.fp4 else x[rows]
        gu = x.new_empty(S, 2 * self.I)
        self.gemm(a=a, w=self.up, groups=gr, N=2 * self.I, K=self.H, out=gu, ws=self.ws[0], reuse=True, **ku)
        h = torch.nn.functional.silu(gu[:, : self.I]) * gu[:, self.I :]
        h = quantize_tokens(h, gr) if self.fp4 else h
        o = x.new_empty(S, self.H)
        self.gemm(a=h, w=self.down, groups=gr, N=self.H, K=self.I, out=o, ws=self.ws[1], reuse=True, **kd)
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
