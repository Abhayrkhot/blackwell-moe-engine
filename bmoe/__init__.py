"""Mixture-of-experts grouped GEMM for Blackwell (NVFP4 and BF16)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import _C

__all__ = ["arch", "Groups", "QTensor", "quantize_weights", "quantize_tokens", "grouped_gemm", "Workspace", "kernels", "glu_kernels", "sum_kernels", "pack_weights"]

GMAX = 6.0 * 448.0  # largest E2M1 value times largest scale


def arch() -> int:
    """100 on B200, 103 on B300, otherwise 0."""
    if not torch.cuda.is_available():
        return 0
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor if (major, minor) in ((10, 0), (10, 3)) else 0


def kernels(sm: int | None = None) -> list[str]:
    """The kernels that run on this GPU. Without a Blackwell GPU: those for B300."""
    return sorted(_C.kernels(sm or arch() or 103, 0))


def glu_kernels(sm: int | None = None) -> list[str]:
    """Up/gate kernels whose output stage applies SwiGLU and writes NVFP4 (see grouped_gemm's glu)."""
    return sorted(_C.kernels(sm or arch() or 103, 1))


def sum_kernels(sm: int | None = None) -> list[str]:
    """Down kernels whose output stage adds each row to its token's output (see grouped_gemm's total)."""
    return sorted(_C.kernels(sm or arch() or 103, 2))


def pad128(n):
    return (n + 127) // 128 * 128


def scale_index(rows, S):
    """Offset of scale (padded row, s): tiles of 128 rows x 4 scales, 512 bytes each. The same on B200 and B300."""
    s, r = torch.arange(S, device=rows.device), rows.long()[:, None]
    t = r % 128
    return r // 128 * (S // 4) * 512 + s // 4 * 512 + t % 32 * 16 + t // 32 * 4 + s % 4


@dataclass
class QTensor:
    """NVFP4 matrix rows: packed E2M1 values, tiled UE4M3 scales, and the global scale(s) used."""

    q: torch.Tensor
    sf: torch.Tensor
    gscale: torch.Tensor


class Groups:
    """Token rows per expert. Prefix sums live on the GPU; every scale block is padded per expert."""

    @classmethod
    def from_offsets(cls, offsets, pad_offsets=None):
        if pad_offsets is None:
            return cls(offsets.diff())
        g = cls.__new__(cls)
        g.E, g.offsets, g.pad_offsets = offsets.numel() - 1, offsets, pad_offsets
        return g

    def __init__(self, counts: torch.Tensor):
        counts = counts.to(torch.int32)
        zero = counts.new_zeros(1)
        self.E = counts.numel()
        self.offsets = torch.cat([zero, counts.cumsum(0, dtype=torch.int32)])
        self.pad_offsets = torch.cat([zero, pad128(counts).cumsum(0, dtype=torch.int32)])

    def sf_rows(self, total: int) -> torch.Tensor:
        """Padded row index of every token row."""
        r = torch.arange(total, device=self.offsets.device, dtype=torch.int32)
        e = torch.searchsorted(self.offsets, r, right=True, out_int32=True) - 1
        return self.pad_offsets[e] + r - self.offsets[e]


def _gscale(amax: torch.Tensor) -> torch.Tensor:
    return torch.where(amax > 0, GMAX / amax, torch.ones_like(amax)).float()


def quantize_weights(w: torch.Tensor) -> QTensor:
    """[E, N, K] weights -> NVFP4 with one global scale per expert. Do this once, ahead of time."""
    E, N, K = w.shape
    dev = w.device
    g = _gscale(w.abs().amax((1, 2)))
    e = torch.arange(E, device=dev, dtype=torch.int32)
    n = torch.arange(N, device=dev, dtype=torch.int32)
    rows = (e[:, None] * pad128(N) + n[None]).reshape(-1).contiguous()
    q = torch.empty(E, N, K // 2, dtype=torch.uint8, device=dev)
    sf = torch.zeros(E * pad128(N) * (K // 16), dtype=torch.uint8, device=dev)
    _C.quantize(w.reshape(E * N, K), rows, g, e.repeat_interleave(N).contiguous(), q, sf, None)
    return QTensor(q, sf, g)


def pack_weights(q: torch.Tensor, scale: torch.Tensor, gscale: torch.Tensor) -> QTensor:
    """Weights that are NVFP4 already, such as a calibrated checkpoint, in this library's scale layout.

    q [E, N, K / 2] holds two values per byte, the first in the low half; scale [E, N, K / 16] holds E4M3 codes as bytes;
    gscale [E]. A weight is value * scale / gscale."""
    E, N, S = scale.shape
    sf = torch.zeros(E * pad128(N) * S, dtype=torch.uint8, device=q.device)
    at = scale_index(torch.arange(N, device=q.device), S)
    for e in range(E):
        sf[e * pad128(N) * S + at] = scale[e]
    return QTensor(q.contiguous(), sf, gscale.float())


def interleave(w: torch.Tensor) -> torch.Tensor:
    """[E, 2I, ...] gate rows then up rows -> 16 gate rows, 16 up rows, and so on: the order glu kernels need."""
    E, n, rest = w.shape[0], w.shape[1], w.shape[2:]
    return w.reshape(E, 2, n // 32, 16, *rest).transpose(1, 2).reshape(E, n, *rest).contiguous()


def glu_bound(w) -> torch.Tensor:
    """Per expert, the largest |gate row i| |up row i|: times |x|^2 it bounds every SwiGLU output."""
    n = torch.stack([e.float().norm(dim=1) for e in w])  # w: [E, 2I, H], or one [2I, H] at a time
    return n.view(len(n), 2, -1).prod(1).amax(1)


def quantize_tokens(x: torch.Tensor, groups: Groups, rows: torch.Tensor | None = None) -> QTensor:
    """Tokens grouped by expert -> NVFP4 with one global scale. `rows` gathers x[rows] on the fly."""
    T, K = (x.shape[0] if rows is None else rows.numel()), x.shape[1]
    g = _gscale(x.abs().amax()).reshape(1) if T else x.new_ones(1).float()
    q = torch.empty(T, K // 2, dtype=torch.uint8, device=x.device)
    # Upper bound that needs no device sync: every expert pads by at most 127 rows.
    sf = torch.empty((T + 127 * groups.E + 127) // 128 * 128 * (K // 16), dtype=torch.uint8, device=x.device)
    if T:
        _C.quantize(x, groups.sf_rows(T), g, None, q, sf, rows)
    return QTensor(q, sf, g)


class Workspace:
    """Reusable scratch memory. Keeping it lets repeat calls skip the TMA descriptor upload."""

    def __init__(self):
        self.buf, self.key = None, None

    def get(self, name, E, N, K, device, extra=()):
        need = _C.workspace_bytes(name, E, N, K)
        if self.buf is None or self.buf.numel() < need or self.buf.device != device:
            self.buf, self.key = torch.empty(need, dtype=torch.uint8, device=device), None
        key = (name, E, N, K, *extra)
        same, self.key = key == self.key, key
        return self.buf, same


def grouped_gemm(kernel, a, w, groups: Groups, N, K, *, out, ws: Workspace, alpha=None, sm_count=0, cluster=(1, 1),
                 raster_n=False, reuse=False, part=0, pdl=False, glu=None, total=None):
    """out[rows of e] = a[rows of e] @ w[e].T in one launch. NVFP4 kernels take QTensors, BF16 takes tensors.

    part: 0 runs everything, 1 only writes the per-expert arguments, 2 only multiplies (after a matching part 1).
    pdl: overlap this kernel's setup with the end of the previous kernel on the stream.
    glu: for the glu kernels, (out_sf, row_in, row_out). The product of row r times row_in[r] goes through SwiGLU, times
    row_out[r], into NVFP4: values in out [rows, N / 4] and scales in out_sf. w must be interleaved (see interleave).
    total: for the sum kernels, (token, row_in). Row r of the product times row_in[r] is added to out[token[r]]; clear out first."""
    fp4 = kernel.startswith("fp4")
    if fp4:
        alpha = (1.0 / a.gscale / w.gscale) if alpha is None else alpha
        args = (a.q, a.sf, w.q, w.sf)
    else:
        alpha = torch.ones(groups.E, device=out.device, dtype=torch.float32) if alpha is None else alpha
        args = (a, None, w, None)
    buf, same = ws.get(kernel, groups.E, N, K, out.device, (sm_count, cluster))
    _C.grouped_gemm(kernel, *args, groups.offsets, groups.pad_offsets, alpha.contiguous(), out, buf, N, K, sm_count,
                    *cluster, raster_n, reuse and same, part, pdl, *(glu or (None, total and total[1], None)), total and total[0])
    return out
