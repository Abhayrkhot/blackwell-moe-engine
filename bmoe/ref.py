"""Plain PyTorch reference: decode NVFP4 and multiply in FP32. Independent of the CUDA quantizer."""

import torch

import bmoe

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def ue4m3_table():
    c = torch.arange(128)
    e, m = c >> 3, (c & 7).float()
    return torch.where(e > 0, (8 + m) * 2.0 ** (e - 10).float(), m * 2.0**-9)


def values(q):
    """[..., K / 2] bytes -> [..., K] values, the low half of each byte first."""
    q = q.long()
    return E2M1.to(q.device)[torch.stack([q & 15, q >> 4], -1).flatten(-2)]


def decode(q, sf, rows, K):
    """Packed values and tiled scales -> FP32 (still multiplied by the global scale)."""
    v = values(q.reshape(-1, K // 2))
    s = ue4m3_table().to(q.device)[sf[bmoe.scale_index(rows, K // 16)].long()]
    return v * s.repeat_interleave(16, 1)


def encode(x, g):
    """Reference quantizer on scaled rows; returns (values, scales) as FP32."""
    x = x.float() * g
    b = x.reshape(x.shape[0], -1, 16)
    grid = ue4m3_table()[1:127].to(x.device)
    s = nearest_even(b.abs().amax(-1) / 6, grid)
    y = b * (torch.ones_like(s) / s)[..., None]  # like the kernel: multiply by the rounded reciprocal
    v = nearest_even(y.abs(), E2M1[:8].to(x.device)) * torch.where(y < 0, -1.0, 1.0)
    return v.reshape(x.shape), s


def nearest_even(x, grid):
    """Nearest grid value; ties go to the even code. grid[0] may be code 1 for scales, so parity is by code."""
    hi = torch.searchsorted(grid, x.contiguous()).clamp(1, len(grid) - 1)
    lo = hi - 1
    dl, dh = x - grid[lo], grid[hi] - x
    off = 1 if grid[0] > 0 else 0
    pick_hi = (dh < dl) | ((dh == dl) & ((hi + off) % 2 == 0))
    return torch.where(pick_hi, grid[hi], grid[lo])


def swiglu_nvfp4(gu, row_out, sf_rows, out, out_sf):
    """gu [rows, 2I], interleaved 16 gate and 16 up values at a time -> silu(gate) * up as NVFP4 in out and out_sf."""
    v = gu.float().unflatten(1, (-1, 2, 16))
    h = (torch.nn.functional.silu(v[:, :, 0]) * v[:, :, 1]).flatten(1)
    row = torch.arange(len(h), device=h.device, dtype=torch.int32)
    if len(h):
        bmoe._C.quantize(h.contiguous(), sf_rows, row_out[: len(h)].contiguous(), row, out, out_sf, None)
    return h
