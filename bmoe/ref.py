"""Plain PyTorch reference: decode NVFP4 and multiply in FP32. Independent of the CUDA quantizer."""

import torch

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])


def ue4m3_table():
    c = torch.arange(128)
    e, m = c >> 3, (c & 7).float()
    return torch.where(e > 0, (8 + m) * 2.0 ** (e - 10).float(), m * 2.0**-9)


def sf_index(rows, S):
    """Offset of scale (padded row, s) in the CUTLASS SM103 layout: tiles of 128 rows x 4 scales, 512 bytes each."""
    s = torch.arange(S, device=rows.device)
    r = rows.long()[:, None]
    t = r % 128
    return r // 128 * (S // 4) * 512 + s // 4 * 512 + t % 8 * 16 + t // 8 % 4 * 128 + t // 32 * 4 + s % 4


def decode(q, sf, rows, K):
    """Packed values and tiled scales -> FP32 (still multiplied by the global scale)."""
    q = q.reshape(-1, K // 2).long()
    v = E2M1.to(q.device)[torch.stack([q & 15, q >> 4], -1).reshape(-1, K)]
    s = ue4m3_table().to(q.device)[sf[sf_index(rows, K // 16)].long()]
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
