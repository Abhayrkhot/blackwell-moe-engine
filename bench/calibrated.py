"""NVFP4 expert weights calibrated by NVIDIA (ModelOpt) against the same weights rounded here, in the same model.

Everything outside the experts comes from the BF16 checkpoint, so the three columns differ only in the expert weights. Tokens are
quantized by the engine in both NVFP4 columns; NVIDIA's activation scales are not used.
"""

import pathlib
from concurrent.futures import ThreadPoolExecutor

import torch
from safetensors import safe_open

from bmoe import ref
from bmoe.moe import MoEEngine, _decoded

PATH = pathlib.Path("/models/qwen3-nvfp4")


def load(m):
    """Per layer: up and down as (q, scale, gscale) for MoEEngine. Gate rows first."""
    u8 = lambda *n: torch.empty(*n, dtype=torch.uint8, device="cuda")  # noqa: E731
    E, I, H, L = m.E, m.I, m.H, m.L
    up = [(u8(E, 2 * I, H // 2), u8(E, 2 * I, H // 16), torch.empty(E, 2, device="cuda")) for _ in range(L)]
    down = [(u8(E, H, I // 2), u8(E, H, I // 16), torch.empty(E, 1, device="cuda")) for _ in range(L)]
    kind = {"weight": 0, "weight_scale": 1, "weight_scale_2": 2}

    def shard(f):
        n = 0
        with safe_open(f, "pt", device="cuda") as s:
            for name in s.keys():
                p = name.split(".")
                if "experts" not in p or p[7] not in kind:
                    continue
                t, layer, e, part, k = s.get_tensor(name), int(p[2]), int(p[5]), p[6], kind[p[7]]
                to = (down if part == "down_proj" else up)[layer][k][e]
                j = int(part == "up_proj")
                if k == 2:
                    to[j] = 1 / t.float()
                elif part == "down_proj":
                    to.copy_(t.view(torch.uint8))
                else:
                    to[j * I : (j + 1) * I].copy_(t.view(torch.uint8))
                n += 1
        return n

    with ThreadPoolExecutor(8) as pool:
        n = sum(pool.map(shard, sorted(PATH.glob("*.safetensors"))))
    assert n == L * E * 9, n
    ratio = max((g[:, 0] / g[:, 1]).log().abs().max().item() for _, _, g in up)
    assert ratio < 1e-5, f"gate and up need one global scale per expert, they differ by exp({ratio})"
    return [(q, s, g[:, 0].contiguous()) for q, s, g in up], [(q, s, g[:, 0].contiguous()) for q, s, g in down]


def add(m):
    """The model's setting "calibrated". Loads the checkpoint, and checks the format: the decoded weights must be the BF16 ones, up to rounding."""
    up, down = load(m)
    err = {}
    for name, ready, full in (("up", up, m.up), ("down", down, m.down)):
        own, theirs, size = 0.0, 0.0, 0.0
        for i in (0, 24, 47):
            for e, d in zip(range(0, m.E), _decoded(*ready[i])):
                w = full[i][e].float()
                g = 2688 / w.abs().amax()
                v, s = ref.encode(w, g[None])
                own += (v * s.repeat_interleave(16, 1) / g - w).square().sum().item()
                theirs += (d - w).square().sum().item()
                size += w.square().sum().item()
        err[name] = dict(ours=round((own / size) ** 0.5, 5), nvidia=round((theirs / size) ** 0.5, 5))
        assert err[name]["nvidia"] < 0.2, err
    es = m.engines["calibrated"] = []
    for u, d in zip(up, down):
        es.append(MoEEngine(u, d, "auto", share=es[0] if es else None))
    return dict(weight_error=err)

