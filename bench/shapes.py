"""Shared shapes and random inputs for the whole-block benchmarks."""

import torch

SHAPES = [(64, 8, 2048, 1024), (32, 4, 4096, 2048)]  # experts, top-k, hidden, intermediate


def inputs(T, E, topk, H, seed):
    g = torch.Generator("cuda").manual_seed(seed)
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, generator=g)
    ids = torch.rand(T, E, device="cuda", generator=g).topk(topk, 1).indices.int()
    return x, ids, torch.softmax(torch.randn(T, topk, device="cuda", generator=g), 1)


def weights(E, H, I):
    torch.manual_seed(0)
    up = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) / H**0.5
    return up, torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) / I**0.5
