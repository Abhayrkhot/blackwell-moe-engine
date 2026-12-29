"""Baseline: FlashInfer's complete MoE operations, which vLLM and SGLang use for NVFP4 on Blackwell.

Both FlashInfer backends (its CUTLASS kernels and NVIDIA's TensorRT-LLM kernels) take the same tokens, routing and weights
as our block, are tuned by FlashInfer's own autotuner at the same batch size, and are replayed as CUDA graphs like ours.
FlashInfer needs activation scales known in advance. It gets the ideal ones for the batch and is not charged for them.
"""

import torch
from flashinfer import fp4_quantize
from flashinfer.autotuner import autotune
from flashinfer.fp4_quantization import block_scale_interleave
from flashinfer.fused_moe import cutlass_fused_moe, trtllm_fp4_block_scale_routed_moe
from flashinfer.fused_moe.core import _maybe_get_cached_w3_w1_permute_indices, get_w2_permute_indices_with_cache
from flashinfer.tllm_enums import SfLayout

from bench.common import Rows, timed
from bench.final import batch, weights
from bmoe import tune
from bmoe.moe import MoEEngine, moe_loop

R = Rows()
tune.PATH = R.path.with_name("vs_flashinfer_tune_cache.json")
SIZES = (64, 8, 1, 512, 2048, 8192)  # FlashInfer tunes at exactly these
SHAPES = [(128, 8, 2048, 768), (64, 8, 2048, 1024), (32, 4, 4096, 2048)]  # the first is Qwen3-30B-A3B's
FP8, GMAX = torch.float8_e4m3fn, 2688.0
gscale = lambda t: (GMAX / t.float().abs().max()).reshape(1)  # noqa: E731


def packed(w, swizzled):
    """NVFP4 weights the way FlashInfer quantizes them: per-expert global scale."""
    g = torch.cat([gscale(e) for e in w])
    q = [fp4_quantize(e, g[i:i + 1], is_sf_swizzled_layout=swizzled) for i, e in enumerate(w)]
    return torch.stack([a for a, _ in q]), torch.stack([b for _, b in q]), g


def cutlass(w, act, fp4):
    up, dn = w
    I = up.shape[1] // 2
    up = torch.cat([up[:, I:], up[:, :I]], 1).contiguous()  # FlashInfer wants the gate rows last
    if not fp4:
        return lambda x, ids, p: cutlass_fused_moe(x, ids, p, up, dn, torch.bfloat16, quant_scales=[])[0]
    (q1, s1, g1), (q2, s2, g2) = packed(up, True), packed(dn, True)
    a1, a2 = (a.squeeze() for a in act)  # this backend takes one scale for all experts as a 0-d tensor
    qs = [a1, s1.view(torch.int32), 1 / (a1 * g1), a2, s2.view(torch.int32), 1 / (a2 * g2)]
    q1, q2 = q1.view(torch.long).contiguous(), q2.view(torch.long).contiguous()
    return lambda x, ids, p: cutlass_fused_moe(x, ids, p, q1, q2, torch.bfloat16, quant_scales=qs)[0]


def trtllm(w, act):
    up, dn = w
    E, H, I = dn.shape
    up = torch.cat([up[:, I:], up[:, :I]], 1).contiguous()
    (q1, s1, g1), (q2, s2, g2) = packed(up, False), packed(dn, False)
    cache, out = {}, []
    for q, s, find in ((q1, s1, _maybe_get_cached_w3_w1_permute_indices), (q2, s2, get_w2_permute_indices_with_cache)):
        qs, ss = [], []
        for e in range(E):
            a, b = q[e].view(torch.uint8), s[e].view(torch.uint8).reshape(q.shape[1], -1)
            qs.append(a[find(cache, a, 128, is_gated_act_gemm=True).to(a.device)])
            ss.append(block_scale_interleave(b[find(cache, b, 128, num_elts_per_sf=16, is_gated_act_gemm=True).to(b.device)].contiguous()))
        out += [torch.stack(qs).contiguous(), torch.stack(ss).view(FP8).reshape(E, q.shape[1], -1).contiguous()]
    a1, a2 = act

    def run(x, ids, p):
        q, s = fp4_quantize(x, a1, is_sf_swizzled_layout=False)
        return trtllm_fp4_block_scale_routed_moe(
            (ids, p), None, q, s.view(FP8).reshape(len(x), -1), out[0], out[1], None, None, None, None, out[2], out[3], None,
            a2 / g1 / a1, 1 / g1 / a1, 1 / a2 / g2, E, ids.shape[1], None, None, I, 0, E, None,
            hidden_states_scale_layout=SfLayout.layout_linear)[0]

    return run


def measure(run, b, want, limit):
    y = run(*b)
    err = ((y.float() - want).norm() / want.norm()).item()
    assert err < limit, f"wrong answer, error {err}"
    t = timed(lambda: run(*b), 5, 25)
    g, keep = torch.cuda.CUDAGraph(), []
    with torch.cuda.graph(g):
        keep.append(run(*b))
    tg = timed(g.replay, 5, 25)
    return dict(ms=t["ms"], host=t["host_ms"], graph_ms=tg["ms"], err=round(err, 5))


ready = {}


def prepared(shape, p):
    """Weight preparation is slow, so keep it for all batch sizes of a shape."""
    if ready.get("key") != (shape, p):
        ready.clear()
        w = weights(shape)
        x, ids, _ = batch(shape, 2048, False)
        inner = [torch.nn.functional.silu(g) * u for g, u in ((x[(ids == e).any(1)] @ w[0][e].T).chunk(2, 1) for e in range(shape[0]))]
        act = gscale(x), gscale(torch.cat(inner)) * 0.8  # headroom: another batch may have a larger value
        ready.update(key=(shape, p), ours=MoEEngine(*w, "auto" if p == "fp4" else "auto-bf16"), cutlass=cutlass(w, act, p == "fp4"))
        if p == "fp4":
            ready["trtllm"] = trtllm(w, act)
    return ready


def workload(shape, p, T, skew):
    b, limit = batch(shape, T, skew), 0.35 if p == "fp4" else 0.02
    want = moe_loop(*b, *weights(shape)).float()
    r, row = prepared(shape, p), {}
    r["ours"](*b)
    r["ours"].tune(*b)
    row["ours"] = measure(r["ours"], b, want, limit)
    for name in ("cutlass", "trtllm"):
        if name in r:
            try:
                with torch.inference_mode(), autotune(tuning_buckets=SIZES):
                    r[name](*b)
                with torch.inference_mode():
                    row[name] = measure(r[name], b, want, limit)
            except Exception as e:  # what a baseline cannot run is a result
                row[name + "_error"] = f"{type(e).__name__}: {e}"[:400]
    base = [row[n]["graph_ms"] for n in ("cutlass", "trtllm") if n in row]
    if base:
        row["speedup"] = round(min(base) / row["ours"]["graph_ms"], 3)
    return row


if __name__ == "__main__":
    for shape in SHAPES:
        for p in ("fp4", "bf16"):
            for T in SIZES:
                for skew in (False, True):
                    R.run(dict(zip(("E", "topk", "H", "I"), shape), p=p, T=T, skew=skew), lambda: workload(shape, p, T, skew))
    print("failed rows:", R.failed)
