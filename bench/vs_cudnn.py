"""Baseline: cuDNN's grouped matmul, best of all its plans, against our tuned kernel on the same data."""

import cudnn
import torch

import bmoe
from bench.common import Rows, counts_for, timed
from bmoe import ref, tune

R = Rows()
SHAPES = [(64, 2048, 2048), (32, 4096, 4096), (64, 2048, 1024)]
DT = cudnn.data_type


def public_layout(sf, S):
    """Our SM103 scale layout -> the 128 x 4 layout cuDNN documents. Both pad every expert to 128 rows."""
    r = torch.arange(sf.numel() // S, device=sf.device)
    v = sf[ref.sf_index(r, S)]
    r, s = r[:, None], torch.arange(S, device=sf.device)
    out, t = torch.zeros_like(sf), r % 128
    out[r // 128 * (S // 4) * 512 + s // 4 * 512 + t % 32 * 16 + t // 32 * 4 + s % 4] = v
    return out


def build(p, a, w, starts, out, E, N, K, S):
    """a, w: tensors, or (values, scales) for NVFP4."""
    h = cudnn.create_handle()
    cudnn.set_stream(handle=h, stream=torch.cuda.current_stream().cuda_stream)
    g = cudnn.pygraph(intermediate_data_type=DT.FLOAT, compute_data_type=DT.FLOAT, handle=h)
    vp = {3: starts, 9: out}
    typ = DT.BFLOAT16 if p == "bf16" else DT.FP4_E2M1
    ta = g.tensor(name="a", dim=[1, S, K], stride=[S * K, K, 1], data_type=typ, uid=1)
    tw = g.tensor(name="w", dim=[E, K, N], stride=[N * K, 1, K], data_type=typ, uid=2)
    if p == "fp4":
        B = K // 16
        kw = dict(data_type=DT.FP8_E4M3, reordering_type=cudnn.tensor_reordering.F8_128x4)
        sa = g.tensor(name="sa", dim=[1, S, B], stride=[S * B, B, 1], uid=4, **kw)
        sw = g.tensor(name="sw", dim=[E, B, N], stride=[N * B, 1, B], uid=5, **kw)
        ta = g.block_scale_dequantize(ta, sa, block_size=[1, 16], name="da")
        tw = g.block_scale_dequantize(tw, sw, block_size=[16, 1], name="dw")
        vp.update({1: a[0], 4: a[1], 2: w[0], 5: w[1]})
    else:
        vp.update({1: a, 2: w})
    to = g.tensor(name="off", dim=[E, 1, 1], stride=[1, 1, 1], data_type=DT.INT32, uid=3)
    y = g.moe_grouped_matmul(token=ta, weight=tw, first_token_offset=to, mode=cudnn.moe_grouped_matmul_mode.NONE,
                             compute_data_type=DT.FLOAT, name="moe")
    y.set_output(True).set_data_type(DT.BFLOAT16).set_uid(9)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.B, cudnn.heur_mode.FALLBACK])
    g.check_support()
    g.build_plans(policy=cudnn.build_plan_policy.ALL)
    return h, g, vp


def compare(p, E, N, K, S, skew):
    counts = counts_for(S, E, skew)
    gen = torch.Generator("cuda").manual_seed(0)
    a = torch.randn(S, K, device="cuda", generator=gen, dtype=torch.bfloat16)
    w = torch.randn(E, N, K, device="cuda", generator=gen, dtype=torch.bfloat16) / K**0.5
    gr = bmoe.Groups(torch.tensor(counts, device="cuda"))
    want = torch.cat([x.float() @ m.float().T for x, m in zip(a.split(counts), w)])
    ours = torch.empty(S, N, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(1, S, N, device="cuda", dtype=torch.bfloat16)
    unscale = None
    if p == "fp4":
        a, w = bmoe.quantize_tokens(a, gr), bmoe.quantize_weights(w)
        ca, cw = (a.q, public_layout(a.sf, K // 16)), (w.q, public_layout(w.sf, K // 16))
        unscale = (1 / a.gscale / w.gscale).repeat_interleave(torch.tensor(counts, device="cuda"))[:, None]
    else:
        ca, cw = a, w
    err = lambda y: ((y.float() - want).norm() / want.norm()).item()  # noqa: E731
    row = dict(biggest=max(counts))
    try:
        h, g, vp = build(p, ca, cw, gr.offsets[:-1].reshape(E, 1, 1).contiguous(), out, E, N, K, S)
        n = g.get_execution_plan_count()
        ws = torch.empty(max(max(g.get_workspace_size_plan_at_index(i) for i in range(n)), 1), dtype=torch.uint8,
                         device="cuda")
        plans = []
        for i in range(n):
            ex = lambda i=i: g.execute_plan_at_index(vp, ws, i, handle=h)  # noqa: E731
            out.zero_()
            ex()
            y = out[0].float() * unscale if p == "fp4" else out[0]
            plans.append((timed(ex, 3, 10)["ms"], i, round(err(y), 4), g.get_plan_name_at_index(i)))
        plans.sort()
        good = [x for x in plans if x[2] < (0.3 if p == "fp4" else 0.02)]
        row.update(plans=n, plan_errs=[x[2] for x in plans])
        if good:
            full = [(timed(lambda: g.execute_plan_at_index(vp, ws, x[1], handle=h)), x) for x in good[:3]]
            t, x = min(full, key=lambda f: f[0]["ms"])
            row.update(cudnn=t, cudnn_err=x[2], cudnn_plan=x[3])
    except Exception as e:  # a shape cuDNN refuses is a result, not a failure of the run
        row["cudnn_error"] = f"{type(e).__name__}: {e}"[:300]
    if not bmoe.kernels():
        return row
    wsp = bmoe.Workspace()

    def run(c):
        return lambda: bmoe.grouped_gemm(a=a, w=w, groups=gr, N=N, K=K, out=ours, ws=wsp, reuse=True, **c)

    # both sides: every option briefly, then the best three properly
    short = sorted(tune.candidates(p), key=lambda c: timed(run(c), 2, 5)["ms"])[:3]
    t, best = min(((timed(run(c)), c) for c in short), key=lambda f: f[0]["ms"])
    run(best)()
    row.update(ours=t, config=best, ours_err=round(err(ours), 4))
    if "cudnn" in row:
        row["speedup"] = round(row["cudnn"]["ms"] / row["ours"]["ms"], 3)
    return row


if __name__ == "__main__":
    small = not bmoe.kernels()  # local GPU: only checks that the baseline script works
    for p in ("bf16", "fp4"):
        for E, N, K in ([(4, 512, 512)] if small else SHAPES):
            for S in (512, 4096, 16384, 65536)[:1 if small else 4]:
                for skew in (0.0, 1.2):
                    R.run(dict(p=p, E=E, N=N, K=K, S=S, skew=skew), lambda: compare(p, E, N, K, S, skew))
    print("failed rows:", R.failed)
