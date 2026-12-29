"""Expert parallelism on several GPUs: each has its own tokens and a share of the experts. Against one GPU doing everything.

T is the total over all GPUs. The time of a configuration is that of its slowest GPU. On a GPU without NVFP4 support the multiply is
emulated and only the answers are checked.
"""

import datetime
import json
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import bmoe
from bench.common import BUILD, Rows, timed
from bench.final import batch, weights
from bmoe import tune
from bmoe.moe import MoEEngine, moe_loop
from bmoe.parallel import ExpertParallel, share_of

REAL = bmoe.arch() > 0
SHAPES = [(128, 8, 2048, 768), (128, 4, 2880, 2880)] if REAL else [(16, 4, 256, 192)]
TOKENS = (512, 2048, 8192, 32768) if REAL else (64, 512)
MODES = ("direct", "counts", "gather")


def modes():
    n = torch.cuda.device_count()
    reach = all(torch.cuda.can_device_access_peer(a, b) for a in range(n) for b in range(n) if a != b)
    return MODES if reach else MODES[1:]


def slowest(ms, n):
    every = [None] * n
    dist.all_gather_object(every, ms)
    return max(every)


def options():
    if REAL:
        return dict(kernel="auto")
    from tests.test_moe import ref_gemm

    return dict(kernel=("fp4_glu", "fp4_sum"), gemm=ref_gemm)


def workload(shape, T, rank, n):
    w, (x, ids, p) = weights(shape), batch(shape, T, False)
    E, t = shape[0], T // n
    mine = slice(rank * t, (rank + 1) * t)
    b = x[mine], ids[mine], p[mine]
    lo, hi = share_of(rank, n, E)
    want = moe_loop(x, ids, p, *w).float()
    row, first = dict(gpus=n), None
    for mode in modes():
        par = ExpertParallel(w[0][lo:hi], w[1][lo:hi], E, max_tokens=t, topk=shape[1], mode=mode, **options())
        par(*b)
        if REAL and first is None:
            par.engine.tune(x, ids, p)  # the global routing: tuning files the result under the share this GPU gets
        first = first or par
        dist.barrier()
        got = [None] * n
        y = par(*b).float()
        dist.all_gather_object(got, ((y - want[mine]).norm() / want[mine].norm()).item())
        row[mode + "_err"] = round(max(got), 5)
        dist.barrier()
        row[mode + "_ms"] = slowest(timed(lambda: par(*b), 5, 25)["ms"], n)
        if mode == "direct" and REAL:
            g, keep = torch.cuda.CUDAGraph(), []
            with torch.cuda.graph(g):
                keep.append(par(*b))
            for _ in range(200):  # races would show up as wrong answers here
                g.replay()
            dist.all_gather_object(got, ((keep[0].float() - want[mine]).norm() / want[mine].norm()).item())
            row["graph_err"] = round(max(got), 5)
            dist.barrier()
            row["graph_ms"] = slowest(timed(g.replay, 5, 25)["ms"], n)
            del g, keep
    dist.barrier()
    row["share_ms"] = slowest(timed(lambda: first.engine(x, ids, p), 5, 25)["ms"], n)  # the multiplies alone, nothing sent
    owner = torch.arange(E, device="cuda") * 0
    for r in range(n):
        owner[slice(*share_of(r, n, E))] = r
    row["gpus_per_token"] = round(torch.zeros(T, n, device="cuda").scatter_(1, owner[ids.long()], 1).sum(1).mean().item(), 3)
    if rank == 0:  # the other GPUs wait at the barrier below
        one = MoEEngine(*w, **options())
        one(x, ids, p)
        if REAL:
            one.tune(x, ids, p)
        row.update(one_err=round(((one(x, ids, p).float() - want).norm() / want.norm()).item(), 5),
                   one_ms=timed(lambda: one(x, ids, p), 5, 25)["ms"])
        if "graph_ms" in row:
            g, keep = torch.cuda.CUDAGraph(), []
            with torch.cuda.graph(g):
                keep.append(one(x, ids, p))
            row["one_graph_ms"] = timed(g.replay, 5, 25)["ms"]
            row["graph_speedup"] = round(row["one_graph_ms"] / row["graph_ms"], 3)
            assert row["graph_err"] < row["one_err"] * 1.1, f"wrong answer: {row}"
        for m in modes():
            row[m + "_speedup"] = round(row["one_ms"] / row[m + "_ms"], 3)
            assert row[m + "_err"] < row["one_err"] * 1.1, f"wrong answer: {row}"
    dist.barrier()
    return row


def main(rank, n):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29511")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=n, timeout=datetime.timedelta(seconds=60), device_id=torch.device("cuda", rank))
    R = Rows() if rank == 0 else None
    tune.PATH = tune.PATH.with_name(f"multi_{rank}.json")
    for shape in SHAPES:
        for T in TOKENS:
            key = dict(zip(("E", "topk", "H", "I"), shape), p="fp4", T=T)
            skip = [rank == 0 and json.dumps([key, BUILD]) in R.done]
            dist.broadcast_object_list(skip)
            if skip[0]:
                continue
            row = workload(shape, T, rank, n)
            if rank == 0:
                R.run(key, lambda: row)
    dist.destroy_process_group()


if __name__ == "__main__":
    n = torch.cuda.device_count()
    print(n, "GPUs; peer access:", [[int(torch.cuda.can_device_access_peer(a, b)) for b in range(n) if b != a] for a in range(n)], flush=True)
    mp.spawn(main, (n,), nprocs=n)
