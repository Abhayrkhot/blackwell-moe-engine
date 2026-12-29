"""Expert parallelism on real GPUs: every GPU holds a share of the experts, NCCL sums the results. Against one GPU."""

import datetime
import json
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from bench.common import BUILD, Rows, timed
from bench.final import batch, weights
from bmoe import tune
from bmoe.moe import MoEEngine, moe_loop

SHAPES = [(128, 8, 2048, 768), (128, 4, 2880, 2880)]
TOKENS = (8, 64, 512, 2048, 8192, 32768)


def workload(shape, p, T, rank, n):
    w, b = weights(shape), batch(shape, T, False)
    E, lo = shape[0], rank * shape[0] // n
    hi = (rank + 1) * E // n
    kernel, tol = ("auto", 0.3) if p == "fp4" else ("auto-bf16", 0.02)
    part = MoEEngine(w[0][lo:hi], w[1][lo:hi], kernel, first=lo, group=dist.group.WORLD, experts=E)
    part(*b)
    part.tune(*b)
    y = part(*b).float()
    dist.barrier()
    t = timed(lambda: part(*b), 5, 25)
    part.group = None
    dist.barrier()
    alone = timed(lambda: part(*b), 5, 25)  # this GPU's share without the sum
    buf = torch.zeros(T, shape[2], device="cuda", dtype=torch.bfloat16)
    dist.barrier()
    comm = timed(lambda: dist.all_reduce(buf), 5, 25)
    every = [None] * n
    dist.all_gather_object(every, (t["ms"], alone["ms"], comm["ms"]))
    row = dict(gpus=n, ms=max(e[0] for e in every), share_ms=max(e[1] for e in every), sum_ms=max(e[2] for e in every))
    if rank == 0:  # the other GPUs wait at the barrier below
        one = MoEEngine(*w, kernel)
        one(*b)
        one.tune(*b)
        whole, want = one(*b).float(), moe_loop(*b, *w).float()
        row.update(one_ms=timed(lambda: one(*b), 5, 25)["ms"], err=round(((y - want).norm() / want.norm()).item(), 5),
                   vs_one_gpu=round(((y - whole).norm() / whole.norm()).item(), 6))
        row["speedup"] = round(row["one_ms"] / row["ms"], 3)
        row["ok"] = row["err"] < tol and row["vs_one_gpu"] < 0.01
    dist.barrier()
    return row


def main(rank, n):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29511")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=n, timeout=datetime.timedelta(seconds=60))
    R = Rows() if rank == 0 else None
    tune.PATH = tune.PATH.with_name(f"multi_{rank}.json")
    for shape in SHAPES:
        for p in ("fp4", "bf16"):
            for T in TOKENS:
                key = dict(zip(("E", "topk", "H", "I"), shape), p=p, T=T)
                skip = [rank == 0 and json.dumps([key, BUILD]) in R.done]
                dist.broadcast_object_list(skip)
                if skip[0]:
                    continue
                row = workload(shape, p, T, rank, n)
                if rank == 0:
                    R.run(key, lambda: row)
    dist.destroy_process_group()


if __name__ == "__main__":
    n = torch.cuda.device_count()
    print(torch.cuda.device_count(), "GPUs")
    mp.spawn(main, (n,), nprocs=n)
