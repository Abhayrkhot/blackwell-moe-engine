"""Expert parallelism over the GPUs of one machine: every GPU has its own tokens and a share of the experts."""

from __future__ import annotations

import torch
import torch.distributed as dist

from . import _C
from .moe import MoEEngine


def share_of(rank, n, E):
    """Experts [lo, hi) that GPU `rank` of `n` holds."""
    return rank * E // n, (rank + 1) * E // n


class ExpertParallel:
    """y = block(x) for this GPU's own tokens x [T, H]; the same T on every GPU of `group`, at most max_tokens.

    w_up and w_down hold this GPU's experts only, see share_of. How tokens reach the experts, and partial sums come back:
      direct   kernels store each row straight into the memory of the GPUs that need it. No row travels in vain and the host never
               waits. The GPUs tell each other when their stores are done through flags in GPU memory, so a call can be captured in a CUDA graph (every
               GPU then has to replay its graph equally often). They must reach each other's memory (NVLink or PCIe peer access).
      counts   NCCL all-to-all of exactly the rows needed. The host has to learn the counts first, so it waits for the GPU.
      gather   every GPU gets every token (all-gather), and the sums come back with a reduce-scatter. The simple baseline.
    """

    def __init__(self, w_up, w_down, experts, group=None, max_tokens=8192, topk=8, mode="direct", **engine):
        self.group = group or dist.group.WORLD
        self.me, self.n = dist.get_rank(self.group), dist.get_world_size(self.group)
        self.E, self.mode, self.max = experts, mode, max_tokens
        lo, hi = share_of(self.me, self.n, experts)
        self.engine = MoEEngine(w_up, w_down, first=lo, experts=experts, **engine)
        if self.engine.E != hi - lo:
            raise ValueError(f"GPU {self.me} of {self.n} holds experts {lo} to {hi - 1}, got weights for {self.engine.E}")
        dev, H = w_up.device, self.engine.H
        self.owner = torch.empty(experts, dtype=torch.int32, device=dev)
        for r in range(self.n):
            self.owner[slice(*share_of(r, self.n, experts))] = r
        if mode == "direct":
            n, pairs = self.n, max_tokens * topk
            # tokens arriving from every GPU, partial sums coming home from every GPU, everyone's ids and weights, flags of two fences
            shapes = (n, max_tokens, H), (n, max_tokens, H), (2, n * pairs), (2, n)
            self.box = [torch.zeros(s, dtype=torch.int32 if len(s) == 2 else torch.bfloat16, device=dev) for s in shapes]
            torch.cuda.synchronize(dev)
            boxes = [None] * self.n
            dist.all_gather_object(boxes, (dev.index, [t.untyped_storage()._share_cuda_()[1:4:2] for t in self.box]), self.group)
            for r, (d, _) in enumerate(boxes):
                if r != self.me and not torch.cuda.can_device_access_peer(dev, d):
                    raise RuntimeError(f"GPU {self.me} cannot reach the memory of GPU {r}; use mode='counts'")
            with torch.cuda.device(dev):
                self.boxes = [self.box if r == self.me else [_C.open_peer(h, o, s, len(s) == 2) for (h, o), s in zip(b, shapes)]
                              for r, (_, b) in enumerate(boxes)]
            dist.barrier(self.group)

    def __call__(self, x, ids, probs):
        if len(x) > self.max:
            raise ValueError(f"{len(x)} tokens, but max_tokens is {self.max}")
        return getattr(self, "_" + self.mode)(x.contiguous(), ids.to(torch.int32).contiguous(), probs.float().contiguous())

    def _everyone(self, t):
        out = t.new_empty(self.n * len(t), *t.shape[1:])
        dist.all_gather_into_tensor(out, t, self.group)
        return out

    def _routing(self, ids, probs):
        both = self._everyone(torch.stack((ids, probs.view(torch.int32)), 1))
        return both[:, 0].contiguous(), both[:, 1].contiguous().view(torch.float32)

    def _direct(self, x, ids, probs):
        (T, H), (_, k), me, n = x.shape, ids.shape, self.me, self.n
        if T * k * n > self.box[2].shape[1]:
            raise ValueError(f"{k} experts per token, but topk is smaller")
        # buffers are packed for the current T: what comes from GPU g starts at row g * T
        rows = lambda box, g: box.view(-1, H)[g * T : (g + 1) * T]  # noqa: E731
        gap = self.box[2].shape[1]
        _C.push_tokens(x, ids, probs, self.owner, [rows(b[0], me) for b in self.boxes], [b[2].view(-1)[me * T * k :] for b in self.boxes], gap)
        _C.fence([b[3][0] for b in self.boxes], me)  # everyone's tokens are here
        ids_all, p_all = (self.box[2][i, : n * T * k].view(n * T, k) for i in (0, 1))
        y = self.engine(self.box[0].view(-1, H)[: n * T], ids_all, p_all.view(torch.float32))
        _C.push_sums(y, ids_all, self.owner, [None if g == me else rows(b[1], me) for g, b in enumerate(self.boxes)], me)
        _C.fence([b[3][1] for b in self.boxes], me)  # everyone's partial sums are here
        out = torch.empty_like(x)
        _C.sum_shares([y[me * T : (me + 1) * T] if g == me else rows(self.box[1], g) for g in range(n)], ids, self.owner, out)
        return out

    def _counts(self, x, ids, probs):
        T, k = ids.shape
        need = torch.zeros(T, self.n, dtype=torch.bool, device=x.device).scatter_(1, self.owner[ids.long()].long(), True)
        sent = need.sum(0)
        got = torch.empty_like(sent)
        dist.all_to_all_single(got, sent, group=self.group)
        sent, got = torch.stack((sent, got)).tolist()  # the host waits here
        rows = torch.nonzero(need.T, as_tuple=True)[1]

        def swap(t, a, b):
            out = t.new_empty(sum(b), *t.shape[1:])
            dist.all_to_all_single(out, t, b, a, group=self.group)
            return out

        route = swap(torch.cat((ids, probs.view(torch.int32)), 1)[rows], sent, got)
        y = self.engine(swap(x[rows], sent, got), route[:, :k], route[:, k:].contiguous().view(torch.float32))
        back = swap(y, got, sent)
        return torch.zeros(T, x.shape[1], device=x.device, dtype=torch.float32).index_add_(0, rows, back.float()).bfloat16()

    def _gather(self, x, ids, probs):
        y = self.engine(self._everyone(x), *self._routing(ids, probs))
        out = torch.empty_like(x)
        dist.reduce_scatter_tensor(out, y, group=self.group)
        return out
