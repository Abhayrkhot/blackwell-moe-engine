"""Qwen3-30B-A3B with this library's MoE block: perplexity, MMLU, and speed, in BF16, in NVFP4, and in NVIDIA's calibrated NVFP4."""

import functools
import math
import random

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from bench import calibrated
from bench.common import Rows, timed
from bench.qwen3 import Qwen3
from bmoe import tune

R = Rows()
tune.PATH = R.path.with_name("model_tune_cache.json")
MODES = {"bf16": "auto-bf16", "nvfp4": "auto"}
tok = Tokenizer.from_file("/models/qwen3/tokenizer.json")


@functools.lru_cache(1)
def model():
    m = Qwen3("/models/qwen3")
    for k in MODES.values():
        m.use(k)
    return m


@functools.lru_cache(1)
def wikitext():
    f = next(iter(__import__("pathlib").Path("/models/wikitext").rglob("test*.parquet")))
    ids = tok.encode("".join(pq.read_table(f)["text"].to_pylist())).ids
    return torch.tensor(ids[: len(ids) // 2048 * 2048], device="cuda").view(-1, 2048)


def nll(m, b):
    h = m(b)
    return sum(F.cross_entropy(m.logits(x[:-1]), y[1:].long(), reduction="sum").item() for x, y in zip(h, b))


@torch.no_grad()
def perplexity(mode, windows=None):
    m, w = model(), wikitext()[:windows]
    m.use(MODES.get(mode))
    per = [nll(m, b) / b[:, 1:].numel() for b in w.split(4)]
    loss = sum(p * len(b) for p, b in zip(per, w.split(4))) / len(w)
    return dict(loss=round(loss, 5), ppl=round(math.exp(loss), 4), tokens=w.numel(), windows=len(w))


@torch.no_grad()
def mmlu(mode, n=4000):
    """Zero-shot, highest of the four answer letters' logits. The same random questions for every precision."""
    m = model()
    m.use(MODES[mode])
    f = next(iter(__import__("pathlib").Path("/models/mmlu").rglob("test*.parquet")))
    rows = pq.read_table(f).to_pylist()
    rows = random.Random(0).sample(rows, n)
    text = [f"The following is a multiple choice question about {r['subject'].replace('_', ' ')}.\n\n{r['question'].strip()}\n" +
            "".join(f"{a}. {c}\n" for a, c in zip("ABCD", r["choices"])) + "Answer:" for r in rows]
    ids = [e.ids for e in tok.encode_batch(text)]
    letter = torch.tensor([tok.encode(" " + a).ids[0] for a in "ABCD"], device="cuda")
    order, right = sorted(range(n), key=lambda i: len(ids[i])), [None] * n
    at = 0
    while at < n:
        size = max(1, min(n - at, 16384 // len(ids[order[min(n - 1, at + 63)]]), 64))
        part = order[at:at + size]
        L = max(len(ids[i]) for i in part)
        b = torch.zeros(len(part), L, dtype=torch.long)
        for j, i in enumerate(part):
            b[j, : len(ids[i])] = torch.tensor(ids[i])
        last = torch.tensor([len(ids[i]) - 1 for i in part], device="cuda")
        h = m(b.cuda())[torch.arange(len(part), device="cuda"), last]
        for i, a in zip(part, m.logits(h)[:, letter].argmax(-1).tolist()):
            right[i] = a == rows[i]["answer"]
        at += size
    p = sum(right) / n
    return dict(acc=round(p, 5), stderr=round((p * (1 - p) / n) ** 0.5, 5), n=n, right="".join("01"[x] for x in right))


@torch.no_grad()
def prefill(mode):
    m, b = model(), wikitext()[:4]
    m.use(MODES[mode])
    t = timed(lambda: m(b), 2, 8)
    return dict(ms=t["ms"], tokens=b.numel(), tok_s=round(b.numel() / t["ms"] * 1e3))


@torch.no_grad()
def decode(mode, B, prompt=512, steps=32):
    """Greedy decoding with a KV cache; one decode step is one CUDA graph. The prompts are real text."""
    m = model()
    m.use(MODES[mode])
    n = prompt + steps + 8
    text = wikitext().view(-1)[: B * prompt // (B * prompt // 262144 + 1)]
    text = text.repeat(B * prompt // len(text) + 1)[: B * prompt].view(B, prompt)
    kv = m.cache(B, n)
    at = torch.arange(n, device="cuda")
    causal = (at[None] <= at[:prompt, None])[None, None]
    first = [m.logits(m([*text.split(8)][j], [c[:, j * 8:j * 8 + 8] for c in kv], at[:prompt], causal)[:, -1]).argmax(-1)
             for j in range(math.ceil(B / 8))]
    now, pos = torch.cat(first)[:, None], torch.tensor([prompt], device="cuda")

    def step():
        h = m(now, kv, pos, (at <= pos)[None, None, None])
        now.copy_(m.logits(h[:, -1]).argmax(-1)[:, None])
        pos.add_(1)

    step()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    torch.cuda.synchronize()
    out = []
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    for e in ev:
        g.replay()
        out.append(now[0].clone())
        e.record()
    torch.cuda.synchronize()
    pos.fill_(prompt)  # stay inside the cache if anything replays the graph again
    ms = ev[3].elapsed_time(ev[-1]) / (steps - 4)
    return dict(ms=round(ms, 4), tok_s=round(B / ms * 1e3), sample=tok.decode(torch.cat(out).tolist())[:160])


@torch.no_grad()
def block(mode, T):
    """The real MoE input of layer 24: time and error of one block, to compare with random data."""
    m, tap = model(), []
    m.use(MODES["bf16"])
    m(wikitext()[:4], tap=tap)
    from bmoe.moe import moe_loop

    i = 24
    b = [t[:T] for t in tap[i]]
    m.use(MODES[mode])
    want = moe_loop(*b, m.up[i], m.down[i]).float()
    err = ((m.moe[i](*b).float() - want).norm() / want.norm()).item()
    n = b[1].flatten().bincount(minlength=m.E)
    return dict(ms=timed(lambda: m.moe[i](*b))["ms"], err=round(err, 5), biggest=int(n.max()), empty=int((n == 0).sum()))


if __name__ == "__main__":
    model()
    errors = calibrated.add(model())
    MODES["calibrated"] = "calibrated"
    R.run(dict(what="weights"), lambda: errors)
    R.run(dict(what="ppl", mode="pytorch loop", windows=4), lambda: perplexity("loop", 4))
    for mode in MODES:
        R.run(dict(what="ppl", mode=mode, windows=4), lambda: perplexity(mode, 4))
        R.run(dict(what="ppl", mode=mode), lambda: perplexity(mode))
        for T in (8, 256, 8192):
            R.run(dict(what="block", mode=mode, T=T), lambda: block(mode, T))
        R.run(dict(what="prefill", mode=mode), lambda: prefill(mode))
        for B in (1, 32, 256):
            R.run(dict(what="decode", mode=mode, B=B), lambda: decode(mode, B))
    for mode in MODES:
        R.run(dict(what="mmlu", mode=mode), lambda: mmlu(mode))
    print("failed rows:", R.failed)
