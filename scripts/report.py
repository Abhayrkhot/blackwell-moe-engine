"""Write docs/RESULTS.md and its plots from results/*.jsonl. With --check, only verify that the tables are current."""

import collections
import json
import math
import pathlib
import statistics as st
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


FI = "0.7.8"


def load(stage):
    """Rows of the last build that ran this stage."""
    rows = [json.loads(x) for x in (ROOT / f"results/{stage}.jsonl").read_text().splitlines()]
    return [r for r in rows if r["build"] == rows[-1]["build"] and "error" not in r]


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---:|" * len(head)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def us(ms):
    return f"{ms * 1e3:.0f}"


def span(v):
    return f"{min(v):.2f}x to {max(v):.2f}x, median {st.median(v):.2f}x"


def model():
    m = {(r["key"]["what"], r["key"].get("mode"), r["key"].get("T") or r["key"].get("B") or r["key"].get("windows")): r for r in load("model")}
    get = lambda what, f, n=None: [m[what, p, n][f] for p in ("bf16", "nvfp4", "calibrated")]  # noqa: E731
    rows = [["perplexity, WikiText-2 test", *(f"{v:.3f}" for v in get("ppl", "ppl"))],
            ["MMLU, zero-shot, 4,000 questions", *(f"{v * 100:.1f}%" for v in get("mmlu", "acc"))]]
    rows += [[f"MoE block, layer 24, {T:,} real tokens, us", *map(us, get("block", "ms", T))] for T in (8, 256, 8192)]
    rows += [["whole model, prefill, tokens/s", *(f"{v:,}" for v in get("prefill", "tok_s"))]]
    rows += [[f"whole model, decode, batch {B}, tokens/s", *(f"{v:,}" for v in get("decode", "tok_s", B))] for B in (1, 32, 256)]
    a, b, c = get("mmlu", "right")
    differ = lambda a, b: (sum(x > y for x, y in zip(a, b)), sum(x < y for x, y in zip(a, b)))  # noqa: E731
    return m, rows, *differ(a, b), differ(b, c)


def serving():
    """vLLM's own kernels, and the newest run with ours."""
    r = [json.loads(x) for x in (ROOT / "results/vllm_serve.jsonl").read_text().splitlines()]
    r = {(x["key"]["kernels"], x["key"]["what"], x["key"].get("n")): x for x in r if "error" not in x}  # later rows replace earlier ones
    both = lambda what, f, n=None: [r[k, what, n][f] for k in ("vllm", "bmoe")]  # noqa: E731
    rows, ratio = [], {}
    for f, name in (("prefill_tok_s", "prefill, 512-token prompts, tokens/s"), ("decode_tok_s", "decode, tokens/s"), ("step_ms", "decode step, ms")):
        for n in (1, 32, 256):
            a, b = both("speed", f, n)
            ratio[f, n] = b / a if f != "step_ms" else a / b
            rows.append([name, n, f"{a:,}", f"{b:,}", f"{ratio[f, n]:.2f}x"])
    return r, rows, ratio


def blocks(stage="final"):
    g = collections.defaultdict(list)
    for r in load(stage):
        k = r["key"]
        g[k["E"], k["topk"], k["H"], k["I"], k["T"], k["skew"]].append(r)
    mean = lambda rs, *p: st.mean(r[p[0]][p[1]] if len(p) > 1 else r[p[0]] for r in rs)  # noqa: E731
    return {k: dict(loop=mean(v, "loop"), biggest=v[0]["biggest"],
                    **{f"{p}_{m}": mean(v, p, m) for p in ("bf16", "fp4") for m in ("ms", "graph_ms", "host", "graph_host", "err")})
            for k, v in g.items()}


def build():
    b, c, a, t, p = blocks(), load("vs_cudnn"), load("anatomy"), load("tune"), load("parts")
    loop = [v["loop"] / v["fp4_ms"] for v in b.values()]
    bf = [r["cudnn"]["ms"] / r["ours"]["ms"] for r in c if r["key"]["p"] == "bf16"]
    big = [r["cudnn"]["ms"] / r["ours"]["ms"] for r in c if r["key"]["p"] == "fp4" and r["key"]["S"] == 65536]
    tests = [r for r in load("suite")][-1]
    warm = {(r["key"]["p"], r["key"]["S"], r["key"]["K"]): {} for r in a if "who" in r["key"]}
    every = [json.loads(x) for x in (ROOT / "results/anatomy.jsonl").read_text().splitlines()]
    for r in every:  # cuDNN does not depend on our build, so its rows come from the first run
        k = r["key"]
        if "who" in k and (k["who"] == "cudnn" or r["build"] == a[-1]["build"]):
            warm[k["p"], k["S"], k["K"]][k["who"]] = min(v for n, v in r.items() if n not in ("key", "build", "row_s"))
    gain, loss, secs = collections.defaultdict(list), [], []
    for r in t:
        for s in ("0.0", "0.8", "1.2"):
            gain[r["key"]["p"]].append(r[s]["default_ms"] / r[s]["ms"])
            loss.append(r[s]["balanced_choice_loss"])
            secs.append(r[s]["tune_s"])
    m, model_rows, lost, won, (clost, cwon) = model()
    sv, serve_rows, sr = serving()
    pre, dec = ([sr[f, n] for n in (1, 32, 256)] for f in ("prefill_tok_s", "decode_tok_s"))
    ppl = [m["ppl", x, None]["ppl"] for x in ("bf16", "nvfp4", "calibrated")]
    acc, werr = [m["mmlu", x, None]["acc"] * 100 for x in ("bf16", "nvfp4", "calibrated")], m["weights", None, None]["weight_error"]
    real = m["block", "bf16", 8192]["ms"] / m["block", "nvfp4", 8192]["ms"]
    whole = [m[w, "nvfp4", n]["tok_s"] / m[w, "bf16", n]["tok_s"] for w, n in (("prefill", None), ("decode", 1), ("decode", 32), ("decode", 256))]
    host = {n: st.median(r[n]["host"] for r in load("vs_flashinfer") if n in r and r["key"]["p"] == "fp4") * 1e3 for n in ("ours", "cutlass", "trtllm")}
    fi, side = sorted(load("vs_flashinfer"), key=lambda r: (-r["key"]["E"], r["key"]["p"] == "bf16", r["key"]["T"])), ("cutlass", "trtllm")
    best = lambda r, f: min(r[n][f] for n in side if n in r) / r["ours"][f]  # noqa: E731
    fig = {(q, f): [best(r, f) for r in fi if r["key"]["p"] == q] for q in ("fp4", "bf16") for f in ("graph_ms", "ms")}
    fsize = {big: [best(r, "graph_ms") for r in fi if r["key"]["p"] == "fp4" and (r["key"]["T"] >= 2048) == big] for big in (False, True)}
    at = {(r["key"]["p"], *(r["key"][x] for x in ("E", "T", "skew"))): r["ours"]["graph_ms"] for r in fi}
    now = [v / at["fp4", *k[1:]] for k, v in at.items() if k[0] == "bf16"]
    multi, b200 = [r for n in (4, 8) for r in load(f"multi_b300x{n}")], blocks("final_b200")
    mx = {n: [r["graph_speedup"] for r in multi if r["gpus"] == n] for n in (4, 8)}
    big = [r[k] for r in multi if r["gpus"] == 8 and r["key"]["T"] == 32768 for k in ("share_ms", "direct_ms")]
    mg, mc = ([r[f"{x}_ms"] / r["direct_ms"] for r in multi] for x in ("gather", "counts"))
    r200 = [v["bf16_graph_ms"] / v["fp4_graph_ms"] for v in b200.values()]
    slow = [b200[k]["fp4_graph_ms"] / b[k]["fp4_graph_ms"] for k in b200]
    t200 = load("suite_b200")[-1]
    small = [r["cudnn"]["ms"] / r["ours"]["ms"] for r in c if r["key"]["p"] == "fp4" and r["key"]["S"] == 512]
    stages = ["route", "gather", "gemm_up", "swiglu", "gemm_down", "combine"]
    part = []
    for r in p:
        if r["key"]["kernel"] == "auto" and r["key"]["E"] == 64:
            v = {s: next(x for n, x in r.items() if n.startswith(s)) for s in stages}
            part.append([r["key"]["T"], *(f"{v[s]:.0f}" for s in stages), f"{math.fsum(v.values()):.0f}"])
    return f"""# Results

Generated by `scripts/report.py` from `results/*.jsonl`. One NVIDIA B300 SXM6 (compute capability 10.3, 148 SMs) on
Modal, PyTorch 2.14.1, CUDA 13.0 runtime, CUTLASS 4.9.1, cuDNN 9.24. Times are GPU times from CUDA events, medians,
with the L2 cache flushed before every call unless a table says warm. Except for the real model,
weights and tokens are random Gaussian.

## Summary

- **NVFP4 against BF16, complete MoE block, {len(now)} workloads:** {span(now)}, both from this library, as CUDA graphs.
- **Against a per-expert PyTorch BF16 loop:** {min(loop):.0f}x to {max(loop):.0f}x. That loop is limited by launching many small
  operations, so this mostly measures batching. Measured before the fused output stages.
- **Against FlashInfer {FI}'s fused MoE operations, NVFP4:** {span(fsize[True])} from 2,048 tokens up, and
  {span(fsize[False])} below that, where FlashInfer is faster. This is against its best backend (TensorRT-LLM
  kernels), as CUDA graphs. Over all sizes the median is {st.median(fig["fp4", "graph_ms"]):.2f}x; before the fused output stages it was 0.76x. In BF16: {span(fig["bf16", "graph_ms"])}.
- **Inside vLLM 0.36, Qwen3-30B-A3B-NVFP4:** with this library as a plugin, prefill is {min(pre):.2f}x to {max(pre):.2f}x as fast as with vLLM's own kernels, but
  decode only {min(dec):.2f}x to {max(dec):.2f}x. Perplexity is the same ({sv["bmoe", "ppl", None]["ppl"]:.2f} against {sv["vllm", "ppl", None]["ppl"]:.2f}).
- **Several B300s, each with its own tokens and a share of the experts:** {span(mx[4])} on four GPUs and {span(mx[8])} on eight, against one.
- **Real model, Qwen3-30B-A3B:** perplexity {ppl[0]:.2f} in BF16 and {ppl[1]:.2f} in NVFP4 (+{(ppl[1] / ppl[0] - 1) * 100:.1f}%). One MoE block on 8,192 real tokens is
  {real:.2f}x faster in NVFP4. The whole model gains {min(whole) * 100 - 100:.0f}% to {max(whole) * 100 - 100:.0f}%, because most of its time is outside the MoE blocks.
- **NVIDIA's calibrated weights** give the same quality as plain rounding: perplexity {ppl[2]:.2f} against {ppl[1]:.2f}, MMLU {acc[2]:.1f}% against {acc[1]:.1f}%.
- **Against cuDNN's grouped matmul, NVFP4:** {min(small):.2f}x to {max(small):.2f}x on the smallest batches and {min(big):.2f}x to {max(big):.2f}x at 65,536 token
  rows. In BF16 cuDNN is faster in most cases ({min(bf):.2f}x to {max(bf):.2f}x). An earlier version of this page was wrong here, see the
  correction below.
- **B200 (measured before the fused output stages):** the same code runs there. As CUDA graphs, NVFP4 is {min(r200):.2f}x to {max(r200):.2f}x the speed of BF16, median {st.median(r200):.2f}x.
- **Accuracy on random data:** {b[next(iter(b))]["fp4_err"]:.2f} relative error of the block output in NVFP4 against BF16's {b[next(iter(b))]["bf16_err"]:.3f}. Random Gaussian
  weights are a hard case for 4 bits.
- **Tests:** {tests["passed"]} passed on the B300. The last B200 run, {t200["passed"]} passed, was before the fused output stages. Compute Sanitizer: no findings in this library's kernels.

## Complete block

Route, quantize, up/gate GEMM, SwiGLU, down GEMM, weighted sum. Both precisions use the same fused stages and were
tuned on the same routing. Mean of two runs. Skewed routing: expert popularity falls like 1 / rank.

**These two tables are older than the rest of the page.** They were measured before SwiGLU and the final sum moved into the multiplies, which
made the NVFP4 block up to 1.5x faster at 8,192 tokens. Current NVFP4 and BF16 times are in the FlashInfer table below.

{table(["experts", "top-k", "hidden", "inner", "tokens", "routing", "BF16 us", "NVFP4 us", "speedup", "BF16 graph", "NVFP4 graph", "graph speedup", "PyTorch loop us"],
       [[k[0], k[1], k[2], k[3], k[4], "skewed" if k[5] else "even", us(v["bf16_ms"]), us(v["fp4_ms"]), f"{v['bf16_ms'] / v['fp4_ms']:.2f}x",
         us(v["bf16_graph_ms"]), us(v["fp4_graph_ms"]), f"{v['bf16_graph_ms'] / v['fp4_graph_ms']:.2f}x", us(v["loop"])] for k, v in b.items()])}

Host time to submit one NVFP4 block: {st.median(v["fp4_host"] for v in b.values()) * 1e3:.0f} us eager, {st.median(v["fp4_graph_host"] for v in b.values()) * 1e3:.0f} us as a graph (medians).

Where the time goes (NVFP4, 64 experts, top-8, hidden 2048, inner 1024; each stage timed alone, us):

{table(["tokens", *stages, "sum"], part)}

## Real model

Qwen3-30B-A3B (48 layers, 128 experts, top-8, hidden 2048, inner 768) with every MoE block replaced by this library's. The
rest of the model is plain PyTorch in BF16 in all columns. "NVFP4" rounds the BF16 weights directly. "NVIDIA"
uses the expert weights of `nvidia/Qwen3-30B-A3B-NVFP4` as they are; the rest of the model and the token quantization are the same as in the NVFP4 column.

{table(["", "BF16", "NVFP4", "NVIDIA"], model_rows)}

- Perplexity: {m["ppl", "bf16", None]["tokens"]:,} tokens in windows of 2,048. On the first four windows a plain PyTorch loop over the experts gives
  {m["ppl", "pytorch loop", 4]["ppl"]:.3f} and this library's BF16 block {m["ppl", "bf16", 4]["ppl"]:.3f}, so the block is wired up correctly.
- NVIDIA's weights are not closer to the BF16 weights than plain rounding: the relative error is {werr["up"]["nvidia"]:.4f} against {werr["up"]["ours"]:.4f}. On MMLU,
  {clost} questions were right only with plain rounding and {cwon} only with NVIDIA's weights, no significant difference. That checkpoint's
  calibration went into activation scales, which this library does not need: it picks a scale per token at run time.
- MMLU, BF16 against NVFP4: the same questions for both. {lost} were right only in BF16 and {won} only in NVFP4 (z = {(lost - won) / (lost + won) ** 0.5:.1f}), so the loss is small but
  probably real.
- Routing in layer 24 is about as uneven as the skewed synthetic case: {m["block", "nvfp4", 8192]["biggest"]:,} of 8,192 tokens use the busiest expert.
- The whole model gains little because the simple attention code around the block takes most of the time. These throughputs
  are not comparable with a serving engine's.

## Inside vLLM

vLLM 0.36.0 serving `nvidia/Qwen3-30B-A3B-NVFP4` on one B300. `bmoe/vllm_plugin.py` replaces the expert kernel of all 48 layers; loading, attention,
scheduling, graph capture and sampling stay vLLM's. The baseline is vLLM's own choice, FlashInfer's TensorRT-LLM kernels, after its autotuner has run.

{table(["", "requests", "vLLM's kernels", "ours", "ours vs vLLM's"], serve_rows)}

- Quality: perplexity on WikiText-2 is {sv["vllm", "ppl", None]["ppl"]:.3f} with vLLM's kernels and {sv["bmoe", "ppl", None]["ppl"]:.3f} with ours. The first greedy token agrees on {sv["bmoe", "greedy", None]["first_token"] * 100:.0f}% of 64 prompts; after that
  answers drift apart, as the two round tokens differently.
- Decode is slower by {(sv["bmoe", "speed", 1]["step_ms"] - sv["vllm", "speed", 1]["step_ms"]) / 48 * 1e3:.0f} us per layer at one request. The FlashInfer benchmark below explains about a third of that. The rest is unexplained; one guess is that
  larger kernels must be fetched again after the attention kernels ran.
- Prefill ran eagerly, where this library's shorter host time helps. torch.compile was off in both. The two runs were on different machines of the same
  type, once each, so small differences mean little.

## Against FlashInfer

![Block time](block.png)

FlashInfer {FI}, both of its NVFP4 backends, tuned by its own autotuner at exactly these batch sizes, on the same tokens, routing and
weights, in the same process. It is given the ideal activation scales for each batch and not charged for finding them; this
library computes a scale per token inside the measured time. Errors against the BF16 loop agree. Even routing shown; ratios
are the best FlashInfer time over ours, so below 1.00x FlashInfer is faster.

{table(["precision", "experts", "hidden", "inner", "tokens", "FlashInfer CUTLASS us", "FlashInfer TensorRT-LLM us", "ours us", "ratio, graph", "ratio, eager"],
       [[r["key"]["p"].replace("fp4", "NVFP4").replace("bf16", "BF16"), r["key"]["E"], r["key"]["H"], r["key"]["I"], r["key"]["T"],
         us(r["cutlass"]["graph_ms"]), us(r["trtllm"]["graph_ms"]) if "trtllm" in r else "", us(r["ours"]["graph_ms"]),
         f"{best(r, 'graph_ms'):.2f}x", f"{best(r, 'ms'):.2f}x"] for r in fi if not r["key"]["skew"]])}

Times are CUDA graph replays. Called eagerly from Python, the NVFP4 ratio is {span(fig["fp4", "ms"])}. That is not a
kernel advantage: submitting one call takes FlashInfer's TensorRT-LLM path {host["trtllm"]:.0f} us of host time, its CUTLASS path {host["cutlass"]:.0f} us and
this library {host["ours"]:.0f} us. A serving engine that captures graphs sees the graph column.

## GEMM only, against cuDNN

**Correction.** Until 2026-12-29 this page said cuDNN was up to 1.45x faster on small NVFP4 batches. Most of that was a mistake in the
benchmark: it recomputed a scale factor inside our timed region, about 10 us per call. The table below has that removed. New
kernels with a shorter K tile (256 instead of 768, `fp4_k256_*`) closed most of what remained.

Both sides get every option they offer (all cuDNN plans; all our kernels and cluster shapes), then the best three are
timed properly. cuDNN gets the same quantized values and scales, and the outputs agree
(error against FP32 is the same to three digits). Above 1.00x our kernel is faster.

![Against cuDNN](cudnn.png)

{table(["precision", "experts", "N", "K", "token rows", "routing", "cuDNN us", "ours us", "ours vs cuDNN", "our kernel"],
       [[r["key"]["p"].replace("fp4", "NVFP4").replace("bf16", "BF16"), r["key"]["E"], r["key"]["N"], r["key"]["K"], r["key"]["S"],
         "skewed" if r["key"]["skew"] else "even", us(r["cudnn"]["ms"]), us(r["ours"]["ms"]), f"{r['cudnn']['ms'] / r['ours']['ms']:.2f}x",
         r["config"]["kernel"]] for r in c])}

Warm cache (no flush between calls), 64 experts, N 2048, even routing:

{table(["precision", "token rows", "K", "cuDNN us", "ours us", "ours vs cuDNN"],
       [[k[0].replace("fp4", "NVFP4").replace("bf16", "BF16"), k[1], k[2], v["cudnn"], v["ours"], f"{v['cudnn'] / v['ours']:.2f}x"] for k, v in warm.items() if k[2] >= 1024])}

## Several GPUs

`bmoe/parallel.py`: every B300 has its own tokens and an equal share of the experts, NVFP4, 128 experts, even routing. `tokens` counts all GPUs
together. Three ways to move the data, all checked against one GPU's answer:

- **direct**: kernels store each token straight into the memory of the GPUs that own one of its experts, and partial sums the same way back. The GPUs
  signal each other through flags in GPU memory. Nothing waits for the host, so the whole exchange fits in a CUDA graph.
- **NCCL all-to-all**: sends exactly the rows needed too, but the host has to learn the counts first.
- **NCCL gather**: every GPU gets every token (all-gather), sums come back by reduce-scatter.

{table(["GPUs", "top-k", "hidden", "inner", "tokens", "GPUs per token", "one GPU, graph us", "direct, graph us", "speedup", "one GPU us", "direct us", "NCCL gather us", "NCCL all-to-all us"],
       [[r["gpus"], r["key"]["topk"], r["key"]["H"], r["key"]["I"], r["key"]["T"], f"{r['gpus_per_token']:.1f}", us(r["one_graph_ms"]), us(r["graph_ms"]),
         f"{r['graph_speedup']:.2f}x", us(r["one_ms"]), us(r["direct_ms"]), us(r["gather_ms"]), us(r["counts_ms"])] for r in multi])}

- Called eagerly, direct is {span(mg)} as fast as NCCL gather, and {span(mc)} as fast as NCCL all-to-all. NCCL was not measured inside graphs.
- With 8 experts per token, a token needs 3.6 of four GPUs or 5.3 of eight, so all-to-all saves little traffic. With 4 it needs 2.7 or 3.3.
- Scaling is far from linear. On eight GPUs at 32,768 tokens the multiplies alone take {us(big[0])} of {us(big[1])} us (top-8) and {us(big[2])} of {us(big[3])} us (top-4),
  called eagerly; the rest is moving, sorting and adding data.
- An earlier version, where every GPU gets all tokens, reached a median of 1.18x on two GPUs.

## B200

Measured before the fused output stages, and not repeated since. Same source, same tests, other kernels: the B300-only NVFP4 instructions do not exist there. The NVFP4 block takes {min(slow):.2f}x to
{max(slow):.2f}x the time it takes on a B300, median {st.median(slow):.2f}x. Times are CUDA graph replays, because the two machines have
different host CPUs. One run; even routing shown.

{table(["experts", "hidden", "inner", "tokens", "BF16 us", "NVFP4 us", "speedup"],
       [[k[0], k[2], k[3], k[4], us(v["bf16_graph_ms"]), us(v["fp4_graph_ms"]), f"{v['bf16_graph_ms'] / v['fp4_graph_ms']:.2f}x"] for k, v in b200.items() if not k[5]])}

## Memory and synchronization checks

Compute Sanitizer on the B300, with `memcheck`, `synccheck` and `racecheck`, over every NVFP4 and BF16 kernel, the row kernels and the
complete block, with each of the fused output stages: no findings. Each tool was first shown to catch a bug planted for it. `memcheck` cannot see writes made
through TMA, so for those kernels a test puts guard rows around the output instead.

## Autotuner

{len(gain["fp4"]) + len(gain["bf16"])} workloads (three shapes, four sizes, three routing distributions, two precisions).

- Tuned against the built-in rule of thumb: median {st.median(gain["fp4"]):.3f}x and at most {max(gain["fp4"]):.2f}x in NVFP4, {st.median(gain["bf16"]):.3f}x and {max(gain["bf16"]):.2f}x in BF16. The rule
  was written from measurements of these same shapes, so this says little about other shapes.
- Tuning one GEMM takes {st.median(secs) * 1e3:.0f} ms (median), {max(secs):.1f} s for the first in a process. Choices are cached on disk.
- A choice tuned on even routing and used on skewed routing usually costs nothing, but {max(loss) * 100:.0f}% in the worst case.
"""


def plots():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid, blue, orange = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": grid, "text.color": ink, "axes.labelcolor": soft,
                         "xtick.color": soft, "ytick.color": soft, "axes.spines.top": False, "axes.spines.right": False})

    def panel(ax, title, x, series, log):
        for name, color, y in series:
            ax.plot(range(len(x)), y, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=name, zorder=3)
        ax.set_xticks(range(len(x)), [f"{v:,}" for v in x])
        ax.set_title(title, loc="left", fontsize=10, color=ink)
        ax.grid(axis="y", color=grid, lw=1)
        ax.tick_params(length=0)
        if log:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
            ax.yaxis.set_minor_formatter(lambda v, _: "")
            ax.set_yticks([50, 100, 200, 500, 1000, 2000])

    def save(fig, axes, name, title):
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(ROOT / f"docs/{name}.png", dpi=150)

    b = {(*(r["key"][x] for x in ("E", "topk", "H", "I", "T")), r["key"]["p"]): r for r in load("vs_flashinfer") if not r["key"]["skew"]}
    shapes = list(dict.fromkeys(k[:4] for k in b))
    T = sorted({k[4] for k in b})
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for x, s in zip(ax, shapes):
        x.plot(range(len(T)), [min(b[(*s, v, "fp4")][k]["graph_ms"] for k in ("cutlass", "trtllm")) * 1e3 for v in T],
               color=soft, lw=1.5, ls=(0, (6, 4)), label="NVFP4, FlashInfer's best", zorder=4)
        panel(x, f"{s[0]} experts, top-{s[1]}, {s[2]} x {s[3]}", T,
              [(n, col, [b[(*s, v, p)]["ours"]["graph_ms"] * 1e3 for v in T]) for n, col, p in (("BF16, ours", orange, "bf16"), ("NVFP4, ours", blue, "fp4"))], True)
        x.set_xlabel("tokens")
    ax[0].set_ylabel("us, log scale")
    save(fig, ax, "block", "Complete MoE block on a B300, CUDA graph replay, even routing")

    c = {(r["key"]["p"], r["key"]["E"], r["key"]["N"], r["key"]["K"], r["key"]["S"]): r["cudnn"]["ms"] / r["ours"]["ms"]
         for r in load("vs_cudnn") if not r["key"]["skew"]}
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    S = sorted({k[4] for k in c})
    for x, s in zip(ax, dict.fromkeys(k[1:4] for k in c)):
        x.axhline(1, color=soft, lw=1.5, ls=(0, (6, 4)))
        panel(x, f"{s[0]} experts, {s[1]} x {s[2]}", S,
              [(n, col, [c[(p, *s, v)] for v in S]) for n, col, p in (("BF16", orange, "bf16"), ("NVFP4", blue, "fp4"))], False)
        x.set_xlabel("token rows")
    ax[0].set_ylabel("cuDNN time / our time")
    ax[0].text(3, 1.005, "level with cuDNN", color=soft, fontsize=9, va="bottom", ha="right")
    save(fig, ax, "cudnn", "Grouped GEMM against cuDNN, cold cache, even routing (higher: ours is faster)")


out = ROOT / "docs/RESULTS.md"
if "--check" in sys.argv:
    sys.exit(0 if out.read_text() == build() else "docs/RESULTS.md is stale: run scripts/report.py")
out.write_text(build())
plots()
