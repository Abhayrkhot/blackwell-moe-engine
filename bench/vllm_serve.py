"""vLLM serving NVIDIA's Qwen3-30B-A3B-NVFP4, with its own kernels (FlashInfer, TensorRT-LLM backend) and with ours as a plugin.

Everything but the expert kernel is vLLM's in both runs: loading, attention, router, scheduling and CUDA graphs. Each run is its
own process. torch.compile is off in both, to keep start-up short; decode steps run as whole CUDA graphs.
"""

import math
import os
import pathlib
import statistics
import subprocess
import sys
import time

import torch

from bench.common import Rows

MODEL = "/models/qwen3-nvfp4"
SIZES = [1, 8, 32, 128, 256]


def text(rows, n):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    f = next(iter(pathlib.Path("/models/wikitext").rglob("test*.parquet")))
    ids = Tokenizer.from_file("/models/qwen3/tokenizer.json").encode("".join(pq.read_table(f)["text"].to_pylist())).ids
    ids = ids[: len(ids) // n * n]
    rows = rows or len(ids) // n
    return [dict(prompt_token_ids=[ids[(i * n + j) % len(ids)] for j in range(n)]) for i in range(rows)]


def main(kernels):
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", BMOE_VLLM=str(int(kernels == "bmoe")), HF_HUB_OFFLINE="1",
                      BMOE_TUNE_CACHE=str(R.path.with_name("vllm_tune_cache.json")), VLLM_NO_USAGE_STATS="1")
    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(MODEL, max_model_len=4096, max_num_batched_tokens=8192, max_num_seqs=256, enable_prefix_caching=False, seed=0,
              kv_cache_memory_bytes=48 << 30, compilation_config=dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=SIZES))
    from bmoe import vllm_plugin

    layers = len(vllm_plugin.engines)
    assert layers == (48 if kernels == "bmoe" else 0), f"{layers} layers run on our kernels"
    print("engine ready after", round(time.time() - t0), "s;", layers, "layers on bmoe", flush=True)

    def go(prompts, **kw):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = llm.generate(prompts, SamplingParams(temperature=0, ignore_eos=True, detokenize=False, **kw), use_tqdm=False)
        return time.perf_counter() - t, out

    def speed(n, prompt, steps=128, reps=3):
        """Time to the first token of all n requests, and each later step. Medians of three."""
        b = text(n, prompt)
        go(b, max_tokens=4)
        first = statistics.median(go(b, max_tokens=1)[0] for _ in range(reps))
        every = statistics.median(go(b, max_tokens=steps + 1)[0] for _ in range(reps))
        step = (every - first) / steps
        return dict(prefill_ms=round(first * 1e3, 2), prefill_tok_s=round(n * prompt / first), step_ms=round(step * 1e3, 4),
                    decode_tok_s=round(n / step), layers=layers)

    def ppl():
        _, out = go(text(None, 2048), max_tokens=1, prompt_logprobs=0)
        lp = [next(iter(d.values())).logprob for o in out for d in o.prompt_logprobs[1:]]
        return dict(loss=round(-sum(lp) / len(lp), 5), ppl=round(math.exp(-sum(lp) / len(lp)), 4), tokens=len(lp))

    def greedy():
        """How long 64 greedy answers stay token for token equal to vLLM's own."""
        mine = torch.tensor([list(o.outputs[0].token_ids) for o in go(text(64, 256), max_tokens=64)[1]])
        f = R.path.with_name("vllm_greedy.pt")
        if kernels == "vllm":
            torch.save(mine, f)
        eq = (mine == torch.load(f)).int()
        return dict(first_token=round(eq[:, 0].float().mean().item(), 4), same_prefix=round(eq.cumprod(1).sum(1).float().mean().item(), 1), of=64)

    for n, prompt in ((1, 512), (32, 512), (256, 512)):
        R.run(dict(kernels=kernels, what="speed", n=n, prompt=prompt), lambda: speed(n, prompt))
    R.run(dict(kernels=kernels, what="ppl"), ppl)
    R.run(dict(kernels=kernels, what="greedy"), greedy)


if __name__ == "__main__":
    R = Rows()
    if "--kernels" in sys.argv:
        main(sys.argv[sys.argv.index("--kernels") + 1])
    else:
        t0 = time.time()
        only = [sys.argv[sys.argv.index("--only") + 1]] if "--only" in sys.argv else ["vllm", "bmoe"]
        for k in only:
            left = R.args.deadline - (time.time() - t0)
            subprocess.run([sys.executable, "-m", "bench.vllm_serve", "--out", str(R.path), "--deadline", str(left), "--kernels", k],
                           check=True, timeout=left)
