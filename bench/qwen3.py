"""A small Qwen3-MoE forward pass around bmoe's block. Only the MoE block differs between the precisions compared."""

import json
import pathlib
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
from safetensors import safe_open

from bmoe.moe import MoEEngine


class Qwen3:
    def __init__(self, path):
        path = pathlib.Path(path)
        c = self.c = json.loads((path / "config.json").read_text())
        self.L, self.H, self.I, self.E = c["num_hidden_layers"], c["hidden_size"], c["moe_intermediate_size"], c["num_experts"]
        self.k, self.heads, self.kv = c["num_experts_per_tok"], c["num_attention_heads"], c["num_key_value_heads"]
        self.hd = c["head_dim"]
        assert c["norm_topk_prob"] and c["decoder_sparse_step"] == 1 and not c["mlp_only_layers"] and not c["attention_bias"]
        new = lambda *n: torch.empty(*n, dtype=torch.bfloat16, device="cuda")  # noqa: E731
        self.up = [new(self.E, 2 * self.I, self.H) for _ in range(self.L)]  # gate rows, then up rows
        self.down = [new(self.E, self.H, self.I) for _ in range(self.L)]
        self.w, seen = {}, []

        def shard(f):
            with safe_open(f, "pt", device="cuda") as s:
                for name in s.keys():
                    t, p = s.get_tensor(name), name.split(".")
                    seen.append(name)
                    if "experts" in p:
                        layer, e, part = int(p[2]), int(p[5]), p[6]
                        if part == "down_proj":
                            self.down[layer][e] = t
                        else:
                            self.up[layer][e, self.I * (part == "up_proj"):][: self.I] = t
                    else:
                        self.w[name.removeprefix("model.")] = t.bfloat16()

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(shard, sorted(path.glob("*.safetensors"))))
        assert len(seen) == self.L * (3 * self.E + 9) + 3, len(seen)
        self.freq = 1.0 / c["rope_theta"] ** (torch.arange(0, self.hd, 2, device="cuda").float() / self.hd)
        self.engines = {}

    def use(self, kernel):
        """Run the MoE blocks with this engine setting from now on; None is the plain PyTorch loop over experts."""
        if kernel not in self.engines:
            es = self.engines[kernel] = []
            for u, d in zip(self.up, self.down):
                es.append(None if kernel is None else MoEEngine(u, d, kernel, share=es[0] if es else None))
        self.moe = self.engines[kernel]

    def norm(self, x, name):
        return F.rms_norm(x.float(), (x.shape[-1],), self.w[name + ".weight"].float(), self.c["rms_norm_eps"]).bfloat16()

    def attend(self, i, x, rope, cache, pos, mask):
        B, T, _ = x.shape
        a = f"layers.{i}.self_attn."
        q, k, v = (F.linear(x, self.w[a + n + "_proj.weight"]).view(B, T, -1, self.hd) for n in "qkv")
        q, k = self.norm(q, a + "q_norm").transpose(1, 2), self.norm(k, a + "k_norm").transpose(1, 2)
        turn = lambda t: (t * rope[0] + torch.cat((-t[..., self.hd // 2:], t[..., : self.hd // 2]), -1) * rope[1]).bfloat16()  # noqa: E731
        q, k, v = turn(q), turn(k), v.transpose(1, 2)
        if cache is not None:
            cache[0][i].index_copy_(2, pos, k)
            cache[1][i].index_copy_(2, pos, v)
            k, v = cache[0][i], cache[1][i]
        k, v = (t.repeat_interleave(self.heads // self.kv, 1) for t in (k, v))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return F.linear(y.transpose(1, 2).reshape(B, T, -1), self.w[a + "o_proj.weight"])

    def route(self, i, x):
        p = F.linear(x, self.w[f"layers.{i}.mlp.gate.weight"]).float().softmax(-1)
        p, ids = p.topk(self.k, -1)
        return ids.int(), p / p.sum(-1, keepdim=True)

    def __call__(self, ids, cache=None, pos=None, mask=None, tap=None):
        """Hidden states before the output layer. tap: a list that collects every layer's MoE input and routing."""
        from bmoe.moe import moe_loop

        x = self.w["embed_tokens.weight"][ids]
        angle = (torch.arange(ids.shape[1], device="cuda") if pos is None else pos).float()[:, None] * self.freq
        rope = [torch.cat((f, f), -1) for f in (angle.cos(), angle.sin())]
        for i in range(self.L):
            x = x + self.attend(i, self.norm(x, f"layers.{i}.input_layernorm"), rope, cache, pos, mask)
            h = self.norm(x, f"layers.{i}.post_attention_layernorm").view(-1, self.H)
            r = self.route(i, h)
            if tap is not None:
                tap.append((h.clone(), *r))
            y = moe_loop(h, *r, self.up[i], self.down[i]) if self.moe[i] is None else self.moe[i](h, *r)
            x = x + y.view_as(x)
        return self.norm(x, "norm")

    def logits(self, h):
        return F.linear(h, self.w["lm_head.weight"]).float()

    def cache(self, B, n):
        return [torch.zeros(self.L, B, self.kv, n, self.hd, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
