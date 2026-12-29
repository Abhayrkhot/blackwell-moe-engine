"""The small Qwen3-MoE forward pass against Hugging Face's, on a tiny random model. Needs transformers and safetensors."""

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@torch.no_grad()
def test_matches_transformers(tmp_path):
    import json

    from safetensors.torch import save_file
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from bench.qwen3 import Qwen3

    c = dict(vocab_size=300, hidden_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
             moe_intermediate_size=64, intermediate_size=256, num_experts=8, num_experts_per_tok=2, norm_topk_prob=True,
             decoder_sparse_step=1, mlp_only_layers=[], attention_bias=False, rms_norm_eps=1e-6, tie_word_embeddings=False)
    torch.manual_seed(0)
    hf = Qwen3MoeForCausalLM(Qwen3MoeConfig(**c, rope_parameters=dict(rope_type="default", rope_theta=1e6)))
    hf = hf.to(torch.bfloat16).cuda().eval()
    sd = {}
    for k, v in hf.state_dict().items():  # newer versions stack the experts; checkpoints on disk do not
        if k.endswith(("experts.gate_up_proj", "experts.gate_proj", "experts.up_proj", "experts.down_proj")):
            for e, m in enumerate(v):
                names = ("gate_proj", "up_proj") if k.endswith("gate_up_proj") else (k.split(".")[-1],)
                for n, part in zip(names, m.chunk(len(names))):
                    sd[f"{k.rsplit('.', 1)[0]}.{e}.{n}.weight"] = part.clone().contiguous()
        else:
            sd[k] = v.clone().contiguous()
    save_file(sd, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(dict(c, rope_theta=1e6)))
    m = Qwen3(tmp_path)
    m.use(None)
    ids = torch.randint(0, 300, (2, 40), device="cuda")
    want, got = hf(ids).logits.float(), m.logits(m(ids))
    assert (got - want).norm() / want.norm() < 0.02

    kv, at = m.cache(2, 40), torch.arange(40, device="cuda")  # prompt of 30, then one token at a time
    out = [m(ids[:, :30], kv, at[:30], (at[None] <= at[:30, None])[None, None])]
    out += [m(ids[:, i:i + 1], kv, at[i:i + 1], (at <= i)[None, None, None]) for i in range(30, 40)]
    step = m.logits(torch.cat(out, 1))
    assert (step - got).norm() / got.norm() < 0.02
