"""vLLM plugin: run ModelOpt NVFP4 MoE layers on this library's kernels.

vLLM loads it through the entry point `vllm.general_plugins` (see setup.py). It does nothing unless BMOE_VLLM=1. It swaps the
expert kernel inside vLLM's own ModelOpt NVFP4 method, so loading, routing, graph capture and scheduling stay vLLM's. Layers it
cannot run (another activation, router, or expert parallelism) keep vLLM's kernel. Written against vLLM 0.36.
"""

from __future__ import annotations

import logging
import os

import torch

log = logging.getLogger("vllm.bmoe")
engines: list = []  # every layer's engine; they share the first one's scratch buffers


def register():
    if os.environ.get("BMOE_VLLM") != "1":
        return
    import vllm.model_executor.layers.quantization.modelopt as mo
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import TrtLlmNvFp4ExpertsMonolithic
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend

    from . import _C, arch, tune
    from .moe import MoEEngine

    class BmoeExperts(TrtLlmNvFp4ExpertsMonolithic):
        @property
        def expects_unquantized_inputs(self):
            return True  # the engine quantizes tokens itself, one scale per token

        def process_weights_after_loading(self, layer):
            q1, s1, g1 = layer.w13_weight.data, layer.w13_weight_scale.data, 1 / layer.w13_weight_scale_2.data
            q2, s2, g2 = layer.w2_weight.data, layer.w2_weight_scale.data, 1 / layer.w2_weight_scale_2.data
            self.engine = MoEEngine((q1, s1.view(torch.uint8), g1), (q2, s2.view(torch.uint8), g2), "auto",
                                    share=engines[0] if engines else None)
            if not engines:
                log.warning("bmoe: NVFP4 MoE layers run on the blackwell-moe-engine kernels")
            if not engines and os.environ.get("BMOE_TUNE", "1") == "1":
                tune_sizes(self.engine, self.topk)
            engines.append(self.engine)
            for p in (layer.w13_weight, layer.w2_weight, layer.w13_weight_scale, layer.w2_weight_scale):
                p.data = p.data.new_empty(0)  # the engine has its own copy

        def apply(self, hidden_states, w1, w2, router_logits, **_):
            ids, p = _C.topk_softmax(router_logits.contiguous(), self.topk, True)
            return self.engine(hidden_states, ids, p)

    def tune_sizes(e, k):
        """Measure the kernels once per power of two, on even routing. Results are cached on disk."""
        for n in range(3, 18):
            S = 2**n
            for p, N, K in (("fp4_glu", 2 * e.I, e.H), ("fp4_sum", e.H, e.I)):
                if tune.cached(p, e.E, S, N, K) is None:
                    tune.tune(p, [S // e.E + (i < S % e.E) for i in range(e.E)], N, K, quick=3, final=10)

    select, convert = mo.select_nvfp4_moe_backend, mo.convert_to_nvfp4_moe_kernel_format

    def ours(c):
        par = c.moe_parallel_config
        return (arch() and c.activation == MoEActivation.SILU and c.is_act_and_mul and not par.use_all2all_kernels
                and not par.enable_eplb and c.num_local_experts == c.num_experts and c.hidden_dim % 64 == 0
                and c.intermediate_size_per_partition % 64 == 0 and c.routing_method in
                (RoutingMethodType.Renormalize, RoutingMethodType.RenormalizeNaive))

    def pick(config, weight_key, activation_key):
        got = select(config=config, weight_key=weight_key, activation_key=activation_key)
        if got[0] == NvFp4MoeBackend.FLASHINFER_TRTLLM and ours(config):
            return got[0], BmoeExperts
        log.warning("bmoe: keeping vLLM's kernel %s for this layer", got[0])
        return got

    def keep(*a, layer, **k):
        if getattr(layer.quant_method, "experts_cls", None) is not BmoeExperts:
            return convert(*a, layer=layer, **k)
        return tuple(k[n] for n in ("w13", "w13_scale", "w13_scale_2")) + (k["a13_scale"].amax().expand(k["w13"].shape[0]).clone(),) + \
            tuple(k[n] for n in ("w2", "w2_scale", "w2_scale_2")) + (k["a2_scale"].amax().expand(k["w2"].shape[0]).clone(),)

    mo.select_nvfp4_moe_backend, mo.convert_to_nvfp4_moe_kernel_format = pick, keep
