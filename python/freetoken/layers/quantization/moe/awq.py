"""AWQ GEMM banks retain the checkpoint's eight interleaved output channels per int32."""

import torch

from ..registry import LayerKind, register_method
from ..scheme import QuantKind
from .base import BankSpec, MoEConfig, MoEKernel, MoEMethod


class AwqMoEKernel(MoEKernel):
    name = "triton"

    def unusable_reason(self, cfg: MoEConfig) -> str | None:
        if cfg.hidden % 128 or cfg.intermediate % 128:
            return "AWQ needs whole 128-value groups in both projections"
        if cfg.apply_router_weight_on_input or cfg.dtype not in (torch.bfloat16, torch.float16):
            return "AWQ requires FP16 or BF16 with router weights on the output"
        return self._common_reject(cfg, tp_ok=False, cpu_ok=False, plain_silu_only=True)

    def layout(self, cfg: MoEConfig) -> dict[str, BankSpec]:
        banks = {}
        for name, k, n in (("gate_up", cfg.hidden, 2 * cfg.intermediate), ("down", cfg.intermediate, cfg.hidden)):
            banks[name] = BankSpec((k, n // 8), torch.int32)
            banks[name + "_zero"] = BankSpec((k // 128, n // 8), torch.int32)
            banks[name + "_scale"] = BankSpec((k // 128, n), torch.float16)
        return banks

    def pack(self, pieces, cfg: MoEConfig, out):
        for name, dest in out.items():
            # Gate and up are concatenated along the packed output axis.
            roles = ("gate", "up") if name.startswith("gate_up") else ("down",)
            for role, target in zip(roles, dest.chunk(len(roles), dim=-1)):
                tensor = pieces[name.replace("gate_up", role)]
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(f"Invalid AWQ expert {name} tensor: {tensor.shape}, {tensor.dtype}")
                target.copy_(tensor)
        return {}

    def apply(self, layer, x, topk_weights, topk_ids, view, *, is_prefill: bool):
        from freetoken.kernel.triton.awq_moe import awq_experts

        return awq_experts(x, topk_weights, topk_ids, view.tensors, is_prefill)


@register_method(QuantKind.AWQ, LayerKind.MOE)
class AwqMoEMethod(MoEMethod):
    candidates = (AwqMoEKernel,)
