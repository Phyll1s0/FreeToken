"""Qwen3-MoE AWQ GEMM. Only routed experts stay packed at runtime."""

from ..registry import register_dialect
from ..scheme import QuantKind, QuantScheme, WeightDesc
from .base import QuantConfig, cfg_get


@register_dialect
class AwqConfig(QuantConfig):
    dialect = "awq"
    STORAGE = {QuantKind.AWQ: {"weight": "qweight", "weight_zero": "qzeros", "weight_scale": "scales"}}
    SCHEME = QuantScheme(QuantKind.AWQ, WeightDesc("int4", (1, 128), "fp16"), STORAGE[QuantKind.AWQ])

    def __init__(self, q, hf_config=None, *, name_map=None, unquantized=()):
        super().__init__(name_map, unquantized)
        if (cfg_get(hf_config, "model_type") != "qwen3_moe" or q.get("bits") != 4
                or q.get("group_size") != 128 or q.get("zero_point") is not True
                or str(q.get("version")).lower() != "gemm"):
            raise NotImplementedError("AWQ requires Qwen3-MoE W4 GEMM with group size 128 and explicit zero points")
        if cfg_get(hf_config, "hidden_act", "silu") not in ("silu", "swish"):
            raise NotImplementedError("Qwen3-MoE AWQ requires a SiLU expert activation")

    def scheme_for_name(self, name: str) -> QuantScheme | None:
        return self.SCHEME if name.endswith(".experts") or ".experts." in name else None
