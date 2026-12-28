"""Static metadata for the operators shipped with CANNKernelBench.

The catalog deliberately has no PyTorch or platform dependency. Submission
tools can therefore inspect the package in a clean build environment, while
the actual operator implementations remain optional and lazily imported by
``cann_bench``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class OperatorSpec:
    """Small, serialisable description of one official operator."""

    name: str
    level: str


# Keep the level grouping in one place. The order is also the stable order used
# by the submission package and by the project status report.
OPERATORS_BY_LEVEL = MappingProxyType(
    {
        "level1": (
            "exp",
            "swi_glu",
        ),
        "level2": (
            "apply_rotary_pos_emb",
            "arg_max",
            "cross_entropy_loss",
            "cummin",
            "dynamic_quant",
            "gather",
            "gcd",
            "grid_sampler_3d",
            "image_resize_normalize",
            "rms_norm",
            "scatter",
            "softmax",
            "unsorted_segment_sum",
        ),
        "level3": (
            "add_rms_norm_dynamic_quant",
            "aggregate_hidden",
            "aggregate_hidden_grad",
            "categorical_embedding_bag",
            "conv_2d",
            "conv_3d_backprop_filter",
            "depthwise_conv_2d",
            "dequant_swiglu_quant",
            "dilation_2d",
            "embedding_hash_table_lookup_or_insert",
            "engram_gate_fusion",
            "grouped_matmul",
            "kv_cache_append",
            "mhc_post_grad",
            "mhc_sinkhorn",
            "moe_gating_top_k_softmax",
            "moe_re_routing",
            "nms",
            "q4_0_dequant_matmul",
            "quant_matmul",
            "roi_align",
            "scatter_block_update",
            "strided_slice",
            "top_k",
            "transpose",
            "unique",
            "weight_quant_batch_matmul",
        ),
        "level4": (
            "attention_residual",
            "dynamic_mx_quant",
            "fft_conv",
            "flash_attention_score_grad_enhance",
            "fused_causal_conv1d",
            "gqa",
            "grouped_matmul_swiglu_quant",
            "linear_cross_entropy",
            "lstm",
            "mla",
            "mla_prolog",
            "selective_scan",
            "sparse_flash_attention",
        ),
        "level5": (
            "compressed_sparse_attention_core",
            "kimi_delta_attention",
            "lact_ttt_chunk",
            "sparse_lightning_indexer_grad_kl_loss_enhance",
            "tensor_program_vm",
        ),
    }
)

LEVELS = tuple(OPERATORS_BY_LEVEL)
ALL_OPERATORS = tuple(
    operator_name
    for level in LEVELS
    for operator_name in OPERATORS_BY_LEVEL[level]
)
OPERATOR_LEVEL = MappingProxyType(
    {
        operator_name: level
        for level, operators in OPERATORS_BY_LEVEL.items()
        for operator_name in operators
    }
)
OPERATOR_SPECS = tuple(
    OperatorSpec(operator_name, OPERATOR_LEVEL[operator_name])
    for operator_name in ALL_OPERATORS
)

if len(ALL_OPERATORS) != len(set(ALL_OPERATORS)):  # pragma: no cover - import guard
    raise RuntimeError("operator catalog contains duplicate names")


def operators_for_level(level: str) -> tuple[str, ...]:
    """Return the stable operator list for a level."""

    return OPERATORS_BY_LEVEL[level]


def level_for_operator(operator_name: str) -> str:
    """Return the official level for ``operator_name``."""

    return OPERATOR_LEVEL[operator_name]


__all__ = [
    "ALL_OPERATORS",
    "LEVELS",
    "OPERATOR_LEVEL",
    "OPERATOR_SPECS",
    "OPERATORS_BY_LEVEL",
    "OperatorSpec",
    "level_for_operator",
    "operators_for_level",
]
