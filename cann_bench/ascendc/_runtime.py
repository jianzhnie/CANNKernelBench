"""CANNBench level 1 adapters for the repository's Ascend C kernels."""

from __future__ import annotations

import os
import shutil

import torch

from .._backend_utils import canonical_input as _canonical_input
from .._operator_catalog import ALL_OPERATORS

BACKEND_NAME = "ascendc"
SUPPORTED_OPERATORS = ALL_OPERATORS
NATIVE_OPERATORS = (
    "aggregate_hidden",
    "aggregate_hidden_grad",
    "add_rms_norm_dynamic_quant",
    "attention_residual",
    "apply_rotary_pos_emb",
    "arg_max",
    "categorical_embedding_bag",
    "conv_2d",
    "conv_3d_backprop_filter",
    "cross_entropy_loss",
    "cummin",
    "depthwise_conv_2d",
    "dilation_2d",
    "dynamic_quant",
    "dequant_swiglu_quant",
    "dynamic_mx_quant",
    "embedding_hash_table_lookup_or_insert",
    "engram_gate_fusion",
    "exp",
    "fft_conv",
    "flash_attention_score_grad_enhance",
    "gather",
    "gcd",
    "gqa",
    "grouped_matmul",
    "grouped_matmul_swiglu_quant",
    "grid_sampler_3d",
    "kv_cache_append",
    "image_resize_normalize",
    "fused_causal_conv1d",
    "kimi_delta_attention",
    "mhc_sinkhorn",
    "mhc_post_grad",
    "moe_re_routing",
    "moe_gating_top_k_softmax",
    "nms",
    "q4_0_dequant_matmul",
    "quant_matmul",
    "linear_cross_entropy",
    "lstm",
    "mla",
    "mla_prolog",
    "lact_ttt_chunk",
    "sparse_lightning_indexer_grad_kl_loss_enhance",
    "rms_norm",
    "roi_align",
    "scatter",
    "scatter_block_update",
    "selective_scan",
    "sparse_flash_attention",
    "compressed_sparse_attention_core",
    "softmax",
    "strided_slice",
    "swi_glu",
    "top_k",
    "tensor_program_vm",
    "transpose",
    "unique",
    "unsorted_segment_sum",
    "weight_quant_batch_matmul",
)
COMPOSITE_OPERATORS = tuple(
    operator_name for operator_name in ALL_OPERATORS if operator_name not in NATIVE_OPERATORS
)
REFERENCE_ADAPTER_OPERATORS = COMPOSITE_OPERATORS


def is_available(device: torch.device) -> bool:
    """Return whether the Ascend C runtime can be used on ``device``."""
    return device.type == "npu" and compiler_available()


def compiler_available() -> bool:
    """Check for the compiler required by the standalone Ascend C kernel."""
    return shutil.which("bisheng") is not None and bool(os.environ.get("ASCEND_HOME_PATH"))


def swi_glu(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Run Ascend C SwiGLU while preserving the CANNBench input contract."""
    if input.device.type != "npu":
        raise RuntimeError("Ascend C level 1 operators require an Ascend NPU")
    canonical, normalized_dim = _canonical_input(input, dim)
    first, second = canonical.chunk(2, dim=-1)
    from .runtime import launch_swi_glu

    result = launch_swi_glu(first, second)
    if normalized_dim != input.ndim - 1:
        result = result.movedim(-1, normalized_dim)
    return result


def exp(
    input: torch.Tensor,
    base: float = -1.0,
    scale: float = 1.0,
    shift: float = 0.0,
) -> torch.Tensor:
    """Run the standalone Ascend C generalized exponential kernel."""
    if input.device.type != "npu":
        raise RuntimeError("Ascend C level 1 operators require an Ascend NPU")
    if not compiler_available():
        raise RuntimeError("Ascend C exp requires bisheng and ASCEND_HOME_PATH")
    from .runtime import launch_exp

    return launch_exp(input, base, scale, shift)
