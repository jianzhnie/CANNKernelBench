"""CANNBench level 1 adapters for the repository's Ascend C kernels."""

from __future__ import annotations

import os
import shutil

import torch

from .._operator_catalog import ALL_OPERATORS

BACKEND_NAME = "ascendc"
SUPPORTED_OPERATORS = ALL_OPERATORS
NATIVE_OPERATORS = ("aggregate_hidden", "aggregate_hidden_grad", "apply_rotary_pos_emb", "arg_max", "categorical_embedding_bag", "conv_2d", "cummin", "depthwise_conv_2d", "dilation_2d", "dynamic_quant", "exp", "gather", "gcd", "grid_sampler_3d", "kv_cache_append", "moe_re_routing", "nms", "rms_norm", "scatter", "scatter_block_update", "softmax", "strided_slice", "swi_glu", "top_k", "transpose", "unique", "unsorted_segment_sum")
COMPOSITE_OPERATORS = tuple(
    operator_name for operator_name in ALL_OPERATORS if operator_name not in NATIVE_OPERATORS
)
REFERENCE_ADAPTER_OPERATORS = COMPOSITE_OPERATORS


def is_available(device: torch.device) -> bool:
    """Return whether the Ascend C runtime can be used on ``device``."""
    return device.type == "npu" and compiler_available()


def compiler_available() -> bool:
    """Check for the compiler required by the standalone Ascend C kernel."""
    return shutil.which("bisheng") is not None and bool(
        os.environ.get("ASCEND_HOME_PATH")
    )


def _canonical_input(input: torch.Tensor, dim: int) -> tuple[torch.Tensor, int]:
    """Move the split dimension to the packed last-axis layout."""
    normalized_dim = dim if dim >= 0 else input.ndim + dim
    if normalized_dim < 0 or normalized_dim >= input.ndim:
        raise ValueError("dim is out of range")
    if input.size(normalized_dim) % 2:
        raise ValueError("the split dimension must be even")
    if normalized_dim == input.ndim - 1:
        return input.contiguous(), normalized_dim
    return input.movedim(normalized_dim, -1).contiguous(), normalized_dim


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
