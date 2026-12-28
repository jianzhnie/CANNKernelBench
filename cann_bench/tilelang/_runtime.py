"""Standalone TileLang-Ascend implementations for level 1 operators."""

from __future__ import annotations

import torch

from .._operator_catalog import ALL_OPERATORS

BACKEND_NAME = "tilelang"
SUPPORTED_OPERATORS = ALL_OPERATORS
NATIVE_OPERATORS = ("exp", "swi_glu", "rms_norm", "softmax", "transpose")
REFERENCE_ADAPTER_OPERATORS = tuple(
    operator_name
    for operator_name in ALL_OPERATORS
    if operator_name not in NATIVE_OPERATORS
)


def is_available(device: torch.device) -> bool:
    """Return whether TileLang-Ascend is importable for ``device``."""
    if device.type != "npu":
        return False
    try:
        import tilelang
        import tilelang.language
    except (ImportError, OSError):
        return False
    return hasattr(tilelang, "jit")


def canonical_input(input: torch.Tensor, dim: int) -> tuple[torch.Tensor, int]:
    """Move a split dimension to the contiguous last-axis layout."""
    normalized_dim = dim if dim >= 0 else input.ndim + dim
    if normalized_dim < 0 or normalized_dim >= input.ndim:
        raise ValueError("dim is out of range")
    if input.size(normalized_dim) % 2:
        raise ValueError("the split dimension must be even")
    if normalized_dim == input.ndim - 1:
        return input.contiguous(), normalized_dim
    return input.movedim(normalized_dim, -1).contiguous(), normalized_dim


def exp(
    input: torch.Tensor,
    base: float = -1.0,
    scale: float = 1.0,
    shift: float = 0.0,
) -> torch.Tensor:
    """Compute the generalized exponential with a standalone TileLang kernel."""
    if input.device.type != "npu":
        raise RuntimeError("TileLang-Ascend level 1 operators require an Ascend NPU")
    from .runtime import launch_exp

    return launch_exp(input, base, scale, shift)


def swi_glu(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute official SiLU-first SwiGLU with a standalone TileLang kernel."""
    if input.device.type != "npu":
        raise RuntimeError("TileLang-Ascend level 1 operators require an Ascend NPU")
    canonical, normalized_dim = canonical_input(input, dim)
    first_values, second_values = canonical.chunk(2, dim=-1)
    from .runtime import launch_swi_glu

    output = launch_swi_glu(first_values, second_values)
    if normalized_dim != input.ndim - 1:
        output = output.movedim(-1, normalized_dim)
    return output


def rms_norm(
    input: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6
) -> torch.Tensor:
    """Run a standalone TileLang RMSNorm program on an Ascend NPU."""
    if input.device.type != "npu":
        raise RuntimeError("TileLang RMSNorm require an Ascend NPU")
    if not is_available(input.device):
        raise RuntimeError("TileLang-Ascend is unavailable")
    if input.ndim < 1 or input.numel() == 0:
        raise ValueError("input must have a non-empty last dimension")
    if weight.ndim != 1 or weight.numel() != input.shape[-1]:
        raise ValueError("weight must match the input last dimension")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("input dtype must be float16, bfloat16, or float32")
    if weight.dtype != input.dtype or weight.device != input.device:
        raise ValueError("weight must match input dtype and device")
    from .runtime import launch_rms_norm

    return launch_rms_norm(input, weight, epsilon)


def softmax(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Run a standalone TileLang softmax program on an Ascend NPU."""
    if input.device.type != "npu":
        raise RuntimeError("TileLang softmax require an Ascend NPU")
    if not is_available(input.device):
        raise RuntimeError("TileLang-Ascend is unavailable")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("input dtype must be float16, bfloat16, or float32")
    normalized_dim = dim if dim >= 0 else input.ndim + dim
    if normalized_dim < 0 or normalized_dim >= input.ndim:
        raise ValueError("dim is out of range")
    if input.shape[normalized_dim] == 0:
        return input.clone()
    from .runtime import launch_softmax

    return launch_softmax(input, normalized_dim)


def transpose(input: torch.Tensor, perm: list[int]) -> torch.Tensor:
    """Run the TileLang transpose route for a small two-dimensional tensor."""
    if input.device.type != "npu":
        raise RuntimeError("TileLang transpose require an Ascend NPU")
    if not is_available(input.device):
        raise RuntimeError("TileLang-Ascend is unavailable")
    if input.ndim != 2 or list(perm) != [1, 0]:
        raise ValueError("the TileLang transpose route supports only a 2D [1, 0] perm")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("input dtype must be float16, bfloat16, or float32")
    from .runtime import launch_transpose

    return launch_transpose(input)
