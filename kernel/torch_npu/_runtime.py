"""Native ``torch_npu`` bring-up implementations.

The bring-up backend intentionally has a small surface.  Its functions are
called by the reference package when a tensor is already on an Ascend device,
so they must preserve the task contracts even when the exact ``torch_npu``
release returns a slightly different tuple shape.  In particular, dynamic
quantisation scales have appeared as both ``[...,]`` and ``[..., 1]`` in CANN
releases, and the RMSNorm and cross-entropy operators may return auxiliary
values together with the requested result.
"""

from __future__ import annotations

import math

import torch

from .._operator_catalog import ALL_OPERATORS

try:
    import torch_npu
except ImportError:  # pragma: no cover - optional NPU dependency
    torch_npu = None

BACKEND_NAME = "torch_npu"
SUPPORTED_OPERATORS = (
    "cross_entropy_loss",
    "dynamic_quant",
    "exp",
    "rms_norm",
    "swi_glu",
)
NATIVE_OPERATORS = ("cross_entropy_loss", "dynamic_quant", "rms_norm")

# Keep the historical five-entry bring-up tuple stable for existing callers.
# The complete implementation surface is described by the metadata below.
SPECIALIZED_OPERATORS = ("exp", "swi_glu", "softmax")
# No operator is routed through the reference package.  This remains exported
# for compatibility with tooling that used the old adapter metadata.
REFERENCE_ADAPTER_OPERATORS = ()
NATIVE_IMPLEMENTED_OPERATORS = ALL_OPERATORS
IMPLEMENTED_OPERATORS = ALL_OPERATORS
OPTIONAL_OPERATORS = ("softmax",)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_QUANT_DTYPES = (torch.float16, torch.bfloat16)


def _require_npu(tensor: torch.Tensor, operation: str) -> None:
    if tensor.device.type != "npu":
        raise RuntimeError(f"torch_npu {operation} require an Ascend NPU")


def _require_dtype(tensor: torch.Tensor, dtypes: tuple[torch.dtype, ...], operation: str) -> None:
    if tensor.dtype not in dtypes:
        names = ", ".join(str(dtype).removeprefix("torch.") for dtype in dtypes)
        raise TypeError(f"torch_npu {operation} supports {names}, got {tensor.dtype}")


def _native_result(result: object, operation: str) -> torch.Tensor:
    """Extract the primary tensor from version-dependent NPU return values."""

    if isinstance(result, torch.Tensor):
        return result
    if isinstance(result, (tuple, list)) and result and isinstance(result[0], torch.Tensor):
        return result[0]
    raise RuntimeError(f"torch_npu {operation} returned no tensor result")


def _check_reduction(reduction: str) -> None:
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError("reduction must be 'none', 'mean', or 'sum'")


def is_available(device: torch.device) -> bool:
    """Return whether the native torch_npu operator can run on ``device``."""
    return device.type == "npu" and torch_npu is not None


def exp(
    x: torch.Tensor,
    base: float = -1.0,
    scale: float = 1.0,
    shift: float = 0.0,
) -> torch.Tensor:
    """Run the PyTorch dispatch path for the generalized exponential.

    ``exp`` has no dedicated ``torch_npu`` entry point.  Keeping the arithmetic
    here makes the bring-up path usable with both old and new torch_npu wheels
    while matching the frozen FP16/BF16 accumulation contract.
    """

    _require_dtype(x, _FLOAT_DTYPES, "exp")
    compute_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    exponent = x.to(compute_dtype) * float(scale) + float(shift)
    if not math.isfinite(float(base)):
        raise ValueError("base must be finite")
    if base > 0:
        exponent = exponent * math.log(float(base))
    output = torch.exp(exponent)
    return output.to(x.dtype) if output.dtype != x.dtype else output


def swi_glu(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Run the fused torch_npu SwiGLU operator."""
    _require_npu(input, "SwiGLU")
    _require_dtype(input, _FLOAT_DTYPES, "SwiGLU")
    normalized_dim = dim if dim >= 0 else input.ndim + dim
    if normalized_dim < 0 or normalized_dim >= input.ndim:
        raise ValueError("dim is out of range")
    if input.shape[normalized_dim] % 2:
        raise ValueError("the split dimension must be even")
    if torch_npu is None or not hasattr(torch_npu, "npu_swiglu"):
        raise RuntimeError("torch_npu is required for the torch_npu backend")
    try:
        result = torch_npu.npu_swiglu(input, dim=dim)
    except TypeError:
        # Older wheels expose the dimension positionally only.
        result = torch_npu.npu_swiglu(input, dim)
    if not isinstance(result, torch.Tensor):
        raise RuntimeError("torch_npu SwiGLU returned an invalid result")
    return result


def dynamic_quant(input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the native per-token dynamic quantization operator."""
    _require_npu(input, "dynamic quantization")
    _require_dtype(input, _QUANT_DTYPES, "dynamic quantization")
    if input.ndim < 2 or input.ndim > 8:
        raise ValueError("dynamic quantization expects an input with 2 to 8 dimensions")
    if torch_npu is None or not hasattr(torch_npu, "npu_dynamic_quant"):
        raise RuntimeError("torch_npu dynamic quantization is unavailable")
    result = torch_npu.npu_dynamic_quant(input.contiguous())
    if not isinstance(result, (tuple, list)) or len(result) < 2:
        raise RuntimeError("torch_npu dynamic quantization must return quantized values and scale")
    quantized, scale = result[0], result[1]
    if not isinstance(quantized, torch.Tensor) or not isinstance(scale, torch.Tensor):
        raise RuntimeError("torch_npu dynamic quantization returned invalid outputs")
    if quantized.shape != input.shape:
        raise RuntimeError("torch_npu dynamic quantization returned an unexpected value shape")
    if quantized.dtype != torch.int8:
        quantized = quantized.to(torch.int8)
    expected_scale_shape = tuple(input.shape[:-1])
    if tuple(scale.shape) == expected_scale_shape + (1,):
        scale = scale.squeeze(-1)
    if tuple(scale.shape) != expected_scale_shape:
        raise RuntimeError("torch_npu dynamic quantization returned an unexpected scale shape")
    if scale.dtype != torch.float32:
        scale = scale.to(torch.float32)
    return quantized, scale


def rms_norm(input: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Run the native RMSNorm operator and return its normalized output."""
    _require_npu(input, "RMSNorm")
    _require_dtype(input, _FLOAT_DTYPES, "RMSNorm")
    _require_dtype(weight, _FLOAT_DTYPES, "RMSNorm")
    if weight.device != input.device:
        raise ValueError("RMSNorm input and weight must be on the same NPU")
    if weight.ndim != 1 or weight.numel() != input.shape[-1]:
        raise ValueError("RMSNorm weight must be a vector matching the last input dimension")
    if not math.isfinite(float(epsilon)) or epsilon < 0:
        raise ValueError("epsilon must be a finite non-negative number")
    if torch_npu is None or not hasattr(torch_npu, "npu_rms_norm"):
        raise RuntimeError("torch_npu RMSNorm is unavailable")
    # CANN releases generally require the scale tensor to have the same dtype as
    # the input.  The public contract allows either supported floating dtype, so
    # make that conversion explicit instead of relying on release-specific casts.
    scale = weight if weight.dtype == input.dtype else weight.to(input.dtype)
    output = _native_result(torch_npu.npu_rms_norm(input, scale, float(epsilon)), "RMSNorm")
    if output.shape != input.shape:
        raise RuntimeError("torch_npu RMSNorm returned an unexpected shape")
    return output.to(input.dtype) if output.dtype != input.dtype else output


def cross_entropy_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> torch.Tensor:
    """Run native hard-target cross entropy and dispatch soft labels safely."""

    _require_npu(input, "cross entropy")
    _require_dtype(input, _FLOAT_DTYPES, "cross entropy")
    if target.device != input.device:
        raise ValueError("cross entropy input and target must be on the same NPU")
    _check_reduction(reduction)

    hard_target = target.dtype in (torch.int32, torch.int64)
    soft_target = target.dtype in _FLOAT_DTYPES
    if not hard_target and not soft_target:
        raise TypeError("cross entropy target must be an integer index or floating distribution")

    # npu_cross_entropy_loss is a hard-label API on the supported CANN wheels.
    # Let PyTorch handle the soft-label contract on the same NPU device.
    if soft_target:
        if target.shape != input.shape:
            raise ValueError("soft cross entropy target must have the same shape as input")
        import torch.nn.functional as functional

        loss = functional.cross_entropy(input, target.to(input.dtype), reduction=reduction)
    else:
        if input.ndim < 2 or target.shape != input.shape[:1] + input.shape[2:]:
            raise ValueError(
                "hard cross entropy target shape must match input without its class dimension"
            )
        if torch_npu is None or not hasattr(torch_npu, "npu_cross_entropy_loss"):
            raise RuntimeError("torch_npu cross entropy is unavailable")
        target_values = target.to(torch.int64) if target.dtype == torch.int32 else target
        result = torch_npu.npu_cross_entropy_loss(
            input, target_values, None, reduction, int(ignore_index), 0.0, 0.0, False
        )
        loss = _native_result(result, "cross entropy")
    if reduction != "none" and loss.numel() == 1:
        loss = loss.reshape(())
    return loss.to(input.dtype) if loss.dtype != input.dtype else loss
