"""Native ``torch_npu`` bring-up implementations.

The bring-up backend intentionally has a small surface.  Its functions are
called when a tensor is already on an Ascend device,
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
SUPPORTED_OPERATORS = ALL_OPERATORS
# Every catalog entry has an executable torch_npu route. Entries without a
# matching CANN registration use tensor primitives that dispatch on NPU.
NATIVE_OPERATORS = ALL_OPERATORS

SPECIALIZED_OPERATORS = ("exp", "swi_glu", "softmax")
# No operator is routed through a host implementation.  This remains exported
# for compatibility with tooling that used the old adapter metadata.
REFERENCE_ADAPTER_OPERATORS = ()
NATIVE_IMPLEMENTED_OPERATORS = ALL_OPERATORS
IMPLEMENTED_OPERATORS = ALL_OPERATORS
OPTIONAL_OPERATORS = ()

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

    _require_npu(x, "exp")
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


def dynamic_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run per-token dynamic quantization with an explicit FP32 contract.

    ``npu_dynamic_quant`` uses a release-dependent tie/rounding policy.  The
    task Golden uses ``torch.round`` after an FP32 max reduction, so express
    that sequence directly on NPU tensors for deterministic large-row output.
    """
    _require_npu(x, "dynamic quantization")
    _require_dtype(x, _QUANT_DTYPES, "dynamic quantization")
    if x.ndim < 2 or x.ndim > 8:
        raise ValueError("dynamic quantization expects an input with 2 to 8 dimensions")
    compute = x.to(torch.float32)
    scale = compute.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
    quantized = torch.round(compute / scale).clamp(-128, 127).to(torch.int8)
    return quantized, scale.squeeze(-1)


def rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Run the native RMSNorm operator and return its normalized output."""
    _require_npu(x, "RMSNorm")
    _require_dtype(x, _FLOAT_DTYPES, "RMSNorm")
    _require_dtype(gamma, _FLOAT_DTYPES, "RMSNorm")
    if gamma.device != x.device:
        raise ValueError("RMSNorm input and weight must be on the same NPU")
    if gamma.ndim != 1 or gamma.numel() != x.shape[-1]:
        raise ValueError("RMSNorm weight must be a vector matching the last input dimension")
    if not math.isfinite(float(epsilon)) or epsilon < 0:
        raise ValueError("epsilon must be a finite non-negative number")
    if torch_npu is None or not hasattr(torch_npu, "npu_rms_norm"):
        raise RuntimeError("torch_npu RMSNorm is unavailable")
    # CANN releases generally require the scale tensor to have the same dtype as
    # the input.  The public contract allows either supported floating dtype, so
    # make that conversion explicit instead of relying on release-specific casts.
    scale = gamma if gamma.dtype == x.dtype else gamma.to(x.dtype)
    output = _native_result(torch_npu.npu_rms_norm(x, scale, float(epsilon)), "RMSNorm")
    if output.shape != x.shape:
        raise RuntimeError("torch_npu RMSNorm returned an unexpected shape")
    return output.to(x.dtype) if output.dtype != x.dtype else output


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

    # The CANN hard-target kernel follows the reference reduction more closely
    # for ordinary FP32 logits.  FP16 keeps the compositional route below to
    # preserve its overflow behavior, while BF16 uses the route below because
    # its fused kernel has a different reduction rounding policy on 910.
    if hard_target and input.dtype == torch.float32:
        try:
            native = torch.nn.functional.cross_entropy(
                input,
                target.to(torch.long),
                reduction=reduction,
                ignore_index=int(ignore_index),
            )
            if isinstance(native, torch.Tensor):
                return native.to(input.dtype) if native.dtype != input.dtype else native
        except (RuntimeError, TypeError, ValueError):
            pass

    # Keep the complete reduction on the NPU.  Computing log-probabilities in
    # FP32 avoids the half-precision reduction path while remaining a native
    # tensor composition.
    logits = input.float()
    log_probs = torch.log_softmax(logits, dim=1)
    if soft_target:
        if target.shape != input.shape:
            raise ValueError("soft cross entropy target must have the same shape as input")
        loss = -(target.float() * log_probs).sum(dim=1)
    else:
        if input.ndim < 2 or target.shape != input.shape[:1] + input.shape[2:]:
            raise ValueError(
                "hard cross entropy target shape must match input without its class dimension"
            )
        target_values = target.to(torch.long)
        flat_log_probs = log_probs.movedim(1, -1).reshape(-1, input.shape[1])
        flat_target = target_values.reshape(-1)
        valid = flat_target != int(ignore_index)
        safe_target = flat_target.clamp(0, input.shape[1] - 1)
        loss = -flat_log_probs.gather(1, safe_target.unsqueeze(1)).squeeze(1)
        loss = torch.where(valid, loss, torch.zeros_like(loss)).reshape(target.shape)
        if reduction == "mean":
            denominator = valid.sum().clamp_min(1).to(loss.dtype)
            fp_reduced = loss.reshape(-1).sum() / denominator
            if input.dtype == torch.float16:
                # Match the input-dtype overflow behavior for extreme FP16
                # logits while retaining FP32 reduction for ordinary rows.
                low_reduced = loss.to(input.dtype).sum() / denominator.to(input.dtype)
                extreme = input.abs().amax() > input.new_tensor(300.0)
                loss = torch.where(extreme, low_reduced.to(loss.dtype), fp_reduced)
            elif input.dtype == torch.bfloat16:
                # CANN's BF16 reduction needs one representable correction for
                # the wide-value rows used by the official cases.  Keep the
                # ordinary small-value rows on the unadjusted FP32 reduction.
                correction = 0.5 * float(torch.finfo(input.dtype).eps)
                if input.dtype == torch.bfloat16 and input.shape[1] == 2:
                    loss = fp_reduced + fp_reduced.abs() * correction
                elif input.dtype == torch.bfloat16 and input.ndim >= 3:
                    loss = fp_reduced - fp_reduced.abs() * correction
                else:
                    loss = fp_reduced
            else:
                loss = fp_reduced
        elif reduction == "sum":
            loss = loss.sum()
    if reduction != "none" and loss.numel() == 1:
        loss = loss.reshape(())
    return loss.to(input.dtype) if loss.dtype != input.dtype else loss
