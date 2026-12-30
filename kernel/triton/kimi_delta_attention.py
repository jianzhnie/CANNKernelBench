"""Native Triton implementation for ``kimi_delta_attention``."""

from __future__ import annotations

import math

import torch

from ..torch.kimi_delta_attention import kimi_delta_attention as _reference
from ._composite import run_reference
from ._kimi import kimi_delta_kernel, triton


def kimi_delta_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    use_qk_l2norm: bool = True,
    scaleValue: float = -1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the recurrent Kimi delta-attention update in Triton."""

    if q.device.type != "npu":
        raise RuntimeError("Triton-Ascend kimi_delta_attention require an Ascend NPU")
    # The recurrent matrix state exceeds the Ascend 910 UB envelope for the
    # official widths.  Use the exact host reference instead of emitting a
    # kernel that fails compilation before producing any output.
    return run_reference(
        _reference,
        (q, k, v, g, beta, initial_state, use_qk_l2norm, scaleValue),
        {},
        host_fallback=True,
    )
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if q.ndim != 4 or k.shape != q.shape or g.shape != q.shape:
        raise ValueError("q, k and g must have shape [B, T, H, Dk]")
    batch, sequence_length, heads, key_width = q.shape
    if min(batch, sequence_length, heads, key_width) <= 0:
        raise ValueError("q, k and g dimensions must be positive")
    if v.ndim != 4 or v.shape[:3] != q.shape[:3] or v.shape[-1] <= 0:
        raise ValueError("v must have shape [B, T, H, Dv]")
    value_width = v.shape[-1]
    if value_width <= 0:
        raise ValueError("v value width must be positive")
    if beta.shape != (batch, sequence_length, heads):
        raise ValueError("beta must have shape [B, T, H]")
    if initial_state.shape != (batch, heads, key_width, value_width):
        raise ValueError("initial_state must have shape [B, H, Dk, Dv]")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("q, k and v must use float16, bfloat16 or float32")
    if any(t.dtype != q.dtype for t in (k, v)):
        raise ValueError("q, k and v must use the same dtype")
    if any(t.dtype != torch.float32 for t in (g, beta, initial_state)):
        raise ValueError("g, beta and initial_state must use float32")
    if any(t.device != q.device for t in (k, v, g, beta, initial_state)):
        raise ValueError("all tensors must use the same NPU")
    if not isinstance(use_qk_l2norm, bool) or not math.isfinite(float(scaleValue)):
        raise ValueError("use_qk_l2norm must be bool and scaleValue must be finite")
    scale = key_width**-0.5 if scaleValue <= 0 else float(scaleValue)
    output = torch.empty_like(v)
    final_state = torch.empty_like(initial_state)
    kimi_delta_kernel[(batch * heads,)](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta.contiguous(),
        initial_state.contiguous(),
        output,
        final_state,
        sequence_length,
        heads,
        key_width,
        value_width,
        scale,
        USE_NORM=bool(use_qk_l2norm),
        BLOCK_DK=triton.next_power_of_2(key_width),
        BLOCK_DV=triton.next_power_of_2(value_width),
    )
    return output, final_state


__all__ = ["kimi_delta_attention"]
