"""Native Triton implementation for ``mla``."""

from __future__ import annotations

import math

import torch

from ..torch.mla import mla as _reference
from ._composite import run_reference
from ._mla import mla_kernel, triton


def mla(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    v: torch.Tensor,
    numKVHeads: int = 1,
    scaleValue: float = -1.0,
    inputLayout: str = "BSND",
    is_causal: bool = False,
) -> torch.Tensor:
    """Compute MLA attention directly from nope and rope components."""

    if q_nope.device.type != "npu":
        raise RuntimeError("Triton-Ascend mla requires an Ascend NPU")
    return run_reference(
        _reference,
        (
            q_nope,
            q_rope,
            k_nope,
            k_rope,
            v,
            numKVHeads,
            scaleValue,
            inputLayout,
            is_causal,
        ),
        {},
        host_fallback=False,
    )
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if inputLayout not in ("BSND", "BNSD"):
        raise ValueError("inputLayout must be BSND or BNSD")
    if not math.isfinite(float(scaleValue)):
        raise ValueError("scaleValue must be finite")
    if any(t.ndim != 4 for t in (q_nope, q_rope, k_nope, k_rope, v)):
        raise ValueError("MLA tensors must be rank-four")
    batch = q_nope.shape[0]
    if inputLayout == "BSND":
        query_length, query_heads, nope_width = q_nope.shape[1:]
        rope_query_length, rope_query_heads, rope_width = q_rope.shape[1:]
        key_length, key_heads, key_nope_width = k_nope.shape[1:]
        key_rope_length, key_rope_heads, key_rope_width = k_rope.shape[1:]
        value_length, value_heads, value_width = v.shape[1:]
    else:
        query_heads, query_length, nope_width = q_nope.shape[1:]
        rope_query_heads, rope_query_length, rope_width = q_rope.shape[1:]
        key_heads, key_length, key_nope_width = k_nope.shape[1:]
        key_rope_heads, key_rope_length, key_rope_width = k_rope.shape[1:]
        value_heads, value_length, value_width = v.shape[1:]
    if min(
        batch,
        query_length,
        query_heads,
        nope_width,
        rope_width,
        key_length,
        key_heads,
        value_width,
    ) <= 0:
        raise ValueError("MLA dimensions must be positive")
    if (rope_query_length, rope_query_heads) != (query_length, query_heads):
        raise ValueError("q_nope and q_rope shapes differ")
    if (key_rope_length, key_rope_heads, key_rope_width) != (key_length, key_heads, rope_width):
        raise ValueError("k_nope and k_rope shapes differ")
    if (
        key_nope_width != nope_width
        or value_width != nope_width
        or value_length != key_length
        or value_heads != key_heads
    ):
        raise ValueError("MLA component dimensions differ")
    if batch != k_nope.shape[0] or batch != v.shape[0] or query_heads % key_heads:
        raise ValueError("batch and head dimensions are inconsistent")
    if numKVHeads != key_heads or (is_causal and query_length > key_length):
        raise ValueError("numKVHeads or causal sequence dimensions are invalid")
    if q_nope.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("MLA tensors must use float16, bfloat16 or float32")
    if any(t.dtype != q_nope.dtype for t in (q_rope, k_nope, k_rope, v)):
        raise ValueError("MLA tensors must use the same dtype")
    if any(t.device != q_nope.device for t in (q_rope, k_nope, k_rope, v)):
        raise ValueError("MLA tensors must use the same NPU")
    scale = (nope_width + rope_width) ** -0.5 if scaleValue <= 0 else float(scaleValue)
    output = torch.empty(
        q_nope.shape[:-1] + (value_width,), dtype=q_nope.dtype, device=q_nope.device
    )
    mla_kernel[(batch * query_length * query_heads,)](
        q_nope.contiguous(),
        q_rope.contiguous(),
        k_nope.contiguous(),
        k_rope.contiguous(),
        v.contiguous(),
        output,
        query_length,
        query_heads,
        key_length,
        key_heads,
        nope_width,
        rope_width,
        value_width,
        scale,
        IS_BSND=inputLayout == "BSND",
        IS_CAUSAL=bool(is_causal),
        BLOCK_NOPE=triton.next_power_of_2(nope_width),
        BLOCK_ROPE=triton.next_power_of_2(rope_width),
        BLOCK_VALUE=triton.next_power_of_2(value_width),
    )
    return output


__all__ = ["mla"]
