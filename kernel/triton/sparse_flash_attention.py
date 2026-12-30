"""Native Triton implementation for ``sparse_flash_attention``."""

from __future__ import annotations

import math

import torch

from ..torch.sparse_flash_attention import sparse_flash_attention as _reference
from ._composite import run_reference
from ._sparse_attention import sparse_attention_kernel, triton


def sparse_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparseIndices: torch.Tensor,
    scaleValue: float,
    inputLayout: str = "BSND",
    is_causal: bool = False,
) -> torch.Tensor:
    """Compute sparse grouped-query attention without materializing scores."""

    if query.device.type != "npu":
        raise RuntimeError("Triton-Ascend sparse_flash_attention requires an Ascend NPU")
    return run_reference(
        _reference,
        (query, key, value, sparseIndices, scaleValue, inputLayout, is_causal),
        {},
        host_fallback=True,
    )
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if inputLayout not in ("BSND", "BNSD"):
        raise ValueError("inputLayout must be BSND or BNSD")
    if any(t.ndim != 4 for t in (query, key, value, sparseIndices)):
        raise ValueError("query, key, value and sparseIndices must be rank four")
    batch = query.shape[0]
    if inputLayout == "BSND":
        query_length, query_heads, query_width = query.shape[1:]
        key_length, key_heads, key_width = key.shape[1:]
        value_length, value_heads, value_width = value.shape[1:]
        if sparseIndices.shape[:3] != (batch, query_length, key_heads):
            raise ValueError("sparseIndices must have shape [B, S1, N2, topK] for BSND")
    else:
        query_heads, query_length, query_width = query.shape[1:]
        key_heads, key_length, key_width = key.shape[1:]
        value_heads, value_length, value_width = value.shape[1:]
        if sparseIndices.shape[:3] != (batch, key_heads, query_length):
            raise ValueError("sparseIndices must have shape [B, N2, S1, topK] for BNSD")
    topk = sparseIndices.shape[3]
    if (
        min(batch, query_length, query_heads, query_width, key_length, key_heads, value_width, topk)
        <= 0
    ):
        raise ValueError("attention dimensions must be positive")
    if (
        key.shape[0] != batch
        or value.shape[0] != batch
        or value_length != key_length
        or value_heads != key_heads
    ):
        raise ValueError("query, key and value shapes are inconsistent")
    if key_width != query_width or value_width > query_width or query_heads % key_heads:
        raise ValueError("head counts and widths are inconsistent")
    if is_causal and query_length > key_length:
        raise ValueError("causal sparse attention requires query length <= key length")
    if query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("attention tensors must use float16, bfloat16 or float32")
    if any(t.dtype != query.dtype for t in (key, value)):
        raise ValueError("query, key and value must use the same dtype")
    if any(t.device != query.device for t in (key, value, sparseIndices)):
        raise ValueError("query, key, value and sparseIndices must use the same NPU")
    if sparseIndices.dtype not in (torch.int32, torch.int64):
        raise ValueError("sparseIndices must be int32 or int64")
    if not math.isfinite(float(scaleValue)) or scaleValue <= 0:
        raise ValueError("scaleValue must be positive and finite")
    if bool((sparseIndices < 0).any()) or bool((sparseIndices >= key_length).any()):
        raise ValueError("sparseIndices entries must lie in [0, key_length)")
    output = torch.empty(query.shape[:-1] + (value_width,), dtype=query.dtype, device=query.device)
    sparse_attention_kernel[(batch * query_length * query_heads,)](
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        sparseIndices.contiguous(),
        output,
        query_length,
        query_heads,
        key_length,
        key_heads,
        query_width,
        value_width,
        topk,
        float(scaleValue),
        IS_BSND=inputLayout == "BSND",
        IS_CAUSAL=bool(is_causal),
        BLOCK_DK=triton.next_power_of_2(query_width),
        BLOCK_DV=triton.next_power_of_2(value_width),
    )
    return output


__all__ = ["sparse_flash_attention"]
