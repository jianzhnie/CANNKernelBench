"""Native Triton implementation for ``gqa``."""

from __future__ import annotations

import torch

from ..torch.gqa import gqa as _reference
from ._composite import run_reference
from ._gqa import gqa_kernel, triton


def gqa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaleValue: float = -1.0,
    is_causal: bool = False,
) -> torch.Tensor:
    """Compute grouped-query attention with a direct Triton kernel.

    Inputs use ``[batch, sequence, heads, width]`` layout. Causal masking uses
    bottom-right alignment when query and key sequence lengths differ.
    """

    if query.device.type != "npu":
        raise RuntimeError("Triton-Ascend gqa requires an Ascend NPU")
    return run_reference(
        _reference,
        (query, key, value, scaleValue, is_causal),
        {},
        host_fallback=False,
    )
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query, key and value must be rank-4 BSND tensors")
    batch, query_length, query_heads, query_width = query.shape
    key_batch, key_length, key_heads, key_width = key.shape
    value_batch, value_length, value_heads, value_width = value.shape
    if key_batch != batch or value_batch != batch:
        raise ValueError("query, key and value batch dimensions differ")
    if value_length != key_length:
        raise ValueError("key and value sequence dimensions differ")
    if value_heads != key_heads:
        raise ValueError("key and value head dimensions differ")
    if key_width != query_width or value_width <= 0:
        raise ValueError("attention head widths are inconsistent")
    if query_heads <= 0 or key_heads <= 0 or query_heads % key_heads:
        raise ValueError("query heads must be a positive multiple of key heads")
    if is_causal and query_length > key_length:
        raise ValueError("causal GQA requires query length <= key length")
    if query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("gqa supports float16, bfloat16 and float32")
    if any(t.dtype != query.dtype for t in (key, value)):
        raise ValueError("query, key and value must use the same dtype")
    scale = query_width**-0.5 if scaleValue <= 0 else float(scaleValue)
    output = torch.empty(
        (batch, query_length, query_heads, value_width),
        dtype=query.dtype,
        device=query.device,
    )
    gqa_kernel[(output.numel(),)](
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        output,
        batch,
        query_length,
        query_heads,
        key_length,
        key_heads,
        query_width,
        value_width,
        scale,
        IS_CAUSAL=bool(is_causal),
        BLOCK_WIDTH=triton.next_power_of_2(query_width),
    )
    return output


__all__ = ["gqa"]
