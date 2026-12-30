"""Native Triton implementation for ``compressed_sparse_attention_core``."""

from __future__ import annotations

import math

import torch

from ._compressed_attention import compressed_attention_kernel, triton


def compressed_sparse_attention_core(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    window_kv: torch.Tensor,
    compressed_indices: torch.Tensor,
    attn_sink: torch.Tensor,
    query_start: int = 0,
    scaleValue: float = -1.0,
) -> torch.Tensor:
    """Compute sink-augmented compressed and sliding-window attention."""

    if query.device.type != "npu":
        raise RuntimeError("Triton-Ascend compressed_sparse_attention_core requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if query.ndim != 4 or compressed_kv.ndim != 3 or window_kv.ndim != 3:
        raise ValueError("query must be [B, S, H, D] and KV tensors [B, L, D]")
    if compressed_indices.ndim != 3:
        raise ValueError("compressed_indices must be [B, S, K]")
    batch, sequence_length, heads, width = query.shape
    if not isinstance(query_start, int) or isinstance(query_start, bool) or query_start < 0:
        raise ValueError("query_start must be a nonnegative integer")
    window_length = sequence_length + min(query_start, 127)
    compressed_length = (query_start + sequence_length) // 4
    topk = compressed_indices.shape[-1]
    if compressed_kv.shape != (batch, compressed_length, width):
        raise ValueError("compressed_kv shape does not match query_start")
    if window_kv.shape != (batch, window_length, width):
        raise ValueError("window_kv shape does not match query_start")
    if compressed_indices.shape[:2] != (batch, sequence_length) or topk <= 0:
        raise ValueError("compressed_indices shape is invalid")
    if attn_sink.shape != (heads,):
        raise ValueError("attn_sink must have shape [H]")
    if query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("query and KV tensors must use float16, bfloat16 or float32")
    if any(t.dtype != query.dtype for t in (compressed_kv, window_kv)):
        raise ValueError("query and KV tensors must use the same dtype")
    if (
        compressed_indices.dtype not in (torch.int32, torch.int64)
        or attn_sink.dtype != torch.float32
    ):
        raise ValueError("indices must be integer and attn_sink must be float32")
    if not math.isfinite(float(scaleValue)):
        raise ValueError("scaleValue must be finite")
    if any(bool((~torch.isfinite(t)).any()) for t in (query, compressed_kv, window_kv, attn_sink)):
        raise ValueError("attention tensors must contain finite values")
    if any(
        t.device != query.device for t in (compressed_kv, window_kv, compressed_indices, attn_sink)
    ):
        raise ValueError("all tensors must use the same NPU")
    scale = width**-0.5 if scaleValue <= 0 else float(scaleValue)
    output = torch.empty_like(query)
    compressed_attention_kernel[(batch * sequence_length * heads,)](
        query.contiguous(),
        compressed_kv.contiguous(),
        window_kv.contiguous(),
        compressed_indices.contiguous(),
        attn_sink.contiguous(),
        output,
        batch,
        sequence_length,
        heads,
        width,
        compressed_length,
        topk,
        query_start,
        scale,
        BLOCK_D=triton.next_power_of_2(width),
    )
    return output


__all__ = ["compressed_sparse_attention_core"]
