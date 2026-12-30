"""Triton kernel for compressed sparse attention core."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def compressed_attention_kernel(
        query_ptr,
        compressed_ptr,
        window_ptr,
        indices_ptr,
        sink_ptr,
        output_ptr,
        batch_size,
        sequence_length,
        heads,
        width,
        compressed_length,
        topk,
        query_start,
        scale,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        head = row % heads
        time = (row // heads) % sequence_length
        batch = row // (heads * sequence_length)
        columns = tl.arange(0, BLOCK_D)
        mask = columns < width
        query_base = ((batch * sequence_length + time) * heads + head) * width
        query_values = tl.load(query_ptr + query_base + columns, mask=mask, other=0.0).to(
            tl.float32
        )
        absolute_time = query_start + time
        window_start = tl.maximum(query_start - 127, 0)
        sink = tl.load(sink_ptr + head).to(tl.float32)
        max_score = sink
        for window_slot in tl.range(0, 128):
            raw_position = absolute_time - 127 + window_slot
            valid = (raw_position >= 0) & (raw_position <= absolute_time)
            window_index = tl.maximum(raw_position - window_start, 0)
            key_base = (
                batch * (sequence_length + tl.minimum(query_start, 127)) + window_index
            ) * width
            key_values = tl.load(window_ptr + key_base + columns, mask=mask, other=0.0).to(
                tl.float32
            )
            score = tl.sum(query_values * key_values, axis=0) * scale
            max_score = tl.maximum(max_score, tl.where(valid, score, -float("inf")))
        for slot in tl.range(0, topk):
            index_base = (batch * sequence_length + time) * topk + slot
            compressed_index = tl.load(indices_ptr + index_base).to(tl.int32)
            valid = (compressed_index >= 0) & (compressed_index < compressed_length)
            valid = valid & ((compressed_index + 1) * 4 <= absolute_time + 1)
            safe_index = tl.maximum(compressed_index, 0)
            key_base = (batch * compressed_length + safe_index) * width
            key_values = tl.load(compressed_ptr + key_base + columns, mask=mask, other=0.0).to(
                tl.float32
            )
            score = tl.sum(query_values * key_values, axis=0) * scale
            max_score = tl.maximum(max_score, tl.where(valid, score, -float("inf")))
        denominator = tl.exp(sink - max_score)
        result = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for window_slot in tl.range(0, 128):
            raw_position = absolute_time - 127 + window_slot
            valid = (raw_position >= 0) & (raw_position <= absolute_time)
            window_index = tl.maximum(raw_position - window_start, 0)
            key_base = (
                batch * (sequence_length + tl.minimum(query_start, 127)) + window_index
            ) * width
            key_values = tl.load(window_ptr + key_base + columns, mask=mask, other=0.0).to(
                tl.float32
            )
            score = tl.sum(query_values * key_values, axis=0) * scale
            probability = tl.where(valid, tl.exp(score - max_score), 0.0)
            denominator += probability
            result += probability * key_values
        for slot in tl.range(0, topk):
            index_base = (batch * sequence_length + time) * topk + slot
            compressed_index = tl.load(indices_ptr + index_base).to(tl.int32)
            valid = (compressed_index >= 0) & (compressed_index < compressed_length)
            valid = valid & ((compressed_index + 1) * 4 <= absolute_time + 1)
            safe_index = tl.maximum(compressed_index, 0)
            key_base = (batch * compressed_length + safe_index) * width
            key_values = tl.load(compressed_ptr + key_base + columns, mask=mask, other=0.0).to(
                tl.float32
            )
            score = tl.sum(query_values * key_values, axis=0) * scale
            probability = tl.where(valid, tl.exp(score - max_score), 0.0)
            denominator += probability
            result += probability * key_values
        tl.store(output_ptr + query_base + columns, result / denominator, mask=mask)


__all__ = ["compressed_attention_kernel"]
