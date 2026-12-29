"""Triton grouped-query attention kernel."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def gqa_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        output_ptr,
        batch_size,
        query_length,
        query_heads,
        key_length,
        key_heads,
        query_width,
        value_width,
        scale,
        IS_CAUSAL: tl.constexpr,
        BLOCK_WIDTH: tl.constexpr,
    ):
        linear = tl.program_id(0)
        output_index = linear % value_width
        row = linear // value_width
        query_head = row % query_heads
        query_time = (row // query_heads) % query_length
        batch = row // (query_heads * query_length)
        heads_per_group = query_heads // key_heads
        key_head = query_head // heads_per_group
        query_base = ((batch * query_length + query_time) * query_heads + query_head) * query_width
        max_score = -float("inf")
        causal_limit = query_time + key_length - query_length
        for key_time in tl.range(0, key_length):
            score = 0.0
            for offset in tl.range(0, query_width, BLOCK_WIDTH):
                columns = offset + tl.arange(0, BLOCK_WIDTH)
                mask = columns < query_width
                q_values = tl.load(query_ptr + query_base + columns, mask=mask, other=0.0).to(
                    tl.float32
                )
                key_base = ((batch * key_length + key_time) * key_heads + key_head) * query_width
                k_values = tl.load(key_ptr + key_base + columns, mask=mask, other=0.0).to(
                    tl.float32
                )
                score += tl.sum(q_values * k_values, axis=0)
            if IS_CAUSAL:
                score = tl.where(key_time <= causal_limit, score * scale, -float("inf"))
            else:
                score *= scale
            max_score = tl.maximum(max_score, score)
        denominator = 0.0
        for key_time in tl.range(0, key_length):
            score = 0.0
            for offset in tl.range(0, query_width, BLOCK_WIDTH):
                columns = offset + tl.arange(0, BLOCK_WIDTH)
                mask = columns < query_width
                q_values = tl.load(query_ptr + query_base + columns, mask=mask, other=0.0).to(
                    tl.float32
                )
                key_base = ((batch * key_length + key_time) * key_heads + key_head) * query_width
                k_values = tl.load(key_ptr + key_base + columns, mask=mask, other=0.0).to(
                    tl.float32
                )
                score += tl.sum(q_values * k_values, axis=0)
            if IS_CAUSAL:
                score = tl.where(key_time <= causal_limit, score * scale, -float("inf"))
            else:
                score *= scale
            denominator += tl.exp(score - max_score)
        result = 0.0
        for key_time in tl.range(0, key_length):
            score = 0.0
            for offset in tl.range(0, query_width, BLOCK_WIDTH):
                columns = offset + tl.arange(0, BLOCK_WIDTH)
                mask = columns < query_width
                q_values = tl.load(query_ptr + query_base + columns, mask=mask, other=0.0).to(
                    tl.float32
                )
                key_base = ((batch * key_length + key_time) * key_heads + key_head) * query_width
                k_values = tl.load(key_ptr + key_base + columns, mask=mask, other=0.0).to(
                    tl.float32
                )
                score += tl.sum(q_values * k_values, axis=0)
            if IS_CAUSAL:
                score = tl.where(key_time <= causal_limit, score * scale, -float("inf"))
            else:
                score *= scale
            probability = tl.exp(score - max_score) / denominator
            value_base = ((batch * key_length + key_time) * key_heads + key_head) * value_width
            result += probability * tl.load(value_ptr + value_base + output_index).to(tl.float32)
        tl.store(output_ptr + linear, result)


__all__ = ["gqa_kernel"]
