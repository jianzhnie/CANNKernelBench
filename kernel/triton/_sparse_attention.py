"""Triton kernel for sparse grouped-query attention."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def sparse_attention_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        indices_ptr,
        output_ptr,
        query_length,
        query_heads,
        key_length,
        key_heads,
        query_width,
        value_width,
        topk,
        scale,
        IS_BSND: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr,
    ):
        row = tl.program_id(0)
        query_head = row % query_heads
        query_time = (row // query_heads) % query_length
        batch = row // (query_heads * query_length)
        group = query_heads // key_heads
        key_head = query_head // group
        query_columns = tl.arange(0, BLOCK_DK)
        query_mask = query_columns < query_width
        if IS_BSND:
            query_base = (
                (batch * query_length + query_time) * query_heads + query_head
            ) * query_width
        else:
            query_base = (
                (batch * query_heads + query_head) * query_length + query_time
            ) * query_width
        query_values = tl.load(
            query_ptr + query_base + query_columns, mask=query_mask, other=0.0
        ).to(tl.float32)
        causal_limit = query_time + key_length - query_length
        max_score = -float("inf")
        has_valid = False
        for sparse_slot in tl.range(0, topk):
            if IS_BSND:
                index_offset = (
                    (batch * query_length + query_time) * key_heads + key_head
                ) * topk + sparse_slot
            else:
                index_offset = (
                    (batch * key_heads + key_head) * query_length + query_time
                ) * topk + sparse_slot
            key_time = tl.load(indices_ptr + index_offset).to(tl.int32)
            valid = key_time >= 0
            if IS_CAUSAL:
                valid = valid & (key_time <= causal_limit)
            if IS_BSND:
                key_base = ((batch * key_length + key_time) * key_heads + key_head) * query_width
            else:
                key_base = ((batch * key_heads + key_head) * key_length + key_time) * query_width
            key_values = tl.load(key_ptr + key_base + query_columns, mask=query_mask, other=0.0).to(
                tl.float32
            )
            score = tl.sum(query_values * key_values, axis=0) * scale
            score = tl.where(valid, score, -float("inf"))
            max_score = tl.maximum(max_score, score)
            has_valid = has_valid | valid
        safe_max = tl.where(has_valid, max_score, 0.0)
        denominator = 0.0
        for sparse_slot in tl.range(0, topk):
            if IS_BSND:
                index_offset = (
                    (batch * query_length + query_time) * key_heads + key_head
                ) * topk + sparse_slot
            else:
                index_offset = (
                    (batch * key_heads + key_head) * query_length + query_time
                ) * topk + sparse_slot
            key_time = tl.load(indices_ptr + index_offset).to(tl.int32)
            valid = key_time >= 0
            if IS_CAUSAL:
                valid = valid & (key_time <= causal_limit)
            if IS_BSND:
                key_base = ((batch * key_length + key_time) * key_heads + key_head) * query_width
            else:
                key_base = ((batch * key_heads + key_head) * key_length + key_time) * query_width
            key_values = tl.load(key_ptr + key_base + query_columns, mask=query_mask, other=0.0).to(
                tl.float32
            )
            score = tl.sum(query_values * key_values, axis=0) * scale
            denominator += tl.where(valid, tl.exp(score - safe_max), 0.0)
        value_columns = tl.arange(0, BLOCK_DV)
        value_mask = value_columns < value_width
        result = tl.zeros((BLOCK_DV,), dtype=tl.float32)
        for sparse_slot in tl.range(0, topk):
            if IS_BSND:
                index_offset = (
                    (batch * query_length + query_time) * key_heads + key_head
                ) * topk + sparse_slot
            else:
                index_offset = (
                    (batch * key_heads + key_head) * query_length + query_time
                ) * topk + sparse_slot
            key_time = tl.load(indices_ptr + index_offset).to(tl.int32)
            valid = key_time >= 0
            if IS_CAUSAL:
                valid = valid & (key_time <= causal_limit)
            if IS_BSND:
                key_base = ((batch * key_length + key_time) * key_heads + key_head) * query_width
            else:
                key_base = ((batch * key_heads + key_head) * key_length + key_time) * query_width
            key_values = tl.load(key_ptr + key_base + query_columns, mask=query_mask, other=0.0).to(
                tl.float32
            )
            score = tl.sum(query_values * key_values, axis=0) * scale
            probability = tl.where(
                valid, tl.exp(score - safe_max) / tl.maximum(denominator, 1.0), 0.0
            )
            if IS_BSND:
                value_base = ((batch * key_length + key_time) * key_heads + key_head) * value_width
            else:
                value_base = ((batch * key_heads + key_head) * key_length + key_time) * value_width
            values = tl.load(value_ptr + value_base + value_columns, mask=value_mask, other=0.0).to(
                tl.float32
            )
            result += probability * values
        if IS_BSND:
            output_base = (
                (batch * query_length + query_time) * query_heads + query_head
            ) * value_width
        else:
            output_base = (
                (batch * query_heads + query_head) * query_length + query_time
            ) * value_width
        tl.store(output_ptr + output_base + value_columns, result, mask=value_mask)


__all__ = ["sparse_attention_kernel"]
