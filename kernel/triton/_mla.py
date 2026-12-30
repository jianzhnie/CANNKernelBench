"""Triton kernel for MLA attention."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def mla_kernel(
        q_nope_ptr,
        q_rope_ptr,
        k_nope_ptr,
        k_rope_ptr,
        value_ptr,
        output_ptr,
        query_length,
        query_heads,
        key_length,
        key_heads,
        nope_width,
        rope_width,
        value_width,
        scale,
        IS_BSND: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        BLOCK_NOPE: tl.constexpr,
        BLOCK_ROPE: tl.constexpr,
        BLOCK_VALUE: tl.constexpr,
    ):
        row = tl.program_id(0)
        query_head = row % query_heads
        query_time = (row // query_heads) % query_length
        batch = row // (query_heads * query_length)
        group = query_heads // key_heads
        key_head = query_head // group
        nope_columns = tl.arange(0, BLOCK_NOPE)
        rope_columns = tl.arange(0, BLOCK_ROPE)
        nope_mask = nope_columns < nope_width
        rope_mask = rope_columns < rope_width
        if IS_BSND:
            q_nope_base = (
                (batch * query_length + query_time) * query_heads + query_head
            ) * nope_width
            q_rope_base = (
                (batch * query_length + query_time) * query_heads + query_head
            ) * rope_width
        else:
            q_nope_base = (
                (batch * query_heads + query_head) * query_length + query_time
            ) * nope_width
            q_rope_base = (
                (batch * query_heads + query_head) * query_length + query_time
            ) * rope_width
        query_nope = tl.load(q_nope_ptr + q_nope_base + nope_columns, mask=nope_mask, other=0.0).to(
            tl.float32
        )
        query_rope = tl.load(q_rope_ptr + q_rope_base + rope_columns, mask=rope_mask, other=0.0).to(
            tl.float32
        )
        causal_limit = query_time + key_length - query_length
        max_score = -float("inf")
        for key_time in tl.range(0, key_length):
            if IS_BSND:
                k_nope_base = ((batch * key_length + key_time) * key_heads + key_head) * nope_width
                k_rope_base = ((batch * key_length + key_time) * key_heads + key_head) * rope_width
            else:
                k_nope_base = ((batch * key_heads + key_head) * key_length + key_time) * nope_width
                k_rope_base = ((batch * key_heads + key_head) * key_length + key_time) * rope_width
            key_nope = tl.load(
                k_nope_ptr + k_nope_base + nope_columns, mask=nope_mask, other=0.0
            ).to(tl.float32)
            key_rope = tl.load(
                k_rope_ptr + k_rope_base + rope_columns, mask=rope_mask, other=0.0
            ).to(tl.float32)
            score = (
                tl.sum(query_nope * key_nope, axis=0) + tl.sum(query_rope * key_rope, axis=0)
            ) * scale
            if IS_CAUSAL:
                score = tl.where(key_time <= causal_limit, score, -float("inf"))
            max_score = tl.maximum(max_score, score)
        safe_max = tl.where(max_score == -float("inf"), 0.0, max_score)
        denominator = 0.0
        value_columns = tl.arange(0, BLOCK_VALUE)
        value_mask = value_columns < value_width
        result = tl.zeros((BLOCK_VALUE,), dtype=tl.float32)
        for key_time in tl.range(0, key_length):
            if IS_BSND:
                k_nope_base = ((batch * key_length + key_time) * key_heads + key_head) * nope_width
                k_rope_base = ((batch * key_length + key_time) * key_heads + key_head) * rope_width
            else:
                k_nope_base = ((batch * key_heads + key_head) * key_length + key_time) * nope_width
                k_rope_base = ((batch * key_heads + key_head) * key_length + key_time) * rope_width
            key_nope = tl.load(
                k_nope_ptr + k_nope_base + nope_columns, mask=nope_mask, other=0.0
            ).to(tl.float32)
            key_rope = tl.load(
                k_rope_ptr + k_rope_base + rope_columns, mask=rope_mask, other=0.0
            ).to(tl.float32)
            score = (
                tl.sum(query_nope * key_nope, axis=0) + tl.sum(query_rope * key_rope, axis=0)
            ) * scale
            valid = True
            if IS_CAUSAL:
                valid = key_time <= causal_limit
            probability = tl.where(valid, tl.exp(score - safe_max), 0.0)
            denominator += probability
            if IS_BSND:
                value_base = ((batch * key_length + key_time) * key_heads + key_head) * value_width
            else:
                value_base = ((batch * key_heads + key_head) * key_length + key_time) * value_width
            values = tl.load(value_ptr + value_base + value_columns, mask=value_mask, other=0.0).to(
                tl.float32
            )
            result += probability * values
        result = result / tl.maximum(denominator, 1.0)
        if IS_BSND:
            output_base = (
                (batch * query_length + query_time) * query_heads + query_head
            ) * value_width
        else:
            output_base = (
                (batch * query_heads + query_head) * query_length + query_time
            ) * value_width
        tl.store(output_ptr + output_base + value_columns, result, mask=value_mask)


__all__ = ["mla_kernel"]
