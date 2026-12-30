"""Triton kernel for Kimi delta attention."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def kimi_delta_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        decay_ptr,
        beta_ptr,
        state_ptr,
        output_ptr,
        final_state_ptr,
        sequence_length,
        heads,
        key_width,
        value_width,
        scale,
        USE_NORM: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr,
    ):
        row = tl.program_id(0)
        head = row % heads
        batch = row // heads
        key_columns = tl.arange(0, BLOCK_DK)
        value_columns = tl.arange(0, BLOCK_DV)
        key_mask = key_columns < key_width
        value_mask = value_columns < value_width
        matrix_mask = key_mask[:, None] & value_mask[None, :]
        state_base = (batch * heads + head) * key_width * value_width
        matrix_offsets = state_base + key_columns[:, None] * value_width + value_columns[None, :]
        memory = tl.load(state_ptr + matrix_offsets, mask=matrix_mask, other=0.0).to(tl.float32)
        for token in tl.range(0, sequence_length):
            token_base = (batch * sequence_length + token) * heads + head
            q_base = token_base * key_width
            v_base = token_base * value_width
            query = tl.load(query_ptr + q_base + key_columns, mask=key_mask, other=0.0).to(
                tl.float32
            )
            key = tl.load(key_ptr + q_base + key_columns, mask=key_mask, other=0.0).to(tl.float32)
            value = tl.load(value_ptr + v_base + value_columns, mask=value_mask, other=0.0).to(
                tl.float32
            )
            if USE_NORM:
                query = query * tl.rsqrt(tl.sum(query * query, axis=0) + 1.0e-6)
                key = key * tl.rsqrt(tl.sum(key * key, axis=0) + 1.0e-6)
            decay = tl.exp(
                tl.load(decay_ptr + q_base + key_columns, mask=key_mask, other=0.0).to(tl.float32)
            )
            strength = tl.load(beta_ptr + token_base).to(tl.float32)
            memory = memory * decay[:, None]
            predicted = tl.sum(memory * key[:, None], axis=0)
            correction = (value - predicted) * strength
            memory += key[:, None] * correction[None, :]
            result = tl.sum(memory * (query * scale)[:, None], axis=0)
            output_base = (
                batch * sequence_length + token
            ) * heads * value_width + head * value_width
            tl.store(output_ptr + output_base + value_columns, result, mask=value_mask)
        tl.store(final_state_ptr + matrix_offsets, memory, mask=matrix_mask)


__all__ = ["kimi_delta_kernel"]
