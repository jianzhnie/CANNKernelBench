"""Triton kernel for deterministic embedding hash lookup/insert."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def embedding_hash_kernel(
        table_keys_ptr,
        table_values_ptr,
        keys_ptr,
        values_ptr,
        flags_ptr,
        query_count,
        bucket_size,
        embedding_dim,
        FILTER_ENABLED: tl.constexpr,
        FILTER_KEY: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        query = tl.program_id(0)
        key = tl.load(keys_ptr + query).to(tl.int64)
        filtered = False
        if FILTER_ENABLED:
            filtered = key == FILTER_KEY
        slot = key - (key // bucket_size) * bucket_size
        slot = tl.where(slot < 0, slot + bucket_size, slot)
        occupied = tl.load(table_keys_ptr + slot).to(tl.int64) >= 0
        winner = query_count
        if not filtered & occupied:
            for candidate in tl.range(0, query_count):
                candidate_key = tl.load(keys_ptr + candidate).to(tl.int64)
                candidate_slot = candidate_key - (candidate_key // bucket_size) * bucket_size
                candidate_slot = tl.where(
                    candidate_slot < 0, candidate_slot + bucket_size, candidate_slot
                )
                candidate_active = candidate_slot == slot
                if FILTER_ENABLED:
                    candidate_active = candidate_active & (candidate_key != FILTER_KEY)
                select = candidate_active & (candidate < winner)
                winner = tl.where(select, candidate, winner)
        columns = tl.arange(0, BLOCK_D)
        mask = columns < embedding_dim
        table_offset = slot * embedding_dim + columns
        stored = tl.load(table_values_ptr + table_offset, mask=mask, other=0.0).to(tl.float32)
        winner_key = tl.load(keys_ptr + tl.minimum(winner, query_count - 1)).to(tl.int32)
        key_bits = winner_key * 2654435761
        column_bits = columns.to(tl.int32) * 2654435769
        initialized = ((key_bits ^ column_bits) & 2047).to(tl.float32) * (1.0 / 1024.0) - 1.0
        result = tl.where(filtered, 0.0, tl.where(occupied, stored, initialized))
        flag = tl.where(filtered, 0, tl.where(occupied, 2, tl.where(query == winner, 1, 2)))
        tl.store(values_ptr + query * embedding_dim + columns, result, mask=mask)
        tl.store(flags_ptr + query, flag.to(tl.int32))


__all__ = ["embedding_hash_kernel"]
