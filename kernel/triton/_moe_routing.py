"""Triton kernels for MoE token routing."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def moe_routing_kernel(
        tokens_ptr,
        counts_ptr,
        scales_ptr,
        output_ptr,
        output_scales_ptr,
        indices_ptr,
        token_count,
        hidden_size,
        ranks,
        experts,
        HAS_SCALES: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        source = tl.program_id(0)
        columns = tl.arange(0, BLOCK_H)
        valid_columns = columns < hidden_size
        source_remaining = source.to(tl.int64)
        source_rank = source_remaining * 0
        source_expert = source_remaining * 0
        source_found = False
        block_count = ranks * experts
        for block in tl.range(0, block_count):
            rank = (block // experts).to(tl.int64)
            expert = (block % experts).to(tl.int64)
            count = tl.load(counts_ptr + block).to(tl.int64)
            skip = (~source_found) & (source_remaining >= count)
            select = (~source_found) & (~skip)
            source_remaining = tl.where(skip, source_remaining - count, source_remaining)
            source_rank = tl.where(select, rank, source_rank)
            source_expert = tl.where(select, expert, source_expert)
            source_found = source_found | select
        destination = source_remaining * 0
        for block in tl.range(0, block_count):
            rank = (block // experts).to(tl.int64)
            expert = (block % experts).to(tl.int64)
            count = tl.load(counts_ptr + block).to(tl.int64)
            before = (expert < source_expert) | ((expert == source_expert) & (rank < source_rank))
            destination += tl.where(before, count, 0)
        destination += source_remaining
        source_offset = source * hidden_size + columns
        destination_offset = destination * hidden_size + columns
        values = tl.load(tokens_ptr + source_offset, mask=valid_columns).to(tl.float32)
        tl.store(output_ptr + destination_offset, values, mask=valid_columns)
        tl.store(indices_ptr + destination, source.to(tl.int32))
        if HAS_SCALES:
            scale = tl.load(scales_ptr + source)
            tl.store(output_scales_ptr + destination, scale)

    @triton.jit
    def moe_expert_count_kernel(
        counts_ptr,
        output_ptr,
        ranks,
        experts,
    ):
        expert = tl.program_id(0)
        total = tl.full((), 0, tl.int64)
        for rank in tl.range(0, ranks):
            total += tl.load(counts_ptr + rank * experts + expert)
        tl.store(output_ptr + expert, total)


__all__ = ["moe_routing_kernel", "moe_expert_count_kernel"]
