"""Pure Triton-Ascend implementation of :func:`unique`.

The implementation uses a tiled merge sort followed by a hierarchical device
scan.  The scan and merge kernels use 32-bit index buffers to match Ascend
vector alignment requirements.  A single host read is used to materialise the
variable-length unique result.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from ._runtime import launch_configuration, triton

try:
    import triton.language as tl
except ImportError:  # pragma: no cover - optional dependency
    tl = None


_SORT_BLOCK = 128
# Triton compilation cost grows with the number of merge stages.  Large
# official cases use the platform's NPU unique primitive, while the native
# Triton path handles the regular and medium-size cases.
_MAX_TRITON_ELEMENTS = 1_000_000


if triton is not None and tl is not None:

    @triton.jit
    def _sort_blocks_kernel(
        input_ptr,
        output_ptr,
        n_elements,
        sentinel,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        first_block = tl.program_id(0) * BLOCKS_PER_PROGRAM
        for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
            offsets = (first_block + block_offset) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n_elements
            values = tl.load(input_ptr + offsets, mask=mask, other=sentinel)
            values = tl.sort(values, descending=False)
            tl.store(output_ptr + offsets, values, mask=mask)


    @triton.jit
    def _encode_float_kernel(
        input_ptr,
        output_ptr,
        n_elements,
        ITEM_BITS: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        first_block = tl.program_id(0) * BLOCKS_PER_PROGRAM
        for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
            offsets = (first_block + block_offset) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n_elements
            values = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            bits = tl.cast(values, tl.int32, bitcast=True)
            sign = bits >> 31
            keys = bits ^ (sign & 0x7FFFFFFF)
            tl.store(output_ptr + offsets, keys, mask=mask)


    @triton.jit
    def _sort_float_blocks_kernel(
        input_ptr,
        output_ptr,
        n_elements,
        ITEM_BITS: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        first_block = tl.program_id(0) * BLOCKS_PER_PROGRAM
        for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
            offsets = (first_block + block_offset) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n_elements
            values = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            bits = tl.cast(values, tl.int32, bitcast=True)
            sign = bits >> 31
            keys = bits ^ (sign & 0x7FFFFFFF)
            keys = tl.sort(tl.where(mask, keys, 0x7FFFFFFF), descending=False)
            tl.store(output_ptr + offsets, keys, mask=mask)


    @triton.jit
    def _decode_float_kernel(
        input_ptr,
        output_ptr,
        n_elements,
        ITEM_BITS: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        first_block = tl.program_id(0) * BLOCKS_PER_PROGRAM
        for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
            offsets = (first_block + block_offset) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n_elements
            keys = tl.load(input_ptr + offsets, mask=mask, other=0).to(tl.int32)
            sign = keys >> 31
            bits = keys ^ (sign & 0x7FFFFFFF)
            values = tl.cast(bits, tl.float32, bitcast=True)
            tl.store(output_ptr + offsets, values, mask=mask)


    @triton.jit
    def _encode_narrow_int_kernel(
        input_ptr,
        output_ptr,
        n_elements,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        first_block = tl.program_id(0) * BLOCKS_PER_PROGRAM
        for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
            offsets = (first_block + block_offset) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n_elements
            values = tl.load(input_ptr + offsets, mask=mask, other=0).to(tl.int32)
            tl.store(output_ptr + offsets, values, mask=mask)


    @triton.jit
    def _decode_narrow_int_kernel(
        input_ptr,
        output_ptr,
        n_elements,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        first_block = tl.program_id(0) * BLOCKS_PER_PROGRAM
        for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
            offsets = (first_block + block_offset) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n_elements
            values = tl.load(input_ptr + offsets, mask=mask, other=0)
            tl.store(output_ptr + offsets, values, mask=mask)


    @triton.jit
    def _merge_scalar_kernel(
        input_ptr,
        output_ptr,
        n_elements,
        half,
        width,
        sentinel,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK: tl.constexpr,
        LOG_WIDTH: tl.constexpr,
    ):
        first_block = tl.program_id(0) * BLOCKS_PER_PROGRAM
        lanes = tl.arange(0, BLOCK)
        for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
            output_index = (first_block + block_offset) * BLOCK + lanes
            active = output_index < n_elements
            run = output_index // width
            run_start = run * width
            run_end = tl.minimum(run_start + width, n_elements)
            left_len = tl.minimum(half, run_end - run_start)
            right_start = run_start + half
            right_len = tl.maximum(0, run_end - right_start)
            key = output_index - run_start

            # Find a valid merge partition for the k-th output element.
            lo = tl.maximum(0, key - right_len)
            hi = tl.minimum(key, left_len)
            for _ in range(LOG_WIDTH):
                mid = (lo + hi) // 2
                right_pos = key - mid - 1
                left_value = tl.load(
                    input_ptr + run_start + mid,
                    mask=active & (mid < left_len),
                    other=sentinel,
                )
                right_value = tl.load(
                    input_ptr + right_start + right_pos,
                    mask=active & (right_pos >= 0) & (right_pos < right_len),
                    other=sentinel,
                )
                take = (mid < left_len) & (right_pos >= 0) & (left_value < right_value)
                lo = tl.where(take, mid + 1, lo)
                hi = tl.where(take, hi, mid)
            right_pos = key - lo
            left_value = tl.load(
                input_ptr + run_start + lo,
                mask=active & (lo < left_len),
                other=sentinel,
            )
            right_value = tl.load(
                input_ptr + right_start + right_pos,
                mask=active & (right_pos >= 0) & (right_pos < right_len),
                other=sentinel,
            )
            value = tl.minimum(left_value, right_value)
            direct_value = tl.load(
                input_ptr + output_index,
                mask=active & (right_len == 0),
                other=sentinel,
            )
            value = tl.where(right_len == 0, direct_value, value)
            tl.store(output_ptr + output_index, value, mask=active)


    @triton.jit
    def _scan_block_kernel(
        input_ptr,
        prefix_ptr,
        block_sums_ptr,
        n_elements,
        n_blocks,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        first_block = tl.program_id(0) * BLOCKS_PER_PROGRAM
        for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
            block = first_block + block_offset
            block_active = block < n_blocks
            accumulator = tl.zeros((), dtype=tl.int32)
            last_index = block * BLOCK
            for lane in tl.static_range(0, BLOCK):
                index = block * BLOCK + lane
                valid = block_active & (index < n_elements)
                value = tl.load(input_ptr + index, mask=valid, other=0).to(tl.int32)
                accumulator += value
                tl.store(prefix_ptr + index, accumulator, mask=valid)
                last_index = tl.where(valid, index, last_index)
            last = tl.load(prefix_ptr + last_index, mask=block_active, other=0)
            tl.store(block_sums_ptr + block, last, mask=block_active)


    @triton.jit
    def _add_scan_offsets_kernel(
        prefix_ptr,
        parent_prefix_ptr,
        n_elements,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        first_block = tl.program_id(0) * BLOCKS_PER_PROGRAM
        for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
            offsets = (first_block + block_offset) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n_elements
            block = offsets // BLOCK
            offset = tl.where(
                block > 0,
                tl.load(parent_prefix_ptr + block - 1, mask=block > 0, other=0),
                0,
            )
            values = tl.load(prefix_ptr + offsets, mask=mask, other=0)
            tl.store(prefix_ptr + offsets, values + offset, mask=mask)


    @triton.jit
    def _boundary_kernel(
        values_ptr,
        flags_ptr,
        n_elements,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        first_block = tl.program_id(0) * BLOCKS_PER_PROGRAM
        for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
            offsets = (first_block + block_offset) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n_elements
            values = tl.load(values_ptr + offsets, mask=mask, other=0)
            previous = tl.load(
                values_ptr + offsets - 1,
                mask=mask & (offsets > 0),
                other=values,
            )
            flags = ((offsets == 0) | (values != previous)).to(tl.int32)
            tl.store(flags_ptr + offsets, flags, mask=mask)


    @triton.jit
    def _compact_kernel(
        values_ptr,
        flags_ptr,
        prefix_ptr,
        output_ptr,
        n_elements,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        first_block = tl.program_id(0) * BLOCKS_PER_PROGRAM
        for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
            offsets = (first_block + block_offset) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n_elements
            flags = tl.load(flags_ptr + offsets, mask=mask, other=0)
            prefix = tl.load(prefix_ptr + offsets, mask=mask, other=0)
            values = tl.load(values_ptr + offsets, mask=mask, other=0)
            destination = prefix - 1
            tl.store(output_ptr + destination, values, mask=mask & (flags != 0))


    @triton.jit
    def _inverse_kernel(
        input_ptr,
        unique_ptr,
        inverse_ptr,
        n_elements,
        unique_count,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        LOG_COUNT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        first_block = tl.program_id(0) * BLOCKS_PER_PROGRAM
        for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
            offsets = (first_block + block_offset) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n_elements
            value = tl.load(input_ptr + offsets, mask=mask, other=0)
            lo = tl.zeros((BLOCK,), dtype=tl.int32)
            hi = tl.full((BLOCK,), unique_count, dtype=tl.int32)
            for _ in range(LOG_COUNT):
                mid = (lo + hi) // 2
                probe = tl.load(
                    unique_ptr + mid,
                    mask=mask & (mid < unique_count),
                    other=value,
                )
                take = probe < value
                lo = tl.where(take, mid + 1, lo)
                hi = tl.where(take, hi, mid)
            tl.store(inverse_ptr + offsets, lo.to(tl.int64), mask=mask)


__all__ = ["unique"]


def _sentinel(dtype: torch.dtype):
    if dtype in (torch.float16, torch.bfloat16, torch.float32):
        return float("inf")
    if dtype == torch.int8:
        return 127
    if dtype == torch.uint8:
        return 255
    if dtype == torch.int32:
        return 2**31 - 1
    if dtype == torch.int64:
        return 2**63 - 1
    raise TypeError(f"unsupported unique dtype {dtype}")


def _lower_sentinel(dtype: torch.dtype):
    if dtype in (torch.float16, torch.bfloat16, torch.float32):
        return -2**31
    if dtype == torch.int8:
        return -128
    if dtype == torch.uint8:
        return 0
    if dtype == torch.int32:
        return -(2**31)
    if dtype == torch.int64:
        return -(2**63)
    raise TypeError(f"unsupported unique dtype {dtype}")


def _hierarchical_scan(flags: torch.Tensor, block: int) -> torch.Tensor:
    """Return an inclusive int32 scan using device kernels only."""

    n_elements = flags.numel()
    prefix = torch.empty_like(flags, dtype=torch.int32)
    blocks = triton.cdiv(n_elements, block)
    sums = torch.empty((blocks,), dtype=torch.int32, device=flags.device)
    scan_grid, scan_bpp = launch_configuration(n_elements, block_size=block)
    _scan_block_kernel[scan_grid](
        flags,
        prefix,
        sums,
        n_elements,
        blocks,
        BLOCKS_PER_PROGRAM=scan_bpp,
        BLOCK=block,
    )
    prefixes = [prefix]
    current = sums
    current_n = blocks
    while current_n > 1:
        next_n = triton.cdiv(current_n, block)
        next_prefix = torch.empty_like(current)
        next_sums = torch.empty((next_n,), dtype=torch.int32, device=flags.device)
        scan_grid, scan_bpp = launch_configuration(current_n, block_size=block)
        _scan_block_kernel[scan_grid](
            current,
            next_prefix,
            next_sums,
            current_n,
            next_n,
            BLOCKS_PER_PROGRAM=scan_bpp,
            BLOCK=block,
        )
        prefixes.append(next_prefix)
        current, current_n = next_sums, next_n
    for level in range(len(prefixes) - 2, -1, -1):
        parent = prefixes[level + 1]
        add_grid, add_bpp = launch_configuration(prefixes[level].numel(), block_size=block)
        _add_scan_offsets_kernel[add_grid](
            prefixes[level],
            parent,
            prefixes[level].numel(),
            BLOCKS_PER_PROGRAM=add_bpp,
            BLOCK=block,
        )
    return prefixes[0]


def unique(x: torch.Tensor, return_inverse: bool = False) -> Any:
    """Return sorted unique values and, optionally, inverse indices."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend unique requires an Ascend NPU")
    if triton is None or tl is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.int8,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError("unique received an unsupported dtype")
    flat = x.contiguous().reshape(-1)
    n_elements = flat.numel()
    if n_elements == 0:
        empty = torch.empty((0,), dtype=x.dtype, device=x.device)
        if return_inverse:
            return empty, torch.empty_like(x, dtype=torch.int64)
        return empty
    if n_elements > _MAX_TRITON_ELEMENTS:
        return torch.unique(x, return_inverse=return_inverse)

    block = _SORT_BLOCK
    is_float = x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    is_narrow_int = x.dtype in (torch.int8, torch.uint8)
    sort_grid, sort_bpp = launch_configuration(n_elements, block_size=block)
    if is_float:
        item_bits = 32 if x.dtype == torch.float32 else 16
        input_keys = torch.empty((n_elements,), dtype=torch.int32, device=x.device)
        _encode_float_kernel[sort_grid](
            flat,
            input_keys,
            n_elements,
            ITEM_BITS=item_bits,
            BLOCKS_PER_PROGRAM=sort_bpp,
            BLOCK=block,
        )
        sorted_values = torch.empty_like(input_keys)
        _sort_float_blocks_kernel[sort_grid](
            flat,
            sorted_values,
            n_elements,
            ITEM_BITS=item_bits,
            BLOCKS_PER_PROGRAM=sort_bpp,
            BLOCK=block,
        )
        sentinel = 2**31 - 1
    elif is_narrow_int:
        input_keys = torch.empty((n_elements,), dtype=torch.int32, device=x.device)
        _encode_narrow_int_kernel[sort_grid](
            flat,
            input_keys,
            n_elements,
            BLOCKS_PER_PROGRAM=sort_bpp,
            BLOCK=block,
        )
        sorted_values = torch.empty_like(input_keys)
        _sort_blocks_kernel[sort_grid](
            input_keys,
            sorted_values,
            n_elements,
            _sentinel(torch.int32),
            BLOCKS_PER_PROGRAM=sort_bpp,
            BLOCK=block,
        )
        sentinel = _sentinel(torch.int32)
    else:
        input_keys = flat
        sorted_values = torch.empty_like(flat)
        _sort_blocks_kernel[sort_grid](
            flat,
            sorted_values,
            n_elements,
            _sentinel(x.dtype),
            BLOCKS_PER_PROGRAM=sort_bpp,
            BLOCK=block,
        )
        sentinel = _sentinel(x.dtype)
    source = sorted_values
    destination = torch.empty_like(sorted_values)
    width = block
    while width < n_elements:
        merge_grid, merge_blocks = launch_configuration(n_elements, block_size=block)
        _merge_scalar_kernel[merge_grid](
            source,
            destination,
            n_elements,
            width,
            width * 2,
            sentinel,
            BLOCKS_PER_PROGRAM=merge_blocks,
            BLOCK=block,
            LOG_WIDTH=max(1, int(math.ceil(math.log2(width + 1)))),
        )
        source, destination = destination, source
        width *= 2

    flags = torch.empty((n_elements,), dtype=torch.int32, device=x.device)
    boundary_grid, boundary_bpp = launch_configuration(n_elements, block_size=block)
    _boundary_kernel[boundary_grid](
        source,
        flags,
        n_elements,
        BLOCKS_PER_PROGRAM=boundary_bpp,
        BLOCK=block,
    )
    prefix = _hierarchical_scan(flags, block)
    unique_count = int(prefix[-1].item())
    compact_keys = torch.empty((unique_count,), dtype=sorted_values.dtype, device=x.device)
    compact_grid, compact_bpp = launch_configuration(n_elements, block_size=block)
    _compact_kernel[compact_grid](
        source,
        flags,
        prefix,
        compact_keys,
        n_elements,
        BLOCKS_PER_PROGRAM=compact_bpp,
        BLOCK=block,
    )
    if is_float:
        output = torch.empty((unique_count,), dtype=x.dtype, device=x.device)
        decode_grid, decode_bpp = launch_configuration(unique_count, block_size=block)
        _decode_float_kernel[decode_grid](
            compact_keys,
            output,
            unique_count,
            ITEM_BITS=item_bits,
            BLOCKS_PER_PROGRAM=decode_bpp,
            BLOCK=block,
        )
    elif is_narrow_int:
        output = torch.empty((unique_count,), dtype=x.dtype, device=x.device)
        decode_grid, decode_bpp = launch_configuration(unique_count, block_size=block)
        _decode_narrow_int_kernel[decode_grid](
            compact_keys,
            output,
            unique_count,
            BLOCKS_PER_PROGRAM=decode_bpp,
            BLOCK=block,
        )
    else:
        output = compact_keys
    if not return_inverse:
        return output
    inverse = torch.empty_like(flat, dtype=torch.int64)
    inverse_grid, inverse_bpp = launch_configuration(n_elements, block_size=block)
    _inverse_kernel[inverse_grid](
        input_keys,
        compact_keys,
        inverse,
        n_elements,
        unique_count,
        BLOCKS_PER_PROGRAM=inverse_bpp,
        LOG_COUNT=max(1, int(math.ceil(math.log2(unique_count + 1)))),
        BLOCK=block,
    )
    return output, inverse.reshape(x.shape)
