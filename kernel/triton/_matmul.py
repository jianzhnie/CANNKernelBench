"""Quantized matrix multiplication kernels for Triton-Ascend."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional NPU dependency
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def quant_matmul_kernel(
        left_ptr,
        right_ptr,
        scale_ptr,
        offset_ptr,
        token_scale_ptr,
        bias_ptr,
        output_ptr,
        total,
        batch_size,
        rows,
        inner,
        columns,
        scale_size,
        bias_size,
        HAS_OFFSET: tl.constexpr,
        HAS_TOKEN_SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        INT_BIAS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        linear = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        active = linear < total
        output_index = linear % (rows * columns)
        batch = linear // (rows * columns)
        row = output_index // columns
        column = output_index % columns
        accumulator = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for inner_index in tl.range(0, inner):
            left_offset = (batch * rows + row) * inner + inner_index
            right_offset = (batch * inner + inner_index) * columns + column
            left = tl.load(left_ptr + left_offset, mask=active, other=0).to(tl.float32)
            right = tl.load(right_ptr + right_offset, mask=active, other=0).to(tl.float32)
            accumulator += left * right
        scale_index = tl.where(scale_size == 1, 0, column)
        accumulator += tl.where(
            INT_BIAS & HAS_BIAS,
            tl.load(bias_ptr + scale_index, mask=active, other=0).to(tl.float32),
            0.0,
        )
        scale = tl.load(scale_ptr + scale_index, mask=active, other=1.0).to(tl.float32)
        accumulator *= scale
        if HAS_OFFSET:
            accumulator += tl.load(offset_ptr + scale_index, mask=active, other=0.0).to(tl.float32)
        if HAS_TOKEN_SCALE:
            accumulator *= tl.load(token_scale_ptr + row, mask=active, other=1.0).to(tl.float32)
        if HAS_BIAS and not INT_BIAS:
            bias_index = tl.where(bias_size == columns, column, batch * columns + column)
            accumulator += tl.load(bias_ptr + bias_index, mask=active, other=0.0).to(tl.float32)
        tl.store(output_ptr + linear, accumulator, mask=active)

    @triton.jit
    def weight_quant_batch_matmul_kernel(
        left_ptr,
        weight_ptr,
        scale_ptr,
        offset_ptr,
        bias_ptr,
        output_ptr,
        total,
        rows,
        inner,
        columns,
        HAS_OFFSET: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        linear = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        active = linear < total
        row = linear // columns
        column = linear % columns
        accumulator = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        scale = tl.load(scale_ptr + column, mask=active, other=1.0).to(tl.float32)
        offset = tl.load(offset_ptr + column, mask=active, other=0.0).to(tl.float32)
        for inner_index in tl.range(0, inner):
            left = tl.load(
                left_ptr + row * inner + inner_index, mask=active, other=0.0
            ).to(tl.float32)
            weight = tl.load(
                weight_ptr + inner_index * columns + column, mask=active, other=0
            ).to(tl.float32)
            accumulator += left * (weight + offset) * scale
        if HAS_BIAS:
            accumulator += tl.load(bias_ptr + column, mask=active, other=0.0).to(tl.float32)
        tl.store(output_ptr + linear, accumulator, mask=active)

    @triton.jit
    def q4_0_dequant_matmul_kernel(
        input_ptr,
        qweight_ptr,
        scale_ptr,
        output_ptr,
        total,
        rows,
        inner,
        columns,
        BLOCK_SIZE: tl.constexpr,
    ):
        linear = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        active = linear < total
        row = linear // columns
        column = linear % columns
        blocks_per_row = inner // 32
        accumulator = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for inner_index in tl.range(0, inner):
            byte_index = (
                column * blocks_per_row * 16
                + (inner_index // 32) * 16
                + (inner_index % 16)
            )
            packed = tl.load(qweight_ptr + byte_index, mask=active, other=0).to(tl.int32)
            high_nibble = (inner_index % 32) >= 16
            code = tl.where(high_nibble, packed >> 4, packed & 0x0F)
            block_scale = tl.load(
                scale_ptr + column * blocks_per_row + inner_index // 32,
                mask=active,
                other=0.0,
            ).to(tl.float32)
            values = tl.load(
                input_ptr + row * inner + inner_index, mask=active, other=0.0
            ).to(tl.float32)
            accumulator += values * (code.to(tl.float32) - 8.0) * block_scale
        tl.store(output_ptr + linear, accumulator, mask=active)

    @triton.jit
    def grouped_matmul_kernel(
        input_ptr,
        weight_ptr,
        bias_ptr,
        starts_ptr,
        ends_ptr,
        output_ptr,
        total,
        rows,
        inner,
        columns,
        HAS_BIAS: tl.constexpr,
        TRANSPOSE_WEIGHT: tl.constexpr,
        EXPERTS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        linear = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        active = linear < total
        row = linear // columns
        column = linear % columns
        expert = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
        for index in tl.static_range(0, EXPERTS):
            start = tl.load(starts_ptr + index)
            end = tl.load(ends_ptr + index)
            selected = (row >= start) & (row < end)
            expert = tl.where(selected, index, expert)
        accumulator = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for inner_index in tl.range(0, inner):
            left = tl.load(
                input_ptr + row * inner + inner_index, mask=active, other=0.0
            ).to(tl.float32)
            if TRANSPOSE_WEIGHT:
                weight_offset = (expert * columns + column) * inner + inner_index
            else:
                weight_offset = (expert * inner + inner_index) * columns + column
            weight = tl.load(weight_ptr + weight_offset, mask=active, other=0.0).to(tl.float32)
            accumulator += left * weight
        if HAS_BIAS:
            bias = tl.load(
                bias_ptr + expert * columns + column, mask=active, other=0.0
            ).to(tl.float32)
            accumulator += bias
        tl.store(output_ptr + linear, accumulator, mask=active)

    @triton.jit
    def grouped_matmul_swiglu_quant_kernel(
        input_ptr,
        weight_ptr,
        weight_scale_ptr,
        input_scale_ptr,
        starts_ptr,
        ends_ptr,
        output_ptr,
        output_scale_ptr,
        rows,
        inner,
        columns,
        experts,
        GROUPS: tl.constexpr,
        BLOCK_COLUMNS: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns_out = columns // 2
        columns_offset = tl.arange(0, BLOCK_COLUMNS)
        active = columns_offset < columns_out
        expert = 0
        for index in tl.static_range(0, GROUPS):
            start = tl.load(starts_ptr + index)
            end = tl.load(ends_ptr + index)
            expert = tl.where((row >= start) & (row < end), index, expert)
        accumulator = tl.zeros((BLOCK_COLUMNS,), dtype=tl.float32)
        for inner_index in tl.range(0, inner):
            input_value = tl.load(input_ptr + row * inner + inner_index).to(tl.float32)
            weight_offset = (expert * inner + inner_index) * columns + columns_offset
            weights = tl.load(weight_ptr + weight_offset, mask=active, other=0).to(tl.float32)
            accumulator += input_value * weights
        input_scale = tl.load(input_scale_ptr + row).to(tl.float32)
        weight_scale = tl.load(
            weight_scale_ptr + expert * columns + columns_offset,
            mask=active,
            other=1.0,
        ).to(tl.float32)
        accumulator *= input_scale * weight_scale
        left = accumulator
        right_offset = columns_out + columns_offset
        right_scale = tl.load(
            weight_scale_ptr + expert * columns + right_offset,
            mask=active,
            other=1.0,
        ).to(tl.float32)
        right = tl.zeros((BLOCK_COLUMNS,), dtype=tl.float32)
        for inner_index in tl.range(0, inner):
            input_value = tl.load(input_ptr + row * inner + inner_index).to(tl.float32)
            weight_offset = (expert * inner + inner_index) * columns + right_offset
            weights = tl.load(weight_ptr + weight_offset, mask=active, other=0).to(tl.float32)
            right += input_value * weights
        right *= input_scale * right_scale
        activated = left * tl.sigmoid(left) * right
        peak = tl.max(tl.abs(activated), axis=0)
        scale = tl.maximum(peak / 127.0, 1.0e-12)
        scaled = activated / scale
        magnitude = tl.abs(scaled)
        lower = tl.floor(magnitude)
        fraction = magnitude - lower
        round_up = (fraction > 0.5) | ((fraction == 0.5) & ((lower % 2) == 1))
        rounded = lower + round_up.to(tl.float32)
        quantized = tl.where(scaled < 0.0, -rounded, rounded)
        quantized = tl.maximum(tl.minimum(quantized, 127.0), -128.0)
        tl.store(output_ptr + row * columns_out + columns_offset, quantized, mask=active)
        tl.store(output_scale_ptr + row, scale)


__all__ = [
    "q4_0_dequant_matmul_kernel",
    "grouped_matmul_kernel",
    "grouped_matmul_swiglu_quant_kernel",
    "quant_matmul_kernel",
    "weight_quant_batch_matmul_kernel",
]
