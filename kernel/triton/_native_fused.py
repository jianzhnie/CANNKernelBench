"""Small standalone Triton kernels shared by fused operator entry points."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional NPU dependency
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def dequant_swiglu_quant_kernel(
        x_ptr,
        weight_scale_ptr,
        activation_scale_ptr,
        quant_scale_ptr,
        y_ptr,
        scale_ptr,
        rows,
        width,
        half,
        HAS_DEQUANT: tl.constexpr,
        HAS_QUANT_SCALE: tl.constexpr,
        ACTIVATE_LEFT: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        mask = columns < half
        left_offset = row * width + columns
        right_offset = left_offset + half
        left = tl.load(x_ptr + left_offset, mask=mask, other=0).to(tl.float32)
        right = tl.load(x_ptr + right_offset, mask=mask, other=0).to(tl.float32)
        if HAS_DEQUANT:
            weight_left = tl.load(weight_scale_ptr + columns, mask=mask, other=1.0).to(tl.float32)
            weight_right = tl.load(
                weight_scale_ptr + half + columns, mask=mask, other=1.0
            ).to(tl.float32)
            activation = tl.load(activation_scale_ptr + row).to(tl.float32)
            left *= weight_left * activation
            right *= weight_right * activation
        first = tl.where(ACTIVATE_LEFT, left, right)
        second = tl.where(ACTIVATE_LEFT, right, left)
        activated = first * tl.sigmoid(first) * second
        if HAS_QUANT_SCALE:
            activated *= tl.load(quant_scale_ptr + columns, mask=mask, other=1.0).to(tl.float32)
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
        tl.store(y_ptr + row * half + columns, quantized, mask=mask)
        tl.store(scale_ptr + row, scale)

    @triton.jit
    def add_rms_norm_dynamic_quant_kernel(
        x1_ptr,
        x2_ptr,
        gamma_ptr,
        y_ptr,
        xout_ptr,
        scale_ptr,
        rows,
        width,
        epsilon,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        mask = columns < width
        offsets = row * width + columns
        x1 = tl.load(x1_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x2_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        gamma = tl.load(gamma_ptr + columns, mask=mask, other=0.0).to(tl.float32)
        added = x1 + x2
        rms = tl.rsqrt(tl.sum(added * added, axis=0) / width + epsilon)
        normalized = added * rms * gamma
        peak = tl.max(tl.abs(normalized), axis=0)
        scale = tl.maximum(peak / 127.0, 1.0e-12)
        scaled = normalized / scale
        magnitude = tl.abs(scaled)
        lower = tl.floor(magnitude)
        fraction = magnitude - lower
        round_up = (fraction > 0.5) | ((fraction == 0.5) & ((lower % 2) == 1))
        rounded = lower + round_up.to(tl.float32)
        quantized = tl.where(scaled < 0.0, -rounded, rounded)
        quantized = tl.maximum(tl.minimum(quantized, 127.0), -128.0)
        tl.store(y_ptr + offsets, quantized, mask=mask)
        tl.store(xout_ptr + offsets, added, mask=mask)
        tl.store(scale_ptr + row, scale)


    @triton.jit
    def categorical_embedding_bag_kernel(
        indices_ptr,
        table_ptr,
        bias_ptr,
        output_ptr,
        batch,
        features,
        bag,
        dimension,
        vocabulary,
        padding_idx,
        MEAN_POOL: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BAG_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        linear = tl.program_id(0)
        total = batch * features * dimension
        offsets = linear * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < total
        feature_dim = offsets % dimension
        feature = (offsets // dimension) % features
        batch_index = offsets // (features * dimension)
        result = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        valid_count = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for slot in tl.static_range(0, BAG_SIZE):
            index_offset = (batch_index * features + feature) * bag + slot
            index = tl.load(indices_ptr + index_offset, mask=mask, other=padding_idx).to(tl.int64)
            valid = mask & (index != padding_idx) & (index >= 0) & (index < vocabulary)
            safe_index = tl.where(valid, index, 0)
            table_offset = safe_index * dimension + feature_dim
            result += tl.load(table_ptr + table_offset, mask=valid, other=0.0).to(tl.float32)
            valid_count += valid.to(tl.float32)
        if MEAN_POOL:
            result = result / tl.maximum(valid_count, 1.0)
        if HAS_BIAS:
            result += tl.load(bias_ptr + feature * dimension + feature_dim, mask=mask, other=0.0)
        tl.store(output_ptr + offsets, result, mask=mask)


__all__ = [
    "add_rms_norm_dynamic_quant_kernel",
    "categorical_embedding_bag_kernel",
    "dequant_swiglu_quant_kernel",
]
