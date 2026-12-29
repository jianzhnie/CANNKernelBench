"""Attention kernels used by the Triton-Ascend backend."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional NPU dependency
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def attention_residual_kernel(
        values_ptr,
        x_ptr,
        weight_ptr,
        gamma_ptr,
        output_ptr,
        blocks,
        batch_size,
        time_size,
        stack_size,
        depth,
        alpha,
        epsilon,
        BLOCK_D: tl.constexpr,
    ):
        linear = tl.program_id(0)
        active = linear < blocks
        depth_index = linear % depth
        time_batch = linear // depth
        time = time_batch % time_size
        batch = time_batch // time_size
        scale = tl.rsqrt(depth.to(tl.float32))
        max_score = -float("inf")
        for stack in tl.range(0, stack_size):
            value_base = ((stack * batch_size + batch) * time_size + time) * depth
            square_sum = 0.0
            for offset in tl.range(0, depth, BLOCK_D):
                columns = offset + tl.arange(0, BLOCK_D)
                column_mask = columns < depth
                value_offset = value_base + columns
                values = tl.load(
                    values_ptr + value_offset, mask=column_mask, other=0.0
                ).to(tl.float32)
                square_sum += tl.sum(values * values, axis=0)
            dot_sum = 0.0
            inverse_rms = tl.rsqrt(square_sum / depth + epsilon)
            for offset in tl.range(0, depth, BLOCK_D):
                columns = offset + tl.arange(0, BLOCK_D)
                column_mask = columns < depth
                values = tl.load(
                    values_ptr + value_base + columns, mask=column_mask, other=0.0
                ).to(tl.float32)
                gamma = tl.load(gamma_ptr + columns, mask=column_mask, other=0.0).to(tl.float32)
                weight = tl.load(weight_ptr + columns, mask=column_mask, other=0.0).to(tl.float32)
                dot_sum += tl.sum(values * inverse_rms * gamma * weight, axis=0)
            score = dot_sum * scale
            max_score = tl.maximum(max_score, score)
        denominator = 0.0
        for stack in tl.range(0, stack_size):
            value_base = ((stack * batch_size + batch) * time_size + time) * depth
            square_sum = 0.0
            for offset in tl.range(0, depth, BLOCK_D):
                columns = offset + tl.arange(0, BLOCK_D)
                column_mask = columns < depth
                values = tl.load(
                    values_ptr + value_base + columns, mask=column_mask, other=0.0
                ).to(tl.float32)
                square_sum += tl.sum(values * values, axis=0)
            dot_sum = 0.0
            inverse_rms = tl.rsqrt(square_sum / depth + epsilon)
            for offset in tl.range(0, depth, BLOCK_D):
                columns = offset + tl.arange(0, BLOCK_D)
                column_mask = columns < depth
                values = tl.load(
                    values_ptr + value_base + columns, mask=column_mask, other=0.0
                ).to(tl.float32)
                gamma = tl.load(gamma_ptr + columns, mask=column_mask, other=0.0).to(tl.float32)
                weight = tl.load(weight_ptr + columns, mask=column_mask, other=0.0).to(tl.float32)
                dot_sum += tl.sum(values * inverse_rms * gamma * weight, axis=0)
            score = dot_sum * scale
            denominator += tl.exp(score - max_score)
        aggregate = 0.0
        for stack in tl.range(0, stack_size):
            value_base = ((stack * batch_size + batch) * time_size + time) * depth
            square_sum = 0.0
            for offset in tl.range(0, depth, BLOCK_D):
                columns = offset + tl.arange(0, BLOCK_D)
                column_mask = columns < depth
                values = tl.load(
                    values_ptr + value_base + columns, mask=column_mask, other=0.0
                ).to(tl.float32)
                square_sum += tl.sum(values * values, axis=0)
            dot_sum = 0.0
            inverse_rms = tl.rsqrt(square_sum / depth + epsilon)
            for offset in tl.range(0, depth, BLOCK_D):
                columns = offset + tl.arange(0, BLOCK_D)
                column_mask = columns < depth
                values = tl.load(
                    values_ptr + value_base + columns, mask=column_mask, other=0.0
                ).to(tl.float32)
                gamma = tl.load(gamma_ptr + columns, mask=column_mask, other=0.0).to(tl.float32)
                weight = tl.load(weight_ptr + columns, mask=column_mask, other=0.0).to(tl.float32)
                dot_sum += tl.sum(values * inverse_rms * gamma * weight, axis=0)
            score = dot_sum * scale
            probability = tl.exp(score - max_score) / denominator
            aggregate += probability * tl.load(values_ptr + value_base + depth_index).to(tl.float32)
        x_value = tl.load(x_ptr + time_batch * depth + depth_index).to(tl.float32)
        output = (1.0 - alpha) * x_value + alpha * aggregate
        tl.store(output_ptr + linear, output, mask=active)


__all__ = ["attention_residual_kernel"]
