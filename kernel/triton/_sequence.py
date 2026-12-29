"""Sequence-oriented Triton kernels."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional NPU dependency
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def aggregate_hidden_grad_input_kernel(
        grad_output_ptr,
        weight_ptr,
        grad_input_ptr,
        sequence_length,
        batch_size,
        hidden_size,
        total,
        HAS_MASK: tl.constexpr,
        mask_ptr,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        active = offsets < total
        hidden = offsets % hidden_size
        time_batch = offsets // hidden_size
        batch = time_batch % batch_size
        time = time_batch // batch_size
        weight0 = tl.load(weight_ptr + hidden).to(tl.float32)
        weight1 = tl.load(weight_ptr + hidden_size + hidden).to(tl.float32)
        weight2 = tl.load(weight_ptr + 2 * hidden_size + hidden).to(tl.float32)
        current = time * batch_size * hidden_size + batch * hidden_size + hidden
        next1 = current + batch_size * hidden_size
        next2 = current + 2 * batch_size * hidden_size
        valid0 = active
        valid1 = active & (time + 1 < sequence_length)
        valid2 = active & (time + 2 < sequence_length)
        if HAS_MASK:
            current_mask = tl.load(mask_ptr + batch * sequence_length + time, mask=valid0, other=0)
            valid0 &= current_mask != 0
            next1_mask = tl.load(
                mask_ptr + batch * sequence_length + time + 1, mask=valid1, other=0
            )
            valid1 &= next1_mask != 0
            next2_mask = tl.load(
                mask_ptr + batch * sequence_length + time + 2, mask=valid2, other=0
            )
            valid2 &= next2_mask != 0
        result = tl.load(grad_output_ptr + current, mask=valid0, other=0.0).to(tl.float32) * weight2
        result += tl.load(grad_output_ptr + next1, mask=valid1, other=0.0).to(tl.float32) * weight1
        result += tl.load(grad_output_ptr + next2, mask=valid2, other=0.0).to(tl.float32) * weight0
        tl.store(grad_input_ptr + offsets, result, mask=active)

    @triton.jit
    def aggregate_hidden_grad_weight_kernel(
        grad_output_ptr,
        input_ptr,
        grad_weight_ptr,
        mask_ptr,
        sequence_length,
        batch_size,
        hidden_size,
        HAS_MASK: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        linear = tl.program_id(0)
        kernel_index = linear // hidden_size
        hidden = linear % hidden_size
        total = sequence_length * batch_size
        result = 0.0
        for offset in tl.range(0, total, BLOCK_SIZE):
            flat = offset + tl.arange(0, BLOCK_SIZE)
            time = flat // batch_size
            batch = flat % batch_size
            input_valid = time < sequence_length - (2 - kernel_index)
            grad_time = time + (2 - kernel_index)
            valid = input_valid & (grad_time < sequence_length)
            input_offset = (time * batch_size + batch) * hidden_size + hidden
            grad_offset = (grad_time * batch_size + batch) * hidden_size + hidden
            if HAS_MASK:
                selected = tl.load(
                    mask_ptr + batch * sequence_length + grad_time,
                    mask=valid,
                    other=0,
                )
                valid &= selected != 0
            values = tl.load(input_ptr + input_offset, mask=valid, other=0.0).to(tl.float32)
            gradients = tl.load(grad_output_ptr + grad_offset, mask=valid, other=0.0).to(tl.float32)
            result += tl.sum(values * gradients, axis=0)
        tl.store(grad_weight_ptr + linear, result)


__all__ = [
    "aggregate_hidden_grad_input_kernel",
    "aggregate_hidden_grad_weight_kernel",
]
