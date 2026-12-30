"""Triton kernels for the tensor-program virtual machine."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def tensor_vm_update_kernel(
        regs_ptr,
        output_ptr,
        mean_ptr,
        width,
        dst_row,
        a_row,
        b_row,
        OP: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        column = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        active = column < width
        linear = row * width + column
        is_destination = active & (row == dst_row)
        current = tl.load(regs_ptr + linear, mask=active, other=0.0).to(tl.float32)
        left_offset = a_row * width + column
        right_offset = b_row * width + column
        left = tl.load(regs_ptr + left_offset, mask=is_destination, other=0.0).to(tl.float32)
        right = tl.load(regs_ptr + right_offset, mask=is_destination, other=0.0).to(tl.float32)
        if OP == 0:
            updated = tl.minimum(tl.maximum(left + right, -10000.0), 10000.0)
        elif OP == 1:
            updated = tl.minimum(tl.maximum(left * right, -10000.0), 10000.0)
        elif OP == 2:
            updated = tl.maximum(left, 0.0)
        elif OP == 3:
            updated = tl.load(mean_ptr).to(tl.float32)
        elif OP == 4:
            updated = tl.maximum(left, right)
        elif OP == 5:
            source_column = (column + width - 1) % width
            source_offset = a_row * width + source_column
            updated = tl.load(regs_ptr + source_offset, mask=is_destination, other=0.0).to(
                tl.float32
            )
        elif OP == 6:
            updated = tl.minimum(tl.maximum(current + left * right, -10000.0), 10000.0)
        else:
            updated = left
        result = tl.where(is_destination, updated, current)
        tl.store(output_ptr + linear, result, mask=active)

    @triton.jit
    def tensor_vm_mean_kernel(
        regs_ptr,
        mean_ptr,
        width,
        source_row,
        BLOCK_WIDTH: tl.constexpr,
    ):
        columns = tl.arange(0, BLOCK_WIDTH)
        mask = columns < width
        values = tl.load(regs_ptr + source_row * width + columns, mask=mask, other=0.0).to(
            tl.float32
        )
        total = tl.sum(values, axis=0)
        tl.store(mean_ptr, total / width)


__all__ = ["tensor_vm_update_kernel", "tensor_vm_mean_kernel"]
