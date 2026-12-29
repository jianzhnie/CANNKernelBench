"""Triton kernels for small doubly-stochastic Sinkhorn projections."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def mhc_sinkhorn_kernel(
        input_ptr,
        output_ptr,
        batch_size,
        matrix_size,
        iter_step,
        epsilon,
        BLOCK_N: tl.constexpr,
    ):
        batch = tl.program_id(0)
        rows = tl.arange(0, BLOCK_N)[:, None]
        columns = tl.arange(0, BLOCK_N)[None, :]
        valid = (rows < matrix_size) & (columns < matrix_size)
        offsets = batch * matrix_size * matrix_size + rows * matrix_size + columns
        values = tl.load(input_ptr + offsets, mask=valid, other=0.0).to(tl.float32)

        row_max = tl.max(tl.where(valid, values, -float("inf")), axis=1)[:, None]
        values = tl.exp(values - row_max)
        values = tl.where(valid, values, 0.0)
        row_sum = tl.sum(values, axis=1)[:, None]
        values = values / row_sum + epsilon
        values = tl.where(valid, values, 0.0)
        col_sum = tl.sum(values, axis=0)[None, :]
        values = values / (col_sum + epsilon)
        values = tl.where(valid, values, 0.0)

        for _ in tl.range(1, iter_step):
            row_sum = tl.sum(values, axis=1)[:, None]
            values = values / (row_sum + epsilon)
            values = tl.where(valid, values, 0.0)
            col_sum = tl.sum(values, axis=0)[None, :]
            values = values / (col_sum + epsilon)
            values = tl.where(valid, values, 0.0)
        tl.store(output_ptr + offsets, values, mask=valid)


__all__ = ["mhc_sinkhorn_kernel"]
