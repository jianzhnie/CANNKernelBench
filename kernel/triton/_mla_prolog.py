"""Triton post-processing kernels for MLA Prolog."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def mla_rms_norm_kernel(
        input_ptr, gamma_ptr, output_ptr, rows, width, epsilon, BLOCK_SIZE: tl.constexpr
    ):
        row = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        mask = columns < width
        offsets = row * width + columns
        values = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        gamma = tl.load(gamma_ptr + columns, mask=mask, other=0.0).to(tl.float32)
        mean_square = tl.sum(values * values, axis=0) / width
        tl.store(output_ptr + offsets, values * tl.rsqrt(mean_square + epsilon) * gamma, mask=mask)

    @triton.jit
    def mla_rope_kernel(
        input_ptr, cos_ptr, sin_ptr, output_ptr, rows, width, heads, BLOCK_SIZE: tl.constexpr
    ):
        row = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        mask = columns < width
        offsets = row * width + columns
        angle_offsets = (row // heads) * width + columns
        values = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        cosines = tl.load(cos_ptr + angle_offsets, mask=mask, other=0.0).to(tl.float32)
        sines = tl.load(sin_ptr + angle_offsets, mask=mask, other=0.0).to(tl.float32)
        half = width // 2
        paired = (columns + half) % width
        opposite = (columns + width - half) % width
        second = tl.load(input_ptr + row * width + paired, mask=mask, other=0.0).to(tl.float32)
        first = tl.load(input_ptr + row * width + opposite, mask=mask, other=0.0).to(tl.float32)
        rotated = tl.where(columns < half, -second, first)
        tl.store(output_ptr + offsets, values * cosines + rotated * sines, mask=mask)


__all__ = ["mla_rms_norm_kernel", "mla_rope_kernel"]
