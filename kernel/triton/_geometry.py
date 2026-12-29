"""Geometry kernels shared by Triton-Ascend operators."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional NPU dependency
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def dilation_2d_kernel(
        input_ptr,
        filter_ptr,
        output_ptr,
        total,
        channels,
        input_height,
        input_width,
        output_height,
        output_width,
        stride_h,
        stride_w,
        rate_h,
        rate_w,
        pad_top,
        pad_left,
        FILTER_H: tl.constexpr,
        FILTER_W: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < total
        pixel = offsets % (output_height * output_width)
        batch_channel = offsets // (output_height * output_width)
        out_y = pixel // output_width
        out_x = pixel % output_width
        channel = batch_channel % channels
        batch = batch_channel // channels
        result = tl.full((BLOCK_SIZE,), -float("inf"), dtype=tl.float32)
        for filter_y in tl.static_range(0, FILTER_H):
            for filter_x in tl.static_range(0, FILTER_W):
                input_y = out_y * stride_h - pad_top + filter_y * rate_h
                input_x = out_x * stride_w - pad_left + filter_x * rate_w
                valid = (
                    mask
                    & (input_y >= 0)
                    & (input_y < input_height)
                    & (input_x >= 0)
                    & (input_x < input_width)
                )
                safe_y = tl.where(valid, input_y, 0)
                safe_x = tl.where(valid, input_x, 0)
                input_offset = (
                    (batch * channels + channel) * input_height + safe_y
                ) * input_width + safe_x
                filter_offset = (channel * FILTER_H + filter_y) * FILTER_W + filter_x
                values = tl.load(
                    input_ptr + input_offset, mask=valid, other=-float("inf")
                ).to(tl.float32)
                values += tl.load(filter_ptr + filter_offset).to(tl.float32)
                result = tl.maximum(result, values)
        tl.store(output_ptr + offsets, result, mask=mask)


__all__ = ["dilation_2d_kernel"]
