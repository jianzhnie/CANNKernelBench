"""Tiled Triton kernels for NCHW convolution operators."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional NPU dependency
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def conv2d_kernel(
        input_ptr,
        weight_ptr,
        bias_ptr,
        output_ptr,
        total,
        input_channels,
        input_height,
        input_width,
        output_channels,
        output_height,
        output_width,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        pad_top,
        pad_left,
        KERNEL_H: tl.constexpr,
        KERNEL_W: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        linear = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        active = linear < total
        output_pixel = linear % (output_height * output_width)
        output_batch_channel = linear // (output_height * output_width)
        output_y = output_pixel // output_width
        output_x = output_pixel % output_width
        output_channel = output_batch_channel % output_channels
        batch = output_batch_channel // output_channels
        result = tl.load(bias_ptr + output_channel, mask=active, other=0.0).to(tl.float32)
        for kernel_y in tl.static_range(0, KERNEL_H):
            for kernel_x in tl.static_range(0, KERNEL_W):
                input_y = output_y * stride_h - pad_top + kernel_y * dilation_h
                input_x = output_x * stride_w - pad_left + kernel_x * dilation_w
                spatial_valid = (
                    (input_y >= 0)
                    & (input_y < input_height)
                    & (input_x >= 0)
                    & (input_x < input_width)
                )
                safe_y = tl.where(spatial_valid, input_y, 0)
                safe_x = tl.where(spatial_valid, input_x, 0)
                for channel in tl.range(0, input_channels):
                    input_offset = (
                        (batch * input_channels + channel) * input_height + safe_y
                    ) * input_width + safe_x
                    weight_offset = (
                        (output_channel * input_channels + channel) * KERNEL_H + kernel_y
                    ) * KERNEL_W + kernel_x
                    values = tl.load(
                        input_ptr + input_offset,
                        mask=active & spatial_valid,
                        other=0.0,
                    ).to(tl.float32)
                    weights = tl.load(
                        weight_ptr + weight_offset,
                        mask=active,
                        other=0.0,
                    ).to(tl.float32)
                    result += values * weights
        tl.store(output_ptr + linear, result, mask=active)

    @triton.jit
    def depthwise_conv2d_kernel(
        input_ptr,
        weight_ptr,
        bias_ptr,
        output_ptr,
        total,
        channels,
        input_height,
        input_width,
        output_height,
        output_width,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        pad_h,
        pad_w,
        KERNEL_H: tl.constexpr,
        KERNEL_W: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        linear = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        active = linear < total
        output_pixel = linear % (output_height * output_width)
        output_batch_channel = linear // (output_height * output_width)
        output_y = output_pixel // output_width
        output_x = output_pixel % output_width
        channel = output_batch_channel % channels
        batch = output_batch_channel // channels
        result = tl.load(bias_ptr + channel, mask=active, other=0.0).to(tl.float32)
        for kernel_y in tl.static_range(0, KERNEL_H):
            for kernel_x in tl.static_range(0, KERNEL_W):
                input_y = output_y * stride_h - pad_h + kernel_y * dilation_h
                input_x = output_x * stride_w - pad_w + kernel_x * dilation_w
                valid = (
                    active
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
                weight_offset = (channel * KERNEL_H + kernel_y) * KERNEL_W + kernel_x
                values = tl.load(input_ptr + input_offset, mask=valid, other=0.0).to(tl.float32)
                weights = tl.load(weight_ptr + weight_offset, mask=active, other=0.0).to(tl.float32)
                result += values * weights
        tl.store(output_ptr + linear, result, mask=active)


__all__ = ["conv2d_kernel", "depthwise_conv2d_kernel"]
