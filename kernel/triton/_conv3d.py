"""Direct Triton kernel for Conv3D filter gradients."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def conv3d_backprop_filter_kernel(
        input_ptr,
        grad_ptr,
        output_ptr,
        total_filters,
        batches,
        input_channels,
        input_depth,
        input_height,
        input_width,
        output_channels,
        output_depth,
        output_height,
        output_width,
        channels_per_group,
        kernel_depth,
        kernel_height,
        kernel_width,
        groups,
        stride_d,
        stride_h,
        stride_w,
        dilation_d,
        dilation_h,
        dilation_w,
        pad_front,
        pad_top,
        pad_left,
        BLOCK_SIZE: tl.constexpr,
    ):
        filter_index = tl.program_id(0)
        kernel_area = kernel_depth * kernel_height * kernel_width
        channel_index = filter_index // kernel_area
        kernel_index = filter_index % kernel_area
        output_channel = channel_index // channels_per_group
        input_channel = channel_index % channels_per_group
        kernel_d = kernel_index // (kernel_height * kernel_width)
        kernel_hw = kernel_index % (kernel_height * kernel_width)
        kernel_h = kernel_hw // kernel_width
        kernel_w = kernel_hw % kernel_width
        group = output_channel // (output_channels // groups)
        input_channel += group * channels_per_group
        positions = batches * output_depth * output_height * output_width
        accumulator = 0.0
        for offset in tl.range(0, positions, BLOCK_SIZE):
            linear = offset + tl.arange(0, BLOCK_SIZE)
            valid = linear < positions
            output_x = linear % output_width
            output_y = (linear // output_width) % output_height
            output_d = (linear // (output_width * output_height)) % output_depth
            batch = linear // (output_width * output_height * output_depth)
            input_d = output_d * stride_d - pad_front + kernel_d * dilation_d
            input_y = output_y * stride_h - pad_top + kernel_h * dilation_h
            input_x = output_x * stride_w - pad_left + kernel_w * dilation_w
            spatial = (
                valid
                & (input_d >= 0)
                & (input_d < input_depth)
                & (input_y >= 0)
                & (input_y < input_height)
                & (input_x >= 0)
                & (input_x < input_width)
            )
            safe_d = tl.where(spatial, input_d, 0)
            safe_y = tl.where(spatial, input_y, 0)
            safe_x = tl.where(spatial, input_x, 0)
            input_offset = (
                ((batch * input_channels + input_channel) * input_depth + safe_d)
                * input_height
                + safe_y
            ) * input_width + safe_x
            grad_offset = (
                ((batch * output_channels + output_channel) * output_depth + output_d)
                * output_height
                + output_y
            ) * output_width + output_x
            values = tl.load(input_ptr + input_offset, mask=spatial, other=0.0).to(tl.float32)
            gradients = tl.load(grad_ptr + grad_offset, mask=valid, other=0.0).to(tl.float32)
            accumulator += tl.sum(values * gradients, axis=0)
        tl.store(output_ptr + filter_index, accumulator)


__all__ = ["conv3d_backprop_filter_kernel"]
