"""Triton kernels for ROIAlign."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def roi_align_kernel(
        input_ptr,
        boxes_ptr,
        output_ptr,
        output_elements,
        channels,
        height,
        width,
        output_height,
        output_width,
        spatial_scale,
        sampling_ratio,
        ALIGNED: tl.constexpr,
        MAX_GRID: tl.constexpr,
    ):
        linear = tl.program_id(0)
        active = linear < output_elements
        pixel = linear % (output_height * output_width)
        roi = linear // (channels * output_height * output_width)
        channel = (linear // (output_height * output_width)) % channels
        output_y = pixel // output_width
        output_x = pixel % output_width

        box_base = roi * 5
        batch_index = tl.cast(tl.load(boxes_ptr + box_base), tl.int32)
        start_x = tl.load(boxes_ptr + box_base + 1).to(tl.float32) * spatial_scale
        start_y = tl.load(boxes_ptr + box_base + 2).to(tl.float32) * spatial_scale
        end_x = tl.load(boxes_ptr + box_base + 3).to(tl.float32) * spatial_scale
        end_y = tl.load(boxes_ptr + box_base + 4).to(tl.float32) * spatial_scale
        if ALIGNED:
            start_x -= 0.5
            start_y -= 0.5
            end_x -= 0.5
            end_y -= 0.5
        roi_width = end_x - start_x
        roi_height = end_y - start_y
        if not ALIGNED:
            roi_width = tl.maximum(roi_width, 1.0)
            roi_height = tl.maximum(roi_height, 1.0)
        bin_width = roi_width / output_width
        bin_height = roi_height / output_height
        if sampling_ratio > 0:
            grid_x = sampling_ratio
            grid_y = sampling_ratio
        else:
            grid_x = tl.maximum(tl.ceil(roi_width / output_width), 1).to(tl.int32)
            grid_y = tl.maximum(tl.ceil(roi_height / output_height), 1).to(tl.int32)

        total = 0.0
        for sample_y in tl.range(0, MAX_GRID):
            for sample_x in tl.range(0, MAX_GRID):
                valid_sample = (sample_y < grid_y) & (sample_x < grid_x)
                y = start_y + output_y * bin_height
                y += (sample_y.to(tl.float32) + 0.5) * bin_height / grid_y
                x = start_x + output_x * bin_width
                x += (sample_x.to(tl.float32) + 0.5) * bin_width / grid_x
                y = tl.maximum(y, 0.0)
                x = tl.maximum(x, 0.0)
                y_low = tl.cast(y, tl.int32)
                x_low = tl.cast(x, tl.int32)
                y_high = tl.minimum(y_low + 1, height - 1)
                x_high = tl.minimum(x_low + 1, width - 1)
                y_edge = y_low >= height - 1
                x_edge = x_low >= width - 1
                y = tl.where(y_edge, y_low.to(tl.float32), y)
                x = tl.where(x_edge, x_low.to(tl.float32), x)
                ly = y - y_low.to(tl.float32)
                lx = x - x_low.to(tl.float32)
                hy = 1.0 - ly
                hx = 1.0 - lx
                row_base = (batch_index * channels + channel) * height * width
                v1 = tl.load(input_ptr + row_base + y_low * width + x_low).to(tl.float32)
                v2 = tl.load(input_ptr + row_base + y_low * width + x_high).to(tl.float32)
                v3 = tl.load(input_ptr + row_base + y_high * width + x_low).to(tl.float32)
                v4 = tl.load(input_ptr + row_base + y_high * width + x_high).to(tl.float32)
                sample = hy * hx * v1 + hy * lx * v2 + ly * hx * v3 + ly * lx * v4
                total += tl.where(valid_sample, sample, 0.0)
        denominator = grid_x * grid_y
        result = total / denominator
        tl.store(output_ptr + linear, result, mask=active)


__all__ = ["roi_align_kernel"]
