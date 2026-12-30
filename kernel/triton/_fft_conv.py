"""Triton epilogue kernel for the FFT convolution."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def fft_conv_residual_kernel(
        convolution_ptr,
        input_ptr,
        bias_ptr,
        output_ptr,
        total,
        channels,
        length,
        BLOCK_SIZE: tl.constexpr,
    ):
        linear = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        active = linear < total
        channel = (linear // length) % channels
        convolution = tl.load(convolution_ptr + linear, mask=active, other=0.0).to(tl.float32)
        input_value = tl.load(input_ptr + linear, mask=active, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + channel, mask=active, other=0.0).to(tl.float32)
        tl.store(output_ptr + linear, convolution + input_value * bias, mask=active)


__all__ = ["fft_conv_residual_kernel"]
