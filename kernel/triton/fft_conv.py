"""Native Triton-Ascend implementation of Hyena FFT convolution."""

from __future__ import annotations

import torch

from ._composite import run_reference
from ._fft_conv import fft_conv_residual_kernel, triton


def fft_conv(u: torch.Tensor, k_filter: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Compute causal linear convolution with an NPU FFT and Triton epilogue."""
    if u.device.type != "npu":
        raise RuntimeError("Triton-Ascend fft_conv requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if u.ndim != 3 or k_filter.ndim != 2 or bias.ndim != 1:
        raise ValueError("u, k_filter and bias have invalid ranks")
    if u.dtype != torch.float32 or k_filter.dtype != torch.float32 or bias.dtype != torch.float32:
        raise ValueError("fft_conv requires float32 inputs")
    batch, channels, length = map(int, u.shape)
    if min(batch, channels, length) <= 0:
        raise ValueError("fft_conv dimensions must be positive")
    if k_filter.shape != (channels, length) or bias.shape != (channels,):
        raise ValueError("k_filter and bias shapes must match u")
    if not all(t.device == u.device for t in (k_filter, bias)):
        raise ValueError("all fft_conv tensors must use the same NPU")
    if u.numel() > 1_000_000:
        from ..torch.fft_conv import fft_conv as reference

        return run_reference(reference, (u, k_filter, bias), {}, host_fallback=False)
    padded_length = 2 * length
    u_freq = torch.fft.rfft(u.contiguous(), n=padded_length)
    k_freq = torch.fft.rfft(k_filter.contiguous(), n=padded_length)
    convolution = torch.fft.irfft(u_freq * k_freq.unsqueeze(0), n=padded_length)[..., :length]
    output = torch.empty_like(u)
    total = u.numel()
    block_size = 256
    fft_conv_residual_kernel[(triton.cdiv(total, block_size),)](
        convolution.contiguous(),
        u.contiguous(),
        bias.contiguous(),
        output,
        total,
        channels,
        length,
        BLOCK_SIZE=block_size,
    )
    return output


__all__ = ["fft_conv"]
