"""Native Triton implementation for ``add_rms_norm_dynamic_quant``."""

import torch

from ._native_fused import add_rms_norm_dynamic_quant_kernel, triton


def add_rms_norm_dynamic_quant(
    x1: torch.Tensor,
    x2: torch.Tensor,
    gamma: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse add, RMSNorm and per-row symmetric int8 quantization."""

    if x1.device.type != "npu":
        raise RuntimeError("Triton-Ascend add_rms_norm_dynamic_quant requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x1.shape != x2.shape or x1.ndim < 1 or gamma.shape != (x1.shape[-1],):
        raise ValueError("x1 and x2 must match and gamma must match the last dimension")
    if x1.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("inputs must use float16, bfloat16 or float32")
    if x2.dtype != x1.dtype or gamma.dtype != x1.dtype:
        raise ValueError("x1, x2 and gamma must use the same dtype")
    width = x1.shape[-1]
    block_size = triton.next_power_of_2(width)
    if block_size > 8192:
        raise ValueError("last dimension is too wide for the native Triton kernel")
    rows = x1.numel() // width
    x1_values = x1.contiguous()
    x2_values = x2.contiguous()
    gamma_values = gamma.contiguous()
    quantized = torch.empty_like(x1_values, dtype=torch.int8)
    added = torch.empty_like(x1_values)
    scales = torch.empty(rows, dtype=torch.float32, device=x1.device)
    add_rms_norm_dynamic_quant_kernel[(rows,)](
        x1_values,
        x2_values,
        gamma_values,
        quantized,
        added,
        scales,
        rows,
        width,
        epsilon,
        BLOCK_SIZE=block_size,
    )
    return quantized, added, scales.reshape(x1.shape[:-1])


__all__ = ["add_rms_norm_dynamic_quant"]
