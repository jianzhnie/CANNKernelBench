"""Native Triton implementation for ``dequant_swiglu_quant``."""

import torch

from ._native_fused import dequant_swiglu_quant_kernel, triton


def dequant_swiglu_quant(
    x: torch.Tensor,
    weight_scale: torch.Tensor | None = None,
    activation_scale: torch.Tensor | None = None,
    quant_scale: torch.Tensor | None = None,
    activate_left: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize, apply SwiGLU and quantize each token with Triton."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend dequant_swiglu_quant requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim != 2 or x.shape[-1] % 2:
        raise ValueError("x must be a rank-2 tensor with an even last dimension")
    if x.dtype not in (torch.int32, torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("x must be int32 or floating point")
    rows, width = x.shape
    half = width // 2
    if x.dtype == torch.int32:
        if weight_scale is None or activation_scale is None:
            raise ValueError("int32 x requires weight_scale and activation_scale")
        if tuple(weight_scale.shape) != (1, width) or tuple(activation_scale.shape) != (rows,):
            raise ValueError("dequantization scales have incompatible shapes")
    elif weight_scale is not None or activation_scale is not None:
        raise ValueError("floating point x does not accept dequantization scales")
    if quant_scale is not None and tuple(quant_scale.shape) not in ((half,), (1, half)):
        raise ValueError("quant_scale must have shape [H] or [1,H]")
    output = torch.empty((rows, half), dtype=torch.int8, device=x.device)
    scales = torch.empty((rows,), dtype=torch.float32, device=x.device)
    block_size = min(1024, triton.next_power_of_2(max(1, half)))
    if block_size > 8192:
        raise ValueError("last dimension is too wide for the native Triton kernel")
    dummy_weight = torch.ones((width,), dtype=torch.float32, device=x.device)
    dummy_activation = torch.ones((rows,), dtype=torch.float32, device=x.device)
    dummy_quant = torch.ones((half,), dtype=torch.float32, device=x.device)
    dequant_swiglu_quant_kernel[(rows,)](
        x.contiguous(),
        weight_scale.reshape(-1).contiguous() if weight_scale is not None else dummy_weight,
        activation_scale.contiguous() if activation_scale is not None else dummy_activation,
        quant_scale.reshape(-1).contiguous() if quant_scale is not None else dummy_quant,
        output,
        scales,
        rows,
        width,
        half,
        HAS_DEQUANT=x.dtype == torch.int32,
        HAS_QUANT_SCALE=quant_scale is not None,
        ACTIVATE_LEFT=activate_left,
        BLOCK_SIZE=block_size,
    )
    return output, scales


__all__ = ["dequant_swiglu_quant"]
