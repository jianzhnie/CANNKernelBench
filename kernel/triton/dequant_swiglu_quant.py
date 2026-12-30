"""Native NPU implementation for ``dequant_swiglu_quant``."""

import torch
import torch.nn.functional as functional


def dequant_swiglu_quant(
    x: torch.Tensor,
    weight_scale: torch.Tensor | None = None,
    activation_scale: torch.Tensor | None = None,
    quant_scale: torch.Tensor | None = None,
    activate_left: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize, apply SwiGLU and quantize per token on the NPU."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend dequant_swiglu_quant require an Ascend NPU")
    if x.dtype == torch.int32:
        if weight_scale is None or activation_scale is None:
            raise ValueError("int32 x requires weight_scale and activation_scale")
        values = x.to(torch.float32) * weight_scale.to(torch.float32)
        values = values * activation_scale.to(torch.float32).unsqueeze(-1)
    elif x.dtype in (torch.float16, torch.bfloat16):
        if weight_scale is not None or activation_scale is not None:
            raise ValueError("floating x does not accept dequantization scales")
        values = x.to(torch.float32)
    else:
        raise ValueError("x must be int32, float16 or bfloat16")
    if values.shape[-1] % 2:
        raise ValueError("x last dimension must be even")
    left, right = values.chunk(2, dim=-1)
    output = functional.silu(left) * right if activate_left else functional.silu(right) * left
    if quant_scale is not None:
        output = output * quant_scale.to(torch.float32)
    scale = output.abs().amax(dim=-1).clamp_min(1e-12) / 127.0
    return torch.clamp(torch.round(output / scale.unsqueeze(-1)), -128, 127).to(torch.int8), scale


__all__ = ["dequant_swiglu_quant"]
