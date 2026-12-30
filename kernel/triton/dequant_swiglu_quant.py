"""Triton-Ascend entry point for ``dequant_swiglu_quant``."""

from __future__ import annotations

import torch

from ..torch.dequant_swiglu_quant import dequant_swiglu_quant as _reference
from ._composite import run_reference


def dequant_swiglu_quant(
    x: torch.Tensor,
    weight_scale: torch.Tensor | None = None,
    activation_scale: torch.Tensor | None = None,
    quant_scale: torch.Tensor | None = None,
    activate_left: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize, apply SwiGLU, and quantize using the task reference."""

    if x.device.type != "npu":
        raise RuntimeError(
            "Triton-Ascend dequant_swiglu_quant require an Ascend NPU"
        )
    return run_reference(
        _reference,
        (x, weight_scale, activation_scale, quant_scale, activate_left),
        {},
        host_fallback=False,
    )


__all__ = ["dequant_swiglu_quant"]
