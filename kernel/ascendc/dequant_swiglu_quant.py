"""Ascend C composite route for ``dequant_swiglu_quant``."""
from __future__ import annotations
from typing import Any
import torch

def dequant_swiglu_quant(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    weight_scale = args[1] if len(args) > 1 else kwargs.get("weight_scale")
    activation_scale = args[2] if len(args) > 2 else kwargs.get("activation_scale")
    quant_scale = args[3] if len(args) > 3 else kwargs.get("quant_scale")
    activate_left = args[4] if len(args) > 4 else kwargs.get("activate_left", False)
    if (x is not None and x.device.type == "npu" and x.ndim == 2
        and x.dtype in (torch.int32, torch.float16, torch.bfloat16) and x.shape[-1] % 2 == 0
        and ((x.dtype == torch.int32 and weight_scale is not None and activation_scale is not None)
             or (x.dtype != torch.int32 and weight_scale is None and activation_scale is None))):
        from .runtime import launch_dequant_swiglu_quant
        return launch_dequant_swiglu_quant(x, weight_scale, activation_scale, quant_scale, bool(activate_left))
    raise RuntimeError("Ascend C dequant_swiglu_quant require an Ascend NPU")

__all__=["dequant_swiglu_quant"]
