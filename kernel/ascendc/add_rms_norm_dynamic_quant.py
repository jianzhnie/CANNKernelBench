"""Ascend C composite route for ``add_rms_norm_dynamic_quant``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def add_rms_norm_dynamic_quant(*args: Any, **kwargs: Any) -> Any:
    x1 = args[0] if args else kwargs.get("x1")
    x2 = args[1] if len(args) > 1 else kwargs.get("x2")
    gamma = args[2] if len(args) > 2 else kwargs.get("gamma")
    epsilon = args[3] if len(args) > 3 else kwargs.get("epsilon", 1e-6)
    if (x1 is not None and x2 is not None and gamma is not None
        and x1.device.type == "npu" and x2.device == x1.device and gamma.device == x1.device
        and x1.dtype in (torch.float16, torch.bfloat16)
        and x2.dtype == gamma.dtype == x1.dtype and x1.shape == x2.shape
        and gamma.ndim == 1 and gamma.numel() == x1.shape[-1]):
        from .runtime import launch_add_rms_norm_dynamic_quant
        return launch_add_rms_norm_dynamic_quant(x1, x2, gamma, float(epsilon))
    from ..torch.add_rms_norm_dynamic_quant import add_rms_norm_dynamic_quant as reference
    return run_reference(reference, args, kwargs)

__all__=["add_rms_norm_dynamic_quant"]
