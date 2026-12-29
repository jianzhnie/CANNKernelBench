"""Ascend C composite route for ``q4_0_dequant_matmul``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def q4_0_dequant_matmul(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    qweight = args[1] if len(args) > 1 else kwargs.get("qweight")
    scales = args[2] if len(args) > 2 else kwargs.get("scales")
    out_features = args[3] if len(args) > 3 else kwargs.get("out_features")
    in_features = args[4] if len(args) > 4 else kwargs.get("in_features")
    block_size = args[5] if len(args) > 5 else kwargs.get("block_size", 32)
    quant_type = args[6] if len(args) > 6 else kwargs.get("quant_type", "q4_0")
    if (x is not None and qweight is not None and scales is not None
        and x.device.type == "npu" and qweight.device == x.device and scales.device == x.device
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and qweight.dtype in (torch.int8, torch.uint8) and int(block_size) == 32
        and quant_type == "q4_0"):
        from .runtime import launch_q4_0_dequant_matmul
        return launch_q4_0_dequant_matmul(x, qweight, scales, int(out_features), int(in_features))
    from ..torch.q4_0_dequant_matmul import q4_0_dequant_matmul as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["q4_0_dequant_matmul"]
