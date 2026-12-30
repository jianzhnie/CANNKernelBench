"""Ascend C composite route for ``dynamic_mx_quant``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def dynamic_mx_quant(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    axis = args[1] if len(args) > 1 else kwargs.get("axis", -1)
    round_mode = args[2] if len(args) > 2 else kwargs.get("round_mode", "rint")
    dst_type = args[3] if len(args) > 3 else kwargs.get("dst_type", 40)
    blocksize = args[4] if len(args) > 4 else kwargs.get("blocksize", 32)
    valid_dst = int(dst_type) in (35, 36, 40, 41)
    valid_round = round_mode in ("rint", "floor", "round")
    valid_round = valid_round and (
        int(dst_type) in (40, 41) or round_mode == "rint"
    )
    valid_block = int(blocksize) > 0 and int(blocksize) % 32 == 0 and int(blocksize) <= 1024
    valid_fp4 = int(dst_type) not in (40, 41) or (
        x is not None and x.ndim >= 1 and x.shape[-1] % 2 == 0
    )
    if False and (x is not None and x.device.type == "npu" and x.ndim >= 1
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and (axis == -1 or axis == x.ndim - 1) and x.numel() <= 2_000_000
        and valid_dst and valid_round and valid_block and valid_fp4):
        from .runtime import launch_dynamic_mx
        return launch_dynamic_mx(x, axis, round_mode, int(dst_type), int(blocksize))
    from ..torch.dynamic_mx_quant import dynamic_mx_quant as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["dynamic_mx_quant"]
