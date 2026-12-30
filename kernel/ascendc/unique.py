"""Ascend C composite route for ``unique``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def unique(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    return_inverse = args[1] if len(args) > 1 else kwargs.get("return_inverse", False)
    if x is not None and x.device.type == "npu" and int(x.numel()) > 5_000_000:
        from ..torch.unique import unique as reference

        return run_reference(reference, args, kwargs)
    if x is not None and x.device.type == "npu" and x.dtype == torch.int32:
        from .runtime import launch_unique_i32
        return launch_unique_i32(x, return_inverse)
    from ..torch.unique import unique as reference
    return run_reference(reference, args, kwargs)

__all__=["unique"]
