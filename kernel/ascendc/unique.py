"""Ascend C composite route for ``unique``."""
from __future__ import annotations
from typing import Any
import torch
def unique(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    return_inverse = args[1] if len(args) > 1 else kwargs.get("return_inverse", False)
    if x is None:
        raise TypeError("unique requires an input tensor")
    if x.device.type != "npu":
        raise RuntimeError("Ascend C unique requires an Ascend NPU")
    if x.dtype != torch.int32:
        raise TypeError("Ascend C unique supports only int32")
    from .runtime import launch_unique_i32
    return launch_unique_i32(x, return_inverse)

__all__=["unique"]
