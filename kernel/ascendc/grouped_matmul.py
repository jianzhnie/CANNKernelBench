"""Standalone Ascend C grouped matrix multiplication."""
from __future__ import annotations
from typing import Any

def grouped_matmul(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    weight = args[1] if len(args) > 1 else kwargs.get("weight")
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    group_list = args[3] if len(args) > 3 else kwargs.get("group_list")
    split_item = args[4] if len(args) > 4 else kwargs.get("split_item", 0)
    transpose_weight = args[5] if len(args) > 5 else kwargs.get("transpose_weight", False)
    if x is None or weight is None or x.device.type != "npu":
        raise RuntimeError("Ascend C grouped_matmul requires NPU tensors")
    if weight.device != x.device or (bias is not None and bias.device != x.device):
        raise RuntimeError("Ascend C grouped_matmul requires one NPU device")
    from .runtime import launch_grouped_matmul
    return launch_grouped_matmul(x, weight, bias, group_list, int(split_item), bool(transpose_weight))

__all__ = ["grouped_matmul"]
