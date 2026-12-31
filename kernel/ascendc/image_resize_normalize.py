"""Standalone Ascend C image resize and normalization."""
from __future__ import annotations
from typing import Any

def image_resize_normalize(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    mean = args[1] if len(args) > 1 else kwargs.get("mean")
    std = args[2] if len(args) > 2 else kwargs.get("std")
    out_h = args[3] if len(args) > 3 else kwargs.get("out_h", 224)
    out_w = args[4] if len(args) > 4 else kwargs.get("out_w", 224)
    align = args[5] if len(args) > 5 else kwargs.get("align_corners", False)
    if any(t is None for t in (x, mean, std)) or x.device.type != "npu":
        raise RuntimeError("Ascend C image_resize_normalize requires NPU tensors")
    if mean.device != x.device or std.device != x.device:
        raise RuntimeError("Ascend C image_resize_normalize requires one NPU device")
    from .runtime import launch_image_resize_normalize
    return launch_image_resize_normalize(x, mean, std, int(out_h), int(out_w), bool(align))

__all__ = ["image_resize_normalize"]
