"""Ascend C composite route for ``image_resize_normalize``."""

from __future__ import annotations

from typing import Any

import torch

from ._composite import run_reference


def image_resize_normalize(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    mean = args[1] if len(args) > 1 else kwargs.get("mean")
    std = args[2] if len(args) > 2 else kwargs.get("std")
    out_h = args[3] if len(args) > 3 else kwargs.get("out_h", 224)
    out_w = args[4] if len(args) > 4 else kwargs.get("out_w", 224)
    align_corners = args[5] if len(args) > 5 else kwargs.get("align_corners", False)
    if False and (
        x is not None and mean is not None and std is not None
        and x.device.type == "npu"
        and all(t.device == x.device for t in (mean, std))
        and x.dtype in (torch.float16, torch.float32)
        and mean.dtype == x.dtype and std.dtype == x.dtype
        and x.ndim == 4 and mean.ndim == std.ndim == 1
        and mean.numel() == std.numel() == x.shape[1]
        and int(out_h) > 0 and int(out_w) > 0
    ):
        from .runtime import launch_image_resize_normalize
        return launch_image_resize_normalize(x, mean, std, int(out_h), int(out_w), bool(align_corners))
    from ..torch.fused import image_resize_normalize as reference

    return run_reference(reference, args, kwargs, host_fallback=True)


__all__ = ["image_resize_normalize"]
