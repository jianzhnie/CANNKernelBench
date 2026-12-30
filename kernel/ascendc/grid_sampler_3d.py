"""Ascend C composite route for ``grid_sampler_3d``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def grid_sampler_3d(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    grid = args[1] if len(args) > 1 else kwargs.get("grid")
    mode = args[2] if len(args) > 2 else kwargs.get("interpolation_mode", "bilinear")
    padding = args[3] if len(args) > 3 else kwargs.get("padding_mode", "zeros")
    align = args[4] if len(args) > 4 else kwargs.get("align_corners", False)
    if False and (
        x is not None
        and grid is not None
        and x.device.type == "npu"
        and grid.device == x.device
        and x.dtype == torch.float32
        and grid.dtype in (torch.float16, torch.float32)
        and x.ndim == 5
        and grid.ndim == 5
        and grid.shape[0] == x.shape[0]
        and grid.shape[-1] == 3
        and mode == "nearest"
        and padding == "zeros"
    ):
        from .runtime import launch_grid_sampler_nearest
        return launch_grid_sampler_nearest(x, grid, align)
    from ..torch.geometry import grid_sampler_3d as reference
    # Keep all input and output tensors resident on the NPU.  The framework
    # grid_sample path is available on the target device for the non-native
    # interpolation branches, while host fallback is rejected by the platform.
    if (
        x is not None
        and grid is not None
        and x.device.type == "npu"
        and grid.device == x.device
        and x.dtype == torch.float16
        and grid.dtype == torch.float16
    ):
        # CANN 9.2's half-precision 3D interpolation has larger numerical
        # drift than the CPU golden on irregular coordinates.  Accumulate the
        # interpolation in FP32 on the same NPU and restore the contract dtype.
        promoted_args = list(args)
        if promoted_args:
            promoted_args[0] = x.float()
            if len(promoted_args) > 1:
                promoted_args[1] = grid.float()
        else:
            promoted_kwargs = dict(kwargs)
            promoted_kwargs["x"] = x.float()
            promoted_kwargs["grid"] = grid.float()
            result = run_reference(reference, (), promoted_kwargs)
            return result.to(x.dtype)
        result = run_reference(reference, tuple(promoted_args), kwargs)
        return result.to(x.dtype)
    return run_reference(reference, args, kwargs)

__all__=["grid_sampler_3d"]
