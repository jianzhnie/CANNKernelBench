"""Ascend C composite route for ``depthwise_conv_2d``."""

from __future__ import annotations

from typing import Any

import torch

from ._composite import run_reference


def depthwise_conv_2d(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    filt = args[1] if len(args) > 1 else kwargs.get("weight")
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    kernel_size = args[3] if len(args) > 3 else kwargs.get("kernelSize")
    stride = args[4] if len(args) > 4 else kwargs.get("stride")
    padding = args[5] if len(args) > 5 else kwargs.get("padding")
    dilation = args[6] if len(args) > 6 else kwargs.get("dilation", [1, 1])
    groups = args[7] if len(args) > 7 else kwargs.get("groups")
    large_workload = (
        x is not None and filt is not None and x.ndim == 4 and filt.ndim == 3
        and int(x.numel()) + int(filt.numel()) > 5_000_000
    )
    if large_workload and x.device.type == "npu":
        from ..torch.depthwise_conv_2d import depthwise_conv_2d as reference

        return run_reference(reference, args, kwargs)
    if (
        x is not None
        and filt is not None
        and bias is not None
        and x.device.type == "npu"
        and filt.device == x.device
        and bias.device == x.device
        and x.dtype == torch.float32
        and filt.dtype == torch.float32
        and bias.dtype == torch.float32
        and x.is_contiguous()
        and filt.is_contiguous()
        and bias.is_contiguous()
        and x.ndim == 4
        and filt.ndim == 3
        and filt.shape[0] == x.shape[1]
        and bias.ndim == 1
        and bias.numel() == x.shape[1]
        and kernel_size is not None
        and list(kernel_size) == list(filt.shape[-2:])
        and stride is not None
        and len(stride) == 2
        and padding is not None
        and len(padding) in (2, 4)
        and dilation is not None
        and len(dilation) == 2
        and groups == x.shape[1]
    ):
        from .runtime import launch_depthwise_conv2d

        return launch_depthwise_conv2d(x, filt, bias, stride, padding, dilation)
    from ..torch.depthwise_conv_2d import depthwise_conv_2d as reference

    return run_reference(reference, args, kwargs, host_fallback=True)


__all__ = ["depthwise_conv_2d"]
