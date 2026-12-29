"""Ascend C composite route for ``depthwise_conv_2d``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def depthwise_conv_2d(*args: Any, **kwargs: Any) -> Any:
    x=args[0] if args else kwargs.get("x"); filt=args[1] if len(args)>1 else kwargs.get("filter"); bias=args[2] if len(args)>2 else kwargs.get("bias"); strides=args[3] if len(args)>3 else kwargs.get("strides"); pads=args[4] if len(args)>4 else kwargs.get("pads"); dilations=args[5] if len(args)>5 else kwargs.get("dilations",[1,1])
    if x is not None and x.device.type=="npu" and x.dtype==torch.float32 and x.is_contiguous():
        from .runtime import launch_depthwise_conv2d
        return launch_depthwise_conv2d(x,filt,bias,strides,pads,dilations)
    from ..torch.depthwise_conv_2d import depthwise_conv_2d as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["depthwise_conv_2d"]
