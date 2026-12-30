"""Ascend C composite route for ``mhc_post_grad``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def mhc_post_grad(*args: Any, **kwargs: Any) -> Any:
    grad_output = args[0] if args else kwargs.get("grad_output")
    x = args[1] if len(args) > 1 else kwargs.get("x")
    h_res = args[2] if len(args) > 2 else kwargs.get("h_res")
    h_out = args[3] if len(args) > 3 else kwargs.get("h_out")
    h_post = args[4] if len(args) > 4 else kwargs.get("h_post")
    if (grad_output is not None and x is not None and h_res is not None and h_out is not None and h_post is not None
        and grad_output.device.type == "npu" and all(t.device == grad_output.device for t in (x, h_res, h_out, h_post))
        and grad_output.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and grad_output.numel() <= 100_000 and x.shape == grad_output.shape):
        from .runtime import launch_mhc_post_grad
        return launch_mhc_post_grad(grad_output, x, h_res, h_out, h_post)
    from ..torch.mhc_post_grad import mhc_post_grad as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__ = ["mhc_post_grad"]
