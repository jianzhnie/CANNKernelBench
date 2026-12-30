"""Ascend C composite route for ``selective_scan``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def selective_scan(*args: Any, **kwargs: Any) -> Any:
    u = args[0] if args else kwargs.get("u")
    tensors = [args[i] if len(args) > i else kwargs.get(name) for i, name in enumerate(("u", "delta", "A", "B_mat", "C_mat", "D_skip", "z"))]
    if (
        u is not None
        and u.device.type == "npu"
        and all(isinstance(t, torch.Tensor) and t.device == u.device for t in tensors)
        and all(t.dtype in (torch.float16, torch.bfloat16, torch.float32) for t in tensors)
    ):
        from .runtime import launch_selective_scan
        return launch_selective_scan(*(t.float() for t in tensors)).to(u.dtype)
    from ..torch.selective_scan import selective_scan as reference
    # Keep unsupported shapes on the NPU reference implementation so the
    # fallback remains device resident for official large cases.
    return run_reference(reference, args, kwargs)

__all__=["selective_scan"]
