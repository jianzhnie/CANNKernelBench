"""Ascend C composite route for ``selective_scan``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def selective_scan(*args: Any, **kwargs: Any) -> Any:
    u = args[0] if args else kwargs.get("u")
    delta = args[1] if len(args) > 1 else kwargs.get("delta")
    amat = args[2] if len(args) > 2 else kwargs.get("A")
    bmat = args[3] if len(args) > 3 else kwargs.get("B_mat")
    cmat = args[4] if len(args) > 4 else kwargs.get("C_mat")
    dskip = args[5] if len(args) > 5 else kwargs.get("D_skip")
    z = args[6] if len(args) > 6 else kwargs.get("z")
    if (u is not None and delta is not None and amat is not None and bmat is not None and cmat is not None and dskip is not None and z is not None
        and u.device.type == "npu" and all(t.device == u.device for t in (delta, amat, bmat, cmat, dskip, z))
        and u.dtype in (torch.float16, torch.float32) and all(t.dtype == u.dtype for t in (delta, amat, bmat, cmat, dskip, z))
        and u.ndim == delta.ndim == z.ndim == 3 and amat.ndim == 2 and bmat.ndim == cmat.ndim == 3 and dskip.ndim == 1):
        from .runtime import launch_selective_scan
        return launch_selective_scan(u, delta, amat, bmat, cmat, dskip, z)
    from ..torch.selective_scan import selective_scan as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["selective_scan"]
