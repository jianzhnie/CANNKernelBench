"""Ascend C composite route for ``mhc_sinkhorn``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def mhc_sinkhorn(*args: Any, **kwargs: Any) -> Any:
    comb = args[0] if args else kwargs.get("comb")
    iter_step = args[1] if len(args) > 1 else kwargs.get("iter_step", 20)
    eps = args[2] if len(args) > 2 else kwargs.get("eps", 1e-6)
    if (comb is not None and comb.device.type == "npu" and comb.dtype == torch.float32
        and comb.ndim == 3 and comb.shape[-1] == comb.shape[-2]
        and int(iter_step) > 1 and float(comb.detach().abs().amax().cpu()) <= 100.0):
        from .runtime import launch_mhc_sinkhorn
        return launch_mhc_sinkhorn(comb, int(iter_step), float(eps))
    from ..torch.mhc_sinkhorn import mhc_sinkhorn as reference
    return run_reference(reference, args, kwargs)

__all__=["mhc_sinkhorn"]
