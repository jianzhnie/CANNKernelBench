"""Ascend C composite route for ``mhc_sinkhorn``."""
from __future__ import annotations
from typing import Any
import torch

def mhc_sinkhorn(*args: Any, **kwargs: Any) -> Any:
    comb = args[0] if args else kwargs.get("comb")
    iter_step = args[1] if len(args) > 1 else kwargs.get("iter_step", 20)
    eps = args[2] if len(args) > 2 else kwargs.get("eps", 1e-6)
    if (comb is not None and comb.device.type == "npu" and comb.dtype == torch.float32
        and comb.ndim == 3 and comb.shape[-1] == comb.shape[-2]
        and int(iter_step) > 1 and float(comb.detach().abs().amax().cpu()) <= 100.0):
        from .runtime import launch_mhc_sinkhorn
        return launch_mhc_sinkhorn(comb, int(iter_step), float(eps))
    raise RuntimeError("Ascend C mhc_sinkhorn require an Ascend NPU")

__all__=["mhc_sinkhorn"]
