"""Standalone Ascend C RMS normalization."""
from __future__ import annotations
from typing import Any

def rms_norm(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    gamma = args[1] if len(args) > 1 else kwargs.get("gamma")
    epsilon = args[2] if len(args) > 2 else kwargs.get("epsilon", 1e-6)
    if x is None or gamma is None or x.device.type != "npu" or gamma.device != x.device:
        raise RuntimeError("Ascend C rms_norm require an Ascend NPU")
    from .runtime import launch_rms_norm
    return launch_rms_norm(x, gamma, float(epsilon))

__all__ = ["rms_norm"]
