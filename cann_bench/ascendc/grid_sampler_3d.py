"""Ascend C composite route for ``grid_sampler_3d``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def grid_sampler_3d(*args: Any, **kwargs: Any) -> Any:
    from ..torch.geometry import grid_sampler_3d as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["grid_sampler_3d"]
