"""Ascend C composite route for ``scatter_block_update``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def scatter_block_update(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("input")
    indices = args[1] if len(args) > 1 else kwargs.get("indices")
    updates = args[2] if len(args) > 2 else kwargs.get("update")
    if (input_values is not None and indices is not None and updates is not None
            and input_values.device.type == "npu" and input_values.dtype == torch.float32
            and input_values.is_contiguous() and updates.is_contiguous()):
        from .runtime import launch_scatter_block_update
        return launch_scatter_block_update(input_values, indices, updates)
    from ..torch.scatter_block_update import scatter_block_update as reference
    return run_reference(reference, args, kwargs)

__all__=["scatter_block_update"]
