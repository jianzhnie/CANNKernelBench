"""Ascend C composite route for ``categorical_embedding_bag``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def categorical_embedding_bag(*args: Any, **kwargs: Any) -> Any:
    indices = args[0] if args else kwargs.get("indices")
    table = args[1] if len(args) > 1 else kwargs.get("embedding_table")
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    mean_pool = args[3] if len(args) > 3 else kwargs.get("mean_pool", False)
    padding_idx = args[4] if len(args) > 4 else kwargs.get("padding_idx", -1)
    if indices is not None and table is not None and table.device.type == "npu" and table.dtype == torch.float32:
        from .runtime import launch_categorical_embedding_bag
        return launch_categorical_embedding_bag(indices, table, bias, mean_pool, padding_idx)
    from ..torch.categorical_embedding_bag import categorical_embedding_bag as reference
    return run_reference(reference, args, kwargs)

__all__=["categorical_embedding_bag"]
