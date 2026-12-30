"""Ascend C composite route for ``embedding_hash_table_lookup_or_insert``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def embedding_hash_table_lookup_or_insert(*args: Any, **kwargs: Any) -> Any:
    table_keys = args[0] if args else kwargs.get("table_keys")
    table_values = args[1] if len(args) > 1 else kwargs.get("table_values")
    keys = args[2] if len(args) > 2 else kwargs.get("keys")
    bucket_size = args[3] if len(args) > 3 else kwargs.get("bucket_size")
    embedding_dim = args[4] if len(args) > 4 else kwargs.get("embedding_dim")
    filter_flag = args[5] if len(args) > 5 else kwargs.get("filter_key_flag", False)
    filter_key = args[6] if len(args) > 6 else kwargs.get("filter_key", -1)
    if (table_keys is not None and table_values is not None and keys is not None
        and table_keys.device.type == "npu" and table_values.device == table_keys.device and keys.device == table_keys.device
        and table_keys.dtype == torch.int64 and table_values.dtype == torch.float32 and keys.dtype == torch.int64
        and table_keys.ndim == 1 and table_values.ndim == 2):
        from .runtime import launch_embedding_hash_table_safe
        return launch_embedding_hash_table_safe(table_keys, table_values, keys, int(bucket_size), int(embedding_dim), bool(filter_flag), int(filter_key))
    from ..torch.embedding_hash_table_lookup_or_insert import embedding_hash_table_lookup_or_insert as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["embedding_hash_table_lookup_or_insert"]
