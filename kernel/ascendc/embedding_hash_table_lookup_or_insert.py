"""Standalone Ascend C embedding hash table lookup or insert."""
from __future__ import annotations
from typing import Any

def embedding_hash_table_lookup_or_insert(*args: Any, **kwargs: Any) -> Any:
    table_keys = args[0] if args else kwargs.get("table_keys")
    table_values = args[1] if len(args) > 1 else kwargs.get("table_values")
    keys = args[2] if len(args) > 2 else kwargs.get("keys")
    bucket_size = args[3] if len(args) > 3 else kwargs.get("bucket_size")
    embedding_dim = args[4] if len(args) > 4 else kwargs.get("embedding_dim")
    filter_flag = args[5] if len(args) > 5 else kwargs.get("filter_key_flag", False)
    filter_key = args[6] if len(args) > 6 else kwargs.get("filter_key", -1)
    if any(t is None for t in (table_keys, table_values, keys)) or table_keys.device.type != "npu":
        raise RuntimeError("Ascend C embedding_hash_table_lookup_or_insert requires NPU tensors")
    if any(t.device != table_keys.device for t in (table_values, keys)):
        raise RuntimeError("Ascend C embedding_hash_table_lookup_or_insert requires one NPU device")
    from .runtime import launch_embedding_hash_table_safe
    return launch_embedding_hash_table_safe(table_keys, table_values, keys, int(bucket_size), int(embedding_dim), bool(filter_flag), int(filter_key))

__all__ = ["embedding_hash_table_lookup_or_insert"]
