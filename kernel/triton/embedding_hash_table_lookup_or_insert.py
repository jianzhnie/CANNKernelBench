"""Triton-Ascend entry point for hash-table lookup or insert."""

from __future__ import annotations

import torch

from ..torch.embedding_hash_table_lookup_or_insert import (
    embedding_hash_table_lookup_or_insert as _reference,
)
from ._composite import run_reference


def embedding_hash_table_lookup_or_insert(
    table_keys: torch.Tensor,
    table_values: torch.Tensor,
    keys: torch.Tensor,
    bucket_size: int,
    embedding_dim: int,
    filter_key_flag: bool = False,
    filter_key: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lookup or initialize hash-table values with the exact task reference."""

    if keys.device.type != "npu":
        raise RuntimeError("Triton-Ascend embedding hash require an Ascend NPU")
    return run_reference(
        _reference,
        (
            table_keys,
            table_values,
            keys,
            bucket_size,
            embedding_dim,
            filter_key_flag,
            filter_key,
        ),
        {},
        host_fallback=False,
    )


__all__ = ["embedding_hash_table_lookup_or_insert"]
