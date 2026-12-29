"""Triton-Ascend composite route for ``embedding_hash_table_lookup_or_insert``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def embedding_hash_table_lookup_or_insert(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.embedding_hash_table_lookup_or_insert import embedding_hash_table_lookup_or_insert as reference

    return run_reference(reference, args, kwargs)


__all__ = ["embedding_hash_table_lookup_or_insert"]
