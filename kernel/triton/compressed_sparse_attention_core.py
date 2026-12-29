"""Triton-Ascend composite route for ``compressed_sparse_attention_core``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def compressed_sparse_attention_core(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.compressed_sparse_attention_core import compressed_sparse_attention_core as reference

    return run_reference(reference, args, kwargs)


__all__ = ["compressed_sparse_attention_core"]
