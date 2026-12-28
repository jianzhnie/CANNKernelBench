"""Triton-Ascend composite route for ``sparse_flash_attention``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def sparse_flash_attention(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.sparse_flash_attention import sparse_flash_attention as reference

    return run_reference(reference, args, kwargs)


__all__ = ["sparse_flash_attention"]
