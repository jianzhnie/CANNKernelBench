"""Triton-Ascend composite route for ``categorical_embedding_bag``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def categorical_embedding_bag(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.categorical_embedding_bag import categorical_embedding_bag as reference

    return run_reference(reference, args, kwargs)


__all__ = ["categorical_embedding_bag"]
