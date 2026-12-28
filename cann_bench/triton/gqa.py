"""Triton-Ascend composite route for ``gqa``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def gqa(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.gqa import gqa as reference

    return run_reference(reference, args, kwargs)


__all__ = ["gqa"]
