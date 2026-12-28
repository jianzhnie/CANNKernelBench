"""Triton-Ascend composite route for ``selective_scan``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def selective_scan(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.selective_scan import selective_scan as reference

    return run_reference(reference, args, kwargs)


__all__ = ["selective_scan"]
