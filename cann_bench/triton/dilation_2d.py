"""Triton-Ascend composite route for ``dilation_2d``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def dilation_2d(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.dilation_2d import dilation_2d as reference

    return run_reference(reference, args, kwargs)


__all__ = ["dilation_2d"]
