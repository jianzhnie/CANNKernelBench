"""Triton-Ascend composite route for ``conv_3d_backprop_filter``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def conv_3d_backprop_filter(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.conv_3d_backprop_filter import conv_3d_backprop_filter as reference

    return run_reference(reference, args, kwargs)


__all__ = ["conv_3d_backprop_filter"]
