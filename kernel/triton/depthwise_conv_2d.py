"""Triton-Ascend composite route for ``depthwise_conv_2d``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def depthwise_conv_2d(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.depthwise_conv_2d import depthwise_conv_2d as reference

    return run_reference(reference, args, kwargs, host_fallback=True)


__all__ = ["depthwise_conv_2d"]
