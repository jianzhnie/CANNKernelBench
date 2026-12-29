"""Triton-Ascend composite route for ``fft_conv``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def fft_conv(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.fft_conv import fft_conv as reference

    return run_reference(reference, args, kwargs)


__all__ = ["fft_conv"]
