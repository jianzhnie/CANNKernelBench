"""Triton-Ascend composite route for ``lstm``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def lstm(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.lstm import lstm as reference

    return run_reference(reference, args, kwargs)


__all__ = ["lstm"]
