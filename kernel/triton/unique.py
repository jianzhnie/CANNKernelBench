"""Triton-Ascend composite route for ``unique``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def unique(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.unique import unique as reference

    return run_reference(reference, args, kwargs)


__all__ = ["unique"]
