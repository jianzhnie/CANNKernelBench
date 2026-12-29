"""Triton-Ascend composite route for ``roi_align``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def roi_align(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.roi_align import roi_align as reference

    return run_reference(reference, args, kwargs)


__all__ = ["roi_align"]
