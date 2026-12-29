"""Triton-Ascend composite route for ``grouped_matmul``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def grouped_matmul(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.grouped_matmul import grouped_matmul as reference

    return run_reference(reference, args, kwargs)


__all__ = ["grouped_matmul"]
