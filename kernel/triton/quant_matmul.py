"""Triton-Ascend composite route for ``quant_matmul``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def quant_matmul(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.quant_matmul import quant_matmul as reference

    return run_reference(reference, args, kwargs)


__all__ = ["quant_matmul"]
