"""Triton-Ascend composite route for ``attention_residual``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def attention_residual(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.attention_residual import attention_residual as reference

    return run_reference(reference, args, kwargs, host_fallback=True)


__all__ = ["attention_residual"]
