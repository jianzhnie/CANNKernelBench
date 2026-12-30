"""Triton-Ascend composite route for ``dynamic_mx_quant``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def dynamic_mx_quant(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.dynamic_mx_quant import dynamic_mx_quant as reference

    return run_reference(reference, args, kwargs, host_fallback=False)


__all__ = ["dynamic_mx_quant"]
