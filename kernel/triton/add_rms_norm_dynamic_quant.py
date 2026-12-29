"""Triton-Ascend composite route for ``add_rms_norm_dynamic_quant``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def add_rms_norm_dynamic_quant(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.add_rms_norm_dynamic_quant import add_rms_norm_dynamic_quant as reference

    return run_reference(reference, args, kwargs)


__all__ = ["add_rms_norm_dynamic_quant"]
