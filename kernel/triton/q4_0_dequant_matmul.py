"""Triton-Ascend composite route for ``q4_0_dequant_matmul``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def q4_0_dequant_matmul(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.q4_0_dequant_matmul import q4_0_dequant_matmul as reference

    return run_reference(reference, args, kwargs, host_fallback=True)


__all__ = ["q4_0_dequant_matmul"]
