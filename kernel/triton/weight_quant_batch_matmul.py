"""Triton-Ascend composite route for ``weight_quant_batch_matmul``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def weight_quant_batch_matmul(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.weight_quant_batch_matmul import weight_quant_batch_matmul as reference

    return run_reference(reference, args, kwargs)


__all__ = ["weight_quant_batch_matmul"]
