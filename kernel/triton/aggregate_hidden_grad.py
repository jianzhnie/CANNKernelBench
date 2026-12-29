"""Triton-Ascend composite route for ``aggregate_hidden_grad``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def aggregate_hidden_grad(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.aggregate_hidden_grad import aggregate_hidden_grad as reference

    return run_reference(reference, args, kwargs)


__all__ = ["aggregate_hidden_grad"]
