"""Triton-Ascend composite route for ``engram_gate_fusion``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def engram_gate_fusion(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.engram_gate_fusion import engram_gate_fusion as reference

    return run_reference(reference, args, kwargs)


__all__ = ["engram_gate_fusion"]
