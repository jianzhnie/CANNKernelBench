"""Triton-Ascend composite route for ``kimi_delta_attention``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def kimi_delta_attention(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.kimi_delta_attention import kimi_delta_attention as reference

    return run_reference(reference, args, kwargs)


__all__ = ["kimi_delta_attention"]
