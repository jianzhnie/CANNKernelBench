"""Triton-Ascend composite route for ``lact_ttt_chunk``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def lact_ttt_chunk(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.lact_ttt_chunk import lact_ttt_chunk as reference

    return run_reference(reference, args, kwargs, host_fallback=False)


__all__ = ["lact_ttt_chunk"]
