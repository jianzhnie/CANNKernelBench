"""Triton-Ascend composite route for ``mla_prolog``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def mla_prolog(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.mla_prolog import mla_prolog as reference

    return run_reference(reference, args, kwargs)


__all__ = ["mla_prolog"]
