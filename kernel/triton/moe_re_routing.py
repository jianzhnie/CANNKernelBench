"""Triton-Ascend composite route for ``moe_re_routing``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def moe_re_routing(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.moe_re_routing import moe_re_routing as reference

    return run_reference(reference, args, kwargs)


__all__ = ["moe_re_routing"]
