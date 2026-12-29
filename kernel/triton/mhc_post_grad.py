"""Triton-Ascend composite route for ``mhc_post_grad``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def mhc_post_grad(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.mhc_post_grad import mhc_post_grad as reference

    return run_reference(reference, args, kwargs)


__all__ = ["mhc_post_grad"]
