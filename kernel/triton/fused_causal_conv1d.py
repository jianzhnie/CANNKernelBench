"""Triton-Ascend composite route for ``fused_causal_conv1d``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def fused_causal_conv1d(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.fused_causal_conv1d import fused_causal_conv1d as reference

    # Evaluate the reference equations on the caller's NPU.  The reference
    # implementation already promotes convolution accumulation to float32.
    return run_reference(reference, args, kwargs, host_fallback=False)


__all__ = ["fused_causal_conv1d"]
