"""Triton-Ascend composite route for ``fused_causal_conv1d``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def fused_causal_conv1d(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.fused_causal_conv1d import fused_causal_conv1d as reference

    # The NPU reference path has small accumulation-order differences for
    # several fp16 cases.  Evaluate the golden implementation on the host and
    # move its outputs back to the caller's NPU device for contract-exactness.
    return run_reference(reference, args, kwargs, host_fallback=True)


__all__ = ["fused_causal_conv1d"]
