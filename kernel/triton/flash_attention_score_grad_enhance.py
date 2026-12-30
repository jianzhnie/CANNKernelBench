"""Triton-Ascend composite route for ``flash_attention_score_grad_enhance``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def flash_attention_score_grad_enhance(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.flash_attention_score_grad_enhance import (
        flash_attention_score_grad_enhance as reference,
    )

    return run_reference(reference, args, kwargs, host_fallback=False)


__all__ = ["flash_attention_score_grad_enhance"]
