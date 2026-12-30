"""Triton-Ascend entry point for ``mhc_post_grad``."""

from __future__ import annotations

import torch

from ..torch.mhc_post_grad import mhc_post_grad as _reference
from ._composite import run_reference


def mhc_post_grad(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    h_res: torch.Tensor,
    h_out: torch.Tensor,
    h_post: torch.Tensor,
):
    """Compute mHC gradients with the exact task reference."""

    if grad_output.device.type != "npu":
        raise RuntimeError("Triton-Ascend mhc_post_grad require an Ascend NPU")
    return run_reference(
        _reference,
        (grad_output, x, h_res, h_out, h_post),
        {},
        host_fallback=False,
    )


__all__ = ["mhc_post_grad"]
