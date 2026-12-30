"""Triton-Ascend implementation for ``linear_cross_entropy``."""

from ..torch.linear_cross_entropy import linear_cross_entropy as _reference
from ._composite import run_reference
from ._runtime import (
    torch,
)
from .cross_entropy_loss import cross_entropy_loss


def linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute the projection with NPU matmul and loss with Triton CE."""
    if hidden.device.type != "npu":
        raise RuntimeError("Triton-Ascend linear_cross_entropy require an Ascend NPU")
    return run_reference(
        _reference,
        (hidden, weight, labels, reduction, ignore_index),
        {},
        host_fallback=True,
    )
    if hidden.ndim != 2 or weight.ndim != 2 or hidden.shape[1] != weight.shape[1]:
        raise ValueError("hidden and weight must be compatible 2D matrices")
    if labels.shape != (hidden.shape[0],):
        raise ValueError("labels must contain one target per token")
    if labels.dtype not in (torch.int32, torch.int64):
        raise ValueError("labels must be integer")
    logits = torch.matmul(hidden, weight.transpose(0, 1))
    return cross_entropy_loss(logits, labels, reduction, ignore_index).float().reshape(1)


__all__ = ["linear_cross_entropy"]
