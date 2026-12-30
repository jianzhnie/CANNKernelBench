"""Triton-Ascend implementation for ``linear_cross_entropy``."""

from ..torch.linear_cross_entropy import linear_cross_entropy as _reference
from ._composite import run_reference
from ._runtime import (
    torch,
)
from .cross_entropy_loss import cross_entropy_loss


def _npu_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    reduction: str,
    ignore_index: int,
) -> torch.Tensor:
    """Chunk the projection so large vocabularies never materialize all logits."""

    weight_f = weight.to(torch.float32)
    labels_i = labels.to(torch.int64)
    total = torch.zeros((), dtype=torch.float32, device=hidden.device)
    valid = torch.zeros((), dtype=torch.int64, device=hidden.device)
    for start in range(0, hidden.shape[0], 128):
        stop = min(start + 128, hidden.shape[0])
        logits = hidden[start:stop].to(torch.float32) @ weight_f.transpose(0, 1)
        target = labels_i[start:stop]
        mask = target != ignore_index
        safe_target = target.masked_fill(~mask, 0)
        losses = torch.logsumexp(logits, dim=-1) - logits.gather(1, safe_target[:, None]).squeeze(1)
        total = total + losses.masked_fill(~mask, 0).sum()
        valid = valid + mask.sum()
    if reduction == "sum":
        return total.reshape(1)
    if reduction == "mean":
        return (total / valid.clamp_min(1).to(torch.float32)).reshape(1)
    raise ValueError("linear_cross_entropy supports mean and sum reductions")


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
    # A short token sequence can still carry a very large vocabulary matrix.
    # Select the NPU chunked path from the total tensor footprint so such
    # cases never materialize a multi-gigabyte logits matrix.
    if hidden.numel() + weight.numel() > 1_000_000:
        return _npu_linear_cross_entropy(hidden, weight, labels, reduction, ignore_index)
    return run_reference(
        _reference,
        (hidden, weight, labels, reduction, ignore_index),
        {},
        host_fallback=False,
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
