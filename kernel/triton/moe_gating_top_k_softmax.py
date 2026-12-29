"""Triton-Ascend implementation for ``moe_gating_top_k_softmax``."""

from ._runtime import (
    torch,
)
from .softmax import softmax
from .top_k import top_k


def moe_gating_top_k_softmax(
    x: torch.Tensor, finished: torch.Tensor | None = None, k: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse standalone Triton softmax and top-k for MoE gate logits."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend moe_gating_top_k_softmax require an Ascend NPU")
    if x.ndim < 2 or x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("MoE gate x must be floating point with rank >= 2")
    if finished is not None and finished.shape != x.shape[:-1]:
        raise ValueError("finished must match x shape without expert dimension")
    probabilities = softmax(x, -1)
    values, indices = top_k(probabilities, k, -1, True)
    row_count = indices.numel() // k
    row_indices = (
        torch.arange(indices.numel(), dtype=torch.int32, device=x.device)
        .reshape(k, row_count)
        .transpose(0, 1)
        .reshape(indices.shape)
    )
    if finished is not None:
        sentinel = x.shape[-1]
        indices = torch.where(
            finished.unsqueeze(-1).expand_as(indices),
            torch.tensor(sentinel, dtype=indices.dtype, device=x.device),
            indices,
        )
    return values, indices.to(torch.int32), row_indices


__all__ = ["moe_gating_top_k_softmax"]
