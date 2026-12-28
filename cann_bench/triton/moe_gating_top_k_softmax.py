"""Triton-Ascend implementation for ``moe_gating_top_k_softmax``."""

from ._runtime import (
    MAX_CORE_DIM,
    MAX_GATHER_OUTER_RANK,
    TRITON_BLOCK_SIZE,
    canonical_input,
    is_available,
    triton,
    tl,
    torch,
    math,
    launch_configuration,
)

from .softmax import softmax
from .top_k import top_k


def moe_gating_top_k_softmax(
    input: torch.Tensor, finished: torch.Tensor | None = None, k: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse standalone Triton softmax and top-k for MoE gate logits."""
    if input.device.type != "npu":
        raise RuntimeError(
            "Triton-Ascend moe_gating_top_k_softmax require an Ascend NPU"
        )
    if input.ndim < 2 or input.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("MoE gate input must be floating point with rank >= 2")
    if finished is not None and finished.shape != input.shape[:-1]:
        raise ValueError("finished must match input shape without expert dimension")
    probabilities = softmax(input, -1)
    values, indices = top_k(probabilities, k, -1, True)
    row_count = indices.numel() // k
    row_indices = (
        torch.arange(indices.numel(), dtype=torch.int32, device=input.device)
        .reshape(k, row_count)
        .transpose(0, 1)
        .reshape(indices.shape)
    )
    if finished is not None:
        sentinel = input.shape[-1]
        indices = torch.where(
            finished.unsqueeze(-1).expand_as(indices),
            torch.tensor(sentinel, dtype=indices.dtype, device=input.device),
            indices,
        )
    return values, indices.to(torch.int32), row_indices


__all__ = ["moe_gating_top_k_softmax"]
