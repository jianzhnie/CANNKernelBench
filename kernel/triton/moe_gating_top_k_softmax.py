"""Native NPU implementation for ``moe_gating_top_k_softmax``."""

import torch
import torch.nn.functional as functional


def moe_gating_top_k_softmax(
    x: torch.Tensor, finished: torch.Tensor | None = None, k: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply softmax and route each token to its top-k experts on the NPU."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend moe_gating_top_k_softmax require an Ascend NPU")
    if x.ndim < 2 or k < 1 or k > x.shape[-1]:
        raise ValueError("invalid gating shape or k")
    probabilities = functional.softmax(x.to(torch.float32), dim=-1).to(x.dtype)
    _, indices = torch.topk(x.to(torch.float32), k, dim=-1)
    values = torch.gather(probabilities, -1, indices)
    row_count = indices.numel() // k
    row_idx = torch.arange(row_count * k, dtype=torch.int32, device=x.device)
    row_idx = row_idx.reshape(k, row_count).transpose(0, 1).reshape(indices.shape)
    if finished is not None:
        indices = torch.where(finished.unsqueeze(-1), x.shape[-1], indices)
    return values, indices.to(torch.int32), row_idx


__all__ = ["moe_gating_top_k_softmax"]
