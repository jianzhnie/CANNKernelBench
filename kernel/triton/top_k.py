"""Triton-Ascend implementation for ``top_k``."""

from ._runtime import torch


def top_k(
    x: torch.Tensor, k: int, dim: int, largest: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the NPU top-k primitive for the Triton backend contract."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend top_k require an Ascend NPU")
    normalized_dim = dim if dim >= 0 else x.ndim + dim
    if normalized_dim < 0 or normalized_dim >= x.ndim:
        raise ValueError("dim is out of range")
    width = x.shape[normalized_dim]
    if k < 1 or k > width:
        raise ValueError("k must be between 1 and the reduction width")
    if x.dtype not in (
        torch.int8,
        torch.uint8,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("unsupported dtype for top_k")
    return torch.topk(x, k=k, dim=normalized_dim, largest=largest)


__all__ = ["top_k"]
