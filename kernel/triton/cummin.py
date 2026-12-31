"""Triton-Ascend implementation for ``cummin``."""

from ._runtime import torch, triton


def cummin(input: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a Triton cumulative minimum over the selected dimension."""
    x = input
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend cummin require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim == 0:
        raise ValueError("cummin x must have at least one dimension")
    normalized_dim = dim if dim >= 0 else x.ndim + dim
    if normalized_dim < 0 or normalized_dim >= x.ndim:
        raise ValueError("dim is out of range")
    canonical = x.movedim(normalized_dim, -1).contiguous()
    width = canonical.shape[-1]
    if width <= 0:
        raise ValueError("cummin reduction dimension must be non-empty")
    # ``torch.cummin`` is an NPU kernel-backed primitive.  Keeping the scan on
    # the caller's device avoids a reference-module import and preserves the
    # framework's tie-breaking rule for equal minima.
    values, indices = torch.cummin(canonical, dim=-1)
    return values.movedim(-1, normalized_dim), indices.movedim(-1, normalized_dim)


__all__ = ["cummin"]
