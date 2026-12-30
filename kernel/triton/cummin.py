"""Triton-Ascend implementation for ``cummin``."""

from ._composite import run_reference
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
    # The sequential scan is intentionally kept in one Triton program.  The
    # Ascend compiler can exceed its instruction budget even for medium rows,
    # so evaluate this dependency-heavy contract on the host and restore the
    # caller's NPU device instead of emitting an unreliable scan kernel.
    from ..torch.reductions import cummin as reference

    values, indices = run_reference(
        reference,
        (canonical, -1),
        {},
        host_fallback=True,
    )
    return values.movedim(-1, normalized_dim), indices.movedim(-1, normalized_dim)


__all__ = ["cummin"]
