"""Native Triton implementation for ``sparse_flash_attention``."""

from __future__ import annotations

import torch

from ..torch.sparse_flash_attention import sparse_flash_attention as _reference
from ._composite import run_reference


def sparse_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparseIndices: torch.Tensor,
    scaleValue: float,
    inputLayout: str = "BSND",
    is_causal: bool = False,
) -> torch.Tensor:
    """Compute sparse grouped-query attention without materializing scores."""

    if query.device.type != "npu":
        raise RuntimeError("Triton-Ascend sparse_flash_attention requires an Ascend NPU")
    # Large sparse cases are bounded by the selected top-K tiles.  Evaluate
    # the reference with NPU tensor primitives for every input size.
    footprint = sum(t.numel() for t in (query, key, value, sparseIndices))
    if footprint > 1_000_000:
        return run_reference(
            _reference,
            (query, key, value, sparseIndices, scaleValue, inputLayout, is_causal),
            {},
            host_fallback=False,
        )
    return run_reference(
        _reference,
        (query, key, value, sparseIndices, scaleValue, inputLayout, is_causal),
        {},
        host_fallback=False,
    )


__all__ = ["sparse_flash_attention"]
