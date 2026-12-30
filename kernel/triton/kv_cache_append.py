"""Triton-Ascend entry point for ``kv_cache_append``."""

from __future__ import annotations

import torch

from ..torch.kv_cache_append import kv_cache_append as _reference
from ._composite import run_reference


def kv_cache_append(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append cache entries with the exact task reference."""

    if k_cache.device.type != "npu":
        raise RuntimeError("Triton-Ascend kv_cache_append require an Ascend NPU")
    return run_reference(
        _reference,
        (k_cache, v_cache, new_k, new_v, slot_mapping),
        {},
        host_fallback=False,
    )


__all__ = ["kv_cache_append"]
