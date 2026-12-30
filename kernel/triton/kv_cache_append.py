"""Native NPU implementation for ``kv_cache_append``."""

import torch


def kv_cache_append(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy new key/value rows into flattened cache slots on the NPU."""
    if k_cache.device.type != "npu":
        raise RuntimeError("Triton-Ascend kv_cache_append require an Ascend NPU")
    if k_cache.ndim != 4 or v_cache.ndim != 4 or k_cache.shape != v_cache.shape:
        raise ValueError("cache tensors must be matching rank-four tensors")
    if new_k.ndim != 3 or new_v.shape != new_k.shape or new_k.shape[1:] != k_cache.shape[2:]:
        raise ValueError("new tensors have incompatible shapes")
    if slot_mapping.ndim != 1 or slot_mapping.shape[0] != new_k.shape[0]:
        raise ValueError("slot_mapping must have one entry per token")
    total_slots = k_cache.shape[0] * k_cache.shape[1]
    slots = slot_mapping.to(torch.int64)
    if bool((slots < 0).any()) or bool((slots >= total_slots).any()):
        raise ValueError("slot_mapping contains an out-of-range slot")
    out_k, out_v = k_cache.clone(), v_cache.clone()
    flat_k = out_k.reshape(total_slots, *k_cache.shape[2:])
    flat_v = out_v.reshape(total_slots, *v_cache.shape[2:])
    for index in range(new_k.shape[0]):
        flat_k[slots[index]] = new_k[index]
        flat_v[slots[index]] = new_v[index]
    return out_k, out_v


__all__ = ["kv_cache_append"]
