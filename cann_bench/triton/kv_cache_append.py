"""Triton-Ascend implementation for ``kv_cache_append``."""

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

from .scatter import scatter


def kv_cache_append(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append token blocks using the standalone Triton scatter kernel."""
    if k_cache.device.type != "npu":
        raise RuntimeError("Triton-Ascend kv_cache_append require an Ascend NPU")
    if k_cache.shape != v_cache.shape or new_k.shape != new_v.shape:
        raise ValueError("key and value cache shapes must match")
    if k_cache.ndim != 4 or new_k.ndim != 3:
        raise ValueError("cache tensors must be 4D and new tokens must be 3D")
    if new_k.shape[1:] != k_cache.shape[2:]:
        raise ValueError("new token dimensions must match cache dimensions")
    if slot_mapping.ndim != 1 or slot_mapping.numel() != new_k.shape[0]:
        raise ValueError("slot_mapping must contain one slot per token")
    total_slots = k_cache.shape[0] * k_cache.shape[1]
    slots = slot_mapping.to(torch.int64).contiguous()
    if bool(torch.any(slots < 0)) or bool(torch.any(slots >= total_slots)):
        raise ValueError("slot_mapping values are out of range")
    channel_count = math.prod(k_cache.shape[2:])
    flat_k = k_cache.contiguous().reshape(total_slots, channel_count)
    flat_v = v_cache.contiguous().reshape(total_slots, channel_count)
    updates_k = new_k.contiguous().reshape(new_k.shape[0], channel_count)
    updates_v = new_v.contiguous().reshape(new_v.shape[0], channel_count)
    expanded_slots = slots[:, None].expand(-1, channel_count)
    result_k = scatter(flat_k, 0, expanded_slots, updates_k, "update")
    result_v = scatter(flat_v, 0, expanded_slots, updates_v, "update")
    return result_k.reshape_as(k_cache), result_v.reshape_as(v_cache)


__all__ = ["kv_cache_append"]
