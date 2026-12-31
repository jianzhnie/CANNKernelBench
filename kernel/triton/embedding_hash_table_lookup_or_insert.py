"""Native NPU implementation for hash-table lookup or insert."""

import torch

_MASK32 = 0xFFFFFFFF
_KNUTH = 2654435761
_GOLD = 2654435769


def _init_vectors(keys: torch.Tensor, embedding_dim: int) -> torch.Tensor:
    seed = (keys.to(torch.int64) * _KNUTH) & _MASK32
    offsets = (torch.arange(embedding_dim, dtype=torch.int64, device=keys.device) * _GOLD) & _MASK32
    hashed = torch.bitwise_xor(seed.unsqueeze(1), offsets.unsqueeze(0))
    return (hashed & 0x7FF).to(torch.float32) * (2.0**-10) - 1.0


def embedding_hash_table_lookup_or_insert(
    table_keys: torch.Tensor,
    table_values: torch.Tensor,
    keys: torch.Tensor,
    bucket_size: int,
    embedding_dim: int,
    filter_key_flag: bool = False,
    filter_key: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lookup occupied slots and initialize the first miss for each slot."""
    if keys.device.type != "npu":
        raise RuntimeError("Triton-Ascend embedding hash require an Ascend NPU")
    table_keys_flat = table_keys.reshape(-1).to(torch.int64)
    table_values_flat = table_values.reshape(int(bucket_size), -1).to(torch.float32)
    query = keys.reshape(-1).to(torch.int64)
    count = query.numel()
    values = torch.zeros(
        (count, int(embedding_dim)), dtype=torch.float32, device=table_values.device
    )
    flags = torch.zeros(count, dtype=torch.int32, device=table_values.device)
    filtered = (
        query == int(filter_key) if filter_key_flag else torch.zeros_like(query, dtype=torch.bool)
    )
    active = ~filtered
    slots = torch.where(active, query.remainder(int(bucket_size)), torch.zeros_like(query))
    occupied = table_keys_flat >= 0
    hits = active & occupied[slots]
    values[hits] = table_values_flat[slots[hits]]
    flags[hits] = 2
    misses = active & ~occupied[slots]
    if bool(misses.any()):
        positions = torch.nonzero(misses, as_tuple=False).reshape(-1)
        winners = torch.full((int(bucket_size),), count, dtype=torch.int64, device=query.device)
        winners.scatter_reduce_(0, slots[positions], positions, reduce="amin", include_self=True)
        selected = winners[slots[positions]]
        values[positions] = _init_vectors(query[selected], int(embedding_dim))
        flags[positions] = torch.where(selected == positions, 1, 2).to(torch.int32)
    return values, flags


__all__ = ["embedding_hash_table_lookup_or_insert"]
