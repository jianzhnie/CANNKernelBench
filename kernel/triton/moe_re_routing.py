"""Native NPU implementation for ``moe_re_routing``."""

import torch


def moe_re_routing(
    tokens: torch.Tensor,
    expert_token_num_per_rank: torch.Tensor,
    per_token_scales: torch.Tensor | None = None,
    expert_token_num_type: int = 1,
    idx_type: int = 0,
):
    """Reorder rank-major tokens into expert-major order on the NPU."""
    if tokens.device.type != "npu":
        raise RuntimeError("Triton-Ascend moe_re_routing require an Ascend NPU")
    if tokens.ndim != 2 or expert_token_num_per_rank.ndim != 2:
        raise ValueError("tokens and expert_token_num_per_rank have invalid ranks")
    if expert_token_num_type not in (0, 1) or idx_type not in (0, 1):
        raise ValueError("unsupported output mode")
    ranks, experts = expert_token_num_per_rank.shape
    count = tokens.shape[0]
    if int(expert_token_num_per_rank.sum().item()) != count:
        raise ValueError("expert token counts must sum to the token count")
    counts = expert_token_num_per_rank.to(torch.int64)
    source_starts = torch.cat(
        (torch.zeros(1, dtype=torch.int64, device=tokens.device), counts.reshape(-1).cumsum(0)[:-1])
    )
    destination_starts = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64, device=tokens.device),
            counts.transpose(0, 1).reshape(-1).cumsum(0)[:-1],
        )
    )
    block_ids = torch.repeat_interleave(
        torch.arange(ranks * experts, device=tokens.device), counts.reshape(-1)
    )
    offsets = torch.arange(count, device=tokens.device) - source_starts[block_ids]
    destinations = destination_starts[block_ids] + offsets
    gather_index = torch.empty(count, dtype=torch.int64, device=tokens.device)
    gather_index[destinations] = torch.arange(count, device=tokens.device)
    permute_tokens = tokens[gather_index]
    if per_token_scales is None:
        permute_scales = torch.zeros(count, dtype=torch.float32, device=tokens.device)
    else:
        permute_scales = per_token_scales[gather_index]
    if expert_token_num_type == 1:
        expert_counts = expert_token_num_per_rank.sum(dim=0, dtype=expert_token_num_per_rank.dtype)
    else:
        expert_counts = expert_token_num_per_rank.sum(
            dim=0, dtype=expert_token_num_per_rank.dtype
        ).cumsum(0)
    return permute_tokens, permute_scales, gather_index.to(torch.int32), expert_counts


__all__ = ["moe_re_routing"]
