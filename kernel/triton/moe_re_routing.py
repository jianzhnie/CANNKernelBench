"""Native Triton implementation for ``moe_re_routing``."""

from __future__ import annotations

import torch

from ._moe_routing import moe_expert_count_kernel, moe_routing_kernel, triton


def moe_re_routing(
    tokens: torch.Tensor,
    expert_token_num_per_rank: torch.Tensor,
    per_token_scales: torch.Tensor | None = None,
    expert_token_num_type: int = 1,
    idx_type: int = 0,
):
    """Reorder rank-major tokens into expert-major order with Triton."""

    if tokens.device.type != "npu":
        raise RuntimeError("Triton-Ascend moe_re_routing requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if tokens.ndim != 2 or expert_token_num_per_rank.ndim != 2:
        raise ValueError("tokens must be [A, H] and counts must be [N, E]")
    token_count, hidden_size = tokens.shape
    ranks, experts = expert_token_num_per_rank.shape
    if min(token_count, hidden_size, ranks, experts) <= 0:
        raise ValueError("routing dimensions must be positive")
    if expert_token_num_type != 1 or idx_type != 0:
        raise ValueError("only count output and gather indices are supported")
    if expert_token_num_per_rank.dtype not in (torch.int32, torch.int64):
        raise ValueError("expert counts must be int32 or int64")
    if tokens.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.int8):
        raise ValueError("tokens must be float16, bfloat16, float32 or int8")
    if per_token_scales is not None:
        if per_token_scales.shape != (token_count,) or per_token_scales.dtype != torch.float32:
            raise ValueError("per_token_scales must be float32 with shape [A]")
    if any(t.device != tokens.device for t in (expert_token_num_per_rank,)):
        raise ValueError("tokens and counts must use the same NPU")
    if per_token_scales is not None and per_token_scales.device != tokens.device:
        raise ValueError("per_token_scales must use the same NPU")
    if (
        bool((expert_token_num_per_rank < 0).any())
        or int(expert_token_num_per_rank.sum().item()) != token_count
    ):
        raise ValueError("expert counts must be non-negative and sum to token count")
    output = torch.empty_like(tokens)
    output_scales = torch.zeros(token_count, dtype=torch.float32, device=tokens.device)
    indices = torch.empty(token_count, dtype=torch.int32, device=tokens.device)
    expert_counts = torch.empty(
        experts, dtype=expert_token_num_per_rank.dtype, device=tokens.device
    )
    moe_routing_kernel[(token_count,)](
        tokens.contiguous(),
        expert_token_num_per_rank.contiguous(),
        per_token_scales if per_token_scales is not None else tokens,
        output,
        output_scales,
        indices,
        token_count,
        hidden_size,
        ranks,
        experts,
        HAS_SCALES=per_token_scales is not None,
        BLOCK_H=triton.next_power_of_2(hidden_size),
    )
    moe_expert_count_kernel[(experts,)](
        expert_token_num_per_rank.contiguous(),
        expert_counts,
        ranks,
        experts,
    )
    return output, output_scales, indices, expert_counts


__all__ = ["moe_re_routing"]
