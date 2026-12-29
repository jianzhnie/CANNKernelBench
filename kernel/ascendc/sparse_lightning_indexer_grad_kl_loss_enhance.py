"""Ascend C composite route for ``sparse_lightning_indexer_grad_kl_loss_enhance``."""
from __future__ import annotations

from typing import Any

import torch

from ._composite import run_reference


def sparse_lightning_indexer_grad_kl_loss_enhance(*args: Any, **kwargs: Any) -> Any:
    names = ("query", "key", "query_index", "key_index", "weights", "topk_index")
    values = [args[i] if len(args) > i else kwargs.get(name) for i, name in enumerate(names)]
    query, key, query_index, key_index, weights, topk_index = values
    layout = kwargs.get("layout", "TND")
    sparse_mode = int(kwargs.get("sparse_mode", 3))
    sparse_block_size = int(kwargs.get("sparse_block_size", 1))
    scale = float(kwargs.get("scale_value", 1.0))
    q_lens = kwargs.get("actual_seq_lengths_query")
    k_lens = kwargs.get("actual_seq_lengths_key")
    def one_length(value, total):
        if value is None:
            return True
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().reshape(-1).tolist()
        return len(value) == 1 and int(value[0]) == int(total)
    optional = any(
        kwargs.get(name) is not None
        for name in ("softmax_max", "softmax_sum", "query_rope", "key_rope")
    )
    if (query is not None and key is not None and query_index is not None and key_index is not None
        and weights is not None and topk_index is not None and query.device.type == "npu"
        and all(t.device == query.device for t in values)
        and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and all(t.dtype == query.dtype for t in (query, key, query_index, key_index, weights))
        and layout == "TND" and sparse_mode in (0, 3) and sparse_block_size == 1 and not optional
        and query.ndim == key.ndim == 3 and query_index.ndim == key_index.ndim == 3
        and query.shape[0] == query_index.shape[0] and key.shape[0] == key_index.shape[0]
        and query.shape[2] == key.shape[2] and query_index.shape[2] == key_index.shape[2]
        and query.shape[1] % key.shape[1] == 0 and query_index.shape[1] % key.shape[1] == 0
        and topk_index.ndim == 3 and topk_index.shape[:2] == (query.shape[0], key.shape[1])
        and topk_index.shape[-1] <= 256 and one_length(q_lens, query.shape[0])
        and one_length(k_lens, key.shape[0]) and query.numel() + key.numel() <= 2_000_000):
        from .runtime import launch_sparse_lightning
        return launch_sparse_lightning(
            query, key, query_index, key_index, weights, topk_index, scale, sparse_mode
        )
    from ..torch.sparse_lightning_indexer_grad_kl_loss_enhance import (
        sparse_lightning_indexer_grad_kl_loss_enhance as reference,
    )
    return run_reference(reference, args, kwargs)

__all__=["sparse_lightning_indexer_grad_kl_loss_enhance"]
