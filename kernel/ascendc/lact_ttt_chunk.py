"""Ascend C composite route for ``lact_ttt_chunk``."""
from __future__ import annotations

from typing import Any

import torch

from ._composite import run_reference


def lact_ttt_chunk(*args: Any, **kwargs: Any) -> Any:
    tensors = [
        args[i] if len(args) > i else kwargs.get(name)
        for i, name in enumerate(("q", "k", "v", "w1", "w2", "w3", "lr"))
    ]
    q, k, v, w1, w2, w3, lr = tensors
    chunk = args[7] if len(args) > 7 else kwargs.get("chunk_size", 2048)
    use_muon = args[8] if len(args) > 8 else kwargs.get("use_muon", False)
    update_first = args[9] if len(args) > 9 else kwargs.get("update_first", False)
    if (q is not None and all(t is not None and t.device == q.device for t in tensors)
        and q.device.type == "npu" and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and all(t.dtype == q.dtype for t in tensors) and q.ndim == 4
        and k.shape == q.shape and v.shape == q.shape and lr.shape == q.shape[:2] + (q.shape[2],)
        and w1.ndim == 4 and w2.ndim == 4 and w3.shape == w1.shape
        and w1.shape[:2] == q.shape[::2] and w1.shape[-1] == q.shape[-1]
        and w2.shape[:2] == (q.shape[0], q.shape[-1]) and w2.shape[-1] == w1.shape[2]
        and int(chunk) > 0 and not bool(use_muon) and q.numel() <= 200_000):
        from .runtime import launch_lact
        return launch_lact(q, k, v, w1, w2, w3, lr, int(chunk), False, bool(update_first))
    from ..torch.lact_ttt_chunk import lact_ttt_chunk as reference
    if q is not None and q.device.type == "npu" and q.dtype == torch.bfloat16:
        return run_reference(reference, args, kwargs)
    return run_reference(reference, args, kwargs)

__all__=["lact_ttt_chunk"]
