"""Standalone Ascend C flash-attention gradient kernel."""
from __future__ import annotations
from typing import Any

def flash_attention_score_grad_enhance(*args: Any, **kwargs: Any) -> Any:
    query = args[0] if args else kwargs.get("query")
    key = args[1] if len(args) > 1 else kwargs.get("key")
    value = args[2] if len(args) > 2 else kwargs.get("value")
    dy = args[3] if len(args) > 3 else kwargs.get("dy")
    layout = args[5] if len(args) > 5 else kwargs.get("input_layout", "TND")
    scale = kwargs.get("scale", kwargs.get("scale_value", args[16] if len(args) > 16 else 1.0))
    sparse_mode = kwargs.get("sparse_mode", args[27] if len(args) > 27 else 0)
    pse = args[6] if len(args) > 6 else kwargs.get("pse")
    atten_mask = args[8] if len(args) > 8 else kwargs.get("atten_mask")
    keep_prob = kwargs.get("keep_prob", args[18] if len(args) > 18 else 1.0)
    if any(t is None for t in (query, key, value, dy)) or query.device.type != "npu":
        raise RuntimeError("Ascend C flash_attention_score_grad_enhance requires NPU tensors")
    if any(t.device != query.device for t in (key, value, dy)):
        raise RuntimeError("Ascend C flash gradient requires one NPU device")
    if pse is not None or atten_mask is not None or float(keep_prob) != 1.0:
        raise ValueError("Ascend C flash gradient launcher supports no PSE, mask, or dropout")
    from .runtime import launch_flash_grad
    return launch_flash_grad(query, key, value, dy, float(scale), int(sparse_mode) in (2, 3, 4), layout)

__all__ = ["flash_attention_score_grad_enhance"]
