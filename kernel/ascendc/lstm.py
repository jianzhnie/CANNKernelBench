"""Ascend C composite route for ``lstm``."""

from __future__ import annotations

from typing import Any
import torch

from ._composite import run_reference


def lstm(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    weight_ih = args[1] if len(args) > 1 else kwargs.get("weight_ih")
    weight_hh = args[2] if len(args) > 2 else kwargs.get("weight_hh")
    input_size = args[3] if len(args) > 3 else kwargs.get("inputSize")
    hidden_size = args[4] if len(args) > 4 else kwargs.get("hiddenSize")
    num_layers = args[5] if len(args) > 5 else kwargs.get("numLayers", 1)
    bias = args[6] if len(args) > 6 else kwargs.get("bias", True)
    batch_first = args[7] if len(args) > 7 else kwargs.get("batchFirst", False)
    bidirectional = args[9] if len(args) > 9 else kwargs.get("bidirectional", False)
    proj_size = args[10] if len(args) > 10 else kwargs.get("projSize", 0)
    bias_ih = args[11] if len(args) > 11 else kwargs.get("bias_ih")
    bias_hh = args[12] if len(args) > 12 else kwargs.get("bias_hh")
    h0 = args[14] if len(args) > 14 else kwargs.get("h0")
    c0 = args[15] if len(args) > 15 else kwargs.get("c0")
    if (x is not None and x.device.type == "npu" and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and isinstance(weight_ih, (list, tuple)) and isinstance(weight_hh, (list, tuple))
        and len(weight_ih) == len(weight_hh) == 1 and int(num_layers) == 1 and not bool(bidirectional)
        and int(proj_size) == 0 and x.numel() <= 200_000):
        from .runtime import launch_lstm
        return launch_lstm(x, weight_ih[0], weight_hh[0], None if bias_ih is None else bias_ih[0], None if bias_hh is None else bias_hh[0], h0, c0, bool(batch_first), int(input_size), int(hidden_size))
    from ..torch.lstm import lstm as reference

    return run_reference(reference, args, kwargs)


__all__ = ["lstm"]
