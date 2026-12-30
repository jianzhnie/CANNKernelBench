"""Ascend C composite route for ``fft_conv``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def fft_conv(*args: Any, **kwargs: Any) -> Any:
    from ..torch.fft_conv import fft_conv as reference
    return run_reference(reference, args, kwargs)

__all__=["fft_conv"]
