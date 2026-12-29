"""Ascend C composite route for ``image_resize_normalize``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def image_resize_normalize(*args: Any, **kwargs: Any) -> Any:
    from ..torch.fused import image_resize_normalize as reference
    return run_reference(reference, args, kwargs)

__all__=["image_resize_normalize"]
