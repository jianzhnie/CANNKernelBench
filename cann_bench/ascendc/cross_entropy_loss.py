"""Ascend C composite route for ``cross_entropy_loss``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def cross_entropy_loss(*args: Any, **kwargs: Any) -> Any:
    from ..torch.losses import cross_entropy_loss as reference
    return run_reference(reference, args, kwargs)

__all__=["cross_entropy_loss"]
