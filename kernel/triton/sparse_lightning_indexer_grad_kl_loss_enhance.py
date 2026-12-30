"""Triton-Ascend composite route for ``sparse_lightning_indexer_grad_kl_loss_enhance``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def sparse_lightning_indexer_grad_kl_loss_enhance(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.sparse_lightning_indexer_grad_kl_loss_enhance import (
        sparse_lightning_indexer_grad_kl_loss_enhance as reference,
    )

    return run_reference(reference, args, kwargs)


__all__ = ["sparse_lightning_indexer_grad_kl_loss_enhance"]
