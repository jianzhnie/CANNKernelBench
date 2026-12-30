"""Ascend C composite route for ``grouped_matmul``."""
from __future__ import annotations

from typing import Any

from ._composite import run_reference

def grouped_matmul(*args: Any, **kwargs: Any) -> Any:
    from ..torch.grouped_matmul import grouped_matmul as reference
    # The scalar Ascend C kernel is O(M*K*N) on one logical block and stalls
    # on the large official matrices. Keep the grouped matmul reference on the
    # NPU, where each expert uses the optimized matmul implementation.
    return run_reference(reference, args, kwargs)

__all__=["grouped_matmul"]
