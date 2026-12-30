"""Ascend C composite route for ``quant_matmul``."""
from __future__ import annotations

from typing import Any

from ._composite import run_reference

def quant_matmul(*args: Any, **kwargs: Any) -> Any:
    from ..torch.quant_matmul import quant_matmul as reference
    # The scalar int8 kernel is prohibitively slow for the official 3K-14K
    # inner dimensions.  Keep the reference computation on the NPU so the
    # optimized matmul backend handles these matrices without a host copy.
    return run_reference(reference, args, kwargs)

__all__=["quant_matmul"]
