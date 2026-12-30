"""torch_npu backend with executable native implementations."""

from functools import wraps

import torch

from .._operator_catalog import ALL_OPERATORS
from ._native import *  # noqa: F403
from ._native import __all__ as _native_all
from ._runtime import (
    BACKEND_NAME,
    IMPLEMENTED_OPERATORS,
    NATIVE_IMPLEMENTED_OPERATORS,
    NATIVE_OPERATORS,
    OPTIONAL_OPERATORS,
    REFERENCE_ADAPTER_OPERATORS,
    SPECIALIZED_OPERATORS,
    SUPPORTED_OPERATORS,
    is_available,
)
from .cross_entropy_loss import cross_entropy_loss
from .dynamic_quant import dynamic_quant
from .exp import exp
from .rms_norm import rms_norm
from .softmax import softmax
from .swi_glu import swi_glu


def _guard_npu_operator(function):
    """Require a tensor argument on Ascend before entering a backend route."""

    @wraps(function)
    def guarded(*args, **kwargs):
        tensor = next(
            (
                value
                for value in (*args, *kwargs.values())
                if isinstance(value, torch.Tensor)
            ),
            None,
        )
        if tensor is None or tensor.device.type != "npu":
            raise RuntimeError(f"torch_npu {function.__name__} require an Ascend NPU")
        return function(*args, **kwargs)

    return guarded


for _operator_name in ALL_OPERATORS:
    _operator = globals().get(_operator_name)
    if callable(_operator):
        globals()[_operator_name] = _guard_npu_operator(_operator)

__all__ = [
    "BACKEND_NAME",
    "SUPPORTED_OPERATORS",
    "IMPLEMENTED_OPERATORS",
    "NATIVE_IMPLEMENTED_OPERATORS",
    "OPTIONAL_OPERATORS",
    "NATIVE_OPERATORS",
    "SPECIALIZED_OPERATORS",
    "REFERENCE_ADAPTER_OPERATORS",
    "is_available",
    "exp",
    "swi_glu",
    "dynamic_quant",
    "rms_norm",
    "cross_entropy_loss",
    "softmax",
]
__all__.extend(_native_all)
