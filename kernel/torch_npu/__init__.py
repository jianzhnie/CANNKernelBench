"""torch_npu backend with executable native implementations."""

from ._native import *  # noqa: F403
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
from ._native import __all__ as _native_all

__all__.extend(_native_all)
