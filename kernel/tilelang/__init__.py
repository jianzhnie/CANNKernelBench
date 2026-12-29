"""TileLang-Ascend backend, split into one module per operator."""

from ._runtime import (
    BACKEND_NAME,
    NATIVE_OPERATORS,
    REFERENCE_ADAPTER_OPERATORS,
    SUPPORTED_OPERATORS,
    canonical_input,
    is_available,
)
from .exp import exp
from .rms_norm import rms_norm
from .softmax import softmax
from .swi_glu import swi_glu
from .transpose import transpose
from .._reference_adapter import install_reference_adapters

install_reference_adapters(globals(), REFERENCE_ADAPTER_OPERATORS)

__all__ = [
    "BACKEND_NAME",
    "SUPPORTED_OPERATORS",
    "NATIVE_OPERATORS",
    "REFERENCE_ADAPTER_OPERATORS",
    "is_available",
    "canonical_input",
    "exp",
    "swi_glu",
    "rms_norm",
    "softmax",
    "transpose",
]

__all__.extend(REFERENCE_ADAPTER_OPERATORS)
