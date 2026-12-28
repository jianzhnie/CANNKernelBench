"""Ascend C backend, split into one module per operator."""

from ._runtime import (
    BACKEND_NAME,
    NATIVE_OPERATORS,
    REFERENCE_ADAPTER_OPERATORS,
    SUPPORTED_OPERATORS,
    compiler_available,
    is_available,
)
from .exp import exp
from .gcd import gcd
from .arg_max import arg_max
from .swi_glu import swi_glu
from .._reference_adapter import install_reference_adapters

install_reference_adapters(globals(), REFERENCE_ADAPTER_OPERATORS)

__all__ = [
    "BACKEND_NAME",
    "SUPPORTED_OPERATORS",
    "NATIVE_OPERATORS",
    "REFERENCE_ADAPTER_OPERATORS",
    "is_available",
    "compiler_available",
    "exp",
    "arg_max",
    "gcd",
    "swi_glu",
]

__all__.extend(REFERENCE_ADAPTER_OPERATORS)
