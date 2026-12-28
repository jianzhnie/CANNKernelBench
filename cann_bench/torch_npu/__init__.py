"""torch_npu backend, split into one module per operator."""

from ._runtime import BACKEND_NAME, NATIVE_OPERATORS, SUPPORTED_OPERATORS, is_available
from .cross_entropy_loss import cross_entropy_loss
from .dynamic_quant import dynamic_quant
from .exp import exp
from .rms_norm import rms_norm
from .swi_glu import swi_glu

__all__ = [
    "BACKEND_NAME",
    "SUPPORTED_OPERATORS",
    "NATIVE_OPERATORS",
    "is_available",
    "exp",
    "swi_glu",
    "dynamic_quant",
    "rms_norm",
    "cross_entropy_loss",
]
