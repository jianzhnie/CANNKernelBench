"""Triton-Ascend backend, split into one module per operator."""

from ._runtime import (
    BACKEND_NAME,
    MAX_CORE_DIM,
    NATIVE_OPERATORS,
    REFERENCE_ADAPTER_OPERATORS,
    SUPPORTED_OPERATORS,
    TRITON_BLOCK_SIZE,
    is_available,
    launch_configuration,
)
from .aggregate_hidden import aggregate_hidden
from .apply_rotary_pos_emb import apply_rotary_pos_emb
from .arg_max import arg_max
from .cross_entropy_loss import cross_entropy_loss
from .cummin import cummin
from .dynamic_quant import dynamic_quant
from .exp import exp
from .gather import gather
from .grid_sampler_3d import grid_sampler_3d
from .image_resize_normalize import image_resize_normalize
from .gcd import gcd
from .kv_cache_append import kv_cache_append
from .linear_cross_entropy import linear_cross_entropy
from .moe_gating_top_k_softmax import moe_gating_top_k_softmax
from .rms_norm import rms_norm
from .scatter import scatter
from .scatter_block_update import scatter_block_update
from .softmax import softmax
from .strided_slice import strided_slice
from .swi_glu import swi_glu
from .top_k import top_k
from .transpose import transpose
from .unsorted_segment_sum import unsorted_segment_sum
from .._reference_adapter import install_reference_adapters

install_reference_adapters(globals(), REFERENCE_ADAPTER_OPERATORS)

__all__ = [
    "BACKEND_NAME",
    "SUPPORTED_OPERATORS",
    "NATIVE_OPERATORS",
    "REFERENCE_ADAPTER_OPERATORS",
    "is_available",
    "MAX_CORE_DIM",
    "TRITON_BLOCK_SIZE",
    "launch_configuration",
    "exp",
    "swi_glu",
    "rms_norm",
    "dynamic_quant",
    "apply_rotary_pos_emb",
    "arg_max",
    "gcd",
    "cross_entropy_loss",
    "gather",
    "grid_sampler_3d",
    "image_resize_normalize",
    "cummin",
    "unsorted_segment_sum",
    "softmax",
    "transpose",
    "scatter",
    "scatter_block_update",
    "kv_cache_append",
    "aggregate_hidden",
    "moe_gating_top_k_softmax",
    "linear_cross_entropy",
    "strided_slice",
    "top_k",
]

__all__.extend(REFERENCE_ADAPTER_OPERATORS)
