"""Triton-Ascend backend, split into one module per operator."""

from ._runtime import (
    BACKEND_NAME,
    MAX_CORE_DIM,
    NATIVE_OPERATORS,
    COMPOSITE_OPERATORS,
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
from .add_rms_norm_dynamic_quant import add_rms_norm_dynamic_quant
from .aggregate_hidden_grad import aggregate_hidden_grad
from .attention_residual import attention_residual
from .categorical_embedding_bag import categorical_embedding_bag
from .compressed_sparse_attention_core import compressed_sparse_attention_core
from .conv_2d import conv_2d
from .conv_3d_backprop_filter import conv_3d_backprop_filter
from .depthwise_conv_2d import depthwise_conv_2d
from .dequant_swiglu_quant import dequant_swiglu_quant
from .dilation_2d import dilation_2d
from .dynamic_mx_quant import dynamic_mx_quant
from .embedding_hash_table_lookup_or_insert import embedding_hash_table_lookup_or_insert
from .engram_gate_fusion import engram_gate_fusion
from .fft_conv import fft_conv
from .flash_attention_score_grad_enhance import flash_attention_score_grad_enhance
from .fused_causal_conv1d import fused_causal_conv1d
from .gqa import gqa
from .grouped_matmul import grouped_matmul
from .grouped_matmul_swiglu_quant import grouped_matmul_swiglu_quant
from .kimi_delta_attention import kimi_delta_attention
from .lact_ttt_chunk import lact_ttt_chunk
from .lstm import lstm
from .mhc_post_grad import mhc_post_grad
from .mhc_sinkhorn import mhc_sinkhorn
from .mla import mla
from .mla_prolog import mla_prolog
from .moe_re_routing import moe_re_routing
from .nms import nms
from .q4_0_dequant_matmul import q4_0_dequant_matmul
from .quant_matmul import quant_matmul
from .roi_align import roi_align
from .selective_scan import selective_scan
from .sparse_flash_attention import sparse_flash_attention
from .sparse_lightning_indexer_grad_kl_loss_enhance import sparse_lightning_indexer_grad_kl_loss_enhance
from .tensor_program_vm import tensor_program_vm
from .unique import unique
from .weight_quant_batch_matmul import weight_quant_batch_matmul

__all__ = [
    "BACKEND_NAME",
    "SUPPORTED_OPERATORS",
    "NATIVE_OPERATORS",
    "COMPOSITE_OPERATORS",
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

__all__.extend(COMPOSITE_OPERATORS)
