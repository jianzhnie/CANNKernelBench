"""PyTorch baseline implementations for the level 1 and level 2 tasks."""

from .torch.elementwise import exp, swi_glu
from .torch.fused import apply_rotary_pos_emb, image_resize_normalize
from .torch.geometry import gcd, grid_sampler_3d
from .torch.indexing import gather, scatter, unsorted_segment_sum
from .torch.losses import cross_entropy_loss
from .torch.reductions import arg_max, cummin, dynamic_quant, rms_norm, softmax

__all__ = [
    "apply_rotary_pos_emb",
    "arg_max",
    "cross_entropy_loss",
    "cummin",
    "dynamic_quant",
    "exp",
    "gather",
    "gcd",
    "grid_sampler_3d",
    "image_resize_normalize",
    "rms_norm",
    "scatter",
    "softmax",
    "swi_glu",
    "unsorted_segment_sum",
]


# Vendored official level 3-5 PyTorch baselines.
from .torch.add_rms_norm_dynamic_quant import add_rms_norm_dynamic_quant
from .torch.aggregate_hidden import aggregate_hidden
from .torch.aggregate_hidden_grad import aggregate_hidden_grad
from .torch.attention_residual import attention_residual
from .torch.categorical_embedding_bag import categorical_embedding_bag
from .torch.compressed_sparse_attention_core import compressed_sparse_attention_core
from .torch.conv_2d import conv_2d
from .torch.conv_3d_backprop_filter import conv_3d_backprop_filter
from .torch.depthwise_conv_2d import depthwise_conv_2d
from .torch.dequant_swiglu_quant import dequant_swiglu_quant
from .torch.dilation_2d import dilation_2d
from .torch.dynamic_mx_quant import dynamic_mx_quant
from .torch.embedding_hash_table_lookup_or_insert import (
    embedding_hash_table_lookup_or_insert,
)
from .torch.engram_gate_fusion import engram_gate_fusion
from .torch.fft_conv import fft_conv
from .torch.flash_attention_score_grad_enhance import flash_attention_score_grad_enhance
from .torch.fused_causal_conv1d import fused_causal_conv1d
from .torch.gqa import gqa
from .torch.grouped_matmul import grouped_matmul
from .torch.grouped_matmul_swiglu_quant import grouped_matmul_swiglu_quant
from .torch.kimi_delta_attention import kimi_delta_attention
from .torch.kv_cache_append import kv_cache_append
from .torch.lact_ttt_chunk import lact_ttt_chunk
from .torch.linear_cross_entropy import linear_cross_entropy
from .torch.lstm import lstm
from .torch.mhc_post_grad import mhc_post_grad
from .torch.mhc_sinkhorn import mhc_sinkhorn
from .torch.mla import mla
from .torch.mla_prolog import mla_prolog
from .torch.moe_gating_top_k_softmax import moe_gating_top_k_softmax
from .torch.moe_re_routing import moe_re_routing
from .torch.nms import nms
from .torch.q4_0_dequant_matmul import q4_0_dequant_matmul
from .torch.quant_matmul import quant_matmul
from .torch.roi_align import roi_align
from .torch.scatter_block_update import scatter_block_update
from .torch.selective_scan import selective_scan
from .torch.sparse_flash_attention import sparse_flash_attention
from .torch.sparse_lightning_indexer_grad_kl_loss_enhance import (
    sparse_lightning_indexer_grad_kl_loss_enhance,
)
from .torch.strided_slice import strided_slice
from .torch.tensor_program_vm import tensor_program_vm
from .torch.top_k import top_k
from .torch.transpose import transpose
from .torch.unique import unique
from .torch.weight_quant_batch_matmul import weight_quant_batch_matmul

__all__.extend([
    "add_rms_norm_dynamic_quant",
    "aggregate_hidden",
    "aggregate_hidden_grad",
    "categorical_embedding_bag",
    "conv_2d",
    "conv_3d_backprop_filter",
    "depthwise_conv_2d",
    "dequant_swiglu_quant",
    "dilation_2d",
    "embedding_hash_table_lookup_or_insert",
    "engram_gate_fusion",
    "grouped_matmul",
    "kv_cache_append",
    "mhc_post_grad",
    "mhc_sinkhorn",
    "moe_gating_top_k_softmax",
    "moe_re_routing",
    "nms",
    "q4_0_dequant_matmul",
    "quant_matmul",
    "roi_align",
    "scatter_block_update",
    "strided_slice",
    "top_k",
    "transpose",
    "unique",
    "weight_quant_batch_matmul",
    "attention_residual",
    "dynamic_mx_quant",
    "fft_conv",
    "flash_attention_score_grad_enhance",
    "fused_causal_conv1d",
    "gqa",
    "grouped_matmul_swiglu_quant",
    "linear_cross_entropy",
    "lstm",
    "mla",
    "mla_prolog",
    "selective_scan",
    "sparse_flash_attention",
    "compressed_sparse_attention_core",
    "kimi_delta_attention",
    "lact_ttt_chunk",
    "sparse_lightning_indexer_grad_kl_loss_enhance",
    "tensor_program_vm",
])
