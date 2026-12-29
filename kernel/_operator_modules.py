"""Canonical mapping from public operator names to reference modules.

This file is dependency-free so both package entry points and metadata tools can
resolve the same layout without importing PyTorch.
"""

from __future__ import annotations

from ._operator_catalog import ALL_OPERATORS

# A single map keeps the public API independent from the internal grouping of
# the reference implementation files. It also gives tools a stable place to
# resolve an operator without importing all 60 implementations.
OPERATOR_MODULES = {
    "exp": "elementwise",
    "swi_glu": "elementwise",
    "apply_rotary_pos_emb": "fused",
    "image_resize_normalize": "fused",
    "gcd": "geometry",
    "grid_sampler_3d": "geometry",
    "gather": "indexing",
    "scatter": "indexing",
    "unsorted_segment_sum": "indexing",
    "cross_entropy_loss": "losses",
    "arg_max": "reductions",
    "cummin": "reductions",
    "dynamic_quant": "reductions",
    "rms_norm": "reductions",
    "softmax": "reductions",
    "add_rms_norm_dynamic_quant": "add_rms_norm_dynamic_quant",
    "aggregate_hidden": "aggregate_hidden",
    "aggregate_hidden_grad": "aggregate_hidden_grad",
    "attention_residual": "attention_residual",
    "categorical_embedding_bag": "categorical_embedding_bag",
    "compressed_sparse_attention_core": "compressed_sparse_attention_core",
    "conv_2d": "conv_2d",
    "conv_3d_backprop_filter": "conv_3d_backprop_filter",
    "depthwise_conv_2d": "depthwise_conv_2d",
    "dequant_swiglu_quant": "dequant_swiglu_quant",
    "dilation_2d": "dilation_2d",
    "dynamic_mx_quant": "dynamic_mx_quant",
    "embedding_hash_table_lookup_or_insert": "embedding_hash_table_lookup_or_insert",
    "engram_gate_fusion": "engram_gate_fusion",
    "fft_conv": "fft_conv",
    "flash_attention_score_grad_enhance": "flash_attention_score_grad_enhance",
    "fused_causal_conv1d": "fused_causal_conv1d",
    "gqa": "gqa",
    "grouped_matmul": "grouped_matmul",
    "grouped_matmul_swiglu_quant": "grouped_matmul_swiglu_quant",
    "kv_cache_append": "kv_cache_append",
    "kimi_delta_attention": "kimi_delta_attention",
    "lact_ttt_chunk": "lact_ttt_chunk",
    "linear_cross_entropy": "linear_cross_entropy",
    "lstm": "lstm",
    "mhc_post_grad": "mhc_post_grad",
    "mhc_sinkhorn": "mhc_sinkhorn",
    "mla": "mla",
    "mla_prolog": "mla_prolog",
    "moe_gating_top_k_softmax": "moe_gating_top_k_softmax",
    "moe_re_routing": "moe_re_routing",
    "nms": "nms",
    "q4_0_dequant_matmul": "q4_0_dequant_matmul",
    "quant_matmul": "quant_matmul",
    "roi_align": "roi_align",
    "scatter_block_update": "scatter_block_update",
    "selective_scan": "selective_scan",
    "sparse_flash_attention": "sparse_flash_attention",
    "sparse_lightning_indexer_grad_kl_loss_enhance": (
        "sparse_lightning_indexer_grad_kl_loss_enhance"
    ),
    "strided_slice": "strided_slice",
    "tensor_program_vm": "tensor_program_vm",
    "top_k": "top_k",
    "transpose": "transpose",
    "unique": "unique",
    "weight_quant_batch_matmul": "weight_quant_batch_matmul",
}

if set(OPERATOR_MODULES) != set(ALL_OPERATORS):  # pragma: no cover - import guard
    missing = set(ALL_OPERATORS) - set(OPERATOR_MODULES)
    extra = set(OPERATOR_MODULES) - set(ALL_OPERATORS)
    raise RuntimeError(f"operator import map mismatch, missing={missing}, extra={extra}")


__all__ = ["OPERATOR_MODULES"]
