"""Standalone Ascend C compiler and launch path for baseline operators."""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as functional

# Keep the local Ascend910/A2-A3 default while allowing a platform runner to
# provide the exact SoC target.  The platform label (for example ``910c``) is
# not itself a valid bisheng architecture value, so the runner must set this
# to the compiler's ``dav-*`` value when it differs from the local default.
ASCEND_C_ARCHITECTURE = os.environ.get("ASCEND_C_ARCHITECTURE", "dav-2201")
VECTOR_WIDTH = 2048
FLOAT_LANES = 8
MAX_AICORE_BLOCKS = 24


def grid_for(work_items: int, *, items_per_block: int = 4096) -> int:
    """Choose a bounded grid for independent Ascend C work items.

    The original launch path used one block for almost every kernel.  Scalar
    GM loops then serialized otherwise independent rows or output elements.
    Keep small workloads on one block to avoid launch overhead, while feeding
    larger workloads to all available AIV blocks.  Kernels that use this
    helper must use ``GetBlockIdx`` and ``GetBlockNum`` for their outer loop.
    """

    # Scalar GM kernels in the current CANN 9.2 launcher must remain on one
    # block. Their device-side block metadata is not stable for a partial grid
    # and a multi-block launch can leave gaps in a grid-stride loop. Keep this
    # helper as the policy point for a future vector-kernel opt-in.
    del work_items, items_per_block
    return 1
@cache
def load_library() -> ctypes.CDLL:
    """Compile and load the standalone Ascend C baseline library once."""
    compiler = shutil.which("bisheng")
    ascend_root = os.environ.get("ASCEND_HOME_PATH")
    if compiler is None or not ascend_root:
        raise RuntimeError("Source CANN before using the standalone Ascend C backend")
    source_path = Path(__file__).with_name("ascendc.cpp")
    with TemporaryDirectory(prefix="cannbench-ascendc-") as build_directory:
        library_path = Path(build_directory) / "cannbench_ascendc.so"
        command = [
            compiler,
            f"--npu-arch={ASCEND_C_ARCHITECTURE}",
            "-std=c++17",
            "-O2",
            "-xasc",
            f"-I{ascend_root}/include",
            f"-I{ascend_root}/pkg_inc",
            f"-I{ascend_root}/pkg_inc/runtime",
            f"-L{ascend_root}/lib64",
            "-lruntime",
            "-lascendcl",
            "-fPIC",
            "--shared",
            str(source_path),
            "-o",
            str(library_path),
        ]
        completed_process = subprocess.run(
            command,
            cwd=build_directory,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if completed_process.returncode != 0:
            raise RuntimeError(
                "Ascend C compilation failed "
                f"(architecture={ASCEND_C_ARCHITECTURE}, command={' '.join(command)})\n"
                f"{completed_process.stdout}"
            )
        library = ctypes.CDLL(str(library_path))
    pointer_type = ctypes.c_void_p
    integer_type = ctypes.c_uint32
    launch_arguments = [
        pointer_type,
        integer_type,
        pointer_type,
        pointer_type,
        integer_type,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    library.launch_exp.argtypes = launch_arguments
    library.launch_swiglu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    library.launch_exp.restype = ctypes.c_int
    library.launch_swiglu.restype = ctypes.c_int
    library.launch_gcd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    library.launch_gcd.restype = ctypes.c_int
    library.launch_argmax.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    library.launch_argmax.restype = ctypes.c_int
    library.launch_transpose.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    library.launch_transpose.restype = ctypes.c_int
    library.launch_softmax.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    library.launch_softmax.restype = ctypes.c_int
    library.launch_cross_entropy_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32,
    ]
    library.launch_cross_entropy_f32.restype = ctypes.c_int
    library.launch_image_resize_norm_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_bool,
    ]
    library.launch_image_resize_norm_f32.restype = ctypes.c_int
    library.launch_add_rms_quant.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
    ]
    library.launch_add_rms_quant.restype = ctypes.c_int
    library.launch_dequant_swiglu.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_bool, ctypes.c_bool,
    ]
    library.launch_dequant_swiglu.restype = ctypes.c_int
    library.launch_grouped_matmul.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_bool,
        ctypes.c_bool,
    ]
    library.launch_grouped_matmul.restype = ctypes.c_int
    library.launch_quant_matmul.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_bool, ctypes.c_bool,
        ctypes.c_bool, ctypes.c_bool,
    ]
    library.launch_quant_matmul.restype = ctypes.c_int
    library.launch_weight_quant_matmul.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_bool, ctypes.c_bool,
    ]
    library.launch_weight_quant_matmul.restype = ctypes.c_int
    library.launch_q4_matmul.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32,
    ]
    library.launch_q4_matmul.restype = ctypes.c_int
    library.launch_mhc_sinkhorn.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
    ]
    library.launch_mhc_sinkhorn.restype = ctypes.c_int
    library.launch_moe_gating.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_bool,
    ]
    library.launch_moe_gating.restype = ctypes.c_int
    library.launch_linear_cross_entropy.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    library.launch_linear_cross_entropy.restype = ctypes.c_int
    library.launch_conv3d_filter_grad.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    library.launch_conv3d_filter_grad.restype = ctypes.c_int
    library.launch_tensor_program_vm.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    library.launch_tensor_program_vm.restype = ctypes.c_int
    library.launch_attention_residual.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ctypes.c_float, ctypes.c_bool,
    ]
    library.launch_attention_residual.restype = ctypes.c_int
    library.launch_roi_align.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_int32, ctypes.c_bool,
    ]
    library.launch_roi_align.restype = ctypes.c_int
    library.launch_embedding_hash.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_bool, ctypes.c_int64,
    ]
    library.launch_embedding_hash.restype = ctypes.c_int
    library.launch_embedding_hash_safe.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    library.launch_embedding_hash_safe.restype = ctypes.c_int
    library.launch_mhc_post_grad.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32,
    ]
    library.launch_mhc_post_grad.restype = ctypes.c_int
    library.launch_gqa.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_bool,
    ]
    library.launch_gqa.restype = ctypes.c_int
    library.launch_selective_scan.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
    ]
    library.launch_selective_scan.restype = ctypes.c_int
    library.launch_lstm.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_bool, ctypes.c_bool,
    ]
    library.launch_lstm.restype = ctypes.c_int
    library.launch_grouped_swiglu_quant.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32,
    ]
    library.launch_grouped_swiglu_quant.restype = ctypes.c_int
    library.launch_fft_conv.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32,
    ]
    library.launch_fft_conv.restype = ctypes.c_int
    library.launch_kimi_delta.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_bool, ctypes.c_float,
    ]
    library.launch_kimi_delta.restype = ctypes.c_int
    library.launch_fused_causal_conv.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_bool, ctypes.c_bool, ctypes.c_int32,
    ]
    library.launch_fused_causal_conv.restype = ctypes.c_int
    library.launch_sparse_attention.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ctypes.c_bool,
    ]
    library.launch_sparse_attention.restype = ctypes.c_int
    library.launch_compressed_sparse.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
    ]
    library.launch_compressed_sparse.restype = ctypes.c_int
    library.launch_engram.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
    ]
    library.launch_engram.restype = ctypes.c_int
    library.launch_dynamic_mx.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
    ]
    library.launch_dynamic_mx.restype = ctypes.c_int
    library.launch_mla.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_float, ctypes.c_bool,
    ]
    library.launch_mla.restype = ctypes.c_int
    library.launch_flash_grad.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ctypes.c_bool,
    ]
    library.launch_flash_grad.restype = ctypes.c_int
    library.launch_mla_prolog.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_float, ctypes.c_float,
    ]
    library.launch_mla_prolog.restype = ctypes.c_int
    library.launch_lact.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_bool,
    ]
    library.launch_lact.restype = ctypes.c_int
    library.launch_sparse_lightning.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_int32,
    ]
    library.launch_sparse_lightning.restype = ctypes.c_int
    gather_arguments = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
    ]
    library.launch_gather_f32_dim0.argtypes = gather_arguments
    library.launch_gather_f32_dim0.restype = ctypes.c_int
    library.launch_gather_i32_dim0.argtypes = gather_arguments
    library.launch_gather_i32_dim0.restype = ctypes.c_int
    slice_arguments = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    library.launch_strided_slice_f32.argtypes = slice_arguments
    library.launch_strided_slice_f32.restype = ctypes.c_int
    library.launch_strided_slice_i32.argtypes = slice_arguments
    library.launch_strided_slice_i32.restype = ctypes.c_int
    scatter_arguments = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
    ]
    library.launch_scatter_f32_dim0.argtypes = scatter_arguments
    library.launch_scatter_f32_dim0.restype = ctypes.c_int
    library.launch_scatter_i32_dim0.argtypes = scatter_arguments
    library.launch_scatter_i32_dim0.restype = ctypes.c_int
    segment_arguments = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    library.launch_unsorted_segment_sum_f32.argtypes = segment_arguments
    library.launch_unsorted_segment_sum_f32.restype = ctypes.c_int
    library.launch_unsorted_segment_sum_i32.argtypes = segment_arguments
    library.launch_unsorted_segment_sum_i32.restype = ctypes.c_int
    topk_arguments = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_bool,
    ]
    library.launch_topk_f32_1d.argtypes = topk_arguments
    library.launch_topk_f32_1d.restype = ctypes.c_int
    kv_arguments = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    library.launch_kv_cache_append_f32.argtypes = kv_arguments
    library.launch_kv_cache_append_f32.restype = ctypes.c_int
    rope_arguments = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_bool,
    ]
    library.launch_rope_f32.argtypes = rope_arguments
    library.launch_rope_f32.restype = ctypes.c_int
    cummin_arguments = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
    ]
    library.launch_cummin_f32.argtypes = cummin_arguments
    library.launch_cummin_f32.restype = ctypes.c_int
    library.launch_cummin_i32.argtypes = cummin_arguments
    library.launch_cummin_i32.restype = ctypes.c_int
    dynamic_arguments = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    library.launch_dynamic_quant_f32.argtypes = dynamic_arguments
    library.launch_dynamic_quant_f32.restype = ctypes.c_int
    library.launch_rms_norm.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
        ctypes.c_float,
    ]
    library.launch_rms_norm.restype = ctypes.c_int
    library.launch_aggregate_hidden.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    library.launch_aggregate_hidden.restype = ctypes.c_int
    library.launch_aggregate_hidden_grad.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    library.launch_aggregate_hidden_grad.restype = ctypes.c_int
    library.launch_scatter_block_update.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    library.launch_scatter_block_update.restype = ctypes.c_int
    library.launch_dilation_2d.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    library.launch_dilation_2d.restype = ctypes.c_int
    library.launch_categorical_embedding_bag.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_bool,
        ctypes.c_int32,
    ]
    library.launch_categorical_embedding_bag.restype = ctypes.c_int
    library.launch_grid_sampler_nearest.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    library.launch_grid_sampler_nearest.restype = ctypes.c_int
    library.launch_nms.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_float]
    library.launch_nms.restype = ctypes.c_int
    library.launch_unique_i32.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    library.launch_unique_i32.restype = ctypes.c_int
    library.launch_moe_reroute_f32.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    library.launch_moe_reroute_f32.restype = ctypes.c_int
    library.launch_conv2d.argtypes = [ctypes.c_void_p, ctypes.c_uint32] + [ctypes.c_void_p]*4 + [ctypes.c_uint32]*11 + [ctypes.c_int32]*2 + [ctypes.c_uint32]*2
    library.launch_conv2d.restype = ctypes.c_int
    library.launch_depthwise_conv2d.argtypes = [ctypes.c_void_p, ctypes.c_uint32] + [ctypes.c_void_p]*4 + [ctypes.c_uint32]*10 + [ctypes.c_int32]*2 + [ctypes.c_uint32]*2
    library.launch_depthwise_conv2d.restype = ctypes.c_int
    return library


def aligned_values(input_values: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pad FP32 values to the Ascend C DMA lane width."""
    element_count = input_values.numel()
    aligned_count = (element_count + FLOAT_LANES - 1) // FLOAT_LANES * FLOAT_LANES
    if aligned_count == element_count:
        return input_values, element_count
    padded_values = functional.pad(input_values, (0, aligned_count - element_count))
    return padded_values, element_count


def stream_pointer(input_values: torch.Tensor) -> int:
    """Return the current ACL stream pointer for the input device."""
    device_index = input_values.device.index
    if device_index is None:
        device_index = torch.npu.current_device()
    return int(torch.npu.current_stream(device_index).npu_stream)


def launch_exp(
    input: torch.Tensor,
    base: float,
    scale: float,
    shift: float,
) -> torch.Tensor:
    """Launch Ascend C generalized exp and restore the input dtype and shape."""
    input_values, element_count = aligned_values(input.float().contiguous().reshape(-1))
    output_values = torch.empty_like(input_values)
    base_log = 1.0 if base <= 0 else math.log(base)
    grid = min(24, max(1, (input_values.numel() + VECTOR_WIDTH - 1) // VECTOR_WIDTH))
    status = load_library().launch_exp(
        stream_pointer(input),
        grid,
        input_values.data_ptr(),
        output_values.data_ptr(),
        input_values.numel(),
        scale,
        shift,
        base_log,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C exp launch failed with status {status}")
    return output_values[:element_count].reshape(input.shape).to(input.dtype)


def launch_swi_glu(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Launch Ascend C official SwiGLU and restore the input dtype and shape."""
    first_values, element_count = aligned_values(first.float().contiguous().reshape(-1))
    second_values, second_count = aligned_values(
        second.float().contiguous().reshape(-1)
    )
    if element_count != second_count:
        raise ValueError("SwiGLU halves must have equal element counts")
    output_values = torch.empty_like(first_values)
    grid = min(24, max(1, (first_values.numel() + VECTOR_WIDTH - 1) // VECTOR_WIDTH))
    status = load_library().launch_swiglu(
        stream_pointer(first),
        grid,
        first_values.data_ptr(),
        second_values.data_ptr(),
        output_values.data_ptr(),
        first_values.numel(),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C SwiGLU launch failed with status {status}")
    return output_values[:element_count].reshape(first.shape).to(first.dtype)


def launch_gcd(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Launch the standalone Ascend C int32 GCD kernel."""
    first_values = first.contiguous().reshape(-1)
    second_values = second.contiguous().reshape(-1)
    output_values = torch.empty_like(first_values)
    # The scalar GM implementation deliberately uses one block.  This avoids
    # relying on block-local scalar pointer semantics while establishing the
    # correctness reference for the native kernel.
    grid = 1
    status = load_library().launch_gcd(
        stream_pointer(first),
        grid,
        first_values.data_ptr(),
        second_values.data_ptr(),
        output_values.data_ptr(),
        first_values.numel(),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C gcd launch failed with status {status}")
    return output_values.reshape(first.shape)


def launch_argmax(input_values: torch.Tensor) -> torch.Tensor:
    """Launch the standalone Ascend C argmax scan."""
    rows, width = input_values.shape
    output_values = torch.empty(rows, dtype=torch.int64, device=input_values.device)
    status = load_library().launch_argmax(
        stream_pointer(input_values),
        1,
        input_values.data_ptr(),
        output_values.data_ptr(),
        rows,
        width,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C argmax launch failed with status {status}")
    return output_values


def launch_transpose(input_values: torch.Tensor) -> torch.Tensor:
    """Launch the standalone Ascend C 2D transpose kernel."""
    if input_values.ndim != 2:
        raise ValueError("Ascend C transpose expects a 2D tensor")
    rows, columns = input_values.shape
    values = input_values.float().contiguous()
    output_values = torch.empty((columns, rows), dtype=torch.float32, device=values.device)
    status = load_library().launch_transpose(
        stream_pointer(values), 1, values.data_ptr(), output_values.data_ptr(), rows, columns
    )
    if status != 0:
        raise RuntimeError(f"Ascend C transpose launch failed with status {status}")
    return output_values.to(input_values.dtype)


def launch_softmax(input_values: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Launch the Ascend C row-wise FP32 softmax kernel."""
    normalized_dim = dim if dim >= 0 else input_values.ndim + dim
    if normalized_dim != input_values.ndim - 1:
        raise ValueError("Ascend C softmax requires the last dimension")
    width = input_values.shape[-1]
    if width <= 0 or width > VECTOR_WIDTH:
        raise ValueError("Ascend C softmax width must be in [1, 2048]")
    # Vector instructions operate on complete eight-lane DMA blocks.  Pad
    # with negative infinity so the extra lanes cannot affect the row max or
    # sum, then remove them from the returned tensor.
    padded_width = (width + FLOAT_LANES - 1) // FLOAT_LANES * FLOAT_LANES
    values = input_values.float().contiguous()
    if padded_width != width:
        values = functional.pad(values, (0, padded_width - width), value=float("-inf"))
    rows = values.numel() // padded_width
    output_values = torch.empty_like(values)
    # A single block keeps row ownership deterministic on the standalone
    # launcher. The kernel itself iterates over all rows.
    grid = 1
    status = load_library().launch_softmax(
        stream_pointer(values), grid, values.data_ptr(), output_values.data_ptr(), rows, padded_width
    )
    if status != 0:
        raise RuntimeError(f"Ascend C softmax launch failed with status {status}")
    return output_values[..., :width].to(input_values.dtype)


def launch_cross_entropy(
    input_values: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> torch.Tensor:
    """Launch the standalone FP32 hard-target cross-entropy kernel."""
    if input_values.ndim != 2 or target.ndim != 1 or target.shape[0] != input_values.shape[0]:
        raise ValueError("Ascend C cross_entropy expects input [rows, classes] and target [rows]")
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"unsupported reduction: {reduction}")
    values = input_values.float().contiguous()
    labels = target.to(torch.int32).contiguous()
    output_size = values.shape[0] if reduction == "none" else 1
    output = torch.empty(output_size, dtype=torch.float32, device=values.device)
    reduction_code = {"mean": 0, "sum": 1, "none": 2}[reduction]
    status = load_library().launch_cross_entropy_f32(
        stream_pointer(values), 1, values.data_ptr(), labels.data_ptr(),
        output.data_ptr(), values.shape[0], values.shape[1], reduction_code,
        int(ignore_index),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C cross_entropy launch failed with status {status}")
    return output.to(input_values.dtype) if reduction == "none" else output.reshape(()).to(input_values.dtype)


def launch_image_resize_normalize(
    input_values: torch.Tensor,
    mean: torch.Tensor,
    stdev: torch.Tensor,
    out_h: int,
    out_w: int,
    align_corners: bool,
) -> torch.Tensor:
    """Launch NCHW bilinear resize followed by per-channel normalization."""
    if input_values.ndim != 4 or mean.numel() != input_values.shape[1] or stdev.numel() != input_values.shape[1]:
        raise ValueError("image_resize_normalize expects x [B,C,H,W] and channel vectors")
    values = input_values.float().contiguous()
    means = mean.float().contiguous().reshape(-1)
    scales = stdev.float().contiguous().reshape(-1)
    output = torch.empty(
        (values.shape[0], values.shape[1], int(out_h), int(out_w)),
        dtype=torch.float32,
        device=values.device,
    )
    status = load_library().launch_image_resize_norm_f32(
        stream_pointer(values), 1, values.data_ptr(), means.data_ptr(), scales.data_ptr(),
        output.data_ptr(), values.shape[0], values.shape[1], values.shape[2],
        values.shape[3], int(out_h), int(out_w), bool(align_corners),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C image_resize_normalize launch failed with status {status}")
    return output.to(input_values.dtype)


def launch_add_rms_norm_dynamic_quant(
    x1: torch.Tensor, x2: torch.Tensor, gamma: torch.Tensor, epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x1.ndim < 1 or x1.shape != x2.shape or gamma.ndim != 1:
        raise ValueError("Ascend C add_rms_norm_dynamic_quant expects matching tensors and 1D gamma")
    if x1.shape[-1] <= 0 or gamma.shape[0] != x1.shape[-1]:
        raise ValueError("Ascend C add_rms_norm_dynamic_quant requires a non-empty matching width")
    values1 = x1.float().contiguous()
    values2 = x2.float().contiguous()
    weights = gamma.float().contiguous().reshape(-1)
    width = values1.shape[-1]
    rows = values1.numel() // width
    quantized = torch.empty(values1.shape, dtype=torch.int8, device=x1.device)
    added = torch.empty_like(values1)
    scales = torch.empty(values1.shape[:-1], dtype=torch.float32, device=x1.device)
    status = load_library().launch_add_rms_quant(
        stream_pointer(values1), 1, values1.data_ptr(), values2.data_ptr(),
        weights.data_ptr(), quantized.data_ptr(), added.data_ptr(), scales.data_ptr(),
        rows, width, float(epsilon),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C add_rms_norm_dynamic_quant launch failed with status {status}")
    return quantized, added.to(x1.dtype), scales


def launch_dequant_swiglu_quant(
    input_values: torch.Tensor,
    weight_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    activate_left: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = input_values.shape
    x_is_int = input_values.dtype == torch.int32
    if x_is_int:
        values = input_values.contiguous()
        weights = weight_scale.float().contiguous().reshape(-1)
        activations = activation_scale.float().contiguous().reshape(-1)
    else:
        values = input_values.float().contiguous()
        weights = torch.empty(0, dtype=torch.float32, device=input_values.device)
        activations = torch.empty(0, dtype=torch.float32, device=input_values.device)
    smooth = torch.empty(0, dtype=torch.float32, device=input_values.device) if quant_scale is None else quant_scale.float().contiguous().reshape(-1)
    output = torch.empty((rows, width // 2), dtype=torch.int8, device=input_values.device)
    scales = torch.empty(rows, dtype=torch.float32, device=input_values.device)
    status = load_library().launch_dequant_swiglu(
        stream_pointer(values), 1, values.data_ptr(), weights.data_ptr(),
        activations.data_ptr(), smooth.data_ptr(), output.data_ptr(), scales.data_ptr(),
        rows, width, bool(x_is_int), bool(activate_left),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C dequant_swiglu_quant launch failed with status {status}")
    return output, scales


def launch_grouped_matmul(
    input_values: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
    group_list, split_item: int, transpose_weight: bool,
) -> list[torch.Tensor]:
    values = input_values.float().contiguous()
    weights = weight.float().contiguous()
    rows, k = values.shape
    experts = weights.shape[0]
    n = weights.shape[1] if transpose_weight else weights.shape[2]
    ends = torch.as_tensor(group_list, dtype=torch.int32, device=input_values.device).contiguous()
    bias_values = torch.empty(0, dtype=torch.float32, device=input_values.device) if bias is None else bias.float().contiguous()
    output = torch.empty((rows, n), dtype=torch.float32, device=input_values.device)
    status = load_library().launch_grouped_matmul(
        stream_pointer(values), 1, values.data_ptr(), weights.data_ptr(), bias_values.data_ptr(),
        ends.data_ptr(), output.data_ptr(), rows, k, experts, n, bool(transpose_weight),
        bool(bias is not None),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C grouped_matmul launch failed with status {status}")
    output = output.to(input_values.dtype)
    starts = [0] + [int(v) for v in ends[:-1].cpu().tolist()]
    end_values = [int(v) for v in ends.cpu().tolist()]
    if split_item in (0, 1):
        return [output[starts[i]:end_values[i]] for i in range(experts)]
    return [output]


def launch_quant_matmul(
    x1: torch.Tensor, x2: torch.Tensor, scale: torch.Tensor,
    offset: torch.Tensor | None, pertoken_scale: torch.Tensor | None,
    bias: torch.Tensor | None, output_dtype: str | None,
) -> torch.Tensor:
    if x1.ndim != 2 or x2.ndim != 2:
        raise ValueError("Ascend C quant_matmul expects 2D matrices")
    rows, k = x1.shape
    n = x2.shape[1]
    scales = scale.float().contiguous().reshape(-1)
    offsets = torch.empty(0, dtype=torch.float32, device=x1.device) if offset is None else offset.float().contiguous().reshape(-1)
    per_token = torch.empty(0, dtype=torch.float32, device=x1.device) if pertoken_scale is None else pertoken_scale.float().contiguous().reshape(-1)
    bias_values = torch.empty(0, dtype=torch.float32, device=x1.device) if bias is None else bias.contiguous()
    output = torch.empty((rows, n), dtype=torch.float32, device=x1.device)
    status = load_library().launch_quant_matmul(
        stream_pointer(x1), 1, x1.contiguous().data_ptr(), x2.contiguous().data_ptr(),
        scales.data_ptr(), offsets.data_ptr(), per_token.data_ptr(), bias_values.data_ptr(),
        output.data_ptr(), rows, k, n, scales.numel(), offset is not None,
        pertoken_scale is not None, bias is not None, bias is not None and bias.dtype == torch.int32,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C quant_matmul launch failed with status {status}")
    return output.to(torch.bfloat16 if output_dtype == "bfloat16" else torch.float16)


def launch_weight_quant_batch_matmul(
    input_values: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
    offset: torch.Tensor | None, bias: torch.Tensor | None,
) -> torch.Tensor:
    values = input_values.float().contiguous()
    weights = weight.to(torch.int8).contiguous()
    scales = scale.float().contiguous().reshape(-1)
    offsets = torch.empty(0, dtype=torch.float32, device=input_values.device) if offset is None else offset.float().contiguous().reshape(-1)
    bias_values = torch.empty(0, dtype=torch.float32, device=input_values.device) if bias is None else bias.float().contiguous().reshape(-1)
    rows, k = values.shape
    n = weights.shape[1]
    output = torch.empty((rows, n), dtype=torch.float32, device=input_values.device)
    status = load_library().launch_weight_quant_matmul(
        stream_pointer(values), 1, values.data_ptr(), weights.data_ptr(), scales.data_ptr(),
        offsets.data_ptr(), bias_values.data_ptr(), output.data_ptr(), rows, k, n,
        offset is not None, bias is not None,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C weight_quant_batch_matmul launch failed with status {status}")
    return output.to(input_values.dtype)


def launch_q4_0_dequant_matmul(
    input_values: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor,
    out_features: int, in_features: int,
) -> torch.Tensor:
    if input_values.ndim < 1 or in_features <= 0 or out_features <= 0:
        raise ValueError("Ascend C q4_0_dequant_matmul requires positive feature sizes")
    if input_values.shape[-1] != in_features:
        raise ValueError("Ascend C q4_0_dequant_matmul input width must match in_features")
    values = input_values.float().contiguous()
    packed = qweight.to(torch.uint8).contiguous()
    scale_values = scales.float().contiguous()
    rows = values.numel() // in_features
    output = torch.empty((rows, out_features), dtype=torch.float32, device=input_values.device)
    status = load_library().launch_q4_matmul(
        stream_pointer(values), 1, values.data_ptr(), packed.data_ptr(),
        scale_values.data_ptr(), output.data_ptr(), rows, out_features, in_features,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C q4_0_dequant_matmul launch failed with status {status}")
    return output.reshape(*input_values.shape[:-1], out_features).to(input_values.dtype)


def launch_mhc_sinkhorn(input_values: torch.Tensor, iter_step: int, epsilon: float) -> torch.Tensor:
    values = input_values.float().contiguous()
    output = torch.empty_like(values)
    status = load_library().launch_mhc_sinkhorn(
        stream_pointer(values), 1, values.data_ptr(), output.data_ptr(), values.shape[0],
        values.shape[-1], int(iter_step), float(epsilon),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C mhc_sinkhorn launch failed with status {status}")
    return output.to(input_values.dtype)


def launch_moe_gating_top_k_softmax(
    input_values: torch.Tensor, finished: torch.Tensor | None, k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    values = input_values.float().contiguous().reshape(-1, input_values.shape[-1])
    finished_values = torch.empty(0, dtype=torch.uint8, device=input_values.device) if finished is None else finished.to(torch.uint8).contiguous().reshape(-1)
    output_values = torch.empty((values.shape[0], int(k)), dtype=torch.float32, device=input_values.device)
    output_indices = torch.empty((values.shape[0], int(k)), dtype=torch.int32, device=input_values.device)
    row_indices = torch.empty_like(output_indices)
    status = load_library().launch_moe_gating(
        stream_pointer(values), 1, values.data_ptr(), output_values.data_ptr(),
        output_indices.data_ptr(), row_indices.data_ptr(), finished_values.data_ptr(),
        values.shape[0], values.shape[1], int(k), finished is not None,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C moe_gating_top_k_softmax launch failed with status {status}")
    out_shape = (*input_values.shape[:-1], int(k))
    return output_values.reshape(out_shape).to(input_values.dtype), output_indices.reshape(out_shape), row_indices.reshape(out_shape)


def launch_linear_cross_entropy(
    hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor,
    reduction: str, ignore_index: int,
) -> torch.Tensor:
    h = hidden.float().contiguous()
    w = weight.float().contiguous()
    l = labels.to(torch.int32).contiguous()
    output = torch.empty(1, dtype=torch.float32, device=hidden.device)
    status = load_library().launch_linear_cross_entropy(
        stream_pointer(h), 1, h.data_ptr(), w.data_ptr(), l.data_ptr(), output.data_ptr(),
        h.shape[0], h.shape[1], w.shape[0], 0 if reduction == "mean" else 1, int(ignore_index),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C linear_cross_entropy launch failed with status {status}")
    return output


def launch_conv3d_backprop_filter(
    input_values: torch.Tensor, grad: torch.Tensor, strides, pads, dilations,
    groups: int, filter_size,
) -> torch.Tensor:
    x = input_values.float().contiguous()
    dy = grad.float().contiguous()
    n, cin, din, hin, win = x.shape
    cout, cin_group, kd, kh, kw = [int(v) for v in filter_size]
    dout, hout, wout = grad.shape[2:]
    output = torch.empty((cout, cin_group, kd, kh, kw), dtype=torch.float32, device=x.device)
    status = load_library().launch_conv3d_filter_grad(
        stream_pointer(x), 1, x.data_ptr(), dy.data_ptr(), output.data_ptr(), n, cin, din, hin, win,
        cout, dout, hout, wout, kd, kh, kw, int(strides[0]), int(strides[1]), int(strides[2]),
        int(pads[0]), int(pads[2]), int(pads[4]), int(dilations[0]), int(dilations[1]), int(dilations[2]), int(groups),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C conv_3d_backprop_filter launch failed with status {status}")
    return output.to(input_values.dtype)


def launch_tensor_program_vm(program: torch.Tensor, init_regs: torch.Tensor) -> torch.Tensor:
    code = program.to(torch.int32).contiguous()
    values = init_regs.float().contiguous()
    output = torch.empty_like(values)
    status = load_library().launch_tensor_program_vm(
        stream_pointer(values), 1, code.data_ptr(), values.data_ptr(), output.data_ptr(),
        code.shape[0], values.shape[0], values.shape[1],
    )
    if status != 0:
        raise RuntimeError(f"Ascend C tensor_program_vm launch failed with status {status}")
    return output.to(init_regs.dtype)


def launch_attention_residual(
    v_stack: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, gamma: torch.Tensor,
    alpha: float, epsilon: float,
) -> torch.Tensor:
    v = v_stack.float().contiguous()
    xv = x.float().contiguous()
    w = weight.float().contiguous()
    g = gamma.float().contiguous()
    output = torch.empty_like(xv)
    status = load_library().launch_attention_residual(
        stream_pointer(v), 1, v.data_ptr(), xv.data_ptr(), w.data_ptr(), g.data_ptr(),
        output.data_ptr(), v.shape[0], v.shape[1], v.shape[2], v.shape[3], float(alpha), float(epsilon),
        bool(v_stack.dtype == torch.bfloat16),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C attention_residual launch failed with status {status}")
    return output.to(x.dtype)


def launch_roi_align(
    input_values: torch.Tensor, boxes: torch.Tensor, output_height: int,
    output_width: int, spatial_scale: float, sampling_ratio: int, aligned: bool,
) -> torch.Tensor:
    values = input_values.float().contiguous()
    roi_boxes = boxes.float().contiguous()
    output = torch.empty((roi_boxes.shape[0], values.shape[1], output_height, output_width), dtype=torch.float32, device=values.device)
    status = load_library().launch_roi_align(
        stream_pointer(values), 1, values.data_ptr(), roi_boxes.data_ptr(), output.data_ptr(),
        values.shape[0], values.shape[1], values.shape[2], values.shape[3], roi_boxes.shape[0],
        int(output_height), int(output_width), float(spatial_scale), int(sampling_ratio), bool(aligned),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C roi_align launch failed with status {status}")
    return output.to(input_values.dtype)


def launch_embedding_hash_table(
    table_keys: torch.Tensor, table_values: torch.Tensor, keys: torch.Tensor,
    bucket_size: int, embedding_dim: int, filter_flag: bool, filter_key: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    tk = table_keys.to(torch.int64).contiguous(); tv = table_values.float().contiguous(); kq = keys.to(torch.int64).contiguous().reshape(-1)
    values = torch.empty((kq.numel(), embedding_dim), dtype=torch.float32, device=keys.device)
    flags = torch.empty(kq.numel(), dtype=torch.int32, device=keys.device)
    status = load_library().launch_embedding_hash(
        stream_pointer(tv), 1, tk.data_ptr(), tv.data_ptr(), kq.data_ptr(), values.data_ptr(), flags.data_ptr(),
        int(bucket_size), int(embedding_dim), kq.numel(), bool(filter_flag), int(filter_key),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C embedding_hash launch failed with status {status}")
    return values.reshape(-1, embedding_dim).to(table_values.dtype), flags.reshape(-1)


def launch_embedding_hash_table_safe(
    table_keys: torch.Tensor, table_values: torch.Tensor, keys: torch.Tensor,
    bucket_size: int, embedding_dim: int, filter_flag: bool, filter_key: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    key_cpu = keys.detach().cpu().to(torch.int64).reshape(-1)
    table_key_cpu = table_keys.detach().cpu().to(torch.int64).reshape(-1)
    slots_cpu = torch.zeros_like(key_cpu, dtype=torch.int32)
    seeds_cpu = ((key_cpu * 2654435761) & 0xFFFFFFFF).to(torch.int64).to(torch.int64)
    states = torch.zeros(key_cpu.numel(), dtype=torch.int32)
    winners = {}
    for i, key in enumerate(key_cpu.tolist()):
        if filter_flag and key == filter_key:
            continue
        slot = key % bucket_size
        slots_cpu[i] = slot
        if table_key_cpu[slot] >= 0:
            states[i] = 3
        else:
            winners[slot] = min(winners.get(slot, i), i)
    for i, key in enumerate(key_cpu.tolist()):
        if states[i] == 0 and not (filter_flag and key == filter_key):
            states[i] = 1 if winners[int(slots_cpu[i])] == i else 2
            seeds_cpu[i] = seeds_cpu[winners[int(slots_cpu[i])]]
    slots = slots_cpu.to(keys.device).contiguous(); seeds = seeds_cpu.to(torch.int32).to(keys.device).contiguous(); query_flags = states.to(keys.device).contiguous()
    values = torch.empty((key_cpu.numel(), embedding_dim), dtype=torch.float32, device=keys.device)
    flags = torch.empty(key_cpu.numel(), dtype=torch.int32, device=keys.device)
    tv = table_values.float().contiguous()
    status = load_library().launch_embedding_hash_safe(
        stream_pointer(tv), 1, tv.data_ptr(), slots.data_ptr(), seeds.data_ptr(), query_flags.data_ptr(),
        values.data_ptr(), flags.data_ptr(), int(bucket_size), int(embedding_dim), key_cpu.numel(),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C embedding_hash_safe launch failed with status {status}")
    return values.reshape(-1, embedding_dim).to(table_values.dtype), flags.reshape(-1)


def launch_mhc_post_grad(
    grad_output: torch.Tensor, x: torch.Tensor, h_res: torch.Tensor,
    h_out: torch.Tensor, h_post: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dy = grad_output.float().contiguous(); xv = x.float().contiguous(); hr = h_res.float().contiguous(); ho = h_out.float().contiguous(); hp = h_post.float().contiguous()
    leading = dy.shape[:-3]; batches = int(torch.tensor(leading).prod().item()) if leading else 1
    sequence, streams, hidden = dy.shape[-3:]
    gx = torch.empty_like(dy); ghr = torch.empty_like(hr); gho = torch.empty_like(ho); ghp = torch.empty_like(hp)
    status = load_library().launch_mhc_post_grad(
        stream_pointer(dy), 1, dy.data_ptr(), xv.data_ptr(), hr.data_ptr(), ho.data_ptr(), hp.data_ptr(),
        gx.data_ptr(), ghr.data_ptr(), gho.data_ptr(), ghp.data_ptr(), batches, sequence, streams, hidden,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C mhc_post_grad launch failed with status {status}")
    return gx.to(grad_output.dtype), ghr.to(h_res.dtype), gho.to(grad_output.dtype), ghp.to(h_res.dtype)


def launch_gqa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float, causal: bool) -> torch.Tensor:
    q = query.float().contiguous(); k = key.float().contiguous(); v = value.float().contiguous(); output = torch.empty_like(q)
    batch, sq, nq, dim = q.shape; sk, nkv = k.shape[1], k.shape[2]
    status = load_library().launch_gqa(
        stream_pointer(q), 1, q.data_ptr(), k.data_ptr(), v.data_ptr(), output.data_ptr(),
        batch, sq, sk, nq, nkv, dim, float(scale), bool(causal),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C gqa launch failed with status {status}")
    return output.to(query.dtype)


def launch_selective_scan(
    u: torch.Tensor, delta: torch.Tensor, amat: torch.Tensor, bmat: torch.Tensor,
    cmat: torch.Tensor, dskip: torch.Tensor, z: torch.Tensor,
) -> torch.Tensor:
    values = [tensor.float().contiguous() for tensor in (u, delta, amat, bmat, cmat, dskip, z)]
    uv, dv, av, bv, cv, ds, zv = values
    output = torch.empty_like(uv)
    status = load_library().launch_selective_scan(
        stream_pointer(uv), 1, uv.data_ptr(), dv.data_ptr(), av.data_ptr(), bv.data_ptr(),
        cv.data_ptr(), ds.data_ptr(), zv.data_ptr(), output.data_ptr(), uv.shape[0], uv.shape[1], uv.shape[2], av.shape[1],
    )
    if status != 0:
        raise RuntimeError(f"Ascend C selective_scan launch failed with status {status}")
    return output.to(u.dtype)


def launch_lstm(
    x: torch.Tensor, weight_ih: torch.Tensor, weight_hh: torch.Tensor,
    bias_ih: torch.Tensor | None, bias_hh: torch.Tensor | None,
    h0: torch.Tensor | None, c0: torch.Tensor | None, batch_first: bool,
    input_size: int, hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    values = x.float().contiguous(); wi = weight_ih.float().contiguous(); wh = weight_hh.float().contiguous()
    bi = torch.empty(0, dtype=torch.float32, device=x.device) if bias_ih is None else bias_ih.float().contiguous()
    bh = torch.empty(0, dtype=torch.float32, device=x.device) if bias_hh is None else bias_hh.float().contiguous()
    hs = x.shape[1] if batch_first else x.shape[0]; batch = x.shape[0] if batch_first else x.shape[1]
    h0v = torch.empty(0, dtype=torch.float32, device=x.device) if h0 is None else h0.float().contiguous().reshape(-1)
    c0v = torch.empty(0, dtype=torch.float32, device=x.device) if c0 is None else c0.float().contiguous().reshape(-1)
    output = torch.empty((*x.shape[:-1], hidden_size), dtype=torch.float32, device=x.device)
    hn = torch.empty((1, batch, hidden_size), dtype=torch.float32, device=x.device)
    cn = torch.empty_like(hn)
    status = load_library().launch_lstm(
        stream_pointer(values), 1, values.data_ptr(), wi.data_ptr(), wh.data_ptr(), bi.data_ptr(), bh.data_ptr(),
        0 if h0 is None else h0v.data_ptr(), 0 if c0 is None else c0v.data_ptr(), output.data_ptr(), hn.data_ptr(), cn.data_ptr(), hs, batch, input_size, hidden_size,
        bool(batch_first), bias_ih is not None and bias_hh is not None,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C lstm launch failed with status {status}")
    return output.to(x.dtype), hn.to(x.dtype), cn.to(x.dtype)


def launch_grouped_matmul_swiglu_quant(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
    x_scale: torch.Tensor, group_list,
) -> tuple[torch.Tensor, torch.Tensor]:
    xv = x.to(torch.int8).contiguous(); wv = weight.to(torch.int8).contiguous(); ws = weight_scale.float().contiguous(); xs = x_scale.float().contiguous(); ends = torch.as_tensor(group_list, dtype=torch.int32, device=x.device).contiguous()
    rows, k = xv.shape; experts, _, n = wv.shape
    output = torch.empty((rows, n // 2), dtype=torch.int8, device=x.device); scales = torch.empty(rows, dtype=torch.float32, device=x.device)
    status = load_library().launch_grouped_swiglu_quant(
        stream_pointer(xv), 1, xv.data_ptr(), wv.data_ptr(), ws.data_ptr(), xs.data_ptr(), ends.data_ptr(), output.data_ptr(), scales.data_ptr(), rows, k, experts, n,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C grouped_matmul_swiglu_quant launch failed with status {status}")
    return output, scales


def launch_fft_conv(input_values: torch.Tensor, filter_values: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    x = input_values.float().contiguous(); k = filter_values.float().contiguous(); b = bias.float().contiguous(); output = torch.empty_like(x)
    status = load_library().launch_fft_conv(stream_pointer(x), 1, x.data_ptr(), k.data_ptr(), b.data_ptr(), output.data_ptr(), x.shape[0], x.shape[1], x.shape[2])
    if status != 0:
        raise RuntimeError(f"Ascend C fft_conv launch failed with status {status}")
    return output.to(input_values.dtype)


def launch_kimi_delta(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
    beta: torch.Tensor, initial_state: torch.Tensor, use_qk_l2norm: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    qv = q.float().contiguous(); kv = k.float().contiguous(); vv = v.float().contiguous()
    gv = g.float().contiguous(); bv = beta.float().contiguous(); sv = initial_state.float().contiguous()
    batch, length, heads, dk = qv.shape; dv = vv.shape[-1]
    output = torch.empty((batch, length, heads, dv), dtype=torch.float32, device=q.device)
    final_state = torch.empty_like(sv)
    status = load_library().launch_kimi_delta(
        stream_pointer(qv), 1, qv.data_ptr(), kv.data_ptr(), vv.data_ptr(),
        gv.data_ptr(), bv.data_ptr(), sv.data_ptr(), output.data_ptr(),
        final_state.data_ptr(), batch, length, heads, dk, dv,
        bool(use_qk_l2norm), float(scale),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C kimi_delta launch failed with status {status}")
    return output.to(q.dtype), final_state


def launch_fused_causal_conv(
    x: torch.Tensor, weight: torch.Tensor, conv_states: torch.Tensor,
    slot: int, num_computed: int, residual: bool, activation: str | None,
    conv_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    xv = x.float().contiguous(); wv = weight.float().contiguous(); state = conv_states.float().contiguous()
    tokens, dim = xv.shape; width = wv.shape[0]; history = width - 1
    updated = state.clone(); output = torch.empty_like(xv)
    silu = activation is not None and activation.lower() in ("silu", "swish")
    status = load_library().launch_fused_causal_conv(
        stream_pointer(xv), 1, xv.data_ptr(), wv.data_ptr(), state.data_ptr(),
        output.data_ptr(), updated[slot].data_ptr(), tokens, dim,
        state.shape[0], width, int(slot), int(num_computed), bool(residual),
        bool(silu), int(conv_mode),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C fused_causal_conv launch failed with status {status}")
    return output.to(x.dtype), updated.to(conv_states.dtype)


def launch_sparse_attention(query, key, value, indices, scale, causal, layout):
    if layout == "BSND":
        q = query.permute(0, 2, 1, 3); k = key.permute(0, 2, 1, 3); v = value.permute(0, 2, 1, 3); ids = indices.permute(0, 2, 1, 3)
    else:
        q, k, v, ids = query, key, value, indices
    qv = q.float().contiguous(); kv = k.float().contiguous(); vv = v.float().contiguous(); iv = ids.to(torch.int32).contiguous()
    batch, nq, sq, dk = qv.shape; nkv, sk, dv = kv.shape[1], kv.shape[2], vv.shape[-1]; topk = iv.shape[-1]
    out = torch.empty((batch, nq, sq, dv), dtype=torch.float32, device=query.device)
    status = load_library().launch_sparse_attention(stream_pointer(qv), 1, qv.data_ptr(), kv.data_ptr(), vv.data_ptr(), iv.data_ptr(), out.data_ptr(), batch, nq, nkv, sq, sk, dk, dv, topk, float(scale), bool(causal))
    if status != 0: raise RuntimeError(f"Ascend C sparse_attention launch failed with status {status}")
    out = out.to(query.dtype)
    return out.permute(0, 2, 1, 3).contiguous() if layout == "BSND" else out.contiguous()


def launch_compressed_sparse(query, compressed, window, indices, sink, query_start, scale):
    qv = query.float().contiguous(); cv = compressed.float().contiguous(); wv = window.float().contiguous(); iv = indices.to(torch.int32).contiguous(); sv = sink.float().contiguous()
    batch, seq, heads, dim = qv.shape; comp_count = cv.shape[1]; topk = iv.shape[-1]
    out = torch.empty_like(qv)
    status = load_library().launch_compressed_sparse(stream_pointer(qv), 1, qv.data_ptr(), cv.data_ptr(), wv.data_ptr(), iv.data_ptr(), sv.data_ptr(), out.data_ptr(), batch, seq, heads, dim, comp_count, topk, int(query_start), float(scale))
    if status != 0: raise RuntimeError(f"Ascend C compressed_sparse launch failed with status {status}")
    return out.to(query.dtype)


def launch_engram(keys, hidden, value, norm1, norm2, conv_norm, conv_weight, state, attrs):
    kv = keys.float().contiguous(); hv = hidden.float().contiguous(); vv = value.float().contiguous()
    n1 = norm1.float().contiguous(); n2 = norm2.float().contiguous(); cn = conv_norm.float().contiguous(); cw = conv_weight.float().contiguous()
    batch, length, hc, dim = kv.shape; kernel = int(attrs.get("kernel_size", cw.shape[-1])); dilation = int(attrs.get("dilation", 1)); history = (kernel - 1) * dilation
    if state is None: sv = torch.zeros((batch, hc * dim, history), dtype=torch.float32, device=keys.device)
    else: sv = state.float().contiguous()
    updated = torch.empty_like(sv); output = torch.empty_like(kv)
    status = load_library().launch_engram(stream_pointer(kv), 1, kv.data_ptr(), hv.data_ptr(), vv.data_ptr(), n1.data_ptr(), n2.data_ptr(), cn.data_ptr(), cw.data_ptr(), sv.data_ptr(), output.data_ptr(), updated.data_ptr(), batch, length, hc, dim, kernel, dilation, float(attrs.get("norm_eps", 1e-5)))
    if status != 0: raise RuntimeError(f"Ascend C engram launch failed with status {status}")
    return output.to(keys.dtype), updated.to(keys.dtype)


def launch_dynamic_mx(input_values, axis, round_mode, dst_type, blocksize):
    if input_values.ndim < 1:
        raise ValueError("Ascend C dynamic_mx_quant expects a non-scalar tensor")
    if blocksize <= 0 or blocksize % 32 != 0 or blocksize > 1024:
        raise ValueError("Ascend C dynamic_mx_quant blocksize must be a multiple of 32 <= 1024")
    if dst_type not in (35, 36, 40, 41):
        raise ValueError(f"Ascend C dynamic_mx_quant does not support dst_type={dst_type}")
    if round_mode not in ("rint", "floor", "round"):
        raise ValueError(f"Ascend C dynamic_mx_quant does not support round_mode={round_mode}")
    if dst_type in (35, 36) and round_mode != "rint":
        raise ValueError("Ascend C dynamic_mx_quant FP8 requires round_mode='rint'")
    if dst_type in (40, 41) and input_values.shape[-1] % 2:
        raise ValueError("Ascend C dynamic_mx_quant FP4 output requires an even last dimension")
    values = input_values.float().contiguous(); width = values.shape[-1]
    if width <= 0:
        raise ValueError("Ascend C dynamic_mx_quant expects a non-empty quantization dimension")
    rows = values.numel() // width
    nblocks = (width + blocksize - 1) // blocksize
    quantized = torch.empty_like(values); scales = torch.empty((*values.shape[:-1], nblocks), dtype=torch.float32, device=values.device)
    mode = {"rint": 0, "even": 0, "floor": 1, "round": 2, "nearest": 2}.get(round_mode, 0)
    status = load_library().launch_dynamic_mx(stream_pointer(values), 1, values.data_ptr(), quantized.data_ptr(), scales.data_ptr(), rows, width, int(blocksize), int(dst_type), mode)
    if status != 0: raise RuntimeError(f"Ascend C dynamic_mx launch failed with status {status}")
    if dst_type in (40, 41):
        table = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0) if dst_type == 40 else (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75), dtype=torch.float32, device=values.device)
        code = torch.argmin((quantized.abs().unsqueeze(-1) - table).abs(), dim=-1).to(torch.uint8)
        code = code + torch.where(torch.signbit(quantized), torch.tensor(8, dtype=torch.uint8, device=values.device), torch.tensor(0, dtype=torch.uint8, device=values.device))
        packed = (code[..., 0::2] | (code[..., 1::2] << 4)).contiguous()
        output = packed
    else:
        output = quantized.to(torch.float8_e5m2 if dst_type == 35 else torch.float8_e4m3fn)
    return output, scales.to(torch.float8_e8m0fnu)


def launch_mla(q_nope, q_rope, k_nope, k_rope, value, scale, causal, layout):
    if layout == "BNSD":
        q_nope, q_rope, k_nope, k_rope, value = [x.permute(0, 2, 1, 3) for x in (q_nope, q_rope, k_nope, k_rope, value)]
    q = torch.cat((q_nope, q_rope), dim=-1).float().contiguous(); k = torch.cat((k_nope, k_rope), dim=-1).float().contiguous(); v = value.float().contiguous()
    batch, sq, nq, dquery = q.shape; sk, nkv, dvalue = k.shape[1], k.shape[2], v.shape[-1]; out = torch.empty((batch, sq, nq, dvalue), dtype=torch.float32, device=q.device)
    query_count = int(batch * sq * nq)
    grid = min(32, max(1, query_count))
    status = load_library().launch_mla(stream_pointer(q), grid, q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), batch, sq, sk, nq, nkv, dquery, dvalue, float(scale), bool(causal))
    if status != 0: raise RuntimeError(f"Ascend C mla launch failed with status {status}")
    out = out.to(q_nope.dtype)
    return out.permute(0, 2, 1, 3).contiguous() if layout == "BNSD" else out.contiguous()


def launch_flash_grad(query, key, value, dy, scale, causal, layout):
    if layout == "TND":
        q = query.unsqueeze(0); k = key.unsqueeze(0); v = value.unsqueeze(0); gy = dy.unsqueeze(0)
    elif layout == "BSND":
        q, k, v, gy = query, key, value, dy
    else:
        raise ValueError("native flash_grad supports TND and BSND layouts")
    qv = q.float().contiguous(); kv = k.float().contiguous(); vv = v.float().contiguous(); gyv = gy.float().contiguous()
    batch, sq, heads, dim = qv.shape; sk, value_dim = kv.shape[1], vv.shape[-1]
    gq = torch.empty_like(qv); gk = torch.empty_like(kv); gv = torch.empty_like(vv)
    status = load_library().launch_flash_grad(stream_pointer(qv), 1, qv.data_ptr(), kv.data_ptr(), vv.data_ptr(), gyv.data_ptr(), gq.data_ptr(), gk.data_ptr(), gv.data_ptr(), batch, sq, sk, heads, dim, value_dim, float(scale), bool(causal))
    if status != 0: raise RuntimeError(f"Ascend C flash_grad launch failed with status {status}")
    if layout == "TND":
        return gq.squeeze(0).to(query.dtype), gk.squeeze(0).to(key.dtype), gv.squeeze(0).to(value.dtype)
    return gq.to(query.dtype), gk.to(key.dtype), gv.to(value.dtype)


def launch_mla_prolog(token_x, w_dq, w_uq_qr, w_uk, w_dkv_kr, gamma_cq, gamma_ckv, rope_sin, rope_cos, n_heads, eps_cq, eps_ckv):
    tensors = [t.float().contiguous() for t in (token_x, w_dq, w_uq_qr, w_uk, w_dkv_kr, gamma_cq, gamma_ckv, rope_sin, rope_cos)]
    x, wdq, wuq, wuk, wdkv, gcq, gckv, rs, rc = tensors
    batch, seq, he = x.shape; hcq = wdq.shape[-1]; d = wuk.shape[1]; hckv = wuk.shape[2]; dr = rs.shape[-1]
    query = torch.empty((batch, seq, n_heads, hckv), dtype=torch.float32, device=x.device); query_rope = torch.empty((batch, seq, n_heads, dr), dtype=torch.float32, device=x.device); ckv = torch.empty((batch, seq, hckv), dtype=torch.float32, device=x.device); k_rope = torch.empty((batch, seq, dr), dtype=torch.float32, device=x.device)
    status = load_library().launch_mla_prolog(stream_pointer(x), 1, x.data_ptr(), wdq.data_ptr(), wuq.data_ptr(), wuk.data_ptr(), wdkv.data_ptr(), gcq.data_ptr(), gckv.data_ptr(), rs.data_ptr(), rc.data_ptr(), query.data_ptr(), query_rope.data_ptr(), ckv.data_ptr(), k_rope.data_ptr(), batch, seq, he, hcq, int(n_heads), d, hckv, dr, float(eps_cq), float(eps_ckv))
    if status != 0: raise RuntimeError(f"Ascend C mla_prolog launch failed with status {status}")
    return query.to(token_x.dtype), query_rope.to(token_x.dtype), ckv.to(token_x.dtype), k_rope.to(token_x.dtype)


def launch_lact(q, k, v, w1, w2, w3, lr, chunk, use_muon, update_first):
    tensors = [t.float().contiguous() for t in (q, k, v, w1, w2, w3, lr)]
    qv, kv, vv, w1v, w2v, w3v, lrv = tensors
    batch, length, heads, dim = qv.shape; dh = w1v.shape[2]; y = torch.empty_like(qv)
    g1 = torch.empty_like(w1v); g2 = torch.empty_like(w2v); g3 = torch.empty_like(w3v)
    status = load_library().launch_lact(stream_pointer(qv), 1, qv.data_ptr(), kv.data_ptr(), vv.data_ptr(), w1v.data_ptr(), w2v.data_ptr(), w3v.data_ptr(), lrv.data_ptr(), y.data_ptr(), g1.data_ptr(), g2.data_ptr(), g3.data_ptr(), batch, length, heads, dim, dh, int(chunk), bool(update_first))
    if status != 0: raise RuntimeError(f"Ascend C lact launch failed with status {status}")
    return y.to(q.dtype), w1v.to(q.dtype), w2v.to(q.dtype), w3v.to(q.dtype)


def launch_sparse_lightning(query, key, query_index, key_index, weights, topk_index, scale, sparse_mode):
    tensors = [t.float().contiguous() for t in (query, key, query_index, key_index, weights)]
    qv, kv, qiv, kiv, wv = tensors
    idx = topk_index.to(torch.int32).contiguous()
    q_len, q_heads, q_dim = qv.shape
    k_len, kv_heads = kv.shape[:2]
    index_heads, index_dim = qiv.shape[1:]
    topk = idx.shape[-1]
    dqi = torch.empty_like(qiv); dki = torch.empty_like(kiv); dw = torch.empty_like(wv)
    loss = torch.empty((1,), dtype=torch.float32, device=query.device)
    status = load_library().launch_sparse_lightning(
        stream_pointer(qv), 1, qv.data_ptr(), kv.data_ptr(), qiv.data_ptr(),
        kiv.data_ptr(), wv.data_ptr(), idx.data_ptr(), dqi.data_ptr(),
        dki.data_ptr(), dw.data_ptr(), loss.data_ptr(), q_len, k_len,
        q_heads, kv_heads, index_heads, q_dim, index_dim, topk, float(scale),
        int(sparse_mode))
    if status != 0:
        raise RuntimeError(f"Ascend C sparse_lightning launch failed with status {status}")
    return dqi.to(query_index.dtype), dki.to(key_index.dtype), dw.to(weights.dtype), loss


def launch_gather_dim0(input_values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Launch the scalar Ascend C gather kernel for a packed dim-0 layout."""
    if input_values.ndim not in (1, 2) or indices.ndim != input_values.ndim:
        raise ValueError("Ascend C gather dim-0 expects matching 1D or 2D tensors")
    if input_values.ndim == 1:
        rows, columns = input_values.shape[0], 1
        output_rows = indices.shape[0]
        values = input_values.reshape(rows, columns)
        index_values = indices.reshape(output_rows, columns)
    else:
        rows, columns = input_values.shape
        output_rows = indices.shape[0]
        if indices.shape[1] != columns:
            raise ValueError("Ascend C gather dim-0 requires matching non-index dimensions")
        values = input_values
        index_values = indices
    index_bounds = indices.to(torch.int64)
    if torch.any(index_bounds < 0) or torch.any(index_bounds >= rows):
        raise ValueError("Ascend C gather indices are out of range for dim 0")
    if output_rows == 0:
        return torch.empty_like(indices, dtype=input_values.dtype)
    index_values = index_values.to(torch.int32).contiguous()
    output_values = torch.empty((output_rows, columns), dtype=input_values.dtype, device=input_values.device)
    # Keep the scalar GM path on one block.  The CANN runtime's block-count
    # metadata can differ from the requested grid for this launch form, while
    # a single block gives deterministic coverage of every output element.
    grid = 1
    stream = stream_pointer(input_values)
    if input_values.dtype == torch.int32:
        status = load_library().launch_gather_i32_dim0(
            stream, grid, values.data_ptr(), index_values.data_ptr(),
            output_values.data_ptr(), output_rows, columns,
        )
    elif input_values.dtype in (torch.float16, torch.bfloat16, torch.float32):
        values = values.float().contiguous()
        output_values = torch.empty_like(values.new_empty((output_rows, columns)))
        status = load_library().launch_gather_f32_dim0(
            stream, grid, values.data_ptr(), index_values.data_ptr(),
            output_values.data_ptr(), output_rows, columns,
        )
    else:
        raise TypeError("Ascend C gather supports float16, bfloat16, float32, and int32")
    if status != 0:
        raise RuntimeError(f"Ascend C gather launch failed with status {status}")
    return output_values.to(input_values.dtype).reshape(indices.shape)


def launch_strided_slice_1d(
    input_values: torch.Tensor, begin: int, end: int, stride: int
) -> torch.Tensor:
    """Launch the scalar Ascend C positive-stride 1D slice kernel."""
    if input_values.ndim != 1 or stride <= 0:
        raise ValueError("Ascend C strided_slice expects a 1D positive stride")
    start, stop, step = slice(begin, end, stride).indices(input_values.shape[0])
    output_count = len(range(start, stop, step))
    output_values = torch.empty(output_count, dtype=input_values.dtype, device=input_values.device)
    if output_count == 0:
        return output_values
    grid = 1
    stream = stream_pointer(input_values)
    if input_values.dtype == torch.int32:
        status = load_library().launch_strided_slice_i32(
            stream, grid, input_values.data_ptr(), output_values.data_ptr(),
            output_count, start, step,
        )
    elif input_values.dtype in (torch.float16, torch.bfloat16, torch.float32):
        values = input_values.float().contiguous()
        output_float = torch.empty(output_count, dtype=torch.float32, device=input_values.device)
        status = load_library().launch_strided_slice_f32(
            stream, grid, values.data_ptr(), output_float.data_ptr(),
            output_count, start, step,
        )
        output_values = output_float.to(input_values.dtype)
    else:
        raise TypeError("Ascend C strided_slice supports float16, bfloat16, float32, and int32")
    if status != 0:
        raise RuntimeError(f"Ascend C strided_slice launch failed with status {status}")
    return output_values


def launch_scatter_1d(
    data: torch.Tensor, indices: torch.Tensor, updates: torch.Tensor
) -> torch.Tensor:
    """Launch the scalar Ascend C update-only scatter kernel for 1D tensors."""
    if data.ndim != 1 or indices.ndim != 1 or updates.ndim != 1:
        raise ValueError("Ascend C scatter expects 1D data, indices, and updates")
    if indices.numel() != updates.numel():
        raise ValueError("Ascend C scatter indices and updates must have equal lengths")
    index_bounds = indices.to(torch.int64)
    if torch.any(index_bounds < 0) or torch.any(index_bounds >= data.numel()):
        raise ValueError("Ascend C scatter indices are out of range")
    index_values = indices.to(torch.int32).contiguous()
    data_count = data.numel()
    update_count = indices.numel()
    output_values = torch.empty_like(data)
    if data_count == 0:
        return output_values
    grid = 1
    stream = stream_pointer(data)
    if data.dtype == torch.int32:
        status = load_library().launch_scatter_i32_dim0(
            stream, grid, data.data_ptr(), index_values.data_ptr(), updates.data_ptr(),
            output_values.data_ptr(), data_count, update_count,
        )
    elif data.dtype in (torch.float16, torch.bfloat16, torch.float32):
        data_values = data.float().contiguous()
        update_values = updates.float().contiguous()
        output_float = torch.empty_like(data_values)
        status = load_library().launch_scatter_f32_dim0(
            stream, grid, data_values.data_ptr(), index_values.data_ptr(),
            update_values.data_ptr(), output_float.data_ptr(), data_count, update_count,
        )
        output_values = output_float.to(data.dtype)
    else:
        raise TypeError("Ascend C scatter supports float16, bfloat16, float32, and int32")
    if status != 0:
        raise RuntimeError(f"Ascend C scatter launch failed with status {status}")
    return output_values


def launch_unsorted_segment_sum(
    data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int
) -> torch.Tensor:
    """Launch the deterministic Ascend C segment accumulation kernel."""
    if data.ndim not in (1, 2) or segment_ids.ndim != 1 or segment_ids.shape[0] != data.shape[0]:
        raise ValueError("Ascend C unsorted_segment_sum expects data [rows, ...] and 1D ids")
    if num_segments < 0:
        raise ValueError("Ascend C unsorted_segment_sum requires non-negative num_segments")
    segment_bounds = segment_ids.to(torch.int64)
    if torch.any(segment_bounds < 0) or torch.any(segment_bounds >= num_segments):
        raise ValueError("Ascend C unsorted_segment_sum segment id is out of range")
    output_shape = (num_segments,) if data.ndim == 1 else (num_segments, data.shape[1])
    rows = data.shape[0]
    if rows == 0:
        return torch.zeros(output_shape, dtype=data.dtype, device=data.device)
    inner = data.numel() // rows
    output_values = torch.empty(output_shape, dtype=data.dtype, device=data.device)
    ids = segment_ids.to(torch.int32).contiguous()
    stream = stream_pointer(data)
    if data.dtype == torch.int32:
        status = load_library().launch_unsorted_segment_sum_i32(
            stream, 1, data.data_ptr(), ids.data_ptr(), output_values.data_ptr(),
            rows, inner, num_segments,
        )
    elif data.dtype in (torch.float16, torch.bfloat16, torch.float32):
        values = data.float().contiguous()
        output_float = torch.empty((num_segments, inner), dtype=torch.float32, device=data.device)
        status = load_library().launch_unsorted_segment_sum_f32(
            stream, 1, values.data_ptr(), ids.data_ptr(), output_float.data_ptr(),
            rows, inner, num_segments,
        )
        output_values = output_float.to(data.dtype).reshape(output_shape)
    else:
        raise TypeError("Ascend C unsorted_segment_sum supports float16, bfloat16, float32, and int32")
    if status != 0:
        raise RuntimeError(f"Ascend C unsorted_segment_sum launch failed with status {status}")
    return output_values


def launch_topk_1d(
    input_values: torch.Tensor, k: int, largest: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the Ascend C sorted top-k kernel for one FP32-converted row."""
    if input_values.ndim != 1 or k <= 0 or k > input_values.numel() or k > 128:
        raise ValueError("Ascend C top_k 1D path requires 0 < k <= min(count, 128)")
    values = input_values.float().contiguous()
    output_float = torch.empty(k, dtype=torch.float32, device=input_values.device)
    output_indices = torch.empty(k, dtype=torch.int64, device=input_values.device)
    status = load_library().launch_topk_f32_1d(
        stream_pointer(values), 1, values.data_ptr(), output_float.data_ptr(),
        output_indices.data_ptr(), values.numel(), k, bool(largest),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C top_k launch failed with status {status}")
    return output_float.to(input_values.dtype), output_indices


def launch_kv_cache_append(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the scalar Ascend C paged KV-cache append kernel."""
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("Ascend C KV cache expects matching 4D caches")
    if new_k.ndim != 3 or new_v.shape != new_k.shape or new_k.shape[1:] != k_cache.shape[2:]:
        raise ValueError("Ascend C KV cache token shape is incompatible with the cache")
    if slot_mapping.ndim != 1 or slot_mapping.shape[0] != new_k.shape[0]:
        raise ValueError("Ascend C KV cache slot mapping must be [T]")
    cache_count = k_cache.numel()
    token_count = new_k.shape[0]
    if token_count == 0:
        return k_cache.clone(), v_cache.clone()
    total_slots = k_cache.shape[0] * k_cache.shape[1]
    slot_values = slot_mapping.to(torch.int64)
    if torch.any(slot_values < 0) or torch.any(slot_values >= total_slots):
        raise ValueError("Ascend C KV cache slot mapping contains an out-of-range slot")
    if not all(torch.isfinite(tensor).all() for tensor in (k_cache, v_cache, new_k, new_v)):
        raise ValueError("Ascend C KV cache inputs must contain finite values")
    token_size = new_k.numel() // token_count
    k_values = k_cache.float().contiguous()
    v_values = v_cache.float().contiguous()
    new_k_values = new_k.float().contiguous()
    new_v_values = new_v.float().contiguous()
    slots = slot_values.to(torch.int32).contiguous()
    k_output = torch.empty_like(k_values)
    v_output = torch.empty_like(v_values)
    status = load_library().launch_kv_cache_append_f32(
        stream_pointer(k_values), 1, k_values.data_ptr(), v_values.data_ptr(),
        new_k_values.data_ptr(), new_v_values.data_ptr(), slots.data_ptr(),
        k_output.data_ptr(), v_output.data_ptr(), cache_count, token_count, token_size,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C KV cache append launch failed with status {status}")
    return k_output.to(k_cache.dtype), v_output.to(v_cache.dtype)


def launch_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    layout: int,
    interleaved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the scalar Ascend C RoPE kernel for a 2D rotary table."""
    if query.ndim != 4 or key.shape != query.shape or query.shape[-1] % 2:
        raise ValueError("Ascend C RoPE expects matching 4D tensors with even head dimension")
    if cosine.ndim != 2 or sine.shape != cosine.shape or cosine.shape[1] != query.shape[-1] // 2:
        raise ValueError("Ascend C RoPE expects [sequence, head_dim / 2] tables")
    if layout == 0:
        batch, sequence, heads, dimension = query.shape
    else:
        batch, heads, sequence, dimension = query.shape
    if cosine.shape[0] != sequence:
        raise ValueError("Ascend C RoPE table sequence length does not match the input")
    query_values = query.float().contiguous()
    key_values = key.float().contiguous()
    cosine_values = cosine.float().contiguous()
    sine_values = sine.float().contiguous()
    query_output = torch.empty_like(query_values)
    key_output = torch.empty_like(key_values)
    status = load_library().launch_rope_f32(
        stream_pointer(query_values), 1, query_values.data_ptr(), key_values.data_ptr(),
        cosine_values.data_ptr(), sine_values.data_ptr(), query_output.data_ptr(),
        key_output.data_ptr(), batch, sequence, heads, dimension, layout, bool(interleaved),
    )
    if status != 0:
        raise RuntimeError(f"Ascend C RoPE launch failed with status {status}")
    return query_output.to(query.dtype), key_output.to(key.dtype)


def launch_cummin(input_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the Ascend C row-wise cumulative minimum kernel."""
    if input_values.ndim < 1:
        raise ValueError("Ascend C cummin expects a non-scalar tensor")
    width = input_values.shape[-1]
    if width <= 0:
        raise ValueError("Ascend C cummin expects a non-empty reduction dimension")
    rows = input_values.numel() // width
    values = input_values.contiguous()
    output_values = torch.empty_like(values)
    output_indices = torch.empty(values.shape, dtype=torch.int64, device=values.device)
    stream = stream_pointer(values)
    if values.dtype == torch.int32:
        status = load_library().launch_cummin_i32(
            stream, 1, values.data_ptr(), output_values.data_ptr(), output_indices.data_ptr(), rows, width,
        )
    elif values.dtype in (torch.float16, torch.bfloat16, torch.float32):
        values = values.float().contiguous()
        output_float = torch.empty_like(values)
        status = load_library().launch_cummin_f32(
            stream, 1, values.data_ptr(), output_float.data_ptr(), output_indices.data_ptr(), rows, width,
        )
        output_values = output_float.to(input_values.dtype)
    else:
        raise TypeError("Ascend C cummin supports float16, bfloat16, float32, and int32")
    if status != 0:
        raise RuntimeError(f"Ascend C cummin launch failed with status {status}")
    return output_values, output_indices


def launch_dynamic_quant(input_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    values = input_values.float().contiguous()
    width = values.shape[-1]
    if width <= 0:
        raise ValueError("dynamic_quant input width must be positive")
    rows = values.numel() // width
    output = torch.empty(values.shape, dtype=torch.int8, device=values.device)
    scales = torch.empty(rows, dtype=torch.float32, device=values.device)
    status = load_library().launch_dynamic_quant_f32(stream_pointer(values), 1, values.data_ptr(), output.data_ptr(), scales.data_ptr(), rows, width)
    if status != 0: raise RuntimeError(f"Ascend C dynamic quant launch failed with status {status}")
    return output, scales.reshape(input_values.shape[:-1])


def launch_rms_norm(input_values: torch.Tensor, gamma: torch.Tensor,
                    epsilon: float = 1e-6) -> torch.Tensor:
    """Launch the row-wise Ascend C RMS normalization kernel."""
    if input_values.ndim < 1 or gamma.ndim != 1:
        raise ValueError("Ascend C rms_norm expects x (..., D) and gamma (D,)")
    if input_values.shape[-1] != gamma.shape[0]:
        raise ValueError("rms_norm gamma width must match the input last dimension")
    if input_values.shape[-1] <= 0:
        raise ValueError("rms_norm input width must be positive")
    values = input_values.float().contiguous()
    weights = gamma.float().contiguous()
    width = values.shape[-1]
    # The vector kernel uses complete eight-lane DMA blocks.  Zero-padded
    # input lanes contribute nothing to the RMS sum, while unit gamma lanes
    # preserve the output shape after the padded tail is removed.
    padded_width = width
    if width <= VECTOR_WIDTH:
        padded_width = (width + FLOAT_LANES - 1) // FLOAT_LANES * FLOAT_LANES
        if padded_width != width:
            values = functional.pad(values, (0, padded_width - width))
            weights = functional.pad(weights, (0, padded_width - width), value=1.0)
    output = torch.empty_like(values)
    rows = values.numel() // padded_width
    grid = 1
    status = load_library().launch_rms_norm(
        stream_pointer(values), grid, values.data_ptr(), weights.data_ptr(),
        output.data_ptr(), rows, padded_width, float(epsilon), 1.0 / width,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C rms_norm launch failed with status {status}")
    return output[..., :width].to(input_values.dtype)


def launch_aggregate_hidden(input_values: torch.Tensor, weight: torch.Tensor,
                            mask: torch.Tensor | None = None) -> torch.Tensor:
    if input_values.ndim != 3 or weight.ndim != 2 or weight.shape[0] != 3:
        raise ValueError("aggregate_hidden expects input (S,B,H) and weight (3,H)")
    sequence, batch, hidden = input_values.shape
    if weight.shape[1] != hidden:
        raise ValueError("aggregate_hidden weight width must match hidden size")
    values = input_values.float().contiguous()
    weights = weight.float().contiguous()
    mask_values = None if mask is None else mask.to(torch.uint8).contiguous()
    output = torch.empty_like(values)
    status = load_library().launch_aggregate_hidden(
        stream_pointer(values), 1, values.data_ptr(), weights.data_ptr(),
        0 if mask_values is None else mask_values.data_ptr(), output.data_ptr(),
        sequence, batch, hidden,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C aggregate_hidden launch failed with status {status}")
    return output.to(input_values.dtype)


def launch_aggregate_hidden_grad(grad_output: torch.Tensor, input_values: torch.Tensor,
                                 weight: torch.Tensor, mask: torch.Tensor | None = None):
    values = grad_output.float().contiguous()
    source = input_values.float().contiguous()
    weights = weight.float().contiguous()
    sequence, batch, hidden = values.shape
    mask_values = None if mask is None else mask.to(torch.uint8).contiguous()
    grad_input = torch.empty_like(values)
    grad_weight = torch.empty_like(weights)
    status = load_library().launch_aggregate_hidden_grad(
        stream_pointer(values), 1, values.data_ptr(), source.data_ptr(),
        weights.data_ptr(), 0 if mask_values is None else mask_values.data_ptr(),
        grad_input.data_ptr(), grad_weight.data_ptr(), sequence, batch, hidden,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C aggregate_hidden_grad launch failed with status {status}")
    return grad_input.to(grad_output.dtype), grad_weight.to(weight.dtype)


def launch_scatter_block_update(input_values: torch.Tensor, indices: torch.Tensor,
                                updates: torch.Tensor) -> torch.Tensor:
    if input_values.ndim != 3 or indices.ndim != 2 or indices.shape[1] != 2:
        raise ValueError("scatter_block_update expects input (R,C,D) and indices (T,2)")
    if updates.ndim != 2 or updates.shape[0] != indices.shape[0] or updates.shape[1] != input_values.shape[-1]:
        raise ValueError("scatter_block_update update shape mismatch")
    values = input_values.float().contiguous()
    idx = indices.to(torch.int32).contiguous()
    upd = updates.float().contiguous()
    output = torch.empty_like(values)
    rows, cols, depth = values.shape
    status = load_library().launch_scatter_block_update(
        stream_pointer(values), 1, values.data_ptr(), idx.data_ptr(), upd.data_ptr(),
        output.data_ptr(), indices.shape[0], rows, cols, depth,
    )
    if status != 0:
        raise RuntimeError(f"Ascend C scatter_block_update launch failed with status {status}")
    return output.to(input_values.dtype)


def launch_dilation_2d(input_values: torch.Tensor, filter_values: torch.Tensor,
                       strides: list[int], rates: list[int]) -> torch.Tensor:
    if input_values.ndim != 4 or filter_values.ndim != 3:
        raise ValueError("dilation_2d expects NHWC input and HWC filter")
    batch, in_h, in_w, channels = input_values.shape
    filter_h, filter_w, filter_channels = filter_values.shape
    if filter_channels != channels or strides[0] != 1 or strides[3] != 1 or rates[0] != 1 or rates[3] != 1:
        raise ValueError("dilation_2d shape or stride/rate contract mismatch")
    stride_h, stride_w = strides[1], strides[2]
    rate_h, rate_w = rates[1], rates[2]
    effective_h = (filter_h - 1) * rate_h + 1
    effective_w = (filter_w - 1) * rate_w + 1
    out_h = (in_h - effective_h + stride_h) // stride_h
    out_w = (in_w - effective_w + stride_w) // stride_w
    values = input_values.float().contiguous()
    filt = filter_values.float().contiguous()
    output = torch.empty((batch, out_h, out_w, channels), dtype=torch.float32, device=input_values.device)
    status = load_library().launch_dilation_2d(
        stream_pointer(values), 1, values.data_ptr(), filt.data_ptr(), output.data_ptr(),
        batch, in_h, in_w, channels, filter_h, filter_w, stride_h, stride_w,
        rate_h, rate_w, out_h, out_w,
    )
    if status != 0: raise RuntimeError(f"Ascend C dilation_2d launch failed with status {status}")
    return output.to(input_values.dtype)


def launch_categorical_embedding_bag(indices: torch.Tensor, table: torch.Tensor,
                                     bias: torch.Tensor | None, mean_pool: bool,
                                     padding_idx: int) -> torch.Tensor:
    if indices.ndim != 3 or indices.dtype not in (torch.int32, torch.int64) or table.ndim != 2 or table.dtype != torch.float32:
        raise ValueError("native categorical_embedding_bag expects int indices and FP32 table")
    batch, features, bag = indices.shape
    vocab, dim = table.shape
    ids = indices.to(torch.int32).contiguous(); emb = table.contiguous()
    bias_values = None if bias is None else bias.float().contiguous()
    output = torch.empty((batch, features, dim), dtype=torch.float32, device=table.device)
    status = load_library().launch_categorical_embedding_bag(
        stream_pointer(emb), 1, ids.data_ptr(), emb.data_ptr(),
        0 if bias_values is None else bias_values.data_ptr(), output.data_ptr(),
        batch, features, bag, vocab, dim, bool(mean_pool), int(padding_idx),
    )
    if status != 0: raise RuntimeError(f"Ascend C categorical_embedding_bag launch failed with status {status}")
    return output

def launch_grid_sampler_nearest(input_values, grid_values, align_corners=False):
    batch, channels, in_d, in_h, in_w = input_values.shape
    _, out_d, out_h, out_w, _ = grid_values.shape
    coords = []
    for axis, size in enumerate((in_d, in_h, in_w)):
        coord = (grid_values[..., axis].float() + 1) * ((size - 1) / 2 if align_corners else size / 2) - (0 if align_corners else 0.5)
        rounded = torch.round(coord).to(torch.int32)
        coords.append(torch.where((rounded >= 0) & (rounded < size), rounded, torch.full_like(rounded, -1)))
    ids = torch.stack(coords, dim=-1).contiguous(); values = input_values.contiguous()
    output = torch.empty((batch, channels, out_d, out_h, out_w), dtype=torch.float32, device=input_values.device)
    status = load_library().launch_grid_sampler_nearest(stream_pointer(values), 1, values.data_ptr(), ids.data_ptr(), output.data_ptr(), batch, channels, in_d, in_h, in_w, out_d, out_h, out_w)
    if status != 0: raise RuntimeError(f"Ascend C grid_sampler_3d launch failed with status {status}")
    return output

def launch_nms(boxes, scores, threshold):
    values = boxes.float().contiguous(); confidence = scores.float().contiguous(); n = values.shape[0]
    output = torch.empty(n, dtype=torch.int64, device=boxes.device); count = torch.empty(1, dtype=torch.int32, device=boxes.device)
    status = load_library().launch_nms(stream_pointer(values), 1, values.data_ptr(), confidence.data_ptr(), output.data_ptr(), count.data_ptr(), n, float(threshold))
    if status != 0: raise RuntimeError(f"Ascend C nms launch failed with status {status}")
    return output[:int(count.cpu().item())]

def launch_unique_i32(input_values, return_inverse=False):
    values = input_values.to(torch.int32).contiguous(); n = values.numel()
    output = torch.empty(n, dtype=torch.int32, device=values.device); inverse = torch.empty(n, dtype=torch.int64, device=values.device); count = torch.empty(1, dtype=torch.int32, device=values.device)
    status = load_library().launch_unique_i32(stream_pointer(values), 1, values.data_ptr(), output.data_ptr(), inverse.data_ptr(), count.data_ptr(), n)
    if status != 0: raise RuntimeError(f"Ascend C unique launch failed with status {status}")
    size = int(count.cpu().item()); result = output[:size]
    # torch.unique flattens the values while preserving the input shape for
    # the inverse map.  Returning a flat inverse tensor breaks multi-
    # dimensional official cases even when the values themselves match.
    return (result, inverse.reshape(input_values.shape)) if return_inverse else result

def launch_moe_reroute_f32(tokens, counts, scales=None):
    n, experts = counts.shape; token_count, hidden = tokens.shape
    c = counts.to(torch.int64).cpu(); src_counts = c.reshape(-1); dst_counts = c.t().reshape(-1)
    def excl(v): return torch.cat([v.new_zeros(1), v.cumsum(0)[:-1]])
    src_start = excl(src_counts); dst_start = excl(dst_counts).reshape(experts, n).t().reshape(-1)
    block = torch.repeat_interleave(torch.arange(n * experts), src_counts)
    dst_pos = dst_start[block] + (torch.arange(token_count) - src_start[block])
    perm = torch.empty(token_count, dtype=torch.int32); perm[dst_pos] = torch.arange(token_count, dtype=torch.int32); perm = perm.to(tokens.device)
    values = tokens.float().contiguous(); output = torch.empty_like(values)
    status = load_library().launch_moe_reroute_f32(stream_pointer(values), 1, values.data_ptr(), perm.data_ptr(), output.data_ptr(), token_count, hidden)
    if status != 0: raise RuntimeError(f"Ascend C moe_re_routing launch failed with status {status}")
    perm_scales = torch.zeros(token_count, dtype=torch.float32, device=tokens.device) if scales is None else scales[perm]
    expert_count = counts.sum(dim=0)
    return output.to(tokens.dtype), perm_scales, perm, expert_count

def launch_conv2d(input_values, filter_values, bias, strides, pads, dilations):
    values = input_values.contiguous(); filt = filter_values.contiguous(); b = bias.contiguous()
    batch, in_channels, in_h, in_w = values.shape; out_channels, _, kh, kw = filt.shape
    sh, sw = strides; dh, dw = dilations; pt, pb, pl, pr = pads
    out_h = (in_h + pt + pb - dh * (kh - 1) - 1) // sh + 1; out_w = (in_w + pl + pr - dw * (kw - 1) - 1) // sw + 1
    output = torch.empty((batch, out_channels, out_h, out_w), dtype=torch.float32, device=values.device)
    status = load_library().launch_conv2d(stream_pointer(values), 1, values.data_ptr(), filt.data_ptr(), b.data_ptr(), output.data_ptr(), batch, in_channels, in_h, in_w, out_channels, kh, kw, sh, sw, dh, dw, pt, pl, out_h, out_w)
    if status != 0: raise RuntimeError(f"Ascend C conv2d launch failed with status {status}")
    return output

def launch_depthwise_conv2d(input_values, filter_values, bias, strides, pads, dilations):
    values=input_values.contiguous(); filt=filter_values.contiguous(); b=bias.contiguous(); batch,channels,in_h,in_w=values.shape; kh,kw=filt.shape[-2:]; sh,sw=strides; dh,dw=dilations
    if len(pads) == 2:
        pt = pb = pads[0]
        pl = pr = pads[1]
    elif len(pads) == 4:
        pt, pb, pl, pr = pads
    else:
        raise ValueError("depthwise_conv_2d padding must have length 2 or 4")
    out_h=(in_h+pt+pb-dh*(kh-1)-1)//sh+1; out_w=(in_w+pl+pr-dw*(kw-1)-1)//sw+1; output=torch.empty((batch,channels,out_h,out_w),dtype=torch.float32,device=values.device)
    status=load_library().launch_depthwise_conv2d(stream_pointer(values),1,values.data_ptr(),filt.data_ptr(),b.data_ptr(),output.data_ptr(),batch,channels,in_h,in_w,kh,kw,sh,sw,dh,dw,pt,pl,out_h,out_w)
    if status != 0: raise RuntimeError(f"Ascend C depthwise_conv2d launch failed with status {status}")
    return output
