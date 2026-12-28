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

ASCEND_C_ARCHITECTURE = "dav-2201"
VECTOR_WIDTH = 2048
FLOAT_LANES = 8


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
                f"Ascend C compilation failed\n{completed_process.stdout}"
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
    grid = min(24, max(1, rows))
    status = load_library().launch_softmax(
        stream_pointer(values), grid, values.data_ptr(), output_values.data_ptr(), rows, padded_width
    )
    if status != 0:
        raise RuntimeError(f"Ascend C softmax launch failed with status {status}")
    return output_values[..., :width].to(input_values.dtype)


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
    rows = data.shape[0]
    inner = data.numel() // rows
    output_shape = (num_segments,) if data.ndim == 1 else (num_segments, data.shape[1])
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
    token_size = new_k.numel() // token_count
    k_values = k_cache.float().contiguous()
    v_values = v_cache.float().contiguous()
    new_k_values = new_k.float().contiguous()
    new_v_values = new_v.float().contiguous()
    slots = slot_mapping.to(torch.int32).contiguous()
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
    rows = values.numel() // width
    output = torch.empty(values.shape, dtype=torch.int8, device=values.device)
    scales = torch.empty(rows, dtype=torch.float32, device=values.device)
    status = load_library().launch_dynamic_quant_f32(stream_pointer(values), 1, values.data_ptr(), output.data_ptr(), scales.data_ptr(), rows, width)
    if status != 0: raise RuntimeError(f"Ascend C dynamic quant launch failed with status {status}")
    return output, scales
