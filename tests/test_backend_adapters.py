"""Contract tests for optional backend adapters."""

import importlib
import math

import pytest

torch = pytest.importorskip("torch")


BACKEND_MODULES = (
    "kernel.ascendc",
    "kernel.tilelang",
    "kernel.triton",
)
ALL_OPERATORS = importlib.import_module(
    "kernel._operator_catalog"
).ALL_OPERATORS


@pytest.mark.parametrize("module_name", BACKEND_MODULES)
def test_backend_metadata_and_cpu_probe(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module.BACKEND_NAME
    assert module.SUPPORTED_OPERATORS == ALL_OPERATORS
    if module_name.endswith("triton"):
        expected_native_operators = (
            "exp",
            "swi_glu",
            "apply_rotary_pos_emb",
            "aggregate_hidden",
            "aggregate_hidden_grad",
            "attention_residual",
            "add_rms_norm_dynamic_quant",
            "arg_max",
            "cross_entropy_loss",
            "cummin",
            "dynamic_quant",
            "dequant_swiglu_quant",
            "dilation_2d",
            "categorical_embedding_bag",
            "conv_2d",
            "conv_3d_backprop_filter",
            "compressed_sparse_attention_core",
            "depthwise_conv_2d",
            "gather",
            "embedding_hash_table_lookup_or_insert",
            "engram_gate_fusion",
            "gqa",
            "fft_conv",
            "grid_sampler_3d",
            "image_resize_normalize",
            "gcd",
            "q4_0_dequant_matmul",
            "grouped_matmul",
            "grouped_matmul_swiglu_quant",
            "quant_matmul",
            "kv_cache_append",
            "kimi_delta_attention",
            "linear_cross_entropy",
            "lstm",
            "moe_gating_top_k_softmax",
            "moe_re_routing",
            "nms",
            "mhc_post_grad",
            "mla",
            "mla_prolog",
            "mhc_sinkhorn",
            "roi_align",
            "rms_norm",
            "scatter",
            "scatter_block_update",
            "sparse_flash_attention",
            "selective_scan",
            "strided_slice",
            "tensor_program_vm",
            "top_k",
            "softmax",
            "transpose",
            "unsorted_segment_sum",
            "weight_quant_batch_matmul",
        )
    elif module_name.endswith("ascendc"):
        expected_native_operators = module.NATIVE_OPERATORS
    else:
        expected_native_operators = ("exp", "swi_glu", "rms_norm", "softmax", "transpose")
    assert module.NATIVE_OPERATORS == expected_native_operators
    assert set(module.NATIVE_OPERATORS) | set(module.REFERENCE_ADAPTER_OPERATORS) == set(
        ALL_OPERATORS
    )
    assert module.is_available(torch.device("cpu")) is False


def test_torch_npu_native_operator_metadata() -> None:
    module = importlib.import_module(
        "kernel.torch_npu"
    )
    assert module.SUPPORTED_OPERATORS == ALL_OPERATORS
    assert module.NATIVE_OPERATORS == ALL_OPERATORS
    assert module.IMPLEMENTED_OPERATORS == ALL_OPERATORS
    assert all(hasattr(module, operator_name) for operator_name in ALL_OPERATORS)


def test_triton_exposes_every_operator_entrypoint() -> None:
    module = importlib.import_module("kernel.triton")
    assert set(ALL_OPERATORS).issubset(module.__all__)
    assert set(module.NATIVE_OPERATORS) | set(module.COMPOSITE_OPERATORS) == set(
        ALL_OPERATORS
    )
    assert module.COMPOSITE_OPERATORS == module.REFERENCE_ADAPTER_OPERATORS
    assert all(hasattr(module, operator_name) for operator_name in ALL_OPERATORS)


def test_ascendc_exposes_every_operator_entrypoint() -> None:
    module = importlib.import_module("kernel.ascendc")
    assert set(ALL_OPERATORS).issubset(module.__all__)
    assert set(module.NATIVE_OPERATORS) | set(module.COMPOSITE_OPERATORS) == set(
        ALL_OPERATORS
    )
    assert all(hasattr(module, operator_name) for operator_name in ALL_OPERATORS)


@pytest.mark.parametrize("module_name", BACKEND_MODULES)
def test_backend_rejects_cpu_execution(module_name: str) -> None:
    module = importlib.import_module(module_name)
    values = torch.randn(2, 8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="require an Ascend NPU"):
        module.swi_glu(values)
    with pytest.raises(RuntimeError, match="require an Ascend NPU"):
        module.exp(values)
    if hasattr(module, "rms_norm"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.rms_norm(values, torch.ones(8, dtype=torch.float32))
    if hasattr(module, "dynamic_quant"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.dynamic_quant(values)
    if hasattr(module, "softmax"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.softmax(values)
    if hasattr(module, "transpose"):
        with pytest.raises(RuntimeError, match="requires? an Ascend NPU"):
            module.transpose(values, [1, 0])
    if hasattr(module, "apply_rotary_pos_emb"):
        query = values.reshape(1, 2, 2, 4)
        table = torch.ones(2, 2, dtype=torch.float32)
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.apply_rotary_pos_emb(query, query, table, table)
    if hasattr(module, "aggregate_hidden"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.aggregate_hidden(values.reshape(2, 2, 4), torch.ones(3, 4))
    if hasattr(module, "arg_max"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.arg_max(values, dim=-1)
    if hasattr(module, "gcd"):
        integer_values = torch.ones(2, 8, dtype=torch.int32)
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.gcd(integer_values, integer_values)
    if hasattr(module, "kv_cache_append"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            cache = torch.zeros(2, 4, 2, 2)
            tokens = torch.zeros(1, 2, 2)
            module.kv_cache_append(
                cache, cache, tokens, tokens, torch.zeros(1, dtype=torch.int32)
            )
    if hasattr(module, "moe_gating_top_k_softmax"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.moe_gating_top_k_softmax(values, None, 1)
    if hasattr(module, "linear_cross_entropy"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.linear_cross_entropy(
                values, torch.ones(4, 8), torch.zeros(2, dtype=torch.int64)
            )
    if hasattr(module, "cross_entropy_loss"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.cross_entropy_loss(values, torch.zeros(2, dtype=torch.int64))
    if hasattr(module, "gather"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.gather(values, torch.zeros_like(values, dtype=torch.int64))
    if hasattr(module, "cummin"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.cummin(values, dim=-1)
    if hasattr(module, "unsorted_segment_sum"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.unsorted_segment_sum(
                values, torch.zeros(values.shape[0], dtype=torch.int32), 1
            )
    if hasattr(module, "scatter"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.scatter(
                values,
                0,
                torch.zeros_like(values, dtype=torch.int32),
                values,
            )
    if hasattr(module, "scatter_block_update"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.scatter_block_update(
                values.reshape(2, 4, 2),
                torch.zeros(1, 2, dtype=torch.int32),
                torch.zeros(1, 2),
            )
    if hasattr(module, "strided_slice"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.strided_slice(values, [0, 0], [2, 8], [1, 1])
    if hasattr(module, "top_k"):
        with pytest.raises(RuntimeError, match="require an Ascend NPU"):
            module.top_k(values, 1, -1)


def test_torch_npu_native_routes_reject_cpu_execution() -> None:
    module = importlib.import_module(
        "kernel.torch_npu"
    )
    values = torch.randn(2, 8, dtype=torch.float32)
    target = torch.zeros(2, dtype=torch.int64)
    weight = torch.ones(8, dtype=torch.float32)
    with pytest.raises(RuntimeError):
        module.dynamic_quant(values)
    with pytest.raises(RuntimeError):
        module.rms_norm(values, weight)
    with pytest.raises(RuntimeError):
        module.cross_entropy_loss(values, target)


def test_triton_launch_configuration_clamps_ascend_core_dim() -> None:
    module = importlib.import_module(
        "kernel.triton"
    )
    element_count = module.MAX_CORE_DIM * module.TRITON_BLOCK_SIZE + 1

    grid, blocks_per_program = module.launch_configuration(element_count)

    total_blocks = math.ceil(element_count / module.TRITON_BLOCK_SIZE)
    assert grid[0] <= module.MAX_CORE_DIM
    assert grid[0] * blocks_per_program >= total_blocks


def test_triton_launch_configuration_preserves_small_grid() -> None:
    module = importlib.import_module(
        "kernel.triton"
    )

    grid, blocks_per_program = module.launch_configuration(1024, block_size=256)

    assert grid == (4,)
    assert blocks_per_program == 1


def test_tilelang_launch_configuration_clamps_ascend_core_dim() -> None:
    module = importlib.import_module(
        "kernel.tilelang.runtime"
    )
    element_count = module.MAX_CORE_DIM * module.TILELANG_BLOCK_SIZE + 1

    block_count, grid_count, blocks_per_program = module.launch_configuration(
        element_count
    )

    assert block_count == module.MAX_CORE_DIM + 1
    assert grid_count <= module.MAX_CORE_DIM
    assert grid_count * blocks_per_program >= block_count
