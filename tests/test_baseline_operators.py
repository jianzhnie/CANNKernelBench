"""Contract smoke tests for the baseline CANNBench baseline."""

import importlib

import pytest

torch = pytest.importorskip("torch")
functional = importlib.import_module("torch.nn.functional")
cann_bench = importlib.import_module("kernelbench.cann_bench")


TensorResult = torch.Tensor | tuple[torch.Tensor, ...]


def assert_outputs_close(actual: TensorResult, expected: TensorResult) -> None:
    """Compare tensors or nested tuples with the baseline tolerance."""
    if isinstance(actual, tuple):
        assert isinstance(expected, tuple)
        assert len(actual) == len(expected)
        for actual_value, expected_value in zip(actual, expected, strict=True):
            assert_outputs_close(actual_value, expected_value)
        return
    assert isinstance(actual, torch.Tensor)
    assert isinstance(expected, torch.Tensor)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4, equal_nan=True)


def test_elementwise_contract() -> None:
    input_values = torch.linspace(-1, 1, 12, dtype=torch.float32).reshape(3, 4)
    expected_exp = torch.exp((input_values * 1.5 + 0.25) * torch.log(torch.tensor(2.0)))
    assert_outputs_close(cann_bench.exp(input_values, 2.0, 1.5, 0.25), expected_exp)

    gate_input = input_values.to(torch.float16)
    first_values, second_values = gate_input.float().chunk(2, dim=-1)
    expected_swi_glu = functional.silu(first_values) * second_values
    assert_outputs_close(cann_bench.swi_glu(gate_input), expected_swi_glu.half())


def test_fused_and_reduction_contract() -> None:
    query = torch.randn(2, 3, 4, 6)
    key = torch.randn_like(query)
    cosine = torch.randn(3, 3)
    sine = torch.randn_like(cosine)
    expected_cosine = cosine.unsqueeze(0).unsqueeze(2).repeat(1, 1, 1, 2)
    expected_sine = sine.unsqueeze(0).unsqueeze(2).repeat(1, 1, 1, 2)
    expected_query = (
        query * expected_cosine
        + torch.cat((-query[..., 3:], query[..., :3]), dim=-1) * expected_sine
    )
    expected_key = (
        key * expected_cosine
        + torch.cat((-key[..., 3:], key[..., :3]), dim=-1) * expected_sine
    )
    assert_outputs_close(
        cann_bench.apply_rotary_pos_emb(query, key, cosine, sine),
        (expected_query, expected_key),
    )

    values = torch.randn(2, 5, dtype=torch.float16)
    weight = torch.randn(5, dtype=torch.float16)
    values_fp32 = values.float()
    expected_rms = (
        values_fp32
        * torch.rsqrt(values_fp32.square().mean(dim=-1, keepdim=True) + 1e-6)
        * weight.float()
    ).half()
    assert_outputs_close(cann_bench.rms_norm(values, weight), expected_rms)
    assert_outputs_close(
        cann_bench.softmax(values, dim=-1), functional.softmax(values, dim=-1)
    )
    assert_outputs_close(
        cann_bench.arg_max(values, dim=-1), torch.argmax(values, dim=-1)
    )
    assert_outputs_close(
        cann_bench.cummin(values, dim=-1), torch.cummin(values, dim=-1)
    )


def test_loss_quantization_and_geometry_contract() -> None:
    logits = torch.randn(3, 5)
    targets = torch.tensor([1, 4, -100], dtype=torch.int32)
    assert_outputs_close(
        cann_bench.cross_entropy_loss(logits, targets, reduction="sum"),
        functional.cross_entropy(logits, targets.long(), reduction="sum"),
    )

    quantized_input = logits.to(torch.float16).to(torch.float32)
    quantized_values, scales = cann_bench.dynamic_quant(quantized_input.half())
    reference_scales = quantized_input.abs().amax(dim=-1).clamp(min=1e-12) / 127
    reference_values = torch.clamp(
        torch.round(quantized_input / reference_scales.unsqueeze(-1)),
        -128,
        127,
    ).to(torch.int8)
    assert_outputs_close(quantized_values, reference_values)
    assert_outputs_close(scales, reference_scales)

    first_values = torch.tensor([12, -18, 24], dtype=torch.int32)
    second_values = torch.tensor([8, 24, 6], dtype=torch.int32)
    assert_outputs_close(
        cann_bench.gcd(first_values, second_values),
        torch.gcd(first_values, second_values),
    )

    grid_input = torch.randn(1, 1, 2, 2, 2)
    grid = torch.zeros(1, 1, 1, 2, 3)
    assert_outputs_close(
        cann_bench.grid_sampler_3d(grid_input, grid),
        functional.grid_sample(
            grid_input, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ),
    )


def test_boundary_and_layout_contracts() -> None:
    """Exercise empty and non-contiguous inputs without an NPU dependency."""
    empty = torch.empty((2, 0), dtype=torch.float16)
    assert cann_bench.exp(empty).shape == empty.shape

    source = torch.randn(8, 6, dtype=torch.float16)
    non_contiguous = source.transpose(0, 1)
    expected = (
        functional.silu(non_contiguous[..., :4].float())
        * non_contiguous[..., 4:].float()
    )
    assert_outputs_close(cann_bench.swi_glu(non_contiguous), expected.half())

    empty_gate = torch.empty((0, 8), dtype=torch.float32)
    assert cann_bench.swi_glu(empty_gate).shape == (0, 4)


def test_indexing_and_image_contract() -> None:
    data = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    index = torch.tensor([[0, 1], [1, 2], [2, 3]], dtype=torch.int32)
    assert_outputs_close(
        cann_bench.gather(data, index, dim=1), torch.gather(data, 1, index.long())
    )

    updates = torch.ones_like(index, dtype=torch.float32)
    expected_scatter = data.clone().scatter_(1, index.long(), updates)
    assert_outputs_close(cann_bench.scatter(data, 1, index, updates), expected_scatter)
    expected_add = data.clone().scatter_add_(1, index.long(), updates)
    assert_outputs_close(
        cann_bench.scatter(data, 1, index, updates, "add"), expected_add
    )

    segment_ids = torch.tensor([0, 1, 0], dtype=torch.int32)
    expected_segments = torch.zeros(2, 4).index_add_(0, segment_ids, data)
    assert_outputs_close(
        cann_bench.unsorted_segment_sum(data, segment_ids, 2), expected_segments
    )

    image = torch.randn(1, 3, 4, 5, dtype=torch.float16)
    mean = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float16)
    standard_deviation = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16)
    expected_image = functional.interpolate(
        image.float(), size=(3, 4), mode="bilinear", align_corners=False
    )
    expected_image = (
        expected_image - mean.float().reshape(1, 3, 1, 1)
    ) / standard_deviation.float().reshape(1, 3, 1, 1)
    assert_outputs_close(
        cann_bench.image_resize_normalize(
            image, mean, standard_deviation, out_h=3, out_w=4
        ),
        expected_image.half(),
    )
