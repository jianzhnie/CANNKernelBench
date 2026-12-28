"""Regression tests for CPU benchmark input and optional-argument mapping."""

from __future__ import annotations

import torch

from kernelbench.tools.benchmarks.benchmark_all import call_operator, tensor_from_case


def test_tensor_from_case_supports_special_float_ranges() -> None:
    generator = torch.Generator(device="cpu").manual_seed(1)
    nan_values = tensor_from_case(
        [4], "float32", ["nan", "nan"], torch.device("cpu"), generator
    )
    inf_values = tensor_from_case(
        [8], "float32", ["-inf", "inf"], torch.device("cpu"), generator
    )
    assert isinstance(nan_values, torch.Tensor)
    assert isinstance(inf_values, torch.Tensor)
    assert torch.isnan(nan_values).all()
    assert torch.isinf(inf_values).all()


def test_call_operator_maps_lstm_projection_weights() -> None:
    captured: dict[str, object] = {}

    def fake_lstm(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return None

    fake_lstm.__name__ = "lstm"
    inputs = ["x", "weight_ih", "weight_hh", "bias_ih", "bias_hh", "weight_hr"]
    call_operator(fake_lstm, inputs, {"projSize": 16})

    assert captured["args"] == ("x", "weight_ih", "weight_hh")
    assert captured["kwargs"] == {
        "projSize": 16,
        "bias_ih": "bias_ih",
        "bias_hh": "bias_hh",
        "weight_hr": "weight_hr",
    }


def test_call_operator_maps_flash_attention_optional_inputs() -> None:
    captured: dict[str, object] = {}

    def fake_flash(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return None

    fake_flash.__name__ = "flash_attention_score_grad_enhance"
    inputs = ["q", "k", "v", "dy", "pse", None, "mask", None]
    call_operator(fake_flash, inputs, {"head_num": 8})

    assert captured["args"] == ("q", "k", "v", "dy")
    assert captured["kwargs"] == {
        "head_num": 8,
        "pse": "pse",
        "atten_mask": "mask",
    }
