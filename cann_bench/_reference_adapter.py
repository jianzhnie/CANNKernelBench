"""NPU-safe adapter for operators without a backend-specific kernel yet.

This route is deliberately reported as ``reference_adapter`` by the coverage
tools. It provides an executable NPU precision path while a native Ascend C,
TileLang-Ascend, or Triton-Ascend implementation is developed. It must not be
counted as native backend coverage.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import torch


def _require_npu(inputs: tuple[Any, ...]) -> None:
    tensors = [value for value in inputs if isinstance(value, torch.Tensor)]
    if not tensors or any(value.device.type != "npu" for value in tensors):
        raise RuntimeError("backend reference adapters require an Ascend NPU")


def run_reference_adapter(
    operator_name: str, inputs: tuple[Any, ...], attributes: dict[str, Any]
) -> Any:
    """Run the standalone PyTorch contract on an NPU for an adapter probe."""
    _require_npu(inputs)
    package = importlib.import_module("kernelbench.cann_bench")
    operation = getattr(package, operator_name)
    return operation(*inputs, **attributes)


def make_reference_adapter(operator_name: str) -> Callable[..., Any]:
    """Create a named adapter without importing the package during startup."""
    def adapter(*inputs: Any, **attributes: Any) -> Any:
        return run_reference_adapter(operator_name, inputs, attributes)

    adapter.__name__ = operator_name
    adapter.__qualname__ = operator_name
    return adapter


def install_reference_adapters(
    namespace: dict[str, Any], operator_names: tuple[str, ...]
) -> None:
    """Install named adapter functions into a backend module namespace."""
    for operator_name in operator_names:
        namespace[operator_name] = make_reference_adapter(operator_name)

