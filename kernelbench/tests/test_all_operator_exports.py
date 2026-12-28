"""Standalone export and signature smoke tests for all official CANNBench levels."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest

pytest.importorskip("torch")

cann_bench = importlib.import_module("kernelbench.cann_bench")

EXPECTED_OPERATORS = tuple(
    sorted(
        path.name
        for path in (Path(__file__).parents[1] / "official-tasks").glob("level*/*")
        if path.is_dir()
    )
)


def test_all_official_operators_are_exported() -> None:
    """Every task directory has one callable at the package root."""
    exported = set(cann_bench.__all__)
    assert set(EXPECTED_OPERATORS) <= exported
    for operator in EXPECTED_OPERATORS:
        assert callable(getattr(cann_bench, operator))


def test_all_official_modules_have_matching_callable() -> None:
    """Every task is implemented by a module in the PyTorch backend directory."""
    backend_root = Path(__file__).parents[1] / "cann_bench" / "torch"
    modules = {
        path.stem: importlib.import_module(
            f"kernelbench.cann_bench.torch.{path.stem}"
        )
        for path in backend_root.glob("*.py")
        if path.name != "__init__.py"
    }
    for operator in EXPECTED_OPERATORS:
        function = getattr(cann_bench, operator)
        assert callable(function)
        assert inspect.isfunction(function)
        assert any(callable(getattr(module, operator, None)) for module in modules.values())
