"""Standalone export and signature smoke tests for all official CANNBench levels."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest

pytest.importorskip("torch")

kernel = importlib.import_module("kernel")

EXPECTED_OPERATORS = tuple(
    sorted(
        path.name
        for path in (Path(__file__).parents[1] / "tasks").glob("level*/*")
        if path.is_dir()
    )
)


def test_all_official_operators_are_exported() -> None:
    """Every task directory has one callable at the package root."""
    exported = set(kernel.__all__)
    assert set(EXPECTED_OPERATORS) <= exported
    for operator in EXPECTED_OPERATORS:
        assert callable(getattr(kernel, operator))


def test_all_official_modules_have_matching_callable() -> None:
    """Every task is implemented by a module in the PyTorch backend directory."""
    backend_root = Path(__file__).parents[1] / "kernel" / "torch"
    modules = {
        path.stem: importlib.import_module(
            f"kernel.torch.{path.stem}"
        )
        for path in backend_root.glob("*.py")
        if path.name != "__init__.py"
    }
    for operator in EXPECTED_OPERATORS:
        function = getattr(kernel, operator)
        assert callable(function)
        assert inspect.isfunction(function)
        assert any(callable(getattr(module, operator, None)) for module in modules.values())
