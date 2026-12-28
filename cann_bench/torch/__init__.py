"""Standalone PyTorch reference route for every official CANNBench operator.

Reference modules are loaded on demand so catalog and tooling imports stay
usable before PyTorch is installed.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

from .._operator_catalog import ALL_OPERATORS
from .._operator_modules import OPERATOR_MODULES


def get_operator(operator_name: str) -> Any:
    """Resolve one reference implementation on first use."""

    if operator_name not in OPERATOR_MODULES:
        raise KeyError(f"unknown CANNKernelBench operator: {operator_name}")
    module: ModuleType = importlib.import_module(
        f".{OPERATOR_MODULES[operator_name]}", __name__
    )
    operation = getattr(module, operator_name)
    if not callable(operation):  # pragma: no cover - protects catalog drift
        raise TypeError(f"{module.__name__}.{operator_name} is not callable")
    globals()[operator_name] = operation
    return operation


def __getattr__(name: str) -> Any:
    if name in OPERATOR_MODULES:
        return get_operator(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(ALL_OPERATORS))


__all__ = [*ALL_OPERATORS]
