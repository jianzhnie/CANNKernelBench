"""Public API for the CANNKernelBench reference implementations.

The package root exposes every official operator while keeping implementation
imports lazy. Importing :mod:`cann_bench` is therefore cheap and works in build,
documentation, and metadata-only environments that do not have PyTorch
installed yet.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

from ._operator_catalog import (
    ALL_OPERATORS,
    LEVELS,
    OPERATOR_LEVEL,
    OPERATOR_SPECS,
    OPERATORS_BY_LEVEL,
    OperatorSpec,
    level_for_operator,
    operators_for_level,
)
from ._operator_modules import OPERATOR_MODULES

__version__ = "1.0.0"


def get_operator(operator_name: str) -> Any:
    """Resolve one reference implementation on first use.

    The callable is cached on the package module after the first lookup, so
    repeated calls have the same behaviour as a normal module-level import.
    """

    if operator_name not in OPERATOR_MODULES:
        raise KeyError(f"unknown CANNKernelBench operator: {operator_name}")
    module_name = OPERATOR_MODULES[operator_name]
    module: ModuleType = importlib.import_module(f".torch.{module_name}", __name__)
    operation = getattr(module, operator_name)
    if not callable(operation):  # pragma: no cover - protects catalog drift
        raise TypeError(f"{module.__name__}.{operator_name} is not callable")
    globals()[operator_name] = operation
    return operation


def list_operators(level: str | None = None) -> tuple[str, ...]:
    """List official operators, optionally restricted to one level."""

    if level is None:
        return ALL_OPERATORS
    return operators_for_level(level)


def __getattr__(name: str) -> Any:
    if name in OPERATOR_MODULES:
        return get_operator(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(ALL_OPERATORS))


__all__ = [
    "ALL_OPERATORS",
    "LEVELS",
    "OPERATOR_LEVEL",
    "OPERATOR_SPECS",
    "OPERATORS_BY_LEVEL",
    "OperatorSpec",
    "__version__",
    "get_operator",
    "level_for_operator",
    "list_operators",
    "operators_for_level",
    *ALL_OPERATORS,
]
