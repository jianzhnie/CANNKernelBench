"""Shared helpers for Ascend C composite operator routes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .._backend_utils import run_reference as _run_reference


def run_reference(
    reference: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    host_fallback: bool = False,
) -> Any:
    """Run an Ascend C composite route through the shared adapter logic."""

    return _run_reference(
        reference,
        args,
        kwargs,
        error_message="Ascend C operators require an Ascend NPU",
        host_fallback=host_fallback,
    )


__all__ = ["run_reference"]
