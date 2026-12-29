"""Shared helpers for Triton-Ascend composite operator routes."""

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
    """Run a Triton composite route and preserve the caller's NPU device."""

    return _run_reference(
        reference,
        args,
        kwargs,
        error_message="Triton-Ascend operators require an Ascend NPU",
        host_fallback=host_fallback,
    )


__all__ = ["run_reference"]
