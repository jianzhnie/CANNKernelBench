"""Shared helpers for Triton-Ascend composite operator routes."""

from __future__ import annotations

import inspect
from typing import Any, Callable

import torch


def _iter_tensors(value: Any):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)


def require_npu(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    tensors = list(_iter_tensors(args)) + list(_iter_tensors(kwargs))
    if not tensors or any(tensor.device.type != "npu" for tensor in tensors):
        raise RuntimeError("Triton-Ascend operators require an Ascend NPU")


def run_reference(
    reference: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    host_fallback: bool = False,
) -> Any:
    """Run a composite route and preserve the caller's NPU device.

    ``host_fallback`` is reserved for contracts whose CANN primitive has a
    different accumulation or tie-breaking rule from the frozen CPU golden.
    It is a correctness path and carries no performance claim.
    """
    require_npu(args, kwargs)
    signature = inspect.signature(reference)
    if not any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        accepted = {
            name
            for name, parameter in signature.parameters.items()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        kwargs = {name: value for name, value in kwargs.items() if name in accepted}
    if host_fallback:
        device = next(tensor.device for tensor in _iter_tensors(args))
        cpu_device = torch.device("cpu")
        result = reference(
            *_move_value(args, cpu_device), **_move_value(kwargs, cpu_device)
        )
        return _move_value(result, device)
    return reference(*args, **kwargs)


def _move_value(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, list):
        return [_move_value(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_value(item, device) for item in value)
    if isinstance(value, dict):
        return {key: _move_value(item, device) for key, item in value.items()}
    return value
