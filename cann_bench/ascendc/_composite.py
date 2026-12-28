"""Shared helpers for Ascend C composite operator routes."""

from __future__ import annotations

import inspect
from typing import Any, Callable

import torch

def _iter_tensors(value: Any):
    if isinstance(value, torch.Tensor): yield value
    elif isinstance(value, (tuple, list)):
        for item in value: yield from _iter_tensors(item)
    elif isinstance(value, dict):
        for item in value.values(): yield from _iter_tensors(item)

def _move(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor): return value.to(device)
    if isinstance(value, list): return [_move(item, device) for item in value]
    if isinstance(value, tuple): return tuple(_move(item, device) for item in value)
    if isinstance(value, dict): return {key: _move(item, device) for key,item in value.items()}
    return value

def run_reference(reference: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], *, host_fallback: bool = False) -> Any:
    tensors=list(_iter_tensors(args))+list(_iter_tensors(kwargs))
    if not tensors or any(t.device.type != "npu" for t in tensors):
        raise RuntimeError("Ascend C operators require an Ascend NPU")
    sig=inspect.signature(reference)
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        accepted={n for n,p in sig.parameters.items() if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}
        kwargs={n:v for n,v in kwargs.items() if n in accepted}
    if host_fallback:
        device=tensors[0].device
        cpu=torch.device("cpu")
        return _move(reference(*_move(args,cpu), **_move(kwargs,cpu)), device)
    return reference(*args, **kwargs)
