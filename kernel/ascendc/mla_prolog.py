"""Ascend C composite route for ``mla_prolog``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def mla_prolog(*args: Any, **kwargs: Any) -> Any:
    token_x = args[0] if args else kwargs.get("token_x")
    vals = [args[i] if len(args) > i else kwargs.get(name) for i, name in enumerate(("token_x", "w_dq", "w_uq_qr", "w_uk", "w_dkv_kr", "rmsnorm_gamma_cq", "rmsnorm_gamma_ckv", "rope_sin", "rope_cos"))]
    n_heads = args[9] if len(args) > 9 else kwargs.get("n_heads")
    eps_cq = args[10] if len(args) > 10 else kwargs.get("rmsnorm_epsilon_cq", 1e-5)
    eps_ckv = args[11] if len(args) > 11 else kwargs.get("rmsnorm_epsilon_ckv", 1e-5)
    if (token_x is not None and token_x.device.type == "npu" and token_x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and token_x.numel() <= 100_000):
        from .runtime import launch_mla_prolog
        return launch_mla_prolog(*vals, int(n_heads), float(eps_cq), float(eps_ckv))
    from ..torch.mla_prolog import mla_prolog as reference
    return run_reference(reference, args, kwargs)

__all__=["mla_prolog"]
