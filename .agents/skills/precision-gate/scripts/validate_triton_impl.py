"""Run an AST-only Triton-Ascend degeneration check.

The checker understands the CANNKernelBench layout where a public operator
function lives in ``kernel/triton/<operator>.py`` and its ``triton.jit``
functions are commonly defined in ``_runtime.py``. It never imports the
candidate or requires torch, Triton, or an NPU device.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ALLOWED_TORCH_CALLS = {
    "as_tensor",
    "empty",
    "empty_like",
    "empty_strided",
    "full",
    "full_like",
    "tensor",
    "zeros",
    "zeros_like",
}
FORBIDDEN_TENSOR_METHODS = {
    "amax",
    "argmax",
    "clamp",
    "exp",
    "matmul",
    "mean",
    "rsqrt",
    "round",
    "scatter_add",
    "silu",
    "softmax",
    "square",
    "sum",
    "topk",
    "where",
}


@dataclass(frozen=True)
class SourceUnit:
    path: Path
    tree: ast.Module


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _decorator_is_triton_jit(
    node: ast.AST, triton_aliases: set[str], jit_aliases: set[str]
) -> bool:
    name = _dotted_name(node)
    if name in jit_aliases:
        return True
    if not name:
        return False
    parts = name.split(".")
    return len(parts) == 2 and parts[0] in triton_aliases and parts[1] == "jit"


def _local_import_paths(path: Path, tree: ast.Module) -> set[Path]:
    paths: set[Path] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.level <= 0 or not node.module:
            continue
        base = path.parent
        for _ in range(node.level - 1):
            base = base.parent
        module_path = base.joinpath(*node.module.split("."))
        candidate = module_path.with_suffix(".py")
        package_init = module_path / "__init__.py"
        if candidate.is_file():
            paths.add(candidate.resolve())
        elif package_init.is_file():
            paths.add(package_init.resolve())
    return paths


def _load_sources(entry_path: Path) -> tuple[list[SourceUnit], list[str]]:
    pending = [entry_path.resolve()]
    loaded: dict[Path, SourceUnit] = {}
    errors: list[str] = []
    while pending:
        path = pending.pop()
        if path in loaded:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError) as error:
            errors.append(f"{path}: {type(error).__name__}: {error}")
            continue
        unit = SourceUnit(path, tree)
        loaded[path] = unit
        pending.extend(sorted(_local_import_paths(path, tree) - loaded.keys()))
    return list(loaded.values()), errors


def _collect_aliases(sources: Iterable[SourceUnit]) -> tuple[set[str], set[str], set[str]]:
    triton_aliases = {"triton"}
    jit_aliases: set[str] = set()
    torch_aliases = {"torch"}
    for unit in sources:
        for node in unit.tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "triton":
                        triton_aliases.add(alias.asname or "triton")
                    elif alias.name == "torch":
                        torch_aliases.add(alias.asname or "torch")
            elif isinstance(node, ast.ImportFrom):
                if node.module == "triton":
                    for alias in node.names:
                        if alias.name == "jit":
                            jit_aliases.add(alias.asname or alias.name)
                if node.module == "torch":
                    for alias in node.names:
                        if alias.name == "torch":
                            torch_aliases.add(alias.asname or alias.name)
    return triton_aliases, jit_aliases, torch_aliases


def _functions(
    sources: Iterable[SourceUnit],
) -> dict[str, tuple[SourceUnit, ast.FunctionDef | ast.AsyncFunctionDef]]:
    result: dict[str, tuple[SourceUnit, ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    for unit in sources:
        for node in ast.walk(unit.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                result.setdefault(node.name, (unit, node))
    return result


def _kernel_names(
    sources: Iterable[SourceUnit], triton_aliases: set[str], jit_aliases: set[str]
) -> set[str]:
    names: set[str] = set()
    for unit in sources:
        for node in ast.walk(unit.tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if any(
                _decorator_is_triton_jit(item, triton_aliases, jit_aliases)
                for item in node.decorator_list
            ):
                names.add(node.name)
    return names


def _is_reference_adapter(module_path: Path, sources: Iterable[SourceUnit]) -> bool:
    """Identify an explicitly declared composite/reference route."""

    candidate = module_path.resolve()
    for unit in sources:
        if unit.path != candidate:
            continue
        for node in ast.walk(unit.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in {"run_reference", "reference", "_reference"}:
                    return True
            if isinstance(node, ast.ImportFrom) and node.module in {"._composite", "_composite"}:
                return True
    return False


def _entry_function(
    entry_path: Path,
    functions: dict[str, tuple[SourceUnit, ast.FunctionDef | ast.AsyncFunctionDef]],
    entry: str,
) -> tuple[SourceUnit, ast.FunctionDef | ast.AsyncFunctionDef] | None:
    selected = functions.get(entry)
    if selected:
        return selected
    for name, value in functions.items():
        if value[0].path == entry_path.resolve() and not name.startswith("_"):
            return value
    return None


def _reachable_functions(
    root: tuple[SourceUnit, ast.FunctionDef | ast.AsyncFunctionDef],
    functions: dict[str, tuple[SourceUnit, ast.FunctionDef | ast.AsyncFunctionDef]],
) -> list[tuple[SourceUnit, ast.FunctionDef | ast.AsyncFunctionDef]]:
    result: list[tuple[SourceUnit, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    seen: set[tuple[Path, str]] = set()
    pending = [root]
    while pending:
        unit, function = pending.pop()
        key = (unit.path, function.name)
        if key in seen:
            continue
        seen.add(key)
        result.append((unit, function))
        for node in ast.walk(function):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                target = functions.get(node.func.id)
                if target and not target[1].name.startswith("_host_"):
                    pending.append(target)
    return result


def _check_kernel_call(
    reachable: Iterable[tuple[SourceUnit, ast.FunctionDef | ast.AsyncFunctionDef]],
    kernel_names: set[str],
) -> list[str]:
    called: set[str] = set()
    for _, function in reachable:
        for node in ast.walk(function):
            target: ast.AST | None = None
            if isinstance(node, ast.Call):
                target = node.func
            elif isinstance(node, ast.Subscript):
                target = node.value
            name = _dotted_name(target) if target else None
            if name in kernel_names:
                called.add(name)
    return sorted(called)


def _torch_violations(
    reachable: Iterable[tuple[SourceUnit, ast.FunctionDef | ast.AsyncFunctionDef]],
    torch_aliases: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    violations: list[dict[str, Any]] = []
    host_fallbacks: list[dict[str, Any]] = []
    for unit, function in reachable:
        for node in ast.walk(function):
            if not isinstance(node, ast.Call):
                continue
            name = _dotted_name(node.func)
            if isinstance(node.func, ast.Name) and (
                node.func.id.startswith("_host_") or node.func.id.endswith("_fallback")
            ):
                host_fallbacks.append(
                    {"line": node.lineno, "call": node.func.id, "source": str(unit.path)}
                )
            if isinstance(node.func, ast.Name) and node.func.id == "run_reference":
                if any(
                    keyword.arg == "host_fallback"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is True
                    for keyword in node.keywords
                ):
                    host_fallbacks.append(
                        {
                            "line": node.lineno,
                            "call": "run_reference(host_fallback=True)",
                            "source": str(unit.path),
                        }
                    )
            if not name:
                continue
            parts = name.split(".")
            if parts[0] not in torch_aliases and parts[0] not in {"F", "functional"}:
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in FORBIDDEN_TENSOR_METHODS
                ):
                    violations.append(
                        {
                            "line": node.lineno,
                            "call": name,
                            "reason": "tensor computation in the Triton entry path",
                            "source": str(unit.path),
                        }
                    )
                continue
            allowed = (
                len(parts) >= 2
                and parts[0] in torch_aliases
                and parts[1] in ALLOWED_TORCH_CALLS
            )
            if not allowed:
                violations.append(
                    {
                        "line": node.lineno,
                        "call": name,
                        "reason": "PyTorch computation in the Triton entry path",
                        "source": str(unit.path),
                    }
                )
    return violations, host_fallbacks


def _contract_checks(
    sources: Iterable[SourceUnit],
    reachable: Iterable[tuple[SourceUnit, ast.FunctionDef | ast.AsyncFunctionDef]],
) -> dict[str, Any]:
    """Check portable Triton correctness conventions without importing Triton."""

    units = list(sources)
    reachable_functions = [function for _, function in reachable]
    all_functions = [
        node
        for unit in units
        for node in ast.walk(unit.tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    calls = [node for function in all_functions for node in ast.walk(function)]
    has_contiguous = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"contiguous", "stride"}
        for node in calls
    )
    reductions = [
        node
        for node in calls
        if isinstance(node, ast.Call) and _dotted_name(node.func) in {"tl.sum", "tl.max", "tl.min"}
    ]
    loads = [
        node
        for node in calls
        if isinstance(node, ast.Call) and _dotted_name(node.func) == "tl.load"
    ]
    masked_loads = [node for node in loads if any(keyword.arg == "mask" for keyword in node.keywords)]
    unsafe_masked_loads = [
        node for node in masked_loads if not any(keyword.arg == "other" for keyword in node.keywords)
    ]
    fp32_cast = any(
        isinstance(node, ast.Attribute) and node.attr == "float32"
        for function in all_functions
        for node in ast.walk(function)
    )
    autotune_nodes = [
        node
        for unit in units
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.Call) and _dotted_name(node.func) in {"triton.autotune", "autotune"}
    ]
    bypass_nodes = [
        node for unit in units for node in ast.walk(unit.tree)
        if isinstance(node, (ast.Try, ast.Pass))
    ]
    disallowed_nn = []
    high_level_torch = {
        "matmul", "mm", "bmm", "einsum", "conv1d", "conv2d", "conv3d",
        "gelu", "relu", "softmax", "layer_norm", "rms_norm", "scaled_dot_product_attention",
    }
    for function in reachable_functions:
        for node in ast.walk(function):
            if not isinstance(node, ast.Call):
                continue
            name = _dotted_name(node.func) or ""
            if name.startswith("torch.nn.") and name.split(".")[-1] not in {"Module", "Parameter"}:
                disallowed_nn.append({"line": node.lineno, "call": name})
            if name.startswith("torch.") and name.split(".")[-1] in high_level_torch:
                disallowed_nn.append({"line": node.lineno, "call": name})
    missing_keys = [
        node.lineno
        for node in autotune_nodes
        if not any(keyword.arg == "key" and isinstance(keyword.value, (ast.List, ast.Tuple))
                   and keyword.value.elts for keyword in node.keywords)
    ]
    checks = {
        "contiguous_or_explicit_stride": {"passed": has_contiguous},
        "reduction_coverage": {"passed": bool(reductions) is False or has_contiguous},
        "mask_safe_value": {"passed": not unsafe_masked_loads, "violations": [node.lineno for node in unsafe_masked_loads]},
        "fp32_accumulation": {"passed": bool(reductions) is False or fp32_cast},
        "autotune_key": {"passed": not missing_keys, "violations": missing_keys},
        "no_bypass_constructs": {
            "passed": not bypass_nodes,
            "violations": [type(node).__name__ for node in bypass_nodes],
        },
        "no_high_level_torch": {"passed": not disallowed_nn, "violations": disallowed_nn},
    }
    return {"passed": all(item["passed"] for item in checks.values()), "checks": checks}


def inspect_module(module_path: Path, operator: str, entry: str | None = None) -> dict[str, Any]:
    if not module_path.is_file():
        return {
            "valid": False,
            "status": "error",
            "regression_type": 4,
            "error": f"module does not exist: {module_path}",
        }
    sources, parse_errors = _load_sources(module_path)
    if parse_errors:
        return {
            "valid": False,
            "status": "error",
            "regression_type": 4,
            "source_files": [str(item.path) for item in sources],
            "errors": parse_errors,
        }
    triton_aliases, jit_aliases, torch_aliases = _collect_aliases(sources)
    kernels = _kernel_names(sources, triton_aliases, jit_aliases)
    has_reference_call = _is_reference_adapter(module_path, sources)
    if has_reference_call and kernels:
        classification = "mixed_route"
    elif has_reference_call:
        classification = "reference_adapter"
    else:
        classification = "native"
    functions = _functions(sources)
    entry_name = entry or operator
    root = _entry_function(module_path, functions, entry_name)
    if root is None:
        return {
            "valid": False,
            "status": "fail",
            "regression_type": 4,
            "classification": classification,
            "source_files": [str(item.path) for item in sources],
            "entrypoint": entry_name,
            "checks": {
                "entrypoint_exists": {"passed": False},
                "triton_kernel_exists": {"passed": bool(kernels), "kernels": sorted(kernels)},
            },
            "violations": [f"entrypoint function not found: {entry_name}"],
            "suggestion": "Expose the official Triton operator entrypoint in the candidate module.",
        }
    reachable = _reachable_functions(root, functions)
    called = _check_kernel_call(reachable, kernels)
    torch_violations, host_fallbacks = _torch_violations(reachable, torch_aliases)
    contract = _contract_checks(sources, reachable)
    kernel_passed = bool(kernels)
    call_passed = bool(called)
    torch_passed = not torch_violations
    if classification == "reference_adapter":
        return {
            "valid": True,
            "status": "skipped",
            "regression_type": 0,
            "classification": classification,
            "module": str(module_path.resolve()),
            "operator": operator,
            "entrypoint": entry_name,
            "source_files": [str(item.path) for item in sources],
            "checks": {
                "entrypoint_exists": {"passed": True, "function": entry_name},
                "triton_kernel_exists": {"passed": False, "kernels": sorted(kernels)},
                "kernel_called_from_entry": {"passed": False, "called": []},
                "no_forbidden_torch_ops": {"passed": True, "violations": []},
            },
            "warnings": {
                "classification": "reference adapter is excluded from native Triton checks"
            },
            "suggestion": (
                "Use the native Triton checker only for operators with a "
                "declared Triton kernel."
            ),
        }
    reference_violation = []
    if classification == "mixed_route":
        reference_violation.append(
            {
                "call": "run_reference",
                "reason": "native Triton module also routes through a reference adapter",
            }
        )
    regression_type = 3 if reference_violation or host_fallbacks else 0
    if not kernel_passed:
        regression_type = 1
    elif not call_passed:
        regression_type = 2
    elif not torch_passed:
        regression_type = 3
    valid = (
        kernel_passed
        and call_passed
        and torch_passed
        and not reference_violation
        and not host_fallbacks
    )
    suggestions = {
        0: "The Triton entrypoint and kernel launch path pass the static checks.",
        1: "Define at least one @triton.jit kernel in the candidate or a local imported module.",
        2: (
            "Call the Triton kernel from the public operator entrypoint or a "
            "reachable local helper."
        ),
        3: (
            "Remove host or reference fallback and move operator arithmetic into "
            "the Triton kernel. Keep only allocation and launch logic in the "
            "entry path."
        ),
    }
    return {
        "valid": valid,
        "status": "pass" if valid else "fail",
        "regression_type": regression_type,
        "classification": classification,
        "suggestion": suggestions[regression_type],
        "module": str(module_path.resolve()),
        "operator": operator,
        "entrypoint": entry_name,
        "source_files": [str(item.path) for item in sources],
        "reachable_functions": [
            f"{unit.path}:{function.name}" for unit, function in reachable
        ],
        "violations": torch_violations + reference_violation + host_fallbacks,
        "checks": {
            "entrypoint_exists": {"passed": True, "function": entry_name},
            "triton_kernel_exists": {"passed": kernel_passed, "kernels": sorted(kernels)},
            "kernel_called_from_entry": {"passed": call_passed, "called": called},
            "no_forbidden_torch_ops": {
                "passed": torch_passed,
                "violations": torch_violations,
            },
            "native_route": {
                "passed": not reference_violation,
                "violations": reference_violation,
            },
            "no_host_fallback": {
                "passed": not host_fallbacks,
                "violations": host_fallbacks,
            },
            "triton_contract": contract,
        },
        "warnings": {"host_fallback_calls": host_fallbacks},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", required=True, type=Path, help="Triton operator module")
    parser.add_argument("--operator", required=True, help="public operator function name")
    parser.add_argument("--entry", help="entry function, defaults to --operator")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--strict", action="store_true", help="fail on any static regression")
    parser.add_argument(
        "--strict-contract", action="store_true", help="also enforce Triton correctness conventions"
    )
    args = parser.parse_args(argv)
    result = inspect_module(args.module, args.operator, args.entry)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("status") == "error":
        return 2
    if args.strict_contract and not result.get("checks", {}).get("triton_contract", {}).get("passed", False):
        return 1
    if args.strict and not result.get("valid", False):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
