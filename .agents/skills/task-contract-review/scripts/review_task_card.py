"""Run a dependency-light, read-only review of a CANNKernelBench task card."""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

PLACEHOLDER = re.compile(r"<[^>]+>")
CONTRACT_FILES = ("desc.md", "proto.yaml", "cases.yaml", "golden.py")
CASE_FIELDS = ("case_id", "dtype", "input_shape", "attrs", "value_range", "note", "operator")
BOUNDARY_MARKERS = ("边界", "特殊", "nan", "inf", "零", "尾块", "empty", "boundary")
NON_ALIGNED_MARKERS = ("非对齐", "unaligned", "prime", "质数", "tail")


def _resolve_repo_path(value: str, field: str) -> Path:
    path = Path(value)
    resolved = path if path.is_absolute() else ROOT / path
    resolved = resolved.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError(f"{field} must stay inside the repository: {value}") from error
    return resolved


def _function_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and not PLACEHOLDER.search(value)


def _canonical_name(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _validate_shape_item(value: Any) -> tuple[bool, bool]:
    if value is None:
        return True, False
    if isinstance(value, int) and not isinstance(value, bool):
        return value > 0, value > 0
    if not isinstance(value, list) or not value:
        return False, False
    valid = True
    concrete = False
    for item in value:
        item_valid, item_concrete = _validate_shape_item(item)
        valid = valid and item_valid
        concrete = concrete or item_concrete
    return valid, concrete


def _validate_shapes(value: Any) -> tuple[bool, bool]:
    """Return (valid, has_concrete_shape), allowing null and nested optional inputs."""

    if not isinstance(value, list) or not value:
        return False, False
    concrete = False
    for shape in value:
        valid, item_concrete = _validate_shape_item(shape)
        if not valid:
            return False, concrete
        concrete = concrete or item_concrete
    return concrete, concrete


def _collect_dtypes(value: Any) -> tuple[bool, set[str]]:
    if value is None:
        return True, set()
    if isinstance(value, str):
        return bool(value.strip()), {value.strip()} if value.strip() else set()
    if not isinstance(value, list) or not value:
        return False, set()
    valid = True
    dtypes: set[str] = set()
    for item in value:
        item_valid, item_dtypes = _collect_dtypes(item)
        valid = valid and item_valid
        dtypes.update(item_dtypes)
    return valid, dtypes


def _review_cases(
    contract_root: Path, operator: str
) -> tuple[dict[str, Any], list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    path = contract_root / "cases.yaml"
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        return {}, [f"cases.yaml could not be parsed: {error}"], []
    if not isinstance(document, dict) or not isinstance(document.get("cases"), list):
        return {}, ["cases.yaml must contain a cases list"], []

    cases = document["cases"]
    ids: list[Any] = []
    dtypes: set[str] = set()
    concrete_shapes = 0
    optional_shapes = 0
    boundary_cases = 0
    non_aligned_cases = 0
    for index, case in enumerate(cases, start=1):
        prefix = f"cases[{index}]"
        if not isinstance(case, dict):
            errors.append(f"{prefix} must be a mapping")
            continue
        missing = [field for field in CASE_FIELDS if field not in case]
        if missing:
            errors.append(f"{prefix} missing fields: {', '.join(missing)}")
        case_id = case.get("case_id")
        ids.append(case_id)
        if not isinstance(case_id, int) or isinstance(case_id, bool) or case_id <= 0:
            errors.append(f"{prefix}.case_id must be a positive integer")
        case_operator = case.get("operator")
        if isinstance(case_operator, str) and _canonical_name(case_operator) != _canonical_name(
            operator
        ):
            errors.append(f"{prefix}.operator does not match {operator}")
        dtypes_value = case.get("dtype")
        dtype_valid, case_dtypes = _collect_dtypes(dtypes_value)
        if not dtype_valid or not case_dtypes:
            errors.append(
                f"{prefix}.dtype must list dtype strings and may use null for optional inputs"
            )
        else:
            dtypes.update(case_dtypes)
        valid_shapes, has_concrete = _validate_shapes(case.get("input_shape"))
        if not valid_shapes:
            errors.append(
                f"{prefix}.input_shape must contain positive integer shapes or null optional inputs"
            )
        if has_concrete:
            concrete_shapes += 1
        if isinstance(case.get("input_shape"), list) and any(
            item is None for item in case["input_shape"]
        ):
            optional_shapes += 1
        if not isinstance(case.get("attrs"), dict):
            errors.append(f"{prefix}.attrs must be a mapping")
        value_range = case.get("value_range")
        if (
            not isinstance(value_range, list)
            or not value_range
            or not any(item is not None for item in value_range)
        ):
            errors.append(f"{prefix}.value_range must contain a concrete range or ranges")
        note = case.get("note")
        if not isinstance(note, str) or not note.strip():
            errors.append(f"{prefix}.note must be a non-empty string")
        else:
            lowered = note.casefold()
            if any(marker.casefold() in lowered for marker in BOUNDARY_MARKERS):
                boundary_cases += 1
            if any(marker.casefold() in lowered for marker in NON_ALIGNED_MARKERS):
                non_aligned_cases += 1

    duplicates = sorted({item for item in ids if ids.count(item) > 1 and item is not None})
    if duplicates:
        errors.append(f"case_id values are duplicated: {duplicates}")
    if not cases:
        errors.append("cases.yaml has no cases")
    if not boundary_cases:
        warnings.append("no case note is labelled as a boundary or special-value case")
    if not non_aligned_cases:
        warnings.append("no case note is labelled as a non-aligned or tail case")
    if not concrete_shapes:
        errors.append("cases.yaml has no concrete input shape")
    summary = {
        "count": len(cases),
        "case_ids": ids,
        "dtypes": sorted(dtypes),
        "concrete_shape_cases": concrete_shapes,
        "optional_shape_cases": optional_shapes,
        "boundary_or_special_cases": boundary_cases,
        "non_aligned_or_tail_cases": non_aligned_cases,
    }
    return summary, errors, warnings


def _review_proto(
    contract_root: Path, operator: str
) -> tuple[dict[str, Any], list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    path = contract_root / "proto.yaml"
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        return {}, [f"proto.yaml could not be parsed: {error}"], []
    if not isinstance(document, dict):
        return {}, ["proto.yaml must be a mapping"], []
    for field in ("name", "schema", "inputs", "outputs"):
        if field not in document or document[field] in (None, "", []):
            errors.append(f"proto.yaml missing non-empty {field}")
    name = document.get("name")
    if isinstance(name, str) and _canonical_name(name) != _canonical_name(operator):
        errors.append(f"proto.yaml name does not match {operator}")
    if not isinstance(document.get("inputs"), list) or not isinstance(
        document.get("outputs"), list
    ):
        errors.append("proto.yaml inputs and outputs must be lists")
    desc = contract_root / "desc.md"
    if desc.is_file():
        text = desc.read_text(encoding="utf-8").casefold()
        if not any(marker in text for marker in ("精度", "precision", "tolerance")):
            warnings.append("desc.md does not visibly document a precision or tolerance section")
    return (
        {
            "name": name,
            "schema": document.get("schema"),
            "input_count": len(document.get("inputs", []))
            if isinstance(document.get("inputs"), list)
            else 0,
            "output_count": len(document.get("outputs", []))
            if isinstance(document.get("outputs"), list)
            else 0,
        },
        errors,
        warnings,
    )


def _review_entrypoints(card: dict[str, Any], operator: str) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    reference = card.get("reference") if isinstance(card.get("reference"), dict) else {}
    module_value = reference.get("module")
    entry = reference.get("entry")
    reference_path = None
    if not isinstance(module_value, str) or PLACEHOLDER.search(module_value):
        errors.append("reference.module must be a concrete path")
    else:
        reference_path = _resolve_repo_path(module_value, "reference.module")
        if not reference_path.is_file():
            errors.append(f"reference.module does not exist: {reference_path}")
        elif not isinstance(entry, str) or entry not in _function_names(reference_path):
            errors.append(f"reference entry {entry!r} is missing from {reference_path}")
        if not module_value.startswith("kernel/torch/"):
            errors.append("reference.module must point into kernel/torch")
    if entry != operator:
        errors.append(f"reference.entry must be {operator}")

    route = card.get("route") if isinstance(card.get("route"), dict) else {}
    selected = route.get("selected_backend")
    backend_path = None
    if isinstance(selected, str) and selected in {"ascendc", "triton", "tilelang"}:
        backend_path = ROOT / "kernel" / selected / f"{operator}.py"
        if not backend_path.is_file():
            errors.append(f"selected backend entry does not exist: {backend_path}")
        elif operator not in _function_names(backend_path):
            errors.append(f"selected backend entry {operator} is missing from {backend_path}")
    else:
        errors.append("route.selected_backend must be ascendc, triton, or tilelang")
    validation_backends = route.get("validation_backends")
    if not isinstance(validation_backends, list) or set(validation_backends) != {
        "ascendc",
        "triton",
        "tilelang",
    }:
        errors.append("route.validation_backends must cover ascendc, triton, and tilelang")
    golden_path = None
    contract = card.get("contract") if isinstance(card.get("contract"), dict) else {}
    root_value = contract.get("root")
    if isinstance(root_value, str) and not PLACEHOLDER.search(root_value):
        golden_path = _resolve_repo_path(root_value, "contract.root") / "golden.py"
        if golden_path.is_file() and operator not in _function_names(golden_path):
            errors.append(f"Golden entry {operator} is missing from {golden_path}")
    return {
        "reference_module": str(reference_path) if reference_path else None,
        "reference_entry": entry,
        "selected_backend": selected,
        "selected_backend_module": str(backend_path) if backend_path else None,
        "golden_module": str(golden_path) if golden_path else None,
    }, errors


def _review_gate_readiness(card: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    validation = card.get("validation") if isinstance(card.get("validation"), dict) else {}
    commands = {
        "cpu_command": validation.get("cpu_command"),
        "npu_command": validation.get("npu_command"),
        "package_command": validation.get("package_command"),
    }
    required_fragments = {
        "cpu_command": ("run_contract_gate.py",),
        "npu_command": ("run_npu_benchmark.py", "--validate-first"),
        "package_command": ("build.sh",),
    }
    for field, fragments in required_fragments.items():
        command = commands[field]
        if not isinstance(command, str) or not command.strip():
            errors.append(f"validation.{field} must be a non-empty command")
        elif any(fragment not in command for fragment in fragments):
            errors.append(f"validation.{field} is missing required command fragment")
    holdout = card.get("holdout") if isinstance(card.get("holdout"), dict) else {}
    if holdout.get("enabled") is not True:
        errors.append("holdout.enabled must be true")
    if not _non_empty_string(holdout.get("source")):
        errors.append("holdout.source must identify a non-empty private or generated source")
    artifacts = card.get("artifacts")
    if not _non_empty_string(artifacts):
        errors.append("artifacts must identify the campaign evidence directory")
    return {
        "commands": commands,
        "holdout_enabled": holdout.get("enabled"),
        "holdout_source": holdout.get("source"),
    }, errors


def review(
    card: dict[str, Any], workflow: dict[str, Any], hardware: dict[str, Any], strict: bool
) -> dict[str, Any]:
    from validate_task_card import validate as validate_task_card

    errors, warnings, card_result = validate_task_card(card, workflow, hardware, strict)
    operator = card.get("operator") if isinstance(card.get("operator"), str) else ""
    contract = card.get("contract") if isinstance(card.get("contract"), dict) else {}
    root_value = contract.get("root")
    contract_root = (
        _resolve_repo_path(root_value, "contract.root")
        if isinstance(root_value, str)
        else Path(".")
    )
    workload, workload_errors, workload_warnings = (
        {},
        ["contract.root must be a concrete path"],
        [],
    )
    proto, proto_errors, proto_warnings = ({}, [], [])
    if contract_root.is_dir():
        workload, workload_errors, workload_warnings = _review_cases(contract_root, operator)
        proto, proto_errors, proto_warnings = _review_proto(contract_root, operator)
    errors.extend(workload_errors)
    errors.extend(proto_errors)
    warnings.extend(workload_warnings)
    warnings.extend(proto_warnings)
    entrypoints, entrypoint_errors = _review_entrypoints(card, operator)
    gate_readiness, gate_errors = _review_gate_readiness(card)
    errors.extend(entrypoint_errors)
    errors.extend(gate_errors)
    return {
        "schema_version": 1,
        "review": "task_review",
        "status": "pass" if not errors else "fail",
        "strict": strict,
        "operator": operator,
        "level": card.get("level"),
        "hardware": {
            "soc": hardware.get("soc"),
            "target_hardware": hardware.get("target_hardware"),
        },
        "task_card": card_result,
        "workloads": workload,
        "proto": proto,
        "entrypoints": entrypoints,
        "gate_readiness": gate_readiness,
        "errors": errors,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workflow", default="config/agent_workflow.yaml")
    parser.add_argument("--hardware", default="config/hardware_910c.yaml")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    try:
        from validate_task_card import load_mapping as load_task_card

        from tools.workflow_config import load_hardware_config, load_workflow_config

        card = load_task_card(args.input)
        workflow = load_workflow_config(args.workflow)
        hardware = load_hardware_config(args.hardware)
        result = review(card, workflow, hardware, args.strict)
        from validate_judge import build_judge_definition

        judge = build_judge_definition(args.input)
        result["independent_judge"] = judge
        if judge.get("status") != "pass":
            result["status"] = "fail"
            result["errors"].extend(
                f"independent judge: {error}" for error in judge.get("errors", [])
            )
    except (OSError, ValueError, SyntaxError, yaml.YAMLError) as error:
        result = {
            "schema_version": 1,
            "review": "task_review",
            "status": "fail",
            "errors": [str(error)],
            "warnings": [],
        }
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if result.get("status") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
