"""Build and validate an independent, machine-readable task judge.

The judge is deliberately independent from a candidate implementation.  It
reads the frozen task contract, the Golden entry point, and a task card.  A
calibration file can be supplied after execution to freeze the observed error
against the reference.  No NPU or candidate code is imported by this script.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
CONTRACT_FILES = ("desc.md", "proto.yaml", "cases.yaml", "golden.py")
PLACEHOLDER = re.compile(r"<[^>]+>")


def _repo_path(value: str, field: str) -> Path:
    path = Path(value)
    resolved = (path if path.is_absolute() else ROOT / path).resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError(f"{field} must stay inside the repository: {value}") from error
    return resolved


def _digest_contract(contract_root: Path) -> str:
    digest = hashlib.sha256()
    for name in CONTRACT_FILES:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update((contract_root / name).read_bytes())
    return digest.hexdigest()


def _functions(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _load_mapping(path: Path, label: str) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"{label} could not be parsed: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _proto_signature(proto: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    inputs = proto.get("inputs")
    outputs = proto.get("outputs")
    if not isinstance(inputs, list) or not inputs:
        errors.append("proto.inputs must be a non-empty list")
        inputs = []
    if not isinstance(outputs, list) or not outputs:
        errors.append("proto.outputs must be a non-empty list")
        outputs = []

    def normalize(items: list[Any], label: str) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        names: set[str] = set()
        for index, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                errors.append(f"proto.{label}[{index}] must be a mapping")
                continue
            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                errors.append(f"proto.{label}[{index}].name must be non-empty")
                continue
            if name in names:
                errors.append(f"proto.{label} contains duplicate name {name!r}")
            names.add(name)
            dtype = item.get("dtype")
            if not isinstance(dtype, (str, list)) or (isinstance(dtype, list) and not dtype):
                errors.append(f"proto.{label}[{index}].dtype must be a string or non-empty list")
            normalized.append(
                {
                    "name": name,
                    "dtype": dtype,
                    "shape": item.get("shape"),
                    "dtype_relation": item.get("dtype_relation"),
                }
            )
        return normalized

    signature = {
        "inputs": normalize(inputs, "inputs"),
        "outputs": normalize(outputs, "outputs"),
    }
    signature["input_count"] = len(signature["inputs"])
    signature["output_count"] = len(signature["outputs"])
    return signature, errors


def _validate_calibration(
    calibration: Any, case_ids: list[int], signature: dict[str, Any]
) -> list[str]:
    errors: list[str] = []
    if not isinstance(calibration, dict):
        return ["calibration must be a mapping"]
    if calibration.get("status") != "pass":
        errors.append("calibration.status must be 'pass'")
    rows = calibration.get("rows")
    if not isinstance(rows, list) or not rows:
        return errors + ["calibration.rows must be a non-empty list"]
    seen: set[int] = set()
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            errors.append(f"calibration.rows[{index}] must be a mapping")
            continue
        case_id = row.get("case_id")
        if (
            not isinstance(case_id, int)
            or isinstance(case_id, bool)
            or case_id not in case_ids
        ):
            errors.append(f"calibration.rows[{index}].case_id is not an official case")
        elif case_id in seen:
            errors.append(f"calibration contains duplicate case_id {case_id}")
        else:
            seen.add(case_id)
        for field in ("max_abs_error", "max_relative_error", "tolerance"):
            value = row.get(field)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                errors.append(f"calibration.rows[{index}].{field} must be finite")
        if all(
            field in row and isinstance(row[field], (int, float))
            for field in ("max_relative_error", "tolerance")
        ):
            if row["max_relative_error"] > row["tolerance"]:
                errors.append(f"calibration case {case_id} exceeds tolerance")
        output_count = row.get("output_count", signature["output_count"])
        if output_count != signature["output_count"]:
            errors.append(f"calibration case {case_id} output_count does not match proto")
    missing = sorted(set(case_ids) - seen)
    if missing:
        errors.append(f"calibration is missing official cases: {missing}")
    return errors


def build_judge_definition(
    card_path: Path, calibration: dict[str, Any] | None = None, require_calibration: bool = False
) -> dict[str, Any]:
    """Build a judge definition and return a report suitable for a gate artifact."""

    card = _load_mapping(card_path, "task card")
    errors: list[str] = []
    warnings: list[str] = []
    operator = card.get("operator")
    if not isinstance(operator, str) or not operator.strip() or PLACEHOLDER.search(operator):
        errors.append("task card operator must be concrete")
        operator = str(operator or "")
    contract = card.get("contract") if isinstance(card.get("contract"), dict) else {}
    root_value = contract.get("root")
    if not isinstance(root_value, str):
        errors.append("task card contract.root must be a path")
        contract_root = ROOT
    else:
        try:
            contract_root = _repo_path(root_value, "contract.root")
        except ValueError as error:
            errors.append(str(error))
            contract_root = ROOT
    missing = [name for name in CONTRACT_FILES if not (contract_root / name).is_file()]
    if missing:
        errors.append(f"task contract is missing files: {missing}")

    proto: dict[str, Any] = {}
    cases: list[dict[str, Any]] = []
    signature = {"inputs": [], "outputs": [], "input_count": 0, "output_count": 0}
    if not missing:
        proto = _load_mapping(contract_root / "proto.yaml", "proto.yaml")
        signature, proto_errors = _proto_signature(proto)
        errors.extend(proto_errors)
        case_document = _load_mapping(contract_root / "cases.yaml", "cases.yaml")
        raw_cases = case_document.get("cases")
        if not isinstance(raw_cases, list) or not raw_cases:
            errors.append("cases.yaml must contain a non-empty cases list")
        else:
            cases = [case for case in raw_cases if isinstance(case, dict)]
            if len(cases) != len(raw_cases):
                errors.append("cases.yaml contains a non-mapping case")
        case_ids = [case.get("case_id") for case in cases]
        valid_ids = [
            value
            for value in case_ids
            if isinstance(value, int) and not isinstance(value, bool)
        ]
        if len(valid_ids) != len(case_ids) or len(set(valid_ids)) != len(valid_ids):
            errors.append("cases.yaml case_id values must be unique positive integers")
        if len(valid_ids) < 3:
            errors.append("independent judge requires at least three official input groups")
    else:
        case_ids = []

    golden_path = contract_root / "golden.py"
    if golden_path.is_file():
        try:
            golden_functions = _functions(golden_path)
            if operator not in golden_functions:
                errors.append(f"golden entry {operator!r} is missing from {golden_path}")
        except (OSError, SyntaxError) as error:
            errors.append(f"golden.py could not be inspected: {error}")

    reference = card.get("reference") if isinstance(card.get("reference"), dict) else {}
    reference_module = reference.get("module")
    reference_entry = reference.get("entry")
    if not isinstance(reference_module, str) or PLACEHOLDER.search(reference_module):
        errors.append("task card reference.module must be concrete")
    else:
        try:
            reference_path = _repo_path(reference_module, "reference.module")
            if not reference_path.is_file():
                errors.append(f"reference module does not exist: {reference_path}")
            elif (
                not isinstance(reference_entry, str)
                or reference_entry not in _functions(reference_path)
            ):
                errors.append(
                    f"reference entry {reference_entry!r} is missing from {reference_path}"
                )
        except (OSError, SyntaxError, ValueError) as error:
            errors.append(f"reference module could not be inspected: {error}")

    contract_digest = None
    if not missing:
        try:
            contract_digest = _digest_contract(contract_root)
        except OSError as error:
            errors.append(f"contract digest could not be computed: {error}")
    expected_digest = contract.get("content_sha256")
    if isinstance(expected_digest, str) and contract_digest and expected_digest != contract_digest:
        errors.append("task card contract.content_sha256 does not match the frozen task contract")
    elif not isinstance(expected_digest, str) or not expected_digest.strip():
        warnings.append("task card has no contract.content_sha256")

    calibration_status = "not_run"
    if calibration is not None:
        calibration_errors = _validate_calibration(calibration, case_ids, signature)
        errors.extend(calibration_errors)
        calibration_status = "pass" if not calibration_errors else "fail"
    elif require_calibration:
        errors.append("independent judge calibration is required")
        calibration_status = "missing"
    report = {
        "schema_version": 1,
        "status": "pass" if not errors else "fail",
        "operator": operator,
        "contract": {
            "root": str(contract_root.relative_to(ROOT)),
            "content_sha256": contract_digest,
        },
        "judge": {
            "source": "CANNKernelBench independent judge",
            "version": 1,
            "official_case_count": len(cases),
            "case_ids": case_ids,
            "signature": signature,
            "reference_module": reference_module,
            "reference_entry": reference_entry,
            "calibration": {"status": calibration_status},
        },
        "errors": errors,
        "warnings": warnings,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-card", required=True, type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--require-calibration", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    calibration = None
    if args.calibration:
        try:
            calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            payload = {"status": "fail", "errors": [f"calibration could not be read: {error}"]}
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 1
    try:
        report = build_judge_definition(args.task_card, calibration, args.require_calibration)
    except (OSError, ValueError, yaml.YAMLError) as error:
        report = {"status": "fail", "errors": [str(error)]}
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report.get("status") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
