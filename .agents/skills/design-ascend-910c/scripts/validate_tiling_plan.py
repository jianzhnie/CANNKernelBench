"""Validate the structured Tiling plan produced by the design Skill."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
CATEGORIES = {
    "reduction",
    "sort",
    "elementwise",
    "broadcast",
    "conversion",
    "matmul",
    "flashattention",
    "scatter",
    "index",
}


def _load_mapping(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"{label} could not be parsed: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a mapping")
    return payload


def _positive(value: Any, label: str, errors: list[str]) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        errors.append(f"{label} must be a finite number")
        return None
    if value <= 0:
        errors.append(f"{label} must be positive")
        return None
    return float(value)


def _non_empty(value: Any, label: str, errors: list[str]) -> bool:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{label} must be a non-empty string")
        return False
    return True


def _expected_hardware(path: Path) -> dict[str, str]:
    payload = _load_mapping(path, "hardware config")
    return {
        "soc": str(payload.get("soc", "")),
        "target_hardware": str(payload.get("target_hardware", "")),
        "architecture": str(payload.get("architecture", "")),
    }


def validate_tiling_plan(
    payload: dict[str, Any], expected_hardware: dict[str, str] | None = None
) -> dict[str, Any]:
    errors: list[str] = []
    checks = {
        "schema": payload.get("schema_version") == 1,
        "category": False,
        "hardware": False,
        "multicore": False,
        "ub": False,
        "buffers": False,
        "branches": False,
        "evidence": False,
    }
    if not checks["schema"]:
        errors.append("schema_version must be 1")
    _non_empty(payload.get("operator"), "operator", errors)
    category = payload.get("category")
    if category not in CATEGORIES:
        errors.append(f"category must be one of {sorted(CATEGORIES)}")
    else:
        checks["category"] = True

    hardware = payload.get("target_hardware")
    if not isinstance(hardware, dict):
        errors.append("target_hardware must be a mapping")
        hardware = {}
    for field in ("soc", "target_hardware", "architecture", "ub_source"):
        _non_empty(hardware.get(field), f"target_hardware.{field}", errors)
    _positive(hardware.get("ub_bytes"), "target_hardware.ub_bytes", errors)
    if expected_hardware:
        for field, expected in expected_hardware.items():
            if expected and hardware.get(field) != expected:
                errors.append(
                    f"target_hardware.{field} mismatch: expected {expected!r}, "
                    f"got {hardware.get(field)!r}"
                )
    if not any(error.startswith("target_hardware") for error in errors):
        checks["hardware"] = True

    multicore = payload.get("multicore")
    if not isinstance(multicore, dict):
        errors.append("multicore must be a mapping")
        multicore = {}
    _non_empty(multicore.get("axis"), "multicore.axis", errors)
    total_work = _positive(multicore.get("total_work"), "multicore.total_work", errors)
    core_count = _positive(multicore.get("core_count"), "multicore.core_count", errors)
    per_core = multicore.get("per_core_work")
    if not isinstance(per_core, list) or not per_core:
        errors.append("multicore.per_core_work must be a non-empty list")
    else:
        values = [
            _positive(value, f"multicore.per_core_work[{index}]", errors)
            for index, value in enumerate(per_core)
        ]
        if core_count is not None and len(per_core) != int(core_count):
            errors.append("multicore.per_core_work length must equal core_count")
        if total_work is not None and all(value is not None for value in values):
            if abs(sum(values) - total_work) > 1e-6:
                errors.append("multicore.per_core_work must sum to total_work")
    _non_empty(multicore.get("tail_policy"), "multicore.tail_policy", errors)
    if not any(error.startswith("multicore") for error in errors):
        checks["multicore"] = True

    ub = payload.get("ub")
    if not isinstance(ub, dict):
        errors.append("ub must be a mapping")
        ub = {}
    for field in ("tile_elements", "alignment_bytes", "budget_bytes", "used_bytes"):
        _positive(ub.get(field), f"ub.{field}", errors)
    _non_empty(ub.get("chunk_formula"), "ub.chunk_formula", errors)
    utilization = _positive(ub.get("utilization"), "ub.utilization", errors)
    budget = ub.get("budget_bytes")
    used = ub.get("used_bytes")
    ub_bytes = hardware.get("ub_bytes")
    if (
        isinstance(budget, (int, float))
        and isinstance(ub_bytes, (int, float))
        and budget > ub_bytes
    ):
        errors.append("ub.budget_bytes must not exceed target_hardware.ub_bytes")
    if isinstance(used, (int, float)) and isinstance(budget, (int, float)) and used > budget:
        errors.append("ub.used_bytes must not exceed ub.budget_bytes")
    if (
        utilization is not None
        and isinstance(used, (int, float))
        and isinstance(budget, (int, float))
        and abs(utilization - used / budget) > 1e-6
    ):
        errors.append("ub.utilization must equal used_bytes / budget_bytes")
    if utilization is not None and utilization > 1.0:
        errors.append("ub.utilization must not exceed 1")
    if not any(error.startswith("ub") for error in errors):
        checks["ub"] = True

    buffers = payload.get("buffers")
    if not isinstance(buffers, list) or not buffers:
        errors.append("buffers must be a non-empty list")
        buffers = []
    for index, buffer in enumerate(buffers):
        if not isinstance(buffer, dict):
            errors.append(f"buffers[{index}] must be a mapping")
            continue
        for field in ("name", "purpose", "life_start", "life_end"):
            _non_empty(buffer.get(field), f"buffers[{index}].{field}", errors)
        _positive(buffer.get("bytes"), f"buffers[{index}].bytes", errors)
    if not any(error.startswith("buffers") for error in errors):
        checks["buffers"] = True

    branches = payload.get("branches")
    if not isinstance(branches, list) or not branches:
        errors.append("branches must be a non-empty list")
        branches = []
    for index, branch in enumerate(branches):
        if not isinstance(branch, dict):
            errors.append(f"branches[{index}] must be a mapping")
            continue
        for field in ("condition", "route"):
            _non_empty(branch.get(field), f"branches[{index}].{field}", errors)
        cases = branch.get("cases")
        if not isinstance(cases, list) or not cases or not all(
            isinstance(case, str) and case.strip() for case in cases
        ):
            errors.append(f"branches[{index}].cases must be a non-empty list of names")
    if not any(error.startswith("branches") for error in errors):
        checks["branches"] = True

    evidence = payload.get("evidence_files")
    if not isinstance(evidence, list) or not evidence or not all(
        isinstance(item, str) and item.strip() for item in evidence
    ):
        errors.append("evidence_files must be a non-empty list of paths")
    else:
        checks["evidence"] = True
    if category == "reduction":
        reduction = payload.get("reduction")
        if not isinstance(reduction, dict):
            errors.append("reduction category requires a reduction mapping")
        else:
            _non_empty(reduction.get("axis"), "reduction.axis", errors)
            _non_empty(reduction.get("partial_merge"), "reduction.partial_merge", errors)

    return {
        "schema_version": 1,
        "status": "pass" if not errors else "fail",
        "operator": payload.get("operator"),
        "category": category,
        "checks": checks,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--hardware-config", default=str(ROOT / "config/hardware_910c.yaml"), type=Path
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        report = validate_tiling_plan(
            _load_mapping(args.input, "tiling plan"), _expected_hardware(args.hardware_config)
        )
    except (OSError, ValueError, yaml.YAMLError) as error:
        report = {"schema_version": 1, "status": "fail", "errors": [str(error)]}
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report.get("status") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
