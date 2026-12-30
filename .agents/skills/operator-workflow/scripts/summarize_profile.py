"""Validate a 910C profile report and emit a compact gate summary."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED_FIELDS = {
    "run_id",
    "operator",
    "case_id",
    "soc",
    "target_hardware",
    "cann",
    "commit",
    "compile_pass",
    "runtime_pass",
    "precision_pass",
    "timing",
    "profile",
}
TIMING_FIELDS = {"warmup", "iterations", "median_us", "p10_us", "p90_us", "std_us"}
PROFILE_FIELDS = {
    "mte2_utilization",
    "mte3_utilization",
    "vector_utilization",
    "cube_utilization",
    "ub_usage_bytes",
    "block_dim",
    "synchronization_wait",
}
LADDER_STAGES = ("theoretical", "reachable", "current")
STOP_STATUSES = {"open", "closed_by_evidence", "decision", "noise_floor"}


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_report(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("profile report must be a mapping")
    return payload


def validate_performance_ladder(
    payload: dict[str, Any], strict: bool
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Validate the theoretical -> reachable -> current latency evidence."""

    errors: list[str] = []
    warnings: list[str] = []
    ladder = payload.get("performance_ladder")
    if not isinstance(ladder, dict):
        message = "performance_ladder is missing"
        if strict:
            errors.append(message)
        else:
            warnings.append(message)
        return errors, warnings, {}
    if ladder.get("unit", "us") != "us":
        errors.append("performance_ladder.unit must be us")

    stages: dict[str, dict[str, Any]] = {}
    for stage in LADDER_STAGES:
        value = ladder.get(stage)
        if not isinstance(value, dict):
            errors.append(f"performance_ladder.{stage} must be a mapping")
            continue
        stages[stage] = value
        latency = value.get("latency_us")
        if not _finite_number(latency) or latency <= 0:
            errors.append(f"performance_ladder.{stage}.latency_us must be a positive number")
        basis = value.get("basis")
        if not isinstance(basis, str) or not basis.strip() or "<" in basis or ">" in basis:
            errors.append(f"performance_ladder.{stage}.basis must explain the measured bound")
        evidence = value.get("evidence_files")
        if (
            not isinstance(evidence, list)
            or not evidence
            or any(
                not isinstance(item, str) or not item.strip() or "<" in item or ">" in item
                for item in evidence
            )
        ):
            errors.append(f"performance_ladder.{stage}.evidence_files must be a non-empty list")
    reachable = stages.get("reachable", {})
    costs = reachable.get("unavoidable_costs")
    if not isinstance(costs, list) or not costs:
        errors.append(
            "performance_ladder.reachable.unavoidable_costs must list measured structural costs"
        )

    current = stages.get("current", {})
    candidate = current.get("candidate")
    if (
        not isinstance(candidate, str)
        or not candidate.strip()
        or "<" in candidate
        or ">" in candidate
    ):
        errors.append("performance_ladder.current.candidate must identify the candidate")

    gap = ladder.get("gap")
    if not isinstance(gap, dict):
        errors.append("performance_ladder.gap must be a mapping")
        gap = {}
    gap_value = gap.get("current_minus_reachable_us")
    if not _finite_number(gap_value) or gap_value < 0:
        errors.append("performance_ladder.gap.current_minus_reachable_us must be non-negative")
    attribution = gap.get("attribution")
    if (
        not isinstance(attribution, list)
        or not attribution
        or any(not isinstance(item, (str, dict)) for item in attribution)
    ):
        errors.append("performance_ladder.gap.attribution must contain named causes")

    stop = ladder.get("stop")
    if not isinstance(stop, dict):
        errors.append("performance_ladder.stop must be a mapping")
        stop = {}
    status = stop.get("status")
    if status not in STOP_STATUSES:
        errors.append(f"performance_ladder.stop.status must be one of {sorted(STOP_STATUSES)}")
    reason = stop.get("reason")
    if not isinstance(reason, str) or not reason.strip() or "<" in reason or ">" in reason:
        errors.append(
            "performance_ladder.stop.reason must explain the next action or stop decision"
        )

    latencies = [stages.get(stage, {}).get("latency_us") for stage in LADDER_STAGES]
    if all(_finite_number(value) for value in latencies):
        theoretical, reachable_latency, current_latency = latencies
        if not theoretical <= reachable_latency <= current_latency:
            errors.append(
                "performance_ladder latency order must be theoretical <= reachable <= current"
            )
        if (
            _finite_number(gap_value)
            and abs(gap_value - (current_latency - reachable_latency)) > 1e-6
        ):
            errors.append("performance_ladder gap does not match current minus reachable latency")

    normalized = {
        "unit": ladder.get("unit", "us"),
        "theoretical_latency_us": stages.get("theoretical", {}).get("latency_us"),
        "reachable_latency_us": stages.get("reachable", {}).get("latency_us"),
        "current_latency_us": stages.get("current", {}).get("latency_us"),
        "gap_current_minus_reachable_us": gap.get("current_minus_reachable_us"),
        "stop_status": stop.get("status"),
    }
    return errors, warnings, normalized


def summarize(payload: dict[str, Any], hardware: dict[str, Any], strict: bool) -> dict[str, Any]:
    missing = sorted(REQUIRED_FIELDS - payload.keys())
    timing = payload.get("timing") if isinstance(payload.get("timing"), dict) else {}
    profile = payload.get("profile") if isinstance(payload.get("profile"), dict) else {}
    missing_timing = sorted(TIMING_FIELDS - timing.keys())
    missing_profile = sorted(PROFILE_FIELDS - profile.keys())
    errors: list[str] = []
    warnings: list[str] = []
    if missing:
        errors.append(f"missing fields: {', '.join(missing)}")
    if missing_timing:
        errors.append(f"missing timing fields: {', '.join(missing_timing)}")
    if missing_profile:
        errors.append(f"missing profile fields: {', '.join(missing_profile)}")
    if payload.get("soc") != hardware["soc"]:
        errors.append(f"soc mismatch: {payload.get('soc')} != {hardware['soc']}")
    if payload.get("target_hardware") != hardware["target_hardware"]:
        errors.append("target_hardware mismatch")
    for field in PROFILE_FIELDS:
        value = profile.get(field)
        if value is not None and not isinstance(value, (int, float)):
            errors.append(f"profile.{field} must be numeric or null")
    if strict and payload.get("commit") in {None, "", "<git-sha>"}:
        errors.append("commit must identify the candidate revision")
    ladder_errors, ladder_warnings, ladder = validate_performance_ladder(payload, strict)
    errors.extend(ladder_errors)
    warnings.extend(ladder_warnings)
    result = {
        "schema_version": 1,
        "run_id": payload.get("run_id"),
        "operator": payload.get("operator"),
        "case_id": payload.get("case_id"),
        "hardware": {
            "soc": payload.get("soc"),
            "target_hardware": payload.get("target_hardware"),
            "cann": payload.get("cann"),
        },
        "execution": payload.get("execution", {}),
        "gates": {
            "compile_pass": payload.get("compile_pass") is True,
            "runtime_pass": payload.get("runtime_pass") is True,
            "precision_pass": payload.get("precision_pass") is True,
        },
        "timing": timing,
        "bottleneck": payload.get("bottleneck", "unknown"),
        "performance_ladder": ladder,
        "errors": errors,
        "warnings": warnings,
        "valid": not errors,
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", default="config/hardware_910c.yaml")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    try:
        from tools.workflow_config import load_hardware_config

        hardware = load_hardware_config(args.config)
        result = summarize(load_report(args.input), hardware, args.strict)
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"profile validation failed: {error}", file=sys.stderr)
        return 2
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
