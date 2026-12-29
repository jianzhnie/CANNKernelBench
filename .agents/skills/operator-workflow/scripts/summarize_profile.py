"""Validate a 910C profile report and emit a compact gate summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.workflow_config import load_hardware_config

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


def load_report(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("profile report must be a mapping")
    return payload


def summarize(payload: dict[str, Any], hardware: dict[str, Any], strict: bool) -> dict[str, Any]:
    missing = sorted(REQUIRED_FIELDS - payload.keys())
    timing = payload.get("timing") if isinstance(payload.get("timing"), dict) else {}
    profile = payload.get("profile") if isinstance(payload.get("profile"), dict) else {}
    missing_timing = sorted(TIMING_FIELDS - timing.keys())
    missing_profile = sorted(PROFILE_FIELDS - profile.keys())
    errors: list[str] = []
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
        "gates": {
            "compile_pass": payload.get("compile_pass") is True,
            "runtime_pass": payload.get("runtime_pass") is True,
            "precision_pass": payload.get("precision_pass") is True,
        },
        "timing": timing,
        "bottleneck": payload.get("bottleneck", "unknown"),
        "errors": errors,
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
