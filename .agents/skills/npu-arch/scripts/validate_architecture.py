#!/usr/bin/env python3
"""Validate a fail-closed Ascend architecture identity report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_HARDWARE = ROOT / "config" / "hardware_910c.yaml"

FAMILY_MAPPING = {
    ("A2", "910c"): {
        "npu_arch": "DAV_2201",
        "npu_arch_value": 2201,
        "arch_directory": "arch22",
        "arch_token": "dav-c220",
        "compile_macro": "__NPU_ARCH__=2201",
    },
    ("A3", "910c"): {
        "npu_arch": "DAV_2201",
        "npu_arch_value": 2201,
        "arch_directory": "arch22",
        "arch_token": "dav-c220",
        "compile_macro": "__NPU_ARCH__=2201",
    },
    ("A5", "950"): {
        "npu_arch": "DAV_3510",
        "npu_arch_value": 3510,
        "arch_directory": "arch35",
        "arch_token": "dav-c310",
        "compile_macro": "__NPU_ARCH__=3510",
    },
}


def _load(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a mapping: {path}")
    return payload


def validate(hardware: dict[str, Any], identity: dict[str, Any] | None) -> dict[str, Any]:
    architecture = hardware.get("architecture")
    target = hardware.get("target_hardware")
    expected = FAMILY_MAPPING.get((architecture, target))
    checks: list[dict[str, Any]] = []
    errors: list[str] = []

    if expected is None:
        errors.append(
            f"unknown architecture mapping: architecture={architecture!r}, target={target!r}"
        )
    else:
        checks.append({"name": "hardware_mapping", "passed": True, "expected": expected})

    observed = identity or {}
    warnings: list[str] = []
    if not observed:
        warnings.append(
            "runtime identity was not supplied; result covers only hardware family mapping"
        )
    if observed:
        for field in ("soc", "target_hardware", "architecture"):
            if field in observed and observed[field] != hardware.get(field):
                errors.append(f"{field} does not match hardware config")
        runtime_query = observed.get("runtime_query")
        runtime_values = runtime_query if isinstance(runtime_query, dict) else {}
        observed_arch = observed.get("npu_arch", runtime_values.get("cur_npu_arch"))
        observed_soc = observed.get("soc_version", runtime_values.get("soc_version"))
        if observed_arch in {"DAV_RESV", "RESERVED_VERSION", "unknown", None}:
            errors.append("runtime architecture is reserved or unknown")
        if observed_soc in {"RESERVED_VERSION", "unknown", None}:
            errors.append("runtime SoC version is reserved or unknown")
        if expected:
            for field, value in expected.items():
                if field in observed and observed[field] != value:
                    errors.append(f"{field} mismatch: expected {value!r}, got {observed[field]!r}")
        for field in ("core_num_aic", "core_num_aiv", "core_mem_size"):
            if (
                field in observed
                and isinstance(observed[field], (int, float))
                and observed[field] <= 0
            ):
                errors.append(f"{field} must be positive when present")
        checks.append(
            {"name": "observed_identity", "passed": not errors, "fields": sorted(observed)}
        )

    result = {
        "status": "pass" if not errors else "fail",
        "fail_closed": True,
        "hardware": {key: hardware.get(key) for key in ("soc", "target_hardware", "architecture")},
        "expected_mapping": expected,
        "observed_identity": observed,
        "evidence_mode": "runtime_identity" if observed else "hardware_family_mapping",
        "warnings": warnings,
        "checks": checks,
        "errors": errors,
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware-config", default=str(DEFAULT_HARDWARE))
    parser.add_argument("--input", help="optional runtime identity YAML or JSON")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    hardware = _load(Path(args.hardware_config))
    identity = _load(Path(args.input)) if args.input else None
    result = validate(hardware, identity)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
