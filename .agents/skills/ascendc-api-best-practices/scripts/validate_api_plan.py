#!/usr/bin/env python3
"""Validate an Ascend C API plan against the 910C hardware contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

FORBIDDEN_910C = (
    "NDDMA",
    "LoadData2DParamsV2",
    "LoadData2DMxParams",
    "RegBase",
    "DIST_BRC",
    "FixpipeParamsArch3510",
    "DAV_3510",
    "arch35",
)
REQUIRED_FIELDS = (
    "name",
    "side",
    "doc_reference",
    "signature_verified",
    "restriction_verified",
    "architecture_verified",
    "compile_smoke",
    "precision_case",
    "evidence",
)


def _load(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a mapping: {path}")
    return payload


def validate(plan: dict[str, Any], hardware: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    checks: list[dict[str, Any]] = []
    for field in ("target_hardware", "soc"):
        if plan.get(field) != hardware.get(field):
            errors.append(f"{field} must match hardware config")
    if plan.get("cann_version") != hardware.get("cann_version"):
        errors.append("cann_version must match hardware config")
    if plan.get("arch_token") != "dav-c220":
        errors.append("910C API plan must use arch_token=dav-c220")
    apis = plan.get("apis")
    if not isinstance(apis, list) or not apis:
        errors.append("apis must be a non-empty list")
        apis = []
    for index, item in enumerate(apis):
        if not isinstance(item, dict):
            errors.append(f"apis[{index}] must be a mapping")
            continue
        missing = [field for field in REQUIRED_FIELDS if field not in item]
        if missing:
            errors.append(f"apis[{index}] missing fields: {', '.join(missing)}")
        if item.get("side") not in {"host", "kernel", "mixed"}:
            errors.append(f"apis[{index}].side must be host, kernel, or mixed")
        for field in ("signature_verified", "restriction_verified", "architecture_verified"):
            if item.get(field) is not True:
                errors.append(f"apis[{index}].{field} must be true")
        if not isinstance(item.get("evidence"), list) or not item.get("evidence"):
            errors.append(f"apis[{index}].evidence must be non-empty")
        name = str(item.get("name", ""))
        forbidden = [token for token in FORBIDDEN_910C if token.casefold() in name.casefold()]
        if forbidden:
            errors.append(
                f"apis[{index}] uses forbidden 910C API or feature: {', '.join(forbidden)}"
            )
        checks.append(
            {
                "index": index,
                "name": name,
                "passed": not any(f"apis[{index}]" in error for error in errors),
            }
        )
    result = {
        "status": "pass" if not errors else "fail",
        "hardware": {key: hardware.get(key) for key in ("soc", "target_hardware", "cann_version")},
        "api_count": len(apis),
        "checks": checks,
        "errors": errors,
        "fail_closed": True,
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--hardware-config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    result = validate(_load(Path(args.input)), _load(Path(args.hardware_config)))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
