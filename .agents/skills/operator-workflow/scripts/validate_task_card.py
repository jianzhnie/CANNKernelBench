"""Validate a CANNKernelBench task card against the immutable task contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.workflow_config import load_hardware_config, load_workflow_config, operator_level

REQUIRED_CONTRACT_FILES = ("desc.md", "proto.yaml", "cases.yaml", "golden.py")


def load_mapping(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"task card must be a mapping: {path}")
    return payload


def contract_digest(contract_root: Path, files: list[str]) -> str:
    digest = hashlib.sha256()
    for relative in files:
        path = contract_root / relative
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def validate(card: dict[str, Any], workflow: dict[str, Any], hardware: dict[str, Any], strict: bool) -> tuple[list[str], list[str], dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []
    required = {"schema_version", "operator", "level", "target_hardware", "soc", "contract", "route", "reference", "validation", "artifacts"}
    for field in sorted(required - card.keys()):
        errors.append(f"missing field: {field}")
    if card.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    if card.get("target_hardware") != hardware["target_hardware"] or card.get("soc") != hardware["soc"]:
        errors.append("task card hardware does not match config/hardware_910c.yaml")
    operator = card.get("operator")
    level = card.get("level")
    if not isinstance(operator, str) or not operator:
        errors.append("operator must be a non-empty string")
    if level not in {"level1", "level2", "level3", "level4", "level5"}:
        errors.append("level must be level1 through level5")
    elif isinstance(operator, str):
        try:
            expected = operator_level(operator)
        except (ImportError, ValueError) as error:
            errors.append(str(error))
        else:
            if expected != level:
                errors.append(f"operator catalog level is {expected}, card declares {level}")

    contract = card.get("contract") if isinstance(card.get("contract"), dict) else {}
    raw_root = contract.get("root")
    contract_root = ROOT / str(raw_root) if isinstance(raw_root, str) and not Path(raw_root).is_absolute() else Path(str(raw_root or ""))
    files = contract.get("files")
    if not isinstance(files, list) or tuple(files) != REQUIRED_CONTRACT_FILES:
        errors.append(f"contract.files must be {list(REQUIRED_CONTRACT_FILES)}")
        files = list(REQUIRED_CONTRACT_FILES)
    if not contract_root.is_dir():
        errors.append(f"contract root does not exist: {contract_root}")
    else:
        for relative in files:
            path = contract_root / str(relative)
            if not path.is_file():
                errors.append(f"contract file does not exist: {path}")
    expected_digest = None
    if contract_root.is_dir() and all((contract_root / str(item)).is_file() for item in files):
        expected_digest = contract_digest(contract_root, [str(item) for item in files])
        supplied_digest = contract.get("content_sha256")
        if supplied_digest in (None, "", "<sha256>"):
            warnings.append("contract.content_sha256 is not populated")
            if strict:
                errors.append("strict mode requires contract.content_sha256")
        elif supplied_digest != expected_digest:
            errors.append("contract.content_sha256 does not match contract files")

    backends = workflow["backends"]["target"]
    route = card.get("route") if isinstance(card.get("route"), dict) else {}
    for field in ("primary_backend", "fallback_backend", "selected_backend"):
        if route.get(field) not in backends:
            errors.append(f"route.{field} must be one of {backends}")
    reference = card.get("reference") if isinstance(card.get("reference"), dict) else {}
    module = reference.get("module")
    if not isinstance(module, str) or "<" in module or ">" in module:
        errors.append("reference.module must be a concrete repository path")
    elif not (ROOT / module).is_file():
        errors.append(f"reference.module does not exist: {ROOT / module}")
    for field, value in card.items():
        if isinstance(value, str) and ("<operator>" in value or "<level>" in value or "<sha256>" in value):
            errors.append(f"unresolved placeholder in {field}")
    result = {"valid": not errors, "operator": operator, "level": level, "contract_sha256": expected_digest, "errors": errors, "warnings": warnings}
    return errors, warnings, result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        card = load_mapping(args.input)
        workflow = load_workflow_config()
        hardware = load_hardware_config()
        errors, _, result = validate(card, workflow, hardware, args.strict)
    except (OSError, ValueError, yaml.YAMLError) as error:
        result = {"valid": False, "errors": [str(error)], "warnings": []}
        errors = [str(error)]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
