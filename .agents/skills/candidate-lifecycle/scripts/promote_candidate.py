"""Evaluate a candidate manifest and write an auditable promotion decision."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rsi.candidate_evolution import (  # noqa: E402
    validate_decision_lineage,
    validate_placeholder_ledger,
)
from tools.workflow_config import load_hardware_config, load_workflow_config  # noqa: E402


def load_mapping(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"candidate manifest must be a mapping: {path}")
    return payload


def evaluate(
    candidate: dict[str, Any],
    workflow: dict[str, Any],
    hardware: dict[str, Any],
    *,
    manifest_path: Path | None = None,
) -> tuple[str, list[str]]:
    policy = workflow["promotion"]
    errors: list[str] = []
    gates = candidate.get("gates", {})
    for gate in ("compile_pass", "runtime_pass", "precision_pass", "package_pass"):
        if policy.get(f"required_{gate}", True) and gates.get(gate) is not True:
            errors.append(f"gate failed: {gate}")
    candidate_root = manifest_path.parent if manifest_path else Path.cwd()
    required_evidence = (
        ("require_execution_identity", "execution_identity_pass", "execution_identity"),
        ("require_performance_acceptance", "performance_acceptance_pass", "performance_acceptance"),
        ("require_profile_evidence", "profile_evidence_pass", "profile_evidence"),
    )
    artifacts = candidate.get("artifacts")
    for policy_key, gate_key, artifact_key in required_evidence:
        if not policy.get(policy_key, False):
            continue
        if gates.get(gate_key) is not True:
            errors.append(f"gate failed: {gate_key}")
        artifact_path = artifacts.get(artifact_key) if isinstance(artifacts, dict) else None
        if not isinstance(artifact_path, str) or not artifact_path.strip() or "<" in artifact_path:
            errors.append(f"artifact is required: {artifact_key}")
            continue
        resolved_artifact = Path(artifact_path)
        if not resolved_artifact.is_absolute():
            resolved_artifact = candidate_root / resolved_artifact
        if not resolved_artifact.is_file():
            errors.append(f"artifact does not exist: {artifact_key}: {resolved_artifact}")
    if (
        candidate.get("soc") != hardware["soc"]
        or candidate.get("target_hardware") != hardware["target_hardware"]
    ):
        errors.append("candidate hardware does not match the configured 910C profile")
    if policy.get("require_no_regression", True) and candidate.get("no_regression") is not True:
        errors.append("no_regression is not true")
    if policy.get("require_profile_evidence", True) and not candidate.get("profile_reports"):
        errors.append("profile_reports is empty")
    repetitions = int(candidate.get("repeated_runs", 0))
    if repetitions < int(policy.get("repeated_runs", 3)):
        errors.append(f"repeated_runs must be >= {policy.get('repeated_runs', 3)}")
    cv = candidate.get("coefficient_of_variation")
    if cv is None or float(cv) > float(policy.get("max_coefficient_of_variation", 0.05)):
        errors.append("coefficient_of_variation exceeds the promotion limit")
    lineage = candidate.get("lineage")
    if isinstance(lineage, dict):
        lineage_errors = validate_decision_lineage(lineage)
        errors.extend(f"lineage: {error}" for error in lineage_errors)
        if lineage.get("state") != "KEEP_PATCH":
            errors.append("lineage state must be KEEP_PATCH for promotion")
    placeholder_path = artifacts.get("placeholder_ledger") if isinstance(artifacts, dict) else None
    if isinstance(placeholder_path, str) and placeholder_path and "<" not in placeholder_path:
        ledger_path = Path(placeholder_path)
        if not ledger_path.is_absolute():
            ledger_path = candidate_root / ledger_path
        if not ledger_path.is_file():
            errors.append(f"placeholder ledger does not exist: {ledger_path}")
        else:
            try:
                ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
                entries = ledger.get("entries") if isinstance(ledger, dict) else ledger
                if not isinstance(entries, list):
                    raise ValueError("placeholder ledger must contain an entries list")
                result = validate_placeholder_ledger(entries)
                if result["promotion_blocked"]:
                    errors.append("open or invalid placeholder ledger blocks promotion")
            except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
                errors.append(f"placeholder ledger could not be validated: {error}")
    return ("PROMOTED" if not errors else "DISCARDED"), errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workflow", default="config/agent_workflow.yaml")
    parser.add_argument("--hardware", default="config/hardware_910c.yaml")
    args = parser.parse_args(argv)
    try:
        candidate = load_mapping(args.candidate)
        workflow = load_workflow_config(args.workflow)
        hardware = load_hardware_config(args.hardware)
        state, errors = evaluate(candidate, workflow, hardware, manifest_path=args.candidate)
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"promotion evaluation failed: {error}", file=sys.stderr)
        return 2
    decision = {
        "schema_version": 1,
        "decided_at": datetime.now(timezone.utc).isoformat(),
        "candidate_id": candidate.get("candidate_id"),
        "operator": candidate.get("operator"),
        "state": state,
        "errors": errors,
        "source_commit": candidate.get("commit"),
        "hardware": {"soc": hardware["soc"], "target_hardware": hardware["target_hardware"]},
    }
    output = args.output or args.candidate.with_name(f"{args.candidate.stem}.decision.yaml")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump(decision, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    if state == "PROMOTED":
        args.candidate.parent.mkdir(parents=True, exist_ok=True)
        args.candidate.with_name("PROMOTED").write_text(
            decision["decided_at"] + "\n", encoding="utf-8"
        )
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return 0 if state == "PROMOTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
