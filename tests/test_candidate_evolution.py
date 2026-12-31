"""Regression tests for candidate lineage and campaign control policy."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from tools.rsi.candidate_evolution import (
    consecutive_bundle_failures,
    failure_policy,
    price_lever,
    snapshot_digest,
    validate_decision_lineage,
    validate_lever_pricing,
    validate_lineage,
    validate_placeholder_ledger,
    validate_resume_snapshot,
    write_resume_snapshot,
)
from tools.workflow_config import load_hardware_config, load_workflow_config

ROOT = Path(__file__).parents[1]


def test_resume_snapshot_detects_frozen_input_changes(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text("version: 1\n", encoding="utf-8")
    snapshot = tmp_path / "resume.json"
    payload = write_resume_snapshot(snapshot, [frozen], root=tmp_path, metadata={"commit": "abc"})

    result = validate_resume_snapshot(payload, root=tmp_path, expected_metadata={"commit": "abc"})
    assert result["valid"] is True
    assert result["actual_digest"] == snapshot_digest([frozen], root=tmp_path)

    frozen.write_text("version: 2\n", encoding="utf-8")
    result = validate_resume_snapshot(payload, root=tmp_path)
    assert result["valid"] is False
    assert "frozen input digest changed since campaign creation" in result["errors"]


def test_resume_snapshot_ignores_runtime_caches(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    source = frozen / "config.yaml"
    source.write_text("version: 1\n", encoding="utf-8")
    cache = frozen / "__pycache__"
    cache.mkdir()
    (cache / "config.cpython-312.pyc").write_bytes(b"cache-one")
    first = snapshot_digest([frozen], root=tmp_path)
    (cache / "config.cpython-312.pyc").write_bytes(b"cache-two")
    assert snapshot_digest([frozen], root=tmp_path) == first


def test_lineage_requires_valid_dependencies_and_rollback_reason() -> None:
    records = [
        {
            "decision_id": "D0.0",
            "lever_id": "baseline",
            "state": "KEEP_PATCH",
            "outcome": "reference",
        },
        {
            "decision_id": "D0.1",
            "lever_id": "tiling",
            "state": "REVERT_PATCH",
            "depends_on": ["D0.0"],
            "rollback_reason": "precision regression",
        },
    ]
    assert validate_lineage(records) == []
    assert validate_decision_lineage(
        {"decision_id": "D0.2", "lever_id": "x", "state": "REVERT_PATCH"}
    )
    assert validate_lineage([{**records[0], "depends_on": ["D9"]}])
    cyclic = [
        {"decision_id": "D1", "lever_id": "a", "state": "PENDING", "depends_on": ["D2"]},
        {"decision_id": "D2", "lever_id": "b", "state": "PENDING", "depends_on": ["D1"]},
    ]
    assert any("cycle" in error for error in validate_lineage(cyclic))


def test_failure_policy_blocks_unchanged_bundle_after_two_failures() -> None:
    history = [
        {"bundle_id": "sync+tiling", "status": "FAILED"},
        {"bundle_id": "sync+tiling", "status": "RUNTIME_FAILED"},
    ]
    assert consecutive_bundle_failures(history, "sync+tiling") == 2
    policy = failure_policy(history, bundle_id="sync+tiling", threshold=2)
    assert policy["requires_unbundle"] is True
    assert policy["retry_allowed"] is False
    assert policy["placeholder_required"] is True


def test_placeholder_ledger_blocks_promotion_until_restored() -> None:
    open_ledger = validate_placeholder_ledger(
        [{"placeholder_id": "P1", "state": "OPEN", "decision": "replace sync bundle"}]
    )
    assert open_ledger["valid"] is True
    assert open_ledger["promotion_blocked"] is True

    restored = validate_placeholder_ledger(
        [{"placeholder_id": "P1", "state": "RESTORED", "restored_at": "2026-12-29T00:00:00Z"}]
    )
    assert restored["valid"] is True
    assert restored["promotion_blocked"] is False


def test_lever_pricing_is_bounded_to_one_locked_npu() -> None:
    payload = {
        "schema_version": 1,
        "device_lock": True,
        "device": "npu:0",
        "trial_count": 3,
        "levers": [
            {
                "lever_id": "tiling",
                "baseline_us": 10,
                "add_one_us": 8,
                "remove_one_us": 11,
                "all_on_us": 7,
            }
        ],
    }
    assert validate_lever_pricing(payload, max_trials=3) == []
    priced = price_lever(payload["levers"][0])
    assert priced["add_one_speedup"] == 1.25
    assert priced["all_on_speedup"] > priced["add_one_speedup"]
    payload["trial_count"] = 4
    assert validate_lever_pricing(payload, max_trials=3)


def test_resume_cli_snapshot_is_json(tmp_path: Path) -> None:
    frozen = tmp_path / "input.txt"
    frozen.write_text("hello\n", encoding="utf-8")
    output = tmp_path / "snapshot.json"
    write_resume_snapshot(output, [frozen], root=tmp_path)
    assert json.loads(output.read_text(encoding="utf-8"))["schema_version"] == 1


def test_promotion_blocks_open_placeholder_ledger(tmp_path: Path) -> None:
    script_path = (
        ROOT / ".agents" / "skills" / "candidate-lifecycle" / "scripts" / "promote_candidate.py"
    )
    spec = importlib.util.spec_from_file_location("promote_candidate", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ledger = tmp_path / "placeholders.json"
    ledger.write_text(
        json.dumps({"entries": [{"placeholder_id": "P1", "state": "OPEN", "decision": "sync"}]}),
        encoding="utf-8",
    )
    candidate = {
        "candidate_id": "c1",
        "operator": "exp",
        "soc": "Ascend910C",
        "target_hardware": "910c",
        "gates": {
            "compile_pass": True,
            "runtime_pass": True,
            "precision_pass": True,
            "execution_identity_pass": True,
            "performance_acceptance_pass": True,
            "profile_evidence_pass": True,
            "package_pass": True,
        },
        "no_regression": True,
        "profile_reports": ["profile.json"],
        "repeated_runs": 3,
        "coefficient_of_variation": 0.01,
        "lineage": {
            "decision_id": "D0.1",
            "lever_id": "tiling",
            "state": "KEEP_PATCH",
            "outcome": "stable speedup",
            "depends_on": [],
        },
        "artifacts": {
            "placeholder_ledger": str(ledger),
            "execution_identity": "execution_identity.json",
            "performance_acceptance": "performance_acceptance.json",
            "profile_evidence": "profile_evidence.json",
        },
    }
    for name in ("execution_identity.json", "performance_acceptance.json", "profile_evidence.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    workflow = load_workflow_config()
    hardware = load_hardware_config()
    state, errors = module.evaluate(
        candidate, workflow, hardware, manifest_path=tmp_path / "candidate.yaml"
    )
    assert state == "DISCARDED"
    assert any("placeholder ledger" in error for error in errors)

    ledger.write_text(json.dumps({"entries": []}), encoding="utf-8")
    state, errors = module.evaluate(
        candidate, workflow, hardware, manifest_path=tmp_path / "candidate.yaml"
    )
    assert state == "PROMOTED", errors


def test_promotion_requires_execution_and_profile_evidence(tmp_path: Path) -> None:
    script_path = (
        ROOT / ".agents" / "skills" / "candidate-lifecycle" / "scripts" / "promote_candidate.py"
    )
    spec = importlib.util.spec_from_file_location("promote_candidate_missing_evidence", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    candidate = {
        "candidate_id": "c-missing-evidence",
        "operator": "exp",
        "soc": "Ascend910C",
        "target_hardware": "910c",
        "gates": {
            "compile_pass": True,
            "runtime_pass": True,
            "precision_pass": True,
            "package_pass": True,
        },
        "no_regression": True,
        "profile_reports": ["profile.json"],
        "repeated_runs": 3,
        "coefficient_of_variation": 0.01,
        "lineage": {
            "decision_id": "D0.2",
            "lever_id": "tiling",
            "state": "KEEP_PATCH",
            "outcome": "stable speedup",
            "depends_on": [],
        },
        "artifacts": {},
    }

    state, errors = module.evaluate(
        candidate,
        load_workflow_config(),
        load_hardware_config(),
        manifest_path=tmp_path / "candidate.yaml",
    )

    assert state == "DISCARDED"
    assert any("execution_identity_pass" in error for error in errors)
    assert any("profile_evidence_pass" in error for error in errors)
