"""Regression tests for the declarative 910C Agent workflow."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tools.workflow_config import load_hardware_config, load_workflow_config

ROOT = Path(__file__).parents[1]
SKILL_ROOT = ROOT / ".agents" / "skills" / "operator-workflow"


def test_910c_workflow_configuration_is_consistent() -> None:
    hardware = load_hardware_config()
    workflow = load_workflow_config()

    assert hardware["soc"] == "Ascend910C"
    assert hardware["target_hardware"] == "910c"
    assert workflow["backends"]["target"] == ["ascendc", "triton", "tilelang"]
    assert [item["id"] for item in workflow["skills"]] == [
        "operator-workflow",
        "task-contract",
        "task-review",
        "ascendc-environment",
        "operator-design",
        "precision-gate",
        "performance-loop",
        "candidate-evolution",
        "delivery-gate",
        "knowledge-writer",
    ]
    assert workflow["stages"]["task_review"]["skill"] == "task-review"
    assert workflow["execution_order"].index("task_review") < workflow["execution_order"].index(
        "candidate_implementation"
    )


def test_localized_skills_have_entrypoints_and_provenance() -> None:
    workflow = load_workflow_config()

    for skill in workflow["skills"]:
        assert skill["provider"] == ["cannkernelbench"]
        assert skill["entrypoint"].endswith("/SKILL.md")
        assert skill["upstream"]


def test_workflow_config_cli_reports_local_skills() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "tools.workflow_config", "--check", "--json"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["valid"] is True
    assert "performance" in " ".join(
        Path(item["entrypoint"]).parent.name for item in load_workflow_config()["skills"]
    )


def test_task_card_validator_accepts_a_concrete_card(tmp_path: Path) -> None:
    card = tmp_path / "task_card.yaml"
    card.write_text(
        """\
schema_version: 1
operator: exp
level: level1
target_hardware: 910c
soc: Ascend910C
contract:
  root: tasks/level1/exp
  files: [desc.md, proto.yaml, cases.yaml, golden.py]
  content_sha256: <sha256>
route:
  primary_backend: triton
  fallback_backend: ascendc
  selected_backend: triton
reference:
  module: kernel/torch/elementwise.py
  entry: exp
validation:
  cpu_command: python3 .agents/skills/operator-workflow/scripts/run_contract_gate.py
  npu_command: >-
    python3 .agents/skills/operator-workflow/scripts/run_npu_benchmark.py
    --validate-first
  package_command: ./build.sh
holdout:
  enabled: true
  source: generated
artifacts: .artifacts/rsi/exp/test
""",
        encoding="utf-8",
    )
    script = SKILL_ROOT / "scripts" / "validate_task_card.py"
    result = subprocess.run(
        [sys.executable, str(script), "--input", str(card)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["valid"] is True
    assert "contract.content_sha256 is not populated" in payload["warnings"]


def test_task_card_generator_covers_all_operators(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.rsi.create_task_cards",
            "--output",
            str(tmp_path / "cards"),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["count"] == 60
    assert len(list((tmp_path / "cards").glob("*/task_card.yaml"))) == 60


def test_contract_gate_dry_run_is_dependency_light() -> None:
    script = SKILL_ROOT / "scripts" / "run_contract_gate.py"
    result = subprocess.run(
        [sys.executable, str(script), "--operator", "rms_norm", "--dry-run"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "planned"
    assert payload["levels"] == ["level2"]


def test_profile_summary_rejects_wrong_hardware(tmp_path: Path) -> None:
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        """\
run_id: test-run
operator: exp
case_id: 1
soc: Ascend910B4
target_hardware: 910b
cann: 9.1.0
commit: abc123
compile_pass: true
runtime_pass: true
precision_pass: true
timing:
  warmup: 1
  iterations: 3
  median_us: 1.0
  p10_us: 0.9
  p90_us: 1.2
  std_us: 0.1
profile:
  mte2_utilization: null
  mte3_utilization: null
  vector_utilization: null
  cube_utilization: null
  ub_usage_bytes: null
  block_dim: null
  synchronization_wait: null
""",
        encoding="utf-8",
    )
    script = SKILL_ROOT / "scripts" / "summarize_profile.py"
    result = subprocess.run(
        [sys.executable, str(script), "--input", str(profile), "--strict"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "soc mismatch" in result.stdout
