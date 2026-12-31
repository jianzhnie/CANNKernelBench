"""Regression tests for the declarative 910C Agent workflow."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tools.workflow_config import load_hardware_config, load_workflow_config

ROOT = Path(__file__).parents[1]
SKILL_ROOT = ROOT / ".agents" / "skills"


def test_910c_workflow_configuration_is_consistent() -> None:
    hardware = load_hardware_config()
    workflow = load_workflow_config()

    assert hardware["soc"] == "Ascend910C"
    assert hardware["target_hardware"] == "910c"
    assert workflow["backends"]["target"] == ["ascendc", "triton", "tilelang"]
    assert [item["id"] for item in workflow["skills"]] == [
        "workflow-orchestration",
        "task-contract-review",
        "environment-ascend-910c",
        "design-ascend-910c",
        "precision-gate",
        "backend-ascendc-910c",
        "backend-triton-910c",
        "backend-tilelang-910c",
        "performance-profile-ascend",
        "candidate-lifecycle",
        "delivery-knowledge",
    ]
    assert workflow["stages"]["task_review"]["skill"] == "task-contract-review"
    assert workflow["execution_order"].index("task_review") < workflow["execution_order"].index(
        "candidate_implementation"
    )
    execution = workflow["execution"]
    trial_loop = execution["trial_loop"]
    assert trial_loop["max_trials"] == 10
    assert trial_loop["profile_after_trial"] == 1
    assert trial_loop["final_rebenchmark"] is True
    assert trial_loop["early_stop"] is False
    assert trial_loop["run_all_trials"] is True
    assert trial_loop["cpu_gate_before_device"] is True
    assert trial_loop["benchmark_tool"].endswith("run_npu_benchmark.py")
    assert trial_loop["profile_tool"].endswith("summarize_profile.py")
    trial_pricing = trial_loop["lever_pricing"]
    assert trial_pricing["enabled"] is True
    assert trial_pricing["require_single_device"] is True
    assert trial_pricing["measurements"] == ["baseline", "add_one", "remove_one", "all_on"]
    assert execution["npu"]["devices"] == ["npu:0", "npu:1", "npu:2", "npu:3"]
    assert execution["npu"]["device_lock"]["enabled"] is True
    verification = execution["verification"]
    assert verification["all_cases_required"] is True
    assert verification["benchmark_requires_precision_pass"] is True
    assert verification["forbid_host_fallback"] is True
    assert verification["triton_contract_precheck"] is True
    assert verification["static_checker"].endswith("validate_triton_impl.py")
    assert verification["metrics"]["mean_relative_error"] == "MERE"
    assert verification["metrics"]["max_relative_error"] == "MARE"
    judge = verification["independent_judge"]
    assert judge["enabled"] is True
    assert judge["require_calibration"] is True
    baseline_integrity = verification["baseline_integrity"]
    assert baseline_integrity["enabled"] is True
    assert baseline_integrity["timing_basis"] == "device"
    assert baseline_integrity["host_bound_limit"] == 0.20
    optimization = execution["optimization"]
    assert optimization["one_lever_per_trial"] is True
    assert optimization["ordered_levers"][0] == "constexpr_parameters"
    assert optimization["split_after_generic_pass"] is True
    lever_pricing = optimization["lever_pricing"]
    assert lever_pricing["enabled"] is True
    assert lever_pricing["requires_precision_pass"] is True
    assert lever_pricing["requires_one_device_lock"] is True
    assert lever_pricing["max_ablations_per_trial"] == 4
    control_plane = execution["control_plane"]
    assert control_plane["state_file"].endswith("/state.json")
    assert control_plane["consecutive_failure_threshold"] == 3
    architecture = execution["rsi_architecture"]
    assert architecture["model"] == "two_plane"
    assert architecture["baseline_policy"] == "immutable_and_judged"
    assert architecture["device_policy"] == "exclusive_per_device"
    assert architecture["gate_order"].index("baseline_integrity") < architecture["gate_order"].index(
        "candidate_implementation"
    )
    assert architecture["gate_order"].index("independent_judge") < architecture["gate_order"].index(
        "npu_precision"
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
  cpu_command: python3 .agents/skills/precision-gate/scripts/run_contract_gate.py
  npu_command: >-
    python3 .agents/skills/precision-gate/scripts/run_npu_benchmark.py
    --validate-first
  package_command: ./build.sh
holdout:
  enabled: true
  source: generated
artifacts: .artifacts/rsi/exp/test
""",
        encoding="utf-8",
    )
    script = SKILL_ROOT / "task-contract-review" / "scripts" / "validate_task_card.py"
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
    script = SKILL_ROOT / "precision-gate" / "scripts" / "run_contract_gate.py"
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


def test_npu_device_lock_serializes_a_child_command(tmp_path: Path) -> None:
    script = SKILL_ROOT / "performance-profile-ascend" / "scripts" / "npu_device_lock.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--device",
            "npu:2",
            "--kind",
            "benchmark",
            "--lock-root",
            str(tmp_path),
            "--",
            sys.executable,
            "-c",
            "import os; print(os.environ['CANNKB_NPU_DEVICE'])",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "NPU-DEVICE-LOCK benchmark npu:2" in result.stdout
    assert "npu:2" in result.stdout


def test_npu_device_lock_rejects_overlapping_profile(tmp_path: Path) -> None:
    script = SKILL_ROOT / "performance-profile-ascend" / "scripts" / "npu_device_lock.py"
    first = subprocess.Popen(
        [
            sys.executable,
            str(script),
            "--device",
            "npu:1",
            "--kind",
            "benchmark",
            "--lock-root",
            str(tmp_path),
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(0.5)",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait for the child to print the lock-acquired marker before trying
        # the overlapping profile.  A fixed sleep races process startup and
        # can let the second process acquire the lock on a busy host.
        first_lock_line = first.stdout.readline() if first.stdout is not None else ""
        assert "NPU-DEVICE-LOCK benchmark npu:1" in first_lock_line
        second = subprocess.run(
            [
                sys.executable,
                str(script),
                "--device",
                "npu:1",
                "--kind",
                "profile",
                "--lock-root",
                str(tmp_path),
                "--timeout-seconds",
                "0.1",
                "--",
                sys.executable,
                "-c",
                "print('unexpected')",
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert second.returncode == 2
        assert "timed out waiting for npu:1 profile lock" in second.stderr
    finally:
        first_stdout, first_stderr = first.communicate(timeout=3)
        assert first.returncode == 0, first_stderr or first_stdout


def test_npu_benchmark_dry_run_records_requested_device(tmp_path: Path) -> None:
    script = SKILL_ROOT / "precision-gate" / "scripts" / "run_npu_benchmark.py"
    output = tmp_path / "npu_benchmark.json"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--device",
            "npu:3",
            "--levels",
            "level1",
            "--dry-run",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "planned"
    assert payload["device"] == "npu:3"
    assert "npu:3" in payload["command"]


def test_triton_precision_dry_run_wires_static_checker(tmp_path: Path) -> None:
    script = SKILL_ROOT / "precision-gate" / "scripts" / "run_npu_benchmark.py"
    output = tmp_path / "triton_precision.json"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--device",
            "npu:3",
            "--backend",
            "triton",
            "--operator",
            "exp",
            "--levels",
            "level1",
            "--validate-first",
            "--dry-run",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "planned"
    assert payload["backend"] == "triton"
    assert payload["operator"] == "exp"
    assert "validate_triton_impl.py" in " ".join(
        payload["triton_static_check_command"]
    )
    assert "--backend" in payload["command"]
    assert "--operator" in payload["command"]


def test_triton_static_failure_blocks_npu_precision(tmp_path: Path) -> None:
    script = SKILL_ROOT / "precision-gate" / "scripts" / "run_npu_benchmark.py"
    output = tmp_path / "triton_precision_failure.json"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--device",
            "npu:3",
            "--backend",
            "triton",
            "--operator",
            "missing_operator",
            "--validate-first",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "fail"
    assert payload["triton_static_check"]["status"] == "error"
    assert payload["validation_command"] is None


def test_triton_host_fallback_blocks_npu_precision(tmp_path: Path) -> None:
    script = SKILL_ROOT / "precision-gate" / "scripts" / "run_npu_benchmark.py"
    output = tmp_path / "triton_host_fallback.json"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--device",
            "npu:3",
            "--backend",
            "triton",
            "--operator",
            "rms_norm",
            "--validate-first",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "fail"
    assert payload["triton_static_check"]["checks"]["no_host_fallback"]["passed"] is False
    assert payload["validation_command"] is None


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
    script = SKILL_ROOT / "performance-profile-ascend" / "scripts" / "summarize_profile.py"
    result = subprocess.run(
        [sys.executable, str(script), "--input", str(profile), "--strict"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "soc mismatch" in result.stdout
