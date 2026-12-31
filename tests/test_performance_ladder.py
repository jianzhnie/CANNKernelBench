"""Regression tests for the theoretical-to-current profile evidence ladder."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from tools.workflow_config import load_hardware_config

ROOT = Path(__file__).parents[1]
SKILL_ROOT = ROOT / ".agents" / "skills" / "performance-profile-ascend"


def profile_text(ladder: str) -> str:
    hardware = load_hardware_config()
    return f"""\
run_id: test-run
operator: exp
case_id: 1
soc: {hardware['soc']}
target_hardware: {hardware['target_hardware']}
cann: {hardware['cann_version']}
commit: abc123
compile_pass: true
runtime_pass: true
precision_pass: true
timing:
  warmup: 20
  iterations: 100
  median_us: 3.0
  p10_us: 2.8
  p90_us: 3.2
  std_us: 0.1
profile:
  mte2_utilization: null
  mte3_utilization: null
  vector_utilization: null
  cube_utilization: null
  ub_usage_bytes: null
  block_dim: null
  synchronization_wait: null
{ladder}
"""


VALID_LADDER = """\
performance_ladder:
  unit: us
  theoretical:
    latency_us: 1.0
    basis: measured compulsory work and 910C ceiling
    evidence_files: [theoretical.yaml]
  reachable:
    latency_us: 2.0
    basis: measured structural costs
    unavoidable_costs: [tail, synchronization]
    evidence_files: [reachable.yaml]
  current:
    latency_us: 3.0
    basis: stable synchronized candidate timing under the target case
    candidate: candidate-001
    evidence_files: [current.yaml]
  gap:
    current_minus_reachable_us: 1.0
    attribution: [tail remains]
  stop:
    status: decision
    reason: remaining gap is above the noise floor and has a recorded cause
"""


def test_strict_profile_accepts_performance_ladder(tmp_path: Path) -> None:
    profile = tmp_path / "profile.yaml"
    profile.write_text(profile_text(VALID_LADDER), encoding="utf-8")
    script = SKILL_ROOT / "scripts" / "summarize_profile.py"

    result = subprocess.run(
        [sys.executable, str(script), "--input", str(profile), "--strict"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_strict_profile_rejects_unattributed_ladder_gap(tmp_path: Path) -> None:
    profile = tmp_path / "profile.yaml"
    invalid_ladder = VALID_LADDER.replace(
        "current_minus_reachable_us: 1.0", "current_minus_reachable_us: 2.0"
    )
    profile.write_text(
        profile_text(invalid_ladder),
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
    assert "gap does not match" in result.stdout


def test_strict_profile_rejects_non_finite_latency(tmp_path: Path) -> None:
    profile = tmp_path / "profile.yaml"
    invalid_ladder = VALID_LADDER.replace("latency_us: 2.0", "latency_us: .nan")
    profile.write_text(profile_text(invalid_ladder), encoding="utf-8")
    script = SKILL_ROOT / "scripts" / "summarize_profile.py"

    result = subprocess.run(
        [sys.executable, str(script), "--input", str(profile), "--strict"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "latency_us must be a positive number" in result.stdout
