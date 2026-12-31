"""Regression checks for the Ascend profiling skill contract."""
from pathlib import Path

ROOT = Path(__file__).parents[1]
SKILL = (ROOT / ".agents/skills/performance-profile-ascend/SKILL.md").read_text(encoding="utf-8")


def test_ascend_profile_requires_device_evidence_and_lock() -> None:
    for term in ("ASCEND_DEVICE_ID", "独占设备锁", "device event", "原始样本"):
        assert term in SKILL


def test_ascend_profile_rejects_host_timing_as_kernel_evidence() -> None:
    assert "host wall time 只能作为诊断信息" in SKILL
    assert "host fallback" in SKILL
    for field in ("path_hits", "performance_ladder", "evidence_files", "device_lock"):
        assert field in SKILL
