"""Regression checks for the migrated Ascend C Tiling design contract."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from tools.workflow_config import load_workflow_config

ROOT = Path(__file__).parents[1]
SKILL_ROOT = ROOT / ".agents" / "skills" / "design-ascend-910c"


def load_validator():
    path = SKILL_ROOT / "scripts" / "validate_tiling_plan.py"
    spec = importlib.util.spec_from_file_location("validate_tiling_plan", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def valid_plan() -> dict[str, object]:
    return {
        "schema_version": 1,
        "operator": "exp",
        "category": "elementwise",
        "target_hardware": {
            "soc": "Ascend910C",
            "target_hardware": "910c",
            "architecture": "A3",
            "ub_bytes": 196608,
            "ub_source": "local CANN evidence",
        },
        "multicore": {
            "axis": "flattened_elements",
            "total_work": 4096,
            "core_count": 4,
            "per_core_work": [1024, 1024, 1024, 1024],
            "tail_policy": "clamp to valid elements",
        },
        "ub": {
            "tile_elements": 512,
            "chunk_formula": "min(tile_elements, remaining_elements)",
            "alignment_bytes": 32,
            "budget_bytes": 196608,
            "used_bytes": 65536,
            "utilization": 65536 / 196608,
        },
        "buffers": [
            {
                "name": "in_queue",
                "purpose": "input tile",
                "bytes": 32768,
                "life_start": "load",
                "life_end": "compute",
            }
        ],
        "branches": [
            {
                "condition": "tail exists",
                "route": "tail_tile",
                "cases": ["tail_shape"],
            }
        ],
        "evidence_files": ["design/decision.md"],
    }


def test_tiling_skill_contains_category_and_safety_contract() -> None:
    skill = (SKILL_ROOT / "SKILL.md").read_text(encoding="utf-8")
    reference = (SKILL_ROOT / "references" / "ascendc-tiling-design.md").read_text(
        encoding="utf-8"
    )
    for term in ("多核切分", "UB", "buffer", "分支", "尾块", "归约"):
        assert term in skill
        assert term in reference
    for term in ("Reduction", "Sort", "Elementwise", "Broadcast", "Conversion", "MatMul", "Index"):
        assert term in skill
    for forbidden in ("arch35", "dav-3510", "RegBase", "CUDA"):
        assert forbidden in skill
        assert forbidden in reference


def test_tiling_plan_validator_accepts_a_complete_plan() -> None:
    validator = load_validator()
    report = validator.validate_tiling_plan(
        valid_plan(),
        {"soc": "Ascend910C", "target_hardware": "910c", "architecture": "A3"},
    )

    assert report["status"] == "pass", report
    assert all(report["checks"].values())


def test_tiling_plan_validator_rejects_ub_budget_overflow() -> None:
    validator = load_validator()
    plan = valid_plan()
    plan["ub"]["used_bytes"] = 200000  # type: ignore[index]

    report = validator.validate_tiling_plan(plan)

    assert report["status"] == "fail"
    assert any("used_bytes must not exceed" in error for error in report["errors"])


def test_design_stage_uses_tiling_plan_gate() -> None:
    workflow = load_workflow_config()

    assert workflow["stages"]["backend_design"]["skill"] == "design-ascend-910c"
    assert "validate_tiling_plan.py" in workflow["gates"]["design"]["command"]
    assert workflow["gates"]["design"]["evidence"].endswith(
        "design/tiling_plan_validation.json"
    )
