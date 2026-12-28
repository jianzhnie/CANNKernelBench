"""Tests for dependency-free project metadata and layout checks."""

from __future__ import annotations

from cann_bench._operator_catalog import ALL_OPERATORS, LEVELS, OPERATORS_BY_LEVEL
from tools.project_status import collect_status


def test_operator_catalog_has_expected_level_totals() -> None:
    assert LEVELS == ("level1", "level2", "level3", "level4", "level5")
    assert tuple(len(OPERATORS_BY_LEVEL[level]) for level in LEVELS) == (2, 13, 27, 13, 5)
    assert len(ALL_OPERATORS) == 60
    assert len(set(ALL_OPERATORS)) == len(ALL_OPERATORS)


def test_project_status_matches_task_layout() -> None:
    status = collect_status()
    assert status.healthy
    assert status.task_count == len(ALL_OPERATORS)
    assert status.task_levels == {
        "level1": 2,
        "level2": 13,
        "level3": 27,
        "level4": 13,
        "level5": 5,
    }
