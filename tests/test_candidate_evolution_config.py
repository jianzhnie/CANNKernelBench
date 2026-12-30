"""Regression tests for the P1 candidate-evolution policy."""

from __future__ import annotations

from tools.workflow_config import load_workflow_config


def test_candidate_evolution_has_lineage_resume_and_failure_controls() -> None:
    execution = load_workflow_config()["execution"]
    trial_loop = execution["trial_loop"]
    pricing = trial_loop["lever_pricing"]
    assert pricing["enabled"] is True
    assert pricing["require_single_device"] is True
    assert pricing["measurements"] == ["baseline", "add_one", "remove_one", "all_on"]

    control_plane = execution["control_plane"]
    resume = control_plane["resume"]
    assert resume["require_digest_match"] is True
    assert "tasks" in resume["frozen_inputs"]
    assert control_plane["lineage"]["require_decision_id"] is True
    failure_policy = control_plane["failure_policy"]
    assert failure_policy["unchanged_bundle_threshold"] == 2
    assert failure_policy["require_unbundle_after_threshold"] is True
    assert failure_policy["block_promotion_with_open_placeholders"] is True
