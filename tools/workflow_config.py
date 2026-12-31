"""Load and validate the declarative CANNKernelBench Agent workflow."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HARDWARE_CONFIG = ROOT / "config" / "hardware_910c.yaml"
DEFAULT_WORKFLOW_CONFIG = ROOT / "config" / "agent_workflow.yaml"


def resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else ROOT / resolved


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load one mapping YAML file and reject empty or non-mapping documents."""

    resolved = resolve_path(path)
    if not resolved.is_file():
        raise ValueError(f"configuration file does not exist: {resolved}")
    payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"configuration must be a mapping: {resolved}")
    return payload


def load_hardware_config(path: str | Path = DEFAULT_HARDWARE_CONFIG) -> dict[str, Any]:
    """Load the hardware profile and validate its identity fields."""

    payload = load_yaml(path)
    required = {
        "schema_version",
        "soc",
        "target_hardware",
        "architecture",
        "cann_version",
        "runtime",
        "profiling",
    }
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"hardware config is missing fields: {', '.join(missing)}")
    if payload["soc"] != "Ascend910C" or payload["target_hardware"] != "910c":
        raise ValueError("hardware config must target Ascend910C with target_hardware=910c")
    if payload["architecture"] != "A3":
        raise ValueError("hardware config must use architecture=A3 for Ascend910C")
    return payload


def _require_mapping(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"workflow config field {key!r} must be a mapping")
    return value


def _require_list(payload: dict[str, Any], key: str) -> list[Any]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise ValueError(f"workflow config field {key!r} must be a list")
    return value


def _validate_execution_policy(execution: dict[str, Any]) -> None:
    """Validate trial-loop and per-device NPU scheduling policy."""

    trial_loop = _require_mapping(execution, "trial_loop")
    architecture = _require_mapping(execution, "rsi_architecture")
    if architecture.get("version") != 1:
        raise ValueError("execution.rsi_architecture.version must be 1")
    if architecture.get("model") != "two_plane":
        raise ValueError("execution.rsi_architecture.model must be two_plane")
    if architecture.get("control_plane") != "campaign":
        raise ValueError("execution.rsi_architecture.control_plane must be campaign")
    if architecture.get("data_plane") != "isolated_candidate":
        raise ValueError("execution.rsi_architecture.data_plane must be isolated_candidate")
    if architecture.get("baseline_policy") != "immutable_and_judged":
        raise ValueError("execution.rsi_architecture.baseline_policy is invalid")
    if architecture.get("candidate_policy") != "one_lever_per_trial":
        raise ValueError("execution.rsi_architecture.candidate_policy is invalid")
    if architecture.get("device_policy") != "exclusive_per_device":
        raise ValueError("execution.rsi_architecture.device_policy is invalid")
    gate_order = architecture.get("gate_order")
    if not isinstance(gate_order, list) or len(gate_order) < 5 or len(set(gate_order)) != len(gate_order):
        raise ValueError("execution.rsi_architecture.gate_order must be a unique ordered list")
    if gate_order[0] != "environment" or gate_order[-1] != "knowledge":
        raise ValueError("execution.rsi_architecture.gate_order must start at environment and end at knowledge")
    for key in ("compile", "runtime", "precision", "performance", "infrastructure"):
        if not isinstance(architecture.get("failure_routing", {}).get(key), str):
            raise ValueError(f"execution.rsi_architecture.failure_routing.{key} is required")
    max_trials = trial_loop.get("max_trials")
    if isinstance(max_trials, bool) or not isinstance(max_trials, int) or max_trials < 1:
        raise ValueError("execution.trial_loop.max_trials must be a positive integer")
    profile_after_trial = trial_loop.get("profile_after_trial")
    if (
        isinstance(profile_after_trial, bool)
        or not isinstance(profile_after_trial, int)
        or profile_after_trial < 0
    ):
        raise ValueError("execution.trial_loop.profile_after_trial must be a non-negative integer")
    if not isinstance(trial_loop.get("final_rebenchmark"), bool):
        raise ValueError("execution.trial_loop.final_rebenchmark must be boolean")
    if not isinstance(trial_loop.get("early_stop"), bool):
        raise ValueError("execution.trial_loop.early_stop must be boolean")
    for key in ("run_all_trials", "cpu_gate_before_device"):
        if trial_loop.get(key) is not True:
            raise ValueError(f"execution.trial_loop.{key} must be true")
    for key in ("benchmark_tool", "profile_tool", "trial_artifact"):
        value = trial_loop.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"execution.trial_loop.{key} must be a non-empty path")
    for key in ("benchmark_tool", "profile_tool"):
        if not resolve_path(trial_loop[key]).is_file():
            raise ValueError(f"execution.trial_loop.{key} does not exist: {trial_loop[key]}")
    trial_pricing = _require_mapping(trial_loop, "lever_pricing")
    if trial_pricing.get("enabled") is not True:
        raise ValueError("execution.trial_loop.lever_pricing.enabled must be true")
    if trial_pricing.get("require_single_device") is not True:
        raise ValueError("execution.trial_loop.lever_pricing.require_single_device must be true")
    measurements = trial_pricing.get("measurements")
    if measurements != ["baseline", "add_one", "remove_one", "all_on"]:
        raise ValueError(
            "execution.trial_loop.lever_pricing.measurements must be "
            "baseline/add_one/remove_one/all_on"
        )
    if trial_pricing.get("require_ablation_evidence") is not True:
        raise ValueError(
            "execution.trial_loop.lever_pricing.require_ablation_evidence must be true"
        )
    pricing_max_trials = trial_pricing.get("max_trials")
    if pricing_max_trials != max_trials:
        raise ValueError(
            "execution.trial_loop.lever_pricing.max_trials must match trial_loop.max_trials"
        )

    npu = _require_mapping(execution, "npu")
    devices = npu.get("devices")
    if not isinstance(devices, list) or not devices:
        raise ValueError("execution.npu.devices must be a non-empty list")
    for device in devices:
        if not isinstance(device, str) or re.fullmatch(r"npu:\d+", device) is None:
            raise ValueError(f"execution.npu.devices contains invalid device {device!r}")
    if len(set(devices)) != len(devices):
        raise ValueError("execution.npu.devices must not contain duplicates")

    lock = _require_mapping(npu, "device_lock")
    if lock.get("enabled") is not True:
        raise ValueError("execution.npu.device_lock.enabled must be true")
    if not isinstance(lock.get("root"), str) or not lock["root"].strip():
        raise ValueError("execution.npu.device_lock.root must be a non-empty path")
    timeout = lock.get("timeout_seconds")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("execution.npu.device_lock.timeout_seconds must be positive")

    verification = _require_mapping(execution, "verification")
    for key in (
        "all_cases_required",
        "benchmark_requires_precision_pass",
        "triton_static_precheck",
        "triton_contract_precheck",
        "forbid_host_fallback",
    ):
        if verification.get(key) is not True:
            raise ValueError(f"execution.verification.{key} must be true")
    static_checker = verification.get("static_checker")
    if not isinstance(static_checker, str) or not static_checker.strip():
        raise ValueError("execution.verification.static_checker must be a non-empty path")
    if not resolve_path(static_checker).is_file():
        raise ValueError(f"execution.verification.static_checker does not exist: {static_checker}")
    metrics = _require_mapping(verification, "metrics")
    if metrics.get("mean_relative_error") != "MERE":
        raise ValueError("execution.verification.metrics.mean_relative_error must be MERE")
    if metrics.get("max_relative_error") != "MARE":
        raise ValueError("execution.verification.metrics.max_relative_error must be MARE")
    epsilon = metrics.get("denominator_epsilon")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or epsilon <= 0:
        raise ValueError("execution.verification.metrics.denominator_epsilon must be positive")
    for key in ("special_values", "shape_check"):
        if metrics.get(key) is not True:
            raise ValueError(f"execution.verification.metrics.{key} must be true")

    independent_judge = _require_mapping(verification, "independent_judge")
    if independent_judge.get("enabled") is not True:
        raise ValueError("execution.verification.independent_judge.enabled must be true")
    judge_validator = independent_judge.get("validator")
    if not isinstance(judge_validator, str) or not resolve_path(judge_validator).is_file():
        raise ValueError("execution.verification.independent_judge.validator must exist")
    if independent_judge.get("require_calibration") is not True:
        raise ValueError(
            "execution.verification.independent_judge.require_calibration must be true"
        )

    baseline_integrity = _require_mapping(verification, "baseline_integrity")
    if baseline_integrity.get("enabled") is not True:
        raise ValueError("execution.verification.baseline_integrity.enabled must be true")
    baseline_validator = baseline_integrity.get("validator")
    if not isinstance(baseline_validator, str) or not resolve_path(baseline_validator).is_file():
        raise ValueError("execution.verification.baseline_integrity.validator must exist")
    if baseline_integrity.get("timing_basis") not in {"device", "e2e"}:
        raise ValueError(
            "execution.verification.baseline_integrity.timing_basis must be device or e2e"
        )
    host_bound_limit = baseline_integrity.get("host_bound_limit")
    if (
        isinstance(host_bound_limit, bool)
        or not isinstance(host_bound_limit, (int, float))
        or not 0 <= host_bound_limit <= 1
    ):
        raise ValueError(
            "execution.verification.baseline_integrity.host_bound_limit must be between 0 and 1"
        )
    max_age_seconds = baseline_integrity.get("max_age_seconds")
    if (
        isinstance(max_age_seconds, bool)
        or not isinstance(max_age_seconds, int)
        or max_age_seconds <= 0
    ):
        raise ValueError(
            "execution.verification.baseline_integrity.max_age_seconds must be positive"
        )

    optimization = _require_mapping(execution, "optimization")
    if optimization.get("one_lever_per_trial") is not True:
        raise ValueError("execution.optimization.one_lever_per_trial must be true")
    if optimization.get("split_after_generic_pass") is not True:
        raise ValueError("execution.optimization.split_after_generic_pass must be true")
    speedup = optimization.get("keep_if_speedup_at_least")
    if isinstance(speedup, bool) or not isinstance(speedup, (int, float)) or speedup < 1.0:
        raise ValueError("execution.optimization.keep_if_speedup_at_least must be at least 1.0")
    levers = optimization.get("ordered_levers")
    if not isinstance(levers, list) or not levers or len(set(levers)) != len(levers):
        raise ValueError("execution.optimization.ordered_levers must be a non-empty unique list")
    lever_pricing = _require_mapping(optimization, "lever_pricing")
    if lever_pricing.get("enabled") is not True:
        raise ValueError("execution.optimization.lever_pricing.enabled must be true")
    for key in ("template", "tool"):
        value = lever_pricing.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"execution.optimization.lever_pricing.{key} must be a path")
        if not resolve_path(value).is_file():
            raise ValueError(f"execution.optimization.lever_pricing.{key} does not exist: {value}")
    for key in ("requires_precision_pass", "requires_one_device_lock"):
        if lever_pricing.get(key) is not True:
            raise ValueError(f"execution.optimization.lever_pricing.{key} must be true")
    max_ablations = lever_pricing.get("max_ablations_per_trial")
    if isinstance(max_ablations, bool) or not isinstance(max_ablations, int) or max_ablations < 1:
        raise ValueError(
            "execution.optimization.lever_pricing.max_ablations_per_trial must be positive"
        )

    control_plane = _require_mapping(execution, "control_plane")
    if (
        not isinstance(control_plane.get("state_file"), str)
        or not control_plane["state_file"].strip()
    ):
        raise ValueError("execution.control_plane.state_file must be a non-empty path")
    for key in (
        "eval_timeout_seconds",
        "smoke_test_timeout_seconds",
        "consecutive_failure_threshold",
        "diagnose_max_attempts",
        "transient_retries",
        "cooldown_seconds",
        "heartbeat_fresh_seconds",
    ):
        value = control_plane.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"execution.control_plane.{key} must be a non-negative integer")
    if (
        control_plane["eval_timeout_seconds"] == 0
        or control_plane["smoke_test_timeout_seconds"] == 0
    ):
        raise ValueError("execution.control_plane evaluation timeouts must be positive")
    if control_plane["consecutive_failure_threshold"] == 0:
        raise ValueError("execution.control_plane.consecutive_failure_threshold must be positive")
    resume = _require_mapping(control_plane, "resume")
    if resume.get("require_digest_match") is not True:
        raise ValueError("execution.control_plane.resume.require_digest_match must be true")
    if not isinstance(resume.get("snapshot_file"), str) or not resume["snapshot_file"].strip():
        raise ValueError("execution.control_plane.resume.snapshot_file must be a non-empty path")
    frozen_inputs = resume.get("frozen_inputs")
    if not isinstance(frozen_inputs, list) or not frozen_inputs:
        raise ValueError("execution.control_plane.resume.frozen_inputs must be non-empty")
    lineage = _require_mapping(control_plane, "lineage")
    if lineage.get("enabled") is not True or lineage.get("require_decision_id") is not True:
        raise ValueError("execution.control_plane.lineage must require decision IDs")
    if lineage.get("require_dependencies") is not True:
        raise ValueError("execution.control_plane.lineage.require_dependencies must be true")
    states = lineage.get("states")
    if states != ["PENDING", "KEEP_PATCH", "REVERT_PATCH", "HOLD_PATCH"]:
        raise ValueError("execution.control_plane.lineage.states are invalid")
    failure_policy = _require_mapping(control_plane, "failure_policy")
    if failure_policy.get("require_unbundle_after_threshold") is not True:
        raise ValueError("execution.control_plane.failure_policy must require unbundling")
    if failure_policy.get("block_promotion_with_open_placeholders") is not True:
        raise ValueError("execution.control_plane.failure_policy must block open placeholders")
    threshold = failure_policy.get("unchanged_bundle_threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1:
        raise ValueError("execution.control_plane.failure_policy threshold must be positive")


def _validate_local_skill(skill: dict[str, Any]) -> None:
    skill_id = skill.get("id")
    if not isinstance(skill_id, str) or not skill_id:
        raise ValueError("every skill must have a non-empty id")
    providers = skill.get("provider")
    if not isinstance(providers, list) or not providers:
        raise ValueError(f"skill {skill_id} must have a non-empty provider list")
    if providers != ["cannkernelbench"]:
        raise ValueError(f"skill {skill_id} must route through the local cannkernelbench provider")
    source = skill.get("source")
    entrypoint = skill.get("entrypoint")
    if not isinstance(source, str) or not isinstance(entrypoint, str):
        raise ValueError(f"skill {skill_id} must define source and entrypoint")
    source_path = resolve_path(source)
    entrypoint_path = resolve_path(entrypoint)
    if not source_path.is_dir():
        raise ValueError(f"local skill source does not exist for {skill_id}: {source_path}")
    if not entrypoint_path.is_file():
        raise ValueError(f"local skill entrypoint does not exist for {skill_id}: {entrypoint_path}")
    if entrypoint_path.name != "SKILL.md":
        raise ValueError(f"skill entrypoint must be SKILL.md for {skill_id}")
    upstream = skill.get("upstream", [])
    if not isinstance(upstream, list) or not upstream:
        raise ValueError(f"skill {skill_id} must record upstream provenance")


def load_workflow_config(path: str | Path = DEFAULT_WORKFLOW_CONFIG) -> dict[str, Any]:
    """Load and validate the local skill registry and workflow graph."""

    payload = load_yaml(path)
    required = {
        "schema_version",
        "hardware_config",
        "task_contract_root",
        "execution",
        "external_skill_providers",
        "backends",
        "skills",
        "agents",
        "stages",
        "execution_order",
        "gates",
        "promotion",
    }
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"workflow config is missing fields: {', '.join(missing)}")
    if payload["schema_version"] != 2:
        raise ValueError("workflow config schema_version must be 2")

    load_hardware_config(payload["hardware_config"])
    execution = _require_mapping(payload, "execution")
    if execution.get("isolation") != "required":
        raise ValueError("candidate isolation must be required")
    if execution.get("one_operator_per_cycle") is not True:
        raise ValueError("one_operator_per_cycle must be true")
    if not isinstance(execution.get("frozen_inputs"), list) or not execution["frozen_inputs"]:
        raise ValueError("execution.frozen_inputs must be non-empty")
    _validate_execution_policy(execution)

    providers = _require_mapping(payload, "external_skill_providers")
    for name in ("cannbot", "forgekernel", "kda"):
        provider = _require_mapping(providers, name)
        if provider.get("install_policy") != "manual" or provider.get("pin_required") is not True:
            raise ValueError(f"external provider {name} must be manually installed and pinned")

    backends = _require_mapping(payload, "backends")
    target_backends = backends.get("target", [])
    expected = {"ascendc", "triton", "tilelang"}
    if set(target_backends) != expected:
        raise ValueError(f"target backends must be {sorted(expected)}")
    if backends.get("reference") != "torch" or backends.get("bringup") != "torch_npu":
        raise ValueError("reference and bringup backends must be torch and torch_npu")
    routing = _require_mapping(backends, "routing")
    for level in ("level1", "level2", "level3", "level4", "level5"):
        route = _require_mapping(routing, level)
        if route.get("primary") not in expected or route.get("fallback") not in expected:
            raise ValueError(f"routing for {level} must use target backends")
        if set(route.get("validation", [])) != expected:
            raise ValueError(f"routing validation for {level} must cover all target backends")

    skills = _require_list(payload, "skills")
    if not skills:
        raise ValueError("workflow config must define at least one local skill")
    skill_map: dict[str, dict[str, Any]] = {}
    for skill in skills:
        if not isinstance(skill, dict):
            raise ValueError("each skill entry must be a mapping")
        _validate_local_skill(skill)
        skill_id = skill["id"]
        if skill_id in skill_map:
            raise ValueError(f"duplicate skill id: {skill_id}")
        skill_map[skill_id] = skill

    agents = _require_mapping(payload, "agents")
    for agent_id, agent in agents.items():
        if not isinstance(agent, dict) or agent.get("skill") not in skill_map:
            raise ValueError(f"agent {agent_id} references an unknown skill")
        if not agent.get("allowed_paths") or not agent.get("forbidden_paths"):
            raise ValueError(f"agent {agent_id} must define allowed_paths and forbidden_paths")

    stages = _require_mapping(payload, "stages")
    gates = _require_mapping(payload, "gates")
    for stage_id, stage in stages.items():
        if not isinstance(stage, dict) or stage.get("skill") not in skill_map:
            raise ValueError(f"stage {stage_id} references an unknown skill")
        gate_id = stage.get("gate")
        if gate_id not in gates:
            raise ValueError(f"stage {stage_id} references an unknown gate {gate_id}")
        if not stage.get("output"):
            raise ValueError(f"stage {stage_id} must define an output")
    order = _require_list(payload, "execution_order")
    if len(order) != len(stages) or set(order) != set(stages):
        raise ValueError("execution_order must contain each stage exactly once")
    for gate_id, gate in gates.items():
        if not isinstance(gate, dict) or gate.get("required") is not True:
            raise ValueError(f"gate {gate_id} must be required")
        if not gate.get("evidence"):
            raise ValueError(f"gate {gate_id} must define evidence")
    promotion = _require_mapping(payload, "promotion")
    if promotion.get("repeated_runs", 0) < 3:
        raise ValueError("promotion requires at least three repeated runs")
    if promotion.get("max_coefficient_of_variation", 1) > 0.05:
        raise ValueError("promotion coefficient of variation must be <= 0.05")
    return payload


def operator_level(operator: str) -> str:
    """Resolve an official operator name to its level without importing torch."""

    from kernel._operator_catalog import OPERATOR_LEVEL

    try:
        return OPERATOR_LEVEL[operator]
    except KeyError as error:
        raise ValueError(f"unknown CANNKernelBench operator: {operator}") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_WORKFLOW_CONFIG))
    parser.add_argument("--check", action="store_true", help="validate the workflow and exit")
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    args = parser.parse_args(argv)
    try:
        payload = load_workflow_config(args.config)
    except (OSError, ValueError, yaml.YAMLError) as error:
        result = {"valid": False, "error": str(error)}
        print(
            json.dumps(result, ensure_ascii=False)
            if args.json
            else f"WORKFLOW-CONFIG-FAIL {error}"
        )
        return 1
    result = {
        "valid": True,
        "workflow": payload.get("name"),
        "schema_version": payload.get("schema_version"),
        "local_skills": [skill["id"] for skill in payload["skills"]],
        "stages": payload["execution_order"],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else "WORKFLOW-CONFIG-OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
