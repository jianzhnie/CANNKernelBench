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


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys."""


def _construct_unique_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False):
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise yaml.YAMLError(f"duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else ROOT / resolved


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load one mapping YAML file and reject empty or non-mapping documents."""

    resolved = resolve_path(path)
    if not resolved.is_file():
        raise ValueError(f"configuration file does not exist: {resolved}")
    payload = yaml.load(resolved.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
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
        "python_version",
        "torch_version",
        "torch_npu_version",
        "tilelang_version",
        "triton_version",
        "triton_ascend_version",
        "environment",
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
    for key in (
        "cann_version",
        "python_version",
        "torch_version",
        "torch_npu_version",
        "tilelang_version",
        "triton_version",
        "triton_ascend_version",
    ):
        if not isinstance(payload[key], str) or not payload[key].strip():
            raise ValueError(f"hardware config {key} must be a non-empty version string")
    environment = payload["environment"]
    if not isinstance(environment, dict):
        raise ValueError("hardware config environment must be a mapping")
    setup_script = environment.get("setup_script")
    if not isinstance(setup_script, str) or not setup_script.strip():
        raise ValueError("hardware config environment.setup_script must be a path")
    setup_path = resolve_path(setup_script)
    if not setup_path.is_file():
        raise ValueError(f"environment setup script does not exist: {setup_script}")
    if setup_path.resolve() != (ROOT / "set_env.sh").resolve():
        raise ValueError("hardware config environment.setup_script must point to root set_env.sh")
    if (
        not isinstance(environment.get("install_root"), str)
        or not environment["install_root"].strip()
    ):
        raise ValueError("hardware config environment.install_root must be a path")
    if (
        not isinstance(environment.get("conda_root"), str)
        or not environment["conda_root"].strip()
    ):
        raise ValueError("hardware config environment.conda_root must be a path")
    if (
        not isinstance(environment.get("conda_env"), str)
        or not environment["conda_env"].strip()
    ):
        raise ValueError("hardware config environment.conda_env must be non-empty")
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


def _is_relative_to(path: Path, parent: Path) -> bool:
    """Return whether path is inside parent without requiring Python 3.10."""

    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _validate_execution_policy(execution: dict[str, Any]) -> None:
    """Validate trial-loop and per-device NPU scheduling policy."""

    trial_loop = _require_mapping(execution, "trial_loop")
    architecture = _require_mapping(execution, "rsi_architecture")
    max_parallel = execution.get("max_parallel_candidates")
    if isinstance(max_parallel, bool) or not isinstance(max_parallel, int) or max_parallel < 1:
        raise ValueError("execution.max_parallel_candidates must be a positive integer")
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
    if (
        not isinstance(gate_order, list)
        or len(gate_order) < 5
        or len(set(gate_order)) != len(gate_order)
    ):
        raise ValueError("execution.rsi_architecture.gate_order must be a unique ordered list")
    if gate_order[0] != "environment" or gate_order[-1] != "knowledge":
        raise ValueError(
            "execution.rsi_architecture.gate_order must start at environment and end at knowledge"
        )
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
    if max_parallel > len(devices):
        raise ValueError(
            "execution.max_parallel_candidates must not exceed the number of locked NPU devices"
        )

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
    npu_arch = _require_mapping(verification, "npu_arch")
    if npu_arch.get("enabled") is not True:
        raise ValueError("execution.verification.npu_arch.enabled must be true")
    npu_arch_validator = npu_arch.get("validator")
    if not isinstance(npu_arch_validator, str) or not resolve_path(npu_arch_validator).is_file():
        raise ValueError("execution.verification.npu_arch.validator must exist")
    for key in ("require_fail_closed", "require_910c_mapping"):
        if npu_arch.get(key) is not True:
            raise ValueError(f"execution.verification.npu_arch.{key} must be true")
    api_best_practices = _require_mapping(verification, "api_best_practices")
    if api_best_practices.get("enabled") is not True:
        raise ValueError("execution.verification.api_best_practices.enabled must be true")
    api_validator = api_best_practices.get("validator")
    if not isinstance(api_validator, str) or not resolve_path(api_validator).is_file():
        raise ValueError("execution.verification.api_best_practices.validator must exist")
    for key in ("require_architecture_match", "forbid_unverified_api"):
        if api_best_practices.get(key) is not True:
            raise ValueError(f"execution.verification.api_best_practices.{key} must be true")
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

    execution_identity = _require_mapping(verification, "execution_identity")
    if execution_identity.get("enabled") is not True:
        raise ValueError("execution.verification.execution_identity.enabled must be true")
    execution_identity_validator = execution_identity.get("validator")
    if (
        not isinstance(execution_identity_validator, str)
        or not resolve_path(execution_identity_validator).is_file()
    ):
        raise ValueError(
            "execution.verification.execution_identity.validator must exist"
        )
    if execution_identity.get("timing_basis") != "device":
        raise ValueError("execution.verification.execution_identity.timing_basis must be device")
    identity_max_age = execution_identity.get("max_age_seconds")
    if (
        isinstance(identity_max_age, bool)
        or not isinstance(identity_max_age, int)
        or identity_max_age <= 0
    ):
        raise ValueError(
            "execution.verification.execution_identity.max_age_seconds must be positive"
        )

    performance_acceptance = _require_mapping(verification, "performance_acceptance")
    if performance_acceptance.get("enabled") is not True:
        raise ValueError("execution.verification.performance_acceptance.enabled must be true")
    performance_validator = performance_acceptance.get("validator")
    if (
        not isinstance(performance_validator, str)
        or not resolve_path(performance_validator).is_file()
    ):
        raise ValueError("execution.verification.performance_acceptance.validator must exist")
    if performance_acceptance.get("timing_basis") != "device":
        raise ValueError(
            "execution.verification.performance_acceptance.timing_basis must be device"
        )
    if performance_acceptance.get("require_complete_call") is not True:
        raise ValueError(
            "execution.verification.performance_acceptance.require_complete_call must be true"
        )
    for key in ("min_samples",):
        value = performance_acceptance.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 3:
            raise ValueError(
                f"execution.verification.performance_acceptance.{key} must be at least 3"
            )
    for key in ("max_coefficient_of_variation", "min_geomean_speedup", "no_regression_tolerance"):
        value = performance_acceptance.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(
                f"execution.verification.performance_acceptance.{key} must be a non-negative number"
            )
    if performance_acceptance["min_geomean_speedup"] < 1.0:
        raise ValueError(
            "execution.verification.performance_acceptance.min_geomean_speedup must be at least 1.0"
        )

    profile_evidence = _require_mapping(verification, "profile_evidence")
    if profile_evidence.get("enabled") is not True:
        raise ValueError("execution.verification.profile_evidence.enabled must be true")
    profile_validator = profile_evidence.get("validator")
    if not isinstance(profile_validator, str) or not resolve_path(profile_validator).is_file():
        raise ValueError("execution.verification.profile_evidence.validator must exist")
    if profile_evidence.get("timing_basis") != "device":
        raise ValueError("execution.verification.profile_evidence.timing_basis must be device")
    if profile_evidence.get("require_raw_files") is not True:
        raise ValueError("execution.verification.profile_evidence.require_raw_files must be true")
    for key in ("require_source_digest", "require_binary_digest"):
        if profile_evidence.get(key) is not True:
            raise ValueError(f"execution.verification.profile_evidence.{key} must be true")
    profile_min_samples = profile_evidence.get("min_samples")
    if (
        isinstance(profile_min_samples, bool)
        or not isinstance(profile_min_samples, int)
        or profile_min_samples < 3
    ):
        raise ValueError("execution.verification.profile_evidence.min_samples must be at least 3")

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


def _validate_frozen_inputs(execution: dict[str, Any]) -> None:
    """Validate campaign and resume input lists used to calculate digests."""

    frozen_inputs = execution.get("frozen_inputs")
    if not isinstance(frozen_inputs, list) or not frozen_inputs:
        raise ValueError("execution.frozen_inputs must be non-empty")
    for value in frozen_inputs:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("execution.frozen_inputs must contain non-empty relative paths")
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"execution.frozen_inputs must use safe relative paths: {value}")
        resolved = resolve_path(value).resolve()
        if not _is_relative_to(resolved, ROOT.resolve()):
            raise ValueError(f"execution.frozen_inputs path escapes repository root: {value}")
        if not resolved.exists():
            raise ValueError(f"execution.frozen_inputs path does not exist: {value}")
        if "third_party" in path.parts:
            raise ValueError("execution.frozen_inputs must not include third_party skill cache")
    if len(set(frozen_inputs)) != len(frozen_inputs):
        raise ValueError("execution.frozen_inputs must not contain duplicates")

    control_plane = _require_mapping(execution, "control_plane")
    resume = _require_mapping(control_plane, "resume")
    resume_inputs = resume.get("frozen_inputs")
    if not isinstance(resume_inputs, list) or not resume_inputs:
        raise ValueError("execution.control_plane.resume.frozen_inputs must be non-empty")
    if resume_inputs != frozen_inputs:
        raise ValueError(
            "execution.control_plane.resume.frozen_inputs must exactly match "
            "execution.frozen_inputs"
        )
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
    local_skill_root = resolve_path(".agents/skills")
    if source_path.parent != local_skill_root:
        raise ValueError(
            f"local skill source must be a direct child of .agents/skills for {skill_id}"
        )
    if not entrypoint_path.is_file():
        raise ValueError(f"local skill entrypoint does not exist for {skill_id}: {entrypoint_path}")
    if entrypoint_path.name != "SKILL.md":
        raise ValueError(f"skill entrypoint must be SKILL.md for {skill_id}")
    if not _is_relative_to(entrypoint_path.resolve(), source_path.resolve()):
        raise ValueError(f"skill entrypoint must be inside its source directory for {skill_id}")
    try:
        _, frontmatter, body = entrypoint_path.read_text(encoding="utf-8").split("---\n", 2)
    except ValueError as error:
        raise ValueError(f"skill entrypoint must have YAML frontmatter for {skill_id}") from error
    metadata = yaml.load(frontmatter, Loader=_UniqueKeyLoader)
    if not isinstance(metadata, dict):
        raise ValueError(f"skill frontmatter must be a mapping for {skill_id}")
    if metadata.get("name") != skill_id:
        raise ValueError(f"skill frontmatter name does not match registry id for {skill_id}")
    for key in ("description", "license"):
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f"skill frontmatter {key} is required for {skill_id}")
    if "## 适用范围" not in body or "边界" not in body:
        raise ValueError(f"skill entrypoint must define scope and boundary sections for {skill_id}")
    references = skill.get("references", [])
    if references is not None:
        if not isinstance(references, list):
            raise ValueError(f"skill {skill_id} references must be a list")
        for reference in references:
            reference_path = resolve_path(reference) if isinstance(reference, str) else Path()
            if (
                not isinstance(reference, str)
                or not reference_path.is_file()
                or not _is_relative_to(reference_path.resolve(), source_path.resolve())
            ):
                raise ValueError(f"skill {skill_id} reference does not exist: {reference}")
    script = skill.get("script")
    if script is not None:
        script_path = resolve_path(script) if isinstance(script, str) else Path()
        if (
            not isinstance(script, str)
            or not script_path.is_file()
            or not _is_relative_to(script_path.resolve(), source_path.resolve())
        ):
            raise ValueError(f"skill {skill_id} script does not exist inside its source: {script}")
    upstream = skill.get("upstream", [])
    if not isinstance(upstream, list) or not upstream:
        raise ValueError(f"skill {skill_id} must record upstream provenance")


def _validate_active_skill_layout(skill_map: dict[str, dict[str, Any]], local_root: Path) -> None:
    """Ensure only registered top-level SKILL.md directories are active."""

    active_dirs = {
        path.parent.name
        for path in local_root.glob("*/SKILL.md")
        if path.is_file()
    }
    registered = set(skill_map)
    orphaned = sorted(active_dirs - registered)
    missing = sorted(registered - active_dirs)
    if orphaned:
        raise ValueError(f"unregistered active skill directories: {', '.join(orphaned)}")
    if missing:
        raise ValueError(f"registered skills missing top-level SKILL.md: {', '.join(missing)}")
    vendor = local_root / "third_party"
    if vendor.exists() and (vendor / "SKILL.md").exists():
        raise ValueError("third_party vendor cache must not expose a top-level SKILL.md")


def _validate_skill_layers(payload: dict[str, Any], skill_map: dict[str, dict[str, Any]]) -> None:
    """Ensure every registered skill belongs to exactly one local responsibility layer."""

    layers = payload.get("skill_layers")
    if not isinstance(layers, dict) or not layers:
        raise ValueError("workflow config must define non-empty skill_layers")
    seen: set[str] = set()
    for layer_id, layer in layers.items():
        if not isinstance(layer_id, str) or not layer_id:
            raise ValueError("skill layer IDs must be non-empty strings")
        if not isinstance(layer, dict) or not isinstance(layer.get("label"), str):
            raise ValueError(f"skill layer {layer_id} must define a Chinese label")
        members = layer.get("skills")
        if not isinstance(members, list) or not members:
            raise ValueError(f"skill layer {layer_id} must define a non-empty skills list")
        for skill_id in members:
            if not isinstance(skill_id, str) or skill_id not in skill_map:
                raise ValueError(f"skill layer {layer_id} references an unknown skill: {skill_id}")
            if skill_id in seen:
                raise ValueError(f"skill appears in multiple skill layers: {skill_id}")
            seen.add(skill_id)
    missing = sorted(set(skill_map) - seen)
    if missing:
        raise ValueError(f"skills missing from skill_layers: {', '.join(missing)}")


def _validate_frozen_skill_coverage(
    execution: dict[str, Any],
    payload: dict[str, Any],
    skill_map: dict[str, dict[str, Any]],
) -> None:
    """Require every active local skill and workflow objective in campaign digests."""

    hardware = load_hardware_config(payload["hardware_config"])
    required = {
        "tasks",
        "config/execution_goal.yaml",
        payload["hardware_config"],
        hardware["environment"]["setup_script"],
        "config/agent_workflow.yaml",
    }
    required.update(skill["source"] for skill in skill_map.values())
    resume = _require_mapping(_require_mapping(execution, "control_plane"), "resume")
    for label, values in (
        ("execution.frozen_inputs", execution["frozen_inputs"]),
        ("execution.control_plane.resume.frozen_inputs", resume["frozen_inputs"]),
    ):
        missing = sorted(required - set(values))
        if missing:
            raise ValueError(f"{label} is missing frozen inputs: {', '.join(missing)}")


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
        "required_evidence",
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
    _validate_frozen_inputs(execution)
    _validate_execution_policy(execution)

    providers = _require_mapping(payload, "external_skill_providers")
    for name in ("cannbot", "forgekernel", "kda"):
        provider = _require_mapping(providers, name)
        if provider.get("install_policy") != "manual" or provider.get("pin_required") is not True:
            raise ValueError(f"external provider {name} must be manually installed and pinned")
        revision = provider.get("revision")
        if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{7,40}", revision) is None:
            raise ValueError(f"external provider {name} must pin a 7-40 character commit revision")
        if not isinstance(provider.get("purpose"), str) or not provider["purpose"].strip():
            raise ValueError(f"external provider {name} must define a purpose")

    backends = _require_mapping(payload, "backends")
    target_backends = backends.get("target", [])
    expected = {"ascendc", "triton", "tilelang"}
    if set(target_backends) != expected:
        raise ValueError(f"target backends must be {sorted(expected)}")
    if backends.get("reference") != "torch" or backends.get("bringup") != "torch_npu":
        raise ValueError("reference and bringup backends must be torch and torch_npu")
    bringup_policy = _require_mapping(backends, "bringup_policy")
    if bringup_policy.get("allowed_for") != ["reference_smoke", "bringup_diagnostics"]:
        raise ValueError(
            "backends.bringup_policy.allowed_for must be reference_smoke/bringup_diagnostics"
        )
    for key in ("native_precision", "native_promotion", "host_fallback"):
        if bringup_policy.get(key) != "forbidden":
            raise ValueError(f"backends.bringup_policy.{key} must be forbidden")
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
    local_skill_root = resolve_path(payload.get("local_skill_root", ".agents/skills"))
    if not local_skill_root.is_dir():
        raise ValueError(f"local_skill_root does not exist: {local_skill_root}")
    _validate_active_skill_layout(skill_map, local_skill_root)
    _validate_skill_layers(payload, skill_map)
    _validate_frozen_skill_coverage(execution, payload, skill_map)

    local_policy = _require_mapping(payload, "local_skill_policy")
    if local_policy.get("vendor_upstream_code") is not False:
        raise ValueError("local_skill_policy.vendor_upstream_code must be false")
    if local_policy.get("require_provenance") is not True:
        raise ValueError("local_skill_policy.require_provenance must be true")
    if local_policy.get("require_license_notice") is not True:
        raise ValueError("local_skill_policy.require_license_notice must be true")
    if local_policy.get("cuda_only_skills") != "excluded":
        raise ValueError("local_skill_policy.cuda_only_skills must be excluded")
    if not (local_skill_root / "THIRD_PARTY_NOTICES.md").is_file():
        raise ValueError("local skill license notice is missing")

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
        stage_backends = stage.get("backends", target_backends)
        if (
            not isinstance(stage_backends, list)
            or not stage_backends
            or any(not isinstance(backend, str) for backend in stage_backends)
            or not set(stage_backends).issubset(expected)
        ):
            raise ValueError(f"stage {stage_id} must declare valid target backends")
        gate_id = stage.get("gate")
        if gate_id not in gates:
            raise ValueError(f"stage {stage_id} references an unknown gate {gate_id}")
        if not stage.get("output"):
            raise ValueError(f"stage {stage_id} must define an output")
    order = _require_list(payload, "execution_order")
    if len(order) != len(stages) or set(order) != set(stages):
        raise ValueError("execution_order must contain each stage exactly once")
    architecture_order = _require_mapping(execution, "rsi_architecture").get("gate_order")
    if order != architecture_order:
        raise ValueError("execution_order must exactly match execution.rsi_architecture.gate_order")
    required_dependencies = (
        ("environment", "npu_arch"),
        ("npu_arch", "task_contract"),
        ("task_contract", "task_review"),
        ("task_review", "independent_judge"),
        ("independent_judge", "api_contract"),
        ("api_contract", "baseline_integrity"),
        ("baseline_integrity", "backend_design"),
        ("backend_design", "reference_precision"),
        ("reference_precision", "candidate_implementation"),
        ("candidate_implementation", "static_precheck"),
        ("static_precheck", "ascendc_code_review"),
        ("ascendc_code_review", "npu_precision"),
        ("npu_precision", "execution_identity"),
        ("execution_identity", "benchmark"),
        ("benchmark", "performance_acceptance"),
        ("performance_acceptance", "profiling"),
        ("profiling", "profile_evidence"),
        ("profile_evidence", "promotion"),
        ("promotion", "packaging"),
        ("packaging", "knowledge"),
    )
    positions = {stage_id: index for index, stage_id in enumerate(order)}
    for before, after in required_dependencies:
        if positions[before] >= positions[after]:
            raise ValueError(f"execution_order must place {before} before {after}")
    for gate_id, gate in gates.items():
        if not isinstance(gate, dict) or gate.get("required") is not True:
            raise ValueError(f"gate {gate_id} must be required")
        evidence = gate.get("evidence")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError(f"gate {gate_id} must define a non-empty evidence path")
    promotion = _require_mapping(payload, "promotion")
    for key in (
        "require_no_regression",
        "require_profile_evidence",
        "require_execution_identity",
        "require_performance_acceptance",
        "require_hardware_match",
        "require_task_contract_hash",
        "require_candidate_commit",
    ):
        if not isinstance(promotion.get(key), bool):
            raise ValueError(f"promotion.{key} must be boolean")
    if promotion.get("repeated_runs", 0) < 3:
        raise ValueError("promotion requires at least three repeated runs")
    if promotion.get("max_coefficient_of_variation", 1) > 0.05:
        raise ValueError("promotion coefficient of variation must be <= 0.05")
    required_evidence = _require_list(payload, "required_evidence")
    if not required_evidence or any(
        not isinstance(evidence, str) or not evidence.strip() for evidence in required_evidence
    ):
        raise ValueError("required_evidence must contain non-empty paths")
    if len(set(required_evidence)) != len(required_evidence):
        raise ValueError("required_evidence must be a non-empty unique list")
    gate_evidence = {gate["evidence"] for gate in gates.values()}
    missing_evidence = sorted(gate_evidence - set(required_evidence))
    if missing_evidence:
        raise ValueError(
            "required_evidence must include every gate evidence path: "
            + ", ".join(missing_evidence)
        )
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
