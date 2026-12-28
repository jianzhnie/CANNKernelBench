"""Load and validate the declarative CANNKernelBench Agent workflow."""

from __future__ import annotations

import argparse
import json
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

    from cann_bench._operator_catalog import OPERATOR_LEVEL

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
