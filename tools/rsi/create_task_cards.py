"""Generate validated task cards for the official operator catalog."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from tools.workflow_config import load_workflow_config, operator_level

ROOT = Path(__file__).resolve().parents[2]
CONTRACT_FILES = ["desc.md", "proto.yaml", "cases.yaml", "golden.py"]


def contract_digest(contract_root: Path) -> str:
    digest = hashlib.sha256()
    for name in CONTRACT_FILES:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update((contract_root / name).read_bytes())
    return digest.hexdigest()


def operator_modules() -> dict[str, str]:
    source = (ROOT / "kernel" / "_operator_modules.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    for node in module.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "OPERATOR_MODULES"
            for target in node.targets
        ):
            return dict(ast.literal_eval(node.value))
    raise ValueError("OPERATOR_MODULES mapping is missing")


def task_card(
    operator: str,
    workflow: dict[str, Any],
    modules: dict[str, str],
    output_root: Path,
) -> dict[str, Any]:
    level = operator_level(operator)
    contract_root = ROOT / "tasks" / level / operator
    route = workflow["backends"]["routing"][level]
    module = modules[operator]
    card = {
        "schema_version": 1,
        "operator": operator,
        "level": level,
        "target_hardware": "910c",
        "soc": "Ascend910C",
        "contract": {
            "root": f"tasks/{level}/{operator}",
            "files": CONTRACT_FILES,
            "content_sha256": contract_digest(contract_root),
        },
        "route": {
            "primary_backend": route["primary"],
            "fallback_backend": route["fallback"],
            "selected_backend": route["primary"],
            "validation_backends": route["validation"],
            "reason": "Generated from config/agent_workflow.yaml routing",
        },
        "reference": {
            "module": f"kernel/torch/{module}.py",
            "entry": operator,
        },
        "validation": {
            "cpu_command": (
                "python3 .agents/skills/operator-workflow/scripts/"
                "run_contract_gate.py"
            ),
            "npu_command": (
                "python3 .agents/skills/operator-workflow/scripts/"
                f"run_npu_benchmark.py --backend {route['primary']} "
                f"--operator {operator} --validate-first"
            ),
            "package_command": "./build.sh",
        },
        "holdout": {
            "enabled": True,
            "source": "official platform holdout or generated boundary cases",
        },
        "artifacts": str(output_root / operator),
    }
    return card


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".artifacts/rsi/task_cards"))
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=["level1", "level2", "level3", "level4", "level5"],
    )
    parser.add_argument("--operators", nargs="+")
    args = parser.parse_args(argv)

    workflow = load_workflow_config()
    modules = operator_modules()
    operators = [
        item
        for level in (args.levels or ["level1", "level2", "level3", "level4", "level5"])
        for item in workflow_operator_names(level)
    ]
    if args.operators:
        requested = set(args.operators)
        unknown = requested - set(operators)
        if unknown:
            raise SystemExit(f"unknown operators: {', '.join(sorted(unknown))}")
        operators = [item for item in operators if item in requested]
    args.output.mkdir(parents=True, exist_ok=True)
    cards = []
    for operator in operators:
        card = task_card(operator, workflow, modules, args.output)
        path = args.output / operator / "task_card.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(card, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        cards.append({"operator": operator, "level": card["level"], "path": str(path)})
    print(
        json.dumps(
            {"count": len(cards), "output": str(args.output), "cards": cards},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def workflow_operator_names(level: str) -> tuple[str, ...]:
    from kernel._operator_catalog import operators_for_level

    return operators_for_level(level)


if __name__ == "__main__":
    raise SystemExit(main())
