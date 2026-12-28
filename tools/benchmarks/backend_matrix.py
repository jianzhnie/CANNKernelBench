"""Print the standalone operator/backend implementation coverage matrix."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

ROOT = Path(__file__).parents[2]
TASK_ROOT = ROOT / "official-tasks"
BACKENDS = {
    "ascendc": "cann_bench.ascendc",
    "tilelang": "cann_bench.tilelang",
    "triton": "cann_bench.triton",
}


def operator_names() -> list[tuple[str, str]]:
    """Return the official level/operator list in stable order."""
    return [
        (level.name, task.name)
        for level in sorted(TASK_ROOT.glob("level*"))
        for task in sorted(path for path in level.iterdir() if path.is_dir())
    ]


def backend_status(module_name: str, operator: str) -> str:
    """Classify a route as native, adapter-backed, or missing."""
    module = importlib.import_module(module_name)
    native = set(getattr(module, "NATIVE_OPERATORS", ()))
    composite = set(getattr(module, "COMPOSITE_OPERATORS", ()))
    adapters = set(getattr(module, "REFERENCE_ADAPTER_OPERATORS", ()))
    if operator in native:
        return "native"
    if operator in composite:
        return "composite"
    if operator in adapters:
        return "reference_adapter"
    return "missing"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", action="store_true", help="emit machine-readable coverage")
    parser.add_argument("--output", type=Path, help="write JSON coverage to a file")
    arguments = parser.parse_args()
    for module_name in BACKENDS.values():
        importlib.import_module(module_name)
    rows = []
    for level, operator in operator_names():
        statuses = []
        for module_name in BACKENDS.values():
            statuses.append(backend_status(module_name, operator))
        rows.append((level, operator, *statuses))
    if arguments.json or arguments.output:
        payload = {
            "operators": [
                {
                    "level": level,
                    "operator": operator,
                    "ascendc": ascendc,
                    "tilelang": tilelang,
                    "triton": triton,
                }
                for level, operator, ascendc, tilelang, triton in rows
            ],
            "summary": {
                backend: {
                    status: sum(row[index] == status for row in rows)
                    for status in ("native", "composite", "reference_adapter", "missing")
                }
                for index, backend in zip((2, 3, 4), ("ascendc", "tilelang", "triton"), strict=True)
            },
        }
        rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        if arguments.output:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(rendered, encoding="utf-8")
        if arguments.json:
            print(rendered, end="")
    else:
        print("level\toperator\tascendc\ttilelang\ttriton")
        for row in rows:
            print("\t".join(row))
    if arguments.strict and any(status != "native" for row in rows for status in row[2:]):
        raise SystemExit("backend coverage is incomplete")


if __name__ == "__main__":
    main()
