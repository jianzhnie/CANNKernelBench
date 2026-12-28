"""Print a dependency-free overview of the CANNKernelBench workspace.

This command is intentionally usable before installing PyTorch or CANN. It is
safe for CI preflight checks and gives contributors one concise view of the
catalog, task layout, and backend source layout.

Examples:

    python -m tools.project_status
    python -m tools.project_status --check
    python -m tools.project_status --json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cann_bench._operator_catalog import ALL_OPERATORS, LEVELS, OPERATORS_BY_LEVEL
from cann_bench._operator_modules import OPERATOR_MODULES


BACKEND_LABELS = {
    "ascendc": "Ascend C",
    "tilelang": "TileLang",
    "triton": "Triton",
    "torch": "PyTorch reference",
    "torch_npu": "torch_npu",
}


@dataclass(frozen=True)
class ProjectStatus:
    """Machine-readable project layout summary."""

    operator_count: int
    catalog_count: int
    level_counts: dict[str, int]
    backend_entrypoints: dict[str, int]
    task_count: int
    task_levels: dict[str, int]
    healthy: bool
    issues: tuple[str, ...]

    def as_json(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""

        payload = asdict(self)
        payload["issues"] = list(self.issues)
        return payload


def _task_names(root: Path) -> dict[str, set[str]]:
    task_root = root / "official-tasks"
    return {
        level: {
            path.name
            for path in (task_root / level).iterdir()
            if path.is_dir()
        }
        for level in LEVELS
        if (task_root / level).is_dir()
    }


def collect_status(root: Path | None = None) -> ProjectStatus:
    """Collect layout information without importing any backend dependency."""

    root = (root or Path(__file__).resolve().parents[1]).resolve()
    task_names = _task_names(root)
    task_levels = {level: len(task_names.get(level, set())) for level in LEVELS}
    task_catalog = {
        operator_name
        for operators in task_names.values()
        for operator_name in operators
    }
    catalog_set = set(ALL_OPERATORS)

    issues: list[str] = []
    if set(OPERATOR_MODULES) != catalog_set:
        issues.append("operator module map does not match the catalog")
    missing_modules = sorted(
        {
            module_name
            for module_name in OPERATOR_MODULES.values()
            if not (root / "cann_bench" / "torch" / f"{module_name}.py").is_file()
        }
    )
    if missing_modules:
        issues.append(f"missing reference modules: {', '.join(missing_modules)}")
    if task_catalog != catalog_set:
        missing = sorted(catalog_set - task_catalog)
        extra = sorted(task_catalog - catalog_set)
        if missing:
            issues.append(f"tasks missing from official-tasks: {', '.join(missing)}")
        if extra:
            issues.append(f"unknown task directories: {', '.join(extra)}")
    for level in LEVELS:
        if task_names.get(level, set()) != set(OPERATORS_BY_LEVEL[level]):
            issues.append(f"{level} task layout does not match the operator catalog")

    backend_entrypoints: dict[str, int] = {}
    for backend in BACKEND_LABELS:
        backend_root = root / "cann_bench" / backend
        backend_entrypoints[backend] = (
            sum(
                1
                for path in backend_root.glob("*.py")
                if path.name not in {"__init__.py", "_runtime.py", "runtime.py"}
            )
            if backend_root.is_dir()
            else 0
        )
        if not backend_root.is_dir():
            issues.append(f"missing backend directory: cann_bench/{backend}")

    return ProjectStatus(
        operator_count=len(ALL_OPERATORS),
        catalog_count=len(catalog_set),
        level_counts={level: len(OPERATORS_BY_LEVEL[level]) for level in LEVELS},
        backend_entrypoints=backend_entrypoints,
        task_count=len(task_catalog),
        task_levels=task_levels,
        healthy=not issues and len(ALL_OPERATORS) == len(task_catalog),
        issues=tuple(issues),
    )


def render_status(status: ProjectStatus) -> str:
    """Render a compact terminal report with stable alignment."""

    lines = [
        "CANNKernelBench project status",
        "──────────────────────────────",
        f"Catalog     {status.catalog_count:>3} operators · {len(status.level_counts)} levels",
        f"Task specs  {status.task_count:>3} directories",
        "",
        "Levels",
    ]
    for level, count in status.level_counts.items():
        task_count = status.task_levels.get(level, 0)
        marker = "✓" if task_count == count else "!"
        lines.append(f"  {marker} {level:<7} {count:>2} operators · {task_count:>2} task specs")

    lines.extend(["", "Backend source entrypoints"])
    for backend, count in status.backend_entrypoints.items():
        lines.append(f"  {BACKEND_LABELS[backend]:<18} {count:>2} files")

    lines.extend(["", f"Health      {'PASS' if status.healthy else 'CHECK REQUIRED'}"])
    if status.issues:
        lines.extend(f"  - {issue}" for issue in status.issues)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run the project status command."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit with status 1 when task specs and catalog diverge",
    )
    args = parser.parse_args(argv)
    status = collect_status()
    if args.json:
        print(json.dumps(status.as_json(), ensure_ascii=False, indent=2))
    else:
        print(render_status(status))
    return 0 if status.healthy or not args.check else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
