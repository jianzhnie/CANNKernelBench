"""Vendor official PyTorch golden implementations into the standalone package."""
from __future__ import annotations

import ast
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "official-tasks"
PACKAGE = ROOT / "cann_bench"


def public_operator(golden: Path, name: str) -> str:
    tree = ast.parse(golden.read_text())
    definitions = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if name not in definitions:
        raise RuntimeError(f"{golden} does not define {name}")
    return name


def main() -> None:
    imports: list[str] = []
    target_root = PACKAGE / "torch"
    target_root.mkdir(parents=True, exist_ok=True)
    for level in sorted(TASKS.glob("level[345]"), key=lambda p: int(p.name[-1])):
        for task in sorted(p for p in level.iterdir() if p.is_dir()):
            golden = task / "golden.py"
            operator = public_operator(golden, task.name)
            target = target_root / f"{task.name}.py"
            shutil.copyfile(golden, target)
            imports.append(operator)

    root_init = PACKAGE / "__init__.py"
    current = root_init.read_text()
    marker = "\n# Vendored official level 3-5 PyTorch baselines.\n"
    if marker in current:
        current = current.split(marker, 1)[0].rstrip() + "\n"
    lines = [marker.rstrip()]
    for operator in imports:
        lines.append(f"from .torch.{operator} import {operator}")
    root_init.write_text(current.rstrip() + "\n\n" + "\n".join(lines) + "\n")
    print(f"generated {len(imports)} level 3-5 operators")


if __name__ == "__main__":
    main()
