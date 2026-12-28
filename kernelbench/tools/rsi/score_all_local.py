"""Compute a legacy speedup diagnostic from synchronized CPU/NPU measurements.

This metric is deliberately separate from CANNBench's HAP score. Use
score_cannbench_local.py with platform baseline and hardware anchors for the
platform-aligned local estimate.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import re
from pathlib import Path
from typing import Any

import torch
import yaml


_TIMING = re.compile(r"^([0-9]+(?:\.[0-9]+)?) us$")
_TASK_ROOT = Path(__file__).parents[2] / "official-tasks"
_GOAL_CONFIG = Path(__file__).parents[2] / "config" / "execution_goal.yaml"
_PACKAGE = "kernelbench.cann_bench"


def load_local_score_target() -> float:
    """Read the active local score threshold from the project goal config."""
    payload = yaml.safe_load(_GOAL_CONFIG.read_text(encoding="utf-8"))
    target = payload.get("local_score_target_exclusive")
    if not isinstance(target, int | float):
        raise ValueError(f"invalid local score target in {_GOAL_CONFIG}")
    return float(target)


def read_timings(path: Path) -> dict[str, float | None]:
    values: dict[str, float | None] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) < 2 or not fields[0].startswith("level"):
            continue
        match = _TIMING.fullmatch(fields[1].strip())
        values[fields[0]] = float(match.group(1)) if match else None
    return values


def _load_golden(task_dir: Path) -> Any:
    spec = importlib.util.spec_from_file_location(
        f"local_score_golden_{task_dir.name}", task_dir / "golden.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {task_dir / 'golden.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compare(actual: Any, expected: Any) -> None:
    if isinstance(expected, (tuple, list)):
        if not isinstance(actual, (tuple, list)) or len(actual) != len(expected):
            raise AssertionError("output structure differs")
        for got, want in zip(actual, expected, strict=True):
            _compare(got, want)
        return
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise AssertionError("output mapping differs")
        for key in expected:
            _compare(actual[key], expected[key])
        return
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor):
            raise AssertionError("tensor output expected")
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        return
    if actual != expected:
        raise AssertionError(f"scalar output differs: {actual!r} != {expected!r}")


def precision_check(task_dir: Path, package: Any) -> tuple[bool, str]:
    from kernelbench.tools.benchmarks.benchmark_all import call_operator, load_case

    payload = yaml.safe_load((task_dir / "cases.yaml").read_text(encoding="utf-8"))
    case, _ = load_case(
        task_dir,
        torch.device("cpu"),
        torch.Generator(device="cpu").manual_seed(20261227),
    )
    inputs, attrs = case
    golden = _load_golden(task_dir)
    ref = call_operator(golden.__dict__[task_dir.name], inputs, attrs)
    candidate = call_operator(getattr(package, task_dir.name), inputs, attrs)
    _compare(candidate, ref)
    return True, "pass"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=Path, required=True)
    parser.add_argument("--cpu", type=Path, required=True)
    args = parser.parse_args()
    local_score_target = load_local_score_target()
    npu = read_timings(args.npu)
    cpu = read_timings(args.cpu)
    package = importlib.import_module(_PACKAGE)
    total = 0.0
    measured = 0
    precision_pass = 0
    rows: list[tuple[str, float | None, float | None, float | None, bool, str]] = []
    for level_dir in sorted(_TASK_ROOT.iterdir()):
        if not level_dir.is_dir() or not level_dir.name.startswith("level"):
            continue
        for task_dir in sorted(path for path in level_dir.iterdir() if path.is_dir()):
            key = f"{level_dir.name}/{task_dir.name}"
            try:
                ok, reason = precision_check(task_dir, package)
            except Exception as exc:  # noqa: BLE001
                ok, reason = False, f"{type(exc).__name__}: {exc}"
            precision_pass += int(ok)
            npu_us, cpu_us = npu.get(key), cpu.get(key)
            if ok and npu_us and cpu_us:
                speedup = cpu_us / npu_us
                points = 100.0 * min(3.0, max(0.0, speedup))
                total += points
                measured += 1
            else:
                speedup, points = None, 0.0
            rows.append((key, cpu_us, npu_us, speedup, ok, reason))
    print(f"local_score={total:.3f}")
    print(
        f"local_target={local_score_target:.0f} "
        f"target_reached={'true' if total > local_score_target else 'false'}"
    )
    print(
        f"operators={len(rows)} measured={measured} "
        f"precision={precision_pass}/{len(rows)}"
    )
    print("operator\tcpu_us\tnpu_us\tspeedup\tpoints\tprecision")
    for key, cpu_us, npu_us, speedup, ok, reason in rows:
        points = (
            100.0 * min(3.0, max(0.0, speedup))
            if speedup is not None and ok
            else 0.0
        )
        print(
            f"{key}\t{cpu_us if cpu_us is not None else 'SKIP'}\t"
            f"{npu_us if npu_us is not None else 'SKIP'}\t"
            f"{speedup if speedup is not None else 'SKIP'}\t{points:.3f}\t"
            f"{'PASS' if ok else 'FAIL'} ({reason})"
        )


if __name__ == "__main__":
    main()
