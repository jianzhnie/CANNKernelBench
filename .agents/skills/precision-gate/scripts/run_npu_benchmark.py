"""Run or preview the synchronized NPU benchmark gate."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEVICE_LOCK_ROOT = ROOT / ".agents" / "skills" / "performance-profile-ascend" / "scripts"
if str(DEVICE_LOCK_ROOT) not in sys.path:
    sys.path.insert(0, str(DEVICE_LOCK_ROOT))

from npu_device_lock import (  # noqa: E402
    acquire_any_device,
    acquire_device_lock,
    normalize_device,
)

from tools.workflow_config import load_workflow_config, resolve_path  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", nargs="+", default=["level1", "level2"])
    parser.add_argument("--max-elements", type=int, default=5_000_000)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--validate-first", action="store_true")
    parser.add_argument(
        "--backend",
        choices=["reference", "ascendc", "tilelang", "triton"],
        default="reference",
        help="backend package to validate and benchmark",
    )
    parser.add_argument("--operator", help="validate and benchmark one operator")
    parser.add_argument("--device", default="auto", help="npu:<index>, an index, or auto")
    parser.add_argument("--config", default="config/agent_workflow.yaml")
    parser.add_argument("--lock-timeout-seconds", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    workflow = load_workflow_config(args.config)
    verification_policy = workflow["execution"]["verification"]
    npu_policy = workflow["execution"]["npu"]
    lock_policy = npu_policy["device_lock"]
    devices = list(npu_policy["devices"])
    lock_root = resolve_path(lock_policy["root"])
    timeout_seconds = (
        float(args.lock_timeout_seconds)
        if args.lock_timeout_seconds is not None
        else float(lock_policy["timeout_seconds"])
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gate": "npu_benchmark",
        "levels": args.levels,
        "backend": args.backend,
        "operator": args.operator,
        "validate_first": args.validate_first,
        "requested_device": args.device,
        "device": None,
        "lock": {
            "enabled": lock_policy["enabled"],
            "root": str(lock_root),
            "timeout_seconds": timeout_seconds,
            "kind": "benchmark",
        },
        "command": None,
        "validation_command": None,
        "status": "planned" if args.dry_run else "running",
    }
    if args.device == "auto":
        selected = devices[0]
    else:
        selected = normalize_device(args.device)
        if selected not in devices:
            raise ValueError(f"device {selected} is not listed in execution.npu.devices")

    static_script = resolve_path(verification_policy["static_checker"])
    static_command = None
    if args.backend == "triton" and args.operator:
        static_command = [
            sys.executable,
            str(static_script),
            "--module",
            str(ROOT / "kernel" / "triton" / f"{args.operator}.py"),
            "--operator",
            args.operator,
            "--json",
            "--strict",
        ]
        payload["triton_static_check_command"] = static_command
    elif args.backend == "triton" and args.validate_first:
        raise ValueError("--operator is required for Triton precision validation")

    def run_static_check() -> bool:
        if static_command is None:
            return True
        completed = subprocess.run(
            static_command, cwd=ROOT, check=False, text=True, capture_output=True
        )
        payload["triton_static_check_returncode"] = completed.returncode
        payload["triton_static_check_output"] = completed.stdout[-12000:]
        payload["triton_static_check_stderr"] = completed.stderr[-4000:]
        try:
            payload["triton_static_check"] = json.loads(completed.stdout)
        except json.JSONDecodeError:
            payload["triton_static_check"] = {"valid": False, "raw": completed.stdout}
        return completed.returncode == 0

    def run_locked(device: str) -> None:
        command = [
            sys.executable,
            "-m",
            "tools.benchmarks.benchmark_all",
            "--device",
            device,
            "--backend",
            args.backend,
            "--levels",
            *args.levels,
            "--max-elements",
            str(args.max_elements),
            "--warmup",
            str(args.warmup),
            "--iterations",
            str(args.iterations),
        ]
        if args.operator:
            command.extend(["--operator", args.operator])
        validation_command = [
            sys.executable,
            "-m",
            "tools.benchmarks.validate_npu",
            "--device",
            device,
            "--backend",
            args.backend,
            "--levels",
            *args.levels,
            "--max-elements",
            str(args.max_elements),
        ]
        if args.operator:
            validation_command.extend(["--operator", args.operator])
        payload["device"] = device
        payload["command"] = command
        payload["validation_command"] = validation_command if args.validate_first else None
        if args.validate_first:
            validation = subprocess.run(
                validation_command, cwd=ROOT, check=False, text=True, capture_output=True
            )
            payload["validation_returncode"] = validation.returncode
            payload["validation_output_tail"] = validation.stdout[-4000:]
            if validation.returncode != 0 or "\tFAIL\t" in validation.stdout:
                payload["status"] = "fail"
        if payload["status"] != "fail":
            completed = subprocess.run(
                command, cwd=ROOT, check=False, text=True, capture_output=True
            )
            payload["returncode"] = completed.returncode
            payload["output_tail"] = completed.stdout[-4000:]
            has_errors = "\tERROR\t" in completed.stdout or "\tFAIL\t" in completed.stdout
            payload["status"] = "pass" if completed.returncode == 0 and not has_errors else "fail"

    static_passed = True
    if not args.dry_run:
        static_passed = run_static_check()
        if not static_passed:
            payload["status"] = "fail"
    if not args.dry_run and static_passed:
        if lock_policy["enabled"] is not True:
            raise ValueError("execution.npu.device_lock.enabled must be true")
        if args.device == "auto":
            selected, context = acquire_any_device(
                devices,
                kind="benchmark",
                lock_root=lock_root,
                timeout_seconds=timeout_seconds,
            )
        else:
            context = acquire_device_lock(
                selected,
                kind="benchmark",
                lock_root=lock_root,
                timeout_seconds=timeout_seconds,
            )
            selected = context.__enter__()
        try:
            run_locked(selected)
        finally:
            context.__exit__(None, None, None)
    else:
        payload["device"] = selected
        payload["command"] = [
            sys.executable,
            "-m",
            "tools.benchmarks.benchmark_all",
            "--device",
            selected,
            "--backend",
            args.backend,
            "--levels",
            *args.levels,
        ]
        if args.operator:
            payload["command"].extend(["--operator", args.operator])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] in {"planned", "pass"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
