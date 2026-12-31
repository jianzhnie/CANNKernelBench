"""Serialize benchmark and profile commands per Ascend device."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEVICE_PATTERN = re.compile(r"npu:(\d+)")


def normalize_device(device: str) -> str:
    """Normalize a device index or an ``npu:<index>`` value."""

    candidate = device if device.startswith("npu:") else f"npu:{device}"
    if DEVICE_PATTERN.fullmatch(candidate) is None:
        raise ValueError(f"invalid Ascend device {device!r}")
    return candidate


def device_index(device: str) -> str:
    """Return the physical device index used by Ascend environment variables."""

    match = DEVICE_PATTERN.fullmatch(normalize_device(device))
    assert match is not None
    return match.group(1)


def device_slug(device: str) -> str:
    """Return a filesystem-safe lock name for one device."""

    return normalize_device(device).replace(":", "-")


@contextmanager
def acquire_device_lock(
    device: str,
    *,
    kind: str,
    lock_root: Path,
    timeout_seconds: float,
    poll_seconds: float = 0.2,
) -> Iterator[str]:
    """Hold the exclusive lock shared by benchmark and profile processes."""

    if kind not in {"benchmark", "profile"}:
        raise ValueError("lock kind must be benchmark or profile")
    selected = normalize_device(device)
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_path = lock_root / f"{device_slug(selected)}.lock"
    started = time.monotonic()
    with lock_path.open("a+", encoding="utf-8") as handle:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - started >= timeout_seconds:
                    raise TimeoutError(
                        f"timed out waiting for {selected} {kind} lock after "
                        f"{timeout_seconds:.1f}s"
                    )
                time.sleep(poll_seconds)
        metadata = {
            "pid": os.getpid(),
            "device": selected,
            "kind": kind,
            "acquired_at": datetime.now(timezone.utc).isoformat(),
        }
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        handle.flush()
        try:
            yield selected
        finally:
            handle.seek(0)
            handle.truncate()
            handle.flush()
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def acquire_any_device(
    devices: list[str],
    *,
    kind: str,
    lock_root: Path,
    timeout_seconds: float,
) -> tuple[str, AbstractContextManager[str]]:
    """Acquire the first available device and return its lock context manager."""

    # The returned context manager is created after the probe. The caller must
    # enter it immediately, so another process cannot observe a stale choice.
    deadline = time.monotonic() + timeout_seconds
    while True:
        for device in devices:
            selected = normalize_device(device)
            context = acquire_device_lock(
                selected,
                kind=kind,
                lock_root=lock_root,
                timeout_seconds=0,
            )
            try:
                acquired = context.__enter__()
            except TimeoutError:
                continue
            return acquired, context
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"timed out waiting for an available device after {timeout_seconds:.1f}s"
            )
        time.sleep(0.2)


def _run_command(args: argparse.Namespace) -> int:
    if not args.command:
        raise ValueError("a command is required after --")
    command = [argument.replace("{device}", args.selected_device) for argument in args.command]
    environment = os.environ.copy()
    environment["CANNKB_NPU_DEVICE"] = args.selected_device
    environment["ASCEND_DEVICE_ID"] = device_index(args.selected_device)
    completed = subprocess.run(command, cwd=ROOT, env=environment, check=False)
    return completed.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="npu:<index>, an index, or auto")
    parser.add_argument("--kind", choices=("benchmark", "profile"), required=True)
    parser.add_argument("--config", default="config/agent_workflow.yaml")
    parser.add_argument("--lock-root", type=Path)
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    try:
        from tools.workflow_config import load_workflow_config, resolve_path

        workflow = load_workflow_config(args.config)
        npu_policy = workflow["execution"]["npu"]
        lock_policy = npu_policy["device_lock"]
        if lock_policy["enabled"] is not True:
            raise ValueError("execution.npu.device_lock.enabled must be true")
        devices = list(npu_policy["devices"])
        if args.lock_root is None:
            args.lock_root = resolve_path(lock_policy["root"])
        if args.timeout_seconds is None:
            args.timeout_seconds = float(lock_policy["timeout_seconds"])
        args.lock_root = (
            args.lock_root if args.lock_root.is_absolute() else resolve_path(args.lock_root)
        )
        if args.device == "auto":
            args.selected_device, context = acquire_any_device(
                devices,
                kind=args.kind,
                lock_root=args.lock_root,
                timeout_seconds=args.timeout_seconds,
            )
        else:
            args.selected_device = normalize_device(args.device)
            context = acquire_device_lock(
                args.selected_device,
                kind=args.kind,
                lock_root=args.lock_root,
                timeout_seconds=args.timeout_seconds,
            )
            args.selected_device = context.__enter__()
        try:
            print(f"NPU-DEVICE-LOCK {args.kind} {args.selected_device}", flush=True)
            return _run_command(args)
        finally:
            context.__exit__(None, None, None)
    except (OSError, TimeoutError, ValueError) as error:
        print(f"NPU-DEVICE-LOCK-FAIL {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
