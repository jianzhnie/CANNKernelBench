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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", nargs="+", default=["level1", "level2"])
    parser.add_argument("--max-elements", type=int, default=5_000_000)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--validate-first", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    command = [
        sys.executable,
        "-m",
        "tools.benchmarks.benchmark_all",
        "--device",
        "npu:0",
        "--levels",
        *args.levels,
        "--max-elements",
        str(args.max_elements),
        "--warmup",
        str(args.warmup),
        "--iterations",
        str(args.iterations),
    ]
    validation_command = [
        sys.executable,
        "-m",
        "tools.benchmarks.validate_npu",
        "--levels",
        *args.levels,
        "--max-elements",
        str(args.max_elements),
    ]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gate": "npu_benchmark",
        "levels": args.levels,
        "validate_first": args.validate_first,
        "command": command,
        "validation_command": validation_command if args.validate_first else None,
        "status": "planned" if args.dry_run else "running",
    }
    if not args.dry_run:
        if args.validate_first:
            validation = subprocess.run(
                validation_command, cwd=ROOT, check=False, text=True, capture_output=True
            )
            payload["validation_returncode"] = validation.returncode
            payload["validation_output_tail"] = validation.stdout[-4000:]
            if validation.returncode != 0 or "\tFAIL\t" in validation.stdout:
                payload["status"] = "fail"
        if payload["status"] != "fail":
            completed = subprocess.run(command, cwd=ROOT, check=False, text=True, capture_output=True)
            payload["returncode"] = completed.returncode
            payload["output_tail"] = completed.stdout[-4000:]
            has_errors = "\tERROR\t" in completed.stdout or "\tFAIL\t" in completed.stdout
            payload["status"] = "pass" if completed.returncode == 0 and not has_errors else "fail"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] in {"planned", "pass"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
