"""Record a candidate rollback without deleting its evidence."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--replacement-commit")
    args = parser.parse_args(argv)
    args.candidate.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "rolled_back_at": datetime.now(timezone.utc).isoformat(),
        "candidate": str(args.candidate),
        "reason": args.reason,
        "replacement_commit": args.replacement_commit,
        "state": "DISCARDED",
    }
    (args.candidate / "ROLLBACK.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
