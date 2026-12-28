"""Build a clean direct-root ZIP from a completed RSI snapshot."""

from __future__ import annotations

import shutil
import sys
import tempfile
import zipfile
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: build_best_submission.py SNAPSHOT OUTPUT_ZIP")
    source = Path(sys.argv[1]).resolve(strict=True)
    output = Path(sys.argv[2]).resolve()
    if output.exists():
        output.unlink()
    ignored = shutil.ignore_patterns(
        "build", "dist", "*.egg-info", "__pycache__", "*.pyc", "*.pyo", "*.log"
    )
    with tempfile.TemporaryDirectory(prefix="cannbench-best-") as temp:
        stage = Path(temp) / "submission"
        shutil.copytree(source, stage, ignore=ignored)
        for path in stage.rglob("*"):
            if path.is_file() and path.name == "IMPLEMENTATION.md":
                path.unlink()
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(stage))
    print(output)


if __name__ == "__main__":
    main()
