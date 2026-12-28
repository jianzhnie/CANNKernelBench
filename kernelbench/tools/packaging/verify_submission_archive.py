"""Verify a submission archive in the target image without external unzip."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def main() -> None:
    archive = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="cannbench-clean-") as temp:
        root = Path(temp)
        with zipfile.ZipFile(archive) as source:
            source.extractall(root)
        package_root = root
        top_level = [path for path in root.iterdir() if path.is_dir()]
        if len(top_level) == 1 and (top_level[0] / "setup.py").exists():
            package_root = top_level[0]
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-build-isolation",
                "--target",
                str(root / "install"),
                ".",
            ],
            cwd=package_root,
            check=True,
        )
        env = {"PYTHONPATH": str(root / "install")}
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import inspect, cann_bench; "
                "print(inspect.signature(cann_bench.exp)); "
                "print(cann_bench.__file__)",
            ],
            cwd=package_root,
            env={**__import__("os").environ, **env},
            check=True,
        )
        subprocess.run(["bash", "build.sh"], cwd=package_root, check=True)
        wheels = list((package_root / "dist").glob("*.whl"))
        if len(wheels) != 1:
            raise SystemExit(f"expected one wheel, found {wheels}")
        print(f"clean archive verified: {wheels[0].name}")


if __name__ == "__main__":
    main()
