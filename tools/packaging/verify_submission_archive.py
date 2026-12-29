"""Verify a submission archive in the target image without external unzip."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from tools.packaging.submit_platform import validate_archive


def main() -> None:
    archive = Path(sys.argv[1]).resolve(strict=True)
    validate_archive(archive)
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
        install_root = root / "install"
        env = {"PYTHONPATH": str(install_root)}
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from pathlib import Path; "
                "import inspect, cann_bench; "
                "assert Path(cann_bench.__file__).resolve().is_relative_to(Path.cwd().resolve()); "
                "print(inspect.signature(cann_bench.exp)); "
                "print(cann_bench.__file__)",
            ],
            cwd=install_root,
            env={**os.environ, **env},
            check=True,
        )
        subprocess.run(["bash", "build.sh"], cwd=package_root, check=True)
        wheels = list((package_root / "dist").glob("cann_bench*.whl"))
        if len(wheels) != 1:
            raise SystemExit(f"expected one wheel, found {wheels}")
        print(f"clean archive verified: {wheels[0].name}")


if __name__ == "__main__":
    main()
