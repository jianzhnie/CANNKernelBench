"""Create a clean CANNBench ZIP from the all official levels source tree."""

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path


def create_submission_archive(output_path: Path) -> Path:
    """Copy the submission template into a clean archive with one outer directory."""
    if output_path.exists():
        raise FileExistsError(f"submission archive already exists: {output_path}")
    repository_root = Path(__file__).resolve().parents[2]
    source_path = repository_root
    outer_name = "cannbench-all-levels"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="cannbench-all-levels-"
    ) as temporary_directory:
        stage_root = Path(temporary_directory) / outer_name
        stage_root.mkdir(parents=True)
        for entry_name in ("setup.py", "build.sh", "pyproject.toml", "README.md", "cann_bench"):
            source_entry = source_path / entry_name
            target_entry = stage_root / entry_name
            if source_entry.is_dir():
                shutil.copytree(
                    source_entry,
                    target_entry,
                    ignore=shutil.ignore_patterns(
                        "build",
                        "dist",
                        "*.egg-info",
                        "__pycache__",
                        "*.pyc",
                        "*.pyo",
                        "*.log",
                        "*.json",
                        "*.csv",
                    ),
                )
            else:
                shutil.copy2(source_entry, target_entry)
        with zipfile.ZipFile(
            output_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for path in sorted(stage_root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(stage_root.parent))
    return output_path


def main() -> None:
    """Parse the output path and create the submission archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    print(create_submission_archive(arguments.output))


if __name__ == "__main__":
    main()
