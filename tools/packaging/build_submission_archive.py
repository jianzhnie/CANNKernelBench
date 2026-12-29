"""Create a clean CANNBench ZIP from the repository or an RSI snapshot."""

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

_IGNORE = shutil.ignore_patterns(
    "build",
    "dist",
    "*.egg-info",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    "*.log",
    "*.json",
    "*.csv",
)


def _write_archive(stage_root: Path, output_path: Path, archive_root: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(stage_root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(archive_root))
    return output_path


def create_submission_archive(output_path: Path) -> Path:
    """Copy the repository submission template with one outer directory."""
    if output_path.exists():
        raise FileExistsError(f"submission archive already exists: {output_path}")
    repository_root = Path(__file__).resolve().parents[2]
    source_path = repository_root
    outer_name = "cannbench-all-levels"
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
                    ignore=_IGNORE,
                )
            else:
                shutil.copy2(source_entry, target_entry)
        return _write_archive(stage_root, output_path, stage_root.parent)


def create_snapshot_archive(source_path: Path, output_path: Path) -> Path:
    """Create a direct-root archive from a completed RSI snapshot."""

    source_path = source_path.resolve(strict=True)
    if output_path.exists():
        raise FileExistsError(f"submission archive already exists: {output_path}")
    with tempfile.TemporaryDirectory(prefix="cannbench-snapshot-") as temporary_directory:
        stage_root = Path(temporary_directory) / "submission"
        shutil.copytree(source_path, stage_root, ignore=_IGNORE)
        for path in stage_root.rglob("IMPLEMENTATION.md"):
            path.unlink()
        return _write_archive(stage_root, output_path, stage_root)


def main() -> None:
    """Parse the output path and create the submission archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source",
        type=Path,
        help="build from an RSI snapshot instead of the repository submission template",
    )
    arguments = parser.parse_args()
    if arguments.source is None:
        archive = create_submission_archive(arguments.output)
    else:
        archive = create_snapshot_archive(arguments.source, arguments.output)
    print(archive)


if __name__ == "__main__":
    main()
