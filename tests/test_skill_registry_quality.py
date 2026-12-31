"""Quality gates for the active local Skill registry."""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from tools.workflow_config import load_yaml, load_workflow_config


ROOT = Path(__file__).parents[1]
SKILL_ROOT = ROOT / ".agents" / "skills"


def test_registry_matches_top_level_active_skills() -> None:
    workflow = load_workflow_config()
    registered = {entry["id"] for entry in workflow["skills"]}
    active_dirs = {path.parent.name for path in SKILL_ROOT.glob("*/SKILL.md")}

    assert registered == active_dirs
    assert "third_party" not in registered
    assert not (SKILL_ROOT / "third_party" / "SKILL.md").exists()


def test_registry_frontmatter_and_owned_files_are_consistent() -> None:
    workflow = load_workflow_config()
    for entry in workflow["skills"]:
        skill_id = entry["id"]
        skill_root = ROOT / entry["source"]
        skill_file = ROOT / entry["entrypoint"]
        _, frontmatter, body = skill_file.read_text(encoding="utf-8").split("---\n", 2)
        metadata = yaml.safe_load(frontmatter)

        assert metadata["name"] == skill_id
        assert metadata["description"]
        assert metadata["license"]
        assert "## 适用范围" in body
        assert "边界" in body

        for reference in entry.get("references", []):
            assert (ROOT / reference).is_file()
            assert (ROOT / reference).resolve().is_relative_to(skill_root.resolve())
        script = entry.get("script")
        if script:
            script_path = ROOT / script
            assert script_path.is_file()
            assert script_path.resolve().is_relative_to(skill_root.resolve())


def test_active_skill_scripts_are_parseable() -> None:
    for path in sorted(SKILL_ROOT.glob("*/scripts/*")) + sorted(SKILL_ROOT.glob("*/review_*.py")):
        if not path.is_file():
            continue
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        elif path.suffix == ".sh":
            result = subprocess.run(
                ["bash", "-n", str(path)],
                check=False,
                capture_output=True,
                text=True,
            )
            assert result.returncode == 0, result.stderr
        else:
            pytest.fail(f"unclassified active Skill script: {path}")


def test_active_skill_text_does_not_pin_an_old_cann_version() -> None:
    active_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in SKILL_ROOT.glob("*/**/*")
        if path.is_file() and "third_party" not in path.parts and path.suffix in {".md", ".yaml"}
    )
    assert "9.2.1" not in active_text
    assert "9.1.0" not in active_text


def test_yaml_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    config = tmp_path / "duplicate.yaml"
    config.write_text("name: one\nname: two\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError, match="duplicate YAML key"):
        load_yaml(config)


def test_workflow_cli_reports_the_active_registry() -> None:
    result = subprocess.run(
        ["python3", "-m", "tools.workflow_config", "--check", "--json"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["valid"] is True
    assert len(payload["local_skills"]) == 18
