"""统一检查本地 Skill 的中文格式和边界章节。"""

import re
from pathlib import Path

import yaml

from tools.workflow_config import load_workflow_config


ROOT = Path(__file__).parents[1]
SKILLS = sorted((ROOT / ".agents" / "skills").glob("*/SKILL.md"))


def test_all_skills_have_uniform_frontmatter_and_chinese_scope() -> None:
    assert len(SKILLS) == len(load_workflow_config()["skills"])
    for path in SKILLS:
        text = path.read_text(encoding="utf-8")
        assert text.startswith("---\n")
        _, frontmatter, body = text.split("---\n", 2)
        metadata = yaml.safe_load(frontmatter)
        assert set(("name", "description", "license")).issubset(metadata)
        assert metadata["description"]
        assert "## 适用范围" in body
        assert "边界" in body


def test_skill_names_are_unique() -> None:
    names = []
    for path in SKILLS:
        _, frontmatter, _ = path.read_text(encoding="utf-8").split("---\n", 2)
        names.append(yaml.safe_load(frontmatter)["name"])
    assert len(names) == len(set(names))
    registered = {skill["id"] for skill in load_workflow_config()["skills"]}
    assert set(names) == registered


def test_cross_cutting_references_have_single_canonical_owner() -> None:
    skill_root = ROOT / ".agents" / "skills"
    assert not (skill_root / "backend-ascendc-910c" / "references" / "ascendc-api-best-practices.md").exists()
    assert not (skill_root / "backend-ascendc-910c" / "references" / "ascendc-code-review.md").exists()
    assert not (skill_root / "backend-ascendc-910c" / "scripts" / "review_ascendc_code.py").exists()
    assert (skill_root / "ascendc-api-best-practices" / "references" / "api-rules.md").is_file()
    assert (skill_root / "ascendc-code-review" / "references" / "code-review-rules.md").is_file()
    assert (skill_root / "ascendc-code-review" / "review_ascendc_code.py").is_file()


def test_local_skill_markdown_links_resolve() -> None:
    for skill_file in SKILLS:
        text = skill_file.read_text(encoding="utf-8")
        for target in re.findall(r"\[[^]]+\]\(([^)]+)\)", text):
            if target.startswith(("http://", "https://", "#")):
                continue
            resolved = (skill_file.parent / target.split("#", 1)[0]).resolve()
            assert resolved.is_file(), f"broken link in {skill_file}: {target}"
