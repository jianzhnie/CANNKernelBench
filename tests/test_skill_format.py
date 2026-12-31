"""统一检查本地 Skill 的中文格式和边界章节。"""

from pathlib import Path

import yaml


ROOT = Path(__file__).parents[1]
SKILLS = sorted((ROOT / ".agents" / "skills").glob("*/SKILL.md"))


def test_all_skills_have_uniform_frontmatter_and_chinese_scope() -> None:
    assert len(SKILLS) == 11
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
    assert set(names) == {
        "workflow-orchestration",
        "task-contract-review",
        "environment-ascend-910c",
        "design-ascend-910c",
        "backend-ascendc-910c",
        "backend-triton-910c",
        "backend-tilelang-910c",
        "precision-gate",
        "performance-profile-ascend",
        "candidate-lifecycle",
        "delivery-knowledge",
    }
