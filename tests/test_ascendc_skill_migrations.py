"""Regression tests for migrated Ascend C guidance and profiling references."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tools.workflow_config import load_workflow_config

ROOT = Path(__file__).parents[1]
SKILL_ROOT = ROOT / ".agents" / "skills"


def test_ascendc_references_have_one_canonical_owner() -> None:
    backend = SKILL_ROOT / "backend-ascendc-910c"
    skill_text = (backend / "SKILL.md").read_text(encoding="utf-8")
    references = {
        "ascendc-cross-gen-migration.md": ["源平台", "GATE-0", "UNSUPPORTED"],
        "ascendc-tensor-api.md": ["Tensor API", "abi_crosswalk", "950/DAV_3510"],
    }
    for name, terms in references.items():
        path = backend / "references" / name
        assert path.is_file(), name
        text = path.read_text(encoding="utf-8")
        assert f"references/{name}" in skill_text
        for term in terms:
            assert term in text, (name, term)

    assert "ascendc-api-best-practices" in skill_text
    assert "ascendc-code-review" in skill_text

    api_skill = SKILL_ROOT / "ascendc-api-best-practices" / "SKILL.md"
    api_text = api_skill.read_text(encoding="utf-8")
    api_reference = SKILL_ROOT / "ascendc-api-best-practices" / "references" / "api-rules.md"
    assert api_reference.is_file()
    assert "references/api-rules.md" in api_text
    for term in ("DataCopyPad", "repeatTime", "910C 平台边界"):
        assert term in api_reference.read_text(encoding="utf-8")

    review_skill = SKILL_ROOT / "ascendc-code-review" / "SKILL.md"
    review_text = review_skill.read_text(encoding="utf-8")
    review_reference = SKILL_ROOT / "ascendc-code-review" / "references" / "code-review-rules.md"
    assert review_reference.is_file()
    assert "references/code-review-rules.md" in review_text
    for term in ("Host 检视清单", "P0", "SUSPICIOUS"):
        assert term in review_reference.read_text(encoding="utf-8")

    script = SKILL_ROOT / "ascendc-code-review" / "review_ascendc_code.py"
    assert script.is_file()
    config = load_workflow_config()
    item = next(entry for entry in config["skills"] if entry["id"] == "backend-ascendc-910c")
    assert "script" not in item
    assert set(item["references"]) == {
        ".agents/skills/backend-ascendc-910c/references/ascendc-cross-gen-migration.md",
        ".agents/skills/backend-ascendc-910c/references/ascendc-tensor-api.md",
    }
    review_item = next(entry for entry in config["skills"] if entry["id"] == "ascendc-code-review")
    assert review_item["script"] == ".agents/skills/ascendc-code-review/review_ascendc_code.py"
    assert ".agents/skills/ascendc-code-review/references/code-review-rules.md" in review_item["references"]
    api_item = next(entry for entry in config["skills"] if entry["id"] == "ascendc-api-best-practices")
    assert ".agents/skills/ascendc-api-best-practices/references/api-rules.md" in api_item["references"]


def test_ascendc_static_review_reports_blocking_patterns(tmp_path: Path) -> None:
    source = tmp_path / "kernel" / "bad.cpp"
    source.parent.mkdir()
    source.write_text(
        """\
__aicore__ void Kernel() {
    PipeBarrier<PIPE_ALL>();
    float value = std::sqrt(x);
    CrossCoreSetFlag<0x2, PIPE_FIX>(0);
}
""",
        encoding="utf-8",
    )
    script = SKILL_ROOT / "ascendc-code-review" / "review_ascendc_code.py"
    result = subprocess.run(
        [sys.executable, str(script), str(source), "--strict", "--json"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, result.stderr
    payload = json.loads(result.stdout)
    assert payload["valid"] is False
    rule_ids = {item["rule_id"] for item in payload["findings"]}
    assert {"KERNEL-11", "API-STD-MATH", "KERNEL-SYNC-PAIR"} <= rule_ids
    finding = payload["findings"][0]
    assert {"side", "confidence", "evidence", "fix", "verification"} <= finding.keys()
    assert "static triage only" in payload["evidence_boundary"]


def test_ascendc_static_review_accepts_clean_source(tmp_path: Path) -> None:
    source = tmp_path / "kernel" / "clean.cpp"
    source.parent.mkdir()
    source.write_text(
        """\
__aicore__ void Kernel() {
    DataCopyPad(dst, src, copy_params, pad_params);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    T max_value = row_tmp.GetValue(0);
}
""",
        encoding="utf-8",
    )
    script = SKILL_ROOT / "ascendc-code-review" / "review_ascendc_code.py"
    result = subprocess.run(
        [sys.executable, str(script), str(source), "--strict", "--json"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["valid"] is True
    assert payload["finding_count"] == 0


def test_profile_reference_is_910c_evidence_oriented() -> None:
    path = SKILL_ROOT / "performance-profile-ascend" / "references" / "ops-profiling-ascend.md"
    text = path.read_text(encoding="utf-8")
    for term in (
        "msprof",
        "设备锁",
        "theoretical",
        "reachable",
        "current",
        "binary_digest",
        "NOT VERIFIED",
    ):
        assert term in text
    profile_skill = (SKILL_ROOT / "performance-profile-ascend" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert "references/ops-profiling-ascend.md" in profile_skill


def test_dedicated_code_review_and_docs_search_skills_are_registered() -> None:
    config = load_workflow_config()
    skills = {entry["id"]: entry for entry in config["skills"]}
    review = skills["ascendc-code-review"]
    docs = skills["ascendc-docs-search"]
    api = skills["ascendc-api-best-practices"]
    assert review["script"].endswith("review_ascendc_code.py")
    assert docs["script"].endswith("find_api_docs.py")
    assert api["script"].endswith("validate_api_plan.py")
    assert (ROOT / review["entrypoint"]).is_file()
    assert (ROOT / docs["entrypoint"]).is_file()
    assert (ROOT / api["entrypoint"]).is_file()
    assert config["stages"]["ascendc_code_review"]["skill"] == "ascendc-code-review"
    assert config["stages"]["api_contract"]["skill"] == "ascendc-api-best-practices"
