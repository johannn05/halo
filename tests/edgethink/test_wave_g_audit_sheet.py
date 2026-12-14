"""CPU tests for the Wave G-Curated v3 fresh 20-item audit review sheet generator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave_g_audit_sheet as audit_sheet  # noqa: E402


def test_split_training_target_extracts_thought_and_answer():
    sample = "<|turn>model\n<|channel>thought\nstep 1\nstep 2<channel|>Final \\boxed{4}<turn|>\n"
    thought, answer = audit_sheet.split_training_target(sample)
    assert thought == "step 1\nstep 2"
    assert answer == "Final \\boxed{4}"


def test_prescreen_never_claims_human_review_and_renders_complete_sheet(tmp_path):
    items = [
        {
            "id": "wave_g_curated/openr1_math/6eca3e45-cbe1-521f-bb0a-efb49d8ec6bb",
            "component": "math",
            "source": "worked:DeepSeek-R1",
            "question": "Find a + b.",
            "reference_answer": "56",
            "tokens": {"rendered": 200, "supervised": 150},
            "provenance": {"row_identity": {"uuid": "6eca3e45"}, "worked_solution": {"boxed_appended": False}},
            "verification": {"status": "gold_confirmed_at_source"},
            "training_target_text": "<|turn>model\n<|channel>thought\n21 + 35 = 56<channel|>\\boxed{56}<turn|>\n",
        },
        {
            "id": "wave_g_curated/nemotron_science_rqa/09b77513-9dce-4ea6-9eb9-e45b513fc578",
            "component": "chemistry",
            "source": "worked:GPT-OSS-120B",
            "question": "Estimate Vmax'.",
            "reference_answer": "170",
            "tokens": {"rendered": 300, "supervised": 250},
            "provenance": {"row_identity": {"uuid": "09b77513"}, "worked_solution": {"boxed_appended": False}},
            "verification": {"status": "independent_solve_agrees"},
            "training_target_text": "<|turn>model\n<|channel>thought\n200 * 0.85<channel|>\\boxed{170}<turn|>\n",
        },
    ]
    audit_file = tmp_path / "audit.jsonl"
    audit_file.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")
    md_out = tmp_path / "sheet.md"
    json_out = tmp_path / "prescreen.json"

    record = audit_sheet.generate_audit_review(
        audit_path=audit_file,
        v3_rows_path=None,
        md_out=md_out,
        json_out=json_out,
    )
    assert record["is_human_review"] is False
    assert record["satisfies_human_audit_gate"] is False
    assert record["ai_prescreen_summary"]["acceptable_total"] == 1
    assert record["ai_prescreen_summary"]["borderline_or_flagged"] == 1
    assert all(entry["owner_verdict"] is None for entry in record["items"])

    md = md_out.read_text(encoding="utf-8")
    assert "NOT human review" in md or "NOT** human review" in md
    assert "Find a + b." in md
    assert "21 + 35 = 56" in md
    assert "Estimate Vmax'." in md
    assert "BORDERLINE_FLAGGED" in md
    assert "- [ ] **ACCEPTABLE**" in md


@pytest.mark.skipif(not audit_sheet.DEFAULT_AUDIT_PATH.is_file(), reason="local audit_20.jsonl not present")
def test_local_audit_20_sha_unmodified_and_all_20_covered(tmp_path):
    sha = audit_sheet.sha256_file(audit_sheet.DEFAULT_AUDIT_PATH)
    assert sha == audit_sheet.EXPECTED_AUDIT_SHA256
    record = audit_sheet.generate_audit_review(
        audit_path=audit_sheet.DEFAULT_AUDIT_PATH,
        v3_rows_path=audit_sheet.DEFAULT_V3_ROWS_PATH,
        md_out=tmp_path / "review.md",
        json_out=tmp_path / "prescreen.json",
    )
    assert record["total_items"] == 20
    assert record["components"] == {"math": 12, "chemistry": 6, "physics": 2}
    assert record["all_items_present_in_g1_v3"] is True
    assert record["ai_prescreen_summary"]["unreviewed"] == 0
    assert record["ai_prescreen_summary"]["acceptable_total"] == 18
    assert record["ai_prescreen_summary"]["borderline_or_flagged"] == 2
    assert record["is_human_review"] is False
    assert record["satisfies_human_audit_gate"] is False
