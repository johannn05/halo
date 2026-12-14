"""CPU unit tests for scripts/edgethink/ingest_supp_reports_audit.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ingest_supp_reports_audit as audit  # noqa: E402


def test_validate_aggregate_reports_dir_blocks_gold_and_sealed_paths(tmp_path: Path) -> None:
    for bad_name in ("edgethink_s4_advmath_owner", "edgethink_final300_sealed", "owner_gold", "reference"):
        bad_dir = tmp_path / bad_name
        bad_dir.mkdir()
        with pytest.raises(ValueError, match="forbidden gold/sealed"):
            audit.validate_aggregate_reports_dir(bad_dir)


def test_find_forbidden_keys_catches_nested_gold_leakage() -> None:
    clean = {"schema": "ok", "arms": {"a": {"strict_accuracy": 0.9}}}
    assert audit.find_forbidden_keys(clean) == []
    leaky = {"schema": "bad", "items": [{"id": "1", "gold_answer": "42", "prompt": "hi"}]}
    hits = audit.find_forbidden_keys(leaky)
    assert "items[0].gold_answer" in hits
    assert "items[0].prompt" in hits


def test_ingest_and_audit_detects_missing_files_and_invariant_failure(tmp_path: Path) -> None:
    rep_dir = tmp_path / "supp_reports"
    rep_dir.mkdir()
    # Write a minimal valid S1 file and a broken S2 file (wrong n_items)
    (rep_dir / "s1_scored_h3_qat_4.json").write_text(
        json.dumps(
            {
                "schema": "edgethink.live_conditional_scored.v2",
                "arm_id": "h3_qat_4",
                "arms": {"live_standalone_k1": {"n_items": 240, "strict_correct": 212, "strict_accuracy": 0.8833}},
            }
        ),
        encoding="utf-8",
    )
    (rep_dir / "s2_mmlu_pro_700_scored_h3_qat_4.json").write_text(
        json.dumps(
            {
                "schema": "edgethink.gi2_mmlu_pro_report.v2",
                "n_items": 699,
                "missing_confidence_k1_count": 27,
                "k1_calibration": {"n": 673, "ece": 0.3581, "brier": 0.3581},
            }
        ),
        encoding="utf-8",
    )
    res = audit.ingest_and_audit(rep_dir)
    assert res["owner_gold_accessed"] is False
    assert res["completeness"]["required_core_complete"] is False
    assert len(res["completeness"]["missing_required_diagnostic_addendum"]) == 5
    assert res["integrity"]["all_invariants_passed"] is False


def test_real_supp_reports_dir_if_present() -> None:
    real_dir = audit.DEFAULT_REPORTS_DIR
    if not real_dir.is_dir():
        pytest.skip("parent edgethink_supp_reports directory not present")
    res = audit.ingest_and_audit(real_dir)
    assert res["owner_gold_accessed"] is False
    assert res["completeness"]["required_core_complete"] is True
    assert res["completeness"]["required_core_present"] == 19
    assert res["integrity"]["zero_leakage_keys"] is True
    assert res["integrity"]["schema_mismatches"] == []
    assert res["integrity"]["all_invariants_passed"] is True
