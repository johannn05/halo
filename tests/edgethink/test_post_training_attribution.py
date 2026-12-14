"""Unit tests for scripts/edgethink/post_training_attribution.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import post_training_attribution as pta  # noqa: E402


def test_assert_non_gold_path_blocks_restricted_names():
    for bad in (
        Path("artifacts/owner_gold_items.jsonl"),
        Path("data/sealed_gold/final.jsonl"),
        Path("configs/reference/gold.jsonl"),
        Path("x/s4_owner_gold.jsonl"),
    ):
        with pytest.raises(ValueError):
            pta.assert_non_gold_path(bad)
    pta.assert_non_gold_path(Path("artifacts/deploy_22f/h3_qat_ple_int4_seed0/reports.json"))


def test_exact_mcnemar_and_paired_bootstrap_binary():
    # 7 rescues, 0 regressions -> 2 * 0.5^7 = 0.015625
    assert pta.exact_mcnemar_two_sided(7, 0) == pytest.approx(0.015625, abs=1e-6)
    assert pta.exact_mcnemar_two_sided(0, 0) == 1.0
    assert pta.exact_mcnemar_two_sided(19, 2) == pytest.approx(0.000221, abs=1e-6)

    vec_a = [1] * 80 + [0] * 20
    vec_b = [1] * 80 + [1] * 10 + [0] * 10
    res = pta.paired_bootstrap_binary(vec_a, vec_b, n_boot=1000, seed=42)
    assert res["n"] == 100
    assert res["delta_pp"] == pytest.approx(10.0, abs=1e-6)
    assert res["b_rescues_over_a"] == 10
    assert res["b_regressions_vs_a"] == 0
    assert res["mcnemar_exact_p"] == pytest.approx(2 * (0.5 ** 10), abs=1e-6)
    assert res["ci95_pp"][0] > 0.0


def test_holm_bonferroni_monotonic_stepdown():
    adj = pta.holm_bonferroni({"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.5})
    assert adj["a"] == pytest.approx(0.004, abs=1e-6)
    assert adj["b"] == pytest.approx(0.06, abs=1e-6)
    assert adj["c"] == pytest.approx(0.08, abs=1e-6)
    assert adj["d"] == pytest.approx(0.5, abs=1e-6)


def test_descriptive_recovery_fraction_edge_and_normal():
    r = pta.descriptive_recovery_fraction(
        label="test",
        baseline_rate=0.80,
        degraded_rate=0.70,
        recovered_rate=0.75,
        formula_desc="(R-D)/(B-D)",
        caveat="test",
    )
    assert r["initial_drop_pp"] == pytest.approx(10.0)
    assert r["recovery_gain_pp"] == pytest.approx(5.0)
    assert r["descriptive_recovery_pct"] == pytest.approx(50.0)

    r_zero = pta.descriptive_recovery_fraction(
        label="zero",
        baseline_rate=0.80,
        degraded_rate=0.80,
        recovered_rate=0.81,
        formula_desc="(R-D)/(B-D)",
        caveat="test",
    )
    assert r_zero["descriptive_recovery_fraction"] is None


def test_generated_attribution_report_invariants():
    report_path = REPO_ROOT / "logs" / "post_training_attribution_report.json"
    csv_path = REPO_ROOT / "logs" / "post_training_attribution_table.csv"
    md_path = REPO_ROOT / "docs" / "POST_TRAINING_ATTRIBUTION_ANALYSIS.md"
    if not report_path.is_file():
        pytest.skip("Attribution report not generated in this checkout")

    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["schema"] == pta.SCHEMA_VERSION
    assert data["owner_gold_accessed"] is False

    # Critical lineage check: H3-Affine-4 must be marked trained & descended from Stage-1 master
    h3_aff = data["arm_summaries"]["h3_affine_4"]
    assert h3_aff["is_trained"] is True
    assert h3_aff["parent_checkpoint"] == "stage1_bf16_master"
    assert "NOT an untrained control" in h3_aff["lineage_note"]

    # Check all required contrast IDs exist and single-seed 3-seed contrast is explicitly UNAVAILABLE
    by_id = {c["contrast_id"]: c for c in data["frozen710_contrasts"]}
    for cid in (
        "C1a_stock_bf16_vs_stock_w4_8_seed0",
        "C1a_stock_bf16_vs_stock_w4_8_3seed",
        "C1b_stock_bf16_vs_stock_w4_4_seed0",
        "C2_stock_bf16_vs_stage1_bf16_master_seed0",
        "C3_stock_w4_8_vs_trained_w4_8_seed0",
        "C4_stock_w4_4_vs_trained_w4_4_seed0",
        "C5a_stage1_master_vs_trained_w4_8_seed0",
        "C5b_stage1_master_vs_trained_w4_4_seed0",
        "C6_stage1_master_vs_h3_affine_4_seed0",
        "C7_h3_affine_4_vs_h3_qat_4_seed0",
        "C7_h3_affine_4_vs_h3_qat_4_3seed",
    ):
        assert cid in by_id
        assert by_id[cid]["status"] == "AVAILABLE"
        assert by_id[cid]["verification"]["verified_pass"] is True

    assert by_id["C1b_stock_bf16_vs_stock_w4_4_3seed"]["status"] == "UNAVAILABLE"

    # Check inference-time contrasts exist
    c8_ids = {c["contrast_id"] for c in data["inference_time_contrasts"]["h3_standalone_vs_balanced_verified_v2"]}
    assert "C8a_h3_standalone_vs_bv_v2_s1_live_240" in c8_ids
    assert "C8b_h3_standalone_vs_bv_v2_final300_primary_240" in c8_ids
    c9_ids = {c["contrast_id"] for c in data["inference_time_contrasts"]["v2_vs_v3a_validation"]}
    assert {"C9_v2_vs_v3a_h3_qat_4", "C9_v2_vs_v3a_stock_bf16"} <= c9_ids

    assert csv_path.is_file() and csv_path.stat().st_size > 1000
    assert md_path.is_file() and "H3-Affine-4" in md_path.read_text(encoding="utf-8")
