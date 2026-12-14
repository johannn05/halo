"""Regression tests for Final-300 CPU forensic addendum (A-F) and owner-side verifier diagnostic script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plan_b_forensic_addendum as fa  # noqa: E402
import plan_b_owner_verifier_diagnostics as ovd  # noqa: E402


def test_forensic_addendum_runs_and_verifies_all_six_items(tmp_path: Path) -> None:
    if not (fa.ORIGINAL_REPORT_DIR / "plan_b_final_report.json").is_file():
        return
    out_j = tmp_path / "addendum.json"
    out_m = tmp_path / "addendum.md"
    res = fa.generate_forensic_addendum(out_json=out_j, out_md=out_m)

    assert res["gold_accessed"] is False
    assert res["frozen_artifacts_modified"] is False
    assert res["provenance"]["original_files"]["plan_b_final_report.json"]["matches_expected"] is True
    assert res["provenance"]["original_files"]["plan_b_tables.md"]["matches_expected"] is True

    # Section A: ~30x concurrent request duration inflation separated from actual batch wall
    b2_h3 = res["section_a_compute_and_latency"]["six_way_compute_accounting"]["2_actual_b2_batch_inference_wall_time"]["h3_qat_4"]
    assert 160.0 < b2_h3["actual_batch_inference_wall_seconds"] < 170.0
    assert 29.0 < b2_h3["inflation_ratio_vs_batch_wall"] < 32.0
    assert res["section_a_compute_and_latency"]["b3_near_zero_replay_latency_audit"]["h3_qat_4"]["balanced_core"]["near_zero_cpu_replay_artifact"] is True
    assert res["section_a_compute_and_latency"]["b3_near_zero_replay_latency_audit"]["h3_qat_4"]["balanced_verified"]["latency_measurement_class"] == "sandbox_replay_only_excluding_gpu_generation"

    # Section B: -40.62 pp negative headroom captured AND fixed-population 55%/80% incremental recovery verified
    assert "h3_qat_4::balanced_verified" in res["section_b_oracle_headroom"]["affected_negative_headroom_modes"]
    h3_fp = res["section_b_oracle_headroom"]["corrected_fixed_population_180_reasoning_roots"]["h3_qat_4"]["modes"]
    assert h3_fp["balanced_verified"]["pct_of_incremental_oracle_headroom_recovered"] == 55.0
    assert h3_fp["deep_verified"]["pct_of_incremental_oracle_headroom_recovered"] == 80.0

    # Section C: fast_verified double counting isolated; balanced_verified/uniform_k3/deep_verified exact 0 excess on H3
    c_imp = res["section_c_unique_tokens"]["impact_summary"]
    assert c_imp["h3_qat_4_fast_verified_excess_tokens"] == 49815
    assert c_imp["h3_headline_token_savings_confirmed_unchanged"] is True
    assert c_imp["matched_random_180_reasoning_roots_unaffected_for_all_3_models"] is True
    h3_ratios = res["section_c_unique_tokens"]["by_model"]["h3_qat_4"]["corrected_pareto_ratios"]
    assert abs(h3_ratios["balanced_verified_vs_uniform_k3_unique_token_reduction_pct"] - 53.10) < 0.05
    assert abs(h3_ratios["balanced_verified_vs_deep_verified_unique_token_reduction_pct"] - 70.99) < 0.05

    # Section D: deep_verified statistical axis separated while preserving frozen gates
    dv_dec = res["section_d_statistical_consistency"]["three_axis_decomposition_preserving_all_frozen_gates"]["deep_verified"]
    assert dv_dec["statistical_evidence_axis"] == "STATISTICALLY_SUPPORTED_UNDER_HOLM_FAMILY_CI"
    assert dv_dec["preserved_recommended_for_deployment"] is False
    assert "FALSE_FINAL_CONFIRMATIONS_23" in dv_dec["verifier_reliability_axis"]

    # Section E: exact verifier call equation across every mode
    assert res["section_e_verifier_reliability"]["call_count_vs_outcome_count_reconciled"] is True

    # Section F: blind routing trigger decomposition
    h3_f = res["section_f_mechanistic_routing"]["by_model"]["h3_qat_4"]
    w4_f = res["section_f_mechanistic_routing"]["by_model"]["google_w4_qat"]
    bf_f = res["section_f_mechanistic_routing"]["by_model"]["stock_bf16"]
    assert h3_f["reasoning_c0_invalid_fmt_not_trunc_count"] == 0
    assert h3_f["stem_items_escalated_under_balanced_core"] == 0
    assert w4_f["reasoning_c0_invalid_fmt_not_trunc_count"] == 39
    assert bf_f["reasoning_c0_invalid_fmt_not_trunc_count"] == 24
    assert out_m.is_file() and "## F. Mechanistic Routing Trigger Analysis" in out_m.read_text(encoding="utf-8")


def test_owner_verifier_diagnostics_on_synthetic_data(tmp_path: Path) -> None:
    """Verify owner-side diagnostic script aggregates false confirmations & trigger recovery without printing gold."""
    camp = tmp_path / "camp"
    b3_h3 = camp / "b3" / "h3_qat_4"
    b3_h3.mkdir(parents=True)

    gold_item = {
        "id": "m1",
        "domain": "math",
        "family": "test_lin_eq",
        "gold": "42",
        "grader_type": "numeric",
        "tolerance": 1e-6,
    }
    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text(json.dumps(gold_item) + "\n", encoding="utf-8")

    bc_rec = {
        "id": "m1",
        "domain": "math",
        "family": "test_lin_eq",
        "chosen_text": "\\boxed{41}",
        "candidates": [
            {"text": "\\boxed{41}", "truncated": False, "valid_format": True, "completion_tokens": 500}
        ],
    }
    bv_rec = {
        "id": "m1",
        "domain": "math",
        "family": "test_lin_eq",
        "chosen_text": "\\boxed{41}",
        "candidates": [
            {
                "text": "\\boxed{41}",
                "truncated": False,
                "valid_format": True,
                "completion_tokens": 500,
                "verifier_status": "confirmed",
                "verifier_scope": "final_answer_sufficient",
                "verifier_details": {"tool": "linear_system"},
            }
        ],
    }
    (b3_h3 / "records_balanced_core.jsonl").write_text(json.dumps(bc_rec) + "\n", encoding="utf-8")
    (b3_h3 / "records_balanced_verified.jsonl").write_text(json.dumps(bv_rec) + "\n", encoding="utf-8")

    out_json = tmp_path / "owner_diag.json"
    res = ovd.run_owner_diagnostics(camp, gold_path, out_json)
    assert res["gold_or_prompts_exposed"] is False
    bv_diag = res["verifier_error_concentration"]["h3_qat_4::balanced_verified"]
    assert bv_diag["false_final_confirmations_total_candidates"] == 1
    assert bv_diag["false_final_confirmations_stopping_at_k1"] == 1
    assert bv_diag["false_final_confirmations_by_family_tool"] == {"test_lin_eq::linear_system": 1}
    bucket = res["trigger_conditional_recovery"]["h3_qat_4"]["math:clean_short_valid_no_core_esc"]
    assert bucket == {"n": 1, "c0_correct": 0, "c0_wrong": 1, "bc_correct": 0, "bv_correct": 0, "bc_rescued": 0, "bv_rescued": 0}
