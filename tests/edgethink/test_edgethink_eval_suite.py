"""CPU unit tests for scripts/edgethink/edgethink_eval_suite.py (Cal-72 & Final-300)."""

from __future__ import annotations

import json

import pytest

from scripts.edgethink import edgethink_eval_suite as es


def test_cal72_and_final300_exact_composition_and_disjoint_families():
    assert es.ALL_CAL_FAMILIES.isdisjoint(es.ALL_FINAL_FAMILIES)
    assert len(es.ALL_CAL_FAMILIES) == 25
    assert len(es.ALL_FINAL_FAMILIES) == 38

    cal = es.generate_cal72(seed=2026120901)
    cal_struct = es.summarize_suite_structure(cal)
    assert cal_struct["total_items"] == 72
    assert cal_struct["primary_independent_roots"] == 72
    assert cal_struct["linked_robustness_variants"] == 0
    assert cal_struct["roots_by_domain"] == {"ifeval": 14, "math": 24, "stem": 20, "tool": 14}
    assert cal_struct["distinct_family_count"] == 25

    # Verify seed reproducibility
    cal_again = es.generate_cal72(seed=2026120901)
    assert cal == cal_again

    # Disposable Final-300 validation in memory
    fin = es.generate_final300(seed=9990012026)
    fin_struct = es.summarize_suite_structure(fin)
    assert fin_struct["total_items"] == 300
    assert fin_struct["primary_independent_roots"] == 240
    assert fin_struct["linked_robustness_variants"] == 60
    assert fin_struct["roots_by_domain"] == {"ifeval": 30, "math": 100, "stem": 80, "tool": 30}
    assert fin_struct["variants_by_domain"] == {"math": 30, "stem": 30}
    assert fin_struct["distinct_family_count"] == 38

    # Verify every linked robustness variant points to an existing primary root in the same family
    root_by_id = {r["id"]: r for r in fin if not r["is_robustness_variant"]}
    for v in (r for r in fin if r["is_robustness_variant"]):
        assert v["root_id"] in root_by_id
        assert v["root_id"] != v["id"]
        assert root_by_id[v["root_id"]]["family"] == v["family"]

    # Verify IFEval 50/50 thinking split on both splits
    cal_if = [r for r in cal if r["domain"] == "ifeval"]
    assert sum(1 for r in cal_if if r["thinking"]) == 7
    fin_if = [r for r in fin if r["domain"] == "ifeval"]
    assert sum(1 for r in fin_if if r["thinking"]) == 15


def test_graders_accept_correct_witnesses_and_reject_corrupted_answers():
    cal = es.generate_cal72(seed=2026120901)
    for item in cal:
        if item["domain"] == "math":
            good = f"<|channel>thought\nDone.<channel|>\\boxed{{{item['gold']}}}"
            bad = "<|channel>thought\nGuess.<channel|>\\boxed{999999999999}"
            relaxed_only = f"<|channel>thought\nDone.<channel|>Therefore the answer is {item['gold']}."
            g_good = es.grade_suite_item(item, good)
            g_bad = es.grade_suite_item(item, bad)
            g_rel = es.grade_suite_item(item, relaxed_only)
            assert g_good["strict_correct"] is True
            assert g_bad["strict_correct"] is False
            assert g_rel["strict_correct"] is False
            assert g_rel["relaxed_correct"] is True
        elif item["domain"] == "stem":
            unit = f" {item['gold_unit']}" if item.get("gold_unit") else ""
            good = f"<|channel>thought\nCalc.<channel|>\\boxed{{{item['gold']}}}"
            # Within 0.5% tolerance should pass; 50% off must fail
            val = float(item["answer"])
            near = f"{val * 1.004:.4f}"
            far = f"{val * 1.50 + 10.0:.4f}"
            assert es.grade_suite_item(item, good)["strict_correct"] is True
            assert es.grade_suite_item(item, f"<|channel>thought\nCalc.<channel|>\\boxed{{{near}{unit}}}")["strict_correct"] is True
            assert es.grade_suite_item(item, f"<|channel>thought\nCalc.<channel|>\\boxed{{{far}{unit}}}")["strict_correct"] is False
        elif item["domain"] == "ifeval":
            assert es.grade_suite_item(item, item["witness_response"])["strict_correct"] is True
            assert es.grade_suite_item(item, "")["strict_correct"] is False
        elif item["domain"] == "tool":
            assert es.grade_suite_item(item, item["witness_response"])["strict_correct"] is True
            if item["expected_calls"]:
                assert es.grade_suite_item(item, "<|channel>thought\nNope.<channel|>No tool needed.")["strict_correct"] is False
            else:
                bad_call = "<|channel>thought\nCall.<channel|><|tool_call>call:get_forecast{city:<|\"|>Boston<|\"|>}<tool_call|>"
                assert es.grade_suite_item(item, bad_call)["strict_correct"] is False


def test_verifier_blindness_and_leakage_guards():
    cal = es.generate_cal72(seed=2026120901)
    for item in cal:
        blind = es.make_blind_inference_item(item)
        es.assert_inference_item_blind(blind)
        raw_json = json.dumps(blind)
        for forbidden in ("expected_calls", "verification_proof_meta", "witness_response", "generator_seed"):
            assert forbidden not in raw_json

    # Explicit adversarial leakage tests must raise BlindnessViolationError
    with pytest.raises(es.BlindnessViolationError):
        es.assert_inference_item_blind({"id": "x", "gold": "42"})
    with pytest.raises(es.BlindnessViolationError):
        es.assert_inference_item_blind({"id": "x", "nested": [{"expected_calls": []}]})
    with pytest.raises(es.BlindnessViolationError):
        es.assert_inference_item_blind({"id": "x", "seed": 123})


def test_final300_refuses_generation_inside_dev_repo(tmp_path):
    with pytest.raises(ValueError, match="inside repository tree"):
        es.validate_outside_repo(es.REPO_ROOT / "artifacts" / "final300_leak")
    # Outside repo succeeds
    assert es.validate_outside_repo(tmp_path / "owner_final300") == (tmp_path / "owner_final300").resolve()


def test_five_level_contamination_and_family_clustered_bootstrap():
    cal = es.generate_cal72(seed=2026120901)
    disp = es.generate_final300(seed=9990012026)
    contam = es.run_five_level_non_sealed_contamination_check(disp, {"cal72": [r["prompt"] for r in cal]})
    assert contam["passed"] is True
    assert all(v == 0 for v in contam["hit_counts"].values())

    # Family-clustered bootstrap separates primary roots (240) from robustness variants (60)
    recs_a = [{"id": r["id"], "family": r["family"], "root_id": r["root_id"], "is_robustness_variant": r["is_robustness_variant"], "strict_correct": True} for r in disp]
    recs_b = [{"id": r["id"], "family": r["family"], "root_id": r["root_id"], "is_robustness_variant": r["is_robustness_variant"], "strict_correct": (i % 2 == 0)} for i, r in enumerate(disp)]
    boot = es.family_clustered_paired_bootstrap(recs_a, recs_b, primary_roots_only=True, n_resamples=500, seed=0)
    assert boot["n_items"] == 240
    assert boot["distinct_clusters"] == 38
    assert boot["delta_pp"] > 0
