"""Regression & invariant tests for the unified 6-stage post-training attribution builder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_unified_attribution_table as attr  # noqa: E402


def test_exact_mcnemar_known_values_and_guards() -> None:
    assert attr.exact_mcnemar_p(0, 0) == 1.0
    assert attr.exact_mcnemar_p(5, 5) == 1.0
    assert round(attr.exact_mcnemar_p(11, 3), 6) == 0.057373
    assert round(attr.exact_mcnemar_p(19, 2), 6) == 0.000221
    assert attr.exact_mcnemar_p(2, 19) == attr.exact_mcnemar_p(19, 2)
    with pytest.raises(ValueError):
        attr.exact_mcnemar_p(-1, 3)


def test_holm_bonferroni_step_down_monotone_and_clamped() -> None:
    raw = {"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.50}
    adj = attr.holm_bonferroni(raw)
    # Sorted: a(0.01)*4=0.04, c(0.03)*3=0.09, b(0.04)*2=0.08 -> clamped up to 0.09, d(0.50)*1=0.50
    assert adj["a"] == 0.04
    assert adj["c"] == 0.09
    assert adj["b"] == 0.09
    assert adj["d"] == 0.50
    assert all(0.0 <= v <= 1.0 for v in adj.values())
    with pytest.raises(ValueError):
        attr.holm_bonferroni({"bad": 1.2})


def test_paired_binary_contrast_deterministic_and_fail_loud() -> None:
    arm = {f"i{k}": (k < 7) for k in range(10)}
    base = {f"i{k}": (k < 4) for k in range(10)}
    c1 = attr.paired_binary_contrast(arm, base, draws=1000, seed=42)
    c2 = attr.paired_binary_contrast(arm, base, draws=1000, seed=42)
    assert c1 == c2
    assert c1["n"] == 10
    assert c1["wins"] == 3
    assert c1["losses"] == 0
    assert c1["net"] == 3
    assert c1["diff_pp"] == 30.0
    assert c1["ci95_pp"][0] <= c1["diff_pp"] <= c1["ci95_pp"][1]
    assert round(c1["mcnemar_exact_p"], 6) == 0.25

    with pytest.raises(ValueError):
        attr.paired_binary_contrast({"a": True}, {"b": True}, draws=100)
    with pytest.raises(ValueError):
        attr.paired_binary_contrast({}, {}, draws=100)


def test_descriptive_loss_and_recovery_fractions_exact_and_sign_safe() -> None:
    # Exact Seed-0 MMLU-Pro counts: S1=162, S2=160, S3a=162, S3b=154, S4=141, S5=150 (n=240)
    res = attr.compute_descriptive_loss_recovery(162, 160, 162, 154, 141, 150, 240)
    fr = res["descriptive_fractions_pct"]
    assert res["deltas_pp"]["s2_minus_s1_master"] == -0.83
    assert res["deltas_pp"]["s4_minus_s2_total_deploy_quant"] == -7.92
    assert res["deltas_pp"]["s5_minus_s4_waved_recovery"] == 3.75
    assert res["deltas_pp"]["s5_minus_s1_net_end_to_end"] == -5.0
    assert fr["master_share_of_s1_to_s4_drop_pct"] == 9.5
    assert fr["deploy_quant_share_of_s1_to_s4_drop_pct"] == 90.5
    assert fr["waved_recovery_of_s2_to_s4_deploy_drop_pct"] == 47.4
    assert fr["waved_recovery_of_s1_to_s4_drop_pct"] == 42.9
    assert fr["master_share_of_net_s1_to_s5_deficit_pct"] == 16.7
    assert fr["post_master_share_of_net_s1_to_s5_deficit_pct"] == 83.3

    # When S2 > S1 and S4 < S1 (e.g., dev_math_relaxed: 85 -> 88 -> 85 -> 82 -> 76 -> 86, n=150),
    # S1->S4 drop shares are omitted (None) to avoid sign-flipped >100% shares, while S2->S4
    # Wave-D recovery (10 / 12 = 83.3%) is well-defined and exact.
    res_rel = attr.compute_descriptive_loss_recovery(85, 88, 85, 82, 76, 86, 150)
    assert res_rel["descriptive_fractions_pct"]["master_share_of_s1_to_s4_drop_pct"] is None
    assert res_rel["descriptive_fractions_pct"]["deploy_quant_share_of_s1_to_s4_drop_pct"] is None
    assert res_rel["descriptive_fractions_pct"]["waved_recovery_of_s2_to_s4_deploy_drop_pct"] == 83.3
    assert "attribution_note" in res_rel

    # When S4 >= S1 (e.g., dev_math_strict: 70 -> 88 -> 84 -> 82 -> 75 -> 85, n=150),
    # S1->S4 drop fractions must be None rather than sign-flipped percentages,
    # while S2->S4 deploy drop recovery (10 / 13 = 76.9%) IS well-defined.
    res_math = attr.compute_descriptive_loss_recovery(70, 88, 84, 82, 75, 85, 150)
    fr_math = res_math["descriptive_fractions_pct"]
    assert fr_math["master_share_of_s1_to_s4_drop_pct"] is None
    assert fr_math["waved_recovery_of_s1_to_s4_drop_pct"] is None
    assert fr_math["waved_recovery_of_s2_to_s4_deploy_drop_pct"] == 76.9
    assert fr_math["master_share_of_net_s1_to_s5_deficit_pct"] is None


def test_strict_vs_relaxed_decomposition_separates_formatting_from_reasoning() -> None:
    # Construct synthetic 100-item pools for the 5 referenced arms
    def mk_arm(strict_n: int, relaxed_n: int, boxed_n: int) -> dict[str, dict[str, bool]]:
        return {
            "dev_math_strict": {f"m{i}": i < strict_n for i in range(100)},
            "dev_math_relaxed": {f"m{i}": i < relaxed_n for i in range(100)},
            "dev_math_boxed_valid": {f"m{i}": i < boxed_n for i in range(100)},
            "dev_math_truncated": {f"m{i}": False for i in range(100)},
        }

    pools = {
        "stock_bf16": mk_arm(46, 56, 75),
        "conv_w4_bf16_master": mk_arm(58, 58, 88),
        "conv_w4_h3_affine_int4": mk_arm(50, 51, 86),
        "h3_qat_int4": mk_arm(56, 57, 90),
        "google_qat": mk_arm(38, 58, 62),
    }
    dec = attr.compute_strict_vs_relaxed_decomposition(pools)
    assert "NOT causal proof" in dec["epistemic_note"]
    t_s2_s1 = dec["transitions"]["conv_w4_bf16_master_minus_stock_bf16"]
    assert t_s2_s1["delta_strict_pp"] == 12.0
    assert t_s2_s1["delta_relaxed_pp"] == 2.0
    assert t_s2_s1["descriptive_strict_minus_relaxed_pp"] == 10.0
    assert t_s2_s1["descriptive_gap_closure_ratio_pct"] == 83.3


def test_generated_unified_attribution_invariants_and_cross_check() -> None:
    out_json = REPO_ROOT / "logs" / "23_w4" / "unified_six_stage_attribution.json"
    if not out_json.is_file():
        pytest.skip("unified_six_stage_attribution.json not yet generated")

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["schema"] == attr.SCHEMA_VERSION
    assert data["gold_or_prompts_exposed"] is False
    assert data["research_status"]["final_review"] is False
    assert data["research_status"]["lora_grpo_weight_training_closed"] is True
    assert "NOT causal proof" in data["strict_vs_relaxed_math_decomposition_seed0"]["epistemic_note"]

    # Recursive check for prohibited gold/prompt keys
    forbidden = {"gold", "gold_answer", "reference_answer", "prompt_text", "raw_prompt"}

    def walk(obj: object) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                assert k not in forbidden, f"Forbidden key found: {k}"
                walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(data)

    # All 6 stages distinctly represented
    stages = {v["stage"] for v in data["seed0_primary_stages"].values()}
    assert {"Stage 1", "Stage 2", "Stage 3a", "Stage 3b", "Stage 4", "Stage 5"}.issubset(stages)
    assert "stage6_test_time_verification_and_adaptive_compute" in data
    assert "NOT directly additive" in data["stage6_test_time_verification_and_adaptive_compute"]["separation_note"]
    assert "Never contrasted directly" in data["secondary_three_seed_reference"]["segregation_policy"]

    # Matched untrained vs trained W4-8 and W4-4 contrasts included with CIs, exact McNemar p, and Family C Holm p
    for cname in ("conv_w4_int8_minus_stock_w4_int8", "conv_w4_int4_minus_stock_w4_int4"):
        assert cname in data["seed0_paired_contrasts"], f"Missing matched-quant contrast: {cname}"
        cm = data["seed0_paired_contrasts"][cname]["metrics"]
        for mk in ("mmlu_overall", "dev_math_strict", "ifeval", "bfcl"):
            assert len(cm[mk]["ci95_pp"]) == 2
            assert 0.0 <= cm[mk]["mcnemar_exact_p"] <= 1.0
            assert 0.0 <= cm[mk]["holm_p_family_c_8"] <= 1.0

    # Nominal vs Holm reconciliation table invariants
    rec = data["nominal_vs_holm_reconciliation"]
    by_claim = {r["claim"]: r for r in rec}
    assert by_claim["S4 - S2: MMLU-Pro overall (Pre-Wave-D quant drop from master)"]["reconciled_status"] == "NOMINAL_ONLY_FAILS_HOLM"
    assert by_claim["H3-QAT-4 - H3-Affine-4: MMLU-Pro overall (Wave-D 3-seed)"]["reconciled_status"] == "NOMINAL_ONLY_FAILS_HOLM"
    assert by_claim["H3-QAT-4 - Google W4 QAT: dev_math strict (3-seed)"]["reconciled_status"] == "SURVIVES_HOLM"
    assert by_claim["H3 Paired Adaptive Verified vs Matched Random Verified"]["reconciled_status"] == "BORDERLINE_DISCORDANT_NON_SIG_MCNEMAR"

    # Option C provenance invariants
    prov = data["option_c_reproducibility_provenance"]
    assert prov["verification"]["master_sha256"].startswith("acb4226f")
    assert prov["verification"]["decoder_tensors_changed_vs_stock"] == 258
    assert prov["verification"]["non_decoder_tensors_verified_unchanged"] == 1872
    assert prov["verification"]["deployment_quantization_absent"] is True
    assert prov["verification"]["vllm_quantization_field"] == "None"
    assert prov["eval_and_queue_gate"]["queue_gate_passed"] is True
    assert prov["hf_jobs"]["cumulative_hf_usd_total"] <= prov["hf_jobs"]["authorized_cap_usd"]

    # Cross-check exact parity against frozen conv_w4_bf16_master_mmlu_bfcl_paired.json
    frozen_paired_path = REPO_ROOT / "logs" / "23_w4" / "conv_w4_bf16_master_mmlu_bfcl_paired.json"
    if frozen_paired_path.is_file():
        frozen = json.loads(frozen_paired_path.read_text(encoding="utf-8"))
        for cname, f_metrics in frozen.items():
            if cname not in data["seed0_paired_contrasts"]:
                continue
            for mk in ("mmlu_overall", "mmlu_stem", "mmlu_non_stem", "ifeval", "bfcl"):
                got = data["seed0_paired_contrasts"][cname]["metrics"][mk]
                exp = f_metrics[mk]
                assert got["wins"] == exp["wins"], f"{cname}/{mk} wins mismatch"
                assert got["losses"] == exp["losses"], f"{cname}/{mk} losses mismatch"
                assert got["diff_pp"] == exp["diff_pp"], f"{cname}/{mk} diff_pp mismatch"
                assert abs(got["mcnemar_exact_p"] - exp["mcnemar_exact_p"]) < 1e-5
