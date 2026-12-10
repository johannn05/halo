"""CPU unit tests for B1-R tightened pilot, identical-pool isolation, conditional $12.43 release, and bootstrap resolution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.edgethink import edgethink_eval_suite as es
from scripts.edgethink import edgethink_live_runner as runner
from scripts.edgethink import plan_b_bundles as plan_b
from scripts.edgethink import plan_b_campaign as campaign
from scripts.edgethink import plan_b_report as pbr
from scripts.edgethink import sealed_eval_runner as ser
from scripts.edgethink import verified_solver as vs


def test_original_b1_policy_sha256_preserved_and_b1r_v2_distinct():
    """Original B1 frozen policies MUST hash identically to preserved SHA-256s; B1-R v2 hashes must differ."""
    expected_b1 = plan_b.ORIGINAL_B1_PRESERVED_RECORD["preserved_original_b1_policy_sha256"]
    b1_specs = {
        "h3_qat_4": ("majority", 0.35),
        "google_w4_qat": ("confidence_weighted", 0.35),
        "stock_bf16": ("majority", 0.35),
    }
    for arm, (sel, thr) in b1_specs.items():
        legacy = runner.ControllerPolicy(
            model_id=arm,
            checkpoint_p=3072,
            abort_score_threshold=thr,
            selector=sel,
            calibration_source="cal72_per_model_fit",
        )
        assert legacy.policy_sha256() == expected_b1[arm]

        v2 = runner.ControllerPolicy(
            model_id=arm,
            checkpoint_p=3072,
            abort_score_threshold=thr,
            selector=sel,
            calibration_source="cal36_b1r_per_model_fit",
            enable_self_critique=False,
            critique_max_tokens=2048,
            balanced_verify_mode="verify_c0_and_active",
        )
        assert v2.policy_sha256() != expected_b1[arm]


def test_stem_fraction_equivalence_fix_and_critique_fallback_respects_policy_selector():
    """Verify '/' fraction equivalence fix and that truncated critique falls back to policy.selector, not shortest_valid."""
    assert runner._keys_equivalent("3653/100", "73/2", "stem") is True
    assert runner._keys_equivalent("331/1000", "33/100", "stem") is True
    assert runner._keys_equivalent("3653/100", "4000/100", "stem") is False

    # Construct an identical K=5 pool where majority (3 votes, longer) is gold and shortest_valid (2 votes, shorter) is wrong!
    cal = es.generate_cal72(seed=2026120901)
    math_item = next(it for it in cal if it["family"] == "cal_lattice_paths_avoid")
    blind = es.make_blind_inference_item(math_item)
    gold = str(math_item["gold"])
    wrong = str(int(gold) + 7)

    pool = [
        runner.CandidateTrace(
            attempt_idx=0, seed=0, text=f"<|channel>thought\nshort.<channel|>\\boxed{{{wrong}}}",
            completion_tokens=100, prompt_tokens_initial=40, prompt_tokens_continuation=0,
            finish_reason="stop", truncated=False, aborted_early=False, discarded_tokens=0,
            two_stage_continued=False, mean_logprob=-0.1, wall_seconds=0.1, gpu_seconds=0.1,
            extracted_key=wrong, valid_format=True,
        ),
        runner.CandidateTrace(
            attempt_idx=1, seed=1009, text=f"<|channel>thought\nshort2.<channel|>\\boxed{{{wrong}}}",
            completion_tokens=110, prompt_tokens_initial=40, prompt_tokens_continuation=0,
            finish_reason="stop", truncated=False, aborted_early=False, discarded_tokens=0,
            two_stage_continued=False, mean_logprob=-0.1, wall_seconds=0.1, gpu_seconds=0.1,
            extracted_key=wrong, valid_format=True,
        ),
        *[
            runner.CandidateTrace(
                attempt_idx=k, seed=k * 1009, text=f"<|channel>thought\nlonger correct derivation.<channel|>\\boxed{{{gold}}}",
                completion_tokens=500 + k, prompt_tokens_initial=40, prompt_tokens_continuation=0,
                finish_reason="stop", truncated=False, aborted_early=False, discarded_tokens=0,
                two_stage_continued=False, mean_logprob=-0.2, wall_seconds=0.2, gpu_seconds=0.2,
                extracted_key=gold, valid_format=True,
            )
            for k in (2, 3, 4)
        ],
    ]

    # Backend simulates a truncated self-critique returning no boxed answer
    def trunc_critique(_prompt: str, max_tokens: int, _seed: int) -> runner.CompletionReply:
        assert max_tokens == 2048
        return runner.CompletionReply("<|channel>thought\nStill checking...", 200, 2048, "length", -0.3, 1.0, 1.0)

    pol_maj = runner.ControllerPolicy(model_id="h3_qat_4", selector="majority", critique_max_tokens=2048)
    # 1. deep_core_no_critique skips backend completely and picks majority (gold)
    backend_nc = runner.MockCompletionBackend(trunc_critique)
    res_nc = runner.run_item_mode(blind_item=blind, mode="deep_core_no_critique", backend=backend_nc, policy=pol_maj, reused_pool=pool)
    assert len(backend_nc.call_log) == 0
    assert res_nc["self_critique_triggered"] is False
    assert res_nc["chosen_key"] == gold

    # 2. deep_core runs critique, truncates, and MUST fall back to policy.selector="majority" (gold), NOT shortest_valid!
    backend_c = runner.MockCompletionBackend(trunc_critique)
    res_c = runner.run_item_mode(blind_item=blind, mode="deep_core", backend=backend_c, policy=pol_maj, reused_pool=pool)
    assert len(backend_c.call_log) == 1
    assert res_c["self_critique_triggered"] is True
    assert res_c["selection_meta"]["critique_truncated"] is True
    assert res_c["selection_meta"]["fallback_strategy"] == "majority"
    assert res_c["chosen_key"] == gold

    # 3. enable_self_critique=False cleanly disables critique on deep_core
    pol_off = runner.ControllerPolicy(model_id="h3_qat_4", selector="majority", enable_self_critique=False)
    backend_off = runner.MockCompletionBackend(trunc_critique)
    res_off = runner.run_item_mode(blind_item=blind, mode="deep_core", backend=backend_off, policy=pol_off, reused_pool=pool)
    assert len(backend_off.call_log) == 0
    assert res_off["self_critique_triggered"] is False
    assert res_off["chosen_key"] == gold


def test_balanced_verified_shares_c0_and_rescues_clean_wrong_c0():
    """balanced_verified MUST share balanced_core's exact c0 and verify clean c0 (eliminating 0-call bug)."""
    cal = es.generate_cal72(seed=2026120901)
    calor_item = next(it for it in cal if it["family"] == "cal_calorimetry_mixing")
    blind = es.make_blind_inference_item(calor_item)
    gold = str(calor_item["gold"])
    gold_num = runner._parse_numeric_candidate(gold)
    assert gold_num is not None
    wrong = f"{gold_num + 9.5:.2f} C"

    # Attempt 0 is clean-but-wrong; Attempt 1 is gold
    def resp(_prompt: str, _max_tokens: int, seed: int) -> runner.CompletionReply:
        val = wrong if seed == 0 else gold
        return runner.CompletionReply(f"<|channel>thought\nCompute.<channel|>\\boxed{{{val}}}", 60, 140, "stop", -0.1, 0.2, 0.2)

    pol = runner.ControllerPolicy(model_id="h3_qat_4", selector="majority", balanced_verify_mode="verify_c0_and_active")
    # Run balanced_core first: stops at K=1 with clean-but-wrong c0
    b_core = runner.MockCompletionBackend(resp)
    rec_core = runner.run_item_mode(blind_item=blind, mode="balanced_core", backend=b_core, policy=pol)
    assert rec_core["num_candidates_generated"] == 1
    assert es.grade_suite_item(calor_item, rec_core["chosen_text"])["strict_correct"] is False

    # Pass balanced_core's exact c0 into balanced_verified with reuse_two_stage_c0=True
    reused = [runner.CandidateTrace(**c) for c in rec_core["candidates"]]
    b_ver = runner.MockCompletionBackend(resp)
    ex = vs.LocalBoundedToolExecutor()
    try:
        rec_ver = runner.run_item_mode(
            blind_item=blind,
            mode="balanced_verified",
            backend=b_ver,
            policy=pol,
            executor=ex,
            reused_pool=reused,
            reuse_two_stage_c0=True,
        )
    finally:
        ex.close()

    # Exact c0 shared without re-calling backend for seed=0!
    assert rec_ver["candidates"][0]["text"] == rec_core["candidates"][0]["text"]
    assert all(c["seed"] != 0 for c in b_ver.call_log)
    # Blind sandbox falsified wrong c0, escalated to c1, confirmed gold, and stopped at K=2!
    assert rec_ver["verifier_meta"]["verifier_calls"] == 2
    assert rec_ver["verifier_meta"]["verifier_falsified"] == 1
    assert rec_ver["verifier_meta"]["verifier_confirmed"] == 1
    assert rec_ver["num_candidates_generated"] == 2
    assert es.grade_suite_item(calor_item, rec_ver["chosen_text"])["strict_correct"] is True


def test_b1r_subset_bundle_cap_screening_gate_and_conditional_1243_release():
    """Verify 24-36 scope, $1.50 HF cap, screening role, preserved original B1, and fail-closed $12.43 release."""
    cal72 = es.generate_cal72(seed=2026120901)
    sub36 = campaign.select_b1r_calibration_subset(cal72, subset_size=36)
    assert len(sub36) == 36
    assert len({it["family"] for it in sub36}) == 25  # covers ALL 25/25 Cal-72 families!
    sub24 = campaign.select_b1r_calibration_subset(cal72, subset_size=24)
    assert len(sub24) == 24
    with pytest.raises(ValueError):
        campaign.select_b1r_calibration_subset(cal72, subset_size=20)
    with pytest.raises(ValueError):
        campaign.select_b1r_calibration_subset(cal72, subset_size=40)

    # B1-R bundle enforces <= $1.50 cap and separate plan_b_20261210/b1r namespace
    b1r_rep = plan_b.dry_run_plan_b(stages=("B0", "B1", "B1R", "B2", "B3", "B4"))
    b1r = b1r_rep["stages"]["B1R"]
    assert b1r["cap_hf_usd"] == 1.50
    assert b1r["timeout_worst_case_usd"] <= 1.50
    assert "plan_b_20261210/b1r" in b1r["command_template"]
    assert b1r_rep["preserved_original_b1_record"]["advance_to_b3_b4_eligible"] is False

    # Screening gate enforces engineering/screening role and preserves Final-300 as primary confirmation
    sg = plan_b.evaluate_b1r_screening_gate(
        n_cal_items=36,
        n_reasoning_cal=22,
        balanced_core_vs_verified_c0_identical=22,
        balanced_verified_calls=18,
        balanced_verified_coverage_rate=0.68,
        verifier_exec_success_rate=1.0,
        sandbox_security_violations=0,
        core_net_rescued_items=2,
        verified_net_rescued_over_core=2,
        verified_net_rescued_vs_standalone=4,
        balanced_verified_minus_matched_random_items=1,
        critique_truncation_rate=0.05,
        self_critique_enabled_in_frozen_policy=False,
        b1r_actual_hf_usd=1.08,
    )
    assert sg["role"] == "engineering_policy_screening_pilot_not_definitive_statistical_validation"
    assert sg["primary_confirmation"] == "independent_untouched_final_300"
    assert sg["screening_passed_for_final300_confirmation"] is True
    assert sg["personal_funds_auto_spend_allowed"] is False
    assert sg["preserved_original_b1_record"]["hf_job_id"] == "6b1a0cb327757469b97134f4"

    # Conditional $12.43 HF final-validation release MUST fail closed until ALL prerequisites hold!
    held = plan_b.evaluate_conditional_final_val_release()
    assert held["unused_hf_final_val_usd"] == 12.43
    assert held["release_approved"] is False
    assert held["released_hf_usd"] == 0.0
    assert held["personal_funds_auto_spend_allowed"] is False
    assert "b0_anonymous_repro_passed" in held["blocking_prerequisites"]
    assert "owner_explicit_release_authorized" in held["blocking_prerequisites"]

    released = plan_b.evaluate_conditional_final_val_release(
        sealed_4arm_eval_verified=True,
        b0_anonymous_repro_passed=True,
        all_mandatory_validation_obligations_cleared=True,
        actual_hf_billing_reconciled_by_owner=True,
        owner_explicit_release_authorized=True,
        b0_hf_usd=0.69,
        reconciled_actual_hf_dashboard_balance_usd=33.39,
    )
    assert released["release_approved"] is True
    assert released["released_hf_usd"] == 12.43
    assert released["available_non_personal_hf_post_b0_usd"] == 13.39
    assert released["downstream_coverage_if_released"]["b1r_to_b3_fits_without_personal_funds_if_released"] is True
    assert released["personal_funds_auto_spend_allowed"] is False


def test_bootstrap_p_value_resolution_follows_actual_procedure_and_holm_multiplicity():
    """Bootstrap p-values MUST derive resolution from actual B and two-sided factor (never assume <0.0001 or print 0.00000)."""
    # All-win paired rows -> tail_count == 0
    arm_rows = [{"id": f"p{i}", "strict_correct": True} for i in range(40)]
    base_rows = [{"id": f"p{i}", "strict_correct": False} for i in range(40)]

    # At B=10,000 two-sided: exact step is 2/10000 = 0.0002 -> display "< 0.0002" (NOT "< 0.0001", NOT "0.0000")
    b10k = ser.paired_prompt_bootstrap(arm_rows, base_rows, "strict_correct", n_resamples=10_000, seed=0)
    assert b10k["tail_count"] == 0
    assert b10k["p_resolution_step"] == 0.0002
    assert b10k["p_below_resolution"] is True
    assert b10k["p_two_sided_display"] == "< 0.0002"
    assert b10k["p_two_sided_plus_one"] == round(2.0 / 10_001, 5)

    # At B=500 two-sided: exact step is 2/500 = 0.004 -> display "< 0.0040"
    b500 = ser.paired_prompt_bootstrap(arm_rows, base_rows, "strict_correct", n_resamples=500, seed=0)
    assert b500["p_resolution_step"] == 0.004
    assert b500["p_two_sided_display"] == "< 0.0040"

    # Holm-Bonferroni over 9 contrasts (matching 4-arm sealed table) at B=10,000 -> zero-tail bound is 9 * 0.0002 = < 0.0018!
    fake_9 = {f"c{i}": b10k for i in range(4)}
    fake_9.update({f"c{i}": {"p_two_sided": 0.05 * (i - 3), "p_resolution_step": 0.0002, "p_below_resolution": False, "p_two_sided_plus_one": 0.05 * (i - 3)} for i in range(4, 9)})
    holm = ser.holm_bonferroni_with_resolution(fake_9)
    for i in range(4):
        assert holm[f"c{i}"]["p_holm_resolution_bound"] == 0.0018
        assert holm[f"c{i}"]["p_holm_display"] == "< 0.0018"
        assert holm[f"c{i}"]["p_holm_plus_one"] == round(9 * b10k["p_two_sided_plus_one"], 5)


def test_fresh_b1r_cal36_zero_overlap_and_blindness():
    """Verify genuinely fresh 36-item B1-R calibration pool: 0 Cal-72 overlap, 0 Final-300 family overlap, 25/25 families."""
    cal72 = es.generate_cal72(seed=2026120901)
    fresh, audit = campaign.generate_fresh_b1r_cal36(cal72, seed=campaign.B1R_FRESH_SEED, subset_size=36)
    assert len(fresh) == 36
    assert audit["distinct_families"] == 25
    assert audit["all_families_from_existing_cal72"] is True
    assert audit["cal72_instance_overlap_count"] == 0
    assert audit["final300_template_family_overlap_count"] == 0
    assert audit["five_level_non_sealed_contamination"]["passed"] is True
    assert audit["strict_inference_blindness_verified"] is True

    # Verify domain counts (12 math, 10 stem, 7 ifeval, 7 tool)
    dom_counts = {}
    for it in fresh:
        dom_counts[it["domain"]] = dom_counts.get(it["domain"], 0) + 1
    assert dom_counts == {"math": 12, "stem": 10, "ifeval": 7, "tool": 7}

    # Verify materialized artifacts match exact recorded SHA-256s if present locally
    import hashlib
    dev_path = Path("artifacts/edgethink_eval/cal36_b1r_fresh_dev.jsonl")
    blind_path = Path("artifacts/edgethink_eval/cal36_b1r_fresh_inference_blind.jsonl")
    if dev_path.is_file() and blind_path.is_file():
        assert hashlib.sha256(dev_path.read_bytes()).hexdigest() == "1a69e286d1b01b24960e30e9ede78fd26226bbe343cea9fc60a993a8173334a9"
        assert hashlib.sha256(blind_path.read_bytes()).hexdigest() == "103aad9a6fc1c7bfd8621afabaec223fe76397d976ab66afca372c33d981e432"


def test_p3072_retired_from_primary_balanced_and_matched_random_is_blind():
    """Primary Balanced (use_two_stage_p3072=False) starts from 1 full c0 with 0 P3072 calls; matched_random ignores c0 length."""
    cal = es.generate_cal72(seed=2026120901)
    math_item = next(it for it in cal if it["family"] == "cal_lattice_paths_avoid")
    blind = es.make_blind_inference_item(math_item)
    gold = str(math_item["gold"])

    # Long c0 (3600 tok >= 1.15 * 3072) finishes normally with boxed answer
    def long_resp(_prompt: str, max_tokens: int, _seed: int) -> runner.CompletionReply:
        return runner.CompletionReply(f"<|channel>thought\nLong derivation.<channel|>\\boxed{{{gold}}}", 60, 3600, "stop", -0.1, 0.5, 0.5)

    pol_primary = runner.ControllerPolicy(
        model_id="h3_qat_4",
        selector="majority",
        use_two_stage_p3072=False,
        enable_self_critique=False,
        balanced_verify_mode="verify_c0_and_active",
    )
    b_core = runner.MockCompletionBackend(long_resp)
    rec_core = runner.run_item_mode(blind_item=blind, mode="balanced_core", backend=b_core, policy=pol_primary)
    # ZERO calls at max_tokens=3072 (no P3072 two-stage continuation!)
    assert all(c["max_tokens"] == runner.DEFAULT_MAX_TOKENS for c in b_core.call_log)
    assert rec_core["two_stage_continued"] is False
    assert rec_core["tokens"]["prefill_continuation"] == 0
    # Long c0 triggers single-shot balanced escalation to K=2
    assert rec_core["num_candidates_generated"] == 2

    # matched_random with random_escalate_rate=0.0 MUST stay at K=1 (never peeks at long_c0_escalate!)
    b_rand = runner.MockCompletionBackend(long_resp)
    rec_rand = runner.run_item_mode(
        blind_item=blind,
        mode="matched_random",
        backend=b_rand,
        policy=pol_primary,
        random_abort_rate=0.0,
        random_escalate_rate=0.0,
    )
    assert rec_rand["num_candidates_generated"] == 1


def test_partial_verification_never_early_stops_but_weights_selection(monkeypatch):
    """partial_check_only MUST NOT early-stop balanced_verified, while final_answer_sufficient DOES early-stop."""
    cal = es.generate_cal72(seed=2026120901)
    calor_item = next(it for it in cal if it["family"] == "cal_calorimetry_mixing")
    blind = es.make_blind_inference_item(calor_item)
    gold = str(calor_item["gold"])

    # Long c0 (>= 1.15 * 3072) so balanced_core would escalate; c1 is short
    def resp(_prompt: str, _max_tokens: int, seed: int) -> runner.CompletionReply:
        toks = 3600 if seed == 0 else 200
        return runner.CompletionReply(f"<|channel>thought\nCompute.<channel|>\\boxed{{{gold}}}", 60, toks, "stop", -0.1, 0.2, 0.2)

    pol = runner.ControllerPolicy(
        model_id="h3_qat_4",
        selector="majority",
        use_two_stage_p3072=False,
        enable_self_critique=False,
        balanced_verify_mode="verify_c0_and_active",
    )
    ex = vs.LocalBoundedToolExecutor()
    try:
        # 1. With real final_answer_sufficient check -> early-stops at K=1!
        b_final = runner.MockCompletionBackend(resp)
        rec_final = runner.run_item_mode(blind_item=blind, mode="balanced_verified", backend=b_final, policy=pol, executor=ex)
        assert rec_final["num_candidates_generated"] == 1
        assert rec_final["verifier_meta"]["verifier_confirmed_final"] == 1
        assert rec_final["verifier_meta"]["verifier_confirmed_partial"] == 0

        # 2. Monkeypatch scope to partial_check_only -> MUST NOT early-stop at K=1 (escalates to K=2!)
        orig_extract = runner.extract_blind_verification_spec

        def partial_extract(bi, cand):
            spec = orig_extract(bi, cand)
            if spec is None:
                return None
            call, chk, _scope = spec
            return (call, chk, runner.VERIFIER_SCOPE_PARTIAL)

        monkeypatch.setattr(runner, "extract_blind_verification_spec", partial_extract)
        b_partial = runner.MockCompletionBackend(resp)
        rec_partial = runner.run_item_mode(blind_item=blind, mode="balanced_verified", backend=b_partial, policy=pol, executor=ex)
        assert rec_partial["num_candidates_generated"] == 2
        assert rec_partial["verifier_meta"]["verifier_confirmed_final"] == 0
        assert rec_partial["verifier_meta"]["verifier_confirmed_partial"] == 2
    finally:
        ex.close()

    # 3. Verify select_candidate weighting: final_answer_sufficient > partial_check_only > unverified (soft tie-break)
    c_unv = runner.CandidateTrace(
        attempt_idx=0, seed=0, text="\\boxed{10}", completion_tokens=100, prompt_tokens_initial=20,
        prompt_tokens_continuation=0, finish_reason="stop", truncated=False, aborted_early=False,
        discarded_tokens=0, two_stage_continued=False, mean_logprob=-0.1, wall_seconds=0.1,
        gpu_seconds=0.1, extracted_key="10", valid_format=True,
    )
    c_part = runner.CandidateTrace(
        attempt_idx=1, seed=1009, text="\\boxed{20}", completion_tokens=120, prompt_tokens_initial=20,
        prompt_tokens_continuation=0, finish_reason="stop", truncated=False, aborted_early=False,
        discarded_tokens=0, two_stage_continued=False, mean_logprob=-0.1, wall_seconds=0.1,
        gpu_seconds=0.1, extracted_key="20", valid_format=True,
        verifier_status="confirmed", verifier_scope=runner.VERIFIER_SCOPE_PARTIAL,
    )
    chosen_p, meta_p = runner.select_candidate([c_unv, c_part], domain="math", strategy="majority")
    assert chosen_p.extracted_key == "20"
    assert meta_p["winning_has_partial_confirmation"] is True
    assert meta_p["winning_has_final_confirmation"] is False

    c_fin = runner.CandidateTrace(
        attempt_idx=2, seed=2018, text="\\boxed{30}", completion_tokens=150, prompt_tokens_initial=20,
        prompt_tokens_continuation=0, finish_reason="stop", truncated=False, aborted_early=False,
        discarded_tokens=0, two_stage_continued=False, mean_logprob=-0.1, wall_seconds=0.1,
        gpu_seconds=0.1, extracted_key="30", valid_format=True,
        verifier_status="confirmed", verifier_scope=runner.VERIFIER_SCOPE_FINAL,
    )
    chosen_f, meta_f = runner.select_candidate([c_unv, c_part, c_fin], domain="math", strategy="majority")
    assert chosen_f.extracted_key == "30"
    assert meta_f["winning_has_final_confirmation"] is True


def test_concise_candidate_id_critique_tie_breaking_vs_majority_overruling_and_billing():
    """No-critique is Deep default; concise Option-k critique separates tie-breaking vs majority-overruling & bills failed tokens."""
    cal = es.generate_cal72(seed=2026120901)
    math_item = next(it for it in cal if it["family"] == "cal_lattice_paths_avoid")
    blind = es.make_blind_inference_item(math_item)
    gold = str(math_item["gold"])
    wrong = str(int(gold) + 5)

    def _mk(idx: int, val: str, toks: int = 200) -> runner.CandidateTrace:
        return runner.CandidateTrace(
            idx, idx * 1009, f"<|channel>thought\nWork.<channel|>\\boxed{{{val}}}", toks, 40, 0,
            "stop", False, False, 0, False, -0.1, 0.1, 0.1, val, True,
        )

    # Case 1: Tie-breaking pool (2 votes wrong, 2 votes gold, 1 invalid)
    tie_pool = [_mk(0, wrong), _mk(1, wrong), _mk(2, gold), _mk(3, gold), _mk(4, wrong, 999)]
    tie_pool[4] = runner.CandidateTrace(4, 4036, "incomplete", 400, 40, 0, "length", True, False, 0, False, -0.5, 0.1, 0.1, None, False)

    pol_default = runner.ControllerPolicy(
        model_id="h3_qat_4", selector="majority", enable_self_critique=False, critique_max_tokens=2560, use_two_stage_p3072=False
    )
    # Default deep_core uses NO critique!
    b0 = runner.MockCompletionBackend(lambda p, m, s: runner.CompletionReply("\\boxed{Option 2}", 100, 80, "stop", -0.1, 0.1, 0.1))
    r_def = runner.run_item_mode(blind_item=blind, mode="deep_core", backend=b0, policy=pol_default, reused_pool=tie_pool)
    assert len(b0.call_log) == 0
    assert r_def["self_critique_triggered"] is False

    # Optional deep_core_critique_exp chooses Option 2 (gold) via concise candidate-ID selection
    b_tie = runner.MockCompletionBackend(lambda p, m, s: runner.CompletionReply("<|channel>thought\nCheck.<channel|>\\boxed{Option 2}", 120, 140, "stop", -0.1, 0.1, 0.1))
    r_tie = runner.run_item_mode(blind_item=blind, mode="deep_core_critique_exp", backend=b_tie, policy=pol_default, reused_pool=tie_pool)
    assert r_tie["self_critique_triggered"] is True
    assert r_tie["selection_meta"]["critique_case"] == "tie_breaking"
    assert r_tie["selection_meta"]["critique_option_idx"] == 2
    assert r_tie["chosen_key"] == gold
    assert r_tie["selection_meta"]["critique_failed_tokens"] == 0

    # Case 2: Majority-overruling pool (3 votes wrong, 2 votes gold) with truncated critique -> bills 100% failed tokens!
    maj_pool = [_mk(0, wrong), _mk(1, wrong), _mk(2, wrong), _mk(3, gold), _mk(4, gold)]
    b_trunc = runner.MockCompletionBackend(lambda p, m, s: runner.CompletionReply("<|channel>thought\nRambling...", 120, 2560, "length", -0.2, 1.0, 1.0))
    r_maj = runner.run_item_mode(blind_item=blind, mode="deep_core_critique_exp", backend=b_trunc, policy=pol_default, reused_pool=maj_pool)
    assert r_maj["selection_meta"]["critique_case"] == "majority_overruling"
    assert r_maj["selection_meta"]["critique_truncated"] is True
    assert r_maj["selection_meta"]["critique_failed_tokens"] == 2560
    assert r_maj["tokens"]["self_critique_tokens"] == 2560
    assert r_maj["chosen_key"] == wrong  # cleanly fell back to policy.selector="majority"


def test_revised_b3_recosting_without_p3072_and_coverage():
    """Verify revised no-P3072 B3 recosting ($3.56 exp / $5.50 cap) and non-personal HF coverage after B0."""
    recost = plan_b.recost_revised_b3_without_p3072()
    assert recost["two_stage_p3072_retired"] is True
    assert recost["revised_totals"]["expected_hf_usd"] == 3.56
    assert recost["revised_totals"]["cap_hf_usd"] == 5.50
    assert recost["revised_totals"]["timeout_minutes"] == 120
    assert recost["savings_vs_legacy_b3"]["expected_hf_saved_usd"] == 2.34
    assert recost["savings_vs_legacy_b3"]["cap_hf_saved_usd"] == 2.60

    rev_bundles = plan_b.build_b3_revised_per_model_bundles()
    assert set(rev_bundles) == {"h3_qat_4", "google_w4_qat", "stock_bf16"}
    for mid, b in rev_bundles.items():
        assert round(b.timeout_minutes * 2.75 / 60.0, 2) <= b.cap_dollars + 0.02
        assert f"frozen_policy_b1r_{mid}.json" in b.shell

    rel = plan_b.evaluate_conditional_final_val_release(
        sealed_4arm_eval_verified=True,
        b0_anonymous_repro_passed=True,
        all_mandatory_validation_obligations_cleared=True,
        actual_hf_billing_reconciled_by_owner=True,
        owner_explicit_release_authorized=True,
        b0_hf_usd=0.69,
    )
    cov = rel["downstream_coverage_if_released"]
    assert cov["b1r_to_revised_b3_cap_usd"] == 9.90
    assert cov["b1r_to_revised_b3_expected_usd"] == 6.68
    assert cov["b1r_to_revised_b3_headroom_if_released_usd"] == 3.49
    assert rel["personal_funds_auto_spend_allowed"] is False
