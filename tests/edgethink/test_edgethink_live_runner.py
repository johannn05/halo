"""CPU unit tests for edgethink_live_runner.py and plan_b_bundles.py."""

from __future__ import annotations

import json

import pytest

from scripts.edgethink import edgethink_eval_suite as es
from scripts.edgethink import edgethink_live_runner as runner
from scripts.edgethink import plan_b_bundles as plan_b
from scripts.edgethink import verified_solver as vs


def test_real_two_stage_early_abort_and_continuation_semantics():
    """Verify real cancellation (Stage 1b NEVER issued on abort) vs KV-reusing Stage 1b continuation."""
    cal = es.generate_cal72(seed=2026120901)
    math_item = next(it for it in cal if it["domain"] == "math")
    blind = es.make_blind_inference_item(math_item)
    gold = math_item["gold"]

    # Case 1: High-risk looping prefix at P=3072 -> ABORT (Stage 1b never called; fresh K=2 & K=3 launch!)
    calls_seen: list[tuple[int, int]] = []

    def abort_responder(prompt: str, max_tokens: int, seed: int) -> runner.CompletionReply:
        calls_seen.append((max_tokens, seed))
        if max_tokens == 3072:
            # Looping low-confidence prefix hitting length cap at P=3072
            loop_txt = "<|channel>thought\n" + ("wait actually wrong mistake let me recheck " * 40)
            return runner.CompletionReply(
                text=loop_txt,
                prompt_tokens=60,
                completion_tokens=3072,
                finish_reason="length",
                mean_logprob=-1.8,
                wall_seconds=1.5,
                gpu_seconds=1.5,
            )
        # Fresh retries finish cleanly with exact gold answer
        return runner.CompletionReply(
            text=f"<|channel>thought\nClean retry.<channel|>\\boxed{{{gold}}}",
            prompt_tokens=60,
            completion_tokens=180,
            finish_reason="stop",
            mean_logprob=-0.12,
            wall_seconds=0.25,
            gpu_seconds=0.25,
        )

    backend = runner.MockCompletionBackend(abort_responder)
    pol = runner.ControllerPolicy(model_id="h3_qat_4", checkpoint_p=3072, abort_score_threshold=0.50)
    res = runner.run_item_mode(
        blind_item=blind,
        mode="balanced_core",
        backend=backend,
        policy=pol,
        max_tokens=6144,
        base_seed=0,
    )
    assert res["early_abort_triggered"] is True
    assert res["two_stage_continued"] is False
    # Confirm Stage 1b (max_tokens = 6144 - 3072 = 3072 with seed=0 a second time) was NEVER called!
    assert calls_seen[0] == (3072, 0)
    assert all(s != 0 for _, s in calls_seen[1:])
    # Confirm discarded tokens were billed in full
    assert res["tokens"]["discarded_aborted"] == 3072
    assert res["tokens"]["total_generated_billed"] > 3072
    assert es.grade_suite_item(math_item, res["chosen_text"])["strict_correct"] is True

    # Case 2: Healthy high-confidence prefix at P=3072 -> CONTINUE (Stage 1b called with concatenated prompt!)
    seen_prompts: list[str] = []

    def continue_responder(prompt: str, max_tokens: int, seed: int) -> runner.CompletionReply:
        seen_prompts.append(prompt)
        if len(seen_prompts) == 1:
            return runner.CompletionReply(
                text="<|channel>thought\nSteady progress step 1. ",
                prompt_tokens=50,
                completion_tokens=3072,
                finish_reason="length",
                mean_logprob=-0.05,
                wall_seconds=1.4,
                gpu_seconds=1.4,
            )
        return runner.CompletionReply(
            text=f"Concluding now.<channel|>\\boxed{{{gold}}}",
            prompt_tokens=3122,
            completion_tokens=140,
            finish_reason="stop",
            mean_logprob=-0.06,
            wall_seconds=0.2,
            gpu_seconds=0.2,
        )

    backend2 = runner.MockCompletionBackend(continue_responder)
    pol2 = runner.ControllerPolicy(model_id="h3_qat_4", checkpoint_p=3072, abort_score_threshold=0.95)
    res2 = runner.run_item_mode(
        blind_item=blind,
        mode="balanced_core",
        backend=backend2,
        policy=pol2,
        max_tokens=6144,
        base_seed=0,
    )
    assert res2["early_abort_triggered"] is False
    assert res2["two_stage_continued"] is True
    assert res2["tokens"]["prefill_continuation"] == 3122
    assert "Steady progress step 1." in seen_prompts[1]
    assert es.grade_suite_item(math_item, res2["chosen_text"])["strict_correct"] is True


def test_fast_core_structural_repair_for_ifeval_and_tool_strictly_blind():
    cal = es.generate_cal72(seed=2026120901)
    if_item = next(it for it in cal if it["domain"] == "ifeval")
    tool_item = next(it for it in cal if it["domain"] == "tool" and it["expected_calls"])

    # IFEval: attempt 0 violates constraints, retry 1 fixes using prompt-visible feedback
    call_n = {"n": 0}

    def if_resp(prompt: str, max_tokens: int, seed: int) -> runner.CompletionReply:
        call_n["n"] += 1
        if call_n["n"] == 1:
            return runner.CompletionReply("wrong draft,,,", 40, 20, "stop", -0.2, 0.1, 0.1)
        assert "violated these explicit formatting/schema constraints" in prompt
        return runner.CompletionReply(if_item["witness_response"], 80, 45, "stop", -0.1, 0.15, 0.15)

    pol = runner.ControllerPolicy(model_id="h3_qat_4")
    out_if = runner.run_item_mode(
        blind_item=es.make_blind_inference_item(if_item),
        mode="fast_core",
        backend=runner.MockCompletionBackend(if_resp),
        policy=pol,
    )
    assert out_if["structural_retry_triggered"] is True
    assert out_if["tokens"]["retry_tokens"] == 45
    assert es.grade_suite_item(if_item, out_if["chosen_text"])["strict_correct"] is True

    # Tool-calling: attempt 0 emits undeclared tool / missing args, retry 1 fixes cleanly
    tcall_n = {"n": 0}

    def tool_resp(prompt: str, max_tokens: int, seed: int) -> runner.CompletionReply:
        tcall_n["n"] += 1
        if tcall_n["n"] == 1:
            return runner.CompletionReply("<|channel>thought\nTry.<channel|><|tool_call>call:nonexistent_api{}<tool_call|>", 40, 25, "stop", -0.3, 0.1, 0.1)
        assert "undeclared_tool:nonexistent_api" in prompt
        return runner.CompletionReply(tool_item["witness_response"], 85, 35, "stop", -0.08, 0.12, 0.12)

    out_tool = runner.run_item_mode(
        blind_item=es.make_blind_inference_item(tool_item),
        mode="fast_core",
        backend=runner.MockCompletionBackend(tool_resp),
        policy=pol,
    )
    assert out_tool["structural_retry_triggered"] is True
    assert es.grade_suite_item(tool_item, out_tool["chosen_text"])["strict_correct"] is True


def test_verified_dispatcher_eliminates_falsified_candidate_and_rescues_item():
    cal = es.generate_cal72(seed=2026120901)
    crt_item = next(it for it in cal if it["family"] == "cal_crt_triple")
    blind = es.make_blind_inference_item(crt_item)
    gold = crt_item["gold"]
    wrong = str(int(gold) + 1)

    # Simulate K=5 pool where 3 wrong candidates agree on `wrong` (beating majority!) and 2 agree on `gold`!
    # Deep Core majority/critique might pick wrong, while Deep Verified MUST falsify `wrong` via number_theory(crt)!
    seq = [wrong, wrong, wrong, gold, gold]
    idx = {"i": 0}

    def resp(prompt: str, max_tokens: int, seed: int) -> runner.CompletionReply:
        i = idx["i"]
        idx["i"] += 1
        val = seq[i] if i < len(seq) else wrong
        return runner.CompletionReply(
            text=f"<|channel>thought\nSolving CRT.<channel|>\\boxed{{{val}}}",
            prompt_tokens=50,
            completion_tokens=100,
            finish_reason="stop",
            mean_logprob=-0.1,
            wall_seconds=0.1,
            gpu_seconds=0.1,
        )

    pol = runner.ControllerPolicy(model_id="h3_qat_4", selector="majority")
    executor = vs.LocalBoundedToolExecutor()
    try:
        res_ver = runner.run_item_mode(
            blind_item=blind,
            mode="deep_verified",
            backend=runner.MockCompletionBackend(resp),
            policy=pol,
            executor=executor,
        )
    finally:
        executor.close()

    assert res_ver["verifier_meta"]["verifier_calls"] == 5
    assert res_ver["verifier_meta"]["verifier_falsified"] == 3
    assert res_ver["verifier_meta"]["verifier_confirmed"] == 2
    assert res_ver["verifier_meta"]["tool_counts"] == {"number_theory": 5}
    # Because falsified candidates are eliminated BEFORE self-critique, all remaining candidates agree -> critique skipped!
    assert res_ver["self_critique_triggered"] is False
    assert es.grade_suite_item(crt_item, res_ver["chosen_text"])["strict_correct"] is True

    # Score telemetry report & check nested pass@k + provenance tags
    report = runner.score_runner_outputs(
        full_items=[crt_item],
        run_records=[res_ver],
        standalone_k1_correct_by_id={crt_item["id"]: False},
        measurement_mode="cpu_mock_test",
        memory_mode="cpu_mock",
    )
    assert report["accuracy"]["rescued_vs_standalone_k1"] == 1
    assert report["accuracy"]["regressed_vs_standalone_k1"] == 0
    assert report["nested_ceilings_and_selectors"]["pass_at_5"] == 1.0
    assert report["verifier"]["coverage_rate"] == 1.0
    assert report["provenance"]["two_stage_generation_doc"]["cpu_tests_are_not_live_vllm_verification"] is True


def test_per_model_policy_fitting_and_plan_b_gates_and_dry_run():
    # Plan B dry-run verifies B0+B1 <= $3.31 free credits, B0 zero-bucket anonymous CLI, and $18.94 aggregate cap <= $21.31
    rep = plan_b.dry_run_plan_b()
    assert rep["b0_plus_b1_free_credit_check"]["combined_cap_usd"] == 2.84
    assert rep["b0_plus_b1_free_credit_check"]["fits_existing_free_credits"] is True
    assert rep["aggregate_plan_b_totals"]["expected_hf_usd"] == 13.75
    assert rep["aggregate_plan_b_totals"]["cap_hf_usd"] == 18.94
    assert rep["aggregate_plan_b_totals"]["estimated_baseten_sandbox_usd"] == 0.35
    b0_info = rep["stages"]["B0"]
    assert b0_info["zero_bucket_mounted"] is True
    assert b0_info["zero_secrets_passed"] is True
    assert "--secrets" not in b0_info["hf_jobs_dry_run_command"]
    assert "hf://buckets/" not in b0_info["hf_jobs_dry_run_command"]
    assert "--anonymous" in b0_info["hf_jobs_dry_run_command"]
    assert len(rep["stages"]["B3"]["per_model_isolated_bundles"]) == 3

    # Multi-signal B1b trigger: when selector headroom is large (6 items), SKIP B1b even if K3->K5 rescued=0
    t_skip = plan_b.evaluate_b1b_diversity_trigger(
        n_reasoning_cal=44,
        pass_at_1_count=20,
        pass_at_3_count=30,
        pass_at_5_count=30,
        best_selector_count=24,
        mean_distinct_answers_on_k1_wrong=1.5,
    )
    assert t_skip["trigger_b1b"] is False
    assert "selection" in t_skip["rationale"].lower()

    # When generation truly saturates with low diversity & narrow selector headroom -> trigger ONE bounded B1b
    t_go = plan_b.evaluate_b1b_diversity_trigger(
        n_reasoning_cal=44,
        pass_at_1_count=20,
        pass_at_3_count=23,
        pass_at_5_count=23,
        best_selector_count=22,
        mean_distinct_answers_on_k1_wrong=1.25,
    )
    assert t_go["trigger_b1b"] is True
    assert t_go["max_bounded_experiments_permitted"] == 1

    # B1 failure preserves B2 with minimal personal top-up instead of $18!
    gate_fail = plan_b.evaluate_b1_advancement_gate(
        live_two_stage_overhead_pct=4.5,
        core_net_rescued_items=0,
        core_regressed_items=2,
        verified_net_rescued_over_core=0,
        controller_minus_matched_random_items=-1,
        verifier_coverage_rate=0.4,
        verifier_exec_success_rate=0.95,
        sandbox_security_violations=0,
        b1_actual_hf_usd=1.60,
        b0_actual_hf_usd=0.45,
    )
    assert gate_fail["advance_to_b3_b4_eligible"] is False
    assert gate_fail["b2_preserved_regardless"] is True
    # Remaining free HF = 3.31 - 2.05 = 1.26; B2 cap 2.90 -> min personal top-up = $1.64 (NOT $18!)
    assert gate_fail["minimum_personal_funding_if_b2_only_usd"] == 1.64
