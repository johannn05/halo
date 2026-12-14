"""CPU unit tests for Final-300 pre-reveal freeze manifest, cumulative B3 caps, aliasing, report decomposition, and owner verifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.edgethink import edgethink_eval_suite as es
from scripts.edgethink import edgethink_live_runner as runner
from scripts.edgethink import plan_b_bundles as plan_b
from scripts.edgethink import plan_b_campaign as camp
from scripts.edgethink import plan_b_report as pbr
from scripts.edgethink import verified_solver as vs
from scripts.edgethink import verify_final300_owner_bundle as owner_ver

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_freeze_manifest_hashes_policies_and_safeguards():
    """Verify immutable freeze manifest locks B1-R v2 policies, original failed B1, verbatim verifier/graders, and safeguards."""
    man_path = REPO_ROOT / "configs" / "edgethink" / "plan_b_final300_freeze_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))

    assert man["halo_pin"]["final_review"] is False
    assert man["owner_isolation_and_pre_reveal_protocol"]["final300_generated_at_freeze"] is False
    assert man["frozen_model_arms"]["trained_w4_4_included_in_b2"] is True
    assert man["explicit_non_authorizations"]["gi2_authorized_in_this_turn"] is False
    assert man["explicit_non_authorizations"]["live_conditional_deployment_confirmation_authorized_in_this_turn"] is False
    assert man["explicit_non_authorizations"]["baseten_behavioral_audit_auto_scale_on_aggregate_kappa_only"] is False

    # Verify exact B1-R v2 frozen policies
    expected_b1r = {
        "h3_qat_4": "ef7feea90be2ab2460b5009fa644dc03abed73e34bdea9d9043851f622fe6f5d",
        "google_w4_qat": "10460a82a481193d278b968ab5c4d0d0e09e71a1b5367069a06334612c46337f",
        "stock_bf16": "042ae41158869ed782e14ec7510493452fc8fa6707b400f542d106f14d2b4e7c",
    }
    for arm, exp_sha in expected_b1r.items():
        mrec = man["frozen_b1r_v2_policies"]["models"][arm]
        assert mrec["policy_sha256"] == exp_sha
        pol_path = REPO_ROOT / mrec["policy_path"]
        pol = camp.load_and_verify_frozen_policy(pol_path, expected_sha256=exp_sha)
        assert pol.enable_self_critique is False
        assert pol.use_two_stage_p3072 is False
        assert pol.balanced_verify_mode == "verify_c0_and_active"
        assert hashlib.sha256(pol_path.read_bytes()).hexdigest() == mrec["file_sha256"]

    # Verify verbatim verifier & grader hashes (zero silent modification)
    ver_block = man["frozen_verifier_and_graders_verbatim"]
    assert hashlib.sha256(vs._BASETEN_FIXED_RUNNER.encode("utf-8")).hexdigest() == ver_block["baseten_fixed_runner_sha256"]
    for key, finfo in ver_block["files"].items():
        actual = hashlib.sha256((REPO_ROOT / finfo["path"]).read_bytes()).hexdigest()
        assert actual == finfo["sha256"], f"hash drift on {key}: {actual} != {finfo['sha256']}"
    for key, finfo in ver_block["orchestration_and_reporting_script_pins"].items():
        actual = hashlib.sha256((REPO_ROOT / finfo["path"]).read_bytes()).hexdigest()
        assert actual == finfo["sha256"], f"orchestration pin drift on {key}: {actual} != {finfo['sha256']}"

    # Verify reconciled owner billing confirmation ($59.59) and complete Section 2 protocol blocks
    bill = man["billing_and_storage_prerequisites"]
    assert bill["owner_live_hf_dashboard_balance_confirmed"] is True
    assert bill["owner_live_hf_dashboard_balance_usd"] == 59.59
    assert bill["protected_hf_reserve_usd"] == 20.0
    assert bill["nominal_available_non_personal_hf_research_usd"] == 39.59
    assert bill["double_counting_of_previously_released_12_43_prevented"] is True
    assert bill["additional_compute_credits_expand_storage"] is False
    for required_section in (
        "frozen_mode_definitions",
        "candidate_sharing_rules",
        "cost_attribution_rules",
        "missing_truncation_failure_abstention_handling",
        "exact_random_control_methodology",
        "interpretation_and_decision_rules",
    ):
        assert required_section in man, f"Missing required freeze manifest section: {required_section}"
    assert "model_specific_generation_limits" in man["frozen_decoding_and_seeds"]
    assert "domain_level_reporting_rules" in man["frozen_statistical_plan"]


def test_b3_revised_cumulative_caps_enforced_across_all_models():
    """Verify $5.50 HF and $0.25 Sandbox caps are enforced cumulatively across all 3 Revised B3 jobs."""
    chk = plan_b.verify_b3_revised_cumulative_caps()
    assert chk["cumulative_hf_cap_sum_usd"] <= 5.50
    assert chk["cumulative_sandbox_cap_sum_usd"] <= 0.25
    assert chk["cumulative_caps_verified"] is True

    rev_bundles = plan_b.build_b3_revised_per_model_bundles()
    for b in rev_bundles.values():
        assert "--sandbox-max-cost-usd 0.08" in b.shell

    # Passing $0.12 per model (sum $0.36 > $0.25) MUST fail loud!
    bad_sbx = {
        m: {**v, "sandbox_cap_usd": 0.12}
        for m, v in plan_b.B3_REVISED_PER_MODEL_SPECS.items()
    }
    with pytest.raises(ValueError, match="cumulative Sandbox cap"):
        plan_b.verify_b3_revised_cumulative_caps(bad_sbx)

    # Exceeding $5.50 cumulative HF cap MUST fail loud!
    bad_hf = {
        m: {**v, "cap_hf_usd": 2.00}
        for m, v in plan_b.B3_REVISED_PER_MODEL_SPECS.items()
    }
    with pytest.raises(ValueError, match="cumulative HF cap"):
        plan_b.verify_b3_revised_cumulative_caps(bad_hf)


def test_b3_no_critique_mode_aliasing_and_final_report_decomposition(tmp_path: Path):
    """Verify no-critique deep aliasing avoids duplicate sandbox calls and score_final_campaign emits all required audits."""
    fin = es.generate_final300(seed=es.DISPOSABLE_VALIDATION_SEED)
    # 6 distinct roots (2 math, 2 stem, 1 if, 1 tool) + 2 perturbations
    slice_items = (
        [it for it in fin if it["family"] == "fin_modular_power_sum" and not it["is_robustness_variant"]][:2]
        + [it for it in fin if it["family"] == "fin_modular_power_sum" and it["is_robustness_variant"]][:1]
        + [it for it in fin if it["family"] == "fin_carnot_heat_engine" and not it["is_robustness_variant"]][:2]
        + [it for it in fin if it["family"] == "fin_carnot_heat_engine" and it["is_robustness_variant"]][:1]
        + [it for it in fin if it["domain"] == "ifeval"][:1]
        + [it for it in fin if it["domain"] == "tool"][:1]
    )
    blind_items = [es.make_blind_inference_item(it) for it in slice_items]
    by_prompt = {str(it["prompt"]): it for it in slice_items}

    def responder(prompt: str, _max_tokens: int, seed: int) -> runner.CompletionReply:
        matched = next((it for p, it in by_prompt.items() if p in prompt), None)
        assert matched is not None
        if matched["domain"] in ("ifeval", "tool"):
            txt = str(matched["witness_response"])
        elif seed == 0:
            txt = "<|channel>thought\nAttempt 0 wrong.<channel|>\\boxed{-99999}"
        else:
            txt = f"<|channel>thought\nVerified derivation.<channel|>\\boxed{{{matched['gold']}}}"
        return runner.CompletionReply(txt, 50, 120, "stop", -0.1, 0.05, 0.05)

    backend = runner.MockCompletionBackend(responder)
    pol = camp.load_and_verify_frozen_policy(
        REPO_ROOT / "configs" / "edgethink" / "frozen_policies_b1r" / "frozen_policy_b1r_h3_qat_4.json"
    )
    camp_dir = tmp_path / "campaign"
    b2_dir = camp_dir / "b2"
    b2_dir.mkdir(parents=True)
    # Generate B2 K=1 for h3_qat_4 and trained_w4_4
    b2_recs, _ = runner.run_batch_mode(
        blind_items=blind_items,
        mode="fast_standalone",
        backend=backend,
        policy=pol,
        concurrency=1,
        out_jsonl=b2_dir / "b2_records_h3_qat_4.jsonl",
    )
    (b2_dir / "b2_records_trained_w4_4.jsonl").write_text(
        (b2_dir / "b2_records_h3_qat_4.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    reused = {str(r["id"]): [runner.CandidateTrace(**c) for c in r["candidates"]] for r in b2_recs}

    ex = vs.LocalBoundedToolExecutor()
    try:
        meta = camp.run_b3_model_suite(
            arm_id="h3_qat_4",
            final300_blind=blind_items,
            policy=pol,
            backend=backend,
            executor=ex,
            reused_k1_by_id=reused,
            out_dir=camp_dir / "b3",
            concurrency=1,
        )
    finally:
        ex.close()

    assert meta["aliased_identical_no_critique_modes"] == {
        "deep_core": "deep_core_no_critique",
        "deep_verified": "deep_verified_no_critique",
    }
    assert meta["mode_wall_seconds"]["deep_verified"] == 0.0

    rep = pbr.score_final_campaign(
        campaign_dir=camp_dir,
        final300_gold=slice_items,
        out_dir=tmp_path / "report_out",
        n_resamples=200,
        seed=0,
        measurement_mode="cpu_mock_test",
    )
    assert rep["policy_parity_b1_to_b3"]["h3_qat_4"]["parity_verified"] is True
    assert "h3_qat_4" in rep["oracle_headroom_decomposition"]
    oh = rep["oracle_headroom_decomposition"]["h3_qat_4"]["distinct_roots"]
    assert oh["pass_at_5_acc"] == 1.0
    assert oh["total_pass5_headroom_over_standalone_pp"] == 100.0
    assert oh["modes"]["balanced_verified"]["fraction_of_oracle_correct_recovered"] == 1.0

    assert "h3_qat_4" in rep["matched_random_500seed_controls"]
    mr = rep["matched_random_500seed_controls"]["h3_qat_4"]["balanced_verified"]["distinct_roots"]
    assert mr["n_seeds"] == 500
    assert mr["target_correct"] == 4
    assert mr["token_matching_tolerance_tokens"] == 1500
    assert "tok_matched_budget_distribution" in mr
    assert "k_matched_budget_distribution" in mr
    assert "decision_gates" in rep
    for gkey in ("balanced_core", "balanced_verified", "deep_core", "deep_verified"):
        assert gkey in rep["decision_gates"]

    v4 = rep["verifier_4way_audit"]["h3_qat_4::balanced_verified"]
    assert v4["false_confirmations_final"] == 0
    assert v4["false_falsifications"] == 0
    assert v4["partial_only_early_stops"] == 0
    assert "h3_standalone_vs_trained_w4_4_standalone" in rep["secondary_contrasts_unadjusted"]
    assert rep["arms_and_modes"]["h3_qat_4::balanced_verified"]["compute_measurement_basis"] == (
        "shared_k5_pool_replay_not_live_conditional_gpu_savings"
    )


def test_owner_final300_bundle_verifier_zero_disclosure(tmp_path: Path):
    """Verify owner Final-300 verifier passes outside-repo disposable bundle and prints zero gold/prompts."""
    out_dir = tmp_path / "disposable_final300_sealed"
    items = es.generate_final300(seed=es.DISPOSABLE_VALIDATION_SEED)
    es.write_suite_files(items, out_dir / "final300_owner_gold.jsonl", out_dir / "final300_inference_blind.jsonl")

    res = owner_ver.verify_owner_final300_bundle(out_dir=out_dir)
    assert res["status"] == "VERIFIED_READY_FOR_BLIND_B2_B3"
    assert res["n_total"] == 300
    assert res["n_distinct_root_problems"] == 240
    assert res["n_linked_perturbations"] == 60
    assert res["distinct_families"] == 38
    assert res["template_family_overlap_with_cal72_and_cal36"] == 0
    assert res["five_level_contamination_passed"] is True
    assert res["strict_inference_blindness_count"] == "300/300"
    assert res["gold_or_prompts_printed"] is False

    # Ensure no prompt text or gold answer leaks into printed report
    serialized = json.dumps(res)
    assert "Evaluate (" not in serialized
    assert "witness_response" not in serialized

    # Inside-repo path MUST be refused!
    with pytest.raises(ValueError, match="inside repository tree"):
        owner_ver.verify_owner_final300_bundle(out_dir=REPO_ROOT / "tmp_forbidden_final300")
