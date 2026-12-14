"""CPU unit tests for scripts/edgethink/plan_b_report.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.edgethink import edgethink_eval_suite as es
from scripts.edgethink import edgethink_live_runner as runner
from scripts.edgethink import plan_b_report as pbr


def _fake_record(item: dict, text: str, *, reused: bool = False, aborted: bool = False, ver_cov: bool = False) -> dict:
    key, vfmt = runner.extract_candidate_key(text, item["domain"])
    return {
        "id": item["id"],
        "domain": item["domain"],
        "family": item["family"],
        "root_id": item["root_id"],
        "is_robustness_variant": bool(item.get("is_robustness_variant", False)),
        "mode": "test",
        "chosen_text": text,
        "chosen_key": key,
        "chosen_attempt_idx": 0,
        "num_candidates_generated": 1,
        "early_abort_triggered": aborted,
        "two_stage_continued": False,
        "structural_retry_triggered": False,
        "verifier_retry_triggered": False,
        "self_critique_triggered": False,
        "selection_meta": {},
        "verifier_meta": {
            "verifier_calls": 1 if ver_cov else 0,
            "verifier_exec_ok": 1 if ver_cov else 0,
            "verifier_confirmed": 1 if ver_cov else 0,
            "verifier_falsified": 0,
            "verifier_covered": ver_cov,
            "verifier_overhead_seconds": 0.05 if ver_cov else 0.0,
            "sandbox_cpu_seconds": 0.05 if ver_cov else 0.0,
            "tool_counts": {"arithmetic": 1} if ver_cov else {},
        },
        "tokens": {
            "generated_kept": 120,
            "discarded_aborted": 0,
            "prefill_initial": 40,
            "prefill_continuation": 0,
            "retry_tokens": 0,
            "self_critique_tokens": 0,
            "total_generated_billed": 120,
        },
        "gpu_seconds": 0.25,
        "wall_seconds": 0.25,
        "sandbox_cpu_seconds": 0.05 if ver_cov else 0.0,
        "candidates": [
            {
                "attempt_idx": 0,
                "seed": 0,
                "text": text,
                "completion_tokens": 120,
                "prompt_tokens_initial": 40,
                "prompt_tokens_continuation": 0,
                "finish_reason": "stop",
                "truncated": False,
                "aborted_early": aborted,
                "discarded_tokens": 0,
                "two_stage_continued": False,
                "mean_logprob": -0.1,
                "wall_seconds": 0.25,
                "gpu_seconds": 0.25,
                "extracted_key": key,
                "valid_format": vfmt,
                "reused_from": "prior_compatible_pool" if reused else None,
                "verifier_status": "confirmed" if ver_cov else None,
                "verifier_details": None,
            }
        ],
    }


def _gold_text(item: dict) -> str:
    if item["domain"] in ("ifeval", "tool"):
        return str(item["witness_response"])
    return f"<|channel>thought\nExact.<channel|>\\boxed{{{item['gold']}}}"


def _wrong_text(item: dict) -> str:
    if item["domain"] in ("ifeval", "tool"):
        return "wrong,,,"
    return "<|channel>thought\nWrong.<channel|>\\boxed{-999999}"


def test_b1_gate_scorer_and_final_campaign_pareto_report_and_policy_drift_guard(tmp_path: Path):
    cal = es.generate_cal72(seed=2026120901)[:8]
    fin = es.generate_final300(seed=66666666)
    # 8 primary roots across 4 families + 2 linked robustness variants
    fin_slice = (
        [it for it in fin if it["family"] == "fin_modular_power_sum" and not it["is_robustness_variant"]][:2]
        + [it for it in fin if it["family"] == "fin_modular_power_sum" and it["is_robustness_variant"]][:1]
        + [it for it in fin if it["family"] == "fin_carnot_heat_engine" and not it["is_robustness_variant"]][:2]
        + [it for it in fin if it["family"] == "fin_carnot_heat_engine" and it["is_robustness_variant"]][:1]
        + [it for it in fin if it["domain"] == "ifeval"][:2]
        + [it for it in fin if it["domain"] == "tool"][:2]
    )

    camp = tmp_path / "campaign"
    pol = runner.ControllerPolicy(model_id="h3_qat_4", selector="shortest_valid", calibration_source="cal72_per_model_fit")
    pol_sha = pol.policy_sha256()

    # Build B1 dir (H3 Balanced Core rescues 3 items over Standalone & beats matched_random!)
    b1_h3 = camp / "b1" / "h3_qat_4"
    b1_h3.mkdir(parents=True)
    (b1_h3 / "frozen_policy_h3_qat_4.json").write_text(json.dumps({**pol.__dict__, "policy_sha256": pol_sha}), encoding="utf-8")
    (b1_h3 / "records_fast_standalone.jsonl").write_text(
        "\n".join(json.dumps(_fake_record(it, _gold_text(it) if i < 2 else _wrong_text(it))) for i, it in enumerate(cal)) + "\n",
        encoding="utf-8",
    )
    (b1_h3 / "records_balanced_core.jsonl").write_text(
        "\n".join(json.dumps(_fake_record(it, _gold_text(it) if i < 5 else _wrong_text(it))) for i, it in enumerate(cal)) + "\n",
        encoding="utf-8",
    )
    (b1_h3 / "records_balanced_verified.jsonl").write_text(
        "\n".join(json.dumps(_fake_record(it, _gold_text(it) if i < 6 else _wrong_text(it), ver_cov=True)) for i, it in enumerate(cal)) + "\n",
        encoding="utf-8",
    )
    (b1_h3 / "records_matched_random.jsonl").write_text(
        "\n".join(json.dumps(_fake_record(it, _gold_text(it) if i < 3 else _wrong_text(it))) for i, it in enumerate(cal)) + "\n",
        encoding="utf-8",
    )

    b1_rep = pbr.evaluate_b1_directory(b1_dir=camp / "b1", cal72_gold=cal, measurement_mode="cpu_mock_test")
    assert b1_rep["b1_advancement_gate"]["advance_to_b3_b4_eligible"] is True
    assert b1_rep["frozen_policies_manifest"]["h3_qat_4"]["policy_sha256"] == pol_sha

    # Build B2 (H3 & BF16 standalone) + B3 (H3 balanced_core & balanced_verified reusing B2 K=1) + B4 (12 GiB proxy)
    (camp / "b2").mkdir(parents=True)
    (camp / "b2" / "b2_records_h3_qat_4.jsonl").write_text(
        "\n".join(json.dumps(_fake_record(it, _gold_text(it) if i < 4 else _wrong_text(it))) for i, it in enumerate(fin_slice)) + "\n",
        encoding="utf-8",
    )
    (camp / "b2" / "b2_records_stock_bf16.jsonl").write_text(
        "\n".join(json.dumps(_fake_record(it, _gold_text(it) if i < 6 else _wrong_text(it))) for i, it in enumerate(fin_slice)) + "\n",
        encoding="utf-8",
    )
    b3_h3 = camp / "b3" / "h3_qat_4"
    b3_h3.mkdir(parents=True)
    (b3_h3 / "b3_model_meta.json").write_text(json.dumps({"policy_sha256": pol_sha}), encoding="utf-8")
    (b3_h3 / "records_balanced_core.jsonl").write_text(
        "\n".join(json.dumps(_fake_record(it, _gold_text(it) if i < 7 else _wrong_text(it), reused=True)) for i, it in enumerate(fin_slice)) + "\n",
        encoding="utf-8",
    )
    (b3_h3 / "records_balanced_verified.jsonl").write_text(
        "\n".join(json.dumps(_fake_record(it, _gold_text(it), reused=True, ver_cov=True)) for it in fin_slice) + "\n",
        encoding="utf-8",
    )
    (camp / "b4").mkdir(parents=True)
    (camp / "b4" / "b4_h3_qat_4_balanced_verified.jsonl").write_text(
        "\n".join(json.dumps(_fake_record(it, _gold_text(it), ver_cov=True)) for it in fin_slice) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "final_report_out"
    rep = pbr.score_final_campaign(
        campaign_dir=camp,
        final300_gold=fin_slice,
        out_dir=out_dir,
        n_resamples=300,
        seed=0,
        measurement_mode="cpu_mock_test",
    )
    assert rep["policy_parity_b1_to_b3"]["h3_qat_4"]["parity_verified"] is True
    assert rep["trajectory_reuse_audit"]["h3_qat_4::balanced_verified"]["reused_attempt0_count"] == len(fin_slice)
    assert rep["arms_and_modes"]["h3_qat_4::balanced_verified_12gib_proxy"]["claims_physical_12gib_consumer_gpu_fit"] is False
    assert "h3_balanced_verified_vs_bf16_standalone" in rep["family_clustered_contrasts_holm"]
    c_main = rep["family_clustered_contrasts_holm"]["h3_balanced_verified_vs_bf16_standalone"]
    assert c_main["primary_roots_only"] is True
    assert c_main["n_items"] == 8
    assert c_main["p_holm"] >= c_main["p_two_sided_root_paired"]
    assert (out_dir / "plan_b_tables.md").is_file()

    # Policy drift between B1 and B3 MUST fail loud!
    (b3_h3 / "b3_model_meta.json").write_text(json.dumps({"policy_sha256": "deadbeef" * 8}), encoding="utf-8")
    with pytest.raises(ValueError, match="POLICY DRIFT"):
        pbr.score_final_campaign(
            campaign_dir=camp,
            final300_gold=fin_slice,
            out_dir=out_dir,
            n_resamples=50,
            measurement_mode="cpu_mock_test",
        )
