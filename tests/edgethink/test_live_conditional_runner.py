"""CPU unit tests for genuine live conditional deployment runner (all 6 required controls & exact accounting)."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "edgethink"
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import edgethink_eval_suite as eval_suite  # noqa: E402
import edgethink_live_runner as runner  # noqa: E402
import live_conditional_runner as lcr  # noqa: E402
import plan_b_campaign as campaign  # noqa: E402
import verified_solver as vs  # noqa: E402


def test_live_conditional_runner_all_six_controls_and_exact_accounting(tmp_path: Path) -> None:
    cal = eval_suite.generate_cal72(seed=eval_suite.CAL72_DEV_SEED)[:6]
    blind = [eval_suite.make_blind_inference_item(it) for it in cal]
    pol_path = REPO_ROOT / "configs" / "edgethink" / "frozen_policies_b1r" / "frozen_policy_b1r_h3_qat_4.json"
    pol = campaign.load_and_verify_frozen_policy(pol_path)

    def _short_clean_responder(prompt: str, max_tokens: int, seed: int) -> runner.CompletionReply:
        return runner.CompletionReply(
            text="<|channel>thought\nshort ok<channel|>The final answer is \\boxed{42}.",
            prompt_tokens=64,
            completion_tokens=40,
            finish_reason="stop",
            mean_logprob=-0.05,
            wall_seconds=0.05,
            gpu_seconds=0.05,
        )

    backend = runner.MockCompletionBackend(_short_clean_responder)
    summary = lcr.run_live_conditional_suite(
        arm_id="h3_qat_4",
        blind_items=blind,
        policy=pol,
        backend=backend,
        executor=vs.LocalBoundedToolExecutor(),
        out_dir=tmp_path,
        arms=lcr.LIVE_ARMS,
        n_blocks=3,
        warmup_items=2,
        concurrency=2,
        workload_provenance="operational_timing_replication_on_previously_scored_final300_roots",
    )
    assert summary["zero_pregenerated_unused_candidates"] is True
    assert set(summary["arms"].keys()) == set(lcr.LIVE_ARMS)
    # Standalone stays at K=1 (6 cands, 240 unique gen tokens)
    assert summary["arms"]["live_standalone_k1"]["total_candidates_generated"] == 6
    assert summary["arms"]["live_standalone_k1"]["unique_generated_tokens"] == 240
    # Fixed K=3 generates 18 cands on 6 reasoning items
    assert summary["arms"]["live_fixed_k3"]["total_candidates_generated"] == 18
    # Balanced Core stays at K=1 on short clean answers (zero pre-generated unused candidates!)
    assert summary["arms"]["live_balanced_core"]["total_candidates_generated"] == 6
    assert len(summary["arms"]["live_balanced_core"]["blocks"]) == 3
    # Same-verifier random control invokes the identical deterministic verifier!
    assert "sandbox_calls" in summary["arms"]["live_matched_random_verified"]
    # GPU USD uses actual_batch_wall_seconds, NOT summed_request_service_seconds!
    st = summary["arms"]["live_standalone_k1"]
    assert abs(st["measured_gpu_usd_from_actual_batch_wall"] - round(st["actual_batch_wall_seconds"] * 2.75 / 3600.0, 5)) <= 1e-5

    scored = lcr.score_live_conditional_outputs(gold_items=cal, summary_json=summary, records_dir=tmp_path)
    assert scored["arm_id"] == "h3_qat_4"
    assert set(scored["arms"].keys()) == set(lcr.LIVE_ARMS)


def test_s1r_sandbox_teardown_between_verified_arms_prevents_idle_billing(tmp_path: Path) -> None:
    """Verify S1-R calls executor.close() immediately after each verified arm and supports empirical rate overrides."""
    cal = eval_suite.generate_cal72(seed=eval_suite.CAL72_DEV_SEED)[:6]
    blind = [eval_suite.make_blind_inference_item(it) for it in cal]
    pol_path = REPO_ROOT / "configs" / "edgethink" / "frozen_policies_b1r" / "frozen_policy_b1r_h3_qat_4.json"
    pol = campaign.load_and_verify_frozen_policy(pol_path)

    class _TrackingExecutor(vs.LocalBoundedToolExecutor):
        def __init__(self) -> None:
            super().__init__()
            self._session = "mock_baseten_session"
            self.close_calls = 0

        def close(self) -> None:
            # Simulates BasetenBoundedToolExecutor.close(): closes remote session without shutting down local pool
            self._session = None
            self.close_calls += 1

    def _short_clean(prompt: str, max_tokens: int, seed: int) -> runner.CompletionReply:
        return runner.CompletionReply(
            text="<|channel>thought\nok<channel|>\\boxed{42}",
            prompt_tokens=32,
            completion_tokens=20,
            finish_reason="stop",
            mean_logprob=-0.05,
            wall_seconds=0.02,
            gpu_seconds=0.02,
        )

    tr_exec = _TrackingExecutor()
    summary = lcr.run_live_conditional_suite(
        arm_id="h3_qat_4",
        blind_items=blind,
        policy=pol,
        backend=runner.MockCompletionBackend(_short_clean),
        executor=tr_exec,
        out_dir=tmp_path,
        arms=("live_balanced_verified", "live_matched_random", "live_matched_random_verified"),
        n_blocks=3,
        warmup_items=0,
        concurrency=1,
        override_emp_bv_k2_rate=0.1944,
        override_emp_bv_k3_given_k2_rate=0.4286,
    )
    assert summary["sandbox_teardown_between_arms"] is True
    assert summary["block_variability_definition"] == "three_disjoint_item_partitions_not_identical_workload_repeats"
    # Closed immediately after live_balanced_verified AND after live_matched_random_verified (2 verified arms -> 2 closes)
    assert tr_exec.close_calls == 2
    assert summary["sandbox_cumulative_budget_exceeded_count"] == 0
    assert "live_balanced_verified_vs_live_matched_random_verified" in summary["c0_identity_audit"]


def test_s1r_cli_dry_run_validates_without_name_error(tmp_path: Path, capsys) -> None:
    """Ensure CLI --dry-run executes cleanly without NameError or GPU launch."""
    import json

    cal = eval_suite.generate_cal72(seed=eval_suite.CAL72_DEV_SEED)[:6]
    blind = [eval_suite.make_blind_inference_item(it) for it in cal]
    blind_path = tmp_path / "blind.jsonl"
    blind_path.write_text("\n".join(json.dumps(x) for x in blind) + "\n", encoding="utf-8")
    pol_path = REPO_ROOT / "configs" / "edgethink" / "frozen_policies_b1r" / "frozen_policy_b1r_h3_qat_4.json"
    rc = lcr.main(
        [
            "run",
            "--model",
            "h3_qat_4",
            "--blind-items",
            str(blind_path),
            "--policy-json",
            str(pol_path),
            "--arms",
            "live_balanced_verified,live_matched_random_verified",
            "--workload-provenance",
            "operational_timing_replication_on_previously_scored_final300_roots",
            "--n-blocks",
            "3",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "dry_run_validated"
    assert out["n_disjoint_partitions"] == 3
    assert out["zero_gpu_launched"] is True
