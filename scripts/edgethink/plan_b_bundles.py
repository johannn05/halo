"""Plan B execution gates, budget reconciliation, and HF Jobs dry-run launch bundles (B0-B4).

Retains provisional Plan B HF expected / cap figures:
    B0:  $0.45 expected / $0.69 cap  (Public reproduction, free HF dev)
    B1:  $1.60 expected / $2.15 cap  (Cal-72 live optimization, free HF dev)
    B1b: $1.08 expected / $1.50 cap  (Conditional diversity experiment, max 1 bounded experiment)
    B2:  $2.19 expected / $2.90 cap  (Final-300 standalone, 4 models — PRESERVED even if B1 fails!)
    B3:  $5.90 expected / $8.10 cap  (Full Core/Verified evaluation, 3 models)
    B4:  $2.53 expected / $3.60 cap  (W4-4 adaptive + 12 GiB memory comparison)
    Total: $13.75 expected / $18.94 cap (+ $0.35 estimated Baseten Sandbox)

Funding pools & isolation:
- Existing free HF dev credits: $3.31 (B0+B1 combined cap = $2.84 <= $3.31, headroom $0.47).
- Owner willing to contribute up to $18.00 personally to HF AFTER B1 calibration ($21.31 total dev
  vs $18.94 aggregate Plan B cap).
- Strictly restricted pools (NEVER touched by Plan B):
    * $12.00 remaining personal allowance
    * $8.78 Modal dev balance
    * $75.00 protected/final-validation reserves ($16 HF final-val, $20 HF protected,
      $9 Modal final-val, $30 Modal protected).
- Default mode is strictly ``--dry-run`` ($0.00 spent; zero GPU/Baseten/sealed access).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hf_jobs_bundle as bundles  # noqa: E402

SERVING_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
RTX_PRO_6000_USD_PER_HOUR = 2.75

FUNDING_POOLS = {
    "free_hf_dev_usd": 3.31,
    "b1_settled_hf_usd": 1.6615,
    "free_hf_dev_remaining_post_b1_usd": 1.65,
    "conditional_personal_hf_topup_max_usd": 18.00,
    "personal_funds_auto_spend_allowed": False,
    "total_plan_b_hf_available_usd": 21.31,
    "restricted_personal_allowance_usd": 12.00,
    "restricted_modal_dev_usd": 8.78,
    "restricted_hf_final_val_reserve_usd": 16.00,
    "sealed_4arm_settled_hf_usd": 3.57,
    "unused_hf_final_val_internal_allocation_usd": 12.43,
    "unused_hf_final_val_release_status": "HELD_CONDITIONAL_PENDING_B0_AND_OWNER_BILLING_RECONCILIATION",
    "restricted_hf_protected_reserve_usd": 20.00,
    "restricted_modal_final_val_reserve_usd": 9.00,
    "restricted_modal_protected_reserve_usd": 30.00,
    "restricted_total_reserves_usd": 75.00,
    "estimated_baseten_sandbox_total_usd": 0.35,
}

# Immutable historical preservation of the failed original B1 calibration gate & frozen policy hashes.
ORIGINAL_B1_PRESERVED_RECORD: dict[str, Any] = {
    "hf_job_id": "6b1a0cb327757469b97134f4",
    "completed_utc": "2026-12-10T02:57:58Z",
    "settled_hf_usd": 1.6615,
    "settled_baseten_sandbox_usd": 0.0178,
    "n_items": 72,
    "gate_passed": False,
    "advance_to_b3_b4_eligible": False,
    "failed_checks": {
        "live_cancellation_overhead_ok": {"passed": False, "measured_pct": 13.34, "threshold_pct": 12.0},
        "beats_or_matches_random_allocation": {"passed": False, "controller_minus_matched_random_items": -3},
    },
    "flagship_negative_and_diagnostic_results": {
        "balanced_core_strict_acc": 0.81944,
        "balanced_verified_strict_acc": 0.80556,
        "matched_random_strict_acc": 0.86111,
        "deep_core_strict_acc": 0.80556,
        "deep_verified_strict_acc": 0.86111,
        "balanced_verified_sandbox_calls": 0,
        "verified_net_rescued_over_core": -1,
    },
    "preserved_original_b1_policy_sha256": {
        "h3_qat_4": "f293cd5f8aa0dee392370e3c582087f636812c7cb5252fe70498ab191e5eaaf0",
        "google_w4_qat": "fcb7b2bf211caada6f30f77e26f3905572ea007eb228066ce6022825b242379d",
        "stock_bf16": "7458701c3d965f227bd3fa18963284d4474b489428f24d5d68cfb33ddf700ea3",
    },
}


@dataclasses.dataclass(frozen=True)
class PlanBStage:
    stage_id: str
    title: str
    expected_hf_usd: float
    cap_hf_usd: float
    baseten_sandbox_usd: float
    timeout_minutes: int
    funding_pool: str
    requires_owner_authorization: bool
    requires_frozen_policy: bool
    requires_final_set_isolation: bool
    preserved_if_b1_fails: bool
    models: tuple[str, ...]
    command_template: str


PLAN_B_STAGES: dict[str, PlanBStage] = {
    "B0": PlanBStage(
        stage_id="B0",
        title="Public clean-checkout anonymous reproduction",
        expected_hf_usd=0.45,
        cap_hf_usd=0.69,
        baseten_sandbox_usd=0.00,
        timeout_minutes=15,
        funding_pool="free_hf_dev",
        requires_owner_authorization=True,
        requires_frozen_policy=False,
        requires_final_set_isolation=False,
        preserved_if_b1_fails=True,
        models=("stock_bf16", "h3_qat_4"),
        command_template=(
            "env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_HUB_TOKEN HF_HOME=/tmp/edgethink_empty_hf "
            "python3 -u scripts/edgethink/reproduce_eval.py "
            "--base-model google/gemma-4-E4B-it --base-revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c "
            "--trained-model johannn05/edgethink-gemma4-e4b-h3-qat-4 --trained-revision <PUBLIC_MODEL_REV> "
            "--eval-dataset johannn05/edgethink-gemma4-e4b-datasets --eval-dataset-file eval/dev_math.jsonl "
            "--eval-dataset-revision <PUBLIC_DATASET_REV> --max-num-batched-tokens 16384 --anonymous "
            "--seed 0 --out-dir /tmp/edgethink_b0_repro --report_to=none"
        ),
    ),
    "B1": PlanBStage(
        stage_id="B1",
        title="Cal-72 live optimization (3 models, nested K=1/2/3/5, P3072 early-abort, Core+Verified)",
        expected_hf_usd=1.60,
        cap_hf_usd=2.15,
        baseten_sandbox_usd=0.05,
        timeout_minutes=46,
        funding_pool="free_hf_dev",
        requires_owner_authorization=True,
        requires_frozen_policy=False,
        requires_final_set_isolation=False,
        preserved_if_b1_fails=True,
        models=("h3_qat_4", "google_w4_qat", "stock_bf16"),
        command_template=(
            "python3 -u scripts/edgethink/plan_b_campaign.py run "
            "--stage B1 --blind-items /tmp/bundle_io/cal72_inference_blind.jsonl "
            "--cal-gold /tmp/bundle_io/cal72_dev.jsonl "
            "--concurrency 32 --use-baseten-sandbox --sandbox-max-cost-usd 0.15 --seed 0 "
            "--out-dir /tmp/edgethink_b1_out --publish-dir /outputs/plan_b_20261210/b1"
        ),
    ),
    "B1b": PlanBStage(
        stage_id="B1b",
        title="Conditional single bounded alternative-method diversity experiment (44 cal reasoning items)",
        expected_hf_usd=1.08,
        cap_hf_usd=1.50,
        baseten_sandbox_usd=0.00,
        timeout_minutes=32,
        funding_pool="free_hf_dev_or_personal_topup",
        requires_owner_authorization=True,
        requires_frozen_policy=False,
        requires_final_set_isolation=False,
        preserved_if_b1_fails=False,
        models=("h3_qat_4", "google_w4_qat", "stock_bf16"),
        command_template=(
            "python3 -u scripts/edgethink/plan_b_campaign.py run "
            "--stage B1b --blind-items /tmp/bundle_io/cal72_inference_blind.jsonl "
            "--concurrency 16 --seed 100 --out-dir /tmp/edgethink_b1b_out "
            "&& cp -r /tmp/edgethink_b1b_out/. /outputs/plan_b_20261210/b1b/"
        ),
    ),
    "B2": PlanBStage(
        stage_id="B2",
        title="Final-300 standalone single-shot generalization (all 4 models, PRESERVED regardless of B1)",
        expected_hf_usd=2.19,
        cap_hf_usd=2.90,
        baseten_sandbox_usd=0.00,
        timeout_minutes=63,
        funding_pool="conditional_personal_hf_topup",
        requires_owner_authorization=True,
        requires_frozen_policy=True,
        requires_final_set_isolation=True,
        preserved_if_b1_fails=True,
        models=("h3_qat_4", "stock_bf16", "google_w4_qat", "trained_w4_4"),
        command_template=(
            "python3 -u scripts/edgethink/plan_b_campaign.py run "
            "--stage B2 --blind-items /tmp/bundle_io/final300_inference_blind.jsonl "
            "--bucket-mount /outputs --concurrency 32 --seed 0 --out-dir /tmp/edgethink_b2_out "
            "&& cp -r /tmp/edgethink_b2_out/. /outputs/plan_b_20261210/b2/"
        ),
    ),
    "B3": PlanBStage(
        stage_id="B3",
        title="Final-300 full Core/Verified evaluation (3 isolated per-model jobs, reuses B2 K=1)",
        expected_hf_usd=5.90,
        cap_hf_usd=8.10,
        baseten_sandbox_usd=0.25,
        timeout_minutes=176,
        funding_pool="conditional_personal_hf_topup",
        requires_owner_authorization=True,
        requires_frozen_policy=True,
        requires_final_set_isolation=True,
        preserved_if_b1_fails=False,
        models=("h3_qat_4", "google_w4_qat", "stock_bf16"),
        command_template=(
            "python3 -u scripts/edgethink/plan_b_campaign.py run "
            "--stage B3 --model h3_qat_4 --blind-items /tmp/bundle_io/final300_inference_blind.jsonl "
            "--policy-json /tmp/bundle_io/frozen_policy_h3_qat_4.json "
            "--reused-records /outputs/plan_b_20261210/b2/b2_records_h3_qat_4.jsonl "
            "--concurrency 16 --use-baseten-sandbox --seed 0 --out-dir /tmp/edgethink_b3_h3_qat_4 "
            "&& cp -r /tmp/edgethink_b3_h3_qat_4/. /outputs/plan_b_20261210/b3/h3_qat_4/"
        ),
    ),
    "B4": PlanBStage(
        stage_id="B4",
        title="Trained W4-4 adaptive comparison (conditional on affordability) + live 12 GiB allocator-proxy check",
        expected_hf_usd=2.53,
        cap_hf_usd=3.60,
        baseten_sandbox_usd=0.05,
        timeout_minutes=78,
        funding_pool="conditional_personal_hf_topup",
        requires_owner_authorization=True,
        requires_frozen_policy=True,
        requires_final_set_isolation=True,
        preserved_if_b1_fails=False,
        models=("trained_w4_4", "h3_qat_4"),
        command_template=(
            "python3 -u scripts/edgethink/plan_b_campaign.py run "
            "--stage B4 --blind-items /tmp/bundle_io/final300_inference_blind.jsonl "
            "--policy-json /tmp/bundle_io/frozen_policy_h3_qat_4.json "
            "--reused-records /outputs/plan_b_20261210/b2/b2_records_trained_w4_4.jsonl "
            "--bucket-mount /outputs --concurrency 16 --use-baseten-sandbox --seed 0 "
            "--out-dir /tmp/edgethink_b4_out "
            "&& cp -r /tmp/edgethink_b4_out/. /outputs/plan_b_20261210/b4/"
        ),
    ),
}

# Tightened B1-R engineering/policy-screening pilot (strictly separate from original PLAN_B_STAGES["B1"])
PLAN_B_REPAIR_STAGES: dict[str, PlanBStage] = {
    "B1R": PlanBStage(
        stage_id="B1R",
        title="B1-R tightened 36-item fresh-seed live screening pilot (3 models, P3072 retired, no-critique Deep default, $1.50 HF cap)",
        expected_hf_usd=0.93,
        cap_hf_usd=1.50,
        baseten_sandbox_usd=0.03,
        timeout_minutes=32,  # 32m * $2.75/h = $1.47 worst case <= $1.50 hard cap
        funding_pool="free_hf_dev_or_conditional_released_final_val",
        requires_owner_authorization=True,
        requires_frozen_policy=False,
        requires_final_set_isolation=False,
        preserved_if_b1_fails=True,
        models=("h3_qat_4", "google_w4_qat", "stock_bf16"),
        command_template=(
            "python3 -u scripts/edgethink/plan_b_campaign.py run "
            "--stage B1R --blind-items /tmp/bundle_io/cal36_b1r_fresh_inference_blind.jsonl "
            "--cal-gold /tmp/bundle_io/cal36_b1r_fresh_dev.jsonl "
            "--concurrency 32 --use-baseten-sandbox --sandbox-max-cost-usd 0.10 --seed 0 "
            "--out-dir /tmp/edgethink_b1r_out --publish-dir /outputs/plan_b_20261210/b1r"
        ),
    ),
}

# Legacy isolated per-model B3 sub-job timeout & cap allocations with two-stage P3072 (50+55+71=176m; $8.10 cap)
B3_PER_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "h3_qat_4": {"timeout_minutes": 50, "cap_hf_usd": 2.30},
    "google_w4_qat": {"timeout_minutes": 55, "cap_hf_usd": 2.55},
    "stock_bf16": {"timeout_minutes": 71, "cap_hf_usd": 3.25},
}

# Revised B3 per-model specs WITHOUT two-stage P3072 and WITHOUT default Deep self-critique:
# Reuses B2 K=1 (c0) and generates nested attempts 1..4 ONCE at c=32 on the identical shared pool across
# balanced_core, balanced_verified, matched_random, uniform_k3, deep_core, and deep_verified.
# Grounded in measured B1 RTX PRO 6000 ($2.75/hr) cold startup + c=32 straggler-inclusive throughput:
#   h3_qat_4 (2,340 tok/s): 3.4m startup + 17.7m (240 reasoning x 4 attempts x ~2.6k tok) + 1.0m struct/sbx = 22.1m ($1.01 exp) -> 34m ($1.56 cap)
#   google_w4_qat (2,148 tok/s): 3.3m startup + 20.0m + 1.0m = 24.3m ($1.11 exp) -> 38m ($1.74 cap)
#   stock_bf16 (1,445 tok/s): 3.4m startup + 27.0m + 1.0m = 31.4m ($1.44 exp) -> 48m ($2.20 cap)
# Total: 77.8m ($3.56 exp) / 120m ($5.50 cap) — saves $2.34 exp (-39.7%) and $2.60 cap (-32.1%) vs legacy B3!
B3_REVISED_PER_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "h3_qat_4": {"expected_minutes": 22.1, "expected_hf_usd": 1.01, "timeout_minutes": 34, "cap_hf_usd": 1.56, "sandbox_cap_usd": 0.08},
    "google_w4_qat": {"expected_minutes": 24.3, "expected_hf_usd": 1.11, "timeout_minutes": 38, "cap_hf_usd": 1.74, "sandbox_cap_usd": 0.08},
    "stock_bf16": {"expected_minutes": 31.4, "expected_hf_usd": 1.44, "timeout_minutes": 48, "cap_hf_usd": 2.20, "sandbox_cap_usd": 0.08},
}

# Hard cumulative caps across ALL Revised B3 model jobs combined (never per-model!).
B3_REVISED_CUMULATIVE_CAPS: dict[str, float] = {
    "hf_usd": 5.50,
    "baseten_sandbox_usd": 0.25,
}


def verify_b3_revised_cumulative_caps(
    per_model_specs: Mapping[str, Mapping[str, Any]] = B3_REVISED_PER_MODEL_SPECS,
) -> dict[str, Any]:
    """Enforce Revised B3 HF ($5.50) and Baseten Sandbox ($0.25) caps CUMULATIVELY across all model jobs."""
    sum_hf_cap = round(sum(float(v["cap_hf_usd"]) for v in per_model_specs.values()), 2)
    sum_sbx_cap = round(sum(float(v["sandbox_cap_usd"]) for v in per_model_specs.values()), 2)
    max_hf = B3_REVISED_CUMULATIVE_CAPS["hf_usd"]
    max_sbx = B3_REVISED_CUMULATIVE_CAPS["baseten_sandbox_usd"]
    if sum_hf_cap > max_hf + 1e-6:
        raise ValueError(f"Revised B3 cumulative HF cap ${sum_hf_cap:.2f} exceeds hard limit ${max_hf:.2f}")
    if sum_sbx_cap > max_sbx + 1e-6:
        raise ValueError(f"Revised B3 cumulative Sandbox cap ${sum_sbx_cap:.2f} exceeds hard limit ${max_sbx:.2f}")
    return {
        "cumulative_hf_cap_sum_usd": sum_hf_cap,
        "cumulative_hf_cap_limit_usd": max_hf,
        "cumulative_sandbox_cap_sum_usd": sum_sbx_cap,
        "cumulative_sandbox_cap_limit_usd": max_sbx,
        "cumulative_caps_verified": True,
    }


def recost_revised_b3_without_p3072() -> dict[str, Any]:
    """Return exact cost comparison between legacy two-stage P3072 B3 and revised single-shot shared-pool B3."""
    legacy_exp = PLAN_B_STAGES["B3"].expected_hf_usd
    legacy_cap = PLAN_B_STAGES["B3"].cap_hf_usd
    legacy_min = PLAN_B_STAGES["B3"].timeout_minutes
    rev_exp = round(sum(float(v["expected_hf_usd"]) for v in B3_REVISED_PER_MODEL_SPECS.values()), 2)
    rev_cap = round(sum(float(v["cap_hf_usd"]) for v in B3_REVISED_PER_MODEL_SPECS.values()), 2)
    rev_exp_min = round(sum(float(v["expected_minutes"]) for v in B3_REVISED_PER_MODEL_SPECS.values()), 1)
    rev_cap_min = sum(int(v["timeout_minutes"]) for v in B3_REVISED_PER_MODEL_SPECS.values())
    return {
        "schema": "edgethink.b3_revised_recost.v1",
        "two_stage_p3072_retired": True,
        "default_deep_self_critique_disabled": True,
        "shared_nested_k5_pool_reusing_b2_c0": True,
        "timing_basis": "measured_b1_rtx_pro_6000_startup_and_c32_straggler_inclusive_tok_per_s",
        "per_model": B3_REVISED_PER_MODEL_SPECS,
        "revised_totals": {
            "expected_minutes": rev_exp_min,
            "expected_hf_usd": rev_exp,
            "timeout_minutes": rev_cap_min,
            "cap_hf_usd": rev_cap,
            "estimated_baseten_sandbox_usd": 0.25,
        },
        "legacy_p3072_totals": {
            "expected_hf_usd": legacy_exp,
            "timeout_minutes": legacy_min,
            "cap_hf_usd": legacy_cap,
        },
        "savings_vs_legacy_b3": {
            "expected_hf_saved_usd": round(legacy_exp - rev_exp, 2),
            "expected_hf_saved_pct": round(100.0 * (legacy_exp - rev_exp) / legacy_exp, 1),
            "cap_hf_saved_usd": round(legacy_cap - rev_cap, 2),
            "cap_hf_saved_pct": round(100.0 * (legacy_cap - rev_cap) / legacy_cap, 1),
            "timeout_minutes_saved": legacy_min - rev_cap_min,
        },
    }


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    """Wilson 95% score interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def evaluate_b1b_diversity_trigger(
    *,
    n_reasoning_cal: int = 44,
    pass_at_1_count: int,
    pass_at_3_count: int,
    pass_at_5_count: int,
    best_selector_count: int,
    mean_distinct_answers_on_k1_wrong: float,
    b1b_expected_usd: float = 1.08,
    b1b_cap_usd: float = 1.50,
    remaining_budget_usd: float = 18.47,
) -> dict[str, Any]:
    """Multi-signal B1b diversity trigger replacing the rigid 2 pp threshold on the 44 reasoning cal items.

    Considers newly rescued counts (K=1->3 and K=3->5), candidate diversity on K=1 failures,
    oracle-selection headroom (pass@5 - best_selector), Wilson 95% uncertainty, and B1b cost.
    Permits AT MOST ONE bounded alternative-method experiment if generation diversity is saturated.
    """
    if n_reasoning_cal <= 0:
        raise ValueError("n_reasoning_cal must be positive")
    newly_rescued_1_to_3 = max(0, pass_at_3_count - pass_at_1_count)
    newly_rescued_3_to_5 = max(0, pass_at_5_count - pass_at_3_count)
    k1_wrong = max(0, n_reasoning_cal - pass_at_1_count)
    oracle_headroom_items = max(0, pass_at_5_count - best_selector_count)
    oracle_headroom_pp = round(100.0 * oracle_headroom_items / n_reasoning_cal, 2)
    pass5_ci = wilson_ci95(pass_at_5_count, n_reasoning_cal)
    sel_ci = wilson_ci95(best_selector_count, n_reasoning_cal)

    # Generation is saturated when K=3->5 rescues <= 1 new item AND candidate diversity on failed items is low (< 1.75)
    # AND there is meaningful unsolved room (k1_wrong >= 8) AND B1b fits budget.
    diversity_saturated = (newly_rescued_3_to_5 <= 1) and (mean_distinct_answers_on_k1_wrong < 1.75)
    selection_already_bottleneck = oracle_headroom_items >= 4
    affordable = remaining_budget_usd >= b1b_cap_usd

    trigger_b1b = bool(diversity_saturated and (not selection_already_bottleneck) and k1_wrong >= 8 and affordable)
    if selection_already_bottleneck:
        rationale = (
            f"SKIP B1b: oracle-selection headroom is already {oracle_headroom_items}/{n_reasoning_cal} "
            f"({oracle_headroom_pp} pp); bottleneck is candidate selection/verification rather than generation diversity."
        )
    elif trigger_b1b:
        rationale = (
            f"TRIGGER ONE bounded B1b experiment (${b1b_expected_usd:.2f} exp / ${b1b_cap_usd:.2f} cap): "
            f"only {newly_rescued_3_to_5} newly rescued from K=3->5 with low diversity "
            f"({mean_distinct_answers_on_k1_wrong:.2f} distinct answers/failed item) and small selector headroom ({oracle_headroom_items} items)."
        )
    else:
        rationale = (
            f"SKIP B1b: generation diversity is adequate ({newly_rescued_3_to_5} newly rescued K=3->5, "
            f"{mean_distinct_answers_on_k1_wrong:.2f} distinct answers/failed item) or budget constrained."
        )

    return {
        "n_reasoning_calibration_items": n_reasoning_cal,
        "pass_at_1_count": pass_at_1_count,
        "pass_at_3_count": pass_at_3_count,
        "pass_at_5_count": pass_at_5_count,
        "newly_rescued_k1_to_k3": newly_rescued_1_to_3,
        "newly_rescued_k3_to_k5": newly_rescued_3_to_5,
        "best_selector_count": best_selector_count,
        "oracle_headroom_items": oracle_headroom_items,
        "oracle_headroom_pp": oracle_headroom_pp,
        "pass5_wilson_ci95": list(pass5_ci),
        "selector_wilson_ci95": list(sel_ci),
        "mean_distinct_answers_on_k1_wrong": round(mean_distinct_answers_on_k1_wrong, 3),
        "b1b_expected_usd": b1b_expected_usd,
        "b1b_cap_usd": b1b_cap_usd,
        "trigger_b1b": trigger_b1b,
        "max_bounded_experiments_permitted": 1,
        "rationale": rationale,
    }


def evaluate_b1_advancement_gate(
    *,
    live_two_stage_overhead_pct: float,
    core_net_rescued_items: int,
    core_regressed_items: int,
    verified_net_rescued_over_core: int,
    controller_minus_matched_random_items: int,
    verifier_coverage_rate: float,
    verifier_exec_success_rate: float,
    sandbox_security_violations: int,
    b1_actual_hf_usd: float,
    b0_actual_hf_usd: float,
    n_reasoning_cal: int = 44,
    free_hf_dev_start_usd: float = FUNDING_POOLS["free_hf_dev_usd"],
) -> dict[str, Any]:
    """Evaluate B1 live calibration results to gate B3/B4 while ALWAYS preserving B2."""
    remaining_free_hf = max(0.0, round(free_hf_dev_start_usd - b0_actual_hf_usd - b1_actual_hf_usd, 2))
    b2_stage = PLAN_B_STAGES["B2"]
    min_personal_for_b2_only = max(0.0, round(b2_stage.cap_hf_usd - remaining_free_hf, 2))

    checks = {
        "live_cancellation_overhead_ok": live_two_stage_overhead_pct <= 12.0,
        "zero_sandbox_security_violations": sandbox_security_violations == 0,
        "verifier_exec_health_ok": verifier_exec_success_rate >= 0.90 if verifier_coverage_rate > 0 else True,
        "positive_adaptive_or_verifier_signal": (core_net_rescued_items >= 2) or (verified_net_rescued_over_core >= 1),
        "beats_or_matches_random_allocation": controller_minus_matched_random_items >= 0,
    }
    advance_b3_b4 = all(checks.values())

    b3_b4_saved_exp = round(PLAN_B_STAGES["B3"].expected_hf_usd + PLAN_B_STAGES["B4"].expected_hf_usd, 2)
    b3_b4_saved_cap = round(PLAN_B_STAGES["B3"].cap_hf_usd + PLAN_B_STAGES["B4"].cap_hf_usd, 2)

    return {
        "checks": checks,
        "advance_to_b3_b4_eligible": advance_b3_b4,
        "b2_preserved_regardless": True,
        "remaining_free_hf_dev_usd": remaining_free_hf,
        "recommended_action": (
            "B1 PASSED: Freeze per-model policies (SHA-256), obtain owner authorization, reveal Final-300 seed, "
            "and execute B2 -> B3 -> conditional B4."
            if advance_b3_b4
            else (
                f"B1 FAILED ADAPTIVE GATE: HALT B3/B4 immediately (saves ${b3_b4_saved_exp:.2f} exp / "
                f"${b3_b4_saved_cap:.2f} cap) and STILL execute Stage B2 standalone generalization! "
                f"Minimum personal HF top-up for B2 only: ${min_personal_for_b2_only:.2f} "
                f"(instead of $18.00)."
            )
        ),
        "minimum_personal_funding_if_b2_only_usd": min_personal_for_b2_only,
        "full_plan_b_personal_topup_cap_usd": FUNDING_POOLS["conditional_personal_hf_topup_max_usd"],
        "diagnostics": {
            "n_reasoning_cal": n_reasoning_cal,
            "core_net_rescued_items": core_net_rescued_items,
            "core_regressed_items": core_regressed_items,
            "verified_net_rescued_over_core": verified_net_rescued_over_core,
            "controller_minus_matched_random_items": controller_minus_matched_random_items,
            "verifier_coverage_rate": verifier_coverage_rate,
            "verifier_exec_success_rate": verifier_exec_success_rate,
        },
        "b3_b4_hard_prerequisites": [
            "Live B1 validation passed",
            "Per-model controller policies SHA-256 frozen before Final-300 access",
            "Explicit owner authorization & budget reconciliation",
            "Final-300 owner-isolated seed revealed ONLY after policy freeze (zero tuning on final outcomes)",
        ],
    }


def evaluate_b1r_screening_gate(
    *,
    n_cal_items: int,
    n_reasoning_cal: int,
    balanced_core_vs_verified_c0_identical: int,
    balanced_verified_calls: int,
    balanced_verified_coverage_rate: float,
    verifier_exec_success_rate: float,
    sandbox_security_violations: int,
    core_net_rescued_items: int,
    verified_net_rescued_over_core: int,
    verified_net_rescued_vs_standalone: int,
    balanced_verified_minus_matched_random_items: int,
    critique_truncation_rate: float,
    self_critique_enabled_in_frozen_policy: bool,
    b1r_actual_hf_usd: float,
    b1r_cap_hf_usd: float = 1.50,
    partial_only_early_stops: int = 0,
    use_two_stage_p3072_retired: bool = True,
) -> dict[str, Any]:
    """Evaluate B1-R as a tightened engineering/policy-screening pilot (NOT definitive statistical validation).

    Preserves independent Final-300 evaluation as the primary confirmation and retains the failed
    original B1 gate and previous policy SHA-256s verbatim.
    """
    if n_cal_items < 24 or n_cal_items > 36:
        raise ValueError(f"B1-R scope must stay in 24-36 items, got {n_cal_items}")

    checks = {
        "within_tightened_150_hf_cap": float(b1r_actual_hf_usd) <= float(b1r_cap_hf_usd) + 1e-6,
        "p3072_retired_from_primary_balanced": bool(use_two_stage_p3072_retired),
        "zero_partial_only_early_stops": int(partial_only_early_stops) == 0,
        "identical_pool_c0_parity_verified": balanced_core_vs_verified_c0_identical == n_reasoning_cal,
        "zero_sandbox_security_violations": sandbox_security_violations == 0,
        "verifier_exec_health_ok": verifier_exec_success_rate >= 0.90 if balanced_verified_calls > 0 else False,
        "balanced_verified_nonzero_active_coverage": (balanced_verified_calls > 0) and (balanced_verified_coverage_rate >= 0.30),
        "critique_screened_or_disabled": (not self_critique_enabled_in_frozen_policy) or (critique_truncation_rate <= 0.25),
        "directional_positive_recovery_signal": (verified_net_rescued_vs_standalone >= 2) and (
            (core_net_rescued_items >= 1) or (verified_net_rescued_over_core >= 1)
        ),
        "no_severe_regression_vs_matched_random": balanced_verified_minus_matched_random_items >= -1,
    }
    screening_passed = all(checks.values())
    return {
        "schema": "edgethink.b1r_screening_gate.v1",
        "role": "engineering_policy_screening_pilot_not_definitive_statistical_validation",
        "primary_confirmation": "independent_untouched_final_300",
        "n_cal_items": n_cal_items,
        "n_reasoning_cal": n_reasoning_cal,
        "b1r_cap_hf_usd": round(float(b1r_cap_hf_usd), 2),
        "b1r_actual_hf_usd": round(float(b1r_actual_hf_usd), 4),
        "checks": checks,
        "screening_passed_for_final300_confirmation": screening_passed,
        "b2_preserved_regardless": True,
        "personal_funds_auto_spend_allowed": False,
        "recommended_action": (
            "B1-R SCREENING PASSED: Lock v2 B1-R frozen policy SHA-256s (distinct from original B1 hashes), "
            "complete B0 + conditional HF budget reconciliation & owner authorization, then confirm on untouched Final-300 (B2 -> B3 -> conditional B4)."
            if screening_passed
            else (
                "B1-R SCREENING FAILED: Do NOT advance to B3/B4; retain standalone H3-QAT-4 flagship and "
                "execute Stage B2 standalone Final-300 generalization only under explicit owner authorization."
            )
        ),
        "preserved_original_b1_record": ORIGINAL_B1_PRESERVED_RECORD,
    }


def evaluate_conditional_final_val_release(
    *,
    sealed_4arm_eval_verified: bool = True,
    b0_anonymous_repro_passed: bool = False,
    all_mandatory_validation_obligations_cleared: bool = False,
    actual_hf_billing_reconciled_by_owner: bool = False,
    owner_explicit_release_authorized: bool = False,
    sealed_settled_hf_usd: float = FUNDING_POOLS["sealed_4arm_settled_hf_usd"],
    free_hf_dev_post_b1_usd: float = FUNDING_POOLS["free_hf_dev_remaining_post_b1_usd"],
    b0_hf_usd: float = PLAN_B_STAGES["B0"].cap_hf_usd,
    reconciled_actual_hf_dashboard_balance_usd: Optional[float] = None,
) -> dict[str, Any]:
    """Fail-closed conditional release gate for the unused $12.43 HF internal final-validation allocation.

    Never releases funds automatically and never authorizes automatic personal spending.
    """
    unused_final_val = round(max(0.0, FUNDING_POOLS["restricted_hf_final_val_reserve_usd"] - float(sealed_settled_hf_usd)), 2)
    post_b0_free_dev = round(max(0.0, float(free_hf_dev_post_b1_usd) - float(b0_hf_usd)), 2)

    prerequisites = {
        "sealed_4arm_eval_verified": bool(sealed_4arm_eval_verified),
        "b0_anonymous_repro_passed": bool(b0_anonymous_repro_passed),
        "all_mandatory_validation_obligations_cleared": bool(all_mandatory_validation_obligations_cleared),
        "actual_hf_billing_reconciled_by_owner": bool(actual_hf_billing_reconciled_by_owner),
        "owner_explicit_release_authorized": bool(owner_explicit_release_authorized),
    }
    release_approved = all(prerequisites.values())
    released_amount = unused_final_val if release_approved else 0.0
    available_non_personal_hf = round(post_b0_free_dev + released_amount, 2)

    b1r_cap = PLAN_B_REPAIR_STAGES["B1R"].cap_hf_usd
    b2_cap = PLAN_B_STAGES["B2"].cap_hf_usd
    b3_cap = PLAN_B_STAGES["B3"].cap_hf_usd
    b4_cap = PLAN_B_STAGES["B4"].cap_hf_usd
    rev_b3 = recost_revised_b3_without_p3072()["revised_totals"]
    rev_b3_cap = float(rev_b3["cap_hf_usd"])
    rev_b3_exp = float(rev_b3["expected_hf_usd"])
    b1r_to_b3_cap = round(b1r_cap + b2_cap + b3_cap, 2)
    b1r_to_b3_exp = round(
        PLAN_B_REPAIR_STAGES["B1R"].expected_hf_usd
        + PLAN_B_STAGES["B2"].expected_hf_usd
        + PLAN_B_STAGES["B3"].expected_hf_usd,
        2,
    )
    b1r_to_rev_b3_cap = round(b1r_cap + b2_cap + rev_b3_cap, 2)
    b1r_to_rev_b3_exp = round(
        PLAN_B_REPAIR_STAGES["B1R"].expected_hf_usd
        + PLAN_B_STAGES["B2"].expected_hf_usd
        + rev_b3_exp,
        2,
    )
    b1r_to_b4_cap = round(b1r_to_b3_cap + b4_cap, 2)
    b1r_to_b4_exp = round(b1r_to_b3_exp + PLAN_B_STAGES["B4"].expected_hf_usd, 2)
    b1r_to_b4_rev_cap = round(b1r_to_rev_b3_cap + b4_cap, 2)
    b1r_to_b4_rev_exp = round(b1r_to_rev_b3_exp + PLAN_B_STAGES["B4"].expected_hf_usd, 2)
    non_personal_if_released = round(post_b0_free_dev + unused_final_val, 2)

    return {
        "schema": "edgethink.conditional_hf_budget_release.v1",
        "allocation_classification": "internal_budget_allocation_not_external_lock",
        "unused_hf_final_val_usd": unused_final_val,
        "free_hf_dev_post_b1_usd": round(float(free_hf_dev_post_b1_usd), 2),
        "b0_reserved_or_actual_hf_usd": round(float(b0_hf_usd), 2),
        "post_b0_free_hf_dev_usd": post_b0_free_dev,
        "prerequisites": prerequisites,
        "release_approved": release_approved,
        "status": "RELEASED_BY_OWNER" if release_approved else "HELD_PENDING_PREREQUISITES",
        "released_hf_usd": released_amount,
        "available_non_personal_hf_post_b0_usd": available_non_personal_hf,
        "reconciled_actual_hf_dashboard_balance_usd": reconciled_actual_hf_dashboard_balance_usd,
        "personal_funds_auto_spend_allowed": False,
        "personal_funds_authorized_usd": 0.0,
        "protected_hf_reserve_usd": FUNDING_POOLS["restricted_hf_protected_reserve_usd"],
        "protected_modal_reserve_usd": FUNDING_POOLS["restricted_modal_protected_reserve_usd"],
        "downstream_coverage_if_released": {
            "non_personal_hf_if_released_usd": non_personal_if_released,
            "b1r_cap_usd": b1r_cap,
            "b1r_plus_b2_cap_usd": round(b1r_cap + b2_cap, 2),
            "b1r_to_b3_cap_usd": b1r_to_b3_cap,
            "b1r_to_b3_expected_usd": b1r_to_b3_exp,
            "b1r_to_b3_fits_without_personal_funds_if_released": non_personal_if_released >= b1r_to_b3_cap,
            "revised_b3_without_p3072_expected_usd": rev_b3_exp,
            "revised_b3_without_p3072_cap_usd": rev_b3_cap,
            "b1r_to_revised_b3_cap_usd": b1r_to_rev_b3_cap,
            "b1r_to_revised_b3_expected_usd": b1r_to_rev_b3_exp,
            "b1r_to_revised_b3_headroom_if_released_usd": round(non_personal_if_released - b1r_to_rev_b3_cap, 2),
            "b1r_to_b4_cap_usd": b1r_to_b4_cap,
            "b1r_to_b4_expected_usd": b1r_to_b4_exp,
            "b1r_to_b4_with_revised_b3_cap_usd": b1r_to_b4_rev_cap,
            "b1r_to_b4_with_revised_b3_expected_usd": b1r_to_b4_rev_exp,
            "b1r_to_b4_expected_fits_without_personal_funds_if_released": non_personal_if_released >= b1r_to_b4_rev_exp,
        },
        "blocking_prerequisites": [k for k, v in prerequisites.items() if not v],
    }


def build_plan_b_hf_bundle(
    stage_id: str,
    *,
    model_id: Optional[str] = None,
    remote_prefix: str = "plan_b_20261210",
) -> bundles.Bundle:
    """Build exact ``hf_jobs_bundle.Bundle`` for a Plan B stage (including B1R or isolated B3 model job)."""
    all_stages = {**PLAN_B_STAGES, **PLAN_B_REPAIR_STAGES}
    st = all_stages[stage_id]
    secrets: tuple[str, ...] = () if stage_id == "B0" else ("HF_TOKEN", "BASETEN_API_KEY")
    if stage_id == "B3" and model_id is not None:
        if model_id not in B3_PER_MODEL_SPECS:
            raise ValueError(f"unknown B3 model_id {model_id!r}; expected one of {sorted(B3_PER_MODEL_SPECS)}")
        spec = B3_PER_MODEL_SPECS[model_id]
        shell = (
            "python3 -u scripts/edgethink/plan_b_campaign.py run "
            f"--stage B3 --model {model_id} --blind-items /tmp/bundle_io/final300_inference_blind.jsonl "
            f"--policy-json /tmp/bundle_io/frozen_policy_{model_id}.json "
            f"--reused-records /outputs/{remote_prefix}/b2/b2_records_{model_id}.jsonl "
            f"--concurrency 16 --use-baseten-sandbox --seed 0 --out-dir /tmp/edgethink_b3_{model_id} "
            f"&& cp -r /tmp/edgethink_b3_{model_id}/. /outputs/{remote_prefix}/b3/{model_id}/"
        )
        return bundles.Bundle(
            name=f"edgethink_b3_{model_id}",
            flavor="rtx-pro-6000",
            image=SERVING_IMAGE,
            timeout_minutes=int(spec["timeout_minutes"]),
            remote=f"{remote_prefix}/b3/{model_id}",
            shell=shell,
            cap_dollars=float(spec["cap_hf_usd"]),
            env={},
            staged_bytes=0,
            secrets=secrets,
        )
    return bundles.Bundle(
        name=f"edgethink_{stage_id.lower()}",
        flavor="rtx-pro-6000",
        image=SERVING_IMAGE,
        timeout_minutes=st.timeout_minutes,
        remote=f"{remote_prefix}/{stage_id.lower()}",
        shell=st.command_template,
        cap_dollars=st.cap_hf_usd,
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
        staged_bytes=0,
        secrets=secrets,
    )


def build_b0_anonymous_hf_command(
    *,
    public_repo_url: str = "https://github.com/johannn05/halo.git",
    public_commit_sha: str = "<PUBLIC_SUBMISSION_COMMIT_SHA>",
    public_model_rev: str = "<PUBLIC_MODEL_REV_SHA>",
    public_dataset_rev: str = "<PUBLIC_DATASET_REV_SHA>",
    eval_dataset_file: str = "eval/style_controlled_math_60.jsonl",
    submit: bool = False,
) -> list[str]:
    """Build exact zero-bucket, zero-secret anonymous ``hf jobs run`` command for Stage B0."""
    inner = (
        "rm -rf /tmp/edgethink_clean /tmp/edgethink_b0_repro /tmp/edgethink_empty_hf "
        "&& mkdir -p /tmp/edgethink_empty_hf "
        f"&& git clone --branch work {public_repo_url} /tmp/edgethink_clean "
        f"&& cd /tmp/edgethink_clean && git checkout {public_commit_sha} "
        "&& env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_HUB_TOKEN -u BASETEN_API_KEY "
        "HF_HOME=/tmp/edgethink_empty_hf "
        "python3 -u scripts/edgethink/reproduce_eval.py "
        "--base-model google/gemma-4-E4B-it "
        "--base-revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c "
        "--trained-model johannn05/edgethink-gemma4-e4b-h3-qat-4 "
        f"--trained-revision {public_model_rev} "
        "--eval-dataset johannn05/edgethink-gemma4-e4b-datasets "
        f"--eval-dataset-file {eval_dataset_file} "
        f"--eval-dataset-revision {public_dataset_rev} "
        "--max-num-batched-tokens 16384 --concurrency 16 --anonymous "
        "--seed 0 --out-dir /tmp/edgethink_b0_repro --report_to=none "
        "&& git status --short"
    )
    st = PLAN_B_STAGES["B0"]
    return [
        "hf", "jobs", "run", "--detach" if submit else "--dry-run",
        "--name", "edgethink_b0_anonymous_repro",
        "--flavor", "rtx-pro-6000",
        "--timeout", f"{st.timeout_minutes}m",
        "-e", "HF_HOME=/tmp/edgethink_empty_hf",
        SERVING_IMAGE,
        "--",
        "bash", "-lc", inner,
    ]


def build_b3_per_model_bundles(*, remote_prefix: str = "plan_b_20261210") -> dict[str, bundles.Bundle]:
    """Return the 3 legacy isolated per-model HF bundles for Stage B3 (sum <= $8.10 cap)."""
    return {m: build_plan_b_hf_bundle("B3", model_id=m, remote_prefix=remote_prefix) for m in B3_PER_MODEL_SPECS}


def build_b3_revised_per_model_bundles(*, remote_prefix: str = "plan_b_20261210") -> dict[str, bundles.Bundle]:
    """Return the 3 revised no-P3072 shared-pool isolated per-model HF bundles for Stage B3 (cumulative <= $5.50 HF, <= $0.25 Sandbox)."""
    verify_b3_revised_cumulative_caps(B3_REVISED_PER_MODEL_SPECS)
    out: dict[str, bundles.Bundle] = {}
    for model_id, spec in B3_REVISED_PER_MODEL_SPECS.items():
        sbx_cap = float(spec["sandbox_cap_usd"])
        shell = (
            "python3 -u scripts/edgethink/plan_b_campaign.py run "
            f"--stage B3 --model {model_id} --blind-items /tmp/bundle_io/final300_inference_blind.jsonl "
            f"--policy-json /tmp/bundle_io/frozen_policy_b1r_{model_id}.json "
            f"--reused-records /outputs/{remote_prefix}/b2/b2_records_{model_id}.jsonl "
            f"--concurrency 32 --use-baseten-sandbox --sandbox-max-cost-usd {sbx_cap:.2f} --seed 0 "
            f"--out-dir /tmp/edgethink_b3_{model_id} --publish-dir /outputs/{remote_prefix}/b3/{model_id}"
        )
        out[model_id] = bundles.Bundle(
            name=f"edgethink_b3_rev_{model_id}",
            flavor="rtx-pro-6000",
            image=SERVING_IMAGE,
            timeout_minutes=int(spec["timeout_minutes"]),
            remote=f"{remote_prefix}/b3/{model_id}",
            shell=shell,
            cap_dollars=float(spec["cap_hf_usd"]),
            env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
            staged_bytes=0,
            secrets=("HF_TOKEN", "BASETEN_API_KEY"),
        )
    return out


def dry_run_plan_b(
    stages: Sequence[str] = ("B0", "B1", "B1b", "B2", "B3", "B4"),
    *,
    bucket: str = "johannn05/edgethink-runs",
) -> dict[str, Any]:
    """Dry-run Plan B budget, B0+B1 free-credit compliance, and exact HF launch bundles ($0.00)."""
    import shlex  # noqa: PLC0415

    b0_cap = PLAN_B_STAGES["B0"].cap_hf_usd
    b1_cap = PLAN_B_STAGES["B1"].cap_hf_usd
    b0_b1_cap = round(b0_cap + b1_cap, 2)
    free_hf = FUNDING_POOLS["free_hf_dev_usd"]
    if b0_b1_cap > free_hf:
        raise ValueError(f"B0+B1 combined cap ${b0_b1_cap:.2f} exceeds existing free HF dev credits ${free_hf:.2f}")

    total_exp = round(sum(PLAN_B_STAGES[s].expected_hf_usd for s in PLAN_B_STAGES), 2)
    total_cap = round(sum(PLAN_B_STAGES[s].cap_hf_usd for s in PLAN_B_STAGES), 2)
    total_sbx = round(sum(PLAN_B_STAGES[s].baseten_sandbox_usd for s in PLAN_B_STAGES), 2)

    all_stages = {**PLAN_B_STAGES, **PLAN_B_REPAIR_STAGES}
    bundle_reports: dict[str, Any] = {}
    for sid in stages:
        st = all_stages[sid]
        b = build_plan_b_hf_bundle(sid)
        wc = round(bundles.worst_case_dollars(b), 2)
        if wc > st.cap_hf_usd + 0.02:
            raise ValueError(f"{sid}: bundle timeout {b.timeout_minutes}m worst-case ${wc} exceeds cap ${st.cap_hf_usd}")
        if sid == "B0":
            cmd_str = shlex.join(build_b0_anonymous_hf_command(submit=False))
            b_meta = {
                "zero_bucket_mounted": True,
                "zero_secrets_passed": True,
                "hf_jobs_dry_run_command": cmd_str,
            }
        else:
            b_meta = {
                "zero_bucket_mounted": False,
                "zero_secrets_passed": len(b.secrets) == 0,
                "hf_jobs_dry_run_command": shlex.join(bundles.job_command(b, bucket, submit=False)),
            }
        bundle_reports[sid] = {
            **dataclasses.asdict(st),
            "bundle_name": b.name,
            "flavor": b.flavor,
            "image": b.image,
            "secrets": list(b.secrets),
            "timeout_worst_case_usd": wc,
            "within_stage_cap": wc <= st.cap_hf_usd + 0.02,
            **b_meta,
        }
        if sid == "B3":
            sub_bundles = {}
            for mid, sb in build_b3_per_model_bundles().items():
                swc = round(bundles.worst_case_dollars(sb), 2)
                if swc > sb.cap_dollars + 0.02:
                    raise ValueError(f"B3/{mid}: worst-case ${swc} exceeds cap ${sb.cap_dollars}")
                sub_bundles[mid] = {
                    "bundle_name": sb.name,
                    "timeout_minutes": sb.timeout_minutes,
                    "cap_hf_usd": sb.cap_dollars,
                    "timeout_worst_case_usd": swc,
                    "shell": sb.shell,
                    "hf_jobs_dry_run_command": shlex.join(bundles.job_command(sb, bucket, submit=False)),
                }
            bundle_reports[sid]["per_model_isolated_bundles"] = sub_bundles
            rev_sub_bundles = {}
            for mid, rsb in build_b3_revised_per_model_bundles().items():
                rwc = round(bundles.worst_case_dollars(rsb), 2)
                if rwc > rsb.cap_dollars + 0.02:
                    raise ValueError(f"B3_rev/{mid}: worst-case ${rwc} exceeds cap ${rsb.cap_dollars}")
                rev_sub_bundles[mid] = {
                    "bundle_name": rsb.name,
                    "timeout_minutes": rsb.timeout_minutes,
                    "expected_hf_usd": B3_REVISED_PER_MODEL_SPECS[mid]["expected_hf_usd"],
                    "cap_hf_usd": rsb.cap_dollars,
                    "timeout_worst_case_usd": rwc,
                    "shell": rsb.shell,
                    "hf_jobs_dry_run_command": shlex.join(bundles.job_command(rsb, bucket, submit=False)),
                }
            bundle_reports[sid]["revised_no_p3072_per_model_bundles"] = rev_sub_bundles

    return {
        "schema": "edgethink.plan_b_dry_run.v1",
        "mode": "dry_run_zero_cost_zero_gpu_launched",
        "selected_plan": "Plan B",
        "funding_pools": FUNDING_POOLS,
        "b0_plus_b1_free_credit_check": {
            "b0_cap_usd": b0_cap,
            "b1_cap_usd": b1_cap,
            "combined_cap_usd": b0_b1_cap,
            "existing_free_hf_dev_usd": free_hf,
            "fits_existing_free_credits": b0_b1_cap <= free_hf,
            "free_headroom_after_b0_b1_cap_usd": round(free_hf - b0_b1_cap, 2),
        },
        "aggregate_plan_b_totals": {
            "expected_hf_usd": total_exp,
            "cap_hf_usd": total_cap,
            "estimated_baseten_sandbox_usd": total_sbx,
            "total_available_with_18_personal_usd": FUNDING_POOLS["total_plan_b_hf_available_usd"],
            "headroom_vs_aggregate_cap_usd": round(FUNDING_POOLS["total_plan_b_hf_available_usd"] - total_cap, 2),
        },
        "revised_b3_without_p3072": recost_revised_b3_without_p3072(),
        "conditional_final_val_release": evaluate_conditional_final_val_release(),
        "preserved_original_b1_record": ORIGINAL_B1_PRESERVED_RECORD,
        "stages": bundle_reports,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Plan B execution gates, budget checks, and dry-run HF launch bundles.")
    p.add_argument(
        "--stages",
        default="B0,B1,B1b,B2,B3,B4",
        help="Comma-separated Plan B stages to dry-run (e.g. B0,B1).",
    )
    p.add_argument("--dry-run", action="store_true", default=True)
    args = p.parse_args(argv)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    report = dry_run_plan_b(stages)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
