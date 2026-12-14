"""Genuine Live Conditional Deployment Confirmation Runner (Workstream E / S1).

Standalone module (touches ZERO frozen Final-300 files) measuring REAL end-to-end conditional
GPU wall-clock time, latency, throughput, peak VRAM, Sandbox overhead, GPU-seconds/correct,
and total USD/correct WITHOUT pre-generating unused candidates.

Protocol invariants:
- ZERO candidate pool pre-generation or ``reused_by_id`` sharing across arms: all 6 required arms
  (``live_standalone_k1``, ``live_fixed_k3``, ``live_balanced_core``, ``live_balanced_verified``,
  ``live_matched_random``, ``live_matched_random_verified``) run strictly online.
- ``live_matched_random_verified`` uses random escalation matching ``live_balanced_verified``'s
  empirical online K>=2 / K=3 rates with the IDENTICAL frozen deterministic 9-tool verifier
  (``_verify_candidates_with_dispatcher``) and IDENTICAL final-selection logic (``select_candidate``),
  separating intelligent routing from the verifier's own contribution.
- Cleanly separates actual batch GPU wall time (used for measured GPU USD), summed concurrent
  request service durations (NEVER multiplied by GPU hourly rates), unique generated tokens
  (ZERO retry double-counting), prefill tokens, Sandbox time/USD, cold startup, and warmup.
- Default CLI mode is ``--dry-run`` ($0.00 spent; zero GPU jobs launched).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import random
import shutil
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import constrained_memory_eval as cme  # noqa: E402
import edgethink_eval_suite as eval_suite  # noqa: E402
import edgethink_live_runner as runner  # noqa: E402
import plan_b_campaign as campaign  # noqa: E402
import reproduce_eval as repro  # noqa: E402
import sealed_eval_runner as sealed  # noqa: E402
import verified_solver as vs  # noqa: E402

LIVE_MODELS = ("h3_qat_4", "google_w4_qat", "stock_bf16")
LIVE_ARMS = (
    "live_standalone_k1",
    "live_fixed_k3",
    "live_balanced_core",
    "live_balanced_verified",
    "live_matched_random",
    "live_matched_random_verified",
)
ARM_TO_RUNNER_MODE = {
    "live_standalone_k1": "fast_standalone",
    "live_fixed_k3": "uniform_k3",
    "live_balanced_core": "balanced_core",
    "live_balanced_verified": "balanced_verified",
    "live_matched_random": "matched_random",
    "live_matched_random_verified": "__custom_random_verified__",
}
WORKLOAD_PROVENANCE_CHOICES = (
    "independent_prespecified",
    "operational_timing_replication_on_previously_scored_final300_roots",
    "operational_replication_of_final300",
)
RTX_PRO_6000_USD_PER_HOUR = 2.75


def _percentile(sorted_vals: Sequence[float], pct: float) -> Optional[float]:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(math.floor(pct * len(sorted_vals)))))
    return round(float(sorted_vals[idx]), 4)


def partition_into_blocks(items: Sequence[Mapping[str, Any]], n_blocks: int) -> list[list[dict[str, Any]]]:
    """Deterministically partition blind items into ``n_blocks`` interleaved blocks (preserving domain mix)."""
    k = max(1, int(n_blocks))
    blocks: list[list[dict[str, Any]]] = [[] for _ in range(k)]
    for i, it in enumerate(items):
        blocks[i % k].append(dict(it))
    return [b for b in blocks if b]


def _run_matched_random_verified_block(
    *,
    blind_items: Sequence[Mapping[str, Any]],
    backend: runner.CompletionBackend,
    policy: runner.ControllerPolicy,
    executor: Optional[vs.ToolExecutor],
    p_esc_k2: float,
    p_esc_k3_given_k2: float,
    max_tokens: int,
    base_seed: int,
    tokenizer: Optional[Any],
    concurrency: int,
) -> tuple[list[dict[str, Any]], float]:
    """True online random escalation with IDENTICAL deterministic 9-tool verifier & final selector."""
    safe_exec = runner._ThreadSafeToolExecutor(executor) if (executor is not None and concurrency > 1) else executor

    def _one(item: Mapping[str, Any]) -> dict[str, Any]:
        eval_suite.assert_inference_item_blind(item)
        dom = str(item["domain"])
        if dom not in ("math", "stem"):
            # IF/tool: identical prompt-visible structural check as balanced_verified
            return runner.run_item_mode(
                blind_item=item,
                mode="fast_core",
                backend=backend,
                policy=policy,
                executor=None,
                reused_pool=None,
                max_tokens=max_tokens,
                base_seed=base_seed,
                tokenizer=tokenizer,
            )

        t0 = time.monotonic()
        prompt = runner._render_base_prompt(item, tokenizer=tokenizer)
        rng = random.Random(f"s1_matched_random_verified:{base_seed}:{item['id']}")
        target_k = 1
        if rng.random() < p_esc_k2:
            target_k = 2
            if rng.random() < p_esc_k3_given_k2:
                target_k = 3

        cands: list[runner.CandidateTrace] = []
        for idx in range(target_k):
            sd = int(base_seed) + idx * 1009
            rep = backend.complete(prompt, max_tokens=max_tokens, seed=sd, logprobs=1)
            key, vfmt = runner.extract_candidate_key(rep.text, dom)
            cands.append(
                runner.CandidateTrace(
                    attempt_idx=idx,
                    seed=sd,
                    text=rep.text,
                    completion_tokens=rep.completion_tokens,
                    prompt_tokens_initial=rep.prompt_tokens,
                    prompt_tokens_continuation=0,
                    finish_reason=rep.finish_reason,
                    truncated=rep.finish_reason == "length",
                    aborted_early=False,
                    discarded_tokens=0,
                    two_stage_continued=False,
                    mean_logprob=rep.mean_logprob,
                    wall_seconds=rep.wall_seconds,
                    gpu_seconds=rep.gpu_seconds,
                    extracted_key=key,
                    valid_format=vfmt,
                )
            )

        ver_meta: dict[str, Any] = {
            "verifier_calls": 0,
            "verifier_exec_ok": 0,
            "verifier_confirmed": 0,
            "verifier_confirmed_final": 0,
            "verifier_confirmed_partial": 0,
            "verifier_falsified": 0,
            "verifier_covered": False,
            "verifier_overhead_seconds": 0.0,
            "sandbox_cpu_seconds": 0.0,
            "tool_counts": {},
        }
        if safe_exec is not None:
            ver_meta = runner._verify_candidates_with_dispatcher(
                blind_item=item,
                candidates=cands,
                executor=safe_exec,
            )

        chosen, sel_meta = runner.select_candidate(cands, domain=dom, strategy=policy.selector)
        wall_s = round(time.monotonic() - t0, 4)
        uniq_gen = sum(c.completion_tokens for c in cands)
        uniq_pre = sum(c.prompt_tokens_initial + c.prompt_tokens_continuation for c in cands)
        return {
            "id": str(item["id"]),
            "domain": dom,
            "family": str(item["family"]),
            "root_id": str(item["root_id"]),
            "is_robustness_variant": bool(item.get("is_robustness_variant", False)),
            "mode": "matched_random_verified",
            "chosen_text": chosen.text,
            "chosen_key": chosen.extracted_key,
            "chosen_attempt_idx": chosen.attempt_idx,
            "num_candidates_generated": len(cands),
            "early_abort_triggered": False,
            "two_stage_continued": False,
            "structural_retry_triggered": False,
            "verifier_retry_triggered": False,
            "self_critique_triggered": False,
            "selection_meta": sel_meta,
            "verifier_meta": ver_meta,
            "tokens": {
                "generated_kept": uniq_gen,
                "discarded_aborted": 0,
                "prefill_initial": uniq_pre,
                "prefill_continuation": 0,
                "retry_tokens": 0,
                "self_critique_tokens": 0,
                "total_generated_billed": uniq_gen,
            },
            "gpu_seconds": round(sum(c.gpu_seconds for c in cands), 4),
            "wall_seconds": wall_s,
            "sandbox_cpu_seconds": float(ver_meta["sandbox_cpu_seconds"]),
            "candidates": [dataclasses.asdict(c) for c in cands],
        }

    t_b0 = time.monotonic()
    out: list[dict[str, Any]] = []
    if concurrency <= 1 or len(blind_items) <= 1:
        for it in blind_items:
            out.append(_one(it))
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_one, it) for it in blind_items]
            for f in as_completed(futs):
                out.append(f.result())
    id_ord = {str(it["id"]): i for i, it in enumerate(blind_items)}
    out.sort(key=lambda r: id_ord[str(r["id"])])
    return out, round(time.monotonic() - t_b0, 4)


def run_live_conditional_suite(
    *,
    arm_id: str,
    blind_items: Sequence[Mapping[str, Any]],
    policy: runner.ControllerPolicy,
    backend: runner.CompletionBackend,
    executor: Optional[vs.ToolExecutor],
    out_dir: Path,
    arms: Sequence[str] = LIVE_ARMS,
    n_blocks: int = 3,
    warmup_items: int = 8,
    concurrency: int = 32,
    max_tokens: int = runner.DEFAULT_MAX_TOKENS,
    seed: int = 0,
    tokenizer: Optional[Any] = None,
    workload_provenance: str = "operational_timing_replication_on_previously_scored_final300_roots",
    gpu_memory_utilization: float = 0.85,
    override_emp_bv_k2_rate: Optional[float] = None,
    override_emp_bv_k3_given_k2_rate: Optional[float] = None,
) -> dict[str, Any]:
    """Execute genuine online conditional serving across disjoint item partitions with ZERO pre-generated unused candidates."""
    for it in blind_items:
        eval_suite.assert_inference_item_blind(it)
    if policy.use_two_stage_p3072 is not False:
        raise ValueError("Frozen B1-R v2 policy must have use_two_stage_p3072=False for live conditional confirmation")

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Identical untimed warmup block on the running vLLM server
    t_w0 = time.monotonic()
    warm_slice = list(blind_items[: max(0, min(int(warmup_items), len(blind_items)))])
    if warm_slice:
        runner.run_batch_mode(
            blind_items=warm_slice,
            mode="fast_standalone",
            backend=backend,
            policy=policy,
            executor=None,
            reused_by_id=None,
            max_tokens=min(256, max_tokens),
            base_seed=seed + 99991,
            tokenizer=tokenizer,
            concurrency=min(concurrency, len(warm_slice)),
            out_jsonl=None,
        )
    warmup_wall_s = round(time.monotonic() - t_w0, 3)

    blocks = partition_into_blocks(blind_items, n_blocks=n_blocks)
    emp_bc_esc_rate = 0.25
    emp_bv_k2_rate = float(override_emp_bv_k2_rate) if override_emp_bv_k2_rate is not None else 0.20
    emp_bv_k3_given_k2 = float(override_emp_bv_k3_given_k2_rate) if override_emp_bv_k3_given_k2_rate is not None else 0.50
    arm_reports: dict[str, Any] = {}
    records_by_arm: dict[str, list[dict[str, Any]]] = {}

    for live_arm in arms:
        runner_mode = ARM_TO_RUNNER_MODE[live_arm]
        use_exec = executor if live_arm in ("live_balanced_verified", "live_matched_random_verified") else None
        all_arm_records: list[dict[str, Any]] = []
        block_metrics: list[dict[str, Any]] = []
        sbx_calls_before = getattr(use_exec, "calls_executed", 0) if use_exec is not None else 0
        sbx_budget_exc_before = getattr(use_exec, "budget_exceeded_count", 0) if use_exec is not None else 0
        sbx_sessions_before = getattr(use_exec, "sessions_created", 0) if use_exec is not None else 0
        sbx_wall_before = use_exec.current_sandbox_wall_seconds() if (use_exec is not None and hasattr(use_exec, "current_sandbox_wall_seconds")) else 0.0
        sbx_usd_before = use_exec.estimated_cost_usd() if (use_exec is not None and hasattr(use_exec, "estimated_cost_usd")) else 0.0

        for b_idx, b_items in enumerate(blocks):
            t_b0 = time.monotonic()
            if live_arm == "live_matched_random_verified":
                recs, dt_s = _run_matched_random_verified_block(
                    blind_items=b_items,
                    backend=backend,
                    policy=policy,
                    executor=use_exec,
                    p_esc_k2=emp_bv_k2_rate,
                    p_esc_k3_given_k2=emp_bv_k3_given_k2,
                    max_tokens=max_tokens,
                    base_seed=seed,
                    tokenizer=tokenizer,
                    concurrency=concurrency,
                )
            else:
                recs, dt_s = runner.run_batch_mode(
                    blind_items=b_items,
                    mode=runner_mode,
                    backend=backend,
                    policy=policy,
                    executor=use_exec,
                    reused_by_id=None,  # HARD INVARIANT: ZERO pre-generated unused candidates!
                    max_tokens=max_tokens,
                    base_seed=seed,
                    random_abort_rate=0.0,
                    random_escalate_rate=emp_bc_esc_rate if live_arm == "live_matched_random" else None,
                    tokenizer=tokenizer,
                    concurrency=concurrency,
                    out_jsonl=None,
                )
            actual_batch_wall = round(time.monotonic() - t_b0, 3)
            all_arm_records.extend(recs)

            item_lats = sorted(float(r.get("wall_seconds") or 0.0) for r in recs)
            # EXACT unique candidate tokens (ZERO retry double-counting!)
            uniq_gen_toks = sum(sum(int(c.get("completion_tokens") or 0) for c in (r.get("candidates") or [])) for r in recs)
            uniq_pre_toks = sum(
                sum(int(c.get("prompt_tokens_initial") or 0) + int(c.get("prompt_tokens_continuation") or 0) for c in (r.get("candidates") or []))
                for r in recs
            )
            summed_req_s = round(
                sum(sum(float(c.get("wall_seconds") or 0.0) for c in (r.get("candidates") or [])) for r in recs), 3
            )
            cands_gen = sum(len(r.get("candidates") or []) for r in recs)
            ver_calls = sum(int((r.get("verifier_meta") or {}).get("verifier_calls") or 0) for r in recs)
            ver_wall = sum(float((r.get("verifier_meta") or {}).get("verifier_overhead_seconds") or 0.0) for r in recs)
            block_metrics.append(
                {
                    "block_index": b_idx,
                    "n_items": len(recs),
                    "actual_batch_wall_seconds": actual_batch_wall,
                    "summed_request_service_seconds_not_gpu_alloc": summed_req_s,
                    "total_candidates_generated": cands_gen,
                    "mean_candidates_per_item": round(cands_gen / max(1, len(recs)), 3),
                    "unique_generated_tokens": uniq_gen_toks,
                    "unique_prefill_tokens": uniq_pre_toks,
                    "effective_gen_tok_per_s": round(uniq_gen_toks / max(0.001, actual_batch_wall), 1),
                    "latency_p50_s": _percentile(item_lats, 0.50),
                    "latency_p90_s": _percentile(item_lats, 0.90),
                    "latency_p95_s": _percentile(item_lats, 0.95),
                    "verifier_calls": ver_calls,
                    "verifier_wall_seconds": round(ver_wall, 3),
                }
            )

        arm_jsonl = out_dir / f"live_records_{arm_id}_{live_arm}.jsonl"
        arm_jsonl.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in all_arm_records) + "\n",
            encoding="utf-8",
        )
        records_by_arm[live_arm] = all_arm_records

        # Measure empirical online escalation rates for matched-random controls (strictly blind!)
        if live_arm == "live_balanced_core":
            _, emp_bc_esc_rate = campaign._empirical_balanced_rates(all_arm_records, use_two_stage=False)
        elif live_arm == "live_balanced_verified":
            reas = [r for r in all_arm_records if r.get("domain") in ("math", "stem")]
            if reas:
                n_k2 = sum(1 for r in reas if len(r.get("candidates") or []) >= 2)
                n_k3 = sum(1 for r in reas if len(r.get("candidates") or []) >= 3)
                emp_bv_k2_rate = round(n_k2 / len(reas), 4)
                emp_bv_k3_given_k2 = round(n_k3 / max(1, n_k2), 4)

        total_batch_wall = round(sum(b["actual_batch_wall_seconds"] for b in block_metrics), 3)
        total_summed_req_s = round(sum(b["summed_request_service_seconds_not_gpu_alloc"] for b in block_metrics), 3)
        total_uniq_gen = sum(b["unique_generated_tokens"] for b in block_metrics)
        total_uniq_pre = sum(b["unique_prefill_tokens"] for b in block_metrics)
        total_cands = sum(b["total_candidates_generated"] for b in block_metrics)
        all_lats = sorted(float(r.get("wall_seconds") or 0.0) for r in all_arm_records)
        block_walls = [b["actual_batch_wall_seconds"] for b in block_metrics]

        sbx_calls_delta = (getattr(use_exec, "calls_executed", 0) - sbx_calls_before) if use_exec is not None else 0
        sbx_budget_exc_delta = (
            (getattr(use_exec, "budget_exceeded_count", 0) - sbx_budget_exc_before) if use_exec is not None else 0
        )
        sbx_sessions_delta = (
            (getattr(use_exec, "sessions_created", 0) - sbx_sessions_before) if use_exec is not None else 0
        )
        # S1-R fix: immediately tear down remote Baseten Sandbox session when a verified arm completes so zero idle
        # session wall-time accrues during subsequent unverified arms (BasetenBoundedToolExecutor lazily reopens on
        # next call, whereas LocalBoundedToolExecutor.close() permanently shuts down its local ThreadPoolExecutor).
        if use_exec is not None and (
            isinstance(use_exec, vs.BasetenBoundedToolExecutor) or hasattr(use_exec, "_session")
        ) and hasattr(use_exec, "close"):
            use_exec.close()
        sbx_wall_delta = (
            (use_exec.current_sandbox_wall_seconds() - sbx_wall_before)
            if (use_exec is not None and hasattr(use_exec, "current_sandbox_wall_seconds"))
            else 0.0
        )
        sbx_usd_delta = (
            (use_exec.estimated_cost_usd() - sbx_usd_before)
            if (use_exec is not None and hasattr(use_exec, "estimated_cost_usd"))
            else 0.0
        )
        # ACTUAL measured GPU USD uses actual_batch_wall_seconds (NEVER summed concurrent request durations!)
        gpu_usd_actual_batch_wall = round(total_batch_wall * RTX_PRO_6000_USD_PER_HOUR / 3600.0, 5)
        ver_error_cands = sum(
            1
            for r in all_arm_records
            for c in (r.get("candidates") or [])
            if c.get("verifier_status") == "error"
        )

        arm_reports[live_arm] = {
            "live_arm": live_arm,
            "runner_mode": runner_mode,
            "n_disjoint_partitions": len(blocks),
            "block_variability_definition": "three_disjoint_item_partitions_not_identical_workload_repeats",
            "sandbox_teardown_between_arms": True,
            "zero_pregenerated_unused_candidates": True,
            "n_items": len(all_arm_records),
            "n_blocks": len(block_metrics),
            "actual_batch_wall_seconds": total_batch_wall,
            "summed_request_service_seconds_not_gpu_alloc": total_summed_req_s,
            "effective_concurrency_ratio": round(total_summed_req_s / max(0.001, total_batch_wall), 2),
            "block_wall_mean_s": round(statistics.mean(block_walls), 3),
            "block_wall_sd_s": round(statistics.stdev(block_walls), 3) if len(block_walls) >= 2 else 0.0,
            "total_candidates_generated": total_cands,
            "mean_candidates_per_item": round(total_cands / max(1, len(all_arm_records)), 3),
            "unique_generated_tokens": total_uniq_gen,
            "unique_prefill_tokens": total_uniq_pre,
            "effective_gen_tok_per_s": round(total_uniq_gen / max(0.001, total_batch_wall), 1),
            "latency_p50_s": _percentile(all_lats, 0.50),
            "latency_p90_s": _percentile(all_lats, 0.90),
            "latency_p95_s": _percentile(all_lats, 0.95),
            "measured_gpu_usd_from_actual_batch_wall": gpu_usd_actual_batch_wall,
            "sandbox_calls": sbx_calls_delta,
            "sandbox_sessions_opened": sbx_sessions_delta,
            "sandbox_budget_exceeded_count": sbx_budget_exc_delta,
            "verifier_error_candidates": ver_error_cands,
            "sandbox_wall_seconds": round(sbx_wall_delta, 3),
            "sandbox_estimated_usd": round(sbx_usd_delta, 5),
            "total_measured_usd": round(gpu_usd_actual_batch_wall + sbx_usd_delta, 5),
            "records_sha256": hashlib.sha256(arm_jsonl.read_bytes()).hexdigest(),
            "blocks": block_metrics,
        }

    c0_identity_audit: dict[str, Any] = {}
    if "live_balanced_verified" in records_by_arm:
        bv_by_id = {str(r["id"]): r for r in records_by_arm["live_balanced_verified"]}
        for other_arm, other_recs in records_by_arm.items():
            if other_arm == "live_balanced_verified":
                continue
            other_by_id = {str(r["id"]): r for r in other_recs}
            common_ids = [iid for iid in bv_by_id if iid in other_by_id]
            exact_text = sum(
                1
                for iid in common_ids
                if bv_by_id[iid]["candidates"][0]["text"] == other_by_id[iid]["candidates"][0]["text"]
            )
            exact_key = sum(
                1
                for iid in common_ids
                if bv_by_id[iid]["candidates"][0].get("extracted_key")
                == other_by_id[iid]["candidates"][0].get("extracted_key")
            )
            same_seed = sum(
                1
                for iid in common_ids
                if bv_by_id[iid]["candidates"][0].get("seed") == other_by_id[iid]["candidates"][0].get("seed")
            )
            c0_identity_audit[f"live_balanced_verified_vs_{other_arm}"] = {
                "n_items": len(common_ids),
                "same_c0_seed": same_seed,
                "exact_c0_text_match": exact_text,
                "exact_c0_text_match_rate": round(exact_text / max(1, len(common_ids)), 4),
                "exact_c0_key_match": exact_key,
                "exact_c0_key_match_rate": round(exact_key / max(1, len(common_ids)), 4),
            }

    summary = {
        "schema": "edgethink.live_conditional_deployment.v2",
        "measurement_mode": backend.backend_kind,
        "workload_provenance": workload_provenance,
        "arm_id": arm_id,
        "policy_sha256": policy.policy_sha256(),
        "gpu_memory_utilization": gpu_memory_utilization,
        "memory_mode": "allocator_proxy_12gib_on_rtx_pro_6000" if gpu_memory_utilization < 0.25 else "full_card_96gib_rtx_pro_6000",
        "claims_physical_12gib_consumer_gpu": False,
        "warmup_items": len(warm_slice),
        "warmup_wall_seconds": warmup_wall_s,
        "empirical_balanced_core_escalation_rate": emp_bc_esc_rate,
        "empirical_balanced_verified_k2_rate": emp_bv_k2_rate,
        "empirical_balanced_verified_k3_given_k2_rate": emp_bv_k3_given_k2,
        "n_disjoint_partitions": len(blocks),
        "block_variability_definition": "three_disjoint_item_partitions_not_identical_workload_repeats",
        "sandbox_teardown_between_arms": True,
        "sandbox_cumulative_sessions_created": getattr(executor, "sessions_created", 0) if executor is not None else 0,
        "sandbox_cumulative_calls_executed": getattr(executor, "calls_executed", 0) if executor is not None else 0,
        "sandbox_cumulative_budget_exceeded_count": getattr(executor, "budget_exceeded_count", 0) if executor is not None else 0,
        "sandbox_cumulative_wall_seconds": round(
            executor.current_sandbox_wall_seconds(), 3
        )
        if (executor is not None and hasattr(executor, "current_sandbox_wall_seconds"))
        else 0.0,
        "sandbox_cumulative_estimated_usd": round(executor.estimated_cost_usd(), 5)
        if (executor is not None and hasattr(executor, "estimated_cost_usd"))
        else 0.0,
        "c0_identity_audit": c0_identity_audit,
        "zero_pregenerated_unused_candidates": True,
        "accounting_invariant": "measured_gpu_usd uses actual_batch_wall_seconds; summed_request_service_seconds is reported separately and NEVER multiplied by GPU hourly rate.",
        "blind_inference_only": True,
        "arms": arm_reports,
    }
    (out_dir / f"live_conditional_summary_{arm_id}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def score_live_conditional_outputs(
    *,
    gold_items: Sequence[Mapping[str, Any]],
    summary_json: Mapping[str, Any],
    records_dir: Path,
) -> dict[str, Any]:
    """Score live conditional records offline in owner environment and compute actual GPU-s & USD per correct."""
    gold_by_id = {str(it["id"]): it for it in gold_items}
    arm_id = str(summary_json["arm_id"])
    scored_arms: dict[str, Any] = {}
    for live_arm, meta in summary_json["arms"].items():
        rec_path = records_dir / f"live_records_{arm_id}_{live_arm}.jsonl"
        recs = [json.loads(ln) for ln in rec_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        n_ok = sum(
            1
            for r in recs
            if eval_suite.grade_suite_item(gold_by_id[str(r["id"])], str(r["chosen_text"]))["strict_correct"]
        )
        n = len(recs)
        wall_s = float(meta["actual_batch_wall_seconds"])
        tot_usd = float(meta["total_measured_usd"])
        scored_arms[live_arm] = {
            "n_items": n,
            "strict_correct": n_ok,
            "strict_accuracy": round(n_ok / max(1, n), 4),
            "actual_batch_wall_seconds": wall_s,
            "summed_request_service_seconds_not_gpu_alloc": meta["summed_request_service_seconds_not_gpu_alloc"],
            "measured_gpu_seconds_per_correct": round(wall_s / n_ok, 4) if n_ok > 0 else None,
            "total_measured_usd": tot_usd,
            "measured_usd_per_correct": round(tot_usd / n_ok, 6) if n_ok > 0 else None,
            "unique_generated_tokens": meta["unique_generated_tokens"],
            "mean_candidates_per_item": meta["mean_candidates_per_item"],
            "sandbox_calls": meta["sandbox_calls"],
            "sandbox_estimated_usd": meta["sandbox_estimated_usd"],
            "latency_p50_s": meta["latency_p50_s"],
            "latency_p95_s": meta["latency_p95_s"],
        }
    return {
        "schema": "edgethink.live_conditional_scored.v2",
        "arm_id": arm_id,
        "workload_provenance": summary_json["workload_provenance"],
        "memory_mode": summary_json["memory_mode"],
        "arms": scored_arms,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Genuine live conditional deployment confirmation (default --dry-run).")
    sub = p.add_subparsers(dest="cmd", required=True)
    prun = sub.add_parser("run", help="Dry-run or execute live conditional benchmark.")
    prun.add_argument("--model", choices=LIVE_MODELS, required=True)
    prun.add_argument("--blind-items", type=Path, required=True)
    prun.add_argument("--roots-only", action="store_true", help="Deterministically filter distinct roots (not is_robustness_variant).")
    prun.add_argument("--policy-json", type=Path, required=True)
    prun.add_argument("--expected-policy-sha256", default=None)
    prun.add_argument("--arms", default=",".join(LIVE_ARMS), help="Comma-separated subset of LIVE_ARMS.")
    prun.add_argument("--workload-provenance", choices=WORKLOAD_PROVENANCE_CHOICES, required=True)
    prun.add_argument("--n-blocks", type=int, default=3)
    prun.add_argument("--warmup-items", type=int, default=8)
    prun.add_argument("--concurrency", type=int, default=32)
    prun.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    prun.add_argument("--use-baseten-sandbox", action="store_true")
    prun.add_argument("--sandbox-max-cost-usd", type=float, default=0.02)
    prun.add_argument("--override-emp-bv-k2-rate", type=float, default=None)
    prun.add_argument("--override-emp-bv-k3-given-k2-rate", type=float, default=None)
    prun.add_argument("--port", type=int, default=8000)
    prun.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "edgethink_live_cond")
    prun.add_argument("--publish-dir", type=Path, default=None)
    prun.add_argument("--execute", action="store_true", help="Actually start local vLLM inside authorized GPU job.")

    pscore = sub.add_parser("score", help="Score completed live conditional records offline.")
    pscore.add_argument("--gold-items", type=Path, required=True)
    pscore.add_argument("--summary-json", type=Path, required=True)
    pscore.add_argument("--records-dir", type=Path, required=True)
    pscore.add_argument("--out-json", type=Path, required=True)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "score":
        gold = [json.loads(ln) for ln in args.gold_items.read_text(encoding="utf-8").splitlines() if ln.strip()]
        summ = json.loads(args.summary_json.read_text(encoding="utf-8"))
        out = score_live_conditional_outputs(gold_items=gold, summary_json=summ, records_dir=args.records_dir)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out, indent=2), flush=True)
        return 0

    blind = [json.loads(ln) for ln in args.blind_items.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.roots_only:
        blind = [it for it in blind if not it.get("is_robustness_variant")]
    for it in blind:
        eval_suite.assert_inference_item_blind(it)
    pol = campaign.load_and_verify_frozen_policy(args.policy_json, expected_sha256=args.expected_policy_sha256)
    selected_arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    for a in selected_arms:
        if a not in ARM_TO_RUNNER_MODE:
            raise ValueError(f"Unknown live arm: {a!r}")

    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "dry_run_validated",
                    "model": args.model,
                    "policy_sha256": pol.policy_sha256(),
                    "n_items": len(blind),
                    "roots_only": bool(args.roots_only),
                    "arms": list(selected_arms),
                    "n_blocks": args.n_blocks,
                    "workload_provenance": args.workload_provenance,
                    "gpu_memory_utilization": args.gpu_memory_utilization,
                    "n_disjoint_partitions": len(partition_into_blocks(blind, n_blocks=args.n_blocks)),
                    "block_variability_definition": "three_disjoint_item_partitions_not_identical_workload_repeats",
                    "sandbox_teardown_between_arms": True,
                    "zero_pregenerated_unused_candidates": True,
                    "zero_gpu_launched": True,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    out_dir = repro.validate_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm = sealed.SEALED_MODEL_ARMS[args.model]
    snap = Path(snapshot_download(repo_id=arm.repo_id, revision=arm.revision))
    digest_info = sealed.verify_checkpoint_digest(snap, arm)
    vllm_log = out_dir / f"vllm_live_cond_{args.model}.log"
    vram_mon = runner.PeakVramMonitor(interval_seconds=0.5)
    executor = (
        vs.BasetenBoundedToolExecutor(idle_ttl="5m", max_cost_usd=args.sandbox_max_cost_usd)
        if args.use_baseten_sandbox
        else vs.LocalBoundedToolExecutor()
    )
    proc = None
    try:
        vram_mon.start()
        t_s0 = time.monotonic()
        proc = repro.start_local_vllm_server(
            str(snap),
            revision=None,
            port=args.port,
            served_model_name=args.model,
            max_model_len=16384,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=args.gpu_memory_utilization,
            log_path=vllm_log,
            startup_timeout=600.0,
            reasoning_parser=None,
        )
        cold_startup_s = round(time.monotonic() - t_s0, 2)
        tok = AutoTokenizer.from_pretrained(str(snap))
        backend = runner.LiveVLLMCompletionBackend(base_url=f"http://127.0.0.1:{args.port}", served_model_name=args.model)
        summary = run_live_conditional_suite(
            arm_id=args.model,
            blind_items=blind,
            policy=pol,
            backend=backend,
            executor=executor,
            out_dir=out_dir,
            arms=selected_arms,
            n_blocks=args.n_blocks,
            warmup_items=args.warmup_items,
            concurrency=args.concurrency,
            tokenizer=tok,
            workload_provenance=args.workload_provenance,
            gpu_memory_utilization=args.gpu_memory_utilization,
            override_emp_bv_k2_rate=args.override_emp_bv_k2_rate,
            override_emp_bv_k3_given_k2_rate=args.override_emp_bv_k3_given_k2_rate,
        )
        vllm_mem = cme.parse_vllm_memory_log(vllm_log.read_text(encoding="utf-8", errors="replace")) if vllm_log.is_file() else None
        summary["cold_startup_seconds"] = cold_startup_s
        summary["peak_vram_mib"] = vram_mon.peak_vram_mib
        summary["vllm_memory_telemetry"] = vllm_mem
        summary["digest_verification"] = digest_info
        (out_dir / f"live_conditional_summary_{args.model}.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        if args.publish_dir is not None:
            args.publish_dir.mkdir(parents=True, exist_ok=True)
            for src in out_dir.rglob("*"):
                if src.is_file() and src.suffix != ".safetensors":
                    dst = args.publish_dir / src.relative_to(out_dir)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        vram_mon.stop()
        repro.stop_local_vllm_server(proc)
        executor.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
