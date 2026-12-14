"""V3-A Fresh Independent Validation Runner (Blind GPU Pool + Live BasetenSandbox V2 vs V3) & Offline Scorer.

Design invariants:
1. Generates ONE clean blind K=3 candidate pool (``seeds=[0, 1009, 2018]``, ``temp=1.0, top_p=0.95, top_k=64``)
   on ``v3a_inference_blind.jsonl`` (120 fresh items: 40 pH, 40 series, 40 unaffected controls).
2. Replays BOTH frozen V2 (``edgethink_live_runner``) AND patched V3-A (``verifier_v3``) on the
   EXACT SAME candidate pool using live ``BasetenBoundedToolExecutor`` with immediate session closure
   (``close()``) between V2 and V3 replays, preserving paired candidate IDs ``(item_id, attempt_idx)``.
3. Also verifies all K=3 candidates per item under both V2 and V3 (full-pool candidate verifier audit)
   in addition to exact ``balanced_verified`` sequential routing replay.
4. Strictly blind during GPU inference (``assert_inference_item_blind`` enforced); offline scorer runs
   on CPU, never prints gold answers or item prompts, outputs aggregate metrics + exact Clopper-Pearson
   and paired bootstrap 95% CIs + prespecified promotion gates.
5. Default CLI mode is ``--dry-run`` ($0.00 spent; zero GPU launched).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import random
import shutil
import sys
import tempfile
import time
from collections import Counter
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
import edgethink_live_runner as v2_runner  # noqa: E402
import plan_b_campaign as campaign  # noqa: E402
import reproduce_eval as repro  # noqa: E402
import sealed_eval_runner as sealed  # noqa: E402
import verified_solver as vs  # noqa: E402
import verifier_v3 as v3  # noqa: E402

V3A_MODELS = ("h3_qat_4", "stock_bf16", "google_w4_qat")
V3A_SEEDS = (0, 1009, 2018)
RTX_PRO_6000_USD_PER_HOUR = 2.75


def _wilson_ci(k: int, n: int, z: float = 1.95996398454) -> list[Optional[float]]:
    if n <= 0:
        return [None, None]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _clopper_pearson_upper_zero(n: int, alpha: float = 0.05) -> Optional[float]:
    """Exact two-sided 95% Clopper-Pearson upper bound when k=0 observed events out of n."""
    if n <= 0:
        return None
    return round(1.0 - (alpha / 2.0) ** (1.0 / n), 4)


def _paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_boot: int = 5000,
    seed: int = 20261211,
) -> dict[str, Any]:
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None], "p_emp_two_sided": None}
    obs = sum(diffs) / n
    rng = random.Random(seed)
    means: list[float] = []
    ge_zero = 0
    le_zero = 0
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        m = s / n
        means.append(m)
        if m >= 0.0:
            ge_zero += 1
        if m <= 0.0:
            le_zero += 1
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    p_two = min(1.0, 2.0 * (min(ge_zero, le_zero) + 1) / (n_boot + 1))
    return {
        "n": n,
        "mean": round(obs, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "p_emp_two_sided": round(p_two, 4),
    }


def _close_remote_sandbox(executor: Optional[vs.ToolExecutor]) -> None:
    if executor is not None and (
        isinstance(executor, vs.BasetenBoundedToolExecutor) or hasattr(executor, "_session")
    ) and hasattr(executor, "close"):
        executor.close()


def _build_full_pool_audit_reusing_bv(
    *,
    blind_items: Sequence[Mapping[str, Any]],
    pool_records: Sequence[Mapping[str, Any]],
    bv_records: Sequence[Mapping[str, Any]],
    executor: vs.ToolExecutor,
    verifier_version: str,
) -> list[dict[str, Any]]:
    """Complete live verification over all K=3 candidates without re-verifying active balanced_verified candidates."""
    by_id = {str(it["id"]): it for it in blind_items}
    bv_by_id = {str(r["id"]): r for r in bv_records}
    out: list[dict[str, Any]] = []
    for rec in pool_records:
        iid = str(rec["id"])
        it = by_id[iid]
        bv_cands = {int(c["attempt_idx"]): c for c in bv_by_id[iid]["candidates_used"]}
        final_cands: list[dict[str, Any]] = []
        extra_traces: list[v2_runner.CandidateTrace] = []
        for c in rec["candidates"]:
            aidx = int(c["attempt_idx"])
            if aidx in bv_cands:
                bc = bv_cands[aidx]
                final_cands.append(
                    {
                        "candidate_id": f"{iid}::c{aidx}",
                        "attempt_idx": aidx,
                        "seed": int(c["seed"]),
                        "extracted_key": bc.get("extracted_key"),
                        "valid_format": bool(bc.get("valid_format", False)),
                        "completion_tokens": int(c["completion_tokens"]),
                        "verifier_tool": (bc.get("verifier_details") or {}).get("tool"),
                        "verifier_status": bc.get("verifier_status"),
                        "verifier_scope": bc.get("verifier_scope"),
                        "verifier_details": bc.get("verifier_details"),
                    }
                )
            else:
                extra_traces.append(
                    v2_runner.CandidateTrace(
                        attempt_idx=aidx,
                        seed=int(c["seed"]),
                        text=str(c["text"]),
                        completion_tokens=int(c["completion_tokens"]),
                        prompt_tokens_initial=int(c.get("prompt_tokens", 0)),
                        prompt_tokens_continuation=0,
                        finish_reason=str(c.get("finish_reason", "stop")),
                        truncated=bool(c.get("truncated", False)),
                        aborted_early=False,
                        discarded_tokens=0,
                        two_stage_continued=False,
                        mean_logprob=c.get("mean_logprob"),
                        wall_seconds=float(c.get("request_wall_seconds", 0.0)),
                        gpu_seconds=float(c.get("request_wall_seconds", 0.0)),
                        extracted_key=c.get("extracted_key"),
                        valid_format=bool(c.get("valid_format", False)),
                    )
                )
        extra_meta: dict[str, Any] = {}
        if extra_traces:
            if verifier_version == "v2":
                extra_meta = v2_runner._verify_candidates_with_dispatcher(
                    blind_item=it, candidates=extra_traces, executor=executor
                )
            else:
                extra_meta = v3.verify_candidates_v3(blind_item=it, candidates=extra_traces, executor=executor)
            for tc in extra_traces:
                final_cands.append(
                    {
                        "candidate_id": f"{iid}::c{tc.attempt_idx}",
                        "attempt_idx": tc.attempt_idx,
                        "seed": tc.seed,
                        "extracted_key": tc.extracted_key,
                        "valid_format": tc.valid_format,
                        "completion_tokens": tc.completion_tokens,
                        "verifier_tool": (tc.verifier_details or {}).get("tool"),
                        "verifier_status": tc.verifier_status,
                        "verifier_scope": tc.verifier_scope,
                        "verifier_details": tc.verifier_details,
                    }
                )
        final_cands.sort(key=lambda x: int(x["attempt_idx"]))
        out.append(
            {
                "id": iid,
                "domain": str(it["domain"]),
                "family": str(it["family"]),
                "family_group": str(it.get("family_group") or "unknown"),
                "sub_bucket": str(it.get("sub_bucket") or "unknown"),
                "expected_v3_applicable": bool(it.get("expected_v3_applicable", True)),
                "verifier_version": verifier_version,
                "extra_pool_verifier_meta": extra_meta,
                "candidates": final_cands,
            }
        )
    return out


def run_v3a_validation(
    *,
    arm_id: str,
    blind_items: Sequence[Mapping[str, Any]],
    policy: v2_runner.ControllerPolicy,
    backend: v2_runner.CompletionBackend,
    executor: vs.ToolExecutor,
    out_dir: Path,
    concurrency: int = 32,
    max_tokens: int = v2_runner.DEFAULT_MAX_TOKENS,
    seeds: Sequence[int] = V3A_SEEDS,
    tokenizer: Optional[Any] = None,
) -> dict[str, Any]:
    """Generate K=3 blind pool and run paired live V2 vs V3 verification on identical candidates."""
    for it in blind_items:
        eval_suite.assert_inference_item_blind(it)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate K=3 blind candidate pool (strictly once; shared identically by V2 and V3!)
    def _gen_one(item: Mapping[str, Any]) -> dict[str, Any]:
        dom = str(item["domain"])
        prompt = v2_runner._render_base_prompt(item, tokenizer=tokenizer)
        cands: list[dict[str, Any]] = []
        for idx, sd in enumerate(seeds):
            rep = backend.complete(prompt, max_tokens=max_tokens, seed=int(sd), logprobs=1)
            key, vfmt = v2_runner.extract_candidate_key(rep.text, dom)
            cands.append(
                {
                    "candidate_id": f"{item['id']}::c{idx}",
                    "attempt_idx": idx,
                    "seed": int(sd),
                    "text": rep.text,
                    "prompt_tokens": rep.prompt_tokens,
                    "completion_tokens": rep.completion_tokens,
                    "finish_reason": rep.finish_reason,
                    "truncated": rep.finish_reason == "length",
                    "mean_logprob": rep.mean_logprob,
                    "request_wall_seconds": rep.wall_seconds,
                    "extracted_key": key,
                    "valid_format": vfmt,
                }
            )
        return {
            "id": str(item["id"]),
            "domain": dom,
            "family": str(item["family"]),
            "family_group": str(item.get("family_group") or "unknown"),
            "sub_bucket": str(item.get("sub_bucket") or "unknown"),
            "expected_v3_applicable": bool(item.get("expected_v3_applicable", True)),
            "candidates": cands,
        }

    t_gen0 = time.monotonic()
    pool_records: list[dict[str, Any]] = []
    if concurrency <= 1 or len(blind_items) <= 1:
        for it in blind_items:
            pool_records.append(_gen_one(it))
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_gen_one, it) for it in blind_items]
            for f in as_completed(futs):
                pool_records.append(f.result())
    id_ord = {str(it["id"]): i for i, it in enumerate(blind_items)}
    pool_records.sort(key=lambda r: id_ord[str(r["id"])])
    gen_batch_wall_s = round(time.monotonic() - t_gen0, 3)

    pool_path = out_dir / f"v3a_k3_pool_{arm_id}.jsonl"
    pool_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pool_records) + "\n", encoding="utf-8")

    # 2. Paired live verification & balanced_verified replay: V2 first -> close() -> V3 second -> close()
    by_id = {str(it["id"]): it for it in blind_items}
    replay_meta: dict[str, Any] = {}
    for ver in ("v2", "v3a"):
        sbx_calls_0 = getattr(executor, "calls_executed", 0)
        sbx_exc_0 = getattr(executor, "budget_exceeded_count", 0)
        sbx_wall_0 = executor.current_sandbox_wall_seconds() if hasattr(executor, "current_sandbox_wall_seconds") else 0.0
        sbx_usd_0 = executor.estimated_cost_usd() if hasattr(executor, "estimated_cost_usd") else 0.0
        t_v0 = time.monotonic()

        # 2a. Exact balanced_verified routing replay on identical pool (live Sandbox)
        bv_records = [
            v3.replay_balanced_verified_on_pool(
                blind_item=by_id[str(r["id"])],
                candidate_pool=r["candidates"],
                policy=policy,
                executor=executor,
                verifier_version=ver,
            )
            for r in pool_records
        ]
        bv_wall_s = round(time.monotonic() - t_v0, 3)
        bv_sbx_calls = getattr(executor, "calls_executed", 0) - sbx_calls_0
        # 2b. Verify remaining non-active candidates in K=3 pool (zero duplicate Sandbox calls!)
        full_audit = _build_full_pool_audit_reusing_bv(
            blind_items=blind_items,
            pool_records=pool_records,
            bv_records=bv_records,
            executor=executor,
            verifier_version=ver,
        )
        _close_remote_sandbox(executor)
        ver_wall_s = round(time.monotonic() - t_v0, 3)

        sbx_calls_d = getattr(executor, "calls_executed", 0) - sbx_calls_0
        sbx_exc_d = getattr(executor, "budget_exceeded_count", 0) - sbx_exc_0
        sbx_wall_d = (
            executor.current_sandbox_wall_seconds() - sbx_wall_0 if hasattr(executor, "current_sandbox_wall_seconds") else 0.0
        )
        sbx_usd_d = executor.estimated_cost_usd() - sbx_usd_0 if hasattr(executor, "estimated_cost_usd") else 0.0

        full_path = out_dir / f"v3a_fullpool_audit_{arm_id}_{ver}.jsonl"
        bv_path = out_dir / f"v3a_balanced_verified_{arm_id}_{ver}.jsonl"
        full_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in full_audit) + "\n", encoding="utf-8")
        bv_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in bv_records) + "\n", encoding="utf-8")

        replay_meta[ver] = {
            "verifier_version": ver,
            "bv_wall_seconds": bv_wall_s,
            "bv_sandbox_calls": bv_sbx_calls,
            "total_wall_seconds": ver_wall_s,
            "sandbox_calls": sbx_calls_d,
            "sandbox_budget_exceeded_count": sbx_exc_d,
            "sandbox_wall_seconds": round(sbx_wall_d, 3),
            "sandbox_estimated_usd": round(sbx_usd_d, 5),
            "bv_unique_generated_tokens": sum(int(r["unique_generated_tokens"]) for r in bv_records),
            "bv_mean_candidates_used": round(sum(int(r["num_candidates_used"]) for r in bv_records) / max(1, len(bv_records)), 4),
            "bv_verifier_calls": sum(int(r["verifier_meta"]["verifier_calls"]) for r in bv_records),
            "bv_confirmed_final": sum(int(r["verifier_meta"]["verifier_confirmed_final"]) for r in bv_records),
            "bv_falsified": sum(int(r["verifier_meta"]["verifier_falsified"]) for r in bv_records),
            "bv_inconclusive": sum(
                1 for r in bv_records for c in r["candidates_used"] if c.get("verifier_status") == "inconclusive"
            ),
            "bv_errors": sum(1 for r in bv_records for c in r["candidates_used"] if c.get("verifier_status") == "error"),
            "fullpool_sha256": hashlib.sha256(full_path.read_bytes()).hexdigest(),
            "bv_sha256": hashlib.sha256(bv_path.read_bytes()).hexdigest(),
        }

    summed_req_s = round(sum(float(c["request_wall_seconds"]) for r in pool_records for c in r["candidates"]), 3)
    tot_gen_toks = sum(int(c["completion_tokens"]) for r in pool_records for c in r["candidates"])
    summary = {
        "schema": "edgethink.v3a_validation_run.v1",
        "arm_id": arm_id,
        "measurement_mode": backend.backend_kind,
        "policy_sha256": policy.policy_sha256(),
        "n_items": len(blind_items),
        "k_pool": len(seeds),
        "total_completions": sum(len(r["candidates"]) for r in pool_records),
        "pool_generation_batch_wall_seconds": gen_batch_wall_s,
        "summed_request_service_seconds_not_gpu_alloc": summed_req_s,
        "pool_total_generated_tokens": tot_gen_toks,
        "effective_gen_tok_per_s": round(tot_gen_toks / max(0.001, gen_batch_wall_s), 1),
        "measured_pool_gpu_usd": round(gen_batch_wall_s * RTX_PRO_6000_USD_PER_HOUR / 3600.0, 5),
        "pool_sha256": hashlib.sha256(pool_path.read_bytes()).hexdigest(),
        "sandbox_cumulative_sessions_created": getattr(executor, "sessions_created", 0),
        "sandbox_cumulative_calls_executed": getattr(executor, "calls_executed", 0),
        "sandbox_cumulative_budget_exceeded_count": getattr(executor, "budget_exceeded_count", 0),
        "sandbox_cumulative_estimated_usd": round(executor.estimated_cost_usd(), 5)
        if hasattr(executor, "estimated_cost_usd")
        else 0.0,
        "verifiers": replay_meta,
        "blind_inference_only": True,
    }
    (out_dir / f"v3a_validation_summary_{arm_id}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def score_v3a_validation(
    *,
    gold_items: Sequence[Mapping[str, Any]],
    run_dir: Path,
    arm_id: str,
) -> dict[str, Any]:
    """Offline aggregate-only V2 vs V3-A scorer (NEVER prints gold answers or individual prompts)."""
    gold_by_id = {str(g["id"]): g for g in gold_items}
    pool = [
        json.loads(ln)
        for ln in (run_dir / f"v3a_k3_pool_{arm_id}.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    full_v2 = {
        str(r["id"]): r
        for r in (
            json.loads(ln)
            for ln in (run_dir / f"v3a_fullpool_audit_{arm_id}_v2.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    }
    full_v3 = {
        str(r["id"]): r
        for r in (
            json.loads(ln)
            for ln in (run_dir / f"v3a_fullpool_audit_{arm_id}_v3a.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    }
    bv_v2 = {
        str(r["id"]): r
        for r in (
            json.loads(ln)
            for ln in (run_dir / f"v3a_balanced_verified_{arm_id}_v2.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    }
    bv_v3 = {
        str(r["id"]): r
        for r in (
            json.loads(ln)
            for ln in (run_dir / f"v3a_balanced_verified_{arm_id}_v3a.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    }
    summary = json.loads((run_dir / f"v3a_validation_summary_{arm_id}.json").read_text(encoding="utf-8"))

    # Pre-grade every candidate in the shared pool once
    cand_grade: dict[tuple[str, int], bool] = {}
    for rec in pool:
        iid = str(rec["id"])
        g = gold_by_id[iid]
        for c in rec["candidates"]:
            cand_grade[(iid, int(c["attempt_idx"]))] = bool(
                eval_suite.grade_suite_item(g, str(c["text"]))["strict_correct"]
            )

    def _summarize_subset(ids: Sequence[str]) -> dict[str, Any]:
        n = len(ids)
        standalone_ok = [int(cand_grade[(iid, 0)]) for iid in ids]
        oracle_k3 = [int(any(cand_grade[(iid, k)] for k in range(3))) for iid in ids]
        v2_bv_ok = [int(cand_grade[(iid, int(bv_v2[iid]["chosen_attempt_idx"]))]) for iid in ids]
        v3_bv_ok = [int(cand_grade[(iid, int(bv_v3[iid]["chosen_attempt_idx"]))]) for iid in ids]

        def _audit_ver(
            full_map: Mapping[str, Any], bv_map: Mapping[str, Any]
        ) -> dict[str, Any]:
            # Candidate-level across ALL K=3 candidates (full pool)
            fp_total = fp_conf_final = fp_false_conf = fp_falsified = fp_false_fals = fp_inconc = fp_err = 0
            fp_acc_total = fp_acc_conf_final = fp_wrong_total = fp_wrong_fals = 0
            fp_false_conf_items: set[str] = set()
            fp_false_fals_items: set[str] = set()
            fp_conf_final_items: set[str] = set()

            # Balanced-verified active trajectory audit
            bv_total = bv_conf_final = bv_false_conf = bv_falsified = bv_false_fals = bv_inconc = bv_err = 0
            bv_false_conf_items: set[str] = set()
            bv_false_conf_k1 = 0
            bv_false_fals_items: set[str] = set()
            bv_conf_final_items: set[str] = set()
            bv_by_sub_fc: Counter[str] = Counter()

            for iid in ids:
                sub = str(gold_by_id[iid].get("sub_bucket") or "unknown")
                for c in full_map[iid]["candidates"]:
                    fp_total += 1
                    ok = cand_grade[(iid, int(c["attempt_idx"]))]
                    st = c.get("verifier_status")
                    sc = c.get("verifier_scope")
                    if ok:
                        fp_acc_total += 1
                    else:
                        fp_wrong_total += 1
                    if st == "confirmed" and sc == v2_runner.VERIFIER_SCOPE_FINAL:
                        fp_conf_final += 1
                        fp_conf_final_items.add(iid)
                        if ok:
                            fp_acc_conf_final += 1
                        else:
                            fp_false_conf += 1
                            fp_false_conf_items.add(iid)
                    elif st == "falsified":
                        fp_falsified += 1
                        if ok:
                            fp_false_fals += 1
                            fp_false_fals_items.add(iid)
                        else:
                            fp_wrong_fals += 1
                    elif st == "error":
                        fp_err += 1
                    else:
                        fp_inconc += 1

                brec = bv_map[iid]
                for c in brec["candidates_used"]:
                    bv_total += 1
                    ok = cand_grade[(iid, int(c["attempt_idx"]))]
                    st = c.get("verifier_status")
                    sc = c.get("verifier_scope")
                    if st == "confirmed" and sc == v2_runner.VERIFIER_SCOPE_FINAL:
                        bv_conf_final += 1
                        bv_conf_final_items.add(iid)
                        if not ok:
                            bv_false_conf += 1
                            bv_false_conf_items.add(iid)
                            bv_by_sub_fc[sub] += 1
                            if brec["stopped_at_k1"]:
                                bv_false_conf_k1 += 1
                    elif st == "falsified":
                        bv_falsified += 1
                        if ok:
                            bv_false_fals += 1
                            bv_false_fals_items.add(iid)
                    elif st == "error":
                        bv_err += 1
                    else:
                        bv_inconc += 1

            return {
                "full_k3_pool": {
                    "total_candidates": fp_total,
                    "confirmed_final_candidates": fp_conf_final,
                    "confirmed_final_unique_items": len(fp_conf_final_items),
                    "false_final_confirmations_candidates": fp_false_conf,
                    "false_final_confirmations_rate_of_confirmed": round(fp_false_conf / max(1, fp_conf_final), 4),
                    "false_final_confirmations_unique_items": len(fp_false_conf_items),
                    "false_final_confirmations_item_rate": round(len(fp_false_conf_items) / max(1, n), 4),
                    "false_final_confirmations_item_wilson_95ci": _wilson_ci(len(fp_false_conf_items), n),
                    "false_final_confirmations_item_zero_exact_upper95": (
                        _clopper_pearson_upper_zero(len(fp_conf_final_items)) if len(fp_false_conf_items) == 0 else None
                    ),
                    "falsified_candidates": fp_falsified,
                    "false_falsifications_candidates": fp_false_fals,
                    "false_falsifications_unique_items": len(fp_false_fals_items),
                    "inconclusive_candidates": fp_inconc,
                    "inconclusive_rate": round(fp_inconc / max(1, fp_total), 4),
                    "error_candidates": fp_err,
                    "coverage_decided_rate": round((fp_conf_final + fp_falsified) / max(1, fp_total), 4),
                    "accurate_candidates_total": fp_acc_total,
                    "accurate_candidates_confirmed_final": fp_acc_conf_final,
                    "accurate_confirmation_coverage": round(fp_acc_conf_final / max(1, fp_acc_total), 4),
                    "wrong_candidates_total": fp_wrong_total,
                    "wrong_candidates_falsified": fp_wrong_fals,
                    "wrong_falsification_recall": round(fp_wrong_fals / max(1, fp_wrong_total), 4),
                },
                "balanced_verified": {
                    "active_candidates_evaluated": bv_total,
                    "confirmed_final_candidates": bv_conf_final,
                    "confirmed_final_unique_items": len(bv_conf_final_items),
                    "false_final_confirmations_candidates": bv_false_conf,
                    "false_final_confirmations_unique_items": len(bv_false_conf_items),
                    "false_final_confirmations_stopping_at_k1": bv_false_conf_k1,
                    "false_final_confirmations_by_sub_bucket": dict(bv_by_sub_fc),
                    "false_final_confirmations_item_wilson_95ci": _wilson_ci(len(bv_false_conf_items), n),
                    "false_final_confirmations_item_zero_exact_upper95": (
                        _clopper_pearson_upper_zero(len(bv_conf_final_items)) if len(bv_false_conf_items) == 0 else None
                    ),
                    "falsified_candidates": bv_falsified,
                    "false_falsifications_candidates": bv_false_fals,
                    "false_falsifications_unique_items": len(bv_false_fals_items),
                    "inconclusive_candidates": bv_inconc,
                    "error_candidates": bv_err,
                    "unique_generated_tokens": sum(int(bv_map[iid]["unique_generated_tokens"]) for iid in ids),
                    "mean_candidates_used": round(sum(int(bv_map[iid]["num_candidates_used"]) for iid in ids) / max(1, n), 4),
                    "verifier_calls": sum(int(bv_map[iid]["verifier_meta"]["verifier_calls"]) for iid in ids),
                },
            }

        v2_aud = _audit_ver(full_v2, bv_v2)
        v3_aud = _audit_ver(full_v3, bv_v3)
        rescues = sum(1 for a, b in zip(v2_bv_ok, v3_bv_ok) if b == 1 and a == 0)
        regressions = sum(1 for a, b in zip(v2_bv_ok, v3_bv_ok) if a == 1 and b == 0)
        acc_diffs = [float(b - a) for a, b in zip(v2_bv_ok, v3_bv_ok)]
        tok_diffs = [
            float(int(bv_v3[iid]["unique_generated_tokens"]) - int(bv_v2[iid]["unique_generated_tokens"]))
            for iid in ids
        ]
        # Item-level false-confirmation indicator delta (v3 - v2; negative is improvement)
        fc_v2_item = [
            int(
                any(
                    (c.get("verifier_status") == "confirmed" and c.get("verifier_scope") == v2_runner.VERIFIER_SCOPE_FINAL and not cand_grade[(iid, int(c["attempt_idx"]))])
                    for c in full_v2[iid]["candidates"]
                )
            )
            for iid in ids
        ]
        fc_v3_item = [
            int(
                any(
                    (c.get("verifier_status") == "confirmed" and c.get("verifier_scope") == v2_runner.VERIFIER_SCOPE_FINAL and not cand_grade[(iid, int(c["attempt_idx"]))])
                    for c in full_v3[iid]["candidates"]
                )
            )
            for iid in ids
        ]
        fc_diffs = [float(b - a) for a, b in zip(fc_v2_item, fc_v3_item)]

        return {
            "n_items": n,
            "standalone_k1_correct": sum(standalone_ok),
            "standalone_k1_accuracy": round(sum(standalone_ok) / max(1, n), 4),
            "oracle_pass_at_3_correct": sum(oracle_k3),
            "oracle_pass_at_3_accuracy": round(sum(oracle_k3) / max(1, n), 4),
            "balanced_verified_v2_correct": sum(v2_bv_ok),
            "balanced_verified_v2_accuracy": round(sum(v2_bv_ok) / max(1, n), 4),
            "balanced_verified_v3a_correct": sum(v3_bv_ok),
            "balanced_verified_v3a_accuracy": round(sum(v3_bv_ok) / max(1, n), 4),
            "v3a_vs_v2_rescues": rescues,
            "v3a_vs_v2_regressions": regressions,
            "v3a_vs_v2_net_rescues": rescues - regressions,
            "v3a_minus_v2_accuracy_paired_bootstrap": _paired_bootstrap_ci(acc_diffs),
            "v3a_minus_v2_false_conf_item_rate_paired_bootstrap": _paired_bootstrap_ci(fc_diffs),
            "v3a_minus_v2_tokens_per_item_paired_bootstrap": _paired_bootstrap_ci(tok_diffs),
            "v2": v2_aud,
            "v3a": v3_aud,
        }

    all_ids = [str(r["id"]) for r in pool]
    ph_ids = [iid for iid in all_ids if gold_by_id[iid]["family_group"] == "ph_strong_acid_base_mix"]
    ser_ids = [iid for iid in all_ids if gold_by_id[iid]["family_group"] == "arith_geom_series"]
    tgt_ids = ph_ids + ser_ids
    ctrl_ids = [iid for iid in all_ids if gold_by_id[iid]["family_group"] == "unaffected_control"]

    groups = {
        "overall_120": _summarize_subset(all_ids),
        "targeted_combined_80": _summarize_subset(tgt_ids),
        "ph_strong_acid_base_mix_40": _summarize_subset(ph_ids),
        "arith_geom_series_40": _summarize_subset(ser_ids),
        "unaffected_control_40": _summarize_subset(ctrl_ids),
    }

    # Evaluate prespecified V3-A promotion gates
    tgt = groups["targeted_combined_80"]
    ctrl = groups["unaffected_control_40"]
    ov = groups["overall_120"]
    v2_fc_fp = tgt["v2"]["full_k3_pool"]["false_final_confirmations_candidates"]
    v3_fc_fp = tgt["v3a"]["full_k3_pool"]["false_final_confirmations_candidates"]
    v2_fc_bv = tgt["v2"]["balanced_verified"]["false_final_confirmations_candidates"]
    v3_fc_bv = tgt["v3a"]["balanced_verified"]["false_final_confirmations_candidates"]
    v2_acc_cov = tgt["v2"]["full_k3_pool"]["accurate_confirmation_coverage"]
    v3_acc_cov = tgt["v3a"]["full_k3_pool"]["accurate_confirmation_coverage"]
    gates = {
        "gate1_lower_false_confirmations_on_targeted": bool(
            (v3_fc_fp < v2_fc_fp) or (v2_fc_fp == 0 and v3_fc_fp == 0)
        ) and (v3_fc_bv <= v2_fc_bv),
        "gate2_no_material_coverage_degradation": bool(v3_acc_cov >= v2_acc_cov - 0.05),
        "gate3_no_accuracy_regression_overall": bool(ov["balanced_verified_v3a_correct"] >= ov["balanced_verified_v2_correct"]),
        "gate4_zero_unaffected_control_regressions": bool(ctrl["v3a_vs_v2_regressions"] == 0),
        "gate5_zero_new_reliability_defects": bool(
            tgt["v3a"]["full_k3_pool"]["error_candidates"] == 0
            and tgt["v3a"]["full_k3_pool"]["false_falsifications_candidates"] == 0
            and summary["verifiers"]["v3a"]["sandbox_budget_exceeded_count"] == 0
        ),
    }
    gates["all_prespecified_gates_passed"] = all(gates.values())

    return {
        "schema": "edgethink.v3a_validation_scored.v1",
        "arm_id": arm_id,
        "gold_or_prompts_exposed": False,
        "scope_disclosure": (
            "Fresh instances from targeted existing families establish targeted-family generalization, "
            "NOT independent broad-domain generalization. Zero observed false confirmations in a finite "
            "validation sample is not proof of perfect verifier correctness."
        ),
        "resource_summary": {
            "pool_generation_batch_wall_seconds": summary["pool_generation_batch_wall_seconds"],
            "measured_pool_gpu_usd": summary["measured_pool_gpu_usd"],
            "sandbox_cumulative_calls_executed": summary["sandbox_cumulative_calls_executed"],
            "sandbox_cumulative_estimated_usd": summary["sandbox_cumulative_estimated_usd"],
            "v2_verifier_meta": summary["verifiers"]["v2"],
            "v3a_verifier_meta": summary["verifiers"]["v3a"],
        },
        "groups": groups,
        "promotion_gates": gates,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V3-A Fresh Independent Validation Runner & Offline Scorer.")
    sub = p.add_subparsers(dest="cmd", required=True)

    prun = sub.add_parser("run", help="Dry-run or execute blind K=3 generation + paired V2/V3 verification.")
    prun.add_argument("--model", choices=V3A_MODELS, required=True)
    prun.add_argument("--blind-items", type=Path, required=True)
    prun.add_argument("--policy-json", type=Path, required=True)
    prun.add_argument("--expected-policy-sha256", default=None)
    prun.add_argument("--concurrency", type=int, default=32)
    prun.add_argument("--max-tokens", type=int, default=v2_runner.DEFAULT_MAX_TOKENS)
    prun.add_argument("--use-baseten-sandbox", action="store_true")
    prun.add_argument("--sandbox-max-cost-usd", type=float, default=0.04)
    prun.add_argument("--port", type=int, default=8000)
    prun.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "edgethink_v3a_val")
    prun.add_argument("--publish-dir", type=Path, default=None)
    prun.add_argument("--execute", action="store_true")

    pscore = sub.add_parser("score", help="Score completed V3-A validation offline (aggregates only).")
    pscore.add_argument("--gold-items", type=Path, required=True)
    pscore.add_argument("--run-dir", type=Path, required=True)
    pscore.add_argument("--model", choices=V3A_MODELS, required=True)
    pscore.add_argument("--out-json", type=Path, required=True)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "score":
        gold = [json.loads(ln) for ln in args.gold_items.read_text(encoding="utf-8").splitlines() if ln.strip()]
        scored = score_v3a_validation(gold_items=gold, run_dir=args.run_dir, arm_id=args.model)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(scored, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(scored, indent=2), flush=True)
        return 0

    blind = [json.loads(ln) for ln in args.blind_items.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for it in blind:
        eval_suite.assert_inference_item_blind(it)
    pol = campaign.load_and_verify_frozen_policy(args.policy_json, expected_sha256=args.expected_policy_sha256)

    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "dry_run_validated",
                    "model": args.model,
                    "policy_sha256": pol.policy_sha256(),
                    "n_items": len(blind),
                    "k_pool": len(V3A_SEEDS),
                    "use_baseten_sandbox": bool(args.use_baseten_sandbox),
                    "sandbox_max_cost_usd": float(args.sandbox_max_cost_usd),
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
    vllm_log = out_dir / f"vllm_v3a_{args.model}.log"
    vram_mon = v2_runner.PeakVramMonitor(interval_seconds=0.5)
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
            gpu_memory_utilization=0.85,
            log_path=vllm_log,
            startup_timeout=600.0,
            reasoning_parser=None,
        )
        cold_startup_s = round(time.monotonic() - t_s0, 2)
        tok = AutoTokenizer.from_pretrained(str(snap))
        backend = v2_runner.LiveVLLMCompletionBackend(
            base_url=f"http://127.0.0.1:{args.port}", served_model_name=args.model
        )
        summary = run_v3a_validation(
            arm_id=args.model,
            blind_items=blind,
            policy=pol,
            backend=backend,
            executor=executor,
            out_dir=out_dir,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            tokenizer=tok,
        )
        vllm_mem = (
            cme.parse_vllm_memory_log(vllm_log.read_text(encoding="utf-8", errors="replace"))
            if vllm_log.is_file()
            else None
        )
        summary["cold_startup_seconds"] = cold_startup_s
        summary["peak_vram_mib"] = vram_mon.peak_vram_mib
        summary["vllm_memory_telemetry"] = vllm_mem
        summary["digest_verification"] = digest_info
        (out_dir / f"v3a_validation_summary_{args.model}.json").write_text(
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
