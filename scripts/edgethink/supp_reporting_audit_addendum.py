"""Versioned CPU-Only Section 4 Reporting Audit Addendum & Owner-Side Aggregate Scorers.

Strictly read-only with respect to all original frozen reports and artifacts (never modifies
or overwrites ``plan_b_final_report.json``, ``s1_scored_*.json``, ``s2_mmlu_pro_700_scored_*.json``,
``s4_advmath_200_scored_*.json``, or ``s5a_if_bfcl_scored_*.json``).

Subcommands:
- ``blind-audit``: Reproducibly computes all gold-free Section 4 audits from repository code,
  operational audit logs, and blind artifacts under ``artifacts/supp_20261211/`` (zero gold access).
- ``score-s1-paired``: Owner-side aggregate-only paired item-level accuracy contrasts (paired
  bootstrap 95% CI, exact McNemar p-value, rescues/regressions, domain breakdown) for S1 / S1-R.
- ``score-s2-calibration``: Owner-side aggregate-only error discrimination (AUROC / correct vs wrong
  distributions) across ``p_opt_chosen``, ``p_opt_raw``, ``opt_entropy``, ``answer_span_mean_lp``,
  and ``seq_mean_lp``.
- ``score-s4-tqa-audit``: Owner-side aggregate-only sensitivity check comparing frozen regex
  ``theoremqa_float`` grading against zero-``eval`` AST-allowlisted safe numeric evaluation
  (both subset-level and overall S4, plus sensitivity to ``s4-theoremqa_math-191``) without
  altering frozen S4 reports.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import edgethink_eval_suite as eval_suite  # noqa: E402
import s4_advmath_runner as s4_runner  # noqa: E402
import unboxed_answer_audit as unboxed_audit  # noqa: E402
from evaluation.general_retention import parse_gemma4_tool_calls, split_thinking_response  # noqa: E402
from evaluation.parsing import (  # noqa: E402
    answers_match,
    extract_boxed_answer,
    parse_gemma4_thinking,
    require_locked_math_grader,
)

MODELS = ("h3_qat_4", "google_w4_qat", "stock_bf16")
RTX_USD_PER_HR = 2.75
KNOWN_MISLABELED_S4_ITEM_ID = "s4-theoremqa_math-191"


def _exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n * 2
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def _paired_bootstrap_pp(
    vec_a: Sequence[int], vec_b: Sequence[int], *, n_boot: int = 5000, seed: int = 20261211
) -> dict[str, Any]:
    """Paired bootstrap of (B - A) in percentage points."""
    assert len(vec_a) == len(vec_b)
    n = len(vec_a)
    if n == 0:
        return {"n": 0, "delta_pp": None, "ci95_pp": [None, None], "p_emp_two_sided": None}
    diffs = [float(b - a) for a, b in zip(vec_a, vec_b)]
    obs = 100.0 * sum(diffs) / n
    rng = random.Random(seed)
    boots: list[float] = []
    ge0 = le0 = 0
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        m = 100.0 * s / n
        boots.append(m)
        if m >= 0.0:
            ge0 += 1
        if m <= 0.0:
            le0 += 1
    boots.sort()
    p_two = min(1.0, 2.0 * (min(ge0, le0) + 1) / (n_boot + 1))
    b_wins = sum(1 for a, b in zip(vec_a, vec_b) if b == 1 and a == 0)
    a_wins = sum(1 for a, b in zip(vec_a, vec_b) if a == 1 and b == 0)
    return {
        "n": n,
        "acc_a": round(sum(vec_a) / n, 4),
        "acc_b": round(sum(vec_b) / n, 4),
        "delta_pp": round(obs, 2),
        "ci95_pp": [round(boots[int(0.025 * n_boot)], 2), round(boots[int(0.975 * n_boot)], 2)],
        "p_emp_two_sided": round(p_two, 4),
        "b_rescues_over_a": b_wins,
        "b_regressions_vs_a": a_wins,
        "net_b_minus_a": b_wins - a_wins,
        "mcnemar_exact_p": _exact_mcnemar_two_sided(b_wins, a_wins),
    }


def _auroc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """Exact rank-based AUROC (Mann-Whitney U) handling ties via midranks."""
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum_pos = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        midrank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(1 for k in range(i, j) if pairs[k][1] == 1)
        rank_sum_pos += pos_in_tie * midrank
        i = j
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return round(u / (n_pos * n_neg), 4)


def run_blind_reporting_audit(artifacts_root: Path = REPO_ROOT / "artifacts" / "supp_20261211") -> dict[str, Any]:
    """Run all strictly blind Section 4 audits (S1, S2, S5a, S4) with zero gold access."""
    # --- 1. S1 Blind Audit ---
    s1_audit: dict[str, Any] = {"models": {}}
    s1_op = json.loads((REPO_ROOT / "logs" / "supp_s1_operational_audit.json").read_text(encoding="utf-8"))
    true_open_sbx_total_usd = 0.0
    logged_sbx_total_usd = 0.0
    for model in MODELS:
        mdir = artifacts_root / "s1" / model
        arms = {}
        for arm in (
            "live_standalone_k1",
            "live_fixed_k3",
            "live_balanced_core",
            "live_balanced_verified",
            "live_matched_random",
            "live_matched_random_verified",
        ):
            p = mdir / f"live_records_{model}_{arm}.jsonl"
            arms[arm] = {r["id"]: r for r in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())}
        bv = arms["live_balanced_verified"]
        c0_cmp = {}
        for arm, recs in arms.items():
            if arm == "live_balanced_verified":
                continue
            n = len(bv)
            eq_txt = sum(1 for iid in bv if bv[iid]["candidates"][0]["text"] == recs[iid]["candidates"][0]["text"])
            eq_key = sum(1 for iid in bv if bv[iid]["candidates"][0].get("extracted_key") == recs[iid]["candidates"][0].get("extracted_key"))
            eq_seed = sum(1 for iid in bv if bv[iid]["candidates"][0].get("seed") == recs[iid]["candidates"][0].get("seed"))
            c0_cmp[arm] = {
                "n": n,
                "same_seed": eq_seed,
                "exact_c0_text": eq_txt,
                "exact_c0_text_rate": round(eq_txt / max(1, n), 4),
                "exact_c0_key": eq_key,
                "exact_c0_key_rate": round(eq_key / max(1, n), 4),
            }
        summ = json.loads((mdir / f"live_conditional_summary_{model}.json").read_text(encoding="utf-8"))
        hf_job = s1_op["models"][model]["hf_job"]
        arm_wall_sum = round(sum(float(a["actual_batch_wall_seconds"]) for a in summ["arms"].values()), 3)
        arm_gpu_usd_sum = round(sum(float(a["measured_gpu_usd_from_actual_batch_wall"]) for a in summ["arms"].values()), 5)
        logged_sbx_s = round(sum(float(a["sandbox_wall_seconds"]) for a in summ["arms"].values()), 3)
        logged_sbx_usd = round(sum(float(a["sandbox_estimated_usd"]) for a in summ["arms"].values()), 5)
        idle_mr_s = float(summ["arms"]["live_matched_random"]["actual_batch_wall_seconds"])
        # Sandbox rate = $0.08656/hr (1 vCPU + 1 GiB)
        rate_per_s = (logged_sbx_usd / logged_sbx_s) if logged_sbx_s > 0 else (0.08656 / 3600.0)
        true_open_sbx_s = round(logged_sbx_s + idle_mr_s, 3)
        true_open_sbx_usd = round(true_open_sbx_s * rate_per_s, 5)
        logged_sbx_total_usd += logged_sbx_usd
        true_open_sbx_total_usd += true_open_sbx_usd
        mrv_errs = sum(
            1 for r in arms["live_matched_random_verified"].values() for c in r["candidates"] if c.get("verifier_status") == "error"
        )
        s1_audit["models"][model] = {
            "c0_identity_vs_live_balanced_verified": c0_cmp,
            "mrv_verifier_error_candidates": mrv_errs,
            "hf_running_seconds": hf_job["running_secs"],
            "hf_total_seconds": hf_job["total_secs"],
            "hf_settled_usd_running": hf_job["settled_hf_usd_running"],
            "hf_settled_usd_total": hf_job["settled_hf_usd_total"],
            "cold_startup_seconds": summ["cold_startup_seconds"],
            "warmup_wall_seconds": summ["warmup_wall_seconds"],
            "sum_6_arm_actual_batch_wall_seconds": arm_wall_sum,
            "sum_6_arm_batch_attributed_gpu_usd": arm_gpu_usd_sum,
            "logged_verified_arms_sandbox_wall_seconds": logged_sbx_s,
            "logged_verified_arms_sandbox_usd": logged_sbx_usd,
            "unlogged_idle_matched_random_sandbox_seconds": round(idle_mr_s, 3),
            "true_open_session_sandbox_wall_seconds": true_open_sbx_s,
            "true_open_session_sandbox_usd": true_open_sbx_usd,
        }
    s1_audit["logged_sandbox_total_usd"] = round(logged_sbx_total_usd, 5)
    s1_audit["true_open_session_sandbox_total_usd"] = round(true_open_sbx_total_usd, 5)
    s1_audit["unlogged_idle_sandbox_delta_usd"] = round(true_open_sbx_total_usd - logged_sbx_total_usd, 5)

    # --- 2. S2 Blind Confidence Distribution & Saturation Audit ---
    s2_audit: dict[str, Any] = {"models": {}}
    for model in MODELS:
        p = artifacts_root / "s2" / model / f"gi2_k3_{model}.jsonl"
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        c0s = [r["candidates"][0] for r in rows]
        valid = [c for c in c0s if c.get("confidence_valid") and c.get("p_opt_chosen") is not None]
        ps = [float(c["p_opt_chosen"]) for c in valid]
        raws = [float(c["p_opt_raw"]) for c in valid if c.get("p_opt_raw") is not None]
        margins = [float(c["opt_margin"]) for c in valid if c.get("opt_margin") is not None]
        ents = [float(c["opt_entropy"]) for c in valid if c.get("opt_entropy") is not None]
        ans_lps = [float(c["answer_span_mean_lp"]) for c in valid if c.get("answer_span_mean_lp") is not None]
        seq_lps = [float(c["seq_mean_lp"]) for c in valid if c.get("seq_mean_lp") is not None]
        missing_reasons = Counter(str(c.get("missing_confidence_reason") or "unknown") for c in c0s if not c.get("confidence_valid"))
        # Count adaptive_core probability/margin escalations among confidence-valid c0s
        prob_esc = sum(1 for c in valid if float(c["p_opt_chosen"]) < 0.75 or float(c.get("opt_margin") or 0.0) < 0.35)
        in_bin9 = sum(1 for x in ps if x >= 0.90)
        eq1 = sum(1 for x in ps if x == 1.0)
        ent0 = sum(1 for x in ents if x == 0.0)
        s2_audit["models"][model] = {
            "n_items": len(c0s),
            "c0_confidence_valid": len(valid),
            "c0_confidence_missing": len(c0s) - len(valid),
            "missing_reasons": dict(missing_reasons),
            "p_opt_chosen_min": round(min(ps), 6),
            "p_opt_chosen_median": round(statistics.median(ps), 6),
            "p_opt_chosen_mean": round(statistics.mean(ps), 6),
            "p_opt_chosen_exact_1_0_count": eq1,
            "p_opt_chosen_exact_1_0_rate": round(eq1 / max(1, len(ps)), 4),
            "p_opt_chosen_in_bin9_ge_0_9_count": in_bin9,
            "p_opt_chosen_in_bin9_rate": round(in_bin9 / max(1, len(ps)), 4),
            "valid_c0_triggering_prob_or_margin_escalation": prob_esc,
            "p_opt_raw_min": round(min(raws), 5),
            "p_opt_raw_median": round(statistics.median(raws), 5),
            "p_opt_raw_mean": round(statistics.mean(raws), 5),
            "p_opt_raw_lt_0_9_count": sum(1 for x in raws if x < 0.9),
            "opt_margin_min": round(min(margins), 6),
            "opt_margin_mean": round(statistics.mean(margins), 6),
            "opt_entropy_exact_0_count": ent0,
            "opt_entropy_mean": round(statistics.mean(ents), 6),
            "opt_entropy_max": round(max(ents), 6),
            "answer_span_mean_lp_median": round(statistics.median(ans_lps), 5) if ans_lps else None,
            "seq_mean_lp_median": round(statistics.median(seq_lps), 5) if seq_lps else None,
        }

    # --- 3. S5a Blind BFCL Native Format & Repair Trigger Audit ---
    s5a_audit: dict[str, Any] = {
        "root_cause_of_native_format_rate_zero": (
            "Key-name mismatch bug: evaluation/general_retention.py::score_bfcl() emits 'structural_format' "
            "per item (and 'structural_format_rate' top-level), never 'native_format'; "
            "scripts/edgethink/s5a_if_bfcl_runner.py:380,400 reads x.get('native_format') -> always None -> 0.0."
        ),
        "models": {},
    }
    for model in MODELS:
        mdir = artifacts_root / "s5a" / model
        mres: dict[str, Any] = {}
        for mode in ("standalone", "fast_core", "uniform_k3"):
            p = mdir / f"s5a_{model}_{mode}.jsonl"
            bf_rows = [
                r
                for r in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
                if r.get("domain") == "bfcl"
            ]
            n = len(bf_rows)
            mode_ok = malformed = json_fb = native_calls_emitted = total_calls_emitted = struct_ok = 0
            by_cat_struct: Counter[str] = Counter()
            by_cat_n: Counter[str] = Counter()
            repair_reasons: Counter[str] = Counter()
            for r in bf_rows:
                cat = str(r.get("bfcl_category") or "unknown")
                by_cat_n[cat] += 1
                mr = split_thinking_response(str(r["chosen_text"]), thinking=True)
                if mr.mode_compliant:
                    mode_ok += 1
                parsed = parse_gemma4_tool_calls(mr.response)
                if parsed.malformed:
                    malformed += 1
                if parsed.used_json_fallback:
                    json_fb += 1
                if parsed.calls:
                    total_calls_emitted += 1
                    if parsed.native_format:
                        native_calls_emitted += 1
                expects_call = cat != "irrelevance"
                if expects_call:
                    s_ok = bool(mr.mode_compliant and parsed.native_format and not parsed.malformed)
                else:
                    s_ok = bool(mr.mode_compliant and mr.response is not None and not parsed.calls and not parsed.malformed)
                if s_ok:
                    struct_ok += 1
                    by_cat_struct[cat] += 1
                if r.get("repair_triggered"):
                    # Inspect c0 violation reasons
                    c0_v = (r.get("c0_violations") or [])
                    if c0_v:
                        for v in c0_v:
                            repair_reasons[str(v)] += 1
                    else:
                        # Re-check standalone c0 text compliance if c0_violations not stored
                        repair_reasons["thinking_mode_non_compliant_or_empty_inferred"] += 1
            mres[mode] = {
                "n_bfcl": n,
                "mode_compliant": mode_ok,
                "malformed_count": malformed,
                "json_fallback_count": json_fb,
                "items_emitting_tool_calls": total_calls_emitted,
                "emitted_calls_native_gemma4_count": native_calls_emitted,
                "emitted_calls_native_gemma4_rate": round(native_calls_emitted / max(1, total_calls_emitted), 4),
                "true_structural_format_count": struct_ok,
                "true_structural_format_rate": round(struct_ok / max(1, n), 4),
                "true_structural_format_by_category": {
                    cat: round(by_cat_struct[cat] / max(1, by_cat_n[cat]), 4) for cat in ("simple", "multiple", "irrelevance")
                },
                "bfcl_repairs_triggered": sum(1 for r in bf_rows if r.get("repair_triggered")),
                "repair_reasons": dict(repair_reasons),
            }
        # Also verify exact violation reason on standalone c0 for repaired BFCL items
        st_by_id = {
            r["id"]: r
            for r in (json.loads(l) for l in (mdir / f"s5a_{model}_standalone.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
            if r.get("domain") == "bfcl"
        }
        fc_rows = [
            r
            for r in (json.loads(l) for l in (mdir / f"s5a_{model}_fast_core.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
            if r.get("domain") == "bfcl" and r.get("repair_triggered")
        ]
        exact_rep_cause: Counter[str] = Counter()
        for r in fc_rows:
            st_txt = str(st_by_id[r["id"]]["chosen_text"])
            mr0 = split_thinking_response(st_txt, thinking=True)
            if not mr0.mode_compliant:
                exact_rep_cause["thinking_mode_non_compliant_or_empty"] += 1
            else:
                exact_rep_cause["other_tool_schema_or_syntax"] += 1
        mres["fast_core_bfcl_repair_root_causes"] = dict(exact_rep_cause)
        s5a_audit["models"][model] = mres

    # --- 4. S4 Blind Format Gap & TheoremQA Float Regex Mangling Audit ---
    s4_audit: dict[str, Any] = {"models": {}}
    for model in MODELS:
        p = artifacts_root / "s4" / model / f"s4_k5_{model}.jsonl"
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        c0_valid = c0_trunc = c0_compliant_unboxed = c0_noncomp_untrunc = 0
        c0_lp_lt_m025 = 0
        tqa_float_valid = tqa_float_mangled = tqa_float_parse_fail = 0
        mangled_examples: list[dict[str, str]] = []
        for r in rows:
            c0 = r["candidates"][0]
            if c0.get("valid_format"):
                c0_valid += 1
                if c0.get("confidence_valid") and c0.get("boxed_span_mean_lp") is not None and float(c0["boxed_span_mean_lp"]) < -0.25:
                    c0_lp_lt_m025 += 1
            elif c0.get("truncated"):
                c0_trunc += 1
            elif c0.get("mode_compliant"):
                c0_compliant_unboxed += 1
            else:
                c0_noncomp_untrunc += 1

            if r.get("answer_type") == "theoremqa_float":
                for c in r["candidates"]:
                    if not c.get("valid_format"):
                        continue
                    tqa_float_valid += 1
                    boxed = str(c.get("extracted_boxed") or "")
                    b_clean = re.sub(r"[^\d.eE+-]", "", boxed.replace(",", ""))
                    # Check if boxed contains fraction/symbolic operators mangled by stripping
                    has_frac_or_sym = bool(re.search(r"\\frac|/|\\pi|\\sqrt|\\log|\\ln", boxed))
                    try:
                        val = float(b_clean)
                        if has_frac_or_sym:
                            tqa_float_mangled += 1
                            if len(mangled_examples) < 5:
                                mangled_examples.append({"id": str(r["id"]), "boxed": boxed, "regex_mangled_float": str(val)})
                    except ValueError:
                        tqa_float_parse_fail += 1
        s4_audit["models"][model] = {
            "n_items": len(rows),
            "c0_valid_boxed": c0_valid,
            "c0_truncated": c0_trunc,
            "c0_compliant_unboxed": c0_compliant_unboxed,
            "c0_noncompliant_untruncated": c0_noncomp_untrunc,
            "c0_valid_with_boxed_lp_lt_minus_0_25": c0_lp_lt_m025,
            "theoremqa_float_valid_candidates": tqa_float_valid,
            "theoremqa_float_regex_mangled_candidates": tqa_float_mangled,
            "theoremqa_float_regex_parse_fail_candidates": tqa_float_parse_fail,
            "theoremqa_float_mangled_examples_blind": mangled_examples,
        }

    return {
        "schema": "edgethink.supp_reporting_audit_addendum.v1",
        "gold_accessed": False,
        "s1": s1_audit,
        "s2": s2_audit,
        "s5a": s5a_audit,
        "s4": s4_audit,
    }


def score_s1_paired_contrasts(
    *,
    gold_items: Sequence[Mapping[str, Any]],
    records_dir: Path,
    arm_id: str,
    arm_pairs: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Owner-side aggregate-only paired accuracy contrasts across S1 / S1-R arms (zero gold printed)."""
    gold_by_id = {str(it["id"]): it for it in gold_items}
    loaded: dict[str, dict[str, dict[str, Any]]] = {}
    for a, b in arm_pairs:
        for nm in (a, b):
            if nm not in loaded:
                p = records_dir / f"live_records_{arm_id}_{nm}.jsonl"
                if not p.is_file():
                    continue
                loaded[nm] = {
                    str(r["id"]): r
                    for r in (json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
                }

    contrasts: dict[str, Any] = {}
    for arm_a, arm_b in arm_pairs:
        if arm_a not in loaded or arm_b not in loaded:
            continue
        ids = sorted(set(loaded[arm_a].keys()) & set(loaded[arm_b].keys()))
        ok_a = [int(eval_suite.grade_suite_item(gold_by_id[iid], str(loaded[arm_a][iid]["chosen_text"]))["strict_correct"]) for iid in ids]
        ok_b = [int(eval_suite.grade_suite_item(gold_by_id[iid], str(loaded[arm_b][iid]["chosen_text"]))["strict_correct"]) for iid in ids]
        eq_c0 = sum(
            1
            for iid in ids
            if loaded[arm_a][iid]["candidates"][0]["text"] == loaded[arm_b][iid]["candidates"][0]["text"]
        )
        by_domain: dict[str, Any] = {}
        for dom in ("math", "stem", "ifeval", "tool"):
            d_idx = [i for i, iid in enumerate(ids) if str(gold_by_id[iid]["domain"]) == dom]
            if d_idx:
                by_domain[dom] = _paired_bootstrap_pp([ok_a[i] for i in d_idx], [ok_b[i] for i in d_idx])
        contrasts[f"{arm_b}_vs_{arm_a}"] = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "exact_c0_text_match_count": eq_c0,
            "exact_c0_text_match_rate": round(eq_c0 / max(1, len(ids)), 4),
            "overall": _paired_bootstrap_pp(ok_a, ok_b),
            "by_domain": by_domain,
        }
    return {
        "schema": "edgethink.s1_paired_contrasts.v1",
        "arm_id": arm_id,
        "gold_or_prompts_exposed": False,
        "contrasts": contrasts,
    }


def score_s2_calibration_diagnostics(
    *,
    owner_gold: Sequence[Mapping[str, Any]],
    pool_jsonl: Path,
    arm_id: str,
) -> dict[str, Any]:
    """Owner-side aggregate-only S2 error-discrimination & calibration audit across confidence signals."""
    gold_by_id = {str(g["id"]): str(g["answer"]).strip().upper() for g in owner_gold}
    rows = [json.loads(l) for l in pool_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    signals: dict[str, tuple[list[float], list[int]]] = defaultdict(lambda: ([], []))
    valid_labels: list[int] = []
    missing_labels: list[int] = []
    for r in rows:
        iid = str(r["id"])
        g_ans = gold_by_id[iid]
        c0 = r["candidates"][0]
        ok = int(str(c0.get("extracted_letter") or "").strip().upper() == g_ans)
        if c0.get("confidence_valid"):
            valid_labels.append(ok)
            for key in ("p_opt_chosen", "p_opt_raw", "opt_margin", "answer_span_mean_lp", "seq_mean_lp"):
                if c0.get(key) is not None:
                    signals[key][0].append(float(c0[key]))
                    signals[key][1].append(ok)
            if c0.get("opt_entropy") is not None:
                # Negate entropy so higher = more confident
                signals["neg_opt_entropy"][0].append(-float(c0["opt_entropy"]))
                signals["neg_opt_entropy"][1].append(ok)
        else:
            missing_labels.append(ok)

    sig_stats: dict[str, Any] = {}
    for name, (vals, labs) in signals.items():
        pos = [v for v, y in zip(vals, labs) if y == 1]
        neg = [v for v, y in zip(vals, labs) if y == 0]
        sig_stats[name] = {
            "n": len(vals),
            "auroc": _auroc(vals, labs),
            "mean_correct": round(statistics.mean(pos), 6) if pos else None,
            "mean_incorrect": round(statistics.mean(neg), 6) if neg else None,
            "median_correct": round(statistics.median(pos), 6) if pos else None,
            "median_incorrect": round(statistics.median(neg), 6) if neg else None,
        }
    return {
        "schema": "edgethink.s2_calibration_diagnostics.v1",
        "arm_id": arm_id,
        "gold_or_prompts_exposed": False,
        "c0_valid_n": len(valid_labels),
        "c0_valid_accuracy": round(sum(valid_labels) / max(1, len(valid_labels)), 4),
        "c0_valid_error_rate_equals_saturated_ece_brier": round(1.0 - sum(valid_labels) / max(1, len(valid_labels)), 4),
        "c0_missing_n": len(missing_labels),
        "c0_missing_accuracy": round(sum(missing_labels) / max(1, len(missing_labels)), 4),
        "signal_error_discrimination": sig_stats,
    }


class _SafeParseRejected(Exception):
    """Input expression is outside the safe numeric grammar or safety limits."""


_SAFE_MAX_EXPR_LEN = 200
_SAFE_MAX_AST_NODES = 128
_SAFE_MAX_DEPTH = 32
_SAFE_MAX_EXPONENT_DIGITS = 4
_SAFE_MAX_ABS_EXP = 1000.0
_SAFE_FORBIDDEN_SUBSTRINGS = (
    "__",
    "import",
    "lambda",
    "eval",
    "exec",
    "open",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "builtins",
    "class",
    "subclasses",
    "os.",
    "sys.",
)
_SAFE_PLAIN_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_SAFE_SCI_NUM_RE = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_SAFE_LETTERS_RE = re.compile(r"[A-Za-z]+")
_SAFE_COMMAND_RE = re.compile(r"\\([A-Za-z]+)")
_SAFE_LEFT_RIGHT_RE = re.compile(r"\\(?:left|right|bigl?|bigr?|Bigl?|Bigr?|biggl?|biggr?|Biggl?|Biggr?|displaystyle|textstyle)(?![A-Za-z])")
_SAFE_SPACING_RE = re.compile(r"\\(?:!|,|;|:| |quad|qquad)")
_SAFE_GROUPING_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")

_SAFE_FUNC_MAP: dict[str, str] = {
    "sqrt": "sqrt",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "arcsin": "asin",
    "asin": "asin",
    "arccos": "acos",
    "acos": "acos",
    "arctan": "atan",
    "atan": "atan",
    "log": "log",
    "ln": "log",
    "log10": "log10",
    "log2": "log2",
    "exp": "exp",
    "abs": "abs",
}
_SAFE_CONST_VALUES: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}
_SAFE_OP_COMMANDS: dict[str, str] = {
    "cdot": "*",
    "times": "*",
    "div": "/",
}
_SAFE_KNOWN_COMMANDS = {"frac", "sqrt", *_SAFE_FUNC_MAP, "pi", *_SAFE_OP_COMMANDS}
_SAFE_SPLITTABLE_COMMANDS = sorted({"pi", *_SAFE_OP_COMMANDS}, key=len, reverse=True)


def _safe_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise _SafeParseRejected("unbalanced delimiter")


def _safe_read_arg(text: str, idx: int) -> tuple[str, int]:
    if idx >= len(text):
        raise _SafeParseRejected("missing command argument")
    if text[idx] == "{":
        close = _safe_matching_delim(text, idx, "{", "}")
        return text[idx + 1 : close], close + 1
    if text[idx].isalnum():
        return text[idx], idx + 1
    raise _SafeParseRejected("unsupported command argument")


def _safe_read_func_arg(text: str, idx: int) -> tuple[str, int]:
    if idx >= len(text):
        raise _SafeParseRejected("missing function argument")
    if text[idx] == "(":
        close = _safe_matching_delim(text, idx, "(", ")")
        return text[idx + 1 : close], close + 1
    if text[idx] == "{":
        close = _safe_matching_delim(text, idx, "{", "}")
        return text[idx + 1 : close], close + 1
    raise _SafeParseRejected("function requires parenthesized or braced argument")


def _safe_latex_to_arith(text: str, *, depth: int = 0) -> str:
    """Translate a strict numeric LaTeX subset into a pure arithmetic Python expression.

    Rejects free variables, unknown words/commands, chained/oversized exponents,
    and any syntax outside pure scalar numeric expressions.
    """
    if depth > 16:
        raise _SafeParseRejected("recursion depth exceeded")
    out: list[str] = []
    after_operand = False
    after_number = False
    after_exponent = False
    paren_depth = 0

    def _emit_operand(piece: str) -> None:
        nonlocal after_operand
        if after_operand:
            out.append("*")
        out.append(piece)
        after_operand = True

    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        was_number, was_exponent = after_number, after_exponent
        after_number = after_exponent = False

        m_num = _SAFE_SCI_NUM_RE.match(text, i)
        if m_num:
            _emit_operand(m_num.group())
            after_number = True
            i = m_num.end()
        elif ch.isalpha():
            if not ch.isascii():
                raise _SafeParseRejected("non-ASCII identifier")
            run = _SAFE_LETTERS_RE.match(text, i).group()
            i += len(run)
            if run == "log" and i < n and text[i] == "_":
                base_raw, i = _safe_read_arg(text, i + 1)
                while i < n and text[i].isspace():
                    i += 1
                arg_raw, i = _safe_read_func_arg(text, i)
                base_py = _safe_latex_to_arith(base_raw, depth=depth + 1)
                arg_py = _safe_latex_to_arith(arg_raw, depth=depth + 1)
                _emit_operand(f"(log({arg_py})/log({base_py}))")
            elif run in _SAFE_FUNC_MAP:
                while i < n and text[i].isspace():
                    i += 1
                arg_raw, i = _safe_read_func_arg(text, i)
                arg_py = _safe_latex_to_arith(arg_raw, depth=depth + 1)
                _emit_operand(f"{_SAFE_FUNC_MAP[run]}({arg_py})")
            elif run in _SAFE_CONST_VALUES:
                _emit_operand(run)
            else:
                raise _SafeParseRejected(f"disallowed identifier {run!r}")
        elif ch == "\\":
            m_cmd = _SAFE_COMMAND_RE.match(text, i)
            if not m_cmd:
                raise _SafeParseRejected("unsupported escape")
            name = m_cmd.group(1)
            i = m_cmd.end()
            if name not in _SAFE_KNOWN_COMMANDS:
                for known in _SAFE_SPLITTABLE_COMMANDS:
                    if name.startswith(known):
                        name = known
                        i = m_cmd.start() + 1 + len(known)
                        break
            if name == "frac":
                if was_number:
                    raise _SafeParseRejected("ambiguous mixed number")
                while i < n and text[i].isspace():
                    i += 1
                num_raw, i = _safe_read_arg(text, i)
                while i < n and text[i].isspace():
                    i += 1
                den_raw, i = _safe_read_arg(text, i)
                num_py = _safe_latex_to_arith(num_raw, depth=depth + 1)
                den_py = _safe_latex_to_arith(den_raw, depth=depth + 1)
                _emit_operand(f"(({num_py})/({den_py}))")
            elif name == "sqrt":
                root_py = "2"
                while i < n and text[i].isspace():
                    i += 1
                if i < n and text[i] == "[":
                    close = _safe_matching_delim(text, i, "[", "]")
                    root_py = _safe_latex_to_arith(text[i + 1 : close], depth=depth + 1)
                    i = close + 1
                    while i < n and text[i].isspace():
                        i += 1
                rad_raw, i = _safe_read_arg(text, i)
                rad_py = _safe_latex_to_arith(rad_raw, depth=depth + 1)
                _emit_operand(f"(({rad_py})**(1/({root_py})))")
            elif name == "log" and i < n and text[i] == "_":
                base_raw, i = _safe_read_arg(text, i + 1)
                while i < n and text[i].isspace():
                    i += 1
                arg_raw, i = _safe_read_func_arg(text, i)
                base_py = _safe_latex_to_arith(base_raw, depth=depth + 1)
                arg_py = _safe_latex_to_arith(arg_raw, depth=depth + 1)
                _emit_operand(f"(log({arg_py})/log({base_py}))")
            elif name in _SAFE_FUNC_MAP:
                while i < n and text[i].isspace():
                    i += 1
                arg_raw, i = _safe_read_func_arg(text, i)
                arg_py = _safe_latex_to_arith(arg_raw, depth=depth + 1)
                _emit_operand(f"{_SAFE_FUNC_MAP[name]}({arg_py})")
            elif name == "pi":
                _emit_operand("pi")
            elif name in _SAFE_OP_COMMANDS:
                out.append(_SAFE_OP_COMMANDS[name])
                after_operand = False
            else:
                raise _SafeParseRejected(f"unsupported LaTeX command \\{name}")
        elif ch == "{":
            close = _safe_matching_delim(text, i, "{", "}")
            inner_py = _safe_latex_to_arith(text[i + 1 : close], depth=depth + 1)
            _emit_operand(f"({inner_py})")
            i = close + 1
        elif ch == "^":
            if not after_operand or was_exponent:
                raise _SafeParseRejected("dangling or chained exponent")
            exp_start = i + 1
            was_braced = exp_start < n and text[exp_start] == "{"
            exp_raw, i = _safe_read_arg(text, exp_start)
            if (not was_braced) and i < n and text[i].isdigit():
                raise _SafeParseRejected("ambiguous unbraced multi-digit exponent")
            exp_py = _safe_latex_to_arith(exp_raw, depth=depth + 1)
            if "**" in exp_py or sum(c.isdigit() for c in exp_py) > _SAFE_MAX_EXPONENT_DIGITS:
                raise _SafeParseRejected("nested or oversized exponent")
            out.append(f"**({exp_py})")
            after_exponent = True
        elif ch == "(":
            paren_depth += 1
            if paren_depth > 16:
                raise _SafeParseRejected("parenthesis nesting limit")
            if after_operand:
                out.append("*")
            out.append("(")
            after_operand = False
            i += 1
        elif ch == ")":
            paren_depth -= 1
            if paren_depth < 0:
                raise _SafeParseRejected("unbalanced closing parenthesis")
            out.append(")")
            after_operand = True
            i += 1
        elif ch in "+-*/":
            out.append(ch)
            after_operand = False
            i += 1
        else:
            raise _SafeParseRejected(f"disallowed character {ch!r}")

    if not out:
        raise _SafeParseRejected("empty expression")
    return "".join(out)


def _eval_safe_math_func(name: str, x: float) -> float:
    if name == "sqrt":
        if x < 0.0:
            raise _SafeParseRejected("sqrt domain")
        return math.sqrt(x)
    if name == "sin":
        return math.sin(x)
    if name == "cos":
        return math.cos(x)
    if name == "tan":
        return math.tan(x)
    if name == "asin":
        if x < -1.0 or x > 1.0:
            raise _SafeParseRejected("asin domain")
        return math.asin(x)
    if name == "acos":
        if x < -1.0 or x > 1.0:
            raise _SafeParseRejected("acos domain")
        return math.acos(x)
    if name == "atan":
        return math.atan(x)
    if name == "log":
        if x <= 0.0:
            raise _SafeParseRejected("log domain")
        return math.log(x)
    if name == "log10":
        if x <= 0.0:
            raise _SafeParseRejected("log10 domain")
        return math.log10(x)
    if name == "log2":
        if x <= 0.0:
            raise _SafeParseRejected("log2 domain")
        return math.log2(x)
    if name == "exp":
        if x > 709.0:
            raise _SafeParseRejected("exp overflow")
        return math.exp(x)
    if name == "abs":
        return abs(x)
    raise _SafeParseRejected(f"disallowed function {name!r}")


def _eval_safe_ast_node(node: ast.AST, *, depth: int = 0) -> float:
    if depth > _SAFE_MAX_DEPTH:
        raise _SafeParseRejected("AST depth limit")
    if isinstance(node, ast.Expression):
        return _eval_safe_ast_node(node.body, depth=depth + 1)
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):
            raise _SafeParseRejected("non-numeric constant")
        val = float(node.value)
        if not math.isfinite(val):
            raise _SafeParseRejected("non-finite constant")
        return val
    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONST_VALUES:
            return _SAFE_CONST_VALUES[node.id]
        raise _SafeParseRejected(f"disallowed name {node.id!r}")
    if isinstance(node, ast.UnaryOp):
        operand = _eval_safe_ast_node(node.operand, depth=depth + 1)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise _SafeParseRejected("disallowed unary operator")
    if isinstance(node, ast.BinOp):
        left = _eval_safe_ast_node(node.left, depth=depth + 1)
        right = _eval_safe_ast_node(node.right, depth=depth + 1)
        if isinstance(node.op, ast.Add):
            res = left + right
        elif isinstance(node.op, ast.Sub):
            res = left - right
        elif isinstance(node.op, ast.Mult):
            res = left * right
        elif isinstance(node.op, ast.Div):
            if right == 0.0:
                raise _SafeParseRejected("division by zero")
            res = left / right
        elif isinstance(node.op, ast.Pow):
            if abs(right) > _SAFE_MAX_ABS_EXP:
                raise _SafeParseRejected("exponent magnitude limit")
            if left == 0.0 and right < 0.0:
                raise _SafeParseRejected("zero to negative power")
            if left < 0.0 and not float(right).is_integer():
                raise _SafeParseRejected("complex power rejected")
            try:
                res = math.pow(left, right)
            except (OverflowError, ValueError) as exc:
                raise _SafeParseRejected("power overflow/domain") from exc
        else:
            raise _SafeParseRejected("disallowed binary operator")
        if not math.isfinite(res):
            raise _SafeParseRejected("non-finite result")
        return res
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords or len(node.args) != 1:
            raise _SafeParseRejected("disallowed call form")
        arg_val = _eval_safe_ast_node(node.args[0], depth=depth + 1)
        res = _eval_safe_math_func(node.func.id, arg_val)
        if not math.isfinite(res):
            raise _SafeParseRejected("non-finite function result")
        return res
    raise _SafeParseRejected(f"disallowed AST node {type(node).__name__}")


def safe_eval_numeric_boxed(boxed: Optional[str]) -> Optional[float]:
    """Safely evaluate a scalar numeric/LaTeX boxed answer without ``eval`` or ``sympify``.

    Defense-in-depth invariants:
    - Never calls ``eval``, ``exec``, ``sympy.sympify``, ``parse_expr``, or ``parse_latex``.
    - Enforces strict character/length limits, explicit LaTeX grammar allowlist,
      ``ast.parse(..., mode='eval')`` structural node allowlist, bounded AST size/depth,
      and O(1) float64 ``math.pow`` bounds (no bigint DoS).
    - Returns ``None`` cleanly on free-variable expressions, non-numeric text, malformed
      syntax, domain errors, or hostile payloads.
    """
    if boxed is None or not isinstance(boxed, str):
        return None
    s = boxed.strip()
    if not s or len(s) > _SAFE_MAX_EXPR_LEN:
        return None
    if any(ch in s for ch in ("\n", "\r", "\t", "'", '"', "`", ";", ":", "=", "<", ">")):
        return None
    low = s.lower()
    if any(tok in low for tok in _SAFE_FORBIDDEN_SUBSTRINGS):
        return None

    s = (
        s.replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u00d7", "*")
        .replace("\u00b7", "*")
        .replace("\u00f7", "/")
        .replace("\u03c0", "\\pi")
    )
    s = s.replace("$", "")
    s = _SAFE_LEFT_RIGHT_RE.sub("", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = _SAFE_SPACING_RE.sub("", s)
    s = s.strip().rstrip(".")
    s = _SAFE_GROUPING_COMMA_RE.sub("", s)
    if not s or "," in s:
        return None

    if _SAFE_PLAIN_FLOAT_RE.fullmatch(s):
        try:
            val = float(s)
            return val if math.isfinite(val) else None
        except ValueError:
            return None

    try:
        arith = _safe_latex_to_arith(s)
        tree = ast.parse(arith, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > _SAFE_MAX_AST_NODES:
            return None
        val = _eval_safe_ast_node(tree)
        return val if math.isfinite(val) else None
    except (_SafeParseRejected, SyntaxError, RecursionError, OverflowError, ValueError, ZeroDivisionError):
        return None


def _extract_s4_gold_answer(gold_item: Mapping[str, Any]) -> str:
    """Validate canonical S4 owner-gold schema (``gold_answer``) fail-loud."""
    iid = str(gold_item.get("id") or "<missing_id>")
    if "gold_answer" not in gold_item:
        raise ValueError(
            f"S4 owner gold record {iid!r} missing required canonical field 'gold_answer' "
            f"(available keys: {sorted(gold_item.keys())})"
        )
    raw = gold_item["gold_answer"]
    if raw is None or not str(raw).strip():
        raise ValueError(f"S4 owner gold record {iid!r} has empty/None 'gold_answer'")
    return str(raw).strip()


def _grade_s4_candidate_sensitivity(
    cand: Mapping[str, Any],
    gold_item: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare exact, frozen-regex-tol, safe-numeric-frozen-tol, and safe-numeric-rel1pct grading."""
    gold_str = _extract_s4_gold_answer(gold_item)
    atype = str(gold_item.get("answer_type") or "exact_sympy")
    text = str(cand.get("text") or "")
    boxed = cand.get("extracted_boxed")
    valid = bool(cand.get("valid_format") and boxed is not None and str(boxed).strip() != "")

    strict_exact = bool(valid and answers_match(str(boxed), gold_str))
    strict_frozen = strict_exact
    strict_safe_frozen_tol = strict_exact
    strict_safe_rel1pct = strict_exact
    safe_parseable = False
    frozen_regex_mangled = False
    frozen_only_fp = False
    safe_rescue = False

    if valid and atype == "theoremqa_float":
        try:
            g_val = float(gold_str)
            if not math.isfinite(g_val):
                g_val = None
        except ValueError:
            g_val = None
        sv = safe_eval_numeric_boxed(str(boxed))
        safe_parseable = sv is not None
        if g_val is not None:
            tol_frozen = max(1e-2, 1e-2 * abs(g_val))
            tol_rel1pct = max(1e-6, 1e-2 * abs(g_val))
            if not strict_exact:
                b_clean = re.sub(r"[^\d.eE+-]", "", str(boxed).replace(",", ""))
                try:
                    b_val = float(b_clean)
                    if math.isfinite(b_val) and abs(b_val - g_val) <= tol_frozen:
                        strict_frozen = True
                except ValueError:
                    pass
                if sv is not None:
                    if abs(sv - g_val) <= tol_frozen:
                        strict_safe_frozen_tol = True
                    if abs(sv - g_val) <= tol_rel1pct:
                        strict_safe_rel1pct = True
            has_frac_or_sym = bool(re.search(r"\\frac|/|\\pi|\\sqrt|\\log|\\ln", str(boxed)))
            if has_frac_or_sym:
                b_clean = re.sub(r"[^\d.eE+-]", "", str(boxed).replace(",", ""))
                try:
                    float(b_clean)
                    frozen_regex_mangled = True
                except ValueError:
                    pass
            frozen_only_fp = bool(strict_frozen and not strict_safe_frozen_tol)
            safe_rescue = bool(strict_safe_frozen_tol and not strict_frozen)

    unboxed_ok = unboxed_audit.relaxed_match(text, gold_str) is not None
    return {
        "strict_exact": strict_exact,
        "strict_frozen": strict_frozen,
        "strict_safe_frozen_tol": strict_safe_frozen_tol,
        "strict_safe_rel1pct": strict_safe_rel1pct,
        "relaxed_frozen": bool(strict_frozen or unboxed_ok),
        "relaxed_safe_frozen_tol": bool(strict_safe_frozen_tol or unboxed_ok),
        "relaxed_safe_rel1pct": bool(strict_safe_rel1pct or unboxed_ok),
        "valid_format": valid,
        "safe_parseable": safe_parseable,
        "frozen_regex_mangled": frozen_regex_mangled,
        "frozen_only_false_positive": frozen_only_fp,
        "safe_numeric_rescue": safe_rescue,
    }


def _summarize_s4_sensitivity_slice(item_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate frozen vs safe-numeric policy accuracies without exposing any gold values."""
    m = len(item_rows)
    if m == 0:
        return {"n_items": 0}
    policy_specs = (
        ("standalone_k1_exact_no_tqa_tol", "k1_exact", "k1_exact", "k1_exact"),
        ("standalone_k1_strict", "k1_frozen", "k1_safe", "k1_rel1pct"),
        ("standalone_k1_relaxed", "k1_rx_frozen", "k1_rx_safe", "k1_rx_rel1pct"),
        ("frozen_balanced_core_strict", "core_frozen", "core_safe", "core_rel1pct"),
        ("adaptive_confidence_strict", "conf_frozen", "conf_safe", "conf_rel1pct"),
        ("uniform_k3_majority_strict", "k3_frozen", "k3_safe", "k3_rel1pct"),
        ("uniform_k5_majority_strict", "k5m_frozen", "k5m_safe", "k5m_rel1pct"),
        ("uniform_k5_majority_relaxed", "k5m_rx_frozen", "k5m_rx_safe", "k5m_rx_rel1pct"),
        ("uniform_k5_shortest_valid_strict", "k5s_frozen", "k5s_safe", "k5s_rel1pct"),
        ("uniform_k5_confidence_strict", "k5c_frozen", "k5c_safe", "k5c_rel1pct"),
        ("oracle_pass_at_3_strict", "op3_frozen", "op3_safe", "op3_rel1pct"),
        ("oracle_pass_at_5_strict", "op5_frozen", "op5_safe", "op5_rel1pct"),
        ("oracle_pass_at_5_relaxed", "op5_rx_frozen", "op5_rx_safe", "op5_rx_rel1pct"),
    )
    policies: dict[str, Any] = {}
    for pname, fk, sk, rk in policy_specs:
        f_ok = sum(int(r[fk]) for r in item_rows)
        s_ok = sum(int(r[sk]) for r in item_rows)
        r_ok = sum(int(r[rk]) for r in item_rows)
        rescued = sum(1 for r in item_rows if int(r[sk]) == 1 and int(r[fk]) == 0)
        lost = sum(1 for r in item_rows if int(r[sk]) == 0 and int(r[fk]) == 1)
        policies[pname] = {
            "frozen_correct": f_ok,
            "frozen_accuracy": round(f_ok / m, 4),
            "corrected_safe_frozen_tol_correct": s_ok,
            "corrected_safe_frozen_tol_accuracy": round(s_ok / m, 4),
            "delta_safe_minus_frozen_items": s_ok - f_ok,
            "delta_safe_minus_frozen_pp": round(100.0 * (s_ok - f_ok) / m, 2),
            "rescued_items": rescued,
            "lost_items": lost,
            "corrected_safe_rel1pct_correct": r_ok,
            "corrected_safe_rel1pct_accuracy": round(r_ok / m, 4),
            "delta_rel1pct_minus_frozen_items": r_ok - f_ok,
            "delta_rel1pct_minus_frozen_pp": round(100.0 * (r_ok - f_ok) / m, 2),
        }
    return {"n_items": m, "policies": policies}


def score_s4_theoremqa_float_sensitivity(
    *,
    owner_gold: Sequence[Mapping[str, Any]],
    pool_jsonl: Path,
    arm_id: str,
) -> dict[str, Any]:
    """Owner-side aggregate-only S4 sensitivity audit (subset, overall, and mislabeled-item).

    Uses canonical ``gold_answer`` schema from ``build_s4_advmath_holdout.py`` and
    ``s4_advmath_runner.py``; never modifies frozen reports or exposes gold values;
    uses zero-``eval`` AST-allowlisted ``safe_eval_numeric_boxed`` for float tolerance.
    """
    require_locked_math_grader()
    gold_by_id: dict[str, Mapping[str, Any]] = {}
    for g in owner_gold:
        iid = str(g.get("id") or "").strip()
        if not iid:
            raise ValueError("S4 owner gold record missing required 'id'")
        _extract_s4_gold_answer(g)  # Fail-loud on missing/empty gold_answer before any scoring
        if iid in gold_by_id:
            raise ValueError(f"Duplicate S4 owner gold ID: {iid!r}")
        gold_by_id[iid] = g

    rows = [json.loads(l) for l in pool_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    rec_by_id: dict[str, Mapping[str, Any]] = {}
    for r in rows:
        iid = str(r.get("id") or "").strip()
        if not iid:
            raise ValueError("S4 pool record missing required 'id'")
        if not r.get("candidates"):
            raise ValueError(f"S4 pool record {iid!r} missing non-empty 'candidates'")
        rec_by_id[iid] = r

    if set(gold_by_id.keys()) != set(rec_by_id.keys()):
        missing_in_gold = sorted(set(rec_by_id.keys()) - set(gold_by_id.keys()))[:5]
        missing_in_pool = sorted(set(gold_by_id.keys()) - set(rec_by_id.keys()))[:5]
        raise ValueError(
            f"S4 owner_gold and pool_jsonl ID sets do not match "
            f"(missing_in_gold={missing_in_gold}, missing_in_pool={missing_in_pool})"
        )

    item_rows: list[dict[str, Any]] = []
    tqa_cand_stats = {
        "n_candidates": 0,
        "valid_format_candidates": 0,
        "safe_numeric_parseable_candidates": 0,
        "unparseable_non_numeric_valid_candidates": 0,
        "frozen_regex_mangled_candidates": 0,
        "all_k5_exact_correct": 0,
        "all_k5_frozen_regex_tol_correct": 0,
        "all_k5_safe_numeric_frozen_tol_correct": 0,
        "all_k5_safe_numeric_rel1pct_correct": 0,
        "safe_numeric_rescued_candidates": 0,
        "frozen_only_false_positive_candidates": 0,
    }
    mislabeled_diag: Optional[dict[str, Any]] = None

    for g in owner_gold:
        iid = str(g["id"])
        rec = rec_by_id[iid]
        cands = rec["candidates"][:5]
        atype = str(g.get("answer_type") or rec.get("answer_type") or "exact_sympy")
        subset = str(g.get("source_subset") or rec.get("source_subset") or "unknown")

        # Blind selectors (exact frozen logic from s4_advmath_runner)
        _ck, core_pick, _ct = s4_runner._frozen_core_k_and_pick(cands)
        _fk, conf_pick, _ft = s4_runner._adaptive_conf_k_and_pick(cands)
        k3_pick = s4_runner._select_majority_shortest(cands[:3])
        k5m_pick = s4_runner._select_majority_shortest(cands)
        k5s_pick = s4_runner._select_shortest_valid(cands)
        k5c_pick = s4_runner._select_confidence_weighted(cands)

        c_grades = [_grade_s4_candidate_sensitivity(c, g) for c in cands]
        g_k1 = c_grades[0]
        g_core = _grade_s4_candidate_sensitivity(core_pick, g)
        g_conf = _grade_s4_candidate_sensitivity(conf_pick, g)
        g_k3 = _grade_s4_candidate_sensitivity(k3_pick, g)
        g_k5m = _grade_s4_candidate_sensitivity(k5m_pick, g)
        g_k5s = _grade_s4_candidate_sensitivity(k5s_pick, g)
        g_k5c = _grade_s4_candidate_sensitivity(k5c_pick, g)

        if atype == "theoremqa_float":
            for cg in c_grades:
                tqa_cand_stats["n_candidates"] += 1
                tqa_cand_stats["valid_format_candidates"] += int(cg["valid_format"])
                tqa_cand_stats["safe_numeric_parseable_candidates"] += int(cg["safe_parseable"])
                if cg["valid_format"] and not cg["safe_parseable"]:
                    tqa_cand_stats["unparseable_non_numeric_valid_candidates"] += 1
                tqa_cand_stats["frozen_regex_mangled_candidates"] += int(cg["frozen_regex_mangled"])
                tqa_cand_stats["all_k5_exact_correct"] += int(cg["strict_exact"])
                tqa_cand_stats["all_k5_frozen_regex_tol_correct"] += int(cg["strict_frozen"])
                tqa_cand_stats["all_k5_safe_numeric_frozen_tol_correct"] += int(cg["strict_safe_frozen_tol"])
                tqa_cand_stats["all_k5_safe_numeric_rel1pct_correct"] += int(cg["strict_safe_rel1pct"])
                tqa_cand_stats["safe_numeric_rescued_candidates"] += int(cg["safe_numeric_rescue"])
                tqa_cand_stats["frozen_only_false_positive_candidates"] += int(cg["frozen_only_false_positive"])

        row = {
            "id": iid,
            "source_subset": subset,
            "answer_type": atype,
            "k1_exact": int(g_k1["strict_exact"]),
            "k1_frozen": int(g_k1["strict_frozen"]),
            "k1_safe": int(g_k1["strict_safe_frozen_tol"]),
            "k1_rel1pct": int(g_k1["strict_safe_rel1pct"]),
            "k1_rx_frozen": int(g_k1["relaxed_frozen"]),
            "k1_rx_safe": int(g_k1["relaxed_safe_frozen_tol"]),
            "k1_rx_rel1pct": int(g_k1["relaxed_safe_rel1pct"]),
            "core_frozen": int(g_core["strict_frozen"]),
            "core_safe": int(g_core["strict_safe_frozen_tol"]),
            "core_rel1pct": int(g_core["strict_safe_rel1pct"]),
            "conf_frozen": int(g_conf["strict_frozen"]),
            "conf_safe": int(g_conf["strict_safe_frozen_tol"]),
            "conf_rel1pct": int(g_conf["strict_safe_rel1pct"]),
            "k3_frozen": int(g_k3["strict_frozen"]),
            "k3_safe": int(g_k3["strict_safe_frozen_tol"]),
            "k3_rel1pct": int(g_k3["strict_safe_rel1pct"]),
            "k5m_frozen": int(g_k5m["strict_frozen"]),
            "k5m_safe": int(g_k5m["strict_safe_frozen_tol"]),
            "k5m_rel1pct": int(g_k5m["strict_safe_rel1pct"]),
            "k5m_rx_frozen": int(g_k5m["relaxed_frozen"]),
            "k5m_rx_safe": int(g_k5m["relaxed_safe_frozen_tol"]),
            "k5m_rx_rel1pct": int(g_k5m["relaxed_safe_rel1pct"]),
            "k5s_frozen": int(g_k5s["strict_frozen"]),
            "k5s_safe": int(g_k5s["strict_safe_frozen_tol"]),
            "k5s_rel1pct": int(g_k5s["strict_safe_rel1pct"]),
            "k5c_frozen": int(g_k5c["strict_frozen"]),
            "k5c_safe": int(g_k5c["strict_safe_frozen_tol"]),
            "k5c_rel1pct": int(g_k5c["strict_safe_rel1pct"]),
            "op3_frozen": int(any(x["strict_frozen"] for x in c_grades[:3])),
            "op3_safe": int(any(x["strict_safe_frozen_tol"] for x in c_grades[:3])),
            "op3_rel1pct": int(any(x["strict_safe_rel1pct"] for x in c_grades[:3])),
            "op5_frozen": int(any(x["strict_frozen"] for x in c_grades)),
            "op5_safe": int(any(x["strict_safe_frozen_tol"] for x in c_grades)),
            "op5_rel1pct": int(any(x["strict_safe_rel1pct"] for x in c_grades)),
            "op5_rx_frozen": int(any(x["relaxed_frozen"] for x in c_grades)),
            "op5_rx_safe": int(any(x["relaxed_safe_frozen_tol"] for x in c_grades)),
            "op5_rx_rel1pct": int(any(x["relaxed_safe_rel1pct"] for x in c_grades)),
        }
        item_rows.append(row)

        if iid == KNOWN_MISLABELED_S4_ITEM_ID:
            mislabeled_diag = {
                "item_id": iid,
                "present_in_pool": True,
                "answer_type": atype,
                "n_candidates": len(c_grades),
                "n_valid_boxed": sum(int(cg["valid_format"]) for cg in c_grades),
                "n_safe_numeric_parseable": sum(int(cg["safe_parseable"]) for cg in c_grades),
                "k1_frozen_strict": row["k1_frozen"],
                "k1_safe_strict": row["k1_safe"],
                "k5_maj_frozen_strict": row["k5m_frozen"],
                "k5_maj_safe_strict": row["k5m_safe"],
                "oracle_p5_frozen_strict": row["op5_frozen"],
                "oracle_p5_safe_strict": row["op5_safe"],
            }

    tqa_float_rows = [r for r in item_rows if r["answer_type"] == "theoremqa_float"]
    tqa_math_rows = [r for r in item_rows if r["source_subset"] == "theoremqa_math"]
    excl_all = [r for r in item_rows if r["id"] != KNOWN_MISLABELED_S4_ITEM_ID]
    excl_tqa_float = [r for r in tqa_float_rows if r["id"] != KNOWN_MISLABELED_S4_ITEM_ID]
    excl_tqa_math = [r for r in tqa_math_rows if r["id"] != KNOWN_MISLABELED_S4_ITEM_ID]

    tqa_float_summary = _summarize_s4_sensitivity_slice(tqa_float_rows)
    tqa_math_summary = _summarize_s4_sensitivity_slice(tqa_math_rows)
    overall_summary = _summarize_s4_sensitivity_slice(item_rows)

    k1_tqa_pol = tqa_float_summary.get("policies", {}).get("standalone_k1_strict", {})
    k1_tqa_ex = tqa_float_summary.get("policies", {}).get("standalone_k1_exact_no_tqa_tol", {})

    return {
        "schema": "edgethink.s4_tqa_float_sensitivity.v2",
        "arm_id": arm_id,
        "gold_or_prompts_exposed": False,
        "canonical_gold_field": "gold_answer",
        "safe_numeric_parser": "ast_allowlist_zero_eval",
        "frozen_reports_preserved_untouched": True,
        "n_total_items": len(item_rows),
        "n_theoremqa_math_items": len(tqa_math_rows),
        "n_theoremqa_float_items": len(tqa_float_rows),
        # Compact top-level headline keys (compatible with v1 reporting expectations)
        "k1_tqa_float_exact_correct": k1_tqa_ex.get("frozen_correct", 0),
        "k1_tqa_float_frozen_regex_tol_correct": k1_tqa_pol.get("frozen_correct", 0),
        "k1_tqa_float_safe_numeric_frozen_tol_correct": k1_tqa_pol.get("corrected_safe_frozen_tol_correct", 0),
        "k1_tqa_float_safe_minus_frozen_delta_items": k1_tqa_pol.get("delta_safe_minus_frozen_items", 0),
        "theoremqa_float_candidates": {
            **tqa_cand_stats,
            "all_k5_safe_minus_frozen_delta_cands": (
                tqa_cand_stats["all_k5_safe_numeric_frozen_tol_correct"]
                - tqa_cand_stats["all_k5_frozen_regex_tol_correct"]
            ),
            "all_k5_rel1pct_minus_frozen_delta_cands": (
                tqa_cand_stats["all_k5_safe_numeric_rel1pct_correct"]
                - tqa_cand_stats["all_k5_frozen_regex_tol_correct"]
            ),
        },
        "theoremqa_float_subset": tqa_float_summary,
        "theoremqa_math_subset": tqa_math_summary,
        "overall_s4": overall_summary,
        "mislabeled_item_sensitivity": {
            "known_mislabeled_item_id": KNOWN_MISLABELED_S4_ITEM_ID,
            "item_status": mislabeled_diag or {"item_id": KNOWN_MISLABELED_S4_ITEM_ID, "present_in_pool": False},
            "max_single_item_shift_pp": {
                "theoremqa_float": round(100.0 / len(tqa_float_rows), 2) if tqa_float_rows else 0.0,
                "theoremqa_math": round(100.0 / len(tqa_math_rows), 2) if tqa_math_rows else 0.0,
                "overall_s4": round(100.0 / len(item_rows), 2) if item_rows else 0.0,
            },
            "theoremqa_float_excluding_mislabeled": _summarize_s4_sensitivity_slice(excl_tqa_float),
            "theoremqa_math_excluding_mislabeled": _summarize_s4_sensitivity_slice(excl_tqa_math),
            "overall_s4_excluding_mislabeled": _summarize_s4_sensitivity_slice(excl_all),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Section 4 Reporting Audit Addendum & Owner-Side Aggregate Scorers.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("blind-audit", help="Run strictly blind Section 4 audits (zero gold access).")
    pb.add_argument("--artifacts-root", type=Path, default=REPO_ROOT / "artifacts" / "supp_20261211")
    pb.add_argument("--out-json", type=Path, default=REPO_ROOT / "logs" / "supp_reporting_audit_addendum.json")

    ps1 = sub.add_parser("score-s1-paired", help="Owner-side S1 / S1-R paired accuracy contrasts (aggregates only).")
    ps1.add_argument("--gold-items", type=Path, required=True)
    ps1.add_argument("--records-dir", type=Path, required=True)
    ps1.add_argument("--model", choices=MODELS, required=True)
    ps1.add_argument(
        "--pairs",
        default="live_standalone_k1:live_balanced_verified,live_fixed_k3:live_balanced_verified,live_balanced_core:live_balanced_verified,live_matched_random_verified:live_balanced_verified",
        help="Comma-separated armA:armB pairs.",
    )
    ps1.add_argument("--out-json", type=Path, required=True)

    ps2 = sub.add_parser("score-s2-calibration", help="Owner-side S2 calibration & error discrimination audit.")
    ps2.add_argument("--owner-gold", type=Path, required=True)
    ps2.add_argument("--pool-jsonl", type=Path, required=True)
    ps2.add_argument("--model", choices=MODELS, required=True)
    ps2.add_argument("--out-json", type=Path, required=True)

    ps4 = sub.add_parser("score-s4-tqa-audit", help="Owner-side S4 TheoremQA float safe-numeric sensitivity audit (subset, overall, mislabeled item).")
    ps4.add_argument("--owner-gold", type=Path, required=True)
    ps4.add_argument("--pool-jsonl", type=Path, required=True)
    ps4.add_argument("--model", choices=MODELS, required=True)
    ps4.add_argument("--out-json", type=Path, required=True)

    args = p.parse_args(argv)
    if args.cmd == "blind-audit":
        out = run_blind_reporting_audit(artifacts_root=args.artifacts_root)
    elif args.cmd == "score-s1-paired":
        gold = [json.loads(l) for l in args.gold_items.read_text(encoding="utf-8").splitlines() if l.strip()]
        pairs = [tuple(tok.split(":", 1)) for tok in args.pairs.split(",") if ":" in tok]
        out = score_s1_paired_contrasts(gold_items=gold, records_dir=args.records_dir, arm_id=args.model, arm_pairs=pairs)
    elif args.cmd == "score-s2-calibration":
        gold = [json.loads(l) for l in args.owner_gold.read_text(encoding="utf-8").splitlines() if l.strip()]
        out = score_s2_calibration_diagnostics(owner_gold=gold, pool_jsonl=args.pool_jsonl, arm_id=args.model)
    else:
        gold = [json.loads(l) for l in args.owner_gold.read_text(encoding="utf-8").splitlines() if l.strip()]
        out = score_s4_theoremqa_float_sensitivity(owner_gold=gold, pool_jsonl=args.pool_jsonl, arm_id=args.model)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
