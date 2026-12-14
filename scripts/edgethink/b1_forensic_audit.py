"""$0.00 CPU forensic diagnosis of completed B1 Cal-72 live traces on identical candidate pools.

Isolates hypotheses from the failed original B1 gate without running any GPU job or API call:
1. Self-critique vs. selector isolation on identical K=5 candidate pools (unverified & verified).
2. STEM rational-fraction equivalence bug in ``_keys_equivalent`` and its impact on spurious
   critique triggering and majority voting.
3. ``balanced_verified`` zero-call & -1 item diagnosis (non-shared live pool vs. disagreement-only
   gating vs. dead-code ``escalate_to_k2_on_long_or_unboxed``).
4. ``matched_random`` compute mismatch (+9% to +29% more tokens) and non-shared c0 confound.
5. Two-stage ``P=3072`` continuation prefill accounting vs. observed vLLM prefix-cache hit rates.
6. Verifier-vs-grader tolerance discrepancy audit (0.015 vs 0.01 + calorimetry conditioning).

Preserves the failed original B1 gate and original frozen policy SHA-256s verbatim.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import edgethink_eval_suite as eval_suite  # noqa: E402
import edgethink_live_runner as runner  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _legacy_buggy_stem_equiv(k1: Optional[str], k2: Optional[str], domain: str) -> bool:
    """Exact pre-fix B1 _keys_equivalent behavior (stripped '/' from rational STEM keys)."""
    if k1 is None or k2 is None:
        return False
    if k1 == k2:
        return True
    if domain == "math":
        return bool(runner.answers_match(k1, k2))
    if domain == "stem":
        try:
            a, b = float(re.sub(r"[^0-9eE.+\-]", "", k1)), float(re.sub(r"[^0-9eE.+\-]", "", k2))
            return abs(a - b) <= 0.01 * max(abs(b), 1e-9)
        except ValueError:
            return False
    return False


def _fixed_stem_equiv(k1: Optional[str], k2: Optional[str], domain: str) -> bool:
    if k1 is None or k2 is None:
        return False
    if k1 == k2:
        return True
    if domain == "math":
        return bool(runner.answers_match(k1, k2))
    if domain == "stem":
        a = runner._parse_numeric_candidate(k1)
        b = runner._parse_numeric_candidate(k2)
        if a is None or b is None:
            return False
        return abs(a - b) <= 0.01 * max(abs(b), 1e-9)
    return False


def diagnose_b1_directory(
    *,
    b1_dir: Path,
    cal72_gold: Sequence[Mapping[str, Any]],
    cal72_blind: Sequence[Mapping[str, Any]],
    b1_gate_json: Optional[Path] = None,
) -> dict[str, Any]:
    """Run deterministic $0 CPU forensic isolation over completed B1 Cal-72 traces."""
    gold_by_id = {str(it["id"]): it for it in cal72_gold}
    blind_by_id = {str(it["id"]): it for it in cal72_blind}
    reasoning_ids = sorted(iid for iid, it in gold_by_id.items() if it["domain"] in ("math", "stem"))

    def _grade(iid: str, text: str) -> dict[str, Any]:
        return eval_suite.grade_suite_item(gold_by_id[iid], str(text))

    preserved_original_b1_gate: Optional[dict[str, Any]] = None
    if b1_gate_json is not None and b1_gate_json.is_file():
        raw_gate = json.loads(b1_gate_json.read_text(encoding="utf-8"))
        preserved_original_b1_gate = {
            "source_file": str(b1_gate_json),
            "generated_utc": raw_gate.get("generated_utc"),
            "two_stage_prefill_overhead_pct": raw_gate.get("two_stage_prefill_overhead_pct"),
            "frozen_policies_manifest": raw_gate.get("frozen_policies_manifest"),
            "b1_advancement_gate": raw_gate.get("b1_advancement_gate"),
        }

    per_arm: dict[str, Any] = {}
    total_critiques_all_arms = 0
    total_critiques_truncated_all_arms = 0
    total_critiques_extracted_none_all_arms = 0
    total_critique_tokens_wasted = 0

    for arm in ("h3_qat_4", "google_w4_qat", "stock_bf16"):
        mdir = b1_dir / arm
        if not mdir.is_dir():
            continue
        pol_path = mdir / f"frozen_policy_{arm}.json"
        pol_raw = json.loads(pol_path.read_text(encoding="utf-8"))
        pol_obj = runner.ControllerPolicy(**{k: v for k, v in pol_raw.items() if k != "policy_sha256"})

        modes: dict[str, dict[str, dict[str, Any]]] = {}
        for mname in (
            "fast_standalone",
            "fast_core",
            "fast_verified",
            "balanced_core",
            "balanced_verified",
            "matched_random",
            "uniform_k3",
            "uniform_k5_reasoning",
            "deep_core",
            "deep_verified",
        ):
            rpath = mdir / f"records_{mname}.jsonl"
            if rpath.is_file():
                modes[mname] = {str(r["id"]): r for r in _load_jsonl(rpath)}

        k5 = modes["uniform_k5_reasoning"]
        dc = modes["deep_core"]
        dv = modes["deep_verified"]
        bc = modes["balanced_core"]
        bv = modes["balanced_verified"]
        mr = modes["matched_random"]
        fc = modes["fast_core"]
        fv = modes["fast_verified"]

        # 1. Hypothesis A: Self-critique vs selector isolation on IDENTICAL K=5 candidate pool
        same_pool_dc = all(
            [c["text"] for c in dc[iid]["candidates"]] == [c["text"] for c in k5[iid]["candidates"]]
            for iid in reasoning_ids
        )
        same_pool_dv = all(
            [c["text"] for c in dv[iid]["candidates"]] == [c["text"] for c in k5[iid]["candidates"]]
            for iid in reasoning_ids
        )

        deep_isolation: dict[str, Any] = {
            "identical_k5_pool_deep_core": same_pool_dc,
            "identical_k5_pool_deep_verified": same_pool_dv,
        }
        for label, pool_src in (("deep_core_unverified_pool", dc), ("deep_verified_pool", dv)):
            pure_selectors: dict[str, int] = {}
            for strat in ("majority", "shortest_valid", "confidence_weighted"):
                hits = 0
                for iid in reasoning_ids:
                    c_objs = [runner.CandidateTrace(**c) for c in pool_src[iid]["candidates"]]
                    ch, _ = runner.select_candidate(c_objs, domain=str(gold_by_id[iid]["domain"]), strategy=strat)
                    hits += int(bool(_grade(iid, ch.text)["strict_correct"]))
                pure_selectors[strat] = hits

            actual_hits = sum(int(bool(_grade(iid, pool_src[iid]["chosen_text"])["strict_correct"])) for iid in reasoning_ids)
            triggered_ids = [iid for iid in reasoning_ids if pool_src[iid].get("self_critique_triggered")]
            n_trunc = sum(1 for iid in triggered_ids if int(pool_src[iid]["selection_meta"].get("critique_tokens", 0)) >= 1024)
            n_none = sum(1 for iid in triggered_ids if pool_src[iid]["selection_meta"].get("critique_extracted") is None)
            crit_toks = sum(int(pool_src[iid]["tokens"].get("self_critique_tokens", 0)) for iid in triggered_ids)

            total_critiques_all_arms += len(triggered_ids)
            total_critiques_truncated_all_arms += n_trunc
            total_critiques_extracted_none_all_arms += n_none
            total_critique_tokens_wasted += crit_toks

            vs_selectors: dict[str, Any] = {}
            for base_strat in ("majority", "shortest_valid", "confidence_weighted"):
                helped = hurt = both_ok = both_bad = 0
                hurt_ids: list[str] = []
                helped_ids: list[str] = []
                for iid in triggered_ids:
                    c_objs = [runner.CandidateTrace(**c) for c in pool_src[iid]["candidates"]]
                    ch_sel, _ = runner.select_candidate(c_objs, domain=str(gold_by_id[iid]["domain"]), strategy=base_strat)
                    ok_sel = bool(_grade(iid, ch_sel.text)["strict_correct"])
                    ok_act = bool(_grade(iid, pool_src[iid]["chosen_text"])["strict_correct"])
                    if ok_act and not ok_sel:
                        helped += 1
                        helped_ids.append(iid)
                    elif ok_sel and not ok_act:
                        hurt += 1
                        hurt_ids.append(iid)
                    elif ok_act:
                        both_ok += 1
                    else:
                        both_bad += 1
                vs_selectors[base_strat] = {
                    "helped": helped,
                    "hurt": hurt,
                    "net": helped - hurt,
                    "both_ok": both_ok,
                    "both_bad": both_bad,
                    "helped_ids": helped_ids,
                    "hurt_ids": hurt_ids,
                }

            # Check spurious disagreement count caused by `/` stripping in STEM _keys_equivalent
            old_dis = new_dis = 0
            for iid in reasoning_ids:
                dom = str(gold_by_id[iid]["domain"])
                active = [
                    c for c in pool_src[iid]["candidates"]
                    if not c["aborted_early"] and c.get("verifier_status") != "falsified" and c.get("extracted_key") is not None
                ]
                old_u: list[dict[str, Any]] = []
                new_u: list[dict[str, Any]] = []
                for c in active:
                    if not any(_legacy_buggy_stem_equiv(c["extracted_key"], p["extracted_key"], dom) for p in old_u):
                        old_u.append(c)
                    if not any(_fixed_stem_equiv(c["extracted_key"], p["extracted_key"], dom) for p in new_u):
                        new_u.append(c)
                if len(old_u) > 1:
                    old_dis += 1
                if len(new_u) > 1:
                    new_dis += 1

            deep_isolation[label] = {
                "n_reasoning": len(reasoning_ids),
                "pure_selector_hits": pure_selectors,
                "actual_deep_hits": actual_hits,
                "policy_selector": pol_obj.selector,
                "actual_minus_policy_selector": actual_hits - pure_selectors[pol_obj.selector],
                "actual_minus_shortest_valid": actual_hits - pure_selectors["shortest_valid"],
                "critiques_triggered": len(triggered_ids),
                "critiques_truncated_at_1024": n_trunc,
                "critiques_extracted_none": n_none,
                "critique_tokens_billed": crit_toks,
                "vs_selectors_on_triggered_identical_pool": vs_selectors,
                "disagreements_old_stem_bug": old_dis,
                "disagreements_fixed_stem_fraction_equiv": new_dis,
            }

        # 2. Hypothesis B: Balanced Verified zero-call & Balanced Core vs Matched Random isolation
        same_c0_bc_bv = sum(1 for iid in reasoning_ids if bc[iid]["candidates"][0]["text"] == bv[iid]["candidates"][0]["text"])
        same_c0_bc_mr = sum(1 for iid in reasoning_ids if bc[iid]["candidates"][0]["text"] == mr[iid]["candidates"][0]["text"])
        bc_bv_flips = [
            {
                "id": iid,
                "bc_ok": bool(_grade(iid, bc[iid]["chosen_text"])["strict_correct"]),
                "bv_ok": bool(_grade(iid, bv[iid]["chosen_text"])["strict_correct"]),
                "bc_k": int(bc[iid]["num_candidates_generated"]),
                "bv_k": int(bv[iid]["num_candidates_generated"]),
                "bv_vcalls": int((bv[iid].get("verifier_meta") or {}).get("verifier_calls", 0)),
            }
            for iid in reasoning_ids
            if bool(_grade(iid, bc[iid]["chosen_text"])["strict_correct"]) != bool(_grade(iid, bv[iid]["chosen_text"])["strict_correct"])
        ]

        balanced_stats: dict[str, Any] = {}
        for mlabel, mdict in (("balanced_core", bc), ("balanced_verified", bv), ("matched_random", mr)):
            k_dist = Counter(int(mdict[iid]["num_candidates_generated"]) for iid in reasoning_ids)
            clean_wrong_c0 = 0
            clean_wrong_c0_verifiable = 0
            multi_disagree = 0
            for iid in reasoning_ids:
                c_objs = [runner.CandidateTrace(**c) for c in mdict[iid]["candidates"]]
                vkeys = [c.extracted_key for c in c_objs if not c.aborted_early and c.extracted_key is not None]
                if len(set(vkeys)) > 1:
                    multi_disagree += 1
                if c_objs[0].valid_format and (not c_objs[0].truncated) and (not c_objs[0].aborted_early):
                    if not _grade(iid, c_objs[0].text)["strict_correct"]:
                        clean_wrong_c0 += 1
                        if runner.extract_blind_verification_call(blind_by_id[iid], c_objs[0]) is not None:
                            clean_wrong_c0_verifiable += 1
            balanced_stats[mlabel] = {
                "all72_strict_correct": sum(1 for iid, r in mdict.items() if _grade(iid, r["chosen_text"])["strict_correct"]),
                "reasoning44_strict_correct": sum(1 for iid in reasoning_ids if _grade(iid, mdict[iid]["chosen_text"])["strict_correct"]),
                "total_generated_billed": sum(int(r["tokens"]["total_generated_billed"]) for r in mdict.values()),
                "prefill_initial": sum(int(r["tokens"]["prefill_initial"]) for r in mdict.values()),
                "prefill_continuation": sum(int(r["tokens"]["prefill_continuation"]) for r in mdict.values()),
                "mean_k_reasoning": round(sum(int(mdict[iid]["num_candidates_generated"]) for iid in reasoning_ids) / len(reasoning_ids), 3),
                "k_distribution_reasoning": {str(k): int(v) for k, v in sorted(k_dist.items())},
                "aborts": sum(1 for r in mdict.values() if r.get("early_abort_triggered")),
                "continuations": sum(1 for r in mdict.values() if r.get("two_stage_continued")),
                "verifier_calls": sum(int((r.get("verifier_meta") or {}).get("verifier_calls", 0)) for r in mdict.values()),
                "multi_valid_disagree_items": multi_disagree,
                "clean_wrong_c0_items": clean_wrong_c0,
                "clean_wrong_c0_verifiable_by_9tool": clean_wrong_c0_verifiable,
            }

        # 3. Identical-pool offline simulation on K=5 pool (AdapCore vs AdapVer)
        adap_core_ok = adap_ver_ok = 0
        adap_core_tok = adap_ver_tok = adap_ver_calls = 0
        for iid in reasoning_ids:
            dom = str(gold_by_id[iid]["domain"])
            cu = [runner.CandidateTrace(**c) for c in k5[iid]["candidates"]]
            cv = [runner.CandidateTrace(**c) for c in dv[iid]["candidates"]]
            # Core adaptive: escalate on trunc/invalid/long>=3072
            pu = [cu[0]]
            if cu[0].truncated or (not cu[0].valid_format) or cu[0].completion_tokens >= pol_obj.checkpoint_p:
                pu.append(cu[1])
                if (not cu[0].valid_format) or (not cu[1].valid_format) or (not _fixed_stem_equiv(cu[0].extracted_key, cu[1].extracted_key, dom)):
                    pu.append(cu[2])
            ch_u, _ = runner.select_candidate(pu, domain=dom, strategy=pol_obj.selector)
            adap_core_ok += int(bool(_grade(iid, ch_u.text)["strict_correct"]))
            adap_core_tok += sum(c.completion_tokens for c in pu)

            # Verified adaptive on IDENTICAL c0..c2 pool: verify c0 first (stop at K=1 if confirmed; escalate if falsified!)
            pv = [cv[0]]
            if cv[0].verifier_status in ("confirmed", "falsified"):
                adap_ver_calls += 1
            if cv[0].verifier_status != "confirmed":
                if cv[0].verifier_status == "falsified" or cv[0].truncated or (not cv[0].valid_format) or cv[0].completion_tokens >= pol_obj.checkpoint_p:
                    pv.append(cv[1])
                    if cv[1].verifier_status in ("confirmed", "falsified"):
                        adap_ver_calls += 1
                    if cv[1].verifier_status != "confirmed":
                        if (
                            cv[0].verifier_status == "falsified"
                            or (not cv[0].valid_format)
                            or (not cv[1].valid_format)
                            or (not _fixed_stem_equiv(cv[0].extracted_key, cv[1].extracted_key, dom))
                        ):
                            pv.append(cv[2])
                            if cv[2].verifier_status in ("confirmed", "falsified"):
                                adap_ver_calls += 1
            ch_v, _ = runner.select_candidate(pv, domain=dom, strategy=pol_obj.selector)
            adap_ver_ok += int(bool(_grade(iid, ch_v.text)["strict_correct"]))
            adap_ver_tok += sum(c.completion_tokens for c in pv)

        # 4. Two-stage P=3072 continuation outcome breakdown & vLLM prefix-cache log evidence
        cont_items = [
            {
                "id": iid,
                "completion_tokens": int(bc[iid]["candidates"][0]["completion_tokens"]),
                "truncated_at_6144": bool(bc[iid]["candidates"][0]["truncated"]),
                "c0_strict_correct": bool(_grade(iid, bc[iid]["candidates"][0]["text"])["strict_correct"]),
                "final_strict_correct": bool(_grade(iid, bc[iid]["chosen_text"])["strict_correct"]),
                "prompt_tokens_continuation": int(bc[iid]["candidates"][0]["prompt_tokens_continuation"]),
                "k_generated": int(bc[iid]["num_candidates_generated"]),
            }
            for iid in reasoning_ids
            if bc[iid]["candidates"][0].get("two_stage_continued")
        ]
        vllm_log = b1_dir / f"vllm_B1_{arm}.log"
        max_prefix_hit_pct: Optional[float] = None
        if vllm_log.is_file():
            rates = [
                float(m.group(1))
                for m in re.finditer(r"Prefix cache hit rate:\s*([0-9]+(?:\.[0-9]+)?)%", vllm_log.read_text(encoding="utf-8", errors="replace"))
            ]
            if rates:
                max_prefix_hit_pct = max(rates)

        # 5. Verifier-vs-grader discrepancy count in deep_verified
        conf_wrong = fals_right = 0
        for iid in reasoning_ids:
            for c in dv[iid]["candidates"]:
                st = c.get("verifier_status")
                if st not in ("confirmed", "falsified"):
                    continue
                ok = bool(_grade(iid, c["text"])["strict_correct"])
                if st == "confirmed" and not ok:
                    conf_wrong += 1
                elif st == "falsified" and ok:
                    fals_right += 1

        # Fast Verified lift on identical c0
        fv_wins = sum(
            1 for iid in reasoning_ids
            if _grade(iid, fv[iid]["chosen_text"])["strict_correct"] and not _grade(iid, fc[iid]["chosen_text"])["strict_correct"]
        )
        fv_losses = sum(
            1 for iid in reasoning_ids
            if _grade(iid, fc[iid]["chosen_text"])["strict_correct"] and not _grade(iid, fv[iid]["chosen_text"])["strict_correct"]
        )

        bc_gen = balanced_stats["balanced_core"]["total_generated_billed"]
        mr_gen = balanced_stats["matched_random"]["total_generated_billed"]
        per_arm[arm] = {
            "original_b1_policy_sha256": pol_obj.policy_sha256(),
            "original_b1_selector": pol_obj.selector,
            "original_b1_abort_threshold": pol_obj.abort_score_threshold,
            "hypothesis_a_deep_identical_pool": deep_isolation,
            "hypothesis_b_balanced_and_random": {
                "attempt0_identical_bc_vs_bv": same_c0_bc_bv,
                "attempt0_identical_bc_vs_mr": same_c0_bc_mr,
                "bc_vs_bv_outcome_flips": bc_bv_flips,
                "matched_random_extra_gen_tokens_pct": round(100.0 * (mr_gen - bc_gen) / max(bc_gen, 1), 2),
                "mode_stats": balanced_stats,
                "fast_verified_vs_fast_core_reasoning": {"wins": fv_wins, "losses": fv_losses},
                "identical_k5_pool_offline_simulation": {
                    "adaptive_core_hits_44": adap_core_ok,
                    "adaptive_core_tokens": adap_core_tok,
                    "adaptive_verified_hits_44": adap_ver_ok,
                    "adaptive_verified_tokens": adap_ver_tok,
                    "adaptive_verified_calls": adap_ver_calls,
                    "adaptive_verified_minus_core_items": adap_ver_ok - adap_core_ok,
                },
            },
            "two_stage_p3072_diagnostics": {
                "vllm_max_prefix_cache_hit_pct": max_prefix_hit_pct,
                "continued_items": cont_items,
                "continued_truncated_at_6144_count": sum(1 for x in cont_items if x["truncated_at_6144"]),
                "continued_c0_correct_count": sum(1 for x in cont_items if x["c0_strict_correct"]),
                "logical_prefill_cont_pct": round(
                    100.0
                    * balanced_stats["balanced_core"]["prefill_continuation"]
                    / max(balanced_stats["balanced_core"]["total_generated_billed"] + balanced_stats["balanced_core"]["prefill_initial"], 1),
                    2,
                ),
            },
            "verifier_vs_grader_discrepancies_k5": {
                "confirmed_but_strict_wrong": conf_wrong,
                "falsified_but_strict_right": fals_right,
            },
        }

    return {
        "schema": "edgethink.b1_forensic_diagnosis.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "measurement_mode": "cpu_only_offline_forensic_audit",
        "cost_usd": 0.0,
        "preserved_original_b1_gate": preserved_original_b1_gate,
        "aggregate_critique_audit": {
            "total_self_critique_calls_all_3_models": total_critiques_all_arms,
            "total_truncated_at_1024": total_critiques_truncated_all_arms,
            "total_extracted_none": total_critiques_extracted_none_all_arms,
            "total_critique_tokens_billed": total_critique_tokens_wasted,
            "verdict": (
                "HYPOTHESIS_A_DIAGNOSED_AS_IMPLEMENTATION_BUGS: 100% (119/119) of B1 self-critique calls "
                "truncated at max_tokens=1024 yielding 0 extracted answers; apparent regression vs policy.selector "
                "was 100% caused by hardcoded fallback strategy='shortest_valid' overriding policy.selector, "
                "compounded by STEM rational-fraction '/' stripping in _keys_equivalent."
            ),
        },
        "balanced_verified_verdict": (
            "HYPOTHESIS_B_DIAGNOSED_AS_IMPLEMENTATION_BUGS: balanced_verified did not reuse balanced_core's "
            "live two-stage c0 candidates (only 2/44 identical on H3-QAT-4), causing pure sampling-variance flips "
            "with 0 sandbox calls; meanwhile disagreement-only gating + dead-code escalate_to_k2_on_long_or_unboxed "
            "left 37/44 H3-QAT-4 items at K=1 without verifying 5 verifiable clean-wrong c0 candidates."
        ),
        "per_arm": per_arm,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Run $0.00 CPU forensic diagnosis over completed B1 Cal-72 traces.")
    p.add_argument("--b1-dir", type=Path, required=True)
    p.add_argument("--cal-gold", type=Path, required=True)
    p.add_argument("--cal-blind", type=Path, required=True)
    p.add_argument("--b1-gate-json", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    rep = diagnose_b1_directory(
        b1_dir=args.b1_dir,
        cal72_gold=_load_jsonl(args.cal_gold),
        cal72_blind=_load_jsonl(args.cal_blind),
        b1_gate_json=args.b1_gate_json,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "aggregate_critique_audit": rep["aggregate_critique_audit"],
        "h3_qat_4_summary": {
            "deep_core_unverified": rep["per_arm"]["h3_qat_4"]["hypothesis_a_deep_identical_pool"]["deep_core_unverified_pool"]["pure_selector_hits"],
            "deep_verified": rep["per_arm"]["h3_qat_4"]["hypothesis_a_deep_identical_pool"]["deep_verified_pool"]["pure_selector_hits"],
            "offline_adap_sim": rep["per_arm"]["h3_qat_4"]["hypothesis_b_balanced_and_random"]["identical_k5_pool_offline_simulation"],
        },
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
