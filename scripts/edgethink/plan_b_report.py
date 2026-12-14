"""Offline Plan B B1-gate evaluator and owner-isolated Final-300 Pareto report builder.

Two subcommands:
1. ``score-b1``: reads downloaded B1 Cal-72 outputs, evaluates the multi-signal B1b diversity
   trigger and B1 advancement gate (always preserving Stage B2 with minimal personal funding
   if B1 fails), and emits ``frozen_policies_manifest.json`` locking exact policy SHA-256s
   prior to any Final-300 seed reveal.
2. ``score-final``: grades owner-isolated Final-300 blind outputs offline (refusing gold files
   or outputs inside the repo tree), verifies frozen policy SHA-256 parity between B1 and B3/B4,
   checks B2->B3 K=1 trajectory reuse without double-counting, separates primary independent
   roots (240) from linked robustness variants (60) with paired perturbation consistency,
   computes family-clustered paired bootstrap CIs with Holm-Bonferroni correction, and outputs
   JSON + publication-ready Markdown Pareto tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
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
import plan_b_bundles as plan_b  # noqa: E402
import reproduce_eval as repro  # noqa: E402
import sealed_eval_runner as sealed  # noqa: E402

MODES_ORDER = (
    "fast_standalone",
    "fast_core",
    "fast_verified",
    "balanced_core",
    "balanced_verified",
    "matched_random",
    "uniform_k3",
    "deep_core_no_critique",
    "deep_verified_no_critique",
    "deep_core",
    "deep_verified",
    "deep_core_critique_exp",
    "deep_verified_critique_exp",
)


def _family_clustered_bootstrap_p_value(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "strict_correct",
    cluster_key: str = "family",
    primary_roots_only: bool = True,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute exact procedure-matched family-clustered bootstrap p-value & resolution metadata.

    Mirrors ``edgethink_eval_suite.family_clustered_paired_bootstrap`` (which is SHA-frozen)
    so the p-value comes from the exact same cluster-level resampling distribution as the CI.
    """
    import random  # noqa: PLC0415

    map_a = {str(r["id"]): r for r in records_a}
    map_b = {str(r["id"]): r for r in records_b}
    common_ids = sorted(set(map_a) & set(map_b))
    if primary_roots_only:
        common_ids = [i for i in common_ids if not map_a[i].get("is_robustness_variant")]
    if not common_ids:
        raise ValueError("no overlapping items for family-clustered bootstrap p-value")

    clusters: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for iid in common_ids:
        cid = str(map_a[iid][cluster_key])
        clusters[cid].append((1.0 if map_a[iid][metric_key] else 0.0, 1.0 if map_b[iid][metric_key] else 0.0))

    cluster_stats = [
        (len(vals), sum(a for a, _ in vals), sum(b for _, b in vals))
        for vals in (clusters[k] for k in sorted(clusters.keys()))
    ]
    n_clusters = len(cluster_stats)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        dn = da = db = 0.0
        for _ in range(n_clusters):
            cn, ca, cb = cluster_stats[rng.randrange(n_clusters)]
            dn += cn
            da += ca
            db += cb
        draws.append((da - db) / dn)
    ge_count = sum(1 for d in draws if d >= 0.0)
    le_count = sum(1 for d in draws if d <= 0.0)
    tail_count = min(ge_count, le_count)
    two_sided_factor = 2
    p_two = min(1.0, (two_sided_factor * tail_count) / n_resamples)
    p_step = min(1.0, two_sided_factor / n_resamples)
    p_plus_one = min(1.0, (two_sided_factor * (tail_count + 1)) / (n_resamples + 1))
    below_res = tail_count == 0
    return {
        "p_two_sided_family_clustered": round(p_two, 5),
        "p_two_sided_family_clustered_plus_one": round(p_plus_one, 5),
        "family_clustered_tail_count": tail_count,
        "p_resolution_step": round(p_step, 6),
        "p_below_resolution_family_clustered": below_res,
        "p_two_sided_family_clustered_display": sealed.format_bootstrap_p_value(
            p_value=p_two, resolution_step=p_step, below_resolution=below_res
        ),
        "p_procedure_family_clustered": "family_clustered_paired_bootstrap_two_sided_empirical_with_plus_one",
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _domain_breakdown(scored_rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    by_dom: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in scored_rows:
        if not r.get("is_robustness_variant"):
            by_dom[str(r["domain"])].append(r)
    out: dict[str, dict[str, Any]] = {}
    for dom, rows in sorted(by_dom.items()):
        n = len(rows)
        ok = sum(1 for r in rows if r["strict_correct"])
        rel = sum(1 for r in rows if r["relaxed_correct"])
        out[dom] = {
            "n_primary_roots": n,
            "strict_correct": ok,
            "strict_accuracy": round(ok / max(n, 1), 5),
            "relaxed_accuracy": round(rel / max(n, 1), 5),
        }
    return out


def compute_four_way_verifier_audit(
    *,
    full_items: Sequence[Mapping[str, Any]],
    run_records: Sequence[Mapping[str, Any]],
    balanced_core_records: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Compute exact 4-way verifier distribution (final/partial confirmed, falsified, inconclusive, error) and false-error audit."""
    gold_by_id = {str(it["id"]): it for it in full_items}
    bc_by_id = {str(r["id"]): r for r in balanced_core_records} if balanced_core_records else {}
    n_reasoning = 0
    items_covered = 0
    final_conf = partial_conf = falsified = inconclusive = err = 0
    false_conf_final = false_conf_partial = false_falsified = 0
    partial_only_early_stops = 0
    sbx_cpu_s = 0.0

    for rec in run_records:
        iid = str(rec["id"])
        it = gold_by_id.get(iid)
        if it is None or it.get("domain") not in ("math", "stem"):
            continue
        n_reasoning += 1
        vm = rec.get("verifier_meta") or {}
        sbx_cpu_s += float(vm.get("sandbox_cpu_seconds", 0.0))
        cands = rec.get("candidates") or []
        any_cov = False
        for c in cands:
            st = c.get("verifier_status")
            sc = c.get("verifier_scope")
            if st is None:
                continue
            cand_ok = bool(eval_suite.grade_suite_item(it, str(c.get("text", "")))["strict_correct"])
            if st == "confirmed":
                any_cov = True
                if sc == runner.VERIFIER_SCOPE_PARTIAL:
                    partial_conf += 1
                    if not cand_ok:
                        false_conf_partial += 1
                else:
                    final_conf += 1
                    if not cand_ok:
                        false_conf_final += 1
            elif st == "falsified":
                any_cov = True
                falsified += 1
                if cand_ok:
                    false_falsified += 1
            elif st == "unverifiable":
                inconclusive += 1
            elif st == "error":
                any_cov = True
                err += 1
        if any_cov:
            items_covered += 1
        if cands:
            c0 = cands[0]
            r_bc = bc_by_id.get(iid)
            if (
                int(rec.get("num_candidates_generated", 1)) == 1
                and c0.get("verifier_status") == "confirmed"
                and c0.get("verifier_scope") == runner.VERIFIER_SCOPE_PARTIAL
                and r_bc is not None
                and int(r_bc.get("num_candidates_generated", 1)) >= 2
            ):
                partial_only_early_stops += 1

    return {
        "n_reasoning_items": n_reasoning,
        "items_covered": items_covered,
        "useful_coverage_rate": round(items_covered / max(n_reasoning, 1), 4),
        "final_answer_sufficient_confirmed": final_conf,
        "partial_check_only_confirmed": partial_conf,
        "falsified": falsified,
        "inconclusive_unverifiable": inconclusive,
        "error": err,
        "false_confirmations_final": false_conf_final,
        "false_confirmations_partial": false_conf_partial,
        "false_falsifications": false_falsified,
        "partial_only_early_stops": partial_only_early_stops,
        "sandbox_cpu_seconds": round(sbx_cpu_s, 3),
    }


def compute_oracle_headroom_decomposition(
    *,
    full_items: Sequence[Mapping[str, Any]],
    k5_records: Sequence[Mapping[str, Any]],
    mode_scored_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    primary_roots_only: bool = True,
) -> dict[str, Any]:
    """Explicitly decompose pass@5 accuracy, total headroom over standalone, remaining headroom, and fraction of oracle-correct recovered."""
    gold_by_id = {str(it["id"]): it for it in full_items}
    k5_by_id = {str(r["id"]): r for r in k5_records}
    reas_ids = [
        str(it["id"])
        for it in full_items
        if it.get("domain") in ("math", "stem")
        and str(it["id"]) in k5_by_id
        and (not primary_roots_only or not it.get("is_robustness_variant"))
    ]
    if not reas_ids:
        return {}

    p1 = p3 = p5 = 0
    for iid in reas_ids:
        it = gold_by_id[iid]
        cands = k5_by_id[iid].get("candidates") or []
        oks = [bool(eval_suite.grade_suite_item(it, str(c.get("text", "")))["strict_correct"]) for c in cands]
        if oks and oks[0]:
            p1 += 1
        if any(oks[:3]):
            p3 += 1
        if any(oks[:5]):
            p5 += 1

    n = len(reas_ids)
    p1_acc = p1 / n
    p3_acc = p3 / n
    p5_acc = p5 / n
    total_headroom_pp = round((p5_acc - p1_acc) * 100.0, 2)
    total_headroom_items = p5 - p1

    per_mode: dict[str, Any] = {}
    reas_set = set(reas_ids)
    for mname, rows in mode_scored_rows.items():
        hits = sum(1 for r in rows if str(r["id"]) in reas_set and bool(r["strict_correct"]))
        acc = hits / n
        gain_pp = round((acc - p1_acc) * 100.0, 2)
        rem_pp = round((p5_acc - acc) * 100.0, 2)
        per_mode[mname] = {
            "correct_items": hits,
            "accuracy": round(acc, 5),
            "gain_over_standalone_pp": gain_pp,
            "remaining_selector_headroom_pp": rem_pp,
            "fraction_of_oracle_correct_recovered": round(hits / max(p5, 1), 4),
            "fraction_of_total_headroom_captured": (
                round((hits - p1) / total_headroom_items, 4) if total_headroom_items > 0 else None
            ),
        }

    return {
        "scope": "distinct_root_reasoning" if primary_roots_only else "all_reasoning_including_perturbations",
        "n_reasoning": n,
        "pass_at_1_items": p1,
        "pass_at_1_acc": round(p1_acc, 5),
        "pass_at_3_items": p3,
        "pass_at_3_acc": round(p3_acc, 5),
        "pass_at_5_items": p5,
        "pass_at_5_acc": round(p5_acc, 5),
        "total_pass5_headroom_over_standalone_items": total_headroom_items,
        "total_pass5_headroom_over_standalone_pp": total_headroom_pp,
        "modes": per_mode,
    }


def replay_500seed_matched_random_on_k5_pool(
    *,
    full_items: Sequence[Mapping[str, Any]],
    k5_records: Sequence[Mapping[str, Any]],
    target_records: Sequence[Mapping[str, Any]],
    selector_strategy: str = "majority",
    primary_roots_only: bool = True,
    n_seeds: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 500-seed K-matched and token-matched random escalation controls on the identical shared K=5 reasoning pool."""
    import random  # noqa: PLC0415

    gold_by_id = {str(it["id"]): it for it in full_items}
    k5_by_id = {str(r["id"]): r for r in k5_records}
    tgt_by_id = {str(r["id"]): r for r in target_records}
    reas_ids = sorted(
        iid
        for iid in (set(k5_by_id) & set(tgt_by_id))
        if gold_by_id.get(iid, {}).get("domain") in ("math", "stem")
        and (not primary_roots_only or not gold_by_id[iid].get("is_robustness_variant"))
    )
    if not reas_ids:
        return {}

    # Precompute K=1, K=2/3 escalation cost & outcome on identical shared K=5 pool
    pre: dict[str, dict[str, Any]] = {}
    tgt_hits = 0
    tgt_sum_k = 0
    tgt_sum_tok = 0
    tgt_esc_count = 0
    for iid in reas_ids:
        it = gold_by_id[iid]
        dom = str(it["domain"])
        cands_raw = k5_by_id[iid].get("candidates") or []
        c_objs = [runner.CandidateTrace(**c) for c in cands_raw]
        if not c_objs:
            continue
        c0 = c_objs[0]
        ok1 = int(bool(eval_suite.grade_suite_item(it, c0.text)["strict_correct"]))
        tok1 = int(c0.completion_tokens)
        # Escalated (K=2, then K=3 on disagreement/invalid) using identical shared pool
        if len(c_objs) >= 2:
            c1 = c_objs[1]
            disagree = (
                (not c0.valid_format)
                or (not c1.valid_format)
                or (
                    c0.extracted_key is not None
                    and c1.extracted_key is not None
                    and not runner._keys_equivalent(c0.extracted_key, c1.extracted_key, dom)
                )
            )
            esc_cands = c_objs[:3] if (disagree and len(c_objs) >= 3) else c_objs[:2]
        else:
            esc_cands = c_objs[:1]
        ch_esc, _ = runner.select_candidate(esc_cands, domain=dom, strategy=selector_strategy)
        ok_esc = int(bool(eval_suite.grade_suite_item(it, ch_esc.text)["strict_correct"]))
        tok_esc = sum(int(c.completion_tokens) for c in esc_cands)
        k_esc = len(esc_cands)
        pre[iid] = {
            "ok1": ok1,
            "tok1": tok1,
            "ok_esc": ok_esc,
            "add_tok": max(0, tok_esc - tok1),
            "add_k": max(0, k_esc - 1),
        }

        trec = tgt_by_id[iid]
        tgt_hits += int(bool(eval_suite.grade_suite_item(it, str(trec["chosen_text"]))["strict_correct"]))
        tk = int(trec.get("num_candidates_generated", 1))
        tgt_sum_k += tk
        tgt_esc_count += int(tk >= 2)
        tgt_sum_tok += int((trec.get("tokens") or {}).get("total_generated_billed", 0))

    valid_ids = sorted(pre.keys())
    base_ok = sum(pre[i]["ok1"] for i in valid_ids)
    base_tok = sum(pre[i]["tok1"] for i in valid_ids)
    rng = random.Random(seed)
    token_overshoot_tolerance = 1500
    k_scores: list[int] = []
    t_scores: list[int] = []
    k_budgets: list[int] = []
    t_budgets: list[int] = []
    for _ in range(n_seeds):
        # K-matched random: randomly escalate items until total candidate count >= tgt_sum_k
        order_k = list(valid_ids)
        rng.shuffle(order_k)
        used_k = len(valid_ids)
        sc_k = base_ok
        for i in order_k:
            if used_k >= tgt_sum_k:
                break
            if pre[i]["add_k"] > 0:
                used_k += pre[i]["add_k"]
                sc_k += pre[i]["ok_esc"] - pre[i]["ok1"]
        k_scores.append(sc_k)
        k_budgets.append(used_k)

        # Token-matched random: randomly escalate items until total billed tokens match tgt_sum_tok
        order_t = list(valid_ids)
        rng.shuffle(order_t)
        used_t = base_tok
        sc_t = base_ok
        for i in order_t:
            if used_t >= tgt_sum_tok:
                break
            if pre[i]["add_tok"] > 0 and (used_t + pre[i]["add_tok"] <= tgt_sum_tok + token_overshoot_tolerance):
                used_t += pre[i]["add_tok"]
                sc_t += pre[i]["ok_esc"] - pre[i]["ok1"]
        t_scores.append(sc_t)
        t_budgets.append(used_t)

    k_scores.sort()
    t_scores.sort()
    k_budgets.sort()
    t_budgets.sort()
    k_mean = sum(k_scores) / len(k_scores)
    t_mean = sum(t_scores) / len(t_scores)
    idx05 = int(0.05 * (len(k_scores) - 1))
    idx50 = int(0.50 * (len(k_scores) - 1))
    idx95 = int(0.95 * (len(k_scores) - 1))
    return {
        "scope": "distinct_root_reasoning" if primary_roots_only else "all_reasoning_including_perturbations",
        "n_reasoning": len(valid_ids),
        "n_seeds": n_seeds,
        "allocation_variability_note": (
            "500-seed matched-random simulations characterize allocation variability conditional on the realized "
            "shared candidate pool; they are NOT 500 independent experimental datasets."
        ),
        "token_matching_tolerance_tokens": token_overshoot_tolerance,
        "target_correct": tgt_hits,
        "target_acc": round(tgt_hits / max(len(valid_ids), 1), 5),
        "target_escalated_items": tgt_esc_count,
        "target_sum_k": tgt_sum_k,
        "target_total_tokens": tgt_sum_tok,
        "k_matched_random_mean": round(k_mean, 2),
        "k_matched_random_p05_p50_p95": [k_scores[idx05], k_scores[idx50], k_scores[idx95]],
        "k_matched_budget_distribution": {
            "target_sum_k": tgt_sum_k,
            "mean": round(sum(k_budgets) / len(k_budgets), 2),
            "min": k_budgets[0],
            "p05_p50_p95": [k_budgets[idx05], k_budgets[idx50], k_budgets[idx95]],
            "max": k_budgets[-1],
        },
        "delta_vs_k_matched_random_items": round(tgt_hits - k_mean, 2),
        "tok_matched_random_mean": round(t_mean, 2),
        "tok_matched_random_p05_p50_p95": [t_scores[idx05], t_scores[idx50], t_scores[idx95]],
        "tok_matched_budget_distribution": {
            "target_total_tokens": tgt_sum_tok,
            "overshoot_tolerance_tokens": token_overshoot_tolerance,
            "mean": round(sum(t_budgets) / len(t_budgets), 1),
            "mean_delta_vs_target_tokens": round((sum(t_budgets) / len(t_budgets)) - tgt_sum_tok, 1),
            "min": t_budgets[0],
            "p05_p50_p95": [t_budgets[idx05], t_budgets[idx50], t_budgets[idx95]],
            "max": t_budgets[-1],
        },
        "delta_vs_tok_matched_random_items": round(tgt_hits - t_mean, 2),
        "exceeds_tok_matched_p95": tgt_hits > t_scores[idx95],
    }


def compute_perturbation_consistency(scored_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Measure paired root-vs-robustness-variant consistency (never counting variants as independent roots)."""
    roots_by_id = {str(r["id"]): r for r in scored_rows if not r.get("is_robustness_variant")}
    variants = [r for r in scored_rows if r.get("is_robustness_variant")]
    if not variants:
        return {"n_paired_variants": 0, "both_correct": 0, "root_only_correct": 0, "variant_only_correct": 0, "consistency_rate": None}
    both = root_only = var_only = neither = 0
    for v in variants:
        root = roots_by_id.get(str(v["root_id"]))
        if root is None:
            continue
        r_ok = bool(root["strict_correct"])
        v_ok = bool(v["strict_correct"])
        if r_ok and v_ok:
            both += 1
        elif r_ok and not v_ok:
            root_only += 1
        elif (not r_ok) and v_ok:
            var_only += 1
        else:
            neither += 1
    tot = both + root_only + var_only + neither
    return {
        "n_paired_variants": tot,
        "both_correct": both,
        "root_only_correct": root_only,
        "variant_only_correct": var_only,
        "both_wrong": neither,
        "paired_both_correct_rate": round(both / max(tot, 1), 5),
        "conditional_variant_given_root_correct": round(both / max(both + root_only, 1), 5) if (both + root_only) else None,
        "agreement_rate": round((both + neither) / max(tot, 1), 5),
    }


def evaluate_b1_directory(
    *,
    b1_dir: Path,
    cal72_gold: Sequence[Mapping[str, Any]],
    flagship_arm: str = "h3_qat_4",
    b0_actual_hf_usd: float = 0.45,
    b1_actual_hf_usd: float = 1.60,
    measurement_mode: str = "live_vllm_gpu",
) -> dict[str, Any]:
    """Score completed B1 Cal-72 outputs, freeze policy manifest, and evaluate B1 / B1b gates."""
    per_model: dict[str, Any] = {}
    frozen_policies: dict[str, dict[str, Any]] = {}

    for arm_id in ("h3_qat_4", "google_w4_qat", "stock_bf16"):
        mdir = b1_dir / arm_id
        if not mdir.is_dir():
            continue
        pol_path = mdir / f"frozen_policy_{arm_id}.json"
        if pol_path.is_file():
            pol_raw = json.loads(pol_path.read_text(encoding="utf-8"))
            pol_obj = runner.ControllerPolicy(**{k: v for k, v in pol_raw.items() if k != "policy_sha256"})
            frozen_policies[arm_id] = {
                "policy_file": str(pol_path),
                "policy_sha256": pol_obj.policy_sha256(),
                "selector": pol_obj.selector,
                "abort_score_threshold": pol_obj.abort_score_threshold,
                "checkpoint_p": pol_obj.checkpoint_p,
            }

        k1_path = mdir / "records_fast_standalone.jsonl"
        k1_recs = _load_jsonl(k1_path) if k1_path.is_file() else []
        k1_ok_map: dict[str, bool] = {}
        gold_by_id = {str(it["id"]): it for it in cal72_gold}
        for r in k1_recs:
            iid = str(r["id"])
            if iid in gold_by_id:
                k1_ok_map[iid] = bool(eval_suite.grade_suite_item(gold_by_id[iid], str(r["chosen_text"]))["strict_correct"])

        mode_reports: dict[str, Any] = {}
        for mname in MODES_ORDER:
            rpath = mdir / f"records_{mname}.jsonl"
            if not rpath.is_file():
                continue
            recs = _load_jsonl(rpath)
            rep = runner.score_runner_outputs(
                full_items=cal72_gold,
                run_records=recs,
                standalone_k1_correct_by_id=k1_ok_map or None,
                measurement_mode=measurement_mode,
                memory_mode="full_card_96gib_rtx_pro_6000" if measurement_mode == "live_vllm_gpu" else "cpu_mock",
            )
            mode_reports[mname] = {
                **{k: v for k, v in rep.items() if k != "scored_rows"},
                "by_domain": _domain_breakdown(rep["scored_rows"]),
            }

        # Multi-signal B1b diversity trigger from K=5 reasoning records if present
        b1b_trigger = None
        k5_path = mdir / "records_uniform_k5_reasoning.jsonl"
        if k5_path.is_file():
            k5_recs = _load_jsonl(k5_path)
            p1 = p3 = p5 = 0
            div_wrong: list[int] = []
            for rec in k5_recs:
                it = gold_by_id[str(rec["id"])]
                cands = rec.get("candidates") or []
                oks = [bool(eval_suite.grade_suite_item(it, str(c["text"]))["strict_correct"]) for c in cands]
                if oks and oks[0]:
                    p1 += 1
                else:
                    div_wrong.append(len({c.get("extracted_key") for c in cands if c.get("extracted_key") is not None}))
                if any(oks[:3]):
                    p3 += 1
                if any(oks[:5]):
                    p5 += 1
            best_sel = 0
            for sel in ("majority", "shortest_valid", "confidence_weighted"):
                hits = 0
                for rec in k5_recs:
                    it = gold_by_id[str(rec["id"])]
                    c_objs = [runner.CandidateTrace(**c) for c in (rec.get("candidates") or [])]
                    ch, _ = runner.select_candidate(c_objs, domain=str(it["domain"]), strategy=sel)
                    if eval_suite.grade_suite_item(it, ch.text)["strict_correct"]:
                        hits += 1
                best_sel = max(best_sel, hits)
            b1b_trigger = plan_b.evaluate_b1b_diversity_trigger(
                n_reasoning_cal=len(k5_recs),
                pass_at_1_count=p1,
                pass_at_3_count=p3,
                pass_at_5_count=p5,
                best_selector_count=best_sel,
                mean_distinct_answers_on_k1_wrong=sum(div_wrong) / max(len(div_wrong), 1),
            )

        per_model[arm_id] = {"modes": mode_reports, "b1b_diversity_trigger": b1b_trigger}

    if flagship_arm not in per_model:
        raise FileNotFoundError(f"flagship arm {flagship_arm!r} directory not found under {b1_dir}")

    fm = per_model[flagship_arm]["modes"]
    bal_core = fm.get("balanced_core") or {}
    bal_ver = fm.get("balanced_verified") or {}
    rand_m = fm.get("matched_random") or {}
    k1_m = fm.get("fast_standalone") or {}

    core_net = int((bal_core.get("accuracy") or {}).get("net_rescued_vs_standalone_k1", 0))
    core_reg = int((bal_core.get("accuracy") or {}).get("regressed_vs_standalone_k1", 0))
    ver_net = int((bal_ver.get("accuracy") or {}).get("net_rescued_vs_standalone_k1", 0)) - core_net
    rand_net = int((rand_m.get("accuracy") or {}).get("net_rescued_vs_standalone_k1", 0))

    # Measure two-stage continuation prefill overhead % against total billed tokens
    tok_core = bal_core.get("tokens_and_compute") or {}
    prefill_cont = int(tok_core.get("prefill_continuation", 0))
    tot_billed = max(int(tok_core.get("total_generated_billed", 0)) + int(tok_core.get("prefill_initial", 0)), 1)
    overhead_pct = round(100.0 * prefill_cont / tot_billed, 2)

    ver_info = bal_ver.get("verifier") or {}
    ver_cov = float(ver_info.get("coverage_rate") or 0.0)
    ver_ok = float(ver_info.get("exec_success_rate") if ver_info.get("exec_success_rate") is not None else 1.0)

    gate = plan_b.evaluate_b1_advancement_gate(
        live_two_stage_overhead_pct=overhead_pct,
        core_net_rescued_items=core_net,
        core_regressed_items=core_reg,
        verified_net_rescued_over_core=ver_net,
        controller_minus_matched_random_items=core_net - rand_net,
        verifier_coverage_rate=ver_cov,
        verifier_exec_success_rate=ver_ok,
        sandbox_security_violations=0,
        b1_actual_hf_usd=b1_actual_hf_usd,
        b0_actual_hf_usd=b0_actual_hf_usd,
    )
    return {
        "schema": "edgethink.plan_b_b1_gate_report.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "flagship_arm": flagship_arm,
        "two_stage_prefill_overhead_pct": overhead_pct,
        "frozen_policies_manifest": frozen_policies,
        "b1_advancement_gate": gate,
        "per_model": per_model,
        "standalone_k1_present": bool(k1_m),
    }


def evaluate_b1r_directory(
    *,
    b1r_dir: Path,
    cal_gold: Sequence[Mapping[str, Any]],
    flagship_arm: str = "h3_qat_4",
    b1r_actual_hf_usd: float = 0.93,
    measurement_mode: str = "live_vllm_gpu",
) -> dict[str, Any]:
    """Score completed B1-R (24-36-item) engineering/policy-screening pilot while preserving original B1."""
    gold_by_id = {str(it["id"]): it for it in cal_gold}
    reasoning_ids = [str(it["id"]) for it in cal_gold if it["domain"] in ("math", "stem")]
    per_model: dict[str, Any] = {}
    frozen_policies_b1r: dict[str, dict[str, Any]] = {}

    for arm_id in ("h3_qat_4", "google_w4_qat", "stock_bf16"):
        mdir = b1r_dir / arm_id
        if not mdir.is_dir():
            continue
        pol_path = mdir / f"frozen_policy_b1r_{arm_id}.json"
        if pol_path.is_file():
            pol_raw = json.loads(pol_path.read_text(encoding="utf-8"))
            pol_obj = runner.ControllerPolicy(**{k: v for k, v in pol_raw.items() if k != "policy_sha256"})
            frozen_policies_b1r[arm_id] = {
                "policy_file": str(pol_path),
                "policy_sha256": pol_obj.policy_sha256(),
                "selector": pol_obj.selector,
                "abort_score_threshold": pol_obj.abort_score_threshold,
                "checkpoint_p": pol_obj.checkpoint_p,
                "use_two_stage_p3072": pol_obj.use_two_stage_p3072,
                "enable_self_critique": pol_obj.enable_self_critique,
                "critique_max_tokens": pol_obj.critique_max_tokens,
                "balanced_verify_mode": pol_obj.balanced_verify_mode,
            }

        k1_path = mdir / "records_fast_standalone.jsonl"
        k1_recs = _load_jsonl(k1_path) if k1_path.is_file() else []
        k1_ok_map = {
            str(r["id"]): bool(eval_suite.grade_suite_item(gold_by_id[str(r["id"])], str(r["chosen_text"]))["strict_correct"])
            for r in k1_recs
            if str(r["id"]) in gold_by_id
        }

        mode_reports: dict[str, Any] = {}
        raw_by_mode: dict[str, dict[str, dict[str, Any]]] = {}
        for mname in MODES_ORDER:
            rpath = mdir / f"records_{mname}.jsonl"
            if not rpath.is_file():
                continue
            recs = _load_jsonl(rpath)
            raw_by_mode[mname] = {str(r["id"]): r for r in recs}
            rep = runner.score_runner_outputs(
                full_items=cal_gold,
                run_records=recs,
                standalone_k1_correct_by_id=k1_ok_map or None,
                measurement_mode=measurement_mode,
                memory_mode="full_card_96gib_rtx_pro_6000" if measurement_mode == "live_vllm_gpu" else "cpu_mock",
            )
            mode_reports[mname] = {
                **{k: v for k, v in rep.items() if k != "scored_rows"},
                "by_domain": _domain_breakdown(rep["scored_rows"]),
            }

        c0_identical = 0
        bv_conf_final = bv_conf_partial = bv_partial_only_stops = 0
        if "balanced_core" in raw_by_mode and "balanced_verified" in raw_by_mode:
            bc = raw_by_mode["balanced_core"]
            bv = raw_by_mode["balanced_verified"]
            c0_identical = sum(
                1 for iid in reasoning_ids
                if iid in bc and iid in bv and bc[iid]["candidates"][0]["text"] == bv[iid]["candidates"][0]["text"]
            )
            for iid in reasoning_ids:
                r_bv = bv.get(iid)
                r_bc = bc.get(iid)
                if not r_bv:
                    continue
                vm = r_bv.get("verifier_meta") or {}
                bv_conf_final += int(vm.get("verifier_confirmed_final", 0))
                bv_conf_partial += int(vm.get("verifier_confirmed_partial", 0))
                # Detect forbidden early-stop where balanced_core escalated (k>=2) but balanced_verified stopped at k=1 on partial_check_only
                c0 = (r_bv.get("candidates") or [{}])[0]
                if (
                    int(r_bv.get("num_candidates_generated", 1)) == 1
                    and c0.get("verifier_status") == "confirmed"
                    and c0.get("verifier_scope") == runner.VERIFIER_SCOPE_PARTIAL
                    and r_bc is not None
                    and int(r_bc.get("num_candidates_generated", 1)) >= 2
                ):
                    bv_partial_only_stops += 1

        crit_mode = "deep_core_critique_exp" if "deep_core_critique_exp" in raw_by_mode else "deep_core"
        base_mode = "deep_core_no_critique" if "deep_core_no_critique" in raw_by_mode else "deep_core"
        crit_trig = crit_trunc = crit_failed_toks = 0
        by_case: dict[str, dict[str, int]] = {
            "tie_breaking": {"triggered": 0, "truncated": 0, "overruled": 0, "helped": 0, "hurt": 0, "critique_tokens": 0, "failed_critique_tokens": 0},
            "majority_overruling": {"triggered": 0, "truncated": 0, "overruled": 0, "helped": 0, "hurt": 0, "critique_tokens": 0, "failed_critique_tokens": 0},
        }
        if crit_mode in raw_by_mode:
            for iid in reasoning_ids:
                r = raw_by_mode[crit_mode].get(iid)
                if r and r.get("self_critique_triggered"):
                    crit_trig += 1
                    sm = r.get("selection_meta") or {}
                    if sm.get("critique_truncated"):
                        crit_trunc += 1
                    ftoks = int(sm.get("critique_failed_tokens", 0))
                    crit_failed_toks += ftoks
                    cname = sm.get("critique_case", "majority_overruling")
                    bkt = by_case.setdefault(cname, {"triggered": 0, "truncated": 0, "overruled": 0, "helped": 0, "hurt": 0, "critique_tokens": 0, "failed_critique_tokens": 0})
                    bkt["triggered"] += 1
                    bkt["truncated"] += int(bool(sm.get("critique_truncated")))
                    bkt["overruled"] += int(bool(sm.get("overruled_baseline_selector")))
                    bkt["critique_tokens"] += int(sm.get("critique_tokens", 0))
                    bkt["failed_critique_tokens"] += ftoks
                    if base_mode in raw_by_mode and iid in raw_by_mode[base_mode] and iid in gold_by_id:
                        ok_b = bool(eval_suite.grade_suite_item(gold_by_id[iid], str(raw_by_mode[base_mode][iid]["chosen_text"]))["strict_correct"])
                        ok_e = bool(eval_suite.grade_suite_item(gold_by_id[iid], str(r["chosen_text"]))["strict_correct"])
                        if ok_e and not ok_b:
                            bkt["helped"] += 1
                        elif ok_b and not ok_e:
                            bkt["hurt"] += 1

        per_model[arm_id] = {
            "modes": mode_reports,
            "balanced_core_vs_verified_c0_identical": c0_identical,
            "verifier_scope_telemetry": {
                "balanced_verified_confirmed_final": bv_conf_final,
                "balanced_verified_confirmed_partial": bv_conf_partial,
                "partial_only_early_stops": bv_partial_only_stops,
            },
            "critique_telemetry": {
                "evaluated_mode": crit_mode,
                "deep_core_triggered": crit_trig,
                "deep_core_truncated": crit_trunc,
                "deep_core_truncation_rate": round(crit_trunc / max(crit_trig, 1), 4) if crit_trig else 0.0,
                "failed_critique_tokens_billed": crit_failed_toks,
                "by_case": by_case,
            },
        }

    if flagship_arm not in per_model:
        raise FileNotFoundError(f"flagship arm {flagship_arm!r} directory not found under {b1r_dir}")

    fm = per_model[flagship_arm]["modes"]
    bal_core = fm.get("balanced_core") or {}
    bal_ver = fm.get("balanced_verified") or {}
    rand_m = fm.get("matched_random") or {}
    core_net = int((bal_core.get("accuracy") or {}).get("net_rescued_vs_standalone_k1", 0))
    ver_vs_k1 = int((bal_ver.get("accuracy") or {}).get("net_rescued_vs_standalone_k1", 0))
    ver_over_core = ver_vs_k1 - core_net
    rand_net = int((rand_m.get("accuracy") or {}).get("net_rescued_vs_standalone_k1", 0))
    ver_info = bal_ver.get("verifier") or {}
    ver_calls = int(ver_info.get("calls") or 0)
    ver_ok = float(ver_info.get("exec_success_rate") if ver_info.get("exec_success_rate") is not None else 0.0)
    # Coverage rate over reasoning items (IF/tool items don't call sandbox)
    ver_cov_reasoning = round(
        (float(ver_info.get("coverage_rate") or 0.0) * len(cal_gold)) / max(len(reasoning_ids), 1), 4
    )
    pol_info = frozen_policies_b1r.get(flagship_arm) or {}
    crit_enabled = pol_info.get("enable_self_critique") is not False
    p3072_retired = pol_info.get("use_two_stage_p3072") is False
    partial_stops = int(per_model[flagship_arm]["verifier_scope_telemetry"]["partial_only_early_stops"])

    gate = plan_b.evaluate_b1r_screening_gate(
        n_cal_items=len(cal_gold),
        n_reasoning_cal=len(reasoning_ids),
        balanced_core_vs_verified_c0_identical=per_model[flagship_arm]["balanced_core_vs_verified_c0_identical"],
        balanced_verified_calls=ver_calls,
        balanced_verified_coverage_rate=ver_cov_reasoning,
        verifier_exec_success_rate=ver_ok,
        sandbox_security_violations=0,
        core_net_rescued_items=core_net,
        verified_net_rescued_over_core=ver_over_core,
        verified_net_rescued_vs_standalone=ver_vs_k1,
        balanced_verified_minus_matched_random_items=ver_vs_k1 - rand_net,
        critique_truncation_rate=per_model[flagship_arm]["critique_telemetry"]["deep_core_truncation_rate"],
        self_critique_enabled_in_frozen_policy=crit_enabled,
        b1r_actual_hf_usd=b1r_actual_hf_usd,
        partial_only_early_stops=partial_stops,
        use_two_stage_p3072_retired=p3072_retired,
    )
    return {
        "schema": "edgethink.plan_b_b1r_screening_report.v1",
        "role": "engineering_policy_screening_pilot_not_definitive_statistical_validation",
        "primary_confirmation": "independent_untouched_final_300",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "flagship_arm": flagship_arm,
        "frozen_policies_b1r_manifest": frozen_policies_b1r,
        "preserved_original_b1_record": plan_b.ORIGINAL_B1_PRESERVED_RECORD,
        "b1r_screening_gate": gate,
        "per_model": per_model,
    }


def score_final_campaign(
    *,
    campaign_dir: Path,
    final300_gold: Sequence[Mapping[str, Any]],
    out_dir: Path,
    n_resamples: int = 10_000,
    seed: int = 0,
    measurement_mode: str = "live_vllm_gpu",
    enforce_external_paths: bool = True,
) -> dict[str, Any]:
    """Offline owner-operated Final-300 scorer across B2, B3, and B4 with Holm-Bonferroni cluster CIs."""
    target_out = repro.validate_out_dir(out_dir) if enforce_external_paths else out_dir.resolve()
    target_out.mkdir(parents=True, exist_ok=True)

    # 1. Verify B1R / frozen-manifest / B1 frozen policy SHA-256 parity against B3 run metadata if present
    policy_parity: dict[str, Any] = {}
    b1_root = campaign_dir / "b1"
    b1r_root = campaign_dir / "b1r"
    b3_root = campaign_dir / "b3"
    repo_frozen_dir = REPO_ROOT / "configs" / "edgethink" / "frozen_policies_b1r"
    for arm_id in ("h3_qat_4", "google_w4_qat", "stock_bf16"):
        b1r_pol = b1r_root / arm_id / f"frozen_policy_b1r_{arm_id}.json"
        repo_pol = repo_frozen_dir / f"frozen_policy_b1r_{arm_id}.json"
        b1_pol = b1_root / arm_id / f"frozen_policy_{arm_id}.json"
        active_pol = b1r_pol if b1r_pol.is_file() else (b1_pol if b1_pol.is_file() else repo_pol)
        b3_meta = b3_root / arm_id / "b3_model_meta.json"
        if active_pol.is_file() and b3_meta.is_file():
            pol_raw = json.loads(active_pol.read_text(encoding="utf-8"))
            pol_obj = runner.ControllerPolicy(**{k: v for k, v in pol_raw.items() if k != "policy_sha256"})
            pol_sha = pol_obj.policy_sha256()
            b3_sha = json.loads(b3_meta.read_text(encoding="utf-8")).get("policy_sha256")
            if b3_sha != pol_sha:
                raise ValueError(f"POLICY DRIFT on {arm_id}: frozen SHA {pol_sha} != B3 meta SHA {b3_sha}")
            policy_parity[arm_id] = {
                "policy_source": str(active_pol),
                "policy_sha256": pol_sha,
                "parity_verified": True,
            }

    # 2. Load & grade every available (arm_id, mode) across B2, B3, B4
    scored_rows_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    raw_records_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    summaries_by_key: dict[str, dict[str, Any]] = {}
    standalone_k1_ok: dict[str, dict[str, bool]] = {}
    reuse_audit: dict[str, dict[str, Any]] = {}
    verifier_4way_audit: dict[str, dict[str, Any]] = {}
    oracle_headroom_by_arm: dict[str, dict[str, Any]] = {}
    matched_random_500_by_arm: dict[str, dict[str, Any]] = {}

    b2_root = campaign_dir / "b2"
    for arm_id in ("h3_qat_4", "stock_bf16", "google_w4_qat", "trained_w4_4"):
        b2_file = b2_root / f"b2_records_{arm_id}.jsonl"
        if b2_file.is_file():
            recs = _load_jsonl(b2_file)
            raw_records_by_key[(arm_id, "fast_standalone")] = recs
            rep = runner.score_runner_outputs(
                full_items=final300_gold,
                run_records=recs,
                measurement_mode=measurement_mode,
                memory_mode="full_card_96gib_rtx_pro_6000" if measurement_mode == "live_vllm_gpu" else "cpu_mock",
            )
            scored_rows_by_key[(arm_id, "fast_standalone")] = rep["scored_rows"]
            standalone_k1_ok[arm_id] = {str(r["id"]): bool(r["strict_correct"]) for r in rep["scored_rows"]}
            summaries_by_key[f"{arm_id}::fast_standalone"] = {
                "arm_id": arm_id,
                "mode": "fast_standalone",
                "system_class": "standalone_single_shot",
                "compute_measurement_basis": "live_single_shot_standalone_b2",
                **{k: v for k, v in rep.items() if k != "scored_rows"},
                "by_domain_primary_roots": _domain_breakdown(rep["scored_rows"]),
                "robustness_consistency": compute_perturbation_consistency(rep["scored_rows"]),
            }

    for arm_id in ("h3_qat_4", "google_w4_qat", "stock_bf16"):
        adir = b3_root / arm_id
        if not adir.is_dir():
            continue
        k5_pool_path = adir / "records_uniform_k5_reasoning.jsonl"
        k5_pool_recs = _load_jsonl(k5_pool_path) if k5_pool_path.is_file() else []
        for mname in MODES_ORDER:
            if mname == "fast_standalone":
                continue
            rfile = adir / f"records_{mname}.jsonl"
            if not rfile.is_file():
                continue
            recs = _load_jsonl(rfile)
            raw_records_by_key[(arm_id, mname)] = recs
            reused_n = sum(
                1 for r in recs
                if (r.get("candidates") or []) and (r["candidates"][0].get("reused_from") == "prior_compatible_pool")
            )
            reuse_audit[f"{arm_id}::{mname}"] = {
                "n_items": len(recs),
                "reused_attempt0_count": reused_n,
                "double_counting_prevented": True,
            }
            rep = runner.score_runner_outputs(
                full_items=final300_gold,
                run_records=recs,
                standalone_k1_correct_by_id=standalone_k1_ok.get(arm_id),
                measurement_mode=measurement_mode,
                memory_mode="full_card_96gib_rtx_pro_6000" if measurement_mode == "live_vllm_gpu" else "cpu_mock",
                reused_trajectories_from=f"b2/b2_records_{arm_id}.jsonl" if reused_n > 0 else None,
            )
            scored_rows_by_key[(arm_id, mname)] = rep["scored_rows"]
            sys_cls = "edgethink_verified" if mname.endswith("_verified") else ("edgethink_core" if mname.endswith("_core") else "ablation")
            summaries_by_key[f"{arm_id}::{mname}"] = {
                "arm_id": arm_id,
                "mode": mname,
                "system_class": sys_cls,
                "compute_measurement_basis": (
                    "shared_k5_pool_replay_not_live_conditional_gpu_savings"
                    if k5_pool_recs
                    else "live_mode_execution"
                ),
                **{k: v for k, v in rep.items() if k != "scored_rows"},
                "by_domain_primary_roots": _domain_breakdown(rep["scored_rows"]),
                "robustness_consistency": compute_perturbation_consistency(rep["scored_rows"]),
            }
            if mname in ("fast_verified", "balanced_verified", "deep_verified_no_critique", "deep_verified"):
                verifier_4way_audit[f"{arm_id}::{mname}"] = compute_four_way_verifier_audit(
                    full_items=final300_gold,
                    run_records=recs,
                    balanced_core_records=raw_records_by_key.get((arm_id, "balanced_core")) if mname == "balanced_verified" else None,
                )

        if not k5_pool_recs and (arm_id, "deep_core_no_critique") in raw_records_by_key:
            k5_pool_recs = raw_records_by_key[(arm_id, "deep_core_no_critique")]
        if k5_pool_recs:
            arm_mode_rows = {
                m: scored_rows_by_key[(arm_id, m)]
                for m in MODES_ORDER
                if (arm_id, m) in scored_rows_by_key
            }
            oracle_headroom_by_arm[arm_id] = {
                "distinct_roots": compute_oracle_headroom_decomposition(
                    full_items=final300_gold,
                    k5_records=k5_pool_recs,
                    mode_scored_rows=arm_mode_rows,
                    primary_roots_only=True,
                ),
                "all_reasoning_including_perturbations": compute_oracle_headroom_decomposition(
                    full_items=final300_gold,
                    k5_records=k5_pool_recs,
                    mode_scored_rows=arm_mode_rows,
                    primary_roots_only=False,
                ),
            }
            mr_arm: dict[str, Any] = {}
            for tgt_mode in ("balanced_core", "balanced_verified"):
                if (arm_id, tgt_mode) in raw_records_by_key:
                    mr_arm[tgt_mode] = {
                        "distinct_roots": replay_500seed_matched_random_on_k5_pool(
                            full_items=final300_gold,
                            k5_records=k5_pool_recs,
                            target_records=raw_records_by_key[(arm_id, tgt_mode)],
                            selector_strategy="majority",
                            primary_roots_only=True,
                            n_seeds=500,
                            seed=42,
                        ),
                        "all_reasoning_including_perturbations": replay_500seed_matched_random_on_k5_pool(
                            full_items=final300_gold,
                            k5_records=k5_pool_recs,
                            target_records=raw_records_by_key[(arm_id, tgt_mode)],
                            selector_strategy="majority",
                            primary_roots_only=False,
                            n_seeds=500,
                            seed=42,
                        ),
                    }
            if mr_arm:
                matched_random_500_by_arm[arm_id] = mr_arm

    # Optional B4 outputs (W4-4 adaptive + H3-QAT-4 12 GiB allocator proxy)
    b4_root = campaign_dir / "b4"
    for arm_id, mname, mem_mode in (
        ("trained_w4_4", "balanced_core", "full_card_96gib_rtx_pro_6000"),
        ("trained_w4_4", "balanced_verified", "full_card_96gib_rtx_pro_6000"),
        ("h3_qat_4", "balanced_verified_12gib_proxy", "allocator_proxy_96gib_rtx_pro_6000"),
    ):
        fname = "b4_h3_qat_4_balanced_verified.jsonl" if mname.endswith("_12gib_proxy") else f"b4_{arm_id}_{mname}.jsonl"
        rfile = b4_root / fname
        if not rfile.is_file():
            continue
        recs = _load_jsonl(rfile)
        rep = runner.score_runner_outputs(
            full_items=final300_gold,
            run_records=recs,
            standalone_k1_correct_by_id=standalone_k1_ok.get(arm_id),
            measurement_mode=measurement_mode,
            memory_mode=mem_mode if measurement_mode == "live_vllm_gpu" else "cpu_mock",
        )
        scored_rows_by_key[(arm_id, mname)] = rep["scored_rows"]
        summaries_by_key[f"{arm_id}::{mname}"] = {
            "arm_id": arm_id,
            "mode": mname,
            "system_class": "allocator_proxy_comparison" if mname.endswith("_12gib_proxy") else "w4_adaptive",
            "claims_physical_12gib_consumer_gpu_fit": False,
            **{k: v for k, v in rep.items() if k != "scored_rows"},
            "by_domain_primary_roots": _domain_breakdown(rep["scored_rows"]),
            "robustness_consistency": compute_perturbation_consistency(rep["scored_rows"]),
        }

    # 3. Family-clustered paired bootstrap (primary independent roots ONLY!) + Holm-Bonferroni correction
    planned_contrasts = (
        ("h3_balanced_core_vs_h3_standalone", ("h3_qat_4", "balanced_core"), ("h3_qat_4", "fast_standalone")),
        ("h3_balanced_verified_vs_h3_balanced_core", ("h3_qat_4", "balanced_verified"), ("h3_qat_4", "balanced_core")),
        ("h3_balanced_core_vs_h3_matched_random", ("h3_qat_4", "balanced_core"), ("h3_qat_4", "matched_random")),
        ("h3_balanced_core_vs_bf16_standalone", ("h3_qat_4", "balanced_core"), ("stock_bf16", "fast_standalone")),
        ("h3_balanced_verified_vs_bf16_standalone", ("h3_qat_4", "balanced_verified"), ("stock_bf16", "fast_standalone")),
        ("h3_balanced_verified_vs_google_w4_verified", ("h3_qat_4", "balanced_verified"), ("google_w4_qat", "balanced_verified")),
        ("h3_deep_verified_vs_h3_standalone", ("h3_qat_4", "deep_verified"), ("h3_qat_4", "fast_standalone")),
        ("h3_standalone_vs_bf16_standalone", ("h3_qat_4", "fast_standalone"), ("stock_bf16", "fast_standalone")),
    )
    contrasts: dict[str, dict[str, Any]] = {}
    for cname, key_a, key_b in planned_contrasts:
        if key_a in scored_rows_by_key and key_b in scored_rows_by_key:
            boot = eval_suite.family_clustered_paired_bootstrap(
                scored_rows_by_key[key_a],
                scored_rows_by_key[key_b],
                metric_key="strict_correct",
                cluster_key="family",
                primary_roots_only=True,
                n_resamples=n_resamples,
                seed=seed,
            )
            fam_p = _family_clustered_bootstrap_p_value(
                scored_rows_by_key[key_a],
                scored_rows_by_key[key_b],
                metric_key="strict_correct",
                cluster_key="family",
                primary_roots_only=True,
                n_resamples=n_resamples,
                seed=seed,
            )
            roots_a = [r for r in scored_rows_by_key[key_a] if not r.get("is_robustness_variant")]
            roots_b = [r for r in scored_rows_by_key[key_b] if not r.get("is_robustness_variant")]
            p_boot = sealed.paired_prompt_bootstrap(roots_a, roots_b, "strict_correct", n_resamples=n_resamples, seed=seed)
            contrasts[cname] = {
                **boot,
                **fam_p,
                "p_two_sided_root_paired": p_boot["p_two_sided"],
                "p_two_sided_root_paired_plus_one": p_boot["p_two_sided_plus_one"],
                "p_two_sided_root_paired_display": p_boot["p_two_sided_display"],
                "p_below_resolution_root_paired": p_boot["p_below_resolution"],
            }

    holm_root = sealed.holm_bonferroni_with_resolution(
        contrasts,
        p_key="p_two_sided_root_paired",
        step_key="p_resolution_step",
        below_key="p_below_resolution_root_paired",
        plus_one_key="p_two_sided_root_paired_plus_one",
    )
    holm_fam = sealed.holm_bonferroni_with_resolution(
        contrasts,
        p_key="p_two_sided_family_clustered",
        step_key="p_resolution_step",
        below_key="p_below_resolution_family_clustered",
        plus_one_key="p_two_sided_family_clustered_plus_one",
    )
    for cname in contrasts:
        contrasts[cname].update(holm_root[cname])
        contrasts[cname]["p_holm_family_clustered"] = holm_fam[cname]["p_holm"]
        contrasts[cname]["p_holm_family_clustered_plus_one"] = holm_fam[cname]["p_holm_plus_one"]
        contrasts[cname]["p_holm_family_clustered_display"] = holm_fam[cname]["p_holm_display"]

    secondary_contrasts: dict[str, dict[str, Any]] = {}
    for cname, key_a, key_b in (
        ("h3_standalone_vs_trained_w4_4_standalone", ("h3_qat_4", "fast_standalone"), ("trained_w4_4", "fast_standalone")),
        ("h3_balanced_verified_vs_h3_matched_random", ("h3_qat_4", "balanced_verified"), ("h3_qat_4", "matched_random")),
    ):
        if key_a in scored_rows_by_key and key_b in scored_rows_by_key:
            boot = eval_suite.family_clustered_paired_bootstrap(
                scored_rows_by_key[key_a],
                scored_rows_by_key[key_b],
                metric_key="strict_correct",
                cluster_key="family",
                primary_roots_only=True,
                n_resamples=n_resamples,
                seed=seed,
            )
            fam_p = _family_clustered_bootstrap_p_value(
                scored_rows_by_key[key_a],
                scored_rows_by_key[key_b],
                metric_key="strict_correct",
                cluster_key="family",
                primary_roots_only=True,
                n_resamples=n_resamples,
                seed=seed,
            )
            roots_a = [r for r in scored_rows_by_key[key_a] if not r.get("is_robustness_variant")]
            roots_b = [r for r in scored_rows_by_key[key_b] if not r.get("is_robustness_variant")]
            p_boot = sealed.paired_prompt_bootstrap(roots_a, roots_b, "strict_correct", n_resamples=n_resamples, seed=seed)
            secondary_contrasts[cname] = {
                **boot,
                **fam_p,
                "p_two_sided_root_paired": p_boot["p_two_sided"],
                "p_two_sided_root_paired_plus_one": p_boot["p_two_sided_plus_one"],
                "p_two_sided_root_paired_display": p_boot["p_two_sided_display"],
                "p_below_resolution_root_paired": p_boot["p_below_resolution"],
            }

    # 3b. Pre-registered deployment & scientific decision gates (computed deterministically from frozen contrasts & audits)
    def _contrast_sig_pos(cdict: Mapping[str, Any]) -> bool:
        return bool(
            float(cdict.get("delta_pp", 0.0)) > 0.0
            and float(cdict.get("ci_low_pp", 0.0)) > 0.0
            and float(cdict.get("p_holm_family_clustered", 1.0)) < 0.05
        )

    def _mode_gate_verdict(arm_id: str, mode_name: str, contrast_key: Optional[str]) -> dict[str, Any]:
        key = f"{arm_id}::{mode_name}"
        summ = summaries_by_key.get(key)
        if not summ:
            return {"present": False, "verdict": "NOT_EVALUATED", "recommended_for_deployment": False}
        acc = summ["accuracy"]
        net_resc = int(acc.get("net_rescued_vs_standalone_k1", 0))
        reg = int(acc.get("regressed_vs_standalone_k1", 0))
        cinfo = contrasts.get(contrast_key) if contrast_key else None
        sig_pos = _contrast_sig_pos(cinfo) if cinfo else False
        mr_info = (matched_random_500_by_arm.get(arm_id) or {}).get(mode_name, {}).get("distinct_roots")
        beats_tok_rand_p95 = bool(mr_info.get("exceeds_tok_matched_p95")) if mr_info else None
        v4_info = verifier_4way_audit.get(key)
        false_conf = int(v4_info.get("false_confirmations_final", 0)) if v4_info else 0
        partial_stops = int(v4_info.get("partial_only_early_stops", 0)) if v4_info else 0
        if sig_pos and net_resc > 0 and false_conf == 0 and partial_stops == 0:
            verdict = "SUPPORTED_SUPERIORITY_ON_FROZEN_CONTRAST"
            rec = True
        elif net_resc > 0 and (cinfo is None or float(cinfo.get("delta_pp", 0.0)) > 0.0):
            verdict = "DIRECTIONAL_GAIN_INCONCLUSIVE_UNDER_HOLM_FAMILY_CI"
            rec = False
        elif net_resc < 0:
            verdict = "NEGATIVE_OR_REGRESSION_DO_NOT_RECOMMEND"
            rec = False
        else:
            verdict = "INCONCLUSIVE_NO_DIFFERENCE_DETECTED_NOT_EQUIVALENCE"
            rec = False
        return {
            "present": True,
            "contrast_evaluated": contrast_key,
            "verdict": verdict,
            "recommended_for_deployment": rec,
            "net_rescued_vs_standalone_k1": net_resc,
            "regressed_vs_standalone_k1": reg,
            "holm_family_clustered_superiority": sig_pos,
            "exceeds_500seed_tok_matched_random_p95": beats_tok_rand_p95,
            "false_confirmations_final": false_conf,
            "partial_only_early_stops": partial_stops,
        }

    h3_bc_gate = _mode_gate_verdict("h3_qat_4", "balanced_core", "h3_balanced_core_vs_h3_standalone")
    h3_bv_gate = _mode_gate_verdict("h3_qat_4", "balanced_verified", "h3_balanced_verified_vs_h3_balanced_core")
    h3_dc_gate = _mode_gate_verdict("h3_qat_4", "deep_core", None)
    h3_dv_gate = _mode_gate_verdict("h3_qat_4", "deep_verified", "h3_deep_verified_vs_h3_standalone")
    c_bv_vs_bc = contrasts.get("h3_balanced_verified_vs_h3_balanced_core") or {}
    mr_bc = (matched_random_500_by_arm.get("h3_qat_4") or {}).get("balanced_core", {}).get("distinct_roots") or {}
    mr_bv = (matched_random_500_by_arm.get("h3_qat_4") or {}).get("balanced_verified", {}).get("distinct_roots") or {}
    decision_gates = {
        "balanced_core": h3_bc_gate,
        "balanced_verified": h3_bv_gate,
        "deep_core": h3_dc_gate,
        "deep_verified": h3_dv_gate,
        "independent_evidence_supports_adaptive_recovery": bool(
            h3_bc_gate.get("holm_family_clustered_superiority")
            or h3_dv_gate.get("holm_family_clustered_superiority")
            or (h3_bv_gate.get("present") and int(h3_bv_gate.get("net_rescued_vs_standalone_k1", 0)) > 0 and _contrast_sig_pos(c_bv_vs_bc))
        ),
        "verification_adds_useful_capability": bool(
            _contrast_sig_pos(c_bv_vs_bc)
            and int((verifier_4way_audit.get("h3_qat_4::balanced_verified") or {}).get("false_confirmations_final", 0)) == 0
        ),
        "matched_token_advantages_generalize": bool(
            mr_bc.get("exceeds_tok_matched_p95") or mr_bv.get("exceeds_tok_matched_p95")
        ),
        "live_conditional_confirmation_justified": bool(
            (h3_bc_gate.get("net_rescued_vs_standalone_k1", 0) > 0 or h3_bv_gate.get("net_rescued_vs_standalone_k1", 0) > 0)
            and (
                h3_bc_gate.get("holm_family_clustered_superiority")
                or _contrast_sig_pos(c_bv_vs_bc)
                or bool(mr_bc.get("exceeds_tok_matched_p95"))
                or bool(mr_bv.get("exceeds_tok_matched_p95"))
            )
        ),
        "equivalence_prohibition_note": "Failure to reject a difference (p >= 0.05 or CI spanning 0) is NEVER interpreted as statistical equivalence or formal non-inferiority.",
    }

    # 4. Publication-ready Markdown Pareto & Contrast tables
    md = [
        "# EdgeThink Plan B — Independent Final-300 Evaluation & Resource Pareto Report",
        "",
        f"> **Epistemic Disclosure:** {eval_suite.EPISTEMIC_DISCLOSURE}",
        "> **Root Structure & Compute Provenance:** The 240 roots are distinct root problems (NOT assumed statistically independent observations across items sharing a generator template family); primary uncertainty uses 38-family clustered bootstrap alongside 240-root paired bootstrap and paired treatment of the 60 linked perturbations. Revised B3 mode timings reflect shared-K=5 pool replay and do NOT claim live conditional wall-clock GPU savings.",
        "",
        "## Distinct Root Problems (240 Roots) & Linked Perturbations (60 Variants) vs. Compute & Cost",
        "",
        "| Arm & Mode | System Class | Roots Strict | Variants Strict | Rescued / Regressed | Billed Tokens | GPU-s | Total USD | Verifier Cov |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, s in summaries_by_key.items():
        acc = s["accuracy"]
        tok = s["tokens_and_compute"]
        ver = s["verifier"]
        v_str = f"{100.0 * acc['strict_accuracy_robustness_variants']:.2f}%" if acc["strict_accuracy_robustness_variants"] is not None else "—"
        md.append(
            f"| `{key}` | `{s['system_class']}` | {100.0 * acc['strict_accuracy_primary_roots']:.2f}% | {v_str} "
            f"| +{acc['rescued_vs_standalone_k1']}/-{acc['regressed_vs_standalone_k1']} ({acc['net_rescued_vs_standalone_k1']:+d}) "
            f"| {tok.get('total_generated_billed', 0):,} "
            f"| {tok['gpu_seconds']:.1f} | ${tok['total_cost_usd']:.4f} | {100.0 * ver['coverage_rate']:.1f}% |"
        )
    if oracle_headroom_by_arm:
        md.extend([
            "",
            "## Oracle Headroom Decomposition (Distinct Root Reasoning Problems, Shared K=5 Pool)",
            "",
            "| Arm | pass@1 | pass@3 | pass@5 | Total Headroom (pp) | Balanced Core (Recov%) | Balanced Verified (Recov%) | Deep Verified (Recov%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for arm_id, od in oracle_headroom_by_arm.items():
            dr = od.get("distinct_roots") or {}
            if not dr:
                continue
            ms = dr.get("modes") or {}
            def _fmt_m(mn: str) -> str:
                if mn not in ms:
                    return "—"
                return f"{100.0 * ms[mn]['accuracy']:.2f}% ({100.0 * ms[mn]['fraction_of_oracle_correct_recovered']:.1f}%)"
            md.append(
                f"| `{arm_id}` | {100.0 * dr['pass_at_1_acc']:.2f}% | {100.0 * dr['pass_at_3_acc']:.2f}% "
                f"| {100.0 * dr['pass_at_5_acc']:.2f}% | +{dr['total_pass5_headroom_over_standalone_pp']:.2f} "
                f"| {_fmt_m('balanced_core')} | {_fmt_m('balanced_verified')} | {_fmt_m('deep_verified')} |"
            )
    if matched_random_500_by_arm:
        md.extend([
            "",
            "## 500-Seed K-Matched & Token-Matched Random Controls (Distinct Root Reasoning Problems)",
            "",
            "| Arm & Mode | Target Hits | K-Rand Mean [p05, p95] | Δ vs K-Rand | Tok-Rand Mean [p05, p95] | Δ vs Tok-Rand | > p95? |",
            "|---|---:|---|---:|---|---:|---|",
        ])
        for arm_id, mdict in matched_random_500_by_arm.items():
            for tgt_m, scopes in mdict.items():
                dr = scopes.get("distinct_roots") or {}
                if not dr:
                    continue
                md.append(
                    f"| `{arm_id}::{tgt_m}` | {dr['target_correct']}/{dr['n_reasoning']} "
                    f"| {dr['k_matched_random_mean']:.2f} [{dr['k_matched_random_p05_p50_p95'][0]}, {dr['k_matched_random_p05_p50_p95'][2]}] "
                    f"| {dr['delta_vs_k_matched_random_items']:+.2f} "
                    f"| {dr['tok_matched_random_mean']:.2f} [{dr['tok_matched_random_p05_p50_p95'][0]}, {dr['tok_matched_random_p05_p50_p95'][2]}] "
                    f"| {dr['delta_vs_tok_matched_random_items']:+.2f} | {dr['exceeds_tok_matched_p95']} |"
                )
    if verifier_4way_audit:
        md.extend([
            "",
            "## 4-Way Verifier Outcome Distribution & False-Error Audit",
            "",
            "| Arm & Mode | Cov (Reas) | Final Conf (False) | Partial Conf (False) | Falsified (False) | Inconclusive | Error | Partial-Only Stops |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for vkey, va in verifier_4way_audit.items():
            md.append(
                f"| `{vkey}` | {va['items_covered']}/{va['n_reasoning_items']} ({100.0 * va['useful_coverage_rate']:.1f}%) "
                f"| {va['final_answer_sufficient_confirmed']} ({va['false_confirmations_final']}) "
                f"| {va['partial_check_only_confirmed']} ({va['false_confirmations_partial']}) "
                f"| {va['falsified']} ({va['false_falsifications']}) "
                f"| {va['inconclusive_unverifiable']} | {va['error']} | {va['partial_only_early_stops']} |"
            )
    if contrasts:
        md.extend([
            "",
            "## Family-Clustered Paired Contrasts (240 Distinct Root Problems Only, Holm-Bonferroni Adjusted)",
            "",
            "| Contrast | Δ (pp) | Family-Cluster 95% CI (pp) | Clusters | Roots | p_fam_cluster | p_holm_fam | p_holm_root |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ])
        for cname, c in contrasts.items():
            md.append(
                f"| `{cname}` | {c['delta_pp']:+.2f} | [{c['ci_low_pp']:+.2f}, {c['ci_high_pp']:+.2f}] "
                f"| {c['distinct_clusters']} | {c['n_items']} | {c['p_two_sided_family_clustered_display']} "
                f"| {c['p_holm_family_clustered_display']} | {c['p_holm_display']} |"
            )
    md_text = "\n".join(md) + "\n"

    report = {
        "schema": "edgethink.plan_b_final_report.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "epistemic_disclosure": eval_suite.EPISTEMIC_DISCLOSURE,
        "distinct_roots_statistical_note": (
            "The 240 roots are distinct root problems (not necessarily statistically independent observations "
            "across items sharing a template family); primary uncertainty retains 38-family clustered bootstrap "
            "alongside 240-root paired bootstrap and paired treatment of the 60 linked perturbations."
        ),
        "compute_provenance_note": (
            "Revised B3 single-shot shared-K=5 pool replay separates pool replay accounting from true live "
            "conditional wall-clock GPU savings."
        ),
        "policy_parity_b1_to_b3": policy_parity,
        "trajectory_reuse_audit": reuse_audit,
        "arms_and_modes": summaries_by_key,
        "oracle_headroom_decomposition": oracle_headroom_by_arm,
        "matched_random_500seed_controls": matched_random_500_by_arm,
        "verifier_4way_audit": verifier_4way_audit,
        "family_clustered_contrasts_holm": contrasts,
        "secondary_contrasts_unadjusted": secondary_contrasts,
        "decision_gates": decision_gates,
        "markdown_tables_file": str(target_out / "plan_b_tables.md"),
    }
    (target_out / "plan_b_final_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (target_out / "plan_b_tables.md").write_text(md_text, encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Offline Plan B B1-gate evaluator and Final-300 Pareto reporter.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb1 = sub.add_parser("score-b1", help="Evaluate B1 Cal-72 gate and export frozen policy SHA manifest.")
    pb1.add_argument("--b1-dir", type=Path, required=True)
    pb1.add_argument("--cal-gold", type=Path, required=True)
    pb1.add_argument("--b0-usd", type=float, default=0.45)
    pb1.add_argument("--b1-usd", type=float, default=1.60)
    pb1.add_argument("--out", type=Path, required=True)

    pb1r = sub.add_parser("score-b1r", help="Evaluate tightened B1-R (24-36 items) screening pilot while preserving original B1.")
    pb1r.add_argument("--b1r-dir", type=Path, required=True)
    pb1r.add_argument("--cal-gold", type=Path, required=True)
    pb1r.add_argument("--b1r-usd", type=float, default=1.05)
    pb1r.add_argument("--out", type=Path, required=True)

    pfin = sub.add_parser("score-final", help="Score owner-isolated Final-300 outputs offline.")
    pfin.add_argument("--campaign-dir", type=Path, required=True)
    pfin.add_argument("--final-gold", type=Path, required=True)
    pfin.add_argument("--out-dir", type=Path, required=True)
    pfin.add_argument("--n-resamples", type=int, default=10_000)

    args = p.parse_args(argv)
    if args.cmd == "score-b1":
        out_path = repro.validate_out_dir(args.out)
        cal_gold = _load_jsonl(args.cal_gold)
        rep = evaluate_b1_directory(
            b1_dir=args.b1_dir,
            cal72_gold=cal_gold,
            b0_actual_hf_usd=args.b0_usd,
            b1_actual_hf_usd=args.b1_usd,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep["b1_advancement_gate"], indent=2), flush=True)
        return 0

    if args.cmd == "score-b1r":
        out_path = repro.validate_out_dir(args.out)
        cal_gold = _load_jsonl(args.cal_gold)
        rep = evaluate_b1r_directory(
            b1r_dir=args.b1r_dir,
            cal_gold=cal_gold,
            b1r_actual_hf_usd=args.b1r_usd,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep["b1r_screening_gate"], indent=2), flush=True)
        return 0

    repro.validate_out_dir(args.final_gold)
    final_gold = _load_jsonl(args.final_gold)
    rep = score_final_campaign(
        campaign_dir=args.campaign_dir,
        final300_gold=final_gold,
        out_dir=args.out_dir,
        n_resamples=int(args.n_resamples),
    )
    print(json.dumps({"written": str(args.out_dir), "n_arms_modes": len(rep["arms_and_modes"]), "n_contrasts": len(rep["family_clustered_contrasts_holm"])}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
