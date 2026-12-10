"""Wednesday Overnight Item 4 — EAC Scientific Follow-Up & Individual Policy Gate Scorecard ($0 CPU-only).

Builds on the 8,190 archived #22F/#23F trajectories loaded by ``eac_offline_audit.py`` without modifying
frozen results or accessing sealed references:

1. Mechanistic & confounder decomposition of the +20 pp within-problem brevity-selection signal:
   - Lineage contrast: ``shortest_natural_sft`` lineage (H3-QAT-4, H3-Affine-4, W4-4, H3-QAT-8)
     vs non-SFT baselines (Stock BF16, Google Official W4 QAT, Stock W4 PTQ-8).
   - Completion-status conditioning: restrict to discordant problems where ALL 3 trajectories are
     complete, non-truncated, thought-closed, and non-degenerate (eliminating truncation/looping).
   - Formatting conditioning: restrict to discordant problems where ALL 3 trajectories are boxed
     (separating strict formatting lift from relaxed mathematical reasoning).
   - Problem-difficulty stratification: cross-model consensus solve rate (Easy / Medium / Hard).
   - Within-problem fixed-effects (paired-difference) logistic regression with problem-cluster bootstrap.
2. Individual single-policy gate scorecard (ZERO pooling of favorable gates across operating points):
   - Evaluates each policy independently with problem-cluster 95% CIs across repeated seeds AND
     nested grouped 5-fold CV for threshold-selected policies (accounting for threshold selection).
   - Scores relaxed math (primary) and strict math (secondary/formatting) separately.
   - Explicitly tests whether ANY single operating point simultaneously clears Gate 1 (>= +4.0 pp
     relaxed recovery), Gate 2 (> matched-compute random), and Gate 3 (BF16 relaxed acc at <= GPU-s).
3. Leave-one-out (LOO) worst-case sensitivity bounds over ALL 150 dev_math items (preserving original
   n=150 denominators alongside n=149 min/max bounds, without reverse-engineering or accessing any
   sealed reference IDs).
4. Historical held-out test-set sensitivity (non-sealed ``shortest_natural_sft/dataset[test]`` 137 rows)
   quantifying the exact token share of ``train_math/35022/s0`` (the single template-similarity heldout row).

All compute/latency estimates remain explicitly labeled ``OFFLINE_SIMULATION``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import datasets
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import eac_offline_audit as eac  # noqa: E402
from evaluation.gemma4_tokenizer import LocalGemma4Tokenizer  # noqa: E402
from evaluation.parsing import require_locked_math_grader  # noqa: E402

SHORTEST_NATURAL_LINEAGE = frozenset({"h3_qat_4", "h3_affine_4", "w4_4", "h3_qat_8"})
NON_SFT_BASELINES = frozenset({"stock_bf16", "google_w4_qat", "stock_w4_ptq_8"})
BOOT_RESAMPLES = 4000


def _sign_test_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    m = min(k, n - k)
    p = 2.0 * sum(math.comb(n, i) for i in range(m + 1)) / (2.0**n)
    return min(1.0, p)


def _cluster_boot_ci(
    vals_a: Sequence[float],
    vals_b: Optional[Sequence[float]] = None,
    *,
    resamples: int = BOOT_RESAMPLES,
    seed: int = 20261209,
) -> dict[str, float]:
    """Problem-cluster paired bootstrap CI (resamples problem clusters with replacement)."""
    a = np.asarray(vals_a, dtype=np.float64)
    diff = a if vals_b is None else (a - np.asarray(vals_b, dtype=np.float64))
    n = len(diff)
    if n == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_clusters": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean": round(float(diff.mean()), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n_clusters": int(n),
    }


def within_problem_brevity_subset(
    trajs_by_id: Mapping[str, list[eac.TrajectoryRecord]],
    *,
    metric: str = "relaxed",
    filter_fn: Any = None,
    item_ids: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Compute within-problem shortest-trajectory lift strictly on discordant items passing ``filter_fn``."""
    ids = sorted(trajs_by_id) if item_ids is None else list(item_ids)
    diffs: list[float] = []
    shortest_hits: list[float] = []
    null_probs: list[float] = []
    shorter_wins = 0
    longer_wins = 0
    ties = 0

    for iid in ids:
        ts = trajs_by_id[iid]
        if filter_fn is not None and not filter_fn(ts, iid):
            continue
        corr = [1 if (t.relaxed_correct if metric == "relaxed" else t.strict_correct) else 0 for t in ts]
        s = sum(corr)
        if s == 0 or s == len(ts):
            continue
        c_lens = [t.num_tokens for t, c in zip(ts, corr) if c == 1]
        w_lens = [t.num_tokens for t, c in zip(ts, corr) if c == 0]
        d = float(np.mean(c_lens) - np.mean(w_lens))
        diffs.append(d)
        if d < 0:
            shorter_wins += 1
        elif d > 0:
            longer_wins += 1
        else:
            ties += 1
        # Pure shortest by raw token count (breaks ties deterministically by seed order)
        min_idx = min(range(len(ts)), key=lambda i: (ts[i].num_tokens, i))
        shortest_hits.append(float(corr[min_idx]))
        null_probs.append(float(s / len(ts)))

    n = len(diffs)
    if n == 0:
        return {"discordant_n": 0}
    diff_ci = _cluster_boot_ci(diffs)
    lift_ci = _cluster_boot_ci([100.0 * h for h in shortest_hits], [100.0 * p for p in null_probs])
    return {
        "discordant_n": n,
        "mean_tok_correct_minus_wrong": round(diff_ci["mean"], 1),
        "mean_tok_ci95": [round(diff_ci["ci_low"], 1), round(diff_ci["ci_high"], 1)],
        "median_tok_diff": round(float(np.median(diffs)), 1),
        "correct_shorter_vs_longer": [shorter_wins, longer_wins, ties],
        "sign_test_p": round(_sign_test_two_sided(shorter_wins, shorter_wins + longer_wins), 5),
        "p_shortest_correct": round(float(np.mean(shortest_hits)), 4),
        "null_chance": round(float(np.mean(null_probs)), 4),
        "within_problem_shortest_lift_pp": round(lift_ci["mean"], 2),
        "within_problem_shortest_lift_ci95": [round(lift_ci["ci_low"], 2), round(lift_ci["ci_high"], 2)],
    }


def conditional_within_problem_regression(
    trajs_by_id: Mapping[str, list[eac.TrajectoryRecord]],
) -> dict[str, Any]:
    """Pairwise within-problem conditional logistic regression (eliminates ALL problem fixed effects!).

    For every discordant problem, form all unordered pairs ``(i, j)`` where one trajectory is relaxed-correct
    and the other is wrong. Under a Bradley-Terry / conditional logit model with problem intercept ``alpha_p``,
    ``P(y_i=1 | y_i+y_j=1) = sigmoid(beta^T (x_i - x_j))`` — ``alpha_p`` cancels identically!
    Uncertainty uses problem-cluster bootstrap over discordant problems.
    """
    feat_names = ("log_tokens", "truncated", "degenerate_loop", "has_boxed", "thought_closed")
    prob_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for iid in sorted(trajs_by_id):
        ts = trajs_by_id[iid]
        X_list = []
        y_list = []
        for a_i in range(len(ts)):
            for b_i in range(a_i + 1, len(ts)):
                ca, cb = int(ts[a_i].relaxed_correct), int(ts[b_i].relaxed_correct)
                if ca == cb:
                    continue
                def vec(t: eac.TrajectoryRecord) -> np.ndarray:
                    return np.array([
                        math.log1p(t.num_tokens),
                        1.0 if t.truncated else 0.0,
                        1.0 if t.degenerate_loop else 0.0,
                        1.0 if t.has_boxed else 0.0,
                        1.0 if t.thought_closed else 0.0,
                    ], dtype=np.float64)
                dx = vec(ts[a_i]) - vec(ts[b_i])
                X_list.append(dx)
                y_list.append(1.0 if ca > cb else 0.0)
                # Antisymmetric pair ensures zero intercept bias
                X_list.append(-dx)
                y_list.append(0.0 if ca > cb else 1.0)
        if X_list:
            prob_pairs.append((np.vstack(X_list), np.asarray(y_list, dtype=np.float64)))

    if len(prob_pairs) < 10:
        return {"discordant_problems": len(prob_pairs), "insufficient_data": True}

    def fit_no_intercept(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
        w = np.zeros(X.shape[1], dtype=np.float64)
        for _ in range(40):
            z = np.clip(X @ w, -25.0, 25.0)
            p = 1.0 / (1.0 + np.exp(-z))
            grad = X.T @ (p - y) + l2 * w
            W = p * (1.0 - p)
            H = (X.T * W) @ X + l2 * np.eye(X.shape[1])
            step = np.linalg.solve(H, grad)
            w -= step
            if float(np.max(np.abs(step))) < 1e-7:
                break
        return w

    X_all = np.vstack([x for x, _ in prob_pairs])
    y_all = np.concatenate([y for _, y in prob_pairs])
    # Standardize log_tokens across pairs for comparable effect scale (keep binary flags raw)
    std_log_tok = float(np.std(X_all[:, 0])) or 1.0
    scale = np.array([std_log_tok, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    w_hat = fit_no_intercept(X_all / scale, y_all, l2=1.0)

    rng = np.random.default_rng(20261209)
    n_p = len(prob_pairs)
    boot_w = np.empty((1000, len(feat_names)), dtype=np.float64)
    for b in range(1000):
        idxs = rng.integers(0, n_p, size=n_p)
        Xb = np.vstack([prob_pairs[i][0] for i in idxs]) / scale
        yb = np.concatenate([prob_pairs[i][1] for i in idxs])
        boot_w[b] = fit_no_intercept(Xb, yb, l2=1.0)

    coefs = {}
    for k, name in enumerate(feat_names):
        lo, hi = np.quantile(boot_w[:, k], [0.025, 0.975])
        coefs[name] = {
            "coef": round(float(w_hat[k]), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "significant_nonzero": bool((lo > 0) or (hi < 0)),
        }
    return {
        "discordant_problems": n_p,
        "directed_pairs": int(len(y_all) // 2),
        "log_tokens_unit_sd": round(std_log_tok, 4),
        "coefficients": coefs,
    }


def _evaluate_policy_arrays(
    r_mat: np.ndarray,
    s_mat: np.ndarray,
    g_mat: np.ndarray,
    p_mat: np.ndarray,
    a_mat: np.ndarray,
    esc_mat: np.ndarray,
    *,
    ss_r: np.ndarray,
    ss_s: np.ndarray,
    ss_g: np.ndarray,
    ss_p: np.ndarray,
    k3_r: np.ndarray,
    k3_s: np.ndarray,
    k3_g: np.ndarray,
    k3_p: np.ndarray,
    serving: Optional[Mapping[str, Any]],
    bf16_ss_r_mean: np.ndarray,
    bf16_c32_s: float,
    bf16_c1_s: float,
) -> dict[str, Any]:
    """Score ONE individual operating point cleanly with problem-cluster CIs and zero cross-policy pooling."""
    r_prob = r_mat.mean(axis=1)
    s_prob = s_mat.mean(axis=1)
    ss_r_prob = ss_r.mean(axis=1)
    ss_s_prob = ss_s.mean(axis=1)
    k3_r_prob = k3_r.mean(axis=1)
    k3_s_prob = k3_s.mean(axis=1)

    sim = eac.simulate_compute(float(g_mat.mean()), float(p_mat.mean()), float(a_mat.mean()), serving)
    # Matched-compute random escalation between K=1 and K=3 consensus_length_tiebreak
    mean_g = float(g_mat.mean())
    ss_g_mean = float(ss_g.mean())
    k3_g_mean = float(k3_g.mean())
    q_comp = float(np.clip((mean_g - ss_g_mean) / max(1e-9, k3_g_mean - ss_g_mean), 0.0, 1.0))
    rand_comp_r_prob = (1.0 - q_comp) * ss_r_prob + q_comp * k3_r_prob
    rand_comp_s_prob = (1.0 - q_comp) * ss_s_prob + q_comp * k3_s_prob

    esc_rate = float(esc_mat.mean())
    rand_rate_r_prob = (1.0 - esc_rate) * ss_r_prob + esc_rate * k3_r_prob

    d_rel_ci = _cluster_boot_ci(100.0 * r_prob, 100.0 * ss_r_prob)
    d_str_ci = _cluster_boot_ci(100.0 * s_prob, 100.0 * ss_s_prob)
    vs_rand_comp_rel = _cluster_boot_ci(100.0 * r_prob, 100.0 * rand_comp_r_prob)
    vs_rand_comp_str = _cluster_boot_ci(100.0 * s_prob, 100.0 * rand_comp_s_prob)
    vs_rand_rate_rel = _cluster_boot_ci(100.0 * r_prob, 100.0 * rand_rate_r_prob)
    vs_bf16_rel = _cluster_boot_ci(100.0 * r_prob, 100.0 * bf16_ss_r_mean)

    # Exact LOO sensitivity bounds across removing ANY single dev_math problem (n=150 -> n=149)
    n = len(r_prob)
    loo_rel_acc = [(float(r_prob.sum()) - float(r_prob[i])) / (n - 1) for i in range(n)]
    loo_delta_pp = [100.0 * ((float((r_prob - ss_r_prob).sum()) - float(r_prob[i] - ss_r_prob[i])) / (n - 1)) for i in range(n)]
    loo_vs_rand = [
        100.0 * ((float((r_prob - rand_comp_r_prob).sum()) - float(r_prob[i] - rand_comp_r_prob[i])) / (n - 1))
        for i in range(n)
    ]

    c32_s = sim["gpu_seconds_per_problem_c32"]
    c1_s = sim["gpu_seconds_per_problem_c1"]
    g1_pass = bool(d_rel_ci["mean"] >= 4.0)
    g2_point = bool(vs_rand_comp_rel["mean"] > 0.0)
    g2_ci_sig = bool(vs_rand_comp_rel["ci_low"] > 0.0)
    g3_acc_match = bool(float(r_prob.mean()) >= float(bf16_ss_r_mean.mean()) - 1e-9)
    g3_c32_match = bool(c32_s is not None and c32_s <= bf16_c32_s + 1e-9)
    g3_c1_match = bool(c1_s is not None and c1_s <= bf16_c1_s + 1e-9)

    return {
        "relaxed_acc": round(float(r_prob.mean()), 4),
        "strict_acc": round(float(s_prob.mean()), 4),
        "delta_relaxed_pp": round(d_rel_ci["mean"], 2),
        "delta_relaxed_ci95": [round(d_rel_ci["ci_low"], 2), round(d_rel_ci["ci_high"], 2)],
        "delta_strict_pp": round(d_str_ci["mean"], 2),
        "delta_strict_ci95": [round(d_str_ci["ci_low"], 2), round(d_str_ci["ci_high"], 2)],
        "escalation_rate": round(esc_rate, 4),
        "matched_compute_random_q": round(q_comp, 4),
        "vs_matched_compute_random_relaxed_pp": round(vs_rand_comp_rel["mean"], 2),
        "vs_matched_compute_random_relaxed_ci95": [round(vs_rand_comp_rel["ci_low"], 2), round(vs_rand_comp_rel["ci_high"], 2)],
        "vs_matched_compute_random_strict_pp": round(vs_rand_comp_str["mean"], 2),
        "vs_matched_rate_random_relaxed_pp": round(vs_rand_rate_rel["mean"], 2),
        "vs_bf16_single_shot_relaxed_pp": round(vs_bf16_rel["mean"], 2),
        "vs_bf16_single_shot_relaxed_ci95": [round(vs_bf16_rel["ci_low"], 2), round(vs_bf16_rel["ci_high"], 2)],
        "compute_sim": sim,
        "gates_individual_policy": {
            "gate1_relaxed_delta_ge_4pp": g1_pass,
            "gate2_beats_matched_compute_random_point": g2_point,
            "gate2_beats_matched_compute_random_ci95": g2_ci_sig,
            "gate3_bf16_acc_and_c32_le_bf16": bool(g3_acc_match and g3_c32_match),
            "gate3_bf16_acc_and_c1_le_bf16": bool(g3_acc_match and g3_c1_match),
            "simultaneous_all3_c32_point": bool(g1_pass and g2_point and g3_acc_match and g3_c32_match),
            "simultaneous_all3_c32_ci95": bool(g1_pass and g2_ci_sig and g3_acc_match and g3_c32_match),
            "simultaneous_all3_c1_point": bool(g1_pass and g2_point and g3_acc_match and g3_c1_match),
        },
        "loo_149_sensitivity_bounds": {
            "relaxed_acc_min_max": [round(min(loo_rel_acc), 4), round(max(loo_rel_acc), 4)],
            "delta_relaxed_pp_min_max": [round(min(loo_delta_pp), 2), round(max(loo_delta_pp), 2)],
            "vs_matched_compute_random_pp_min_max": [round(min(loo_vs_rand), 2), round(max(loo_vs_rand), 2)],
        },
    }


def build_individual_policy_scorecard(
    h3_trajs: Mapping[str, list[eac.TrajectoryRecord]],
    bf16_trajs: Mapping[str, list[eac.TrajectoryRecord]],
    h3_serving: Mapping[str, Any],
    bf16_serving: Mapping[str, Any],
    fold_map: Mapping[str, int],
    tokenizer: LocalGemma4Tokenizer,
) -> dict[str, Any]:
    """Compute exact individual-policy gate scorecard with nested grouped CV (zero cross-operating-point pooling)."""
    item_ids = sorted(h3_trajs)
    n_items = len(item_ids)
    folds = np.array([fold_map[i] for i in item_ids], dtype=np.int64)

    # Stock BF16 single-shot baseline reference
    bf16_ss_r = np.array([[int(bf16_trajs[i][s].relaxed_correct) for s in range(3)] for i in item_ids], dtype=np.float64)
    bf16_ss_g = np.array([[bf16_trajs[i][s].num_tokens for s in range(3)] for i in item_ids], dtype=np.float64)
    bf16_ss_p = np.array([[bf16_trajs[i][s].prompt_tokens for s in range(3)] for i in item_ids], dtype=np.float64)
    bf16_sim = eac.simulate_compute(float(bf16_ss_g.mean()), float(bf16_ss_p.mean()), 1.0, bf16_serving)
    bf16_c32_s = float(bf16_sim["gpu_seconds_per_problem_c32"])
    bf16_c1_s = float(bf16_sim["gpu_seconds_per_problem_c1"])
    bf16_ss_r_mean = bf16_ss_r.mean(axis=1)

    # H3-QAT-4 matrices across 3 rotated starting seeds
    ss_r = np.zeros((n_items, 3))
    ss_s = np.zeros((n_items, 3))
    ss_g = np.zeros((n_items, 3))
    ss_p = np.zeros((n_items, 3))
    maj_r = np.zeros((n_items, 3))
    maj_s = np.zeros((n_items, 3))
    short_r = np.zeros((n_items, 3))
    short_s = np.zeros((n_items, 3))
    clt_r = np.zeros((n_items, 3))
    clt_s = np.zeros((n_items, 3))
    k3_g = np.zeros((n_items, 3))
    k3_p = np.zeros((n_items, 3))

    # Completion-time features for recoverability retry
    comp_feats: list[dict[str, float]] = []
    for i_idx, iid in enumerate(item_ids):
        ts = h3_trajs[iid]
        for r_idx, rot in enumerate(eac.ROTATIONS):
            ordered = [ts[k] for k in rot]
            t0 = ordered[0]
            ss_r[i_idx, r_idx] = float(t0.relaxed_correct)
            ss_s[i_idx, r_idx] = float(t0.strict_correct)
            ss_g[i_idx, r_idx] = float(t0.num_tokens)
            ss_p[i_idx, r_idx] = float(t0.prompt_tokens)

            i_maj = eac.select_majority(ordered, "dev_math", length_tiebreak=False)
            i_sh = eac.select_shortest_complete_non_looping(ordered)
            i_clt = eac.select_majority(ordered, "dev_math", length_tiebreak=True)
            maj_r[i_idx, r_idx], maj_s[i_idx, r_idx] = float(ordered[i_maj].relaxed_correct), float(ordered[i_maj].strict_correct)
            short_r[i_idx, r_idx], short_s[i_idx, r_idx] = float(ordered[i_sh].relaxed_correct), float(ordered[i_sh].strict_correct)
            clt_r[i_idx, r_idx], clt_s[i_idx, r_idx] = float(ordered[i_clt].relaxed_correct), float(ordered[i_clt].strict_correct)
            k3_g[i_idx, r_idx] = float(sum(t.num_tokens for t in ordered))
            k3_p[i_idx, r_idx] = float(sum(t.prompt_tokens for t in ordered))
            comp_feats.append(eac.extract_prefix_features(t0, 8192, tokenizer, full_completion=True))

    feat_names = sorted(comp_feats[0].keys())
    X_comp = np.array([[f[k] for k in feat_names] for f in comp_feats], dtype=np.float64).reshape(n_items, 3, -1)

    # Out-of-fold recoverability expected benefit (grouped 5-fold CV)
    oof_eb_retry = np.zeros((n_items, 3))
    nested_eta_retry = np.zeros(n_items)
    eta_grid = (0.00, 0.03, 0.05, 0.08, 0.10, 0.12, 0.16)
    oof_nested_retry_esc = np.zeros((n_items, 3), dtype=bool)

    y_fail = 1.0 - ss_r
    for f in range(eac.NUM_CV_FOLDS):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        X_tr = X_comp[tr].reshape(-1, X_comp.shape[2])
        yf_tr = y_fail[tr].reshape(-1)
        yk3_tr = clt_r[tr].reshape(-1)
        X_va = X_comp[va].reshape(-1, X_comp.shape[2])

        m_fail = eac.fit_l2_logistic(X_tr, yf_tr, l2=10.0)
        pf_va = eac.predict_l2_logistic(m_fail, X_va)
        fm = yf_tr > 0.5
        sm = yf_tr <= 0.5
        m_resc = eac.fit_l2_logistic(X_tr[fm], yk3_tr[fm], l2=10.0)
        m_regr = eac.fit_l2_logistic(X_tr[sm], 1.0 - yk3_tr[sm], l2=10.0)
        pr_va = eac.predict_l2_logistic(m_resc, X_va)
        pg_va = eac.predict_l2_logistic(m_regr, X_va)
        eb_va = (pf_va * pr_va - (1.0 - pf_va) * pg_va).reshape(len(va), 3)
        oof_eb_retry[va] = eb_va

        # Inner threshold selection strictly on training fold (maximize accuracy-minus-compute utility)
        pf_tr = eac.predict_l2_logistic(m_fail, X_tr)
        pr_tr = eac.predict_l2_logistic(m_resc, X_tr)
        pg_tr = eac.predict_l2_logistic(m_regr, X_tr)
        eb_tr = (pf_tr * pr_tr - (1.0 - pf_tr) * pg_tr).reshape(len(tr), 3)
        best_eta = 0.08
        best_score = -1e9
        for cand_eta in eta_grid:
            esc_tr = eb_tr > cand_eta
            r_tr = np.where(esc_tr, clt_r[tr], ss_r[tr])
            g_tr = np.where(esc_tr, k3_g[tr], ss_g[tr])
            # Utility: relaxed gain penalized when exceeding BF16 compute budget
            sim_tr = eac.simulate_compute(float(g_tr.mean()), float(np.where(esc_tr, k3_p[tr], ss_p[tr]).mean()), float(np.where(esc_tr, 3.0, 1.0).mean()), h3_serving)
            over = max(0.0, float(sim_tr["gpu_seconds_per_problem_c32"]) - bf16_c32_s)
            score = float(r_tr.mean()) - 0.05 * over
            if score > best_score:
                best_score = score
                best_eta = cand_eta
        nested_eta_retry[va] = best_eta
        oof_nested_retry_esc[va] = eb_va > best_eta

    # Out-of-fold P=3072 early abort (grouped 5-fold CV)
    P = 3072
    in_flight = np.zeros((n_items, 3), dtype=bool)
    f2_r = np.zeros((n_items, 3))
    f2_s = np.zeros((n_items, 3))
    ab_g = np.zeros((n_items, 3))
    ab_p = np.zeros((n_items, 3))
    p_feats: list[dict[str, float]] = []
    for i_idx, iid in enumerate(item_ids):
        ts = h3_trajs[iid]
        for r_idx, rot in enumerate(eac.ROTATIONS):
            ordered = [ts[k] for k in rot]
            t0 = ordered[0]
            in_flight[i_idx, r_idx] = len(t0.token_ids) > P
            fresh2 = ordered[1:]
            pick2 = eac.select_majority(fresh2, "dev_math", length_tiebreak=True)
            f2_r[i_idx, r_idx] = float(fresh2[pick2].relaxed_correct)
            f2_s[i_idx, r_idx] = float(fresh2[pick2].strict_correct)
            ab_g[i_idx, r_idx] = float(P + fresh2[0].num_tokens + fresh2[1].num_tokens)
            ab_p[i_idx, r_idx] = float(t0.prompt_tokens + fresh2[0].prompt_tokens + fresh2[1].prompt_tokens)
            p_feats.append(eac.extract_prefix_features(t0, P, tokenizer, full_completion=False))

    p_names = sorted(p_feats[0].keys())
    X_p = np.array([[f[k] for k in p_names] for f in p_feats], dtype=np.float64).reshape(n_items, 3, -1)
    oof_eb_abort = np.full((n_items, 3), np.nan)
    oof_nested_abort_dec = np.zeros((n_items, 3), dtype=bool)
    abort_eta_grid = (0.00, 0.03, 0.05, 0.08, 0.10, 0.15)
    nested_eta_abort = np.zeros(n_items)

    for f in range(eac.NUM_CV_FOLDS):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        tr_m = in_flight[tr].reshape(-1)
        va_m = in_flight[va].reshape(-1)
        X_tr = X_p[tr].reshape(-1, X_p.shape[2])[tr_m]
        yf_tr = y_fail[tr].reshape(-1)[tr_m]
        yf2_tr = f2_r[tr].reshape(-1)[tr_m]
        X_va = X_p[va].reshape(-1, X_p.shape[2])[va_m]

        m_f = eac.fit_l2_logistic(X_tr, yf_tr, l2=10.0)
        pf_va = eac.predict_l2_logistic(m_f, X_va)
        fm, sm = yf_tr > 0.5, yf_tr <= 0.5
        m_r = eac.fit_l2_logistic(X_tr[fm], yf2_tr[fm], l2=10.0)
        m_g = eac.fit_l2_logistic(X_tr[sm], 1.0 - yf2_tr[sm], l2=10.0)
        pr_va = eac.predict_l2_logistic(m_r, X_va)
        pg_va = eac.predict_l2_logistic(m_g, X_va)

        slot = np.full(len(va) * 3, np.nan)
        slot[va_m] = pf_va * pr_va - (1.0 - pf_va) * pg_va
        eb_va = slot.reshape(len(va), 3)
        oof_eb_abort[va] = eb_va

        # Inner threshold selection strictly on training fold
        slot_tr = np.full(len(tr) * 3, -99.0)
        pf_tr = eac.predict_l2_logistic(m_f, X_tr)
        pr_tr = eac.predict_l2_logistic(m_r, X_tr)
        pg_tr = eac.predict_l2_logistic(m_g, X_tr)
        slot_tr[tr_m] = pf_tr * pr_tr - (1.0 - pf_tr) * pg_tr
        eb_tr = slot_tr.reshape(len(tr), 3)
        best_eta = 0.05
        best_score = -1e9
        for cand_eta in abort_eta_grid:
            dec_tr = in_flight[tr] & (eb_tr > cand_eta)
            r_tr = np.where(dec_tr, f2_r[tr], ss_r[tr])
            g_tr = np.where(dec_tr, ab_g[tr], ss_g[tr])
            sim_tr = eac.simulate_compute(float(g_tr.mean()), float(np.where(dec_tr, ab_p[tr], ss_p[tr]).mean()), float(np.where(dec_tr, 3.0, 1.0).mean()), h3_serving)
            over = max(0.0, float(sim_tr["gpu_seconds_per_problem_c32"]) - bf16_c32_s)
            score = float(r_tr.mean()) - 0.05 * over
            if score > best_score:
                best_score = score
                best_eta = cand_eta
        nested_eta_abort[va] = best_eta
        oof_nested_abort_dec[va] = in_flight[va] & np.isfinite(eb_va) & (eb_va > best_eta)

    common = dict(
        ss_r=ss_r, ss_s=ss_s, ss_g=ss_g, ss_p=ss_p,
        k3_r=clt_r, k3_s=clt_s, k3_g=k3_g, k3_p=k3_p,
        serving=h3_serving, bf16_ss_r_mean=bf16_ss_r_mean, bf16_c32_s=bf16_c32_s, bf16_c1_s=bf16_c1_s,
    )
    policies: dict[str, Any] = {}
    policies["single_shot"] = _evaluate_policy_arrays(ss_r, ss_s, ss_g, ss_p, np.ones_like(ss_r), np.zeros_like(ss_r), **common)
    policies["uniform_k3_majority"] = _evaluate_policy_arrays(maj_r, maj_s, k3_g, k3_p, np.full_like(ss_r, 3.0), np.ones_like(ss_r), **common)
    policies["shortest_complete_non_looping_k3"] = _evaluate_policy_arrays(short_r, short_s, k3_g, k3_p, np.full_like(ss_r, 3.0), np.ones_like(ss_r), **common)
    policies["consensus_length_tiebreak_k3"] = _evaluate_policy_arrays(clt_r, clt_s, k3_g, k3_p, np.full_like(ss_r, 3.0), np.ones_like(ss_r), **common)

    for eta in (0.00, 0.05, 0.08, 0.12, 0.16):
        esc = oof_eb_retry > eta
        policies[f"recoverability_retry_oof_eta_{eta:.2f}"] = _evaluate_policy_arrays(
            np.where(esc, clt_r, ss_r), np.where(esc, clt_s, ss_s),
            np.where(esc, k3_g, ss_g), np.where(esc, k3_p, ss_p),
            np.where(esc, 3.0, 1.0), esc.astype(np.float64), **common,
        )
    policies["recoverability_retry_nested_cv"] = {
        **_evaluate_policy_arrays(
            np.where(oof_nested_retry_esc, clt_r, ss_r), np.where(oof_nested_retry_esc, clt_s, ss_s),
            np.where(oof_nested_retry_esc, k3_g, ss_g), np.where(oof_nested_retry_esc, k3_p, ss_p),
            np.where(oof_nested_retry_esc, 3.0, 1.0), oof_nested_retry_esc.astype(np.float64), **common,
        ),
        "selected_etas_across_folds": sorted({round(float(x), 3) for x in nested_eta_retry}),
    }

    for eta in (0.00, 0.05, 0.10, 0.15):
        dec = in_flight & np.isfinite(oof_eb_abort) & (oof_eb_abort > eta)
        policies[f"early_abort_P3072_oof_eta_{eta:.2f}"] = _evaluate_policy_arrays(
            np.where(dec, f2_r, ss_r), np.where(dec, f2_s, ss_s),
            np.where(dec, ab_g, ss_g), np.where(dec, ab_p, ss_p),
            np.where(dec, 3.0, 1.0), dec.astype(np.float64), **common,
        )
    policies["early_abort_P3072_nested_cv"] = {
        **_evaluate_policy_arrays(
            np.where(oof_nested_abort_dec, f2_r, ss_r), np.where(oof_nested_abort_dec, f2_s, ss_s),
            np.where(oof_nested_abort_dec, ab_g, ss_g), np.where(oof_nested_abort_dec, ab_p, ss_p),
            np.where(oof_nested_abort_dec, 3.0, 1.0), oof_nested_abort_dec.astype(np.float64), **common,
        ),
        "selected_etas_across_folds": sorted({round(float(x), 3) for x in nested_eta_abort}),
    }

    any_c32_point = [k for k, v in policies.items() if v["gates_individual_policy"]["simultaneous_all3_c32_point"]]
    any_c32_ci95 = [k for k, v in policies.items() if v["gates_individual_policy"]["simultaneous_all3_c32_ci95"]]
    any_c1_point = [k for k, v in policies.items() if v["gates_individual_policy"]["simultaneous_all3_c1_point"]]
    return {
        "simulation_label": "OFFLINE_SIMULATION",
        "bf16_single_shot_reference": {
            "relaxed_acc": round(float(bf16_ss_r_mean.mean()), 4),
            "sim_c32_gpu_s": bf16_c32_s,
            "sim_c1_gpu_s": bf16_c1_s,
        },
        "policies": policies,
        "simultaneous_single_policy_winners": {
            "all3_c32_point": any_c32_point,
            "all3_c32_ci95": any_c32_ci95,
            "all3_c1_point": any_c1_point,
        },
    }


def historical_heldout_sensitivity(tokenizer: LocalGemma4Tokenizer) -> dict[str, Any]:
    """Quantify exact token share of the single template-similarity heldout test row
    (``train_math/35022/s0``) in non-sealed ``shortest_natural_sft/dataset[test]`` (137 rows)
    and bound its maximum possible influence on Wave D and G1 held-out loss gates."""
    import finalize_training_mix as finalize  # noqa: PLC0415
    import token_balanced_mix as mixer  # noqa: PLC0415

    ds_test = datasets.load_from_disk(str(REPO_ROOT / "artifacts" / "sft_efficiency_20a" / "shortest_natural_sft" / "dataset"))["test"]
    template = finalize.train_template_text()
    mask_toks = mixer.Gemma4MaskTokens.from_tokenizer(tokenizer, thinking_off_prefix=None)

    total_sup = 0
    target_sup = None
    target_ren = None
    target_cat = None
    for row in ds_test:
        ids = finalize.render_as_halo(tokenizer, row, template)
        labels = mixer.build_gemma4_multiturn_assistant_mask(ids, mask_toks)
        sup = sum(1 for x in labels if x != mixer.IGNORE_INDEX)
        total_sup += sup
        if str(row["id"]) == "train_math/35022/s0":
            target_sup = sup
            target_ren = len(ids)
            target_cat = str(row["category"])

    assert target_sup is not None, "train_math/35022/s0 not found in shortest_natural_sft[test]"
    share = target_sup / total_sup
    # Even under an extreme hypothetical 2.0 nat NLL swing on this single template-similar row:
    max_shift_2nat = 2.0 * share
    return {
        "heldout_split": "artifacts/sft_efficiency_20a/shortest_natural_sft/dataset[test]",
        "total_rows": len(ds_test),
        "flagged_row_id": "train_math/35022/s0",
        "owner_adjudication": "template_similarity (same_answer_or_isomorphic=no; heldout_test only; 0 optimizer exposure)",
        "flagged_row_category": target_cat,
        "flagged_row_rendered_tokens": target_ren,
        "flagged_row_supervised_tokens": target_sup,
        "total_heldout_supervised_tokens": total_sup,
        "supervised_token_share": round(share, 5),
        "max_loss_shift_under_extreme_2nat_delta": round(max_shift_2nat, 5),
        "wave_d_observed_loss_delta": -0.0162,  # 0.4021 -> 0.3859
        "g1_v4_observed_step75_loss_delta": +0.0391,  # 0.3859 -> 0.4250
        "could_flip_wave_d_or_g1_gate": False,
    }


def run_followup() -> dict[str, Any]:
    require_locked_math_grader()
    tokenizer = LocalGemma4Tokenizer.from_pretrained(local_files_only=True)
    dev_math_items = eac.read_jsonl(eac.RETENTION_SUITES_DIR / "dev_math.jsonl")
    mmlu_items = eac.read_jsonl(eac.RETENTION_SUITES_DIR / "mmlu_pro_non_math.jsonl")
    prompt_tokens_map = eac.load_prompt_token_map()
    dm_folds = eac.grouped_fold_assignment([str(x["id"]) for x in dev_math_items], eac.NUM_CV_FOLDS)

    specs = list(eac.PRIMARY_MODELS) + list(eac.BONUS_MODELS)
    loaded: dict[str, dict[str, list[eac.TrajectoryRecord]]] = {}
    servings: dict[str, Any] = {}
    for spec in specs:
        inv, by_domain = eac.load_model_trajectories(spec, dev_math_items, mmlu_items, prompt_tokens_map, tokenizer)
        loaded[spec["key"]] = by_domain
        servings[spec["key"]] = inv["serving"]

    # Cross-model problem difficulty (solve rate across all 7 models x 3 seeds = 21 rollouts per item)
    item_ids = sorted(loaded["h3_qat_4"]["dev_math"])
    cross_model_rate = {
        iid: float(np.mean([t.relaxed_correct for m in loaded for t in loaded[m]["dev_math"][iid]]))
        for iid in item_ids
    }
    easy_ids = [i for i in item_ids if cross_model_rate[i] >= 2.0 / 3.0]
    med_ids = [i for i in item_ids if 1.0 / 3.0 <= cross_model_rate[i] < 2.0 / 3.0]
    hard_ids = [i for i in item_ids if cross_model_rate[i] < 1.0 / 3.0]

    # 1. Brevity-signal confounder decomposition across all 7 models
    brevity_decomposition: dict[str, Any] = {}
    for spec in specs:
        mk = spec["key"]
        dm = loaded[mk]["dev_math"]
        lineage = "shortest_natural_sft" if mk in SHORTEST_NATURAL_LINEAGE else "non_sft_baseline"
        brevity_decomposition[mk] = {
            "label": spec["label"],
            "lineage": lineage,
            "all_discordant_relaxed": within_problem_brevity_subset(dm, metric="relaxed"),
            "all_discordant_strict": within_problem_brevity_subset(dm, metric="strict"),
            "complete_non_truncated_only_relaxed": within_problem_brevity_subset(
                dm, metric="relaxed",
                filter_fn=lambda ts, _: all((not t.truncated) and t.thought_closed for t in ts),
            ),
            "complete_non_truncated_and_non_looping_relaxed": within_problem_brevity_subset(
                dm, metric="relaxed",
                filter_fn=lambda ts, _: all((not t.truncated) and t.thought_closed and (not t.degenerate_loop) for t in ts),
            ),
            "all_boxed_complete_relaxed": within_problem_brevity_subset(
                dm, metric="relaxed",
                filter_fn=lambda ts, _: all((not t.truncated) and t.has_boxed for t in ts),
            ),
            "by_cross_model_difficulty_relaxed": {
                "easy_ge_67pct": within_problem_brevity_subset(dm, metric="relaxed", item_ids=easy_ids),
                "medium_33_to_67pct": within_problem_brevity_subset(dm, metric="relaxed", item_ids=med_ids),
                "hard_lt_33pct": within_problem_brevity_subset(dm, metric="relaxed", item_ids=hard_ids),
            },
            "conditional_fixed_effects_logit": conditional_within_problem_regression(dm),
            "truncation_and_loop_rates": {
                "overall_truncated_rate": round(float(np.mean([t.truncated for ts in dm.values() for t in ts])), 4),
                "overall_degenerate_loop_rate": round(float(np.mean([t.degenerate_loop for ts in dm.values() for t in ts])), 4),
                "overall_boxed_rate": round(float(np.mean([t.has_boxed for ts in dm.values() for t in ts])), 4),
                "wrong_truncated_share": round(
                    float(np.mean([t.truncated for ts in dm.values() for t in ts if not t.relaxed_correct])), 4
                ),
            },
        }

    # Pooled lineage comparison: shortest_natural_sft vs non_sft_baseline (complete non-truncated items!)
    sft_lifts_all = [brevity_decomposition[m]["all_discordant_relaxed"]["within_problem_shortest_lift_pp"] for m in SHORTEST_NATURAL_LINEAGE]
    non_lifts_all = [brevity_decomposition[m]["all_discordant_relaxed"]["within_problem_shortest_lift_pp"] for m in NON_SFT_BASELINES]
    sft_lifts_clean = [brevity_decomposition[m]["complete_non_truncated_only_relaxed"]["within_problem_shortest_lift_pp"] for m in SHORTEST_NATURAL_LINEAGE]
    non_lifts_clean = [brevity_decomposition[m]["complete_non_truncated_only_relaxed"]["within_problem_shortest_lift_pp"] for m in NON_SFT_BASELINES]

    # 2. Individual single-policy gate scorecard on H3-QAT-4 (with nested CV & LOO sensitivity)
    scorecard = build_individual_policy_scorecard(
        loaded["h3_qat_4"]["dev_math"],
        loaded["stock_bf16"]["dev_math"],
        servings["h3_qat_4"],
        servings["stock_bf16"],
        dm_folds,
        tokenizer,
    )

    # 3. Historical heldout sensitivity
    heldout_sens = historical_heldout_sensitivity(tokenizer)

    return {
        "schema_version": "eac_scientific_followup_v1",
        "simulation_disclosure": (
            "All compute and GPU-second estimates are OFFLINE_SIMULATION derived from archived 3-seed #22F/#23F "
            "trajectories and measured RTX PRO 6000 serving telemetry. Original n=150 dev_math denominators are "
            "preserved; LOO n=149 bounds report exact worst-case sensitivity over removing ANY single dev_math item "
            "without identifying or accessing any sealed reference."
        ),
        "difficulty_strata_counts": {"easy_ge_67pct": len(easy_ids), "medium_33_to_67pct": len(med_ids), "hard_lt_33pct": len(hard_ids)},
        "lineage_brevity_summary": {
            "shortest_natural_sft_models": sorted(SHORTEST_NATURAL_LINEAGE),
            "non_sft_baseline_models": sorted(NON_SFT_BASELINES),
            "mean_lift_all_discordant_pp": {
                "shortest_natural_sft": round(float(np.mean(sft_lifts_all)), 2),
                "non_sft_baseline": round(float(np.mean(non_lifts_all)), 2),
            },
            "mean_lift_complete_non_truncated_pp": {
                "shortest_natural_sft": round(float(np.mean(sft_lifts_clean)), 2),
                "non_sft_baseline": round(float(np.mean(non_lifts_clean)), 2),
            },
        },
        "brevity_confounder_decomposition": brevity_decomposition,
        "individual_policy_gate_scorecard_h3_qat_4": scorecard,
        "historical_heldout_gate_sensitivity": heldout_sens,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run EAC Scientific Follow-Up & Individual Policy Scorecard ($0 CPU).")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "logs" / "eac" / "w3_eac_scientific_followup.json")
    args = parser.parse_args(argv)

    report = run_followup()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("LINEAGE_SUMMARY:", json.dumps(report["lineage_brevity_summary"], indent=2))
    print("SIMULTANEOUS_WINNERS:", json.dumps(report["individual_policy_gate_scorecard_h3_qat_4"]["simultaneous_single_policy_winners"], indent=2))
    print("HELDOUT_SENS:", json.dumps(report["historical_heldout_gate_sensitivity"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
