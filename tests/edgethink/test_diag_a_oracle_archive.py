"""Unit tests for Diagnostic A exact oracle archive analysis (``scripts/edgethink/diag_a_oracle_archive.py``)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import diag_a_oracle_archive as diag_a  # noqa: E402
from evaluation.stats import unbiased_pass_at_k  # noqa: E402


def _make_completion(answer_body: str, *, thought: str = "step 1", compliant: bool = True) -> str:
    if not compliant:
        return f"<|channel>thought\n{thought}"
    return f"<|channel>thought\n{thought}<channel|>{answer_body}<turn|>"


def test_strict_and_relaxed_extraction_are_gold_independent():
    boxed = _make_completion(r"Therefore the answer is $\boxed{\frac{2}{4}}$.")
    assert diag_a.extract_strict_boxed_answer(boxed) == "1/2"
    assert diag_a.extract_relaxed_fallback_answer(boxed) == "1/2"

    # Empty \boxed{} is rejected as invalid / non-voting.
    empty_boxed = _make_completion(r"Final: \boxed{   }")
    assert diag_a.extract_strict_boxed_answer(empty_boxed) is None

    # Truncated completion never votes even if text contains a boxed expression.
    assert diag_a.extract_strict_boxed_answer(boxed, truncated=True) is None
    assert diag_a.extract_relaxed_fallback_answer(boxed, truncated=True) is None

    # Unboxed completed answer: strict returns None, relaxed extracts closing-line answer without gold.
    unboxed = _make_completion("Compute $x = 3 + 4$.\nThe final answer is $y = \\frac{14}{2}$.")
    assert diag_a.extract_strict_boxed_answer(unboxed) is None
    assert diag_a.extract_relaxed_fallback_answer(unboxed) == "7"

    unboxed_bracket = _make_completion(r"We derive:\n\[\sin x = \frac{2ab}{a^2 + b^2}\]")
    assert diag_a.extract_strict_boxed_answer(unboxed_bracket) is None
    assert diag_a.extract_relaxed_fallback_answer(unboxed_bracket) == r"\frac{2ab}{a^2+b^2}"

    # Unclosed thought channel casts no vote under either regime.
    unclosed = _make_completion("ignored", compliant=False)
    assert diag_a.extract_strict_boxed_answer(unclosed) is None
    assert diag_a.extract_relaxed_fallback_answer(unclosed) is None


def test_cluster_canonical_answers_merges_sympy_equivalents_deterministically():
    answers = [
        r"\frac{\sqrt{2}}{2}",
        r"\frac{1}{\sqrt{2}}",
        r"1+\pi(2\sqrt{2}-3)",
        r"2\pi\sqrt{2}-3\pi+1",
        None,
        "42",
        "42.0",
        r"\frac{84}{2}",
    ]
    norms = [None if a is None else diag_a.normalize_math_answer(a) for a in answers]
    cids, reps, stats = diag_a.cluster_canonical_answers(norms, symbolic=True)
    assert cids[0] == cids[1] >= 0
    assert cids[2] == cids[3] >= 0
    assert cids[4] == -1
    assert cids[5] == cids[6] == cids[7] >= 0
    assert len({cids[0], cids[2], cids[5]}) == 3
    assert len(reps) == 3
    assert stats["sympy_merged_pairs"] == 2
    assert stats["non_transitive"] == 0


def test_evaluate_subset_voting_exact_analytical_ties_and_abstentions():
    # Exact 2-way tie: 1 right (class 0), 1 wrong (class 1) -> plurality = 0.5, strict majority abstains (0.0).
    res_tie2 = diag_a.evaluate_subset_voting([0, 1], [True, False])
    assert res_tie2["plurality_acc"] == pytest.approx(0.5)
    assert res_tie2["strict_majority_acc"] == pytest.approx(0.0)
    assert res_tie2["strict_majority_abstain"] == pytest.approx(1.0)
    assert res_tie2["tie"] == pytest.approx(1.0)
    assert res_tie2["oracle_pass"] == pytest.approx(1.0)
    assert res_tie2["oracle_plurality_gap"] == pytest.approx(0.5)
    assert res_tie2["canonical_diversity"] == pytest.approx(2.0)

    # Exact 3-way tie with 1 invalid rollout (K=4): [right=0, wrong=1, wrong=2, invalid=-1].
    res_tie3 = diag_a.evaluate_subset_voting([0, 1, 2, -1], [True, False, False, False])
    assert res_tie3["plurality_acc"] == pytest.approx(1.0 / 3.0)
    assert res_tie3["strict_majority_acc"] == pytest.approx(0.0)
    assert res_tie3["tie"] == pytest.approx(1.0)
    assert res_tie3["valid_coverage"] == pytest.approx(1.0)
    assert res_tie3["valid_vote_fraction"] == pytest.approx(0.75)
    # 2 distinct wrong votes -> modal wrong = 1 of 2 wrong votes => concentration = 0.5.
    assert res_tie3["wrong_ge2_indicator"] == pytest.approx(1.0)
    assert res_tie3["wrong_conc_ratio_num"] == pytest.approx(0.5)
    assert res_tie3["wrong_consensus"] == pytest.approx(0.0)

    # Strict majority retains invalid/truncated in K: 2 votes for class 0 out of K=4 is NOT > 2!
    res_half = diag_a.evaluate_subset_voting([0, 0, -1, -1], [True, True, False, False])
    assert res_half["plurality_acc"] == pytest.approx(1.0)
    assert res_half["strict_majority_acc"] == pytest.approx(0.0)
    assert res_half["strict_majority_abstain"] == pytest.approx(1.0)
    assert res_half["tie"] == pytest.approx(0.0)

    # 3 votes for class 0 out of K=4 IS > 2 -> strict majority selects class 0.
    res_maj = diag_a.evaluate_subset_voting([0, 0, 0, -1], [True, True, True, False])
    assert res_maj["strict_majority_acc"] == pytest.approx(1.0)
    assert res_maj["strict_majority_abstain"] == pytest.approx(0.0)

    # Wrong consensus dominates: 3 wrong on class 1, 1 right on class 0 (K=4).
    res_wrong_dom = diag_a.evaluate_subset_voting([0, 1, 1, 1], [True, False, False, False])
    assert res_wrong_dom["plurality_acc"] == pytest.approx(0.0)
    assert res_wrong_dom["strict_majority_acc"] == pytest.approx(0.0)
    assert res_wrong_dom["strict_majority_answered"] == pytest.approx(1.0)
    assert res_wrong_dom["oracle_pass"] == pytest.approx(1.0)
    assert res_wrong_dom["oracle_plurality_gap"] == pytest.approx(1.0)
    assert res_wrong_dom["wrong_conc_ratio_num"] == pytest.approx(1.0)
    assert res_wrong_dom["wrong_consensus"] == pytest.approx(1.0)

    # All invalid/truncated (K=3): abstains, scores 0, retained in denominator.
    res_all_inv = diag_a.evaluate_subset_voting([-1, -1, -1], [False, False, False])
    assert res_all_inv["plurality_acc"] == 0.0
    assert res_all_inv["strict_majority_acc"] == 0.0
    assert res_all_inv["strict_majority_abstain"] == 1.0
    assert res_all_inv["valid_coverage"] == 0.0
    assert res_all_inv["tie"] == 0.0
    assert res_all_inv["canonical_diversity"] == 0.0


def test_255_subset_enumeration_matches_closed_form_identities_and_budget_rules():
    # Two synthetic 8-rollout problems with diverse valid, wrong, and truncated rollouts.
    problems = [
        {
            "id": "p0",
            "teacher": "correct",
            "tokens": [500, 1500, 2500, 3500, 4500, 1200, 8192, 900],
            "truncated": [False, False, False, False, False, False, True, False],
            "valid_format": [True, True, True, True, True, False, False, True],
            "strict_class_ids": [0, 0, 1, 1, 0, -1, -1, 2],
            "strict_correct": [True, True, False, False, True, False, False, False],
            "relaxed_class_ids": [0, 0, 1, 1, 0, 0, -1, 2],
            "relaxed_correct_extracted": [True, True, False, False, True, True, False, False],
            "relaxed_correct_archive": [True, True, False, False, True, True, False, False],
        },
        {
            "id": "p1",
            "teacher": "incorrect",
            "tokens": [800, 900, 1100, 1900, 2100, 3100, 4100, 5000],
            "truncated": [False] * 8,
            "valid_format": [True] * 8,
            "strict_class_ids": [1, 1, 1, 2, 2, 0, 3, 4],
            "strict_correct": [False, False, False, False, False, True, False, False],
            "relaxed_class_ids": [1, 1, 1, 2, 2, 0, 3, 4],
            "relaxed_correct_extracted": [False, False, False, False, False, True, False, False],
            "relaxed_correct_archive": [False, False, False, False, False, True, False, False],
        },
    ]

    for budget in (None, 1024, 2048, 3072, 4096):
        arrays, total_subsets = diag_a.aggregate_problem_subsets(problems, mode="strict", budget=budget)
        assert total_subsets == len(problems) * 255
        for p_idx, prob in enumerate(problems):
            if budget is None:
                c = sum(prob["strict_correct"])
                sim_sum = sum(prob["tokens"])
            else:
                c = sum(ok and t <= budget for ok, t in zip(prob["strict_correct"], prob["tokens"]))
                sim_sum = sum(min(t, budget) for t in prob["tokens"])
            for k in range(1, 9):
                # Oracle pass@K must equal closed-form unbiased_pass_at_k(8, c, k).
                assert arrays["oracle_pass"][p_idx, k - 1] == pytest.approx(unbiased_pass_at_k(8, c, k), abs=1e-12)
                # Expected subset tokens must equal (k / 8) * sum(min(L_i, B)).
                assert arrays["tokens"][p_idx, k - 1] == pytest.approx(sim_sum * k / 8.0, abs=1e-12)
            # At K=1: plurality == strict_majority == oracle_pass, tie == 0, wrong_ge2 == 0.
            assert arrays["plurality_acc"][p_idx, 0] == pytest.approx(arrays["oracle_pass"][p_idx, 0], abs=1e-12)
            assert arrays["strict_majority_acc"][p_idx, 0] == pytest.approx(arrays["oracle_pass"][p_idx, 0], abs=1e-12)
            assert arrays["tie"][p_idx, 0] == 0.0
            assert arrays["wrong_ge2_indicator"][p_idx, 0] == 0.0


def test_bootstrap_recomputes_pooled_ratios_at_problem_level():
    # Problem 0: long & always correct; Problem 1: short & half correct -> pooled ratio != mean of ratios!
    problems = [
        {
            "id": "p0",
            "teacher": "correct",
            "tokens": [4000] * 8,
            "truncated": [False] * 8,
            "valid_format": [True] * 8,
            "strict_class_ids": [0] * 8,
            "strict_correct": [True] * 8,
            "relaxed_class_ids": [0] * 8,
            "relaxed_correct_extracted": [True] * 8,
            "relaxed_correct_archive": [True] * 8,
        },
        {
            "id": "p1",
            "teacher": "correct",
            "tokens": [1000] * 8,
            "truncated": [False] * 8,
            "valid_format": [True] * 8,
            "strict_class_ids": [0, 0, 0, 0, 1, 1, 1, 1],
            "strict_correct": [True, True, True, True, False, False, False, False],
            "relaxed_class_ids": [0, 0, 0, 0, 1, 1, 1, 1],
            "relaxed_correct_extracted": [True, True, True, True, False, False, False, False],
            "relaxed_correct_archive": [True, True, True, True, False, False, False, False],
        },
    ]
    arrays, _ = diag_a.aggregate_problem_subsets(problems, mode="strict", budget=None)
    weights = diag_a.draw_bootstrap_weights(2, num_resamples=500, seed=123)
    assert np.all(weights.sum(axis=1) == 2.0)

    # Compare summarize_with_bootstrap against explicit per-replicate ratio calculation at K=1.
    summary = diag_a.summarize_with_bootstrap(arrays, weights, ci_level=0.95)
    k1 = summary[0]
    # Pooled TPC at K=1: (4000 + 1000) / (1.0 + 0.5) = 5000 / 1.5 = 3333.333... (NOT mean(4000, 2000) = 3000!).
    assert k1["pooled_tpc_plurality"]["value"] == pytest.approx(5000.0 / 1.5, abs=1e-9)
    assert k1["wrong_answer_concentration"]["value"] is None  # undefined at K=1

    # Verify CI bounds against explicit replicate computation.
    explicit_ratios = []
    for row in weights:
        w0, w1 = row[0], row[1]
        tot_tok = w0 * 4000.0 + w1 * 1000.0
        tot_cor = w0 * 1.0 + w1 * 0.5
        explicit_ratios.append(tot_tok / tot_cor)
    explicit_sorted = np.sort(np.array(explicit_ratios, dtype=np.float64))
    assert k1["pooled_tpc_plurality"]["ci_low"] == pytest.approx(
        diag_a._linear_percentile_sorted(explicit_sorted, 0.025), abs=1e-9
    )
    assert k1["pooled_tpc_plurality"]["ci_high"] == pytest.approx(
        diag_a._linear_percentile_sorted(explicit_sorted, 0.975), abs=1e-9
    )


def test_end_to_end_synthetic_archive_and_hash_failure(tmp_path: Path):
    groups = []
    grades = []
    for p in range(3):
        gid = f"train_math/{100 + p}"
        comps = []
        for g in range(8):
            if g < 4:
                text = _make_completion(r"Answer: \boxed{10}")
                vf, cs, cr, trunc = True, True, True, False
                ntok = 800 + 200 * g
            elif g < 6:
                text = _make_completion(r"Answer: \boxed{12}")
                vf, cs, cr, trunc = True, False, False, False
                ntok = 1500 + 500 * g
            elif g == 6:
                text = _make_completion("Therefore the final answer is $10$.")
                vf, cs, cr, trunc = False, False, True, False
                ntok = 1800
            else:
                text = _make_completion("still thinking", compliant=False)
                vf, cs, cr, trunc = False, False, False, True
                ntok = 8192
            comps.append({"text": text, "num_tokens": ntok, "truncated": trunc})
            grades.append(
                {
                    "id": f"{gid}/g{g}",
                    "group": gid,
                    "teacher": "correct" if p < 2 else "incorrect",
                    "seed": p * 10 + g,
                    "num_tokens": ntok,
                    "finish_reason": "length" if trunc else "stop",
                    "truncated": trunc,
                    "valid_format": vf,
                    "correct_strict": cs,
                    "correct_relaxed": cr,
                    "reward_control": 1.0 if cs else 0.0,
                    "reward_flagship": 1.0 if cs else 0.0,
                }
            )
        groups.append({"id": gid, "prompt": "P", "messages": [], "answer": "10", "completions": comps})

    (tmp_path / "groups.jsonl").write_text("\n".join(json.dumps(r) for r in groups) + "\n", encoding="utf-8")
    (tmp_path / "grades.jsonl").write_text("\n".join(json.dumps(r) for r in grades) + "\n", encoding="utf-8")

    # Hash check fails loud when verify_hashes=True against mismatched files.
    with pytest.raises(ValueError, match="SHA-256"):
        diag_a.run_diagnostic_a(tmp_path, verify_hashes=True, expected_problems=3, num_resamples=50)

    report = diag_a.run_diagnostic_a(
        tmp_path,
        budgets=(1024, 2048, 3072, 4096),
        num_resamples=100,
        seed=7,
        verify_hashes=False,
        expected_problems=3,
    )
    assert report["provenance"]["num_problems"] == 3
    assert report["provenance"]["num_trajectories"] == 24
    assert report["methodology"]["subset_counts_evaluated"]["unbounded_strict"] == 3 * 255
    assert diag_a.RETROSPECTIVE_BUDGET_DISCLOSURE in report["methodology"]["retrospective_budget_disclosure"]

    # Check K=8 unbounded strict: 4 right ('10'), 2 wrong ('12'), 2 invalid -> plurality=1.0, strict maj=0.0 (4 is not > 4)!
    unb_s8 = report["results"]["unbounded"]["strict"][7]
    assert unb_s8["plurality_acc"]["value"] == pytest.approx(1.0)
    assert unb_s8["strict_majority_acc"]["value"] == pytest.approx(0.0)
    # In relaxed mode, rollout g6 ('10' unboxed) joins the '10' cluster -> 5 votes > 4 -> strict majority = 1.0!
    unb_r8 = report["results"]["unbounded"]["relaxed"][7]
    assert unb_r8["plurality_acc"]["value"] == pytest.approx(1.0)
    assert unb_r8["strict_majority_acc"]["value"] == pytest.approx(1.0)

    md = diag_a.render_markdown_report(report)
    assert diag_a.RETROSPECTIVE_BUDGET_DISCLOSURE in md
    assert "Diagnostic A" in md
    assert "| 8 |" in md
