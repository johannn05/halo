"""CPU unit tests for scripts/edgethink/eac_offline_audit.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
for entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import eac_offline_audit as eac  # noqa: E402


def _make_traj(
    *,
    item_id: str = "dev_math-1",
    seed: int = 0,
    domain: str = "dev_math",
    num_tokens: int = 1000,
    truncated: bool = False,
    norm: str | None = "42",
    has_boxed: bool = True,
    loop: bool = False,
    strict_correct: bool = True,
    relaxed_correct: bool = True,
) -> eac.TrajectoryRecord:
    return eac.TrajectoryRecord(
        item_id=item_id,
        model_key="h3_qat_4",
        seed=seed,
        domain=domain,
        subject="math" if domain == "dev_math" else "physics",
        prompt_tokens=100,
        num_tokens=num_tokens,
        truncated=truncated,
        text="<|channel>thought\nok<channel|>\\boxed{42}",
        token_ids=list(range(1, 20)),
        gold_free_norm=norm,
        gold_free_raw=norm,
        gold_free_source="boxed" if has_boxed else "unboxed_closing",
        has_boxed=has_boxed,
        compliant=not truncated,
        thought_closed=not truncated,
        degenerate_loop=loop,
        rep_8gram_ratio=0.0,
        strict_correct=strict_correct,
        relaxed_correct=relaxed_correct,
    )


def test_grouped_fold_assignment_is_deterministic_and_disjoint() -> None:
    ids = [f"item-{i}" for i in range(50)]
    f1 = eac.grouped_fold_assignment(ids, num_folds=5)
    f2 = eac.grouped_fold_assignment(list(reversed(ids)), num_folds=5)
    assert f1 == f2
    assert len(f1) == 50
    counts = {k: sum(1 for v in f1.values() if v == k) for k in range(5)}
    assert all(c == 10 for c in counts.values())


def test_gold_free_math_extraction_and_voting_tiebreak() -> None:
    boxed = eac.extract_gold_free_math_answer("<|channel>thought\nwork<channel|>Therefore \\boxed{\\frac{2}{4}}.", False)
    assert boxed["norm"] == "1/2"
    assert boxed["has_boxed"] is True

    unboxed = eac.extract_gold_free_math_answer("<|channel>thought\nwork<channel|>So x = 0.5", False)
    assert unboxed["norm"] == "1/2"
    assert unboxed["has_boxed"] is False

    # 3-way tie broken by shortest complete non-looping trajectory
    t0 = _make_traj(seed=0, num_tokens=3000, norm="10", strict_correct=False, relaxed_correct=False)
    t1 = _make_traj(seed=1, num_tokens=900, norm="20", strict_correct=True, relaxed_correct=True)
    t2 = _make_traj(seed=2, num_tokens=1500, norm="30", strict_correct=False, relaxed_correct=False)
    assert eac.select_majority([t0, t1, t2], "dev_math", length_tiebreak=False) == 0
    assert eac.select_majority([t0, t1, t2], "dev_math", length_tiebreak=True) == 1

    # 2-1 majority overrides a shorter minority answer
    t3 = _make_traj(seed=0, num_tokens=2000, norm="42", strict_correct=True, relaxed_correct=True)
    t4 = _make_traj(seed=1, num_tokens=800, norm="99", strict_correct=False, relaxed_correct=False)
    t5 = _make_traj(seed=2, num_tokens=1800, norm="42", strict_correct=True, relaxed_correct=True)
    assert eac.select_majority([t3, t4, t5], "dev_math", length_tiebreak=True) == 2  # shorter inside winning cluster


def test_within_problem_length_excludes_concordant_problems() -> None:
    trajs = {
        # Concordant all-correct (must be excluded)
        "p_easy": [_make_traj(item_id="p_easy", seed=s, num_tokens=500, relaxed_correct=True) for s in range(3)],
        # Concordant all-wrong (must be excluded)
        "p_hard": [_make_traj(item_id="p_hard", seed=s, num_tokens=5000, relaxed_correct=False) for s in range(3)],
        # Discordant: correct is strictly shorter
        "p_disc1": [
            _make_traj(item_id="p_disc1", seed=0, num_tokens=1000, relaxed_correct=True),
            _make_traj(item_id="p_disc1", seed=1, num_tokens=3000, relaxed_correct=False),
            _make_traj(item_id="p_disc1", seed=2, num_tokens=3500, relaxed_correct=False),
        ],
        "p_disc2": [
            _make_traj(item_id="p_disc2", seed=0, num_tokens=1200, relaxed_correct=True),
            _make_traj(item_id="p_disc2", seed=1, num_tokens=1600, relaxed_correct=True),
            _make_traj(item_id="p_disc2", seed=2, num_tokens=4000, relaxed_correct=False),
        ],
    }
    res = eac.analyze_within_problem_length(trajs, use_relaxed=True)
    assert res["num_total_problems"] == 4
    assert res["num_discordant_problems"] == 2
    assert res["problems_correct_shorter_count"] == 2
    assert res["shortest_is_correct_rate"] == 1.0
    assert res["null_chance_rate_given_discordant"] == pytest.approx(0.5, abs=1e-4)
    assert res["mean_tok_correct_minus_wrong"] < -2000.0


def test_metrics_and_logistic_regression_sanity() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, 3))
    logits = 2.0 * X[:, 0] - 1.5 * X[:, 1]
    y = (logits + rng.normal(scale=0.5, size=200) > 0).astype(np.float64)
    model = eac.fit_l2_logistic(X, y, l2=1.0)
    probs = eac.predict_l2_logistic(model, X)
    auroc = eac.compute_auroc(y, probs)
    pr_auc = eac.compute_pr_auc(y, probs)
    brier, ece = eac.compute_brier_and_ece(y, probs)
    assert auroc > 0.90
    assert pr_auc > 0.90
    assert 0.0 <= brier < 0.15
    assert 0.0 <= ece < 0.15


def test_selective_verification_classifier_distinguishes_answer_vs_calc_vs_unverifiable() -> None:
    eq_cls = eac.classify_disagreement_verifiability(
        "Find all real values of x that satisfy the equation x^2 - 5x + 6 = 0.", "dev_math", ["2", "3"]
    )
    assert eq_cls["category"] == "answer_verifiable_equation_constraint"
    assert eq_cls["verifies_final_answer"] is True

    geom_cls = eac.classify_disagreement_verifiability(
        "In triangle ABC, the inscribed circle is tangent to AB at D. Find the area.", "dev_math", ["12", "14"]
    )
    assert geom_cls["verifies_final_answer"] is False
    assert geom_cls["fallback"] == "consensus_length_tiebreak"

    calc_cls = eac.classify_disagreement_verifiability(
        "Let a = 3 and b = 5. How many ways can Alice color the grid?", "dev_math", ["15", "20"]
    )
    assert calc_cls["category"] == "calculation_checkable_only"
    assert calc_cls["verifies_final_answer"] is False


def test_simulate_compute_charges_all_tokens_and_prefills() -> None:
    serving = {"c1_tps": 200.0, "c32_tps": 2000.0, "c1_ttft_s": 0.02}
    s1 = eac.simulate_compute(1000.0, 100.0, 1.0, serving)
    s3 = eac.simulate_compute(3000.0, 300.0, 3.0, serving)
    assert s1["simulation_label"] == "OFFLINE_SIMULATION"
    assert s3["gpu_seconds_per_problem_c32"] == pytest.approx(3.0 * s1["gpu_seconds_per_problem_c32"], rel=1e-4)
    assert s3["gpu_seconds_per_problem_c1"] == pytest.approx(3.0 * s1["gpu_seconds_per_problem_c1"], rel=1e-4)
