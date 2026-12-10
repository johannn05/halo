"""CPU tests for evaluation parsing, statistics, the hesitation penalty and dedup.

Covers ``docs/preregistration.md`` sections 4.2 (warm-start stopping rule),
6.1 (endpoints, paired bootstrap, six-outcome decision rule) and 6.2
(behavioral schema, pre-onset windows, hesitation mass, deduplication).
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest
import torch
import yaml

import data as data_pkg
import evaluation
from data import deduplicate_against_sealed, normalize_prompt_text, word_ngrams, write_dedup_report
from evaluation import (
    DEFAULT_HESITATION_MARKERS,
    LOTFI_LOGIT_BIAS_GRID,
    THOUGHT_END,
    THOUGHT_START,
    BehavioralAnnotation,
    answers_match,
    apply_logit_bias,
    build_hesitation_logit_bias,
    classify_joint_ci_outcome,
    classify_joint_ci_outcome_detailed,
    compute_cost_per_correct,
    compute_h1a_localization,
    compute_tokens_to_first_success,
    detect_ngram_repetition,
    evaluate_warm_start_gate,
    exact_phrase_probability,
    extract_boxed_answer,
    extract_pre_onset_windows,
    marker_first_token_ids,
    normalize_math_answer,
    paired_bootstrap_eopd_vs_opd,
    parse_gemma4_thinking,
    select_lotfi_bias_on_dev,
    single_token_hesitation_mass,
    spearman_rank_correlation,
    summarize_arm_costs,
    unbiased_pass_at_k,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_yaml(name):
    with open(REPO_ROOT / "configs" / "edgethink" / name, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


PROTOCOL = _load_yaml("protocol.yaml")
PILOT = _load_yaml("pilot.yaml")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_evaluation_and_data_constants_match_yaml():
    warm = PROTOCOL["warm_start"]
    assert list(evaluation.WARM_START_MILESTONES_PCT) == warm["dev_check_milestones_pct_budget"]
    assert evaluation.WARM_START_MAX_BUDGET_PCT == warm["max_budget_pct"]
    assert evaluation.MIN_THINKING_COMPLIANCE == warm["min_thinking_compliance"]
    assert evaluation.MIN_ANSWER_EXTRACTION == warm["min_answer_extraction"]
    assert evaluation.MAX_8GRAM_REPETITION == warm["max_8gram_repetition"]
    rule = f"max(w3_ptq + {evaluation.W3_PTQ_ACCURACY_MARGIN:.2f}, {evaluation.BF16_ACCURACY_FRACTION:.2f} * bf16)"
    assert warm["min_dev_acc_rule"] == rule
    assert evaluation.REPETITION_NGRAM == 8

    ev = PROTOCOL["evaluation"]
    assert evaluation.BOOTSTRAP_RESAMPLES == ev["bootstrap_resamples"] == 10_000
    assert evaluation.CI_LEVEL == ev["ci_level"]
    assert evaluation.EFFICIENCY_NON_INFERIORITY_UB == ev["efficiency_non_inferiority_ratio_ub"] == 1.10
    assert evaluation.PRACTICAL_EQUIVALENCE_DELTA_PP == ev["practical_equivalence_delta_pp"] == 2.0
    assert evaluation.DEFAULT_PASS_K == 8
    assert len(evaluation.JOINT_OUTCOMES) == 6

    h1b = PROTOCOL["behavioral_h1b"]
    assert evaluation.PRE_ONSET_LOOKAHEAD_TOKENS == h1b["pre_onset_lookahead_tokens"] == 64
    assert h1b["condition_prediction_on_final_length"] is False
    assert (
        h1b["negative_sampling_rule"]
        == f"matched_prefix_position_no_failure_within_{evaluation.PRE_ONSET_LOOKAHEAD_TOKENS}_tokens"
    )

    lotfi = PILOT["lotfi_penalty_calibration"]
    assert evaluation.LOTFI_MARKER_COUNT == lotfi["marker_count"] == len(DEFAULT_HESITATION_MARKERS)
    assert list(LOTFI_LOGIT_BIAS_GRID) == lotfi["logit_bias_grid"]
    assert evaluation.LOTFI_SELECT_ON == lotfi["select_on"]

    splits = PROTOCOL["splits"]
    assert data_pkg.TRAIN_MATH_SIZE == splits["train_math_size"]
    assert data_pkg.DEV_MATH_SIZE == splits["dev_math_size"]
    assert data_pkg.SEALED_PRIMARY == splits["sealed_primary"]
    assert data_pkg.SEALED_SECONDARY == splits["sealed_secondary"]
    assert data_pkg.DEDUP_NGRAM_SIZE == 13
    assert data_pkg.DEDUP_DISCLOSURE == "deduplicated under specified matching procedures"


# ---------------------------------------------------------------------------
# Parsing, answers, repetition, warm-start gate
# ---------------------------------------------------------------------------


def test_parsing_boxed_repetition_and_warm_start_gate():
    # --- thinking format ---
    good = parse_gemma4_thinking(
        "<|channel>thought\nTry x = 2. Then 2x = 4.<channel|>The answer is \\boxed{4}.<turn|>"
    )
    assert good.compliant and good.has_thought_start and good.has_thought_end
    assert good.thought == "Try x = 2. Then 2x = 4."
    assert good.answer_text == "The answer is \\boxed{4}."

    unterminated = parse_gemma4_thinking("<|channel>thought\nLet me think... and think... and")
    assert not unterminated.compliant and unterminated.has_thought_start and not unterminated.has_thought_end
    assert unterminated.thought == "Let me think... and think... and" and unterminated.answer_text is None

    no_thought = parse_gemma4_thinking("The answer is \\boxed{4}.")
    assert not no_thought.compliant and not no_thought.has_thought_start and not no_thought.has_thought_end
    assert no_thought.thought is None and no_thought.answer_text is None

    empty_answer = parse_gemma4_thinking("<|channel>thought\nwork<channel|>  \n<turn|><eos>")
    assert not empty_answer.compliant and empty_answer.has_thought_end and empty_answer.answer_text is None

    closer_first = parse_gemma4_thinking("<channel|>oops<|channel>thought\nlate thought")
    assert not closer_first.compliant and closer_first.has_thought_start and not closer_first.has_thought_end

    closer_only = parse_gemma4_thinking("stray text<channel|>\\boxed{7}")
    assert not closer_only.compliant and closer_only.answer_text == "\\boxed{7}"

    wrong_channel = parse_gemma4_thinking("<|channel>analysis\nwork<channel|>\\boxed{7}")
    assert not wrong_channel.compliant and not wrong_channel.has_thought_start

    # --- boxed extraction ---
    assert extract_boxed_answer("so \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert extract_boxed_answer("\\boxed{\\sqrt{x+1}}.") == "\\sqrt{x+1}"
    assert extract_boxed_answer("\\boxed{\\frac{\\sqrt{3}}{2^{10}}}") == "\\frac{\\sqrt{3}}{2^{10}}"
    assert extract_boxed_answer("first \\boxed{3}, wait, actually \\boxed{5}") == "5"
    assert extract_boxed_answer("\\boxed {12}") == "12"
    assert extract_boxed_answer("set \\boxed{\\{1, 2\\}}") == "\\{1, 2\\}"
    assert extract_boxed_answer("no box here") is None
    assert extract_boxed_answer("\\boxed{\\frac{1}{2}") is None  # never closed
    assert extract_boxed_answer("\\boxed{3} then \\boxed{4") is None  # the last one is unbalanced
    assert extract_boxed_answer(good.answer_text) == "4"

    # --- normalization ---
    assert normalize_math_answer(" $\\dfrac{1}{2}$ ") == "1/2"
    assert normalize_math_answer("\\tfrac{2}{4}") == "1/2"
    assert normalize_math_answer("0.5") == "1/2" and normalize_math_answer("1/2") == "1/2"
    assert normalize_math_answer("-\\frac{3}{6}") == "-1/2" and normalize_math_answer("\\frac{-3}{6}") == "-1/2"
    assert normalize_math_answer("\\frac12") == "1/2"
    assert normalize_math_answer("1,000") == "1000" and normalize_math_answer("12,345,678.") == "12345678"
    assert normalize_math_answer("5.0") == "5" and normalize_math_answer("+7") == "7"
    assert normalize_math_answer("(1,2)") == "(1,2)"  # a pair, not a grouped integer
    assert normalize_math_answer("(1,000)") == "(1,000)"
    assert normalize_math_answer("\\left( x + 1 \\right)") == "(x+1)"
    assert normalize_math_answer("x \\rightarrow 2") == "x\\rightarrow2"  # \right is not stripped from \rightarrow
    assert normalize_math_answer("\\frac{1}{0}") == "\\frac{1}{0}"  # not a number; left as text
    assert answers_match("\\dfrac{3}{4}", "0.75") and answers_match("$1,024$", "1024")
    assert answers_match(" x+1 ", "x + 1") and not answers_match("x+1", "1+x", symbolic=False)
    assert not answers_match("3", "4") and not answers_match(None, "4") and not answers_match("4", None)

    # --- repetition and loop onset ---
    clean = detect_ngram_repetition(list(range(100)))
    assert not clean.has_repetition_loop and clean.loop_start_token_idx is None
    assert clean.repeated_ngram_ratio == 0.0

    # 20 unique tokens, then a period-10 loop repeated 3 times: the first
    # repeated 8-gram starts its second occurrence at index 30.
    loop = list(range(20)) + [100 + i for i in range(10)] * 3
    result = detect_ngram_repetition(loop)
    assert result.has_repetition_loop and result.loop_start_token_idx == 30
    total = len(loop) - 8 + 1
    unique = 20 + 10  # 20 lead-in 8-grams (starts 0..19), then the 10 rotations of the period
    assert result.repeated_ngram_ratio == pytest.approx(1 - unique / total)

    assert detect_ngram_repetition(loop, min_repeats=3).loop_start_token_idx == 30
    assert not detect_ngram_repetition(loop, min_repeats=4).has_repetition_loop
    assert detect_ngram_repetition([7] * 9).loop_start_token_idx == 1  # overlapping occurrences
    assert not detect_ngram_repetition([7] * 8).has_repetition_loop
    assert not detect_ngram_repetition([1, 2, 3]).has_repetition_loop
    text = "a b c d e f g h " * 2 + "tail"
    assert detect_ngram_repetition(text).loop_start_token_idx == 8
    assert detect_ngram_repetition("x y x y x", n=2).loop_start_token_idx == 2
    with pytest.raises(ValueError):
        detect_ngram_repetition(loop, min_repeats=1)

    # --- warm-start gate ---
    base = dict(
        thinking_compliance=0.95,
        answer_extraction_rate=0.90,
        repetition_8gram_rate=0.20,
        dev_accuracy=0.45,
        w3_ptq_dev_acc=0.30,
        bf16_dev_acc=0.80,
        budget_pct=2.5,
    )
    report = evaluate_warm_start_gate(**base)
    json.dumps(report)
    assert report["passed"] and report["decision"] == "stop_and_fork"
    assert report["accuracy_floor"] == pytest.approx(0.40)  # max(0.30 + 0.05, 0.50 * 0.80)
    assert all(report["criteria"].values()) and report["failed_criteria"] == []
    assert report["next_milestone_pct"] is None

    # The floor switches to W3 PTQ + 5 pp when that is the larger term.
    high_ptq = evaluate_warm_start_gate(**{**base, "w3_ptq_dev_acc": 0.42, "dev_accuracy": 0.46})
    assert high_ptq["accuracy_floor"] == pytest.approx(0.47) and not high_ptq["passed"]
    assert high_ptq["failed_criteria"] == ["dev_accuracy"]

    single_failures = {
        "thinking_compliance": {"thinking_compliance": 0.899},
        "answer_extraction_rate": {"answer_extraction_rate": 0.849},
        "repetition_8gram_rate": {"repetition_8gram_rate": 0.40},  # boundary fails the strict <
        "dev_accuracy": {"dev_accuracy": 0.399},
    }
    for criterion, override in single_failures.items():
        failed = evaluate_warm_start_gate(**{**base, **override})
        assert not failed["passed"] and failed["decision"] == "continue"
        assert failed["failed_criteria"] == [criterion]
        assert failed["next_milestone_pct"] == 5.0

    # Inclusive boundaries pass.
    boundary = evaluate_warm_start_gate(
        **{**base, "thinking_compliance": 0.90, "answer_extraction_rate": 0.85,
           "repetition_8gram_rate": 0.399, "dev_accuracy": 0.40}
    )
    assert boundary["passed"]

    # Milestones and the 10% cap.
    failing = {**base, "repetition_8gram_rate": 0.40}
    assert [evaluate_warm_start_gate(**{**failing, "budget_pct": pct})["decision"] for pct in (2.5, 5.0, 7.5, 10.0)] == [
        "continue", "continue", "continue", "cap_reached_unmet",
    ]
    capped = evaluate_warm_start_gate(**{**failing, "budget_pct": 10.0})
    assert capped["cap_reached"] and not capped["passed"] and capped["next_milestone_pct"] is None
    assert evaluate_warm_start_gate(**{**base, "budget_pct": 10.0})["decision"] == "stop_and_fork"
    with pytest.raises(ValueError):
        evaluate_warm_start_gate(**{**base, "budget_pct": 3.0})
    with pytest.raises(ValueError):
        evaluate_warm_start_gate(**{**base, "dev_accuracy": 45.0})  # percent instead of fraction


# ---------------------------------------------------------------------------
# Pass@k, cost per correct, bootstrap, six outcomes
# ---------------------------------------------------------------------------


def _simulate_arm(solve_prob, tokens_per_completion, n=8, seed=0):
    """Correctness ``[P, n]`` drawn from per-problem solve probabilities."""
    gen = torch.Generator().manual_seed(seed)
    correct = torch.rand(len(solve_prob), n, generator=gen) < solve_prob.unsqueeze(1)
    tokens = torch.full((len(solve_prob), n), float(tokens_per_completion))
    return correct, tokens


def _unpaired_delta_ci(e_correct, o_correct, num_resamples=10_000, seed=0):
    """Percentile CI for Delta with the two arms resampled independently."""
    gen = torch.Generator().manual_seed(seed)
    e_pass = e_correct.any(dim=1).double()
    o_pass = o_correct.any(dim=1).double()
    num = len(e_pass)
    idx_e = torch.randint(0, num, (num_resamples, num), generator=gen)
    idx_o = torch.randint(0, num, (num_resamples, num), generator=gen)
    draws = e_pass[idx_e].mean(dim=1) - o_pass[idx_o].mean(dim=1)
    return torch.quantile(draws, 0.025).item(), torch.quantile(draws, 0.975).item()


def test_pass_at_k_cost_and_six_outcome_bootstrap(record_metric):
    # --- unbiased Pass@k ---
    assert unbiased_pass_at_k(8, 0, 8) == 0.0
    assert all(unbiased_pass_at_k(8, c, 8) == 1.0 for c in range(1, 9))  # indicator of >= 1 correct
    assert [unbiased_pass_at_k(8, c, 1) for c in (0, 2, 8)] == [0.0, 0.25, 1.0]  # reduces to c / n
    assert unbiased_pass_at_k(8, 1, 4) == pytest.approx(1 - 35 / 70)
    assert unbiased_pass_at_k(8, 2, 4) == pytest.approx(1 - 15 / 70)
    assert unbiased_pass_at_k(8, 4, 4) == pytest.approx(1 - 1 / 70)
    assert unbiased_pass_at_k(8, 5, 4) == 1.0
    assert unbiased_pass_at_k(16, 1, 8) == pytest.approx(0.5)
    for n in (2, 4, 7):  # the n=2 and n=4 arms never get a Pass@8
        with pytest.raises(ValueError, match="at least 8 samples"):
            unbiased_pass_at_k(n, 1, 8)
    for bad in ((8, 9, 8), (8, -1, 8), (8, 1, 0)):
        with pytest.raises(ValueError):
            unbiased_pass_at_k(*bad)

    # --- cost per correct: ratio of totals ---
    tokens = torch.tensor([[100.0, 300.0], [200.0, 400.0]])
    correct = torch.tensor([[1, 0], [1, 1]])
    assert compute_cost_per_correct(tokens, correct) == pytest.approx(1000 / 3)
    assert compute_cost_per_correct(tokens, correct) != pytest.approx((400 / 1 + 600 / 2) / 2)  # not a mean of per-problem ratios
    assert compute_cost_per_correct(tokens, torch.zeros(2, 2)) == math.inf
    assert compute_cost_per_correct([10, 20], [True, False]) == 30.0  # wrong attempts still cost tokens
    with pytest.raises(ValueError):
        compute_cost_per_correct([1.0, 2.0], [1])

    summary = summarize_arm_costs(tokens, correct)
    assert summary["tokens_per_correct"] == pytest.approx(1000 / 3)
    assert summary["snapped_bf16_gpu_sec_per_correct"] is None
    assert summary["packed_weight_gpu_sec_per_correct"] is None
    assert summary["num_completions"] == 4 and summary["num_correct"] == 3 and summary["accuracy"] == 0.75
    full = summarize_arm_costs(tokens, correct, snapped_bf16_gpu_sec=tokens / 100, packed_weight_gpu_sec=tokens / 400)
    assert full["snapped_bf16_gpu_sec_per_correct"] == pytest.approx(10 / 3)
    assert full["packed_weight_gpu_sec_per_correct"] == pytest.approx(2.5 / 3)
    assert summarize_arm_costs(tokens, torch.zeros(2, 2))["tokens_per_correct"] == math.inf
    json.dumps(full)

    # --- bootstrap: determinism, validation, point estimates ---
    gen = torch.Generator().manual_seed(0)
    difficulty = torch.rand(300, generator=gen) ** 4 * 0.5  # most problems are hard, a few easy
    opd_c, opd_t = _simulate_arm(difficulty, 1000, seed=1)
    eopd_c, eopd_t = _simulate_arm(difficulty, 1000, seed=2)

    first = paired_bootstrap_eopd_vs_opd(eopd_c, eopd_t, opd_c, opd_t, seed=7)
    again = paired_bootstrap_eopd_vs_opd(eopd_c, eopd_t, opd_c, opd_t, seed=7)
    other = paired_bootstrap_eopd_vs_opd(eopd_c, eopd_t, opd_c, opd_t, seed=8)
    json.dumps(first)
    assert first == again and {**other, "seed": 7} != first  # same seed reproduces, another seed does not
    assert first["num_resamples"] == 10_000 and first["ci_level"] == 0.95 and first["k"] == 8
    assert first["num_problems"] == 300 and first["samples_per_problem"] == 8
    assert first["pass_at_k_eopd"] == eopd_c.any(dim=1).double().mean().item()
    assert first["delta"] == pytest.approx(first["pass_at_k_eopd"] - first["pass_at_k_opd"])
    assert first["delta_ci_low"] <= first["delta"] <= first["delta_ci_high"]
    assert first["delta_pp"] == pytest.approx(100 * first["delta"])
    assert first["delta_pp_ci_high"] == pytest.approx(100 * first["delta_ci_high"])
    expected_ratio = compute_cost_per_correct(eopd_t, eopd_c) / compute_cost_per_correct(opd_t, opd_c)
    assert first["ratio"] == pytest.approx(expected_ratio)
    assert first["ratio_ci_low"] <= first["ratio"] <= first["ratio_ci_high"]

    with pytest.raises(ValueError, match="at least 8 samples"):
        paired_bootstrap_eopd_vs_opd(eopd_c[:, :4], eopd_t[:, :4], opd_c[:, :4], opd_t[:, :4])
    with pytest.raises(ValueError):
        paired_bootstrap_eopd_vs_opd(eopd_c[:10], eopd_t[:10], opd_c, opd_t)
    k4 = paired_bootstrap_eopd_vs_opd(eopd_c, eopd_t, opd_c, opd_t, k=4, num_resamples=500)
    assert k4["k"] == 4 and k4["pass_at_k_eopd"] < first["pass_at_k_eopd"]

    # Pairing: both arms share problem difficulty, so resampling problems
    # jointly cancels the between-problem variance that an unpaired bootstrap keeps.
    paired_width = first["delta_ci_high"] - first["delta_ci_low"]
    unpaired_low, unpaired_high = _unpaired_delta_ci(eopd_c, opd_c)
    unpaired_width = unpaired_high - unpaired_low
    assert paired_width < 0.8 * unpaired_width
    record_metric("bootstrap paired Delta CI width (pp)", 100 * paired_width)
    record_metric("bootstrap unpaired Delta CI width (pp)", 100 * unpaired_width)

    # Reordering problems jointly leaves the estimate unchanged; breaking the pairing does not.
    perm = torch.randperm(300, generator=torch.Generator().manual_seed(3))
    shuffled = paired_bootstrap_eopd_vs_opd(eopd_c[perm], eopd_t[perm], opd_c[perm], opd_t[perm], seed=7)
    assert shuffled["delta"] == pytest.approx(first["delta"]) and shuffled["ratio"] == pytest.approx(first["ratio"])
    broken = paired_bootstrap_eopd_vs_opd(eopd_c[perm], eopd_t[perm], opd_c, opd_t, seed=7)
    assert broken["delta_ci_high"] - broken["delta_ci_low"] > 1.2 * paired_width

    # Zero-correct resamples: inf when only EOPD has none, 0 when only OPD has none, undefined when both.
    one = torch.zeros(4, 8, dtype=torch.bool)
    one[0, 0] = True
    toks = torch.full((4, 8), 10.0)
    none = torch.zeros(4, 8, dtype=torch.bool)
    all_right = torch.ones(4, 8, dtype=torch.bool)
    sparse = paired_bootstrap_eopd_vs_opd(one, toks, all_right, toks, num_resamples=2000, seed=0)
    assert sparse["num_infinite_ratio_draws"] > 0 and sparse["ratio_ci_high"] == math.inf
    assert sparse["num_undefined_ratio_draws"] == 0 and math.isfinite(sparse["ratio"])
    opd_empty = paired_bootstrap_eopd_vs_opd(all_right, toks, none, toks, num_resamples=200, seed=0)
    assert opd_empty["ratio"] == 0.0 and opd_empty["ratio_ci_high"] == 0.0
    both_empty = paired_bootstrap_eopd_vs_opd(none, toks, none, toks, num_resamples=200, seed=0)
    assert math.isnan(both_empty["ratio"]) and both_empty["num_undefined_ratio_draws"] == 200
    assert both_empty["ratio_ci_high"] == math.inf and both_empty["delta"] == 0.0
    assert classify_joint_ci_outcome(
        both_empty["delta_ci_low"], both_empty["delta_ci_high"], both_empty["ratio_ci_high"],
        ratio_ci_low=both_empty["ratio_ci_low"],
    ) == "inconclusive"

    # --- all six outcomes, end to end on synthetic arms ---
    num = 400
    solvable_low = torch.zeros(num)
    solvable_low[:160] = 0.5  # 40% of problems solvable
    solvable_high = torch.zeros(num)
    solvable_high[:240] = 0.5  # 60% of problems solvable
    low_c, _ = _simulate_arm(solvable_low, 1000, seed=11)
    high_c, _ = _simulate_arm(solvable_high, 1000, seed=12)
    tok = lambda value: torch.full((num, 8), float(value))  # noqa: E731

    near_c = low_c.clone()  # a near-copy: two problems flipped each way
    near_c[0] = False
    near_c[1] = False
    near_c[160, 0] = True
    near_c[161, 0] = True

    small = 60
    small_prob = torch.zeros(small)
    small_prob[:24] = 0.5
    small_low, _ = _simulate_arm(small_prob, 1000, seed=13)
    small_high = small_low.clone()
    small_high[-3:, 0] = True

    gain, cheaper = "accuracy_gain_non_inferior_cost", "equivalent_accuracy_efficiency_gain"
    scenarios = {
        "positive_joint_effect": (high_c, tok(1000), low_c, tok(1000), False, gain),
        "positive_joint_effect/efficiency": (near_c, tok(700), low_c, tok(1000), False, cheaper),
        "negative_accuracy_effect": (low_c, tok(1000), high_c, tok(1000), False, None),
        "mixed_trade_off": (high_c, tok(3000), low_c, tok(1000), False, None),
        "practical_equivalence": (near_c, tok(1000), low_c, tok(1000), False, None),
        "inconclusive": (small_high, tok(1000)[:small], small_low, tok(1000)[:small], False, None),
        "training_engineering_failure": (high_c, tok(1000), low_c, tok(1000), True, None),
    }
    seen, seen_subtypes = set(), set()
    for label, (e_c, e_t, o_c, o_t, failure, subtype) in scenarios.items():
        expected = label.split("/")[0]
        ci = paired_bootstrap_eopd_vs_opd(e_c, e_t, o_c, o_t, seed=0)
        bounds = (ci["delta_ci_low"], ci["delta_ci_high"], ci["ratio_ci_high"])
        kwargs = dict(ratio_ci_low=ci["ratio_ci_low"], engineering_failure=failure)
        detailed = classify_joint_ci_outcome_detailed(*bounds, **kwargs)
        json.dumps(detailed)
        assert detailed["outcome"] == expected == classify_joint_ci_outcome(*bounds, **kwargs)
        assert detailed["subtype"] == subtype
        assert ci["ratio_ci_low"] <= ci["ratio"] <= ci["ratio_ci_high"]
        seen.add(detailed["outcome"])
        seen_subtypes.add(detailed["subtype"])
        record_metric(f"outcome[{label}] Delta pp CI low", ci["delta_pp_ci_low"])
        record_metric(f"outcome[{label}] Delta pp CI high", ci["delta_pp_ci_high"])
        record_metric(f"outcome[{label}] R CI low", ci["ratio_ci_low"])
        record_metric(f"outcome[{label}] R CI high", ci["ratio_ci_high"])
    assert seen == set(evaluation.JOINT_OUTCOMES)
    assert seen_subtypes == {None, *evaluation.POSITIVE_SUBTYPES}

    # --- decision rule: boundaries and precedence ---
    assert evaluation.EFFICIENCY_EQUIVALENCE_LB == 0.90 and evaluation.EFFICIENCY_NON_INFERIORITY_UB == 1.10
    assert evaluation.POSITIVE_SUBTYPES == (gain, cheaper)

    def classify(delta_low, delta_high, ratio_low, ratio_high, **kwargs):
        result = classify_joint_ci_outcome_detailed(delta_low, delta_high, ratio_high, ratio_ci_low=ratio_low, **kwargs)
        assert result["outcome"] in evaluation.JOINT_OUTCOMES
        assert (result["subtype"] is not None) == (result["outcome"] == "positive_joint_effect")
        assert result["outcome"] == classify_joint_ci_outcome(
            delta_low, delta_high, ratio_high, ratio_ci_low=ratio_low, **kwargs
        )
        return result["outcome"], result["subtype"]

    # Accuracy gain: the 1.10 bound is inclusive.
    assert classify(0.01, 0.05, 0.95, 1.10) == ("positive_joint_effect", gain)
    assert classify(0.01, 0.05, 0.95, 1.1001) == ("mixed_trade_off", None)
    assert classify(0.01, 0.05, 1.20, math.inf) == ("mixed_trade_off", None)
    assert classify(0.005, 0.015, 0.95, 1.05) == ("positive_joint_effect", gain)  # positive inside the band
    assert classify(0.005, 0.015, 0.95, 1.25) == ("mixed_trade_off", None)
    assert classify(0.005, 0.015, 0.70, 0.85) == ("positive_joint_effect", gain)  # gain takes precedence
    assert classify(0.0, 0.015, 0.95, 1.05) == ("practical_equivalence", None)  # lower bound 0 is not > 0

    # Equivalent accuracy with an efficiency gain: the +/-2 pp band is inclusive, 0.90 is strict.
    assert classify(-0.02, 0.02, 0.70, 0.8999) == ("positive_joint_effect", cheaper)
    assert classify(-0.02, 0.02, 0.70, 0.90) == ("inconclusive", None)  # R interval straddles 0.90
    assert classify(-0.0201, 0.02, 0.70, 0.85) == ("inconclusive", None)
    assert classify(-0.02, 0.0201, 0.70, 0.85) == ("inconclusive", None)
    assert classify(0.0, 0.0, 0.50, 0.60) == ("positive_joint_effect", cheaper)
    assert classify(-0.02, 0.0, 0.70, 0.85) == ("positive_joint_effect", cheaper)  # upper bound 0 is not < 0
    assert classify(0.0, 0.02, 0.70, 0.85) == ("positive_joint_effect", cheaper)  # lower bound 0 is not > 0

    # A significant Pass@8 loss is negative whatever the efficiency: the
    # negative rule precedes the efficiency-gain subtype.
    assert classify(-0.015, -0.005, 0.70, 0.85) == ("negative_accuracy_effect", None)
    assert classify(-0.02, -0.0001, 0.10, 0.20) == ("negative_accuracy_effect", None)
    assert classify(-0.015, -0.005, 0.95, 1.00) == ("negative_accuracy_effect", None)
    assert classify(-0.015, -0.005, 1.20, 1.50) == ("negative_accuracy_effect", None)
    assert classify(-0.05, -0.03, 0.70, 0.85) == ("negative_accuracy_effect", None)
    # Likewise a significant gain is never downgraded to the efficiency subtype.
    assert classify(0.0001, 0.02, 0.70, 0.85) == ("positive_joint_effect", gain)
    assert classify(-0.10, 0.0, 0.85, 0.95) == ("inconclusive", None)  # upper bound 0 is not < 0

    # Practical equivalence: both ratio bounds are inclusive.
    assert classify(-0.02, 0.02, 0.90, 1.10) == ("practical_equivalence", None)
    assert classify(-0.02, 0.02, 0.8999, 1.10) == ("inconclusive", None)
    assert classify(-0.02, 0.02, 0.90, 1.1001) == ("inconclusive", None)
    assert classify(-0.01, 0.01, 0.85, 0.95) == ("inconclusive", None)  # straddles 0.90
    assert classify(-0.01, 0.01, 1.05, 1.15) == ("inconclusive", None)  # straddles 1.10
    assert classify(-0.05, 0.05, 0.95, 1.05) == ("inconclusive", None)  # straddles +/-2 pp

    # Undefined bounds never produce a claim, except a negative accuracy effect.
    assert classify(0.01, 0.05, 0.95, math.nan) == ("inconclusive", None)
    assert classify(-0.01, 0.01, math.nan, 1.05) == ("inconclusive", None)
    assert classify(math.nan, math.nan, 0.95, 1.05) == ("inconclusive", None)
    assert classify(-0.05, -0.01, math.nan, math.nan) == ("negative_accuracy_effect", None)
    assert classify(-0.01, 0.01, 0.95, math.inf) == ("inconclusive", None)

    # Engineering failure overrides everything.
    for bounds in ((0.01, 0.05, 0.95, 1.00), (-0.05, -0.01, 0.95, 1.00), (-0.01, 0.01, 0.70, 0.85)):
        assert classify(*bounds, engineering_failure=True) == ("training_engineering_failure", None)

    # Exactly one outcome for every combination on a grid around the thresholds.
    deltas = (-0.05, -0.0201, -0.02, -0.01, 0.0, 0.01, 0.02, 0.0201, 0.05)
    ratios = (0.70, 0.8999, 0.90, 1.00, 1.10, 1.1001, 1.50)
    counts = {name: 0 for name in evaluation.JOINT_OUTCOMES}
    for d_low in deltas:
        for d_high in deltas:
            for r_low in ratios:
                for r_high in ratios:
                    if d_low <= d_high and r_low <= r_high:
                        counts[classify(d_low, d_high, r_low, r_high)[0]] += 1
    assert all(counts[name] > 0 for name in evaluation.JOINT_OUTCOMES if name != "training_engineering_failure")
    # The equivalence rules are only ever reached by an interval that contains zero.
    for d_low in deltas:
        for d_high in deltas:
            for r_low in ratios:
                for r_high in ratios:
                    if d_low <= d_high and r_low <= r_high:
                        outcome, subtype = classify(d_low, d_high, r_low, r_high)
                        if outcome == "practical_equivalence" or subtype == cheaper:
                            assert d_low <= 0.0 <= d_high
                        if d_high < 0.0:
                            assert outcome == "negative_accuracy_effect"
                        if d_low > 0.0:
                            assert outcome in ("positive_joint_effect", "mixed_trade_off") and subtype != cheaper

    # Omitting the lower ratio bound keeps the earlier single-bound behavior.
    assert classify_joint_ci_outcome(-0.02, 0.02, 1.10) == "practical_equivalence"
    assert classify_joint_ci_outcome(0.01, 0.05, 1.10) == "positive_joint_effect"
    assert classify_joint_ci_outcome_detailed(-0.01, 0.01, 1.05)["ratio_ci_low"] is None
    with pytest.raises(ValueError):
        classify(0.05, 0.01, 0.95, 1.0)
    with pytest.raises(ValueError):
        classify(0.01, 0.05, 1.05, 1.0)


def test_h1a_localization_statistics():
    assert evaluation.H1A_CONCENTRATION_TOP_PCT == 15.0 and evaluation.H1A_NUM_BINS == 10

    # Spearman with ties, against hand-computed average ranks.
    x = [10.0, 20.0, 20.0, 30.0, 40.0]  # ranks 1, 2.5, 2.5, 4, 5
    y = [1.0, 3.0, 2.0, 2.0, 5.0]  # ranks 1, 4, 2.5, 2.5, 5
    ranks_x = torch.tensor([1.0, 2.5, 2.5, 4.0, 5.0], dtype=torch.float64)
    ranks_y = torch.tensor([1.0, 4.0, 2.5, 2.5, 5.0], dtype=torch.float64)
    cx, cy = ranks_x - ranks_x.mean(), ranks_y - ranks_y.mean()
    expected_rho = ((cx * cy).sum() / torch.sqrt((cx**2).sum() * (cy**2).sum())).item()
    assert spearman_rank_correlation(x, y) == pytest.approx(expected_rho)
    assert spearman_rank_correlation([1, 2, 3, 4], [10, 100, 1000, 10000]) == pytest.approx(1.0)
    assert spearman_rank_correlation([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(spearman_rank_correlation([1, 2, 3], [5, 5, 5]))  # a constant input has no rank order
    assert math.isnan(spearman_rank_correlation([1.0], [2.0]))
    with pytest.raises(ValueError):
        spearman_rank_correlation([1, 2], [1, 2, 3])

    # Concentration: 20 tokens, divergence only on the three highest-entropy ones.
    entropy = torch.arange(20, dtype=torch.float32)
    divergence = torch.zeros(20)
    divergence[17:] = torch.tensor([1.0, 2.0, 3.0])
    full = compute_h1a_localization(entropy, divergence)
    json.dumps(full)
    assert full["num_tokens"] == 20 and full["num_top_tokens"] == 3  # ceil(0.15 * 20)
    assert full["top_fraction"] == 0.15 and full["entropy_threshold_nats"] == 17.0
    assert full["concentration"] == 1.0 and full["concentration_ratio"] == pytest.approx(1 / 0.15)
    assert full["total_kl"] == 6.0 and full["top_kl"] == 6.0 and full["spearman_rho"] > 0.5

    # Even spread: C equals the token share; reversed: nothing in the top.
    even = compute_h1a_localization(entropy, torch.ones(20))
    assert even["concentration"] == pytest.approx(0.15) and even["concentration_ratio"] == pytest.approx(1.0)
    assert math.isnan(even["spearman_rho"])
    low = compute_h1a_localization(entropy, divergence.flip(0))
    assert low["concentration"] == 0.0 and low["spearman_rho"] < -0.5

    # ceil of the count, and a hand-computed fraction.
    seven = compute_h1a_localization(torch.arange(7.0), torch.arange(1.0, 8.0))
    assert seven["num_top_tokens"] == 2  # ceil(1.05)
    assert seven["concentration"] == pytest.approx((6.0 + 7.0) / 28.0)
    assert compute_h1a_localization(torch.arange(7.0), torch.arange(1.0, 8.0), top_pct=100.0)["concentration"] == 1.0
    assert compute_h1a_localization(torch.arange(3.0), torch.ones(3), top_pct=1.0)["num_top_tokens"] == 1

    # Entropy-binned curve: equal-count bins in entropy order.
    curve = compute_h1a_localization(entropy, entropy**2, num_bins=10)["bins"]
    assert len(curve) == 10 and [b["num_tokens"] for b in curve] == [2] * 10
    assert curve[0] == {
        "bin": 0, "num_tokens": 2, "entropy_low": 0.0, "entropy_high": 1.0, "mean_entropy": 0.5, "mean_kl": 0.5,
    }
    assert curve[-1]["mean_entropy"] == 18.5 and curve[-1]["mean_kl"] == (18.0**2 + 19.0**2) / 2
    assert all(a["mean_entropy"] < b["mean_entropy"] for a, b in zip(curve, curve[1:]))
    assert sum(b["num_tokens"] for b in compute_h1a_localization(entropy, divergence, num_bins=3)["bins"]) == 20
    assert compute_h1a_localization(torch.arange(4.0), torch.ones(4), num_bins=10)["num_bins"] == 4

    # The mask selects active tokens; values elsewhere are ignored.
    mask = torch.ones(2, 20, dtype=torch.bool)
    mask[1] = False
    stacked_entropy = torch.stack([entropy, torch.full((20,), float("nan"))])
    stacked_kl = torch.stack([divergence, torch.full((20,), float("inf"))])
    masked = compute_h1a_localization(stacked_entropy, stacked_kl, mask)
    assert masked == full

    assert math.isnan(compute_h1a_localization(entropy, torch.zeros(20))["concentration"])
    for bad in (
        dict(teacher_entropies=entropy, token_kls=torch.ones(19)),
        dict(teacher_entropies=entropy, token_kls=torch.ones(20), mask=torch.zeros(20, dtype=torch.bool)),
        dict(teacher_entropies=entropy, token_kls=torch.ones(20), top_pct=0.0),
        dict(teacher_entropies=entropy, token_kls=torch.ones(20), num_bins=0),
        dict(teacher_entropies=stacked_entropy, token_kls=stacked_kl),
    ):
        with pytest.raises(ValueError):
            compute_h1a_localization(**bad)


def test_tokens_to_first_success_is_distinct_from_tokens_per_correct():
    tokens = [
        [100, 200, 300, 400],  # first correct on attempt 3
        [50, 60, 70, 80],  # correct on attempt 1, and again later
        [10, 20, 30, 40],  # never solved
        [5, 5, 5, 5],  # correct on the last attempt only
    ]
    corrects = [
        [0, 0, 1, 1],
        [1, 0, 1, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 1],
    ]
    out = compute_tokens_to_first_success(tokens, corrects)
    json.dumps(out)
    assert out["num_problems"] == 4 and out["samples_per_problem"] == 4
    assert out["num_solved_problems"] == 3 and out["num_unsolved_problems"] == 1
    assert out["total_tokens_to_first_success"] == 600 + 50 + 20
    assert out["mean_tokens_to_first_success"] == pytest.approx(670 / 3)
    assert out["mean_attempts_to_first_success"] == pytest.approx((3 + 1 + 4) / 3)
    assert out["unsolved_token_overhead"] == 100
    assert out["tokens_per_solved_problem_with_overhead"] == pytest.approx(770 / 3)

    # T_C counts every attempt of every problem, including the unsolved one.
    total_tokens = sum(sum(row) for row in tokens)
    assert out["tokens_per_correct"] == pytest.approx(total_tokens / 5)
    assert out["tokens_per_correct"] == compute_cost_per_correct(tokens, corrects)
    assert out["tokens_per_correct"] != out["mean_tokens_to_first_success"]

    # Attempts after the first success never change the oracle cost.
    padded = [row[:] for row in tokens]
    padded[1][3] = 10_000
    assert compute_tokens_to_first_success(padded, corrects)["total_tokens_to_first_success"] == 670
    assert compute_tokens_to_first_success(padded, corrects)["tokens_per_correct"] > out["tokens_per_correct"]

    # Nothing solved: no first success, infinite cost, all tokens are overhead.
    none = compute_tokens_to_first_success(tokens, [[0] * 4] * 4)
    assert none["num_solved_problems"] == 0 and math.isnan(none["mean_tokens_to_first_success"])
    assert none["unsolved_token_overhead"] == total_tokens
    assert none["tokens_per_correct"] == math.inf == none["tokens_per_solved_problem_with_overhead"]
    everything = compute_tokens_to_first_success(tokens, [[1] * 4] * 4)
    assert everything["total_tokens_to_first_success"] == 100 + 50 + 10 + 5
    assert everything["mean_attempts_to_first_success"] == 1.0 and everything["unsolved_token_overhead"] == 0

    with pytest.raises(ValueError):
        compute_tokens_to_first_success([1, 2, 3], [1, 0, 0])
    with pytest.raises(ValueError):
        compute_tokens_to_first_success(tokens, [[1, 0]] * 4)


def test_gemma4_parser_edge_cases():
    opener, closer = "<|channel>thought\n", "<channel|>"
    assert (THOUGHT_START, THOUGHT_END) == (opener, closer)

    # Closed thought block.
    closed = parse_gemma4_thinking(f"{opener}Compute 6 * 7 = 42.{closer}\\boxed{{42}}<turn|>")
    assert closed.compliant and not closed.has_repeated_channel_markers
    assert closed.thought == "Compute 6 * 7 = 42." and closed.answer_text == "\\boxed{42}"
    assert set(dataclasses.asdict(closed)) == {
        "compliant", "thought", "answer_text", "has_thought_start", "has_thought_end", "has_repeated_channel_markers",
    }

    # Unclosed thought block (budget exhausted inside the thought).
    unclosed = parse_gemma4_thinking(f"{opener}Let me try again, and again, and")
    assert not unclosed.compliant and unclosed.has_thought_start and not unclosed.has_thought_end
    assert unclosed.answer_text is None and not unclosed.has_repeated_channel_markers

    # Repeated openers or closers are flagged and never compliant.
    reopened = parse_gemma4_thinking(f"{opener}first{closer}\\boxed{{1}}{opener}second{closer}\\boxed{{2}}<turn|>")
    assert reopened.has_repeated_channel_markers and not reopened.compliant
    assert reopened.has_thought_start and reopened.has_thought_end and reopened.thought == "first"
    two_openers = parse_gemma4_thinking(f"{opener}a{opener}b{closer}\\boxed{{3}}")
    assert two_openers.has_repeated_channel_markers and not two_openers.compliant
    two_closers = parse_gemma4_thinking(f"{opener}a{closer}\\boxed{{3}}{closer}<turn|>")
    assert two_closers.has_repeated_channel_markers and not two_closers.compliant
    stray_closers = parse_gemma4_thinking(f"{closer}{closer}\\boxed{{3}}")
    assert stray_closers.has_repeated_channel_markers and not stray_closers.has_thought_start
    # The same answer with single markers is compliant: only the repetition differs.
    assert parse_gemma4_thinking(f"{opener}a{closer}\\boxed{{3}}<turn|>").compliant
    # Another channel name is not the thought opener and is not counted as one.
    other = parse_gemma4_thinking(f"{opener}a{closer}\\boxed{{3}}<|channel>final\nx")
    assert not other.has_repeated_channel_markers and other.compliant

    # Immediate stop token: nothing generated.
    for stop in ("<turn|>", "<eos>", "<turn|><eos>", "", "<|tool_response>"):
        immediate = parse_gemma4_thinking(stop)
        assert not immediate.compliant and immediate.thought is None and immediate.answer_text is None
        assert not immediate.has_thought_start and not immediate.has_thought_end
        assert not immediate.has_repeated_channel_markers
    # Thought closed, then an immediate stop: format present, answer missing.
    for stop in ("<turn|>", "<eos>", "<turn|><eos><pad><pad>"):
        no_answer = parse_gemma4_thinking(f"{opener}work{closer}{stop}")
        assert not no_answer.compliant and no_answer.has_thought_end and no_answer.answer_text is None

    # Malformed output.
    malformed = [
        "<|channel>thought no newline after the channel name" + closer + "\\boxed{1}",
        "<channel>thought\nmissing pipe<channel|>\\boxed{1}",
        "thought\nno channel token at all \\boxed{1}",
        f"{closer}{opener}closer before the opener",
        f"{opener}{closer}",
    ]
    for text in malformed:
        parsed = parse_gemma4_thinking(text)
        assert not parsed.compliant and not parsed.has_repeated_channel_markers
    empty_thought = parse_gemma4_thinking(f"{opener}{closer}\\boxed{{5}}<turn|>")
    assert empty_thought.compliant and empty_thought.thought == ""  # empty thought, well-formed answer

    # <|think|> is the prompt-side control token, not a generated channel delimiter.
    assert "<|think|>" not in (THOUGHT_START, THOUGHT_END) and "<|think|>" not in THOUGHT_START
    control_only = parse_gemma4_thinking("<|think|>\\boxed{9}<turn|>")
    assert not control_only.compliant and not control_only.has_thought_start
    with_control = parse_gemma4_thinking(f"<|think|>{opener}reason{closer}\\boxed{{9}}<turn|>")
    assert with_control.compliant and with_control.thought == "reason"
    assert not with_control.has_repeated_channel_markers
    echoed = parse_gemma4_thinking(f"{opener}the <|think|> token <|think|> again{closer}\\boxed{{9}}<turn|>")
    assert echoed.compliant and not echoed.has_repeated_channel_markers

    # Intermediate answers in the thought are not the final answer.
    drifted = parse_gemma4_thinking(f"{opener}So \\boxed{{42}}. Hmm, maybe not.{closer}The answer is \\boxed{{40}}.<turn|>")
    assert extract_boxed_answer(drifted.thought) == "42"
    assert extract_boxed_answer(drifted.answer_text) == "40"
    assert not answers_match(extract_boxed_answer(drifted.answer_text), "42")
    thought_only = parse_gemma4_thinking(f"{opener}So \\boxed{{42}}.{closer}I think it is forty-two.<turn|>")
    assert thought_only.compliant and extract_boxed_answer(thought_only.answer_text) is None
    never_closed = parse_gemma4_thinking(f"{opener}So \\boxed{{42}}. Let me double check")
    assert never_closed.answer_text is None and extract_boxed_answer(never_closed.thought) == "42"
    response_only = parse_gemma4_thinking(f"{opener}Routine arithmetic.{closer}\\boxed{{42}}<turn|>")
    assert extract_boxed_answer(response_only.thought) is None
    assert answers_match(extract_boxed_answer(response_only.answer_text), "42")


# ---------------------------------------------------------------------------
# H1b
# ---------------------------------------------------------------------------


def _trajectory(tid, length, onset, offset=0.0):
    return {
        "trajectory_id": tid,
        "features": {
            "teacher_entropy": [offset + i for i in range(length)],
            "token_kl": [offset + 0.5 * i for i in range(length)],
            "token_pos": list(range(length)),
        },
        "failure_onset_token_idx": onset,
    }


def test_h1b_pre_onset_windows_and_schema():
    # --- annotation schema ---
    annotation = BehavioralAnnotation(
        repetition_loop=True,
        loop_start_token_idx=412,
        answer_abandoned=True,
        correct_intermediate_found=True,
        first_correct_token_idx=230,
        truncated=True,
        annotator_confidence="high",
    )
    assert annotation.labels() == ["repetition_loop", "answer_abandoned", "truncated"]  # multi-label
    assert set(annotation.to_dict()) == {
        "repetition_loop", "loop_start_token_idx", "answer_abandoned", "correct_intermediate_found",
        "first_correct_token_idx", "productive_correction", "redundant_verification", "truncated",
        "annotator_confidence",
    }
    json.dumps(annotation.to_dict())
    assert BehavioralAnnotation().labels() == [] and BehavioralAnnotation().annotator_confidence == "medium"
    assert BehavioralAnnotation(productive_correction=True, correct_intermediate_found=True).labels() == [
        "productive_correction"
    ]
    for bad in (
        {"annotator_confidence": "certain"},
        {"loop_start_token_idx": 5},
        {"first_correct_token_idx": 5},
        {"answer_abandoned": True},
        {"repetition_loop": True, "loop_start_token_idx": -1},
    ):
        with pytest.raises(ValueError):
            BehavioralAnnotation(**bad)

    # --- windows ---
    trajectories = [
        _trajectory("fail_late", 400, 200),
        _trajectory("fail_early", 300, 30, offset=1000.0),
        _trajectory("fail_at_zero", 100, 0),
        _trajectory("clean_long", 500, None, offset=2000.0),
        _trajectory("clean_short", 150, None, offset=3000.0),
        _trajectory("fail_soon_after", 400, 230, offset=4000.0),  # fails within 64 tokens of position 200
        _trajectory("fail_much_later", 400, 264, offset=5000.0),  # first failure exactly 64 tokens after 200
    ]
    records, summary = extract_pre_onset_windows(trajectories, seed=0)
    json.dumps(records)
    assert summary["window_tokens"] == 64
    assert summary["condition_prediction_on_final_length"] is False
    assert summary["num_failure_trajectories"] == 5 and summary["num_positives_without_prefix"] == 1
    by_pair = {}
    for record in records:
        by_pair.setdefault(record["pair_id"], {})[record["label"]] = record

    late = by_pair["fail_late"]
    assert late[1]["trajectory_id"] == "fail_late"
    assert (late[1]["window_start"], late[1]["window_end"], late[1]["anchor_token_idx"]) == (136, 200, 200)
    assert late[1]["features"]["token_pos"] == list(range(136, 200))  # 64 tokens, all strictly before onset
    assert max(late[1]["features"]["token_pos"]) < 200
    assert late[1]["features"]["teacher_entropy"] == [float(i) for i in range(136, 200)]

    # The matched negative covers the same prefix positions in a trajectory
    # with no failure before position 200 + 64.
    negative = late[0]
    assert negative["trajectory_id"] in {"clean_long", "fail_much_later"}
    assert negative["trajectory_id"] not in {"clean_short", "fail_soon_after", "fail_late"}
    assert (negative["window_start"], negative["window_end"]) == (136, 200)
    assert negative["features"]["token_pos"] == list(range(136, 200))

    # An onset inside the first 64 tokens gives a shorter window that starts at 0.
    early = by_pair["fail_early"]
    assert (early[1]["window_start"], early[1]["window_end"]) == (0, 30)
    assert early[1]["features"]["token_pos"] == list(range(30))
    assert early[0]["features"]["token_pos"] == list(range(30))

    by_id = {t["trajectory_id"]: t for t in trajectories}
    negatives_used = [r["trajectory_id"] for r in records if r["label"] == 0]
    assert len(negatives_used) == len(set(negatives_used))  # each negative used once
    for record in records:
        anchor = record["anchor_token_idx"]
        assert record["window_end"] == anchor and record["window_start"] == max(0, anchor - 64)
        assert len(record["features"]["token_pos"]) == anchor - record["window_start"] <= 64
        source_onset = by_id[record["trajectory_id"]]["failure_onset_token_idx"]
        if record["label"] == 1:
            assert source_onset == anchor
        else:
            assert source_onset is None or source_onset >= anchor + 64
        # No sequence length, and nothing derived from it, in a record.
        assert set(record) == {
            "trajectory_id", "label", "pair_id", "anchor_token_idx", "window_start", "window_end", "features",
        }
        assert not any("len" in key for key in record)
    assert "fail_at_zero" not in by_pair
    assert summary["num_pairs"] == len(records) // 2 == len(by_pair)
    assert summary["num_pairs"] + summary["num_positives_without_negative"] == 4

    # Windows do not depend on what happens after them: extending every
    # trajectory with extra tokens leaves the records unchanged.
    extended = []
    for t in trajectories:
        longer = {name: list(values) + [9e9] * 20 for name, values in t["features"].items()}
        extended.append({**t, "features": longer})
    assert extract_pre_onset_windows(extended, seed=0)[0] == records
    assert extract_pre_onset_windows(trajectories, seed=0)[0] == records  # deterministic

    # No eligible negative: the positive is skipped and counted.
    alone, alone_summary = extract_pre_onset_windows([_trajectory("a", 300, 200), _trajectory("b", 300, 210)])
    assert alone == [] and alone_summary["num_positives_without_negative"] == 2

    with pytest.raises(ValueError):
        extract_pre_onset_windows([_trajectory("a", 10, 10)])
    with pytest.raises(ValueError):
        extract_pre_onset_windows([_trajectory("a", 10, None), _trajectory("a", 10, None)])


def test_h1b_truncated_trajectories_are_right_censored_as_negatives():
    window, onset = 64, 200

    def trajectory(tid, length, failure_onset=None, truncated=None):
        entry = {
            "trajectory_id": tid,
            "features": {"entropy": [float(i) for i in range(length)]},
            "failure_onset_token_idx": failure_onset,
        }
        if truncated is not None:
            entry["truncated"] = truncated
        return entry

    positive = trajectory("fail", 300, failure_onset=onset)

    def negatives_for(*candidates, seeds=range(20)):
        chosen = set()
        for seed in seeds:
            records, summary = extract_pre_onset_windows([positive, *candidates], window=window, seed=seed)
            chosen |= {r["trajectory_id"] for r in records if r["label"] == 0}
        return chosen, summary

    # Truncated 30 tokens after the anchor: the 64 tokens after it were not observed.
    chosen, summary = negatives_for(trajectory("cut_30", onset + 30, truncated=True))
    assert chosen == set() and summary["num_pairs"] == 0
    assert summary["num_positives_without_negative"] == 1
    assert summary["num_censored_negative_exclusions"] == 1 and summary["num_truncated_trajectories"] == 1
    assert summary["censoring_rule"] == "truncated_trajectories_need_64_observed_tokens_after_the_anchor"

    # Truncated exactly 64 tokens after the anchor: the full window was observed.
    chosen, summary = negatives_for(trajectory("cut_64", onset + 64, truncated=True))
    assert chosen == {"cut_64"} and summary["num_censored_negative_exclusions"] == 0
    # One token short of the window is still censored.
    assert negatives_for(trajectory("cut_63", onset + 63, truncated=True))[0] == set()

    # Ended on a stop token: complete, eligible even if it ended right at the anchor.
    assert negatives_for(trajectory("done_at_onset", onset, truncated=False))[0] == {"done_at_onset"}
    assert negatives_for(trajectory("done_30", onset + 30, truncated=False))[0] == {"done_30"}
    # The flag defaults to False.
    assert negatives_for(trajectory("no_flag", onset + 30))[0] == {"no_flag"}
    # Too short to reach the anchor at all: never a negative, truncated or not.
    assert negatives_for(trajectory("short", onset - 1, truncated=False))[0] == set()

    # Mixed pool: only uncensored trajectories are ever drawn.
    pool = [
        trajectory("cut_30", onset + 30, truncated=True),
        trajectory("cut_63", onset + 63, truncated=True),
        trajectory("cut_64", onset + 64, truncated=True),
        trajectory("done_30", onset + 30, truncated=False),
        trajectory("long", 400),
    ]
    chosen, summary = negatives_for(*pool, seeds=range(60))
    assert chosen == {"cut_64", "done_30", "long"}
    assert summary["num_truncated_trajectories"] == 3 and summary["num_censored_negative_exclusions"] == 2

    # Censoring depends on the anchor: the same truncated trajectory is a
    # valid negative for an earlier onset.
    early = trajectory("early_fail", 300, failure_onset=100)
    records, _ = extract_pre_onset_windows([early, trajectory("cut", 230, truncated=True)], window=window, seed=0)
    assert [r["trajectory_id"] for r in records] == ["early_fail", "cut"]
    records, _ = extract_pre_onset_windows([positive, trajectory("cut", 230, truncated=True)], window=window, seed=0)
    assert records == []

    # A truncated trajectory with its own failure is still a positive.
    truncated_failure = trajectory("cut_fail", 220, failure_onset=150, truncated=True)
    records, _ = extract_pre_onset_windows([truncated_failure, trajectory("long", 400)], window=window, seed=0)
    assert [(r["trajectory_id"], r["label"]) for r in records] == [("cut_fail", 1), ("long", 0)]
    # Records still carry no length and no truncation flag.
    assert all(set(r) == {"trajectory_id", "label", "pair_id", "anchor_token_idx", "window_start", "window_end", "features"} for r in records)


# ---------------------------------------------------------------------------
# Hesitation penalty
# ---------------------------------------------------------------------------


def test_lotfi_penalty_calibration_and_phrase_mass():
    assert len(DEFAULT_HESITATION_MARKERS) == 50 == len(set(DEFAULT_HESITATION_MARKERS))
    assert all(marker == marker.strip() and marker for marker in DEFAULT_HESITATION_MARKERS)
    assert LOTFI_LOGIT_BIAS_GRID == (-1.0, -2.0, -3.0, -5.0)

    # Toy word-level tokenizer: one id per distinct whitespace-separated word.
    vocabulary: dict[str, int] = {}

    def encode(text):
        return [vocabulary.setdefault(word, len(vocabulary)) for word in text.split()]

    first_ids = marker_first_token_ids(encode)
    assert first_ids == sorted(set(first_ids)) and len(first_ids) == 50  # one word, one id
    assert encode("wait")[0] in first_ids and encode("Wait")[0] in first_ids
    # Multi-word markers contribute their first token only, and can share it.
    assert marker_first_token_ids(encode, ("let me", "let us")) == [encode("let")[0]]

    bias = build_hesitation_logit_bias(encode, -3.0)
    assert set(bias) == set(first_ids) and set(bias.values()) == {-3.0}
    assert build_hesitation_logit_bias(encode, -2, markers=("wait", "hmm")) == {
        encode("wait")[0]: -2.0, encode("hmm")[0]: -2.0,
    }
    assert set(build_hesitation_logit_bias(encode, 0.0).values()) == {0.0}
    with pytest.raises(ValueError):
        build_hesitation_logit_bias(encode, 1.0)
    with pytest.raises(ValueError):
        build_hesitation_logit_bias(encode, float("nan"))
    with pytest.raises(ValueError):
        build_hesitation_logit_bias(lambda text: [], -1.0)

    # --- applying the bias ---
    vocab = len(vocabulary) + 5
    logits = torch.randn(2, 3, vocab, generator=torch.Generator().manual_seed(0))
    original = logits.clone()
    biased = apply_logit_bias(logits, bias)
    assert torch.equal(logits, original) and biased is not logits  # input untouched
    marked = torch.zeros(vocab, dtype=torch.bool)
    marked[first_ids] = True
    assert torch.equal(biased[..., ~marked], original[..., ~marked])
    assert torch.allclose(biased[..., marked], original[..., marked] - 3.0)
    assert torch.equal(apply_logit_bias(logits, {}), original)
    with pytest.raises(ValueError):
        apply_logit_bias(logits, {vocab: -1.0})

    # The penalty lowers single-token hesitation mass.
    mass_before = single_token_hesitation_mass(torch.softmax(original, dim=-1), first_ids)
    mass_after = single_token_hesitation_mass(torch.softmax(biased, dim=-1), first_ids)
    assert mass_before.shape == (2, 3) and (mass_after < mass_before).all()

    # --- dev calibration ---
    dev = {
        -1.0: {"tokens_per_correct": 4200.0, "num_correct": 60},
        -2.0: {"tokens_per_correct": 3900.0, "num_correct": 58},
        -3.0: {"tokens_per_correct": 3650.0, "num_correct": 55},
        -5.0: {"tokens_per_correct": 4800.0, "num_correct": 31},
    }
    choice = select_lotfi_bias_on_dev(dev)
    json.dumps(choice)
    assert choice["selected_bias"] == -3.0 and choice["tokens_per_correct"] == 3650.0
    assert choice["select_on"] == "dev_math_tokens_per_correct" and choice["rejected"] == {}

    # Non-finite and zero-correct entries are rejected even if they look cheapest.
    degenerate = {
        -1.0: {"tokens_per_correct": 4200.0},
        -2.0: {"tokens_per_correct": math.inf},
        -3.0: {"tokens_per_correct": math.nan},
        -5.0: {"tokens_per_correct": 10.0, "num_correct": 0},
    }
    choice = select_lotfi_bias_on_dev(degenerate)
    assert choice["selected_bias"] == -1.0
    assert choice["rejected"] == {
        -2.0: "non_finite_or_non_positive_cost",
        -3.0: "non_finite_or_non_positive_cost",
        -5.0: "zero_correct",
    }
    # Exact ties go to the weaker intervention.
    tie = {-5.0: {"tokens_per_correct": 3000.0}, -2.0: {"tokens_per_correct": 3000.0}, -3.0: {"tokens_per_correct": 3000.0}}
    assert select_lotfi_bias_on_dev(tie)["selected_bias"] == -2.0
    with pytest.raises(ValueError, match="grid"):
        select_lotfi_bias_on_dev({-4.0: {"tokens_per_correct": 1.0}})
    with pytest.raises(ValueError, match="usable"):
        select_lotfi_bias_on_dev({-1.0: {"tokens_per_correct": math.inf}})

    # --- single-token proxy vs. exact phrase probability ---
    # Toy 4-token model: a = "let", b = "me", plus two other tokens.
    a, b = 0, 1
    after_context = torch.tensor([0.30, 0.10, 0.40, 0.20])  # p(. | c)
    after_a = torch.tensor([0.05, 0.60, 0.25, 0.10])  # p(. | c, a)
    after_ab = torch.tensor([0.10, 0.10, 0.70, 0.10])  # p(. | c, a, b)
    table = {(9,): after_context, (9, a): after_a, (9, a, b): after_ab}
    calls = []

    def next_token_logprobs(ids):
        calls.append(tuple(ids))
        return table[tuple(ids)].log()

    prob, log_prob = exact_phrase_probability(next_token_logprobs, [9], [a, b])
    assert prob == pytest.approx(0.30 * 0.60) and log_prob == pytest.approx(math.log(0.18))
    assert calls == [(9,), (9, a)]  # conditions on the context, then on context + a

    proxy = single_token_hesitation_mass(after_context, [a]).item()
    assert proxy == pytest.approx(0.30)
    assert prob < proxy and proxy - prob == pytest.approx(0.30 * 0.40)  # continuation probability 0.6 < 1

    single, _ = exact_phrase_probability(next_token_logprobs, [9], [a])
    assert single == pytest.approx(proxy)  # the two agree only for a one-token phrase
    three, _ = exact_phrase_probability(next_token_logprobs, [9], [a, b, 2])
    assert three == pytest.approx(0.30 * 0.60 * 0.70)

    # Duplicate ids are counted once; batched probabilities are supported.
    assert single_token_hesitation_mass(after_context, [a, a, 2]).item() == pytest.approx(0.70)
    stacked = torch.stack([after_context, after_a])
    assert torch.allclose(single_token_hesitation_mass(stacked, [a, b]), torch.tensor([0.40, 0.65]))
    with pytest.raises(ValueError):
        exact_phrase_probability(next_token_logprobs, [9], [])


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

MATH_PROBLEM = (
    "Let $f(x) = x^2 + 3x + 2$. Find the sum of all real values of $x$ for which "
    "$f(f(x)) = 0$ and express your answer as a common fraction."
)
AIME_PROBLEM = (
    "Find the number of ordered pairs $(a, b)$ of positive integers such that "
    "$a + b = 1000$ and neither $a$ nor $b$ has a zero digit in its decimal representation."
)


def test_dataset_deduplication_and_report(tmp_path):
    # --- normalization and n-grams ---
    assert normalize_prompt_text("  Find  $\\left( x+1 \\right)$\n NOW!  ") == "find ( x+1 ) now"
    assert normalize_prompt_text("\\(a\\) and \\[b\\].") == "a and b"
    assert normalize_prompt_text("x \\rightarrow 0") == "x \\rightarrow 0"
    words = [f"w{i}" for i in range(20)]
    grams = word_ngrams(" ".join(words))
    assert len(grams) == 8 and all(len(g) == 13 for g in grams)
    assert word_ngrams("What is 2 + 2?") == {("what", "is", "2", "+", "2")}  # fewer than 13 words
    assert word_ngrams("") == set() and word_ngrams("  $ $ ") == set()
    assert len(word_ngrams(" ".join(words), n=5)) == 16

    sealed = {"MATH-500": [MATH_PROBLEM, "What is 2 + 2?"], "AIME-2024-2026": [{"prompt": AIME_PROBLEM}]}
    fresh = [
        "A circle has radius 7. Compute the area of the largest square that can be inscribed in the circle.",
        "How many positive divisors does the integer 360 have, counting both 1 and 360 itself among them?",
        "Solve for y: 3y - 7 = 11.",
    ]
    candidates = [
        {"id": 0, "prompt": fresh[0]},
        {"id": 1, "prompt": MATH_PROBLEM},  # exact, MATH-500
        {"id": 2, "prompt": "  " + MATH_PROBLEM.upper().replace("$", "") + "  "},  # normalized, MATH-500
        {"id": 3, "prompt": "Warm-up problem. " + AIME_PROBLEM + " Show all of your work."},  # fuzzy, AIME
        {"id": 4, "prompt": fresh[1]},
        {"id": 5, "prompt": AIME_PROBLEM},  # exact, AIME
        {"id": 6, "prompt": fresh[0]},  # internal exact duplicate
        {"id": 7, "prompt": fresh[1].lower() + "!"},  # internal normalized duplicate
        {"id": 8, "prompt": "Extra credit: " + fresh[0] + " Round to the nearest integer."},  # internal fuzzy
        {"id": 9, "prompt": "what is 2 + 2"},  # short prompt, normalized match
        {"id": 10, "prompt": fresh[2]},  # short and new
        {"id": 11, "prompt": "\\(" + AIME_PROBLEM.replace("$", "") + "\\)"},  # normalized, AIME
    ]
    kept, report = deduplicate_against_sealed(candidates, sealed)
    assert [record["id"] for record in kept] == [0, 4, 10]
    assert report["disclosure"] == "deduplicated under specified matching procedures"
    assert report["num_candidates"] == 12 and report["num_kept"] == 3 and report["num_removed"] == 9
    assert report["benchmarks"]["MATH-500"] == {
        "num_prompts": 2, "exact": 1, "normalized": 2, "fuzzy_13gram": 0, "total": 3,
    }
    assert report["benchmarks"]["AIME-2024-2026"] == {
        "num_prompts": 1, "exact": 1, "normalized": 1, "fuzzy_13gram": 1, "total": 3,
    }
    assert report["internal_duplicates"] == {"exact": 1, "normalized": 1, "fuzzy_13gram": 1, "total": 3}
    assert report["procedure"]["ngram_size"] == 13 and report["procedure"]["min_ngram_overlap"] == 1
    removed = {entry["index"]: (entry["matched"], entry["match_type"]) for entry in report["removed"]}
    assert removed == {
        1: ("MATH-500", "exact"),
        2: ("MATH-500", "normalized"),
        3: ("AIME-2024-2026", "fuzzy_13gram"),
        5: ("AIME-2024-2026", "exact"),
        6: ("internal", "exact"),
        7: ("internal", "normalized"),
        8: ("internal", "fuzzy_13gram"),
        9: ("MATH-500", "normalized"),
        11: ("AIME-2024-2026", "normalized"),
    }

    # A stricter overlap threshold lets a single shared 13-gram through.
    one_shared = " ".join(AIME_PROBLEM.split()[:13]) + " and then something entirely different follows here instead."
    assert deduplicate_against_sealed([one_shared], sealed)[1]["benchmarks"]["AIME-2024-2026"]["fuzzy_13gram"] == 1
    assert deduplicate_against_sealed([one_shared], sealed, min_ngram_overlap=2)[1]["num_kept"] == 1

    # Plain strings work as records; max_keep stops early and is reported.
    strings, string_report = deduplicate_against_sealed([c["prompt"] for c in candidates], sealed, max_keep=2)
    assert strings == [fresh[0], fresh[1]]
    assert string_report["num_kept"] == 2 and string_report["num_not_considered_after_max_keep"] == 7
    assert string_report["num_removed"] + 2 + 7 == 12

    # --- train_math vs. dev_math disjointness ---
    pool = [f"Problem {i}: compute the remainder when {i} to the power {i + 3} is divided by {i + 7}, "
            f"then add the number of primes below {10 * i + 20}." for i in range(40)]
    dev_math, dev_report = deduplicate_against_sealed(pool, sealed, max_keep=10)
    assert len(dev_math) == 10 and dev_report["num_removed"] == 0
    train_math, train_report = deduplicate_against_sealed(pool, {**sealed, "dev_math": dev_math})
    assert len(train_math) == 30 and not set(train_math) & set(dev_math)
    assert train_report["benchmarks"]["dev_math"] == {
        "num_prompts": 10, "exact": 10, "normalized": 0, "fuzzy_13gram": 0, "total": 10,
    }
    dev_norm = {normalize_prompt_text(p) for p in dev_math}
    dev_grams = set().union(*(word_ngrams(p) for p in dev_math))
    for prompt in train_math:
        assert normalize_prompt_text(prompt) not in dev_norm and not word_ngrams(prompt) & dev_grams
    # A reworded dev prompt in the train pool is still caught.
    leaked = [dev_math[0].replace("Problem 0:", "Exercise:"), pool[20]]
    _, leak_report = deduplicate_against_sealed(leaked, {"dev_math": dev_math})
    assert leak_report["benchmarks"]["dev_math"]["fuzzy_13gram"] == 1 and leak_report["num_kept"] == 1

    # Short prompts and empty inputs do not crash.
    short_kept, short_report = deduplicate_against_sealed(["2+2?", "", "2+2?", "3+3?"], sealed)
    assert short_kept == ["2+2?", "", "3+3?"] and short_report["internal_duplicates"]["exact"] == 1
    assert deduplicate_against_sealed([], sealed)[1]["num_kept"] == 0
    with pytest.raises(ValueError):
        deduplicate_against_sealed(pool, sealed, min_ngram_overlap=0)

    # --- report round trip ---
    path = write_dedup_report(report, tmp_path / "manifests" / "dedup_report.json")
    assert path.name == "dedup_report.json"
    assert json.loads(path.read_text(encoding="utf-8")) == report
