"""CPU tests of the Gate 4 amendment: the degenerate-loop diagnostic, the thresholds that follow from the BF16
baseline, the per-criterion verdict and the go/no-go of the pilot. No model: the blocks are written by hand."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

from evaluation import compute_degenerate_loop_rate, compute_repetition_8gram_rate
from evaluation.parsing import DEGENERATE_LOOP_RULES, MAX_8GRAM_REPETITION

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import gate4_health as gate4  # noqa: E402


def test_degenerate_loop_rate_is_stricter_than_the_8gram_rate_and_leaves_it_alone():
    assert DEGENERATE_LOOP_RULES == ((8, 5), (16, 3)) and MAX_8GRAM_REPETITION == 0.40
    eight, sixteen = list(range(100, 108)), list(range(200, 216))
    filler = iter(range(1000, 100000))

    def spaced(run, times):                      # the run `times` times, each followed by a token seen nowhere else
        return [token for _ in range(times) for token in (*run, next(filler))]

    completions = [
        list(range(40)),             # nothing repeats
        spaced(eight, 2),            # a formula restated once: the 8-gram rate counts it, this does not
        spaced(eight, 4),            # four times: still under the 8-gram rule
        spaced(eight, 5),            # an 8-gram five times
        spaced(sixteen, 3),          # a 16-gram three times (its 8-grams only three times)
        [7] * 40,                    # a stuck token: both rules
    ]
    result = compute_degenerate_loop_rate(completions)
    assert result["num_degenerate_loop_completions"] == 3 and result["degenerate_loop_rate"] == 0.5
    assert result["num_completions_by_rule"] == {"8gram_x5": 2, "16gram_x3": 2}
    assert result["degenerate_loop_rules"] == [[8, 5], [16, 3]]
    # The pre-registered rate is what it was: any 8-gram twice.
    assert compute_repetition_8gram_rate(completions)["repetition_8gram_rate"] == pytest.approx(5 / 6)
    assert compute_degenerate_loop_rate(["a b c d e f g h " * 5, "one two three"])["degenerate_loop_rate"] == 0.5
    assert compute_degenerate_loop_rate(completions, rules=[(8, 2)])["degenerate_loop_rate"] == pytest.approx(5 / 6)
    for bad in ([], "one string"):
        with pytest.raises((ValueError, TypeError)):
            compute_degenerate_loop_rate(bad)
    with pytest.raises(ValueError):
        compute_degenerate_loop_rate(completions, rules=[])


def _block(label, dev, ifeval, mmlu, bfcl, *, valid=0.82, truncation=0.0467, ratio=0.187, loops=0.907, rate=1.0):
    def generation(**extra):
        return {"mean_completion_tokens": 1000.0, "truncation_rate": 0.0, "repetition_8gram_rate": 0.5,
                "mean_repeated_ngram_ratio": 0.02, "degenerate_loop_rate": 0.05, **extra}

    return {
        "label": label,
        "settings": {"max_new_tokens": 8192, "seed": 0},
        "categories": {
            "dev_math": {
                "score": dev, "valid_format_rate": valid, "tokens_per_correct": 6000.0 if dev else float("inf"),
                "accuracy_within_tokens": {"1024": dev / 10, "2048": dev / 2},
                "generation": generation(truncation_rate=truncation, mean_repeated_ngram_ratio=ratio,
                                         degenerate_loop_rate=loops, repetition_8gram_rate=rate,
                                         mean_completion_tokens=3400.0),
            },
            "ifeval": {"score": ifeval, "ifeval_thinking_on": ifeval, "ifeval_thinking_off": ifeval,
                       "generation": generation()},
            "mmlu_pro_non_math": {"score": mmlu, "generation": generation()},
            "bfcl_tool_use": {"score": bfcl, "call_accuracy": bfcl, "irrelevance_accuracy": bfcl,
                              "generation": generation()},
        },
    }


BF16 = _block("bf16", 79 / 150, 0.79375, 0.6625, 0.83125)


def test_thresholds_are_the_amendments_numbers_for_the_measured_baseline():
    limits = gate4.gate4_thresholds(BF16)
    dev = limits["dev_math"]
    assert round(100 * dev["accuracy_min"], 1) == 44.8 and round(100 * dev["valid_format_rate_min"], 1) == 73.8
    assert round(100 * dev["truncation_rate_max"], 1) == 9.7
    assert round(dev["mean_repeated_ngram_ratio_max"], 3) == 0.237
    assert round(dev["degenerate_loop_rate_max"], 3) == 0.957
    retention = {suite: round(100 * value, 1) for suite, value in limits["retention"].items()}
    assert retention == {"ifeval": 75.4, "mmlu_pro_non_math": 62.9, "bfcl_tool_use": 79.0}


def test_gate4_passes_and_fails_criterion_by_criterion():
    healthy = _block("qad_epoch1", 0.47, 0.77, 0.64, 0.80, valid=0.78, truncation=0.08, ratio=0.21, loops=0.93)
    verdict = gate4.evaluate_gate4(BF16, healthy)
    assert verdict["passed"] and verdict["failed"] == [] and len(verdict["criteria"]) == 8
    # The pre-registered rate is reported, with the teacher's own value beside it, and decides nothing.
    reported = verdict["pre_registered_repetition_8gram_rate"]
    assert reported["value"] == 1.0 and reported["below_threshold"] is False and reported["baseline_value"] == 1.0
    assert set(verdict["tracked_not_deciding"]) == {
        "ifeval.ifeval_thinking_on", "ifeval.ifeval_thinking_off", "bfcl_tool_use.call_accuracy",
        "bfcl_tool_use.irrelevance_accuracy",
    }
    cases = {
        "dev_math accuracy": {"dev": 0.44},
        "dev_math valid format": {"valid": 0.73},
        "dev_math truncation": {"truncation": 0.10},
        "dev_math mean repeated 8-gram ratio": {"ratio": 0.24},
        "dev_math degenerate-loop rate": {"loops": 0.96},
    }
    for name, change in cases.items():
        arguments = {"dev": 0.47, "valid": 0.78, "truncation": 0.08, "ratio": 0.21, "loops": 0.93, **change}
        dev = arguments.pop("dev")
        failed = gate4.evaluate_gate4(BF16, _block("x", dev, 0.77, 0.64, 0.80, **arguments))
        assert failed["failed"] == [name] and not failed["passed"]
    for index, suite in enumerate(("ifeval", "mmlu_pro_non_math", "bfcl_tool_use")):
        scores = [0.77, 0.64, 0.80]
        scores[index] = [0.75, 0.62, 0.78][index]
        failed = gate4.evaluate_gate4(BF16, _block("x", 0.47, *scores, valid=0.78))
        assert failed["failed"] == [f"{suite} retention"]
    # Tracked sub-scores do not decide: IFEval with thinking on far below the teacher still passes.
    lopsided = copy.deepcopy(healthy)
    lopsided["categories"]["ifeval"]["ifeval_thinking_on"] = 0.2
    assert gate4.evaluate_gate4(BF16, lopsided)["passed"]
    assert gate4.evaluate_gate4(BF16, _block("w3_ptq", 0.0, 0.225, 0.004, 0.10, valid=0.007))["passed"] is False


def _history(eval_losses, train=(2.0, 1.5, 1.2)):
    entries = [{"step": step + 1, "loss": loss, "learning_rate": 1e-5} for step, loss in enumerate(train)]
    entries += [{"step": step, "eval_loss": loss} for step, loss in eval_losses.items()]
    return entries + [{"step": 250, "train_runtime": 900.0}]


def test_stage4a_goes_only_when_every_check_passes():
    recovered = _block("qad_step250", 0.30, 0.60, 0.40, 0.55, valid=0.6)
    falling = {50: 1.00, 100: 0.90, 150: 0.85, 200: 0.82, 250: 0.80}
    decision = gate4.evaluate_stage4a(recovered, _history(falling))
    assert decision["go"] and decision["failed"] == [] and len(decision["checks"]) == 5
    assert decision["curves"]["eval_loss"][0] == [50, 1.0] and decision["curves"]["train_loss"][-1] == [3, 1.2]
    assert gate4.STAGE4A_MIN_SCORES == {"dev_math": 0.20, "ifeval": 0.55, "bfcl_tool_use": 0.50}
    assert gate4.STAGE4A_MIN_RELATIVE_EVAL_LOSS_DROP == 0.05

    flat = {**falling, 250: 0.96}                                           # 4% below step 50: not meaningful
    assert gate4.evaluate_stage4a(recovered, _history(flat))["go"] is False
    assert gate4.evaluate_stage4a(recovered, _history({**falling, 250: 0.95}))["go"] is True     # exactly 5%
    rising = {**falling, 250: 1.10}
    assert gate4.evaluate_stage4a(recovered, _history(rising))["go"] is False
    assert gate4.evaluate_stage4a(recovered, _history(falling, train=(2.0, float("nan"))))["go"] is False
    assert gate4.evaluate_stage4a(recovered, _history({50: 1.0}))["go"] is False               # no step-250 loss
    assert gate4.evaluate_stage4a(recovered, _history({}))["go"] is False
    for scores in ((0.19, 0.60, 0.55), (0.30, 0.54, 0.55), (0.30, 0.60, 0.49)):
        weak = _block("qad_step250", scores[0], scores[1], 0.40, scores[2])
        decision = gate4.evaluate_stage4a(weak, _history(falling))
        assert decision["go"] is False and len(decision["failed"]) == 1
    # MMLU-Pro is not part of the pilot's gate.
    assert gate4.evaluate_stage4a(_block("qad_step250", 0.30, 0.60, 0.0, 0.55), _history(falling))["go"]


def test_tables_name_every_reported_quantity():
    arms = [_block("w3_ptq_g128", 0.0, 0.225, 0.004, 0.10, valid=0.007), _block("qad_step250", 0.3, 0.6, 0.4, 0.55)]
    table = gate4.comparison_table(BF16, arms)
    assert table.splitlines()[0] == "| Suite | Quantity | bf16 | w3_ptq_g128 | qad_step250 |"
    assert "| A(1024): correct within 1,024 tokens, % | 5.3 | 0.0 | 3.0 |" in table
    assert "| A(2048): correct within 2,048 tokens, % | 26.3 | 0.0 | 15.0 |" in table
    for needle in ("accuracy, %", "valid format, %", "mean completion tokens", "tokens per correct answer",
                   "hit the token limit, %", "repetition_8gram_rate, %", "mean_repeated_ngram_ratio",
                   "degenerate_loop_rate, %", "thinking on (80), %", "thinking off (80), %",
                   "MMLU-Pro non-math (240)", "call items (120), %", "irrelevance items (40), %", "| inf |"):
        assert needle in table, needle
    assert "thought opened twice in a row" not in table                     # only when every block counts them
    counted = [{**block, "double_open_thoughts": {"dev_math": 0, "ifeval": i, "mmlu_pro_non_math": 2 * i,
                                                  "bfcl_tool_use": 50 * i}} for i, block in enumerate([BF16, *arms])]
    stutters = gate4.comparison_table(counted[0], counted[1:])
    for needle in ("| thought opened twice in a row, of 160 | 0 | 50 | 100 |", "| dev_math, of 150 | 0 | 0 | 0 |",
                   "| ifeval, of 160 | 0 | 1 | 2 |", "| mmlu_pro_non_math, of 240 | 0 | 2 | 4 |"):
        assert needle in stutters, needle
    gate = gate4.gate_table(gate4.evaluate_gate4(BF16, arms[1]))
    assert gate.count("PASS") + gate.count("FAIL") == 8 and ">= 44.8%" in gate and "<= 0.237" in gate
