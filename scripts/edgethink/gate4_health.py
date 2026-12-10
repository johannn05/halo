#!/usr/bin/env python3
"""Gate 4: the health of a distilled W3 checkpoint against the BF16 teacher, and the go/no-go of the 250-step pilot.

The criteria are the research lead's amendment of 2026-12-02 (``docs/COMPETITION_AMENDMENT_EDGETHINK.md``, section
8). The pre-registered ``repetition_8gram_rate < 0.40`` is computed and reported as before; the BF16 teacher itself
scores 100% on it on ``dev_math``, so the warm start is judged against what the teacher measures:

``dev_math``
    accuracy at least 0.85 of BF16's; valid format at least 0.90 of BF16's; truncation at most BF16's plus 5
    points; mean repeated 8-gram ratio at most BF16's plus 0.05; degenerate-loop rate at most BF16's plus 0.05.
IFEval, MMLU-Pro non-math, BFCL
    the headline score at least 0.95 of BF16's. IFEval with thinking on and off, and BFCL's call and irrelevance
    items, are tracked beside them and decide nothing.

The pilot (Stage 4a) continues into the rest of the epoch only when every loss in its log is finite, the held-out
loss at its last step is at least 5% below the held-out loss at step 50, and ``dev_math`` >= 20%, IFEval >= 55%
and BFCL >= 50% for the checkpoint of its last step. The 5% is this file's reading of "decreased meaningfully";
it was fixed before the pilot ran.

    python scripts/edgethink/gate4_health.py --bf16 artifacts/gate3_baselines/bf16 \\
        --arm w3_ptq_g128=artifacts/gate3_baselines/w3_ptq_g128 \\
        --arm qad_step250=artifacts/gate4/qad_step250 --stage4a qad_step250 \\
        --log-history artifacts/gate4/qad_step250/trainer_log.json --out logs/gate4_stage4a.json

Each ``--arm`` directory is what ``run_retention_eval.py --completions-from`` wrote, with the raw generation file
as ``completions.jsonl``. Nothing here generates or grades.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import gate3_baseline_report as baseline_report  # noqa: E402

DEV_MATH_MIN_RELATIVE_ACCURACY = 0.85
DEV_MATH_MIN_RELATIVE_VALID_FORMAT = 0.90
DEV_MATH_MAX_ADDED_TRUNCATION = 0.05
DEV_MATH_MAX_ADDED_REPEATED_NGRAM_RATIO = 0.05
DEV_MATH_MAX_ADDED_DEGENERATE_LOOP_RATE = 0.05
RETENTION_MIN_RELATIVE = 0.95
RETENTION_SUITES = ("ifeval", "mmlu_pro_non_math", "bfcl_tool_use")
TRACKED = {
    "ifeval": ("ifeval_thinking_on", "ifeval_thinking_off"),
    "bfcl_tool_use": ("call_accuracy", "irrelevance_accuracy"),
}
PRE_REGISTERED_MAX_8GRAM_REPETITION = 0.40

STAGE4A_MIN_SCORES = {"dev_math": 0.20, "ifeval": 0.55, "bfcl_tool_use": 0.50}
STAGE4A_FIRST_EVAL_STEP = 50
STAGE4A_MIN_RELATIVE_EVAL_LOSS_DROP = 0.05
# The step-250 gate of the run on mix_75_25_v3 (ruling of Prompt #8): dev_math at least 25%, and fewer than 15 of
# the 160 BFCL completions may open the thought channel twice in a row (113 did after 250 steps on mix_75_25_v2).
STAGE4A_V3_MIN_SCORES = {"dev_math": 0.25, "ifeval": 0.55, "bfcl_tool_use": 0.50}
STAGE4A_V3_MAX_BFCL_DOUBLE_OPENS = 14
STAGE4A_RULES = {
    "v2": {"min_scores": STAGE4A_MIN_SCORES, "max_bfcl_double_opens": None},
    "v3": {"min_scores": STAGE4A_V3_MIN_SCORES, "max_bfcl_double_opens": STAGE4A_V3_MAX_BFCL_DOUBLE_OPENS},
}
THOUGHT_OPEN = "<|channel>thought\n"


def double_open_thoughts(completions: Path) -> dict[str, int]:
    """Per suite, the completions of a raw generation file that open the thought channel twice in a row."""
    counts: dict[str, int] = {suite: 0 for suite in baseline_report.CATEGORIES}
    with open(completions, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                suite = record["id"].split("::", 1)[0]
                counts[suite] += str(record.get("text", "")).startswith(THOUGHT_OPEN + THOUGHT_OPEN)
    return counts


def gate4_thresholds(baseline: Mapping[str, Any]) -> dict[str, Any]:
    """The Gate 4 thresholds that follow from one scored BF16 run."""
    categories = baseline["categories"]
    dev = categories["dev_math"]
    generation = dev["generation"]
    return {
        "dev_math": {
            "accuracy_min": DEV_MATH_MIN_RELATIVE_ACCURACY * dev["score"],
            "valid_format_rate_min": DEV_MATH_MIN_RELATIVE_VALID_FORMAT * dev["valid_format_rate"],
            "truncation_rate_max": generation["truncation_rate"] + DEV_MATH_MAX_ADDED_TRUNCATION,
            "mean_repeated_ngram_ratio_max": (
                generation["mean_repeated_ngram_ratio"] + DEV_MATH_MAX_ADDED_REPEATED_NGRAM_RATIO
            ),
            "degenerate_loop_rate_max": generation["degenerate_loop_rate"] + DEV_MATH_MAX_ADDED_DEGENERATE_LOOP_RATE,
        },
        "retention": {suite: RETENTION_MIN_RELATIVE * categories[suite]["score"] for suite in RETENTION_SUITES},
        "baseline": {
            "dev_math_accuracy": dev["score"],
            "dev_math_valid_format_rate": dev["valid_format_rate"],
            "dev_math_truncation_rate": generation["truncation_rate"],
            "dev_math_mean_repeated_ngram_ratio": generation["mean_repeated_ngram_ratio"],
            "dev_math_degenerate_loop_rate": generation["degenerate_loop_rate"],
            "dev_math_repetition_8gram_rate": generation["repetition_8gram_rate"],
            **{suite: categories[suite]["score"] for suite in RETENTION_SUITES},
        },
    }


def _criterion(name: str, value: float, comparison: str, threshold: float) -> dict[str, Any]:
    passed = value >= threshold if comparison == ">=" else value <= threshold
    return {"criterion": name, "value": value, "comparison": comparison, "threshold": threshold,
            "passed": bool(passed)}


def evaluate_gate4(baseline: Mapping[str, Any], arm: Mapping[str, Any]) -> dict[str, Any]:
    """Every Gate 4 criterion for one checkpoint, pass or fail, plus what is tracked without deciding."""
    limits = gate4_thresholds(baseline)
    dev = arm["categories"]["dev_math"]
    generation = dev["generation"]
    criteria = [
        _criterion("dev_math accuracy", dev["score"], ">=", limits["dev_math"]["accuracy_min"]),
        _criterion(
            "dev_math valid format", dev["valid_format_rate"], ">=", limits["dev_math"]["valid_format_rate_min"]
        ),
        _criterion(
            "dev_math truncation", generation["truncation_rate"], "<=", limits["dev_math"]["truncation_rate_max"]
        ),
        _criterion(
            "dev_math mean repeated 8-gram ratio", generation["mean_repeated_ngram_ratio"], "<=",
            limits["dev_math"]["mean_repeated_ngram_ratio_max"],
        ),
        _criterion(
            "dev_math degenerate-loop rate", generation["degenerate_loop_rate"], "<=",
            limits["dev_math"]["degenerate_loop_rate_max"],
        ),
        *(
            _criterion(f"{suite} retention", arm["categories"][suite]["score"], ">=", limits["retention"][suite])
            for suite in RETENTION_SUITES
        ),
    ]  # fmt: skip
    tracked = {
        f"{suite}.{key}": {"value": arm["categories"][suite][key], "baseline": baseline["categories"][suite][key]}
        for suite, keys in TRACKED.items()
        for key in keys
    }
    rate = generation["repetition_8gram_rate"]
    return {
        "checkpoint": arm["label"],
        "criteria": criteria,
        "passed": all(criterion["passed"] for criterion in criteria),
        "failed": [criterion["criterion"] for criterion in criteria if not criterion["passed"]],
        "tracked_not_deciding": tracked,
        "pre_registered_repetition_8gram_rate": {
            "value": rate,
            "threshold": PRE_REGISTERED_MAX_8GRAM_REPETITION,
            "below_threshold": rate < PRE_REGISTERED_MAX_8GRAM_REPETITION,
            "baseline_value": baseline["categories"]["dev_math"]["generation"]["repetition_8gram_rate"],
            "note": "reported unchanged; superseded as a deciding criterion by the amendment of 2026-12-02",
        },
        "thresholds": limits,
    }


def loss_curves(log_history: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Training and held-out loss by step from a trainer's log history (or a run record's ``logs``)."""
    train, held_out = {}, {}
    for entry in log_history:
        step = entry.get("step")
        if step is None:
            continue
        if "eval_loss" in entry:
            held_out[int(step)] = float(entry["eval_loss"])
        elif "loss" in entry:
            train[int(step)] = float(entry["loss"])
    return {
        "train_loss": [[step, train[step]] for step in sorted(train)],
        "eval_loss": [[step, held_out[step]] for step in sorted(held_out)],
    }


def evaluate_stage4a(
    arm: Mapping[str, Any], log_history: Sequence[Mapping[str, Any]], last_step: int = 250, rules: str = "v2"
) -> dict[str, Any]:
    """The go/no-go after the pilot. ``go`` is true only when every check passes. ``rules`` names the score
    thresholds and, for ``v3``, the limit on BFCL completions that open the thought channel twice in a row."""
    curves = loss_curves(log_history)
    train = [loss for _, loss in curves["train_loss"]]
    held_out = dict(curves["eval_loss"])
    checks = []
    finite = bool(train) and bool(held_out) and all(math.isfinite(v) for v in [*train, *held_out.values()])
    checks.append({"check": "every training and held-out loss is finite", "passed": finite,
                   "detail": f"{len(train)} training losses, {len(held_out)} held-out losses"})
    first, last = held_out.get(STAGE4A_FIRST_EVAL_STEP), held_out.get(last_step)
    if first is None or last is None or not finite:
        checks.append({"check": "held-out loss fell from the first evaluation to the last", "passed": False,
                       "detail": f"held-out loss at step {STAGE4A_FIRST_EVAL_STEP}: {first}; at {last_step}: {last}"})
    else:
        drop = (first - last) / first
        checks.append({
            "check": f"held-out loss at step {last_step} at least "
            f"{STAGE4A_MIN_RELATIVE_EVAL_LOSS_DROP:.0%} below step {STAGE4A_FIRST_EVAL_STEP}",
            "passed": bool(drop >= STAGE4A_MIN_RELATIVE_EVAL_LOSS_DROP),
            "detail": f"{first:.4f} -> {last:.4f}, relative drop {drop:.3f}",
        })
    for suite, minimum in STAGE4A_RULES[rules]["min_scores"].items():
        score = arm["categories"][suite]["score"]
        checks.append({"check": f"{suite} >= {minimum:.0%}", "passed": bool(score >= minimum),
                       "detail": f"{score:.4f}"})
    limit = STAGE4A_RULES[rules]["max_bfcl_double_opens"]
    if limit is not None:
        stutters = (arm.get("double_open_thoughts") or {}).get("bfcl_tool_use")
        checks.append({
            "check": f"BFCL completions opening the thought channel twice in a row < {limit + 1} of 160",
            "passed": stutters is not None and stutters <= limit,
            "detail": str(stutters),
        })
    return {
        "checkpoint": arm["label"],
        "rules": rules,
        "last_step": last_step,
        "checks": checks,
        "go": all(check["passed"] for check in checks),
        "failed": [check["check"] for check in checks if not check["passed"]],
        "curves": curves,
    }


def _pct(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return "inf" if math.isinf(value) else f"{100 * value:.1f}"


def comparison_table(baseline: Mapping[str, Any], arms: Sequence[Mapping[str, Any]]) -> str:
    """One row per reported quantity, one column per checkpoint, BF16 first."""
    blocks = [baseline, *arms]
    header = "| Suite | Quantity | " + " | ".join(block["label"] for block in blocks) + " |"
    lines = [header, "|---|---|" + "---:|" * len(blocks)]

    def row(suite: str, quantity: str, values: Sequence[str], first: bool = False) -> None:
        lines.append(f"| {suite if first else ''} | {quantity} | " + " | ".join(values) + " |")

    def score(suite: str, key: str) -> list[str]:
        return [_pct(block["categories"][suite][key]) for block in blocks]

    def generation(suite: str, key: str, form: str) -> list[str]:
        return [form.format(block["categories"][suite]["generation"][key]) for block in blocks]

    dev = "dev_math (150)"
    row(dev, "accuracy, %", score("dev_math", "score"), True)
    for budget in baseline_report.TOKEN_BUDGETS:
        row(dev, f"A({budget}): correct within {budget:,} tokens, %",
            [_pct(block["categories"]["dev_math"]["accuracy_within_tokens"][str(budget)]) for block in blocks])
    row(dev, "valid format, %", score("dev_math", "valid_format_rate"))
    row(dev, "mean completion tokens", generation("dev_math", "mean_completion_tokens", "{:,.0f}"))
    per_correct = [block["categories"]["dev_math"]["tokens_per_correct"] for block in blocks]
    row(dev, "tokens per correct answer", ["inf" if math.isinf(v) else f"{v:,.0f}" for v in per_correct])
    row(dev, "hit the token limit, %",
        [_pct(b["categories"]["dev_math"]["generation"]["truncation_rate"]) for b in blocks])
    row(dev, "repetition_8gram_rate, %",
        [_pct(b["categories"]["dev_math"]["generation"]["repetition_8gram_rate"]) for b in blocks])
    row(dev, "mean_repeated_ngram_ratio", generation("dev_math", "mean_repeated_ngram_ratio", "{:.3f}"))
    row(dev, "degenerate_loop_rate, %",
        [_pct(b["categories"]["dev_math"]["generation"]["degenerate_loop_rate"]) for b in blocks])
    row("IFEval (160)", "overall, %", score("ifeval", "score"), True)
    row("", "thinking on (80), %", score("ifeval", "ifeval_thinking_on"))
    row("", "thinking off (80), %", score("ifeval", "ifeval_thinking_off"))
    row("MMLU-Pro non-math (240)", "accuracy, %", score("mmlu_pro_non_math", "score"), True)
    row("BFCL (160)", "overall, %", score("bfcl_tool_use", "score"), True)
    row("", "call items (120), %", score("bfcl_tool_use", "call_accuracy"))
    row("", "irrelevance items (40), %", score("bfcl_tool_use", "irrelevance_accuracy"))
    if all("double_open_thoughts" in block for block in blocks):
        row("", "thought opened twice in a row, of 160",
            [str(block["double_open_thoughts"]["bfcl_tool_use"]) for block in blocks])
        for suite, size in (("dev_math", 150), ("ifeval", 160), ("mmlu_pro_non_math", 240)):
            row("thought opened twice in a row" if suite == "dev_math" else "", f"{suite}, of {size}",
                [str(block["double_open_thoughts"][suite]) for block in blocks], suite == "dev_math")
    return "\n".join(lines)


def gate_table(result: Mapping[str, Any]) -> str:
    lines = [f"| Gate 4 criterion ({result['checkpoint']}) | Value | Needs | Result |", "|---|---:|---:|---|"]
    for criterion in result["criteria"]:
        ratio = "ratio" in criterion["criterion"]
        value = f"{criterion['value']:.3f}" if ratio else f"{100 * criterion['value']:.1f}%"
        threshold = f"{criterion['threshold']:.3f}" if ratio else f"{100 * criterion['threshold']:.1f}%"
        lines.append(
            f"| {criterion['criterion']} | {value} | {criterion['comparison']} {threshold} "
            f"| {'PASS' if criterion['passed'] else 'FAIL'} |"
        )
    return "\n".join(lines)


def load_block(directory: Path) -> dict[str, Any]:
    block = baseline_report.checkpoint_block(directory, directory / "completions.jsonl")
    block.pop("_correct", None)
    block.pop("_retention", None)
    block["double_open_thoughts"] = double_open_thoughts(directory / "completions.jsonl")
    return block


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bf16", type=Path, required=True, help="the scored BF16 run")
    parser.add_argument("--arm", action="append", default=[], help="label=directory of a scored checkpoint")
    parser.add_argument("--stage4a", default=None, help="label of the arm the pilot's go/no-go is decided on")
    parser.add_argument("--stage4a-last-step", type=int, default=250)
    parser.add_argument("--stage4a-rules", choices=sorted(STAGE4A_RULES), default="v2")
    parser.add_argument("--log-history", type=Path, default=None, help="JSON list of the trainer's log entries")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    baseline = load_block(args.bf16)
    arms = []
    for spec in args.arm:
        label, separator, directory = spec.partition("=")
        if not separator:
            parser.error(f"--arm takes label=directory, got {spec!r}")
        block = load_block(Path(directory))
        if block["label"] != label:
            parser.error(f"{directory} holds the run labelled {block['label']!r}, not {label!r}")
        if block["settings"] != baseline["settings"]:
            parser.error(f"{label} was generated with other settings than the BF16 run")
        arms.append(block)
    result: dict[str, Any] = {
        "thresholds": gate4_thresholds(baseline),
        "baseline": baseline,
        "arms": {arm["label"]: arm for arm in arms},
        "gate4": {arm["label"]: evaluate_gate4(baseline, arm) for arm in arms},
        "table": comparison_table(baseline, arms),
    }
    print(result["table"])
    for arm in arms:
        print()
        print(gate_table(result["gate4"][arm["label"]]))
        print(f"Gate 4 for {arm['label']}: {'PASS' if result['gate4'][arm['label']]['passed'] else 'FAIL'}")
    go = None
    if args.stage4a is not None:
        if args.log_history is None or args.stage4a not in result["arms"]:
            parser.error("--stage4a needs --log-history and an --arm of that label")
        history = json.loads(args.log_history.read_text(encoding="utf-8"))
        decision = evaluate_stage4a(
            result["arms"][args.stage4a], history, args.stage4a_last_step, args.stage4a_rules
        )
        result["stage4a"] = decision
        go = decision["go"]
        print()
        for check in decision["checks"]:
            print(f"[{'PASS' if check['passed'] else 'FAIL'}] {check['check']}: {check['detail']}")
        print(f"Stage 4a: {'GO, the rest of the epoch may run' if go else 'NO-GO: ' + '; '.join(decision['failed'])}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0 if go in (None, True) else 3


if __name__ == "__main__":
    raise SystemExit(main())
