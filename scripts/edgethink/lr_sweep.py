#!/usr/bin/env python3
"""Choose the learning rate of the distillation run from short arms, by rules fixed before the arms ran.

    python scripts/edgethink/lr_sweep.py \\
        --arm 6e-5=logs/sweep/6e-5_record.json:logs/sweep/6e-5_codes.json \\
        --arm 1.5e-4=... --arm 3e-4=... --out logs/lr_sweep_v3.json

Each arm is the run record of ``train_qad.py --smoke-metrics`` (its ``logs`` hold the training loss of every step
and the held-out loss of every evaluation) and the report of ``compare_w3_codes.py`` for its last checkpoint.

An arm is eligible when all of these hold:

* every training and held-out loss is finite;
* the held-out loss never rises by more than 1% from one evaluation to the next (steps 25, 50, 75, 100; and from
  the evaluation before the first step, when the run made one);
* the training loss did not diverge: the mean of its last 25 steps is at most 1.25 times the mean of steps 26-50;
* more than 3% of the W3 codes differ from the zero-shot checkpoint's;
* the held-out loss at the last step is below 0.25.

The winner is the eligible arm with the lowest held-out loss at the last step. With no eligible arm there is no
winner and the full run does not start. A training step is flagged as a spike when its loss is more than 3 times
the median of the steps after warm-up; spikes are reported and decide nothing by themselves.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate4_health as gate4  # noqa: E402

MAX_FINAL_EVAL_LOSS = 0.25
MIN_SHARE_OF_CODES_CHANGED = 0.03
MAX_RELATIVE_RISE_BETWEEN_EVALUATIONS = 0.01
MAX_LATE_TO_EARLY_TRAIN_LOSS = 1.25
SPIKE_FACTOR = 3.0


def describe_arm(
    learning_rate: float, logs: Sequence[Mapping[str, Any]], codes: Mapping[str, Any], *, last_step: int = 100,
    warmup_steps: int = 20,
) -> dict[str, Any]:
    """One arm's curves, its checks, and whether it is eligible."""
    curves = gate4.loss_curves(logs)
    train, held_out = dict(curves["train_loss"]), dict(curves["eval_loss"])
    values = [*train.values(), *held_out.values()]
    finite = bool(train) and bool(held_out) and all(math.isfinite(value) for value in values)
    steps = sorted(held_out)
    rises = [
        {"from_step": a, "to_step": b, "relative_change": (held_out[b] - held_out[a]) / held_out[a]}
        for a, b in zip(steps, steps[1:])
        if finite and held_out[b] > held_out[a] * (1.0 + MAX_RELATIVE_RISE_BETWEEN_EVALUATIONS)
    ]
    early = [train[s] for s in range(26, 51) if s in train]
    late = [train[s] for s in range(last_step - 24, last_step + 1) if s in train]
    ratio = statistics.mean(late) / statistics.mean(early) if finite and early and late else None
    after_warmup = [loss for step, loss in train.items() if step > warmup_steps]
    median = statistics.median(after_warmup) if finite and after_warmup else None
    spikes = [step for step, loss in train.items() if median and step > warmup_steps and loss > SPIKE_FACTOR * median]
    final = held_out.get(last_step)
    share = codes.get("share_of_codes_changed")
    checks = {
        "losses_finite": finite,
        "held_out_loss_never_rises_more_than_1_percent": finite and len(steps) >= 2 and not rises,
        "training_loss_did_not_diverge": ratio is not None and ratio <= MAX_LATE_TO_EARLY_TRAIN_LOSS,
        "more_than_3_percent_of_codes_changed": share is not None and share > MIN_SHARE_OF_CODES_CHANGED,
        "final_held_out_loss_below_0.25": final is not None and finite and final < MAX_FINAL_EVAL_LOSS,
    }
    return {
        "learning_rate": learning_rate,
        "eval_loss": curves["eval_loss"],
        "final_eval_loss": final,
        "mean_train_loss": {
            "steps_1_25": statistics.mean(train[s] for s in range(1, 26) if s in train) if finite else None,
            "steps_26_50": statistics.mean(early) if finite and early else None,
            "steps_51_75": statistics.mean(train[s] for s in range(51, 76) if s in train) if finite else None,
            f"steps_{last_step - 24}_{last_step}": statistics.mean(late) if finite and late else None,
        },
        "late_to_early_train_loss": ratio,
        "train_loss_spike_steps": spikes,
        "held_out_rises": rises,
        "share_of_codes_changed": share,
        "share_of_group_scales_changed": codes.get("share_of_group_scales_changed"),
        "share_of_codes_changed_by_more_than_one_level": codes.get("share_of_codes_changed_by_more_than_one_level"),
        "checks": checks,
        "eligible": all(checks.values()),
    }


def select(arms: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    eligible = sorted((arm for arm in arms if arm["eligible"]), key=lambda arm: arm["final_eval_loss"])
    return {
        "rules": {
            "max_final_eval_loss": MAX_FINAL_EVAL_LOSS,
            "min_share_of_codes_changed": MIN_SHARE_OF_CODES_CHANGED,
            "max_relative_rise_between_evaluations": MAX_RELATIVE_RISE_BETWEEN_EVALUATIONS,
            "max_late_to_early_train_loss": MAX_LATE_TO_EARLY_TRAIN_LOSS,
            "winner": "the eligible arm with the lowest held-out loss at the last step",
        },
        "arms": list(arms),
        "eligible_learning_rates": [arm["learning_rate"] for arm in eligible],
        "winner": eligible[0]["learning_rate"] if eligible else None,
        "hard_stop": not eligible,
    }


TIE_WITHIN = 0.005


def select_downward(arms: Sequence[Mapping[str, Any]], *, last_step: int = 100) -> dict[str, Any]:
    """The rule of the downward sweep (research-lead ruling after the upward one found no eligible arm).

    An arm qualifies when every loss is finite and its held-out loss at the last step is below its held-out loss
    before training. Among those the lowest last-step held-out loss wins. Arms within 0.005 of that are tied, and
    the tie goes to the one whose held-out loss rose least between evaluations from step 50 on, then to the one
    that fell most from step 50 to the last step. No threshold on the loss and none on the codes: the learning
    rate is still near its peak at step 100. With no qualifying arm there is no winner.
    """
    described = []
    for arm in arms:
        losses = dict(arm["eval_loss"])
        first, final = losses.get(0), losses.get(last_step)
        late = [losses[s] for s in sorted(losses) if s >= 50]
        described.append({
            **arm,
            "qualifies": bool(
                arm["checks"]["losses_finite"] and first is not None and final is not None and final < first
            ),
            "late_rise": sum(max(b - a, 0.0) for a, b in zip(late, late[1:])),
            "drop_from_step_50": (losses[50] - final) if 50 in losses and final is not None else None,
        })
    qualifying = [arm for arm in described if arm["qualifies"]]
    winner = None
    tied: list[dict[str, Any]] = []
    if qualifying:
        best = min(arm["final_eval_loss"] for arm in qualifying)
        tied = [arm for arm in qualifying if arm["final_eval_loss"] - best <= TIE_WITHIN]
        winner = min(tied, key=lambda arm: (arm["late_rise"], -(arm["drop_from_step_50"] or 0.0),
                                            arm["final_eval_loss"]))
    return {
        "rules": {
            "qualifies": "finite losses and a last-step held-out loss below the one before training",
            "winner": "lowest last-step held-out loss; within 0.005, the least late rise, then the largest "
            "drop from step 50",
            "tie_within": TIE_WITHIN,
        },
        "arms": described,
        "qualifying": [arm.get("name", arm["learning_rate"]) for arm in qualifying],
        "tied_for_best": [arm.get("name", arm["learning_rate"]) for arm in tied],
        "winner": winner.get("name", winner["learning_rate"]) if winner else None,
        "hard_stop": winner is None,
    }


def table(result: Mapping[str, Any]) -> str:
    steps = sorted({step for arm in result["arms"] for step, _ in arm["eval_loss"]})
    lines = [
        "| Learning rate | " + " | ".join(f"held-out loss, step {step}" for step in steps)
        + " | codes changed | group scales changed | spikes | eligible |",
        "|---|" + "---:|" * (len(steps) + 3) + "---|",
    ]
    for arm in result["arms"]:
        losses = dict(arm["eval_loss"])
        cells = [f"{losses[step]:.4f}" if step in losses else "n/a" for step in steps]
        share = arm["share_of_codes_changed"]
        scales = arm["share_of_group_scales_changed"]
        failed = [name for name, passed in arm["checks"].items() if not passed]
        if "qualifies" in arm:  # the downward rule: no thresholds, only "better than no training"
            verdict = "yes" if arm["qualifies"] else "no"
        else:
            verdict = "yes" if arm["eligible"] else "no: " + ", ".join(failed)
        lines.append(
            f"| {arm.get('name') or format(arm['learning_rate'], '.1e')} | " + " | ".join(cells)
            + f" | {'n/a' if share is None else f'{100 * share:.2f}%'}"
            + f" | {'n/a' if scales is None else f'{100 * scales:.1f}%'} | {len(arm['train_loss_spike_steps'])}"
            + f" | {verdict} |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", action="append", required=True,
                        help="learning_rate=record.json:codes.json, or name@learning_rate=...")
    parser.add_argument("--rules", choices=("upward", "downward"), default="upward")
    parser.add_argument("--last-step", type=int, default=100)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    arms = []
    for spec in args.arm:
        rate, _, paths = spec.partition("=")
        name, _, rate = rate.rpartition("@")
        record_path, _, codes_path = paths.rpartition(":")
        record = json.loads(Path(record_path).read_text(encoding="utf-8"))
        codes = json.loads(Path(codes_path).read_text(encoding="utf-8"))
        arm = describe_arm(float(rate), record["logs"], codes, last_step=args.last_step,
                           warmup_steps=args.warmup_steps)
        steps = record.get("steps") or []
        if name:
            arm["name"] = name
        arm["run_error"] = record.get("error")
        arm["median_step_seconds"] = statistics.median(s["seconds"] for s in steps[1:]) if len(steps) > 1 else None
        arm["peak_reserved_bytes"] = max((s["peak_reserved"] or 0 for s in steps), default=None)
        arms.append(arm)
    result = select(arms) if args.rules == "upward" else select_downward(arms, last_step=args.last_step)
    result["table"] = table(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["table"])
    print("winner:", result["winner"] if not result["hard_stop"] else "none: HARD STOP, the full run does not start")
    return 0 if not result["hard_stop"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
