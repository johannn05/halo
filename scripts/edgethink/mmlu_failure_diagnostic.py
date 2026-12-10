"""Why a checkpoint misses MMLU-Pro items: every failed completion sorted into one of four error modes.

    python scripts/edgethink/mmlu_failure_diagnostic.py --run artifacts/gate4/<label> \
        --bf16 artifacts/gate3_baselines/bf16 --out artifacts/gate4/<label>/mmlu_failures.json

Reads a scored run (``reports.json`` and the raw ``completions.jsonl`` of ``run_retention_eval.py``) and the scored
BF16 run. Nothing is generated or graded again. A failed item gets the first mode that applies:

``truncated``           the completion ran into the token limit;
``format``              it ended by itself, but the scorer read no option letter in the required format;
``rambling_reasoning``  a wrong letter after a completion that is long or repetitive: more tokens, or a larger
                        share of repeated 8-grams, than 90% of the BF16 teacher's completions on the suite;
``concise_miss``        a wrong letter after a completion of ordinary length and repetition.

Beside the mode, each item says whether the BF16 teacher answered it correctly: a miss the teacher shares is not
a loss of the student. The modes are rules on length, format and repetition. They do not read the reasoning, so
the sample of ``--sample`` items (seeded) carries the end of each completion for a person to read.

``--lengths-for engineering chemistry physics`` adds how long the passed and the failed completions of those
subjects are, for the run and for the teacher on the same items, and the same lengths in the four cells of the
paired outcome (both passed, only the teacher, only the run, both failed).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.parsing import detect_ngram_repetition  # noqa: E402

CATEGORY = "mmlu_pro_non_math"
MODES = ("truncated", "format", "rambling_reasoning", "concise_miss")
PAIRED_CELLS = {  # cell -> (the teacher passed, the run passed)
    "both_pass": (True, True),
    "bf16_only_pass": (True, False),
    "run_only_pass": (False, True),
    "both_fail": (False, False),
}
TEACHER_QUANTILE = 0.9  # of the BF16 teacher's completions on the suite: longer or more repetitive is rambling
SAMPLE_SIZE = 20
SAMPLE_SEED = 20261203
EXCERPT_CHARACTERS = 400
DEFAULT_SUITE = REPO_ROOT / "artifacts" / "retention_suites" / f"{CATEGORY}.jsonl"


def load_run(
    directory: Path, category: str = CATEGORY, completions_file: Optional[Path] = None
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """``(scored items, raw completions)`` of one suite, both keyed by item id.

    The completions are ``completions.jsonl`` beside the reports unless ``completions_file`` names them.
    """
    reports = json.loads((directory / "reports.json").read_text(encoding="utf-8"))
    items = {str(row["id"]): row for row in reports[category]["items"]}
    completions = {}
    with open(completions_file or directory / "completions.jsonl", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                suite, _, item_id = record["id"].partition("::")
                if suite == category:
                    completions[item_id] = record
    if set(items) != set(completions):
        raise ValueError(f"{directory}: the scored {category} items are not the completions' items")
    return items, completions


def upper_quantile(values: Sequence[float], quantile: float = TEACHER_QUANTILE) -> float:
    """The value a ``quantile`` share of ``values`` does not exceed."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(quantile * len(ordered)))]


def repeated_share(completion: Mapping[str, Any]) -> float:
    """The share of a completion's 8-gram positions that repeat an earlier 8-gram, on its sampled token ids."""
    return detect_ngram_repetition(completion.get("token_ids") or []).repeated_ngram_ratio


def failure_mode(item: Mapping[str, Any], completion: Mapping[str, Any], limits: Mapping[str, float]) -> str:
    """The error mode of one failed item. ``limits`` holds the teacher's ``tokens`` and ``repeated_share``."""
    if item["correct"]:
        raise ValueError(f"{item['id']} is not a failure")
    if completion["truncated"]:
        return "truncated"
    if not item["valid_format"] or item.get("predicted") is None:
        return "format"
    long = int(completion["num_tokens"]) > limits["tokens"]
    if long or repeated_share(completion) > limits["repeated_share"]:
        return "rambling_reasoning"
    return "concise_miss"


def length_statistics(completions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How long a group of completions is, how often it hit the token limit and how much of it repeats."""
    if not completions:
        return {"n": 0}
    tokens = [int(completion["num_tokens"]) for completion in completions]
    return {
        "n": len(tokens),
        "mean_tokens": sum(tokens) / len(tokens),
        "median_tokens": statistics.median(tokens),
        "p90_tokens": upper_quantile(tokens, 0.9),
        "truncation_rate": sum(bool(completion["truncated"]) for completion in completions) / len(tokens),
        "mean_repeated_share": sum(repeated_share(completion) for completion in completions) / len(tokens),
    }


def lengths_by_outcome(
    items: Mapping[str, Mapping[str, Any]],
    completions: Mapping[str, Mapping[str, Any]],
    subjects: Sequence[str],
    *,
    outcomes: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Length statistics of the passed and of the failed completions, per subject and over ``subjects`` together.

    ``outcomes`` are the scored items whose ``correct`` splits the completions; they default to ``items``. Passing
    another run's items there reads this run's completions on the items that other run passed and failed.
    Raises ``ValueError`` on a subject without items.
    """
    split = items if outcomes is None else outcomes
    table = {}
    for name, members in [("all", tuple(subjects)), *((subject, (subject,)) for subject in subjects)]:
        chosen = [item_id for item_id in sorted(items) if items[item_id].get("subject") in members]
        if not chosen:
            raise ValueError(f"no scored item of {name}")
        table[name] = {
            outcome: length_statistics(
                [completions[item_id] for item_id in chosen if bool(split[item_id]["correct"]) is passed]
            )
            for outcome, passed in (("passed", True), ("failed", False))
        }
    return table


def paired_lengths(
    items: Mapping[str, Mapping[str, Any]],
    completions: Mapping[str, Mapping[str, Any]],
    teacher_items: Mapping[str, Mapping[str, Any]],
    teacher_completions: Mapping[str, Mapping[str, Any]],
    subjects: Sequence[str],
) -> dict[str, Any]:
    """Length statistics of both checkpoints' completions inside each cell of :data:`PAIRED_CELLS`.

    Over ``subjects`` together and per subject; every item of those subjects is in exactly one cell.
    """
    table = {}
    for name, members in [("all", tuple(subjects)), *((subject, (subject,)) for subject in subjects)]:
        chosen = [item_id for item_id in sorted(items) if items[item_id].get("subject") in members]
        table[name] = {}
        for cell, outcome in PAIRED_CELLS.items():
            inside = [
                item_id for item_id in chosen
                if (bool(teacher_items[item_id]["correct"]), bool(items[item_id]["correct"])) == outcome
            ]  # fmt: skip
            table[name][cell] = {
                "n": len(inside),
                "bf16": length_statistics([teacher_completions[item_id] for item_id in inside]),
                "run": length_statistics([completions[item_id] for item_id in inside]),
            }
    return table


def subject_lengths(run: Path, bf16: Path, subjects: Sequence[str]) -> dict[str, Any]:
    """``lengths_by_outcome`` of the run, of the teacher, of the teacher split by what the run passed, and
    :func:`paired_lengths` of the two."""
    items, completions = load_run(run)
    teacher_items, teacher_completions = load_run(bf16)
    if set(items) != set(teacher_items):
        raise ValueError("the run and the BF16 run did not score the same items")
    return {
        "subjects": list(subjects),
        "run": lengths_by_outcome(items, completions, subjects),
        "bf16": lengths_by_outcome(teacher_items, teacher_completions, subjects),
        "bf16_on_the_runs_outcomes": lengths_by_outcome(teacher_items, teacher_completions, subjects, outcomes=items),
        "paired": paired_lengths(items, completions, teacher_items, teacher_completions, subjects),
    }


def paired_markdown(lengths: Mapping[str, Any], subject: str = "all") -> str:
    """One row per cell and checkpoint, for one subject or for all of them together."""
    lines = [
        "| Cell | n | Completions of | Mean tokens | Median | p90 | Truncated |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for cell, entry in lengths["paired"][subject].items():
        for key, label in (("bf16", "BF16"), ("run", "the run")):
            row = entry[key]
            if not row["n"]:
                lines.append(f"| {cell} | 0 | {label} | | | | |")
                continue
            lines.append(
                f"| {cell} | {entry['n']} | {label} | {row['mean_tokens']:,.0f} | {row['median_tokens']:,.0f} "
                f"| {row['p90_tokens']:,} | {100 * row['truncation_rate']:.1f}% |"
            )
    return "\n".join(lines)


def lengths_markdown(lengths: Mapping[str, Any]) -> str:
    lines = [
        "| Subject | Completions of | Outcome | n | Mean tokens | Median | p90 | Truncated | Repeated 8-grams |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    blocks = (
        ("run", "the run", "its own"), ("bf16", "BF16", "its own"),
        ("bf16_on_the_runs_outcomes", "BF16", "the run's"),
    )  # fmt: skip
    for subject in ("all", *lengths["subjects"]):
        for key, label, whose in blocks:
            for outcome in ("passed", "failed"):
                row = lengths[key][subject][outcome]
                head = f"| {subject} | {label} | {outcome} ({whose}) | {row['n']} |"
                if not row["n"]:
                    lines.append(head + " | | | | |")
                    continue
                lines.append(
                    f"{head} {row['mean_tokens']:,.0f} | {row['median_tokens']:,.0f} | {row['p90_tokens']:,} "
                    f"| {100 * row['truncation_rate']:.1f}% | {100 * row['mean_repeated_share']:.1f}% |"
                )
    return "\n".join(lines)


def diagnose(
    run: Path, bf16: Path, *, sample_size: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED,
    gold: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Every failed item of ``run`` with its mode, the counts, and a seeded sample with the completions' ends."""
    items, completions = load_run(run)
    teacher_items, teacher_completions = load_run(bf16)
    if set(items) != set(teacher_items):
        raise ValueError("the run and the BF16 run did not score the same items")
    limits = {
        "tokens": upper_quantile([int(record["num_tokens"]) for record in teacher_completions.values()]),
        "repeated_share": upper_quantile([repeated_share(record) for record in teacher_completions.values()]),
    }
    failures = []
    for item_id in sorted(items):
        item, completion = items[item_id], completions[item_id]
        if item["correct"]:
            continue
        failures.append(
            {
                "id": item_id,
                "subject": item.get("subject"),
                "mode": failure_mode(item, completion, limits),
                "predicted": item.get("predicted"),
                "gold": (gold or {}).get(item_id),
                "num_tokens": int(completion["num_tokens"]),
                "repeated_share": round(repeated_share(completion), 4),
                "bf16_correct": bool(teacher_items[item_id]["correct"]),
                "bf16_num_tokens": int(teacher_completions[item_id]["num_tokens"]),
            }
        )
    sampled = random.Random(seed).sample(failures, min(sample_size, len(failures)))
    sample = [
        {**entry, "completion_end": str(completions[entry["id"]]["text"])[-EXCERPT_CHARACTERS:]}
        for entry in sampled
    ]

    def counts(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        by_mode = Counter(entry["mode"] for entry in entries)
        return {
            "n": len(entries),
            "by_mode": {mode: by_mode.get(mode, 0) for mode in MODES},
            "bf16_also_wrong": sum(not entry["bf16_correct"] for entry in entries),
            "by_mode_where_bf16_was_correct": {
                mode: sum(entry["mode"] == mode and entry["bf16_correct"] for entry in entries) for mode in MODES
            },
        }

    return {
        "run": str(run),
        "bf16": str(bf16),
        "category": CATEGORY,
        "n_items": len(items),
        "accuracy": sum(bool(item["correct"]) for item in items.values()) / len(items),
        "bf16_accuracy": sum(bool(item["correct"]) for item in teacher_items.values()) / len(teacher_items),
        "rambling_above": limits,
        "rambling_quantile_of_bf16": TEACHER_QUANTILE,
        "all_failures": counts(failures),
        "sample_seed": seed,
        "sample": counts(sample) | {"items": sample},
        "failures": failures,
    }


def markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "| Item | Subject | Mode | Answered | Gold | Tokens | Teacher correct |",
        "|---|---|---|---|---|---:|---|",
    ]
    for entry in report["sample"]["items"]:
        lines.append(
            f"| {entry['id']} | {entry['subject']} | {entry['mode']} | {entry['predicted'] or '-'} "
            f"| {entry['gold'] or '-'} | {entry['num_tokens']:,} | {'yes' if entry['bf16_correct'] else 'no'} |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="the scored run to diagnose")
    parser.add_argument("--bf16", type=Path, required=True, help="the scored BF16 run")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE, help="the suite, for the gold letters")
    parser.add_argument("--sample", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument("--lengths-for", nargs="*", default=[], metavar="SUBJECT", help="passed against failed")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    gold = {}
    if args.suite.is_file():
        for line in args.suite.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                gold[str(item["id"])] = str(item["answer"])
    report = diagnose(args.run, args.bf16, sample_size=args.sample, seed=args.seed, gold=gold)
    if args.lengths_for:
        report["lengths_by_outcome"] = subject_lengths(args.run, args.bf16, args.lengths_for)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    everything, sample = report["all_failures"], report["sample"]
    print(f"{report['run']}: {everything['n']} of {report['n_items']} items failed; modes {everything['by_mode']}")
    print(f"the teacher also misses {everything['bf16_also_wrong']}; rambling means above {report['rambling_above']}")
    print(f"sample of {sample['n']} (seed {report['sample_seed']}): {sample['by_mode']}")
    print(markdown(report))
    if args.lengths_for:
        print(lengths_markdown(report["lengths_by_outcome"]))
        print(paired_markdown(report["lengths_by_outcome"]))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
