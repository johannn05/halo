"""What a checkpoint's dev_math completions without ``\\boxed{}`` end on, read from a scored run.

    python scripts/edgethink/unboxed_answer_audit.py --run artifacts/gate3_baselines/<label> \
        --out artifacts/gate3_baselines/<label>/unboxed_audit.json

Every scored dev_math item is ``boxed`` (the scorer read a boxed answer), ``truncated`` (the completion ran into
the token limit) or ``unboxed`` (it ended by itself without one). For the unboxed ones a relaxed reader takes what
the last two lines of the answer state (the line, its formulas, what follows the last "is" and the last "=") and
grades it with the same answer comparison as the scorer. A seeded sample carries the end of each completion for a
person to read.

Informational only. The scorer, which requires ``\\boxed{}``, is not changed and no score of record comes from
here: the relaxed count says how many answers were lost to the format, with a reader loose enough to accept an
intermediate value that happens to equal the gold answer. The report also gives how long the correct and the
incorrect completions are, by the scorer's verdict and by the relaxed one.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import mmlu_failure_diagnostic as failure_diagnostic  # noqa: E402
from evaluation import require_locked_math_grader  # noqa: E402
from evaluation.parsing import answers_match, parse_gemma4_thinking  # noqa: E402

CATEGORY = "dev_math"
OUTCOMES = ("boxed", "unboxed", "truncated")
CLOSING_LINES = 2  # non-empty lines at the end of the answer that the relaxed reader takes candidates from
SAMPLE_SIZE = 15
SAMPLE_SEED = 20261203
EXCERPT_CHARACTERS = 500
DEFAULT_SUITE = REPO_ROOT / "artifacts" / "retention_suites" / f"{CATEGORY}.jsonl"

_MATH_SPAN = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$", re.DOTALL)
_TEXT_COMMAND = re.compile(r"\\(?:text|textbf|mathrm)\s*\{[^{}]*\}")
_AFTER_IS = re.compile(r".*\b(?:is|are|equals)\b[:\s]+(.+)", re.DOTALL)
_EMPHASIS = re.compile(r"\*\*|__")


def outcome(item: Mapping[str, Any], completion: Mapping[str, Any]) -> str:
    """``boxed``, ``truncated`` or ``unboxed`` for one scored item."""
    if item["valid_format"]:
        return "boxed"
    return "truncated" if completion["truncated"] else "unboxed"


def _tidy(candidate: str) -> str:
    candidate = _TEXT_COMMAND.sub("", _EMPHASIS.sub("", candidate)).strip().strip("$").strip()
    return candidate.rstrip(".,;:").strip()


def relaxed_candidates(text: str) -> list[str]:
    """What the end of a completion states, loosest reading first to last; empty when it has no answer part."""
    answer = parse_gemma4_thinking(text).answer_text
    if not answer:
        return []
    candidates: list[str] = []
    for line in [line for line in answer.splitlines() if line.strip()][-CLOSING_LINES:]:
        spans = [first or second for first, second in _MATH_SPAN.findall(line)]
        after_is = _AFTER_IS.match(line)
        for piece in (line, *spans, *([after_is.group(1)] if after_is else [])):
            candidates.append(_tidy(piece))
            if "=" in piece:
                candidates.append(_tidy(piece.rsplit("=", 1)[1]))
    return list(dict.fromkeys(candidate for candidate in candidates if candidate))


def relaxed_match(text: str, gold: str) -> Optional[str]:
    """The first relaxed candidate equal to ``gold``, or ``None``."""
    return next((candidate for candidate in relaxed_candidates(text) if answers_match(candidate, gold)), None)


def lengths_by_correctness(
    items: Mapping[str, Mapping[str, Any]], completions: Mapping[str, Mapping[str, Any]], relaxed: Sequence[str]
) -> dict[str, Any]:
    """Length statistics of the correct and the incorrect completions, by the scorer and by the relaxed reading.

    ``relaxed`` are the ids of the unboxed completions the relaxed reader accepts beside the scorer's.
    """
    strict = {item_id for item_id, item in items.items() if item["correct"]}
    table = {}
    for name, correct in (("strict", strict), ("relaxed", strict | set(relaxed))):
        table[name] = {
            verdict: failure_diagnostic.length_statistics(
                [completions[item_id] for item_id in sorted(items) if (item_id in correct) is passed]
            )
            for verdict, passed in (("correct", True), ("incorrect", False))
        }
    return table


def audit(
    run: Path, gold: Mapping[str, str], *, sample_size: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED,
    completions_file: Optional[Path] = None,
) -> dict[str, Any]:
    """Counts of the three outcomes, the relaxed reading of every unboxed completion, a seeded sample, and
    :func:`lengths_by_correctness`."""
    items, completions = failure_diagnostic.load_run(run, CATEGORY, completions_file)
    counts = Counter(outcome(items[item_id], completions[item_id]) for item_id in items)
    unboxed = []
    for item_id in sorted(items):
        completion = completions[item_id]
        if outcome(items[item_id], completion) != "unboxed":
            continue
        matched = relaxed_match(str(completion["text"]), gold[item_id])
        unboxed.append(
            {
                "id": item_id,
                "gold": gold[item_id],
                "num_tokens": int(completion["num_tokens"]),
                "thought_closed": parse_gemma4_thinking(str(completion["text"])).has_thought_end,
                "relaxed_answer": matched,
                "relaxed_correct": matched is not None,
            }
        )
    sampled = random.Random(seed).sample(unboxed, min(sample_size, len(unboxed)))
    sample = [
        {**entry, "completion_end": str(completions[entry["id"]]["text"])[-EXCERPT_CHARACTERS:]} for entry in sampled
    ]
    correct = sum(bool(item["correct"]) for item in items.values())
    relaxed = sum(entry["relaxed_correct"] for entry in unboxed)
    return {
        "run": str(run),
        "category": CATEGORY,
        "n_items": len(items),
        "outcomes": {name: counts.get(name, 0) for name in OUTCOMES},
        "correct_with_the_frozen_scorer": correct,
        "accuracy_with_the_frozen_scorer": correct / len(items),
        "unboxed_with_the_gold_answer_at_the_end": relaxed,
        "relaxed_correct": correct + relaxed,
        "relaxed_accuracy_informational": (correct + relaxed) / len(items),
        "closing_lines_read": CLOSING_LINES,
        "sample_seed": seed,
        "sample": {"n": len(sample), "relaxed_correct": sum(e["relaxed_correct"] for e in sample), "items": sample},
        "lengths_by_correctness": lengths_by_correctness(
            items, completions, [entry["id"] for entry in unboxed if entry["relaxed_correct"]]
        ),
        "unboxed": unboxed,
    }


def lengths_row(label: str, report: Mapping[str, Any]) -> str:
    """One table row: mean and median tokens of the correct and the incorrect completions, strict then relaxed."""
    cells = []
    for name in ("strict", "relaxed"):
        for verdict in ("correct", "incorrect"):
            entry = report["lengths_by_correctness"][name][verdict]
            lengths = f"{entry['mean_tokens']:,.0f} / {entry['median_tokens']:,.0f}" if entry["n"] else "none"
            cells.append(f"{entry['n']}: {lengths}")
    return f"| {label} | " + " | ".join(cells) + " |"


def markdown(report: Mapping[str, Any]) -> str:
    lines = ["| Item | Gold | Tokens | Relaxed reader |", "|---|---|---:|---|"]
    for entry in report["sample"]["items"]:
        verdict = f"`{entry['relaxed_answer']}`" if entry["relaxed_correct"] else "no match"
        lines.append(f"| {entry['id']} | `{entry['gold']}` | {entry['num_tokens']:,} | {verdict} |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="a scored run with reports.json and completions.jsonl")
    parser.add_argument("--completions", type=Path, default=None, help="default: completions.jsonl of the run")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE, help="the suite, for the gold answers")
    parser.add_argument("--sample", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    require_locked_math_grader()
    gold = {}
    for line in args.suite.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            gold[str(item["id"])] = str(item["answer"])
    report = audit(args.run, gold, sample_size=args.sample, seed=args.seed, completions_file=args.completions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{report['run']}: {report['outcomes']} of {report['n_items']} dev_math items")
    print(
        f"frozen scorer: {report['correct_with_the_frozen_scorer']} correct; unboxed completions ending on the gold "
        f"answer: {report['unboxed_with_the_gold_answer_at_the_end']} of {report['outcomes']['unboxed']}; "
        f"relaxed, informational: {report['relaxed_correct']} of {report['n_items']}"
    )
    print(f"sample of {report['sample']['n']} (seed {report['sample_seed']}):")
    print(markdown(report))
    print("| Run, n: mean / median tokens | Strict correct | Strict incorrect | Relaxed correct | Relaxed incorrect |")
    print(lengths_row(str(args.run), report))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
