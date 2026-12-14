"""The prompted-conciseness baseline: ``dev_math`` put to a model with one more sentence in the prompt.

    python scripts/edgethink/concise_baseline.py requests --out artifacts/generation/concise_bf16/requests.jsonl
    python scripts/edgethink/concise_baseline.py score \
        --completions artifacts/generation/concise_bf16/completions.jsonl \
        --plain artifacts/gate3_baselines/bf16 --label bf16_concise --out artifacts/gate3_baselines/bf16_concise

The question it answers: how much of a shorter, still correct solution does a single instruction buy, with no
training at all? Every request is the ``dev_math`` request of the retention suites with
``evaluation.prompting.CONCISE_MATH_INSTRUCTION`` as its closing line; the items, the thinking mode, the decoding
settings and the per-item seeds are the same, so the plain-prompt run of the same model is its paired control.

``score`` grades with the retention scorer of ``dev_math`` and adds the truncation rate, the repetition rates and
``A(1024)`` / ``A(2048)``. With ``--plain`` it adds the paired difference to that run. It reads ``dev_math`` only:
the sealed benchmarks are not touched.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import gate3_baseline_report as baseline_report  # noqa: E402
from evaluation import active_math_grader_backend, require_locked_math_grader  # noqa: E402
from evaluation.gemma4_tokenizer import load_gemma4_tokenizer  # noqa: E402
from evaluation.general_retention import score_dev_math  # noqa: E402
from evaluation.generation import GenerationRequest, GenerationSettings, StoredBackend, request_row  # noqa: E402
from evaluation.prompting import CONCISE_MATH_INSTRUCTION, math_messages  # noqa: E402

CATEGORY = "dev_math"
ID_PREFIX = f"{CATEGORY}::"
DEFAULT_SUITE = REPO_ROOT / "artifacts" / "retention_suites" / f"{CATEGORY}.jsonl"
THOUGHT_OPEN = "<|channel>thought\n"


def load_items(suite: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in suite.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_requests(items: Sequence[Mapping[str, Any]]) -> list[GenerationRequest]:
    return [
        GenerationRequest(id=item["id"], messages=math_messages(item["problem"], CONCISE_MATH_INSTRUCTION))
        for item in items
    ]


def dump_requests(
    items: Sequence[Mapping[str, Any]], settings: GenerationSettings, tokenizer: Any, path: Path
) -> int:
    """Write the requests as one generation file. Ids and seeds are those of the plain ``dev_math`` requests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for index, request in enumerate(build_requests(items)):
            row = request_row(tokenizer, request, settings, index, id_prefix=ID_PREFIX)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(items)


def score(
    items: Sequence[Mapping[str, Any]],
    completions: Path,
    *,
    label: str,
    plain: Optional[Path] = None,
    enforce_size: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(summary, report)`` of one run. ``plain`` is the scored plain-prompt run it is paired with."""
    requests = build_requests(items)
    settings = GenerationSettings()
    generated = StoredBackend(completions, id_prefix=ID_PREFIX).generate(requests, settings)
    scored = [{**item, "thinking": True} for item in items]
    report = score_dev_math(scored, generated, enforce_size=enforce_size)
    raw = baseline_report.load_generation(completions)[CATEGORY]
    correct = [bool(row["correct"]) for row in report["items"]]
    summary: dict[str, Any] = {
        "label": label,
        "category": CATEGORY,
        "instruction": CONCISE_MATH_INSTRUCTION,
        "math_grader_backend": active_math_grader_backend(),
        "settings": asdict(settings),
        "n": report["n"],
        "accuracy": report["accuracy"],
        "ci95_wilson": baseline_report.wilson_interval(sum(correct), len(correct)),
        "valid_format_rate": report["valid_format_rate"],
        "thinking_mode_compliance": report["thinking_mode_compliance"],
        "mean_tokens": report["mean_tokens"],
        "tokens_per_correct": report["tokens_per_correct"],
        "accuracy_within_tokens": baseline_report.accuracy_within_budgets(report["items"]),
        "generation": baseline_report.generation_statistics(raw),
        "thought_opened_twice_in_a_row": sum(
            str(record.get("text", "")).startswith(THOUGHT_OPEN + THOUGHT_OPEN) for record in raw
        ),
        "vs_plain_prompt": None,
    }
    if plain is not None:
        reports = json.loads((plain / "reports.json").read_text(encoding="utf-8"))
        rows = reports[CATEGORY]["items"]
        before = baseline_report.item_correct(reports, CATEGORY)
        if list(before) != [str(row["id"]) for row in report["items"]]:
            raise ValueError(f"{plain}: its dev_math items are not the ones scored here, in the same order")
        plain_tokens = sum(int(row["num_tokens"]) for row in rows) / len(rows)
        summary["vs_plain_prompt"] = {
            "plain_run": str(plain),
            "plain_accuracy": sum(before.values()) / len(before),
            "plain_mean_tokens": plain_tokens,
            "plain_accuracy_within_tokens": baseline_report.accuracy_within_budgets(rows),
            "mean_tokens_ratio": report["mean_tokens"] / plain_tokens,
            "accuracy": baseline_report.paired_difference(list(before.values()), correct),
        }
    return summary, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    requests = commands.add_parser("requests", help="write the generation file")
    requests.add_argument("--out", type=Path, required=True)
    scoring = commands.add_parser("score", help="grade completions generated from that file")
    scoring.add_argument("--completions", type=Path, required=True)
    scoring.add_argument("--plain", type=Path, default=None, help="the scored plain-prompt run of the same model")
    scoring.add_argument("--label", default="bf16_concise")
    scoring.add_argument("--out", type=Path, required=True)
    for command in (requests, scoring):
        command.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    args = parser.parse_args(argv)

    items = load_items(args.suite)
    if args.command == "requests":
        count = dump_requests(items, GenerationSettings(), load_gemma4_tokenizer(), args.out)
        print(f"wrote {count} requests to {args.out}")
        return 0
    require_locked_math_grader()
    summary, report = score(items, args.completions, label=args.label, plain=args.plain)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "reports.json").write_text(json.dumps({CATEGORY: report}, indent=2) + "\n", encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    within = summary["accuracy_within_tokens"]
    print(
        f"{args.label}: accuracy {summary['accuracy']:.3f}, A(1024) {within['1024']:.3f}, "
        f"A(2048) {within['2048']:.3f}, "
        f"mean tokens {summary['mean_tokens']:.0f}, tokens/correct {summary['tokens_per_correct']:.0f}, "
        f"truncated {summary['generation']['truncation_rate']:.3f}"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
