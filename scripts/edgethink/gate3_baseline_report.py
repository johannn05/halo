#!/usr/bin/env python3
"""Gate 3 baseline table: the BF16 teacher against one arm on the four frozen retention suites.

Reads what ``run_retention_eval.py`` wrote for each checkpoint (``summary.json``, ``reports.json``) and the raw
generation file of each (``completions.jsonl`` with the sampled token ids), and writes one JSON document plus a
Markdown table. Nothing here generates or grades: the scores are the ones the retention scorers produced.

Per category it adds what the scorers do not report:

* mean completion tokens and the truncation rate (completions that ran into ``max_new_tokens``);
* the 8-gram repetition rate on the sampled token ids (``compute_repetition_8gram_rate``), the quantity the
  warm-start gate compares against 0.40: the share of completions in which some 8-gram occurs twice. The mean
  share of repeated 8-gram positions per completion is reported beside it, and so is the degenerate-loop rate
  (``compute_degenerate_loop_rate``: an 8-gram at least 5 times or a 16-gram at least 3 times), added by the
  Gate 4 amendment of 2026-12-02 because the first rate is 100% for the BF16 teacher on ``dev_math``;
* on ``dev_math``, the accuracy within a token budget, ``A(1024)`` and ``A(2048)``: the share of the items
  answered correctly in a completion of at most that many tokens (``evaluation.compute_budget_frontier``). It is
  read off completions generated under the usual limit, not measured on a model stopped at the budget;
* a Wilson 95% interval for each score and a paired bootstrap 95% interval for the difference arm - BF16, taken
  over the items both checkpoints answered. One sampling seed per checkpoint: the intervals describe item
  sampling, not seed-to-seed variation.

    python scripts/edgethink/gate3_baseline_report.py \\
        --bf16 artifacts/gate3_baselines/bf16 --arm artifacts/gate3_baselines/w3_ptq_g128 \\
        --arm-label w3_ptq_g128 --out logs/gate3_baselines_<stamp>.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation import compute_budget_frontier  # noqa: E402
from evaluation.parsing import compute_degenerate_loop_rate, compute_repetition_8gram_rate  # noqa: E402

CATEGORIES = ("dev_math", "ifeval", "mmlu_pro_non_math", "bfcl_tool_use")
HEADLINE = {
    "dev_math": "accuracy",
    "ifeval": "ifeval_overall",
    "mmlu_pro_non_math": "accuracy",
    "bfcl_tool_use": "accuracy",
}
SUBSCORES = {
    "dev_math": ("valid_format_rate", "tokens_per_correct"),
    "ifeval": ("ifeval_thinking_on", "ifeval_thinking_off", "ifeval_instruction_accuracy"),
    "mmlu_pro_non_math": ("valid_format_rate",),
    "bfcl_tool_use": ("call_accuracy", "irrelevance_accuracy", "structural_format_rate"),
}
TOKEN_BUDGETS = (1024, 2048)  # A(1024) and A(2048) on dev_math
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261202


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        raise ValueError("a Wilson interval needs at least one item")
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def paired_difference(
    baseline: Sequence[bool], arm: Sequence[bool], draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED
) -> dict[str, Any]:
    """Difference of two accuracies on the same items, with a percentile bootstrap over items."""
    if len(baseline) != len(arm) or not baseline:
        raise ValueError("a paired difference needs the same, non-empty items for both checkpoints")
    n = len(baseline)
    deltas = [int(a) - int(b) for a, b in zip(arm, baseline)]
    rng = random.Random(seed)
    means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return {
        "difference": sum(deltas) / n,
        "ci95": [means[int(0.025 * draws)], means[min(draws - 1, int(0.975 * draws))]],
        "arm_only_correct": sum(d == 1 for d in deltas),
        "baseline_only_correct": sum(d == -1 for d in deltas),
        "n": n,
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
    }


def load_generation(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Raw generation records by category, in file order; ids are ``<category>::<item id>``."""
    by_category: dict[str, list[dict[str, Any]]] = {category: [] for category in CATEGORIES}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            category = record["id"].split("::", 1)[0]
            if category not in by_category:
                raise ValueError(f"{path}: {record['id']!r} belongs to none of the four suites")
            by_category[category].append(record)
    return by_category


def generation_statistics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("no completions for this category")
    missing = [r["id"] for r in records if not r.get("token_ids")]
    if missing:
        raise ValueError(f"{len(missing)} completions carry no sampled token ids, e.g. {missing[0]!r}")
    if any(len(r["token_ids"]) != r["num_tokens"] for r in records):
        raise ValueError("a completion's token ids disagree with its reported number of tokens")
    tokens = [int(r["num_tokens"]) for r in records]
    repetition = compute_repetition_8gram_rate([r["token_ids"] for r in records])
    degenerate = compute_degenerate_loop_rate([r["token_ids"] for r in records])
    ordered = sorted(tokens)
    return {
        "n": len(records),
        "mean_completion_tokens": sum(tokens) / len(tokens),
        "median_completion_tokens": ordered[len(ordered) // 2],
        "max_completion_tokens": ordered[-1],
        "total_completion_tokens": sum(tokens),
        "truncation_rate": sum(bool(r["truncated"]) for r in records) / len(records),
        "num_truncated": sum(bool(r["truncated"]) for r in records),
        "prompt_token_mismatches": sum(r.get("prompt_tokens_match") is False for r in records),
        **repetition,
        **degenerate,
    }


def item_correct(reports: Mapping[str, Any], category: str) -> dict[str, bool]:
    rows = reports[category]["items"]
    correct = {str(row["id"]): bool(row["correct"]) for row in rows}
    if len(correct) != len(rows):
        raise ValueError(f"{category}: item ids are not unique")
    return correct


def accuracy_within_budgets(
    rows: Sequence[Mapping[str, Any]], budgets: Sequence[int] = TOKEN_BUDGETS
) -> dict[str, float]:
    """``A(B)`` per budget from scored items: the share that is correct in at most ``B`` completion tokens."""
    frontier = compute_budget_frontier(
        [[bool(row["correct"])] for row in rows], [[int(row["num_tokens"])] for row in rows], budgets=budgets
    )
    return {str(entry["budget_tokens"]): entry["within_budget_correct_rate"] for entry in frontier["frontier"]}


def checkpoint_block(directory: Path, generation: Path) -> dict[str, Any]:
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    reports = json.loads((directory / "reports.json").read_text(encoding="utf-8"))
    if summary["is_mock_backend"]:
        raise ValueError(f"{directory}: these scores come from the mock backend and describe no model")
    raw = load_generation(generation)
    categories = {}
    for category in CATEGORIES:
        report = summary["reports"][category]
        correct = item_correct(reports, category)
        stats = generation_statistics(raw[category])
        if stats["n"] != report["n"] or len(correct) != report["n"]:
            raise ValueError(f"{directory}: {category} has {report['n']} scored items but {stats['n']} completions")
        score = report[HEADLINE[category]]
        if abs(score - sum(correct.values()) / len(correct)) > 1e-9:
            raise ValueError(f"{directory}: {category} headline score disagrees with its per-item rows")
        categories[category] = {
            "metric": HEADLINE[category],
            "score": score,
            "ci95_wilson": wilson_interval(sum(correct.values()), len(correct)),
            "n": report["n"],
            **{name: report[name] for name in SUBSCORES[category]},
            "thinking_mode_compliance": report.get("thinking_mode_compliance"),
            "generation": stats,
        }
        if category == "dev_math":
            rows = reports[category]["items"]
            lengths = {record["id"].split("::", 1)[1]: int(record["num_tokens"]) for record in raw[category]}
            if {str(row["id"]): int(row["num_tokens"]) for row in rows} != lengths:
                raise ValueError(f"{directory}: dev_math token counts differ between the scores and the completions")
            categories[category]["accuracy_within_tokens"] = accuracy_within_budgets(rows)
        if category == "ifeval":
            categories[category]["n_thinking_on"] = report["n_thinking_on"]
            categories[category]["n_thinking_off"] = report["n_thinking_off"]
        if category == "bfcl_tool_use":
            categories[category]["n_call_items"] = report["n_call_items"]
            categories[category]["n_irrelevance_items"] = report["n_irrelevance_items"]
    return {
        "label": summary["label"],
        "backend": summary["backend"],
        "math_grader_backend": summary["math_grader_backend"],
        "settings": summary["settings"],
        "categories": categories,
        "_correct": {category: item_correct(reports, category) for category in CATEGORIES},
        "_retention": summary.get("retention"),
    }


def build_report(
    bf16_dir: Path, bf16_generation: Path, arm_dir: Path, arm_generation: Path, arm_label: Optional[str] = None
) -> dict[str, Any]:
    bf16 = checkpoint_block(bf16_dir, bf16_generation)
    arm = checkpoint_block(arm_dir, arm_generation)
    if arm_label is not None and arm["label"] != arm_label:
        raise ValueError(f"{arm_dir} holds the run labelled {arm['label']!r}, not {arm_label!r}")
    if bf16["settings"] != arm["settings"]:
        raise ValueError("the two checkpoints were generated with different settings")
    comparison = {}
    for category in CATEGORIES:
        base, other = bf16["_correct"][category], arm["_correct"][category]
        if list(base) != list(other):
            raise ValueError(f"{category}: the two checkpoints did not answer the same items in the same order")
        paired = paired_difference(list(base.values()), list(other.values()))
        base_score = bf16["categories"][category]["score"]
        comparison[category] = {
            **paired,
            "relative_retention": None if base_score == 0 else arm["categories"][category]["score"] / base_score,
        }
    retention = arm.pop("_retention")
    bf16.pop("_retention")
    bf16.pop("_correct")
    arm.pop("_correct")
    return {
        "suites": "frozen 4-category retention suites (dev_math 150, IFEval 160, MMLU-Pro non-math 240, BFCL 160)",
        "sealed_benchmarks_touched": False,
        "seeds_per_checkpoint": 1,
        "baseline": bf16,
        "arm": arm,
        "arm_minus_baseline": comparison,
        "retention_gate": retention,
    }


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}"


def markdown_table(report: Mapping[str, Any]) -> str:
    base, arm = report["baseline"], report["arm"]
    lines = [
        f"| Suite (n) | Metric | {base['label']} | {arm['label']} | arm - BF16 (95% CI) | Relative |",
        "|---|---|---:|---:|---:|---:|",
    ]
    rows = [
        ("dev_math", "accuracy", "score", True),
        ("dev_math", "valid format", "valid_format_rate", False),
        *(
            ("dev_math", f"A({budget}): correct within {budget:,} tokens", ("accuracy_within_tokens", str(budget)), 0)
            for budget in TOKEN_BUDGETS
        ),
        ("ifeval", "prompt-level overall", "score", True),
        ("ifeval", "thinking on (80)", "ifeval_thinking_on", False),
        ("ifeval", "thinking off (80)", "ifeval_thinking_off", False),
        ("mmlu_pro_non_math", "accuracy", "score", True),
        ("bfcl_tool_use", "overall", "score", True),
        ("bfcl_tool_use", "call items (120)", "call_accuracy", False),
        ("bfcl_tool_use", "irrelevance items (40)", "irrelevance_accuracy", False),
    ]
    for category, name, key, headline in rows:
        b, a = base["categories"][category], arm["categories"][category]
        suite = f"{category} ({b['n']})" if headline else ""
        for part in () if isinstance(key, str) else key[:-1]:
            b, a = b[part], a[part]
        key = key if isinstance(key, str) else key[-1]
        if headline:
            diff = report["arm_minus_baseline"][category]
            delta = f"{100 * diff['difference']:+.1f} ({100 * diff['ci95'][0]:+.1f}, {100 * diff['ci95'][1]:+.1f})"
            relative = "n/a" if diff["relative_retention"] is None else f"{diff['relative_retention']:.3f}"
        else:
            delta, relative = f"{100 * (a[key] - b[key]):+.1f}", ""
        lines.append(f"| {suite} | {name} | {_pct(b[key])} | {_pct(a[key])} | {delta} | {relative} |")
    lines += [
        "",
        f"| Suite | Mean completion tokens ({base['label']} / {arm['label']}) | Truncated at the token limit "
        "| 8-gram repetition rate | Mean repeated 8-gram ratio | Degenerate-loop rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for category in CATEGORIES:
        b, a = base["categories"][category]["generation"], arm["categories"][category]["generation"]
        lines.append(
            f"| {category} | {b['mean_completion_tokens']:.0f} / {a['mean_completion_tokens']:.0f} "
            f"| {_pct(b['truncation_rate'])}% / {_pct(a['truncation_rate'])}% "
            f"| {_pct(b['repetition_8gram_rate'])}% / {_pct(a['repetition_8gram_rate'])}% "
            f"| {b['mean_repeated_ngram_ratio']:.3f} / {a['mean_repeated_ngram_ratio']:.3f} "
            f"| {_pct(b['degenerate_loop_rate'])}% / {_pct(a['degenerate_loop_rate'])}% |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bf16", type=Path, required=True, help="run_retention_eval output of the BF16 teacher")
    parser.add_argument("--arm", type=Path, required=True, help="run_retention_eval output of the arm")
    parser.add_argument("--bf16-completions", type=Path, default=None, help="default: <bf16>/completions.jsonl")
    parser.add_argument("--arm-completions", type=Path, default=None, help="default: <arm>/completions.jsonl")
    parser.add_argument("--arm-label", default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build_report(
        args.bf16,
        args.bf16_completions or args.bf16 / "completions.jsonl",
        args.arm,
        args.arm_completions or args.arm / "completions.jsonl",
        arm_label=args.arm_label,
    )
    table = markdown_table(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({**report, "markdown": table}, indent=2) + "\n", encoding="utf-8")
    print(table)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
