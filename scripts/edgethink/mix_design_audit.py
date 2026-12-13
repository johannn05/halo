"""A CPU audit of a training mix: its math solutions per problem, their lengths, and a dry run at other shares.

    python scripts/edgethink/mix_design_audit.py --out artifacts/training_mix/mix_design_audit_v4.json

Reads a mix directory (``mix.jsonl``, ``row_stats.jsonl``, ``mix_rows.jsonl``, ``heldout.jsonl``), the math pool it
was selected from and the generation requests behind that pool. The dry run draws, with a seed, at most one row per
prompt at the shares of :data:`PILOT_SHARES` and never a held-out row. It writes a report and no dataset.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import finalize_training_mix as training_mix  # noqa: E402
import launcher_common as common  # noqa: E402
import token_balanced_mix as mixer  # noqa: E402

MIX_DIR = REPO_ROOT / "artifacts" / "training_mix" / "mix_75_25_v4"
MATH_POOL = REPO_ROOT / "artifacts" / "training_sources" / "pools_v4" / "math.jsonl"
MATH_REQUESTS = (
    REPO_ROOT / "artifacts" / "generation" / "train_math" / "requests_all.jsonl",
    REPO_ROOT / "artifacts" / "generation" / "onpolicy_v4" / "requests.jsonl",
)
RECIPE = REPO_ROOT / "configs" / "edgethink" / "recipes" / "qad_w3_g64.yaml"  # Run C's: 4 rows, 2 micro-batches
PILOT_SHARES = {"math": 0.55, "general_qa": 0.22, "instruction_following": 0.13, "tool_calling": 0.10}
SAMPLE_SEED = 20261206
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
LENGTH_BUDGETS = (1024, 1536, 2048)  # a row is within a budget at or under it, as A(B) counts a completion
SHORT_MATH_TOKENS = 2048  # the alternative draws keep only math rows that supervise at most this many tokens
MATH = "math"
REFUSALS = ("over_max_length", "held_out", "repeated_copy", "repeated_prompt")
# name of a draw -> (math rows must be teacher-correct, the most supervised tokens a math row may have)
DRAWS: dict[str, tuple[bool, Optional[int]]] = {
    "primary": (False, None),
    "math_at_most_2048": (False, SHORT_MATH_TOKENS),
    "math_teacher_correct": (True, None),
    "math_teacher_correct_at_most_2048": (True, SHORT_MATH_TOKENS),
}

_COPY = re.compile(r"#\d+$")


def base_id(row_id: str) -> str:
    """The id a repeated copy (``<id>#<n>``) repeats; any other id is its own."""
    return _COPY.sub("", row_id)


def math_problem(row_id: str) -> str:
    """``train_math_v4/34723/s0`` gives ``train_math_v4/34723``: the pool and the problem, without the sample."""
    return base_id(row_id).rsplit("/", 1)[0]


def normalize_text(text: Any) -> str:
    """Lowercase with every run of whitespace collapsed to one space."""
    return " ".join(str(text).lower().split())


def prompt_key(row: Mapping[str, Any]) -> str:
    """What a row asks, whatever the answer: its tools and its messages before the last assistant turn, normalized.

    ``row`` holds parsed ``messages`` (without the thinking switch) and optionally ``tools``. Raises ``ValueError``
    on a row without an assistant turn.
    """
    messages = row["messages"]
    turns = [index for index, message in enumerate(messages) if message.get("role") == "assistant"]
    if not turns:
        raise ValueError(f"row {row.get('id')!r} has no assistant turn")
    asked = [
        [message.get("role"), normalize_text(message.get("content") or ""), message.get("tool_calls") or None]
        for message in messages[: turns[-1]]
    ]
    return normalize_text(json.dumps([row.get("tools") or None, asked], sort_keys=True))


def quantile(values: Sequence[float], share: float) -> float:
    """The value at position ``share * (n - 1)`` of the sorted values, interpolated linearly between neighbours.

    Raises ``ValueError`` on no values and on a share outside ``[0, 1]``.
    """
    if not values or not 0.0 <= share <= 1.0:
        raise ValueError(f"a quantile needs values and a share in [0, 1], got {len(values)} values and {share}")
    ordered = sorted(values)
    position = share * (len(ordered) - 1)
    below = math.floor(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (ordered[above] - ordered[below]) * (position - below)


def length_distribution(values: Sequence[int], budgets: Sequence[int] = LENGTH_BUDGETS) -> dict[str, Any]:
    """Count, extremes, the quantiles of :data:`QUANTILES`, the mean, and how many values are at most each budget."""
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "min": min(values),
        **{f"p{round(100 * share)}": quantile(values, share) for share in QUANTILES},
        "max": max(values),
        "mean": sum(values) / len(values),
        "total": sum(values),
        "at_most": {str(budget): sum(value <= budget for value in values) for budget in budgets},
    }


def solutions_per_problem(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """How many rows each math problem has, and how many prompts recur, from records of ``id`` and ``prompt``.

    A prompt recurs exactly when two rows hold the same text, and after normalization when :func:`normalize_text`
    makes them equal; both count groups of rows of different problems or of one.
    """
    problems: Counter[str] = Counter()
    samples: Counter[str] = Counter()
    exact: Counter[str] = Counter()
    normalized: Counter[str] = Counter()
    for record in records:
        row_id = base_id(record["id"])
        problems[math_problem(row_id)] += 1
        samples[row_id.rsplit("/", 1)[-1]] += 1
        exact[record["prompt"]] += 1
        normalized[normalize_text(record["prompt"])] += 1
    return {
        "rows": sum(problems.values()),
        "problems": len(problems),
        "problems_with_several_rows": sum(count > 1 for count in problems.values()),
        "most_rows_of_one_problem": max(problems.values(), default=0),
        "rows_by_sample_label": dict(sorted(samples.items())),
        "prompts_repeated_exactly": sum(count > 1 for count in exact.values()),
        "prompts_repeated_after_normalization": sum(count > 1 for count in normalized.values()),
    }


def held_out_keys(rows: Iterable[Mapping[str, Any]]) -> dict[str, set[str]]:
    """The base ids, prompt keys and math problems of the held-out rows (stored as Halo reads them)."""
    keys: dict[str, set[str]] = {"ids": set(), "prompts": set(), "problems": set()}
    for row in rows:
        keys["ids"].add(base_id(row["id"]))
        keys["prompts"].add(prompt_key(training_mix.from_halo_row(row)))
        if row["category"] == MATH:
            keys["problems"].add(math_problem(row["id"]))
    return keys


def eligible_rows(
    records: Sequence[Mapping[str, Any]], held_out: Mapping[str, set[str]], *, max_length: int
) -> tuple[dict[str, list[Mapping[str, Any]]], dict[str, dict[str, int]]]:
    """The rows a duplicate-free draw may take, per category, and how many it may not take for each reason.

    ``records`` hold ``id``, ``category``, ``prompt_key``, ``rendered_tokens`` and ``supervised_tokens``. They are
    read in id order, so a row comes before its copies. A row is refused, in this order, when it renders to more
    than ``max_length`` tokens (the trainer drops it), when its id, prompt or math problem is held out, when its
    base id was already taken (a repeated copy), and when its prompt or math problem was (a repeated prompt).
    """
    eligible: dict[str, list[Mapping[str, Any]]] = {category: [] for category in mixer.CATEGORIES}
    refused = {category: dict.fromkeys(REFUSALS, 0) for category in mixer.CATEGORIES}
    taken_ids: set[str] = set()
    taken_prompts: set[str] = set()
    for record in sorted(records, key=lambda record: record["id"]):
        category, own = record["category"], base_id(record["id"])
        asked = {record["prompt_key"]} | ({f"problem:{math_problem(own)}"} if category == MATH else set())
        held = own in held_out["ids"] or record["prompt_key"] in held_out["prompts"]
        held = held or (category == MATH and math_problem(own) in held_out["problems"])
        if record["rendered_tokens"] > max_length:
            refused[category]["over_max_length"] += 1
        elif held:
            refused[category]["held_out"] += 1
        elif own in taken_ids:
            refused[category]["repeated_copy"] += 1
        elif asked & taken_prompts:
            refused[category]["repeated_prompt"] += 1
        else:
            taken_ids.add(own)
            taken_prompts |= asked
            eligible[category].append(record)
    return eligible, refused


def take_to_target(rows: Sequence[Mapping[str, Any]], target: float, shuffle_key: str) -> list[Mapping[str, Any]]:
    """Rows in the order of a shuffle seeded with ``shuffle_key``, each taken unless it would pass ``target``
    supervised tokens: the result ends short of the target by less than the smallest row left."""
    order = sorted(rows, key=lambda row: row["id"])
    random.Random(shuffle_key).shuffle(order)
    taken: list[Mapping[str, Any]] = []
    tokens = 0
    for row in order:
        if tokens + row["supervised_tokens"] <= target + 0.5:
            taken.append(row)
            tokens += row["supervised_tokens"]
    return taken


def draw_mix(
    eligible: Mapping[str, Sequence[Mapping[str, Any]]],
    shares: Mapping[str, float],
    *,
    seed: int,
    total_tokens: Optional[int] = None,
    tolerance: float = mixer.SHARE_TOLERANCE,
) -> dict[str, Any]:
    """A seeded draw whose categories hold ``shares`` of its supervised tokens, each within ``tolerance``.

    The total is ``total_tokens``, by default the largest one every category can supply: the eligible tokens of
    the category that binds, divided by its share. Each category's rows are shuffled with the seed and taken in
    that order unless one would pass the category's target, so a category ends short of its target by less than
    its smallest row left. Raises ``ValueError`` when the shares do not sum to 1 over the categories, a category
    has no eligible row, the total is more than the categories can supply, or a share ends outside the tolerance.
    """
    if set(shares) != set(mixer.CATEGORIES) or abs(sum(shares.values()) - 1.0) > 1e-9:
        raise ValueError(f"shares must give {list(mixer.CATEGORIES)} parts that sum to 1, got {dict(shares)}")
    available = {category: sum(row["supervised_tokens"] for row in eligible[category]) for category in shares}
    empty = sorted(category for category, tokens in available.items() if not tokens)
    if empty:
        raise ValueError(f"no eligible supervised token in {empty}")
    feasible = {category: available[category] / shares[category] for category in shares}
    binding = min(feasible, key=lambda category: (feasible[category], category))
    total = feasible[binding] if total_tokens is None else float(total_tokens)
    if total > feasible[binding] + 0.5:
        raise ValueError(
            f"{total:,.0f} supervised tokens are more than {binding} can supply at its share: "
            f"at most {feasible[binding]:,.0f}"
        )
    chosen = {
        category: take_to_target(eligible[category], shares[category] * total, f"{seed}:{category}")
        for category in mixer.CATEGORIES
    }
    drawn ={category: sum(row["supervised_tokens"] for row in rows) for category, rows in chosen.items()}
    drawn_total = sum(drawn.values())
    categories = {}
    for category in mixer.CATEGORIES:
        rows = chosen[category]
        categories[category] = {
            "target_share": shares[category],
            "eligible_rows": len(eligible[category]),
            "eligible_supervised_tokens": available[category],
            "largest_total_this_category_allows": feasible[category],
            "rows": len(rows),
            "supervised_tokens": drawn[category],
            "share_of_supervised_tokens": drawn[category] / drawn_total,
            "rendered_tokens": sum(row["rendered_tokens"] for row in rows),
            "rows_thinking_on": sum(bool(row.get("thinking")) for row in rows),
            "rows_thinking_off": sum(not row.get("thinking") for row in rows),
        }
    off = {name: entry["share_of_supervised_tokens"] - shares[name] for name, entry in categories.items()}
    if any(abs(error) > tolerance for error in off.values()):
        raise ValueError(f"the draw's shares are outside {tolerance} of their targets: {off}")
    math_rows = chosen[MATH]
    return {
        "seed": seed,
        "binding_category": binding,
        "largest_feasible_supervised_tokens": feasible[binding],
        "target_supervised_tokens": total,
        "categories": categories,
        "rows": sum(len(rows) for rows in chosen.values()),
        "supervised_tokens": drawn_total,
        "rendered_tokens": sum(entry["rendered_tokens"] for entry in categories.values()),
        "largest_share_error": max(abs(error) for error in off.values()),
        "math_rows_teacher_correct": sum(row.get("teacher_correct") is True for row in math_rows),
        "math_supervised_tokens": length_distribution([row["supervised_tokens"] for row in math_rows]),
        "ids": {category: sorted(row["id"] for row in rows) for category, rows in chosen.items()},
    }


def optimizer_steps(rows: int, per_device_batch: int, accumulation: int) -> int:
    """Optimizer steps of one epoch on one device: micro-batches of ``per_device_batch`` rows, the last one short,
    and one step per ``accumulation`` micro-batches, the last one short."""
    return math.ceil(math.ceil(rows / per_device_batch) / accumulation)


def read_batch_settings(recipe: Path) -> dict[str, int]:
    """``max_length``, ``per_device_train_batch_size`` and ``gradient_accumulation_steps`` of a recipe.

    Raises ``ValueError`` when the recipe does not set one of them.
    """
    halo, _ = common.load_recipe(recipe)
    wanted = ("max_length", "per_device_train_batch_size", "gradient_accumulation_steps")
    missing = [key for key in wanted if key not in halo]
    if missing:
        raise ValueError(f"{recipe} does not set {missing}")
    return {key: int(halo[key]) for key in wanted}


def read_training_records(mix_dir: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """One light record per row of ``mix.jsonl`` with its statistics, and ``meta`` of ``mix_rows.jsonl`` by id.

    Raises ``ValueError`` when ``row_stats.jsonl`` does not describe exactly the rows of ``mix.jsonl``.
    """
    statistics = {row["id"]: row for row in training_mix.iter_jsonl(mix_dir / "row_stats.jsonl")}
    selected = mix_dir / "mix_rows.jsonl"
    meta = {row["id"]: row.get("meta") or {} for row in training_mix.iter_jsonl(selected)} if selected.exists() else {}
    records = []
    for row in training_mix.iter_jsonl(mix_dir / "mix.jsonl"):
        if row["id"] not in statistics:
            raise ValueError(f"row_stats.jsonl has no row {row['id']!r} of mix.jsonl")
        parsed, own = training_mix.from_halo_row(row), statistics[row["id"]]
        records.append({
            "id": row["id"], "category": row["category"], "prompt_key": prompt_key(parsed),
            "prompt": mixer.first_user_text(parsed), "thinking": parsed["thinking"],
            "rendered_tokens": int(own["rendered_tokens"]), "supervised_tokens": int(own["supervised_tokens"]),
            "teacher_correct": meta.get(row["id"], {}).get("teacher_correct"),
            "completion_tokens": meta.get(row["id"], {}).get("num_tokens"),
        })  # fmt: skip
    if len(records) != len(statistics) or len({record["id"] for record in records}) != len(records):
        raise ValueError(f"{mix_dir}: row_stats.jsonl and mix.jsonl do not hold the same rows, each once")
    return records, meta


def math_lengths(math_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Supervised and completion tokens of the math rows: all of them, and split by the teacher's correctness."""
    groups = {
        "all": list(math_records),
        "teacher_correct": [record for record in math_records if record["teacher_correct"] is True],
        "teacher_incorrect": [record for record in math_records if record["teacher_correct"] is False],
    }
    return {
        field: {
            name: length_distribution([record[field] for record in rows if record[field] is not None])
            for name, rows in groups.items()
        }
        for field in ("supervised_tokens", "completion_tokens")
    }


def pool_usage(
    pool: Sequence[Mapping[str, Any]], training_ids: set[str], held_out_ids: set[str]
) -> dict[str, Any]:
    """The math pool's solutions per problem, and its rows that are neither trained on nor held out."""
    spare = [row for row in pool if row["id"] not in training_ids and row["id"] not in held_out_ids]
    spare_correct = sum((row.get("meta") or {}).get("teacher_correct") is True for row in spare)
    return {
        **solutions_per_problem({"id": row["id"], "prompt": mixer.first_user_text(row)} for row in pool),
        "rows_in_the_training_rows": sum(row["id"] in training_ids for row in pool),
        "rows_held_out": sum(row["id"] in held_out_ids for row in pool),
        "rows_in_neither": len(spare),
        "rows_in_neither_teacher_correct": spare_correct,
    }


def build_audit(
    mix_dir: Path,
    *,
    math_pool: Optional[Path] = MATH_POOL,
    math_requests: Sequence[Path] = MATH_REQUESTS,
    recipe: Path = RECIPE,
    shares: Mapping[str, float] = PILOT_SHARES,
    seed: int = SAMPLE_SEED,
    total_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """The whole audit of ``mix_dir``. A draw that cannot be made is reported with its error, except the primary
    one, which raises ``ValueError``."""
    settings = read_batch_settings(recipe)
    batch, accumulation = settings["per_device_train_batch_size"], settings["gradient_accumulation_steps"]
    records, meta = read_training_records(mix_dir)
    held_rows = training_mix.read_jsonl(mix_dir / "heldout.jsonl")
    held = held_out_keys(held_rows)
    training_ids = {record["id"] for record in records}
    math_records = [record for record in records if record["category"] == MATH]
    prefixes = {record["id"].split("/", 1)[0] for record in math_records}

    solutions: dict[str, Any] = {"training_rows": solutions_per_problem(math_records)}
    verdicts = Counter(str(record["teacher_correct"]) for record in math_records)
    solutions["training_rows"]["teacher_correct"] = dict(sorted(verdicts.items()))
    if math_pool is not None:
        solutions["pool"] = {"file": str(math_pool), **pool_usage(
            training_mix.read_jsonl(math_pool), training_ids, {row["id"] for row in held_rows}
        )}  # fmt: skip
    requested = [
        {"id": row["id"], "prompt": mixer.first_user_text(row)}
        for path in math_requests
        for row in training_mix.iter_jsonl(path)
        if row["id"].split("/", 1)[0] in prefixes
    ]
    if requested:
        solutions["generation_requests"] = {
            "files": [str(path) for path in math_requests], **solutions_per_problem(requested),
        }  # fmt: skip

    eligible, refused = eligible_rows(records, held, max_length=settings["max_length"])
    draws: dict[str, Any] = {}
    for name, (correct_only, most_tokens) in DRAWS.items():
        kept = [
            row for row in eligible[MATH]
            if (not correct_only or row["teacher_correct"] is True)
            and (most_tokens is None or row["supervised_tokens"] <= most_tokens)
        ]  # fmt: skip
        try:
            draw = draw_mix({**eligible, MATH: kept}, shares, seed=seed, total_tokens=total_tokens)
        except ValueError as error:
            if name == "primary":
                raise
            draws[name] = {"error": str(error), "math_rows_eligible": len(kept)}
            continue
        draw["optimizer_steps_one_epoch"] = optimizer_steps(draw["rows"], batch, accumulation)
        drawn = {row_id for ids in draw["ids"].values() for row_id in ids}
        if len(drawn) != draw["rows"] or any(base_id(row_id) in held["ids"] for row_id in drawn):
            raise ValueError(f"draw {name} repeats a row or holds a held-out one")
        draws[name] = draw
    trained = sum(record["rendered_tokens"] <= settings["max_length"] for record in records)
    return {
        "mix_dir": str(mix_dir),
        "recipe": {"file": str(recipe), **settings, "rows_per_optimizer_step": batch * accumulation},
        "training_rows": {
            "rows": len(records),
            "by_category": dict(Counter(record["category"] for record in records)),
            "rows_the_trainer_keeps": trained,
            "optimizer_steps_one_epoch": optimizer_steps(trained, batch, accumulation),
            "correctness_recorded": bool(meta),
        },
        "math_solutions": solutions,
        "math_lengths": {
            "quantiles": "linear interpolation at position share * (n - 1) of the sorted values",
            "budgets": "at most B tokens (<=), as accuracy_within_budgets counts a completion",
            "rows_over_max_length": sum(record["rendered_tokens"] > settings["max_length"] for record in math_records),
            **math_lengths(math_records),
        },
        "held_out": {
            "rows": len(held_rows),
            "by_category": dict(Counter(row["category"] for row in held_rows)),
            "ids_among_the_training_rows": sum(base_id(record["id"]) in held["ids"] for record in records),
            "prompts_among_the_training_rows": sum(record["prompt_key"] in held["prompts"] for record in records),
            "math_problems_among_the_training_rows": sum(
                math_problem(record["id"]) in held["problems"] for record in math_records
            ),
        },
        "candidates": {
            category: {
                "rows": sum(record["category"] == category for record in records),
                "refused": refused[category],
                "eligible_rows": len(eligible[category]),
                "eligible_supervised_tokens": sum(row["supervised_tokens"] for row in eligible[category]),
            }
            for category in mixer.CATEGORIES
        },
        "shares": dict(shares),
        "share_tolerance": mixer.SHARE_TOLERANCE,
        "draws": draws,
    }


def _lengths_line(label: str, entry: Mapping[str, Any]) -> str:
    if not entry.get("count"):
        return f"| {label} | 0 |" + " |" * (len(QUANTILES) + 3 + len(LENGTH_BUDGETS))
    cells = [f"{entry['count']:,}", f"{entry['min']:,}"]
    cells += [f"{entry[f'p{round(100 * share)}']:,.0f}" for share in QUANTILES]
    cells += [f"{entry['max']:,}", f"{entry['mean']:,.1f}"]
    cells += [
        f"{entry['at_most'][str(budget)]:,} ({100 * entry['at_most'][str(budget)] / entry['count']:.1f}%)"
        for budget in LENGTH_BUDGETS
    ]
    return f"| {label} | " + " | ".join(cells) + " |"


def markdown(report: Mapping[str, Any]) -> str:
    """The report as ASCII tables: solutions per problem, lengths, candidates, and one table per draw."""
    lines = ["Math solutions per problem", "", "| Source | Rows | Problems | Problems with several rows | "
             "Most rows of one problem | Prompts repeated exactly | Repeated after normalization |",
             "|---|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
    for name, entry in report["math_solutions"].items():
        lines.append(
            f"| {name} | {entry['rows']:,} | {entry['problems']:,} | {entry['problems_with_several_rows']} "
            f"| {entry['most_rows_of_one_problem']} | {entry['prompts_repeated_exactly']} "
            f"| {entry['prompts_repeated_after_normalization']} |"
        )
    training = report["math_solutions"]["training_rows"]
    lines += ["", f"teacher_correct of the math training rows: {training['teacher_correct']}"]
    pool = report["math_solutions"].get("pool")
    if pool:
        lines.append(
            f"pool rows neither trained on nor held out: {pool['rows_in_neither']:,} "
            f"({pool['rows_in_neither_teacher_correct']:,} teacher-correct)"
        )
    quantiles = " | ".join(f"p{round(100 * share)}" for share in QUANTILES)
    budgets = " | ".join(f"<= {budget:,}" for budget in LENGTH_BUDGETS)
    for field in ("supervised_tokens", "completion_tokens"):
        lines += ["", f"Math rows, {field.replace('_', ' ')}", "",
                  f"| Rows | Count | Min | {quantiles} | Max | Mean | {budgets} |",
                  "|---|" + "---:|" * (len(QUANTILES) + 4 + len(LENGTH_BUDGETS))]  # fmt: skip
        lines += [_lengths_line(name, entry) for name, entry in report["math_lengths"][field].items()]
    held = report["held_out"]
    lines += ["", f"Held out: {held['rows']} rows {held['by_category']}; among the training rows by id "
              f"{held['ids_among_the_training_rows']}, by prompt {held['prompts_among_the_training_rows']}, by math "
              f"problem {held['math_problems_among_the_training_rows']}",
              "", "Candidates of a duplicate-free draw", "",
              "| Category | Rows | " + " | ".join(REFUSALS) + " | Eligible rows | Eligible supervised tokens |",
              "|---|" + "---:|" * (len(REFUSALS) + 3)]  # fmt: skip
    for category, entry in report["candidates"].items():
        refused = " | ".join(f"{entry['refused'][reason]:,}" for reason in REFUSALS)
        lines.append(
            f"| {category} | {entry['rows']:,} | {refused} | {entry['eligible_rows']:,} "
            f"| {entry['eligible_supervised_tokens']:,} |"
        )
    recipe = report["recipe"]
    batch = f"{recipe['per_device_train_batch_size']}x{recipe['gradient_accumulation_steps']}"
    trained = report["training_rows"]
    lines += ["", f"The mix as trained: {trained['rows_the_trainer_keeps']:,} rows the trainer keeps, "
              f"{trained['optimizer_steps_one_epoch']:,} optimizer steps at batch {batch}"]  # fmt: skip
    for name, draw in report["draws"].items():
        if "error" in draw:
            lines += ["", f"Draw {name}: not possible ({draw['error']})"]
            continue
        lines += ["", f"Draw {name} (seed {draw['seed']}): {draw['binding_category']} binds at "
                  f"{draw['largest_feasible_supervised_tokens']:,.0f} supervised tokens; {draw['rows']:,} rows, "
                  f"{draw['supervised_tokens']:,} supervised tokens, {draw['optimizer_steps_one_epoch']:,} optimizer "
                  f"steps at batch {batch}; {draw['math_rows_teacher_correct']:,} math rows teacher-correct", "",
                  "| Category | Target | Eligible rows | Eligible tokens | Rows | Supervised tokens | Share | "
                  "Thinking on / off |", "|---|---:|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
        for category, entry in draw["categories"].items():
            lines.append(
                f"| {category} | {100 * entry['target_share']:.0f}% | {entry['eligible_rows']:,} "
                f"| {entry['eligible_supervised_tokens']:,} | {entry['rows']:,} | {entry['supervised_tokens']:,} "
                f"| {100 * entry['share_of_supervised_tokens']:.2f}% "
                f"| {entry['rows_thinking_on']:,} / {entry['rows_thinking_off']:,} |"
            )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mix-dir", type=Path, default=MIX_DIR)
    parser.add_argument("--math-pool", type=Path, default=MATH_POOL, help="the pool the math rows were selected from")
    parser.add_argument("--math-requests", type=Path, nargs="*", default=list(MATH_REQUESTS))
    parser.add_argument("--recipe", type=Path, default=RECIPE, help="gives max_length and the two batch settings")
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument("--total-tokens", type=int, default=None, help="default: the largest feasible total")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = build_audit(
            args.mix_dir, math_pool=args.math_pool, math_requests=args.math_requests, recipe=args.recipe,
            seed=args.seed, total_tokens=args.total_tokens,
        )  # fmt: skip
    except ValueError as error:
        print(f"NOT audited: {error}")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(markdown(report))
    print(f"\nsaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
