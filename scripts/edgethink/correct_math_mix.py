"""A duplicate-free mix drawn from a finalized one: teacher-correct math, and thinking halved inside some categories.

    python scripts/edgethink/correct_math_mix.py --out artifacts/training_mix/mix_55_22_13_10_correct \
        --manifest manifests/mix_55_22_13_10_correct.json

Reads a finalized mix (``mix.jsonl``, ``row_stats.jsonl``, ``mix_rows.jsonl``, ``heldout.jsonl``) and changes none
of its files. Of the rows a duplicate-free draw may take (``mix_design_audit.eligible_rows``) it keeps the math rows
the grader accepted, then draws by supervised tokens at :data:`SHARES`, each category of :data:`THINKING_SPLIT`
half thinking-on and half thinking-off. The source's held-out rows are the test split, byte for byte. It writes
``mix.jsonl``, ``row_stats.jsonl``, ``heldout.jsonl``, ``dataset/`` (``train`` and ``test``) and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import datasets

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import calibration_rows  # noqa: E402
import finalize_training_mix as training_mix  # noqa: E402
import mix_design_audit as audit  # noqa: E402
import token_balanced_mix as mixer  # noqa: E402

SHARES = audit.PILOT_SHARES
THINKING_SPLIT = ("general_qa", "instruction_following")
THINKING_MODES = ("on", "off")
MIX_SEED = 20261208
COLUMNS = ("id", "category", "source", "messages", "tools")  # of a stored row, all text, as Halo's loader reads them

Stratum = tuple[str, Optional[str]]  # a category, and its thinking mode where the category is split


def thinking_mode(record: Mapping[str, Any]) -> str:
    return "on" if record["thinking"] else "off"


def resolve_stratum_shares(shares: Mapping[str, float], split: Sequence[str]) -> dict[Stratum, float]:
    """The share of every stratum: a category of ``split`` gives each thinking mode half of its own.

    Raises ``ValueError`` when the shares are not one per category summing to 1, or ``split`` names another.
    """
    if set(shares) != set(mixer.CATEGORIES) or abs(sum(shares.values()) - 1.0) > 1e-9:
        raise ValueError(f"shares must give {list(mixer.CATEGORIES)} parts that sum to 1, got {dict(shares)}")
    unknown = sorted(set(split) - set(mixer.CATEGORIES))
    if unknown:
        raise ValueError(f"unknown categories for the thinking split: {unknown}")
    resolved: dict[Stratum, float] = {}
    for category in mixer.CATEGORIES:
        if category in split:
            resolved |= {(category, mode): shares[category] / 2 for mode in THINKING_MODES}
        else:
            resolved[(category, None)] = shares[category]
    return resolved


def draw_strata(
    eligible: Mapping[str, Sequence[Mapping[str, Any]]],
    shares: Mapping[str, float],
    split: Sequence[str],
    *,
    seed: int,
    tolerance: float = mixer.SHARE_TOLERANCE,
) -> dict[str, Any]:
    """A seeded draw at ``shares`` of the supervised tokens, each category of ``split`` half in each thinking mode.

    The total is the largest every stratum can supply: the tokens of the one that binds, divided by its share.
    Each stratum is drawn by :func:`mix_design_audit.take_to_target`. Raises ``ValueError`` when a stratum has no
    token, a category ends outside ``tolerance`` of its share, or a split category's thinking-on tokens end
    outside ``tolerance`` of half its own.
    """
    stratum_shares = resolve_stratum_shares(shares, split)
    rows_of: dict[Stratum, list[Mapping[str, Any]]] = {stratum: [] for stratum in stratum_shares}
    for category in mixer.CATEGORIES:
        for row in eligible[category]:
            rows_of[(category, thinking_mode(row) if category in split else None)].append(row)
    available = {stratum: sum(row["supervised_tokens"] for row in rows) for stratum, rows in rows_of.items()}
    empty = sorted(str(stratum) for stratum, tokens in available.items() if not tokens)
    if empty:
        raise ValueError(f"no eligible supervised token in {empty}")
    feasible = {stratum: available[stratum] / stratum_shares[stratum] for stratum in stratum_shares}
    binding = min(feasible, key=lambda stratum: (feasible[stratum], str(stratum)))
    total = feasible[binding]
    chosen = {
        stratum: audit.take_to_target(
            rows, stratum_shares[stratum] * total, ":".join(str(part) for part in (seed, *stratum) if part is not None)
        )
        for stratum, rows in rows_of.items()
    }
    taken = [row for rows in chosen.values() for row in rows]
    drawn_total = sum(row["supervised_tokens"] for row in taken)
    categories: dict[str, Any] = {}
    for category in mixer.CATEGORIES:
        rows = [row for row in taken if row["category"] == category]
        tokens = sum(row["supervised_tokens"] for row in rows)
        by_mode = {mode: [row for row in rows if thinking_mode(row) == mode] for mode in THINKING_MODES}
        categories[category] = {
            "target_share": shares[category],
            "thinking_split": category in split,
            "eligible_rows": len(eligible[category]),
            "eligible_supervised_tokens": sum(row["supervised_tokens"] for row in eligible[category]),
            "rows": len(rows),
            "supervised_tokens": tokens,
            "share_of_supervised_tokens": tokens / drawn_total,
            "rendered_tokens": sum(row["rendered_tokens"] for row in rows),
            "thinking": {
                mode: {
                    "rows": len(part),
                    "supervised_tokens": sum(row["supervised_tokens"] for row in part),
                    "share_of_the_category": sum(row["supervised_tokens"] for row in part) / tokens,
                }
                for mode, part in by_mode.items()
            },
        }
    off = {name: entry["share_of_supervised_tokens"] - shares[name] for name, entry in categories.items()}
    if any(abs(error) > tolerance for error in off.values()):
        raise ValueError(f"the draw's shares are outside {tolerance} of their targets: {off}")
    uneven = {name: categories[name]["thinking"]["on"]["share_of_the_category"] - 0.5 for name in split}
    if any(abs(error) > tolerance for error in uneven.values()):
        raise ValueError(f"thinking-on is outside {tolerance} of half the tokens of a split category: {uneven}")
    return {
        "seed": seed,
        "binding_stratum": [part for part in binding if part is not None],
        "target_supervised_tokens": total,
        "categories": categories,
        "rows": len(taken),
        "supervised_tokens": drawn_total,
        "rendered_tokens": sum(row["rendered_tokens"] for row in taken),
        "largest_share_error": max(abs(error) for error in off.values()),
        "largest_thinking_error": max((abs(error) for error in uneven.values()), default=0.0),
        "ids": sorted(row["id"] for row in taken),
    }


def verify_selection(
    chosen: Sequence[Mapping[str, Any]], held_out: Mapping[str, set[str]], *, max_length: int
) -> None:
    """Raises ``ValueError`` when the chosen rows are not what the mix promises: a math row the grader refused, a
    row over ``max_length`` rendered tokens, a held-out id, prompt or math problem, or an id, a prompt or a math
    problem met twice."""
    problems = []
    math_rows = [row for row in chosen if row["category"] == audit.MATH]
    refused = sum(row["teacher_correct"] is not True for row in math_rows)
    if refused:
        problems.append(f"{refused} math rows are not teacher-correct")
    too_long = sum(row["rendered_tokens"] > max_length for row in chosen)
    if too_long:
        problems.append(f"{too_long} rows render to more than {max_length} tokens")
    keys = {
        "ids": Counter(audit.base_id(row["id"]) for row in chosen),
        "prompts": Counter(row["prompt_key"] for row in chosen),
        "problems": Counter(audit.math_problem(row["id"]) for row in math_rows),
    }
    for name, counts in keys.items():
        repeated = sum(count > 1 for count in counts.values())
        if repeated:
            problems.append(f"{repeated} {name} are met more than once")
        held = len(set(counts) & held_out[name])
        if held:
            problems.append(f"{held} {name} are held out")
    if problems:
        raise ValueError("; ".join(problems))


def _sha256_of_lines(lines: Sequence[str]) -> str:
    return hashlib.sha256("".join(f"{line}\n" for line in lines).encode("utf-8")).hexdigest()


def _file_entry(path: Path, root: Path) -> dict[str, Any]:
    return {
        "file": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def save_dataset(
    train: Sequence[Mapping[str, Any]], test: Sequence[Mapping[str, Any]], out: Path
) -> dict[str, Any]:
    """Write ``train`` and ``test`` stored rows as a ``save_to_disk`` directory and read it back.

    Every column is text, so no row takes another row's nested keys. Raises ``ValueError`` when a split reads back
    with other rows than it was given.
    """
    features = datasets.Features({column: datasets.Value("string") for column in COLUMNS})
    splits = {"train": train, "test": test}
    written = datasets.DatasetDict({
        name: datasets.Dataset.from_list([{column: row.get(column) for column in COLUMNS} for row in rows],
                                         features=features)
        for name, rows in splits.items()
    })  # fmt: skip
    written.save_to_disk(str(out))
    loaded = datasets.load_from_disk(str(out))
    for name, rows in splits.items():
        if [dict(row) for row in loaded[name]] != [{column: row.get(column) for column in COLUMNS} for row in rows]:
            raise ValueError(f"{out}: the {name} split reads back differently from the rows meant to be in it")
    files = sorted(path for path in out.rglob("*") if path.is_file())
    return {
        "dir": out.name,
        "splits": {name: len(rows) for name, rows in splits.items()},
        "columns": list(COLUMNS),
        "bytes": sum(path.stat().st_size for path in files),
        "files": [_file_entry(path, out) for path in files if path.suffix == ".arrow"],
    }


def build_mix(
    source: Path,
    out: Path,
    *,
    name: str,
    shares: Mapping[str, float] = SHARES,
    split: Sequence[str] = THINKING_SPLIT,
    seed: int = MIX_SEED,
    recipe: Path = audit.RECIPE,
    evaluation_requests: Path = calibration_rows.RETENTION_REQUESTS,
) -> dict[str, Any]:
    """Draw the mix from ``source``, write it to ``out`` and return its manifest.

    Raises ``ValueError`` when ``out`` is not empty, ``source`` records no teacher correctness, the draw cannot be
    made (:func:`draw_strata`), the chosen rows fail :func:`verify_selection`, one of them opens with an
    evaluation prompt of ``evaluation_requests``, or a written file reads back differently.
    """
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty: a mix is written to a new directory")
    settings = audit.read_batch_settings(recipe)
    batch, accumulation = settings["per_device_train_batch_size"], settings["gradient_accumulation_steps"]
    records, _ = audit.read_training_records(source)
    if not any(record["teacher_correct"] is not None for record in records if record["category"] == audit.MATH):
        raise ValueError(f"{source}: mix_rows.jsonl records no teacher_correct for the math rows")
    held_rows = training_mix.read_jsonl(source / "heldout.jsonl")
    held = audit.held_out_keys(held_rows)
    eligible, refused = audit.eligible_rows(records, held, max_length=settings["max_length"])
    math_eligible = len(eligible[audit.MATH])
    eligible[audit.MATH] = [row for row in eligible[audit.MATH] if row["teacher_correct"] is True]
    draw = draw_strata(eligible, shares, split, seed=seed)
    by_id = {record["id"]: record for record in records}
    wanted = set(draw["ids"])
    verify_selection([by_id[row_id] for row_id in draw["ids"]], held, max_length=settings["max_length"])

    stored = [row for row in training_mix.iter_jsonl(source / "mix.jsonl") if row["id"] in wanted]
    if len(stored) != len(wanted):
        raise ValueError(f"{source}: mix.jsonl does not hold each chosen row once")
    evaluation_prompts = [row["prompt"] for row in training_mix.iter_jsonl(evaluation_requests)]
    overlaps = calibration_rows.count_evaluation_overlaps(stored, evaluation_prompts)
    if overlaps["found_in_an_evaluation_prompt"]:
        raise ValueError(f"{overlaps['found_in_an_evaluation_prompt']} chosen rows open with an evaluation prompt")
    statistics = [row for row in training_mix.iter_jsonl(source / "row_stats.jsonl") if row["id"] in wanted]

    out.mkdir(parents=True, exist_ok=True)
    files = [
        training_mix.write_jsonl(out / "mix.jsonl", stored),
        training_mix.write_jsonl(out / "row_stats.jsonl", statistics),
        training_mix.write_jsonl(out / "heldout.jsonl", held_rows),
    ]
    source_held = hashlib.sha256((source / "heldout.jsonl").read_bytes()).hexdigest()
    if files[-1]["sha256"] != source_held:
        raise ValueError(f"heldout.jsonl was not written as {source} holds it")
    dataset = save_dataset(stored, held_rows, out / "dataset")
    source_selection = source / "mix_manifest.json"
    inherited = json.loads(source_selection.read_text(encoding="utf-8")) if source_selection.exists() else {}
    manifest = {
        "format_version": 1,
        "name": name,
        "builder": ["scripts/edgethink/correct_math_mix.py"],
        "source_mix": source.name,
        "what": (
            "rows of the source mix, each once: at most one row per prompt and per math problem, math rows the "
            "grader accepted only, no row over max_length; the source's held-out rows are the test split"
        ),
        "seed": seed,
        "shares": dict(shares),
        "share_tolerance": mixer.SHARE_TOLERANCE,
        "thinking_split_categories": list(split),
        "rows": draw["rows"],
        "supervised_tokens": draw["supervised_tokens"],
        "rendered_tokens": draw["rendered_tokens"],
        "binding_stratum": draw["binding_stratum"],
        "target_supervised_tokens": draw["target_supervised_tokens"],
        "largest_share_error": draw["largest_share_error"],
        "largest_thinking_error": draw["largest_thinking_error"],
        "categories": draw["categories"],
        "math": {
            "rows_in_the_source": sum(record["category"] == audit.MATH for record in records),
            "eligible_rows": math_eligible,
            "eligible_rows_teacher_correct": len(eligible[audit.MATH]),
            "chosen_rows_teacher_correct": draw["categories"][audit.MATH]["rows"],
            "chosen_rows_not_teacher_correct": 0,
        },
        "refused_candidates": refused,
        "duplicates": {"ids_met_twice": 0, "prompts_met_twice": 0, "math_problems_met_twice": 0},
        "held_out": {
            "file": "heldout.jsonl",
            "rows": len(held_rows),
            "by_category": dict(Counter(row["category"] for row in held_rows)),
            "sha256": source_held,
            "identical_to_the_source_file": True,
            "ids_prompts_or_math_problems_among_the_training_rows": 0,
        },
        "evaluation_prompts_checked": {
            "file": evaluation_requests.name, "prompts": len(evaluation_prompts), **overlaps,
            "inherited_from_the_source": inherited.get("dedup", {}).get("eval_sets"),
        },  # fmt: skip
        "training": {
            **settings,
            "rows_per_optimizer_step": batch * accumulation,
            "rows_over_max_length": 0,
            "optimizer_steps_one_epoch": audit.optimizer_steps(draw["rows"], batch, accumulation),
        },
        "train_ids_sha256": _sha256_of_lines([row["id"] for row in stored]),
        "files": files,
        "dataset": dataset,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=audit.MIX_DIR, help="the finalized mix the rows come from")
    parser.add_argument("--out", type=Path, required=True, help="a new directory for the mix")
    parser.add_argument("--name", default=None, help="default: the name of --out")
    parser.add_argument("--manifest", type=Path, default=None, help="a tracked copy of the manifest")
    parser.add_argument("--seed", type=int, default=MIX_SEED)
    parser.add_argument("--recipe", type=Path, default=audit.RECIPE, help="gives max_length and the batch settings")
    parser.add_argument("--evaluation-requests", type=Path, default=calibration_rows.RETENTION_REQUESTS)
    args = parser.parse_args(argv)
    try:
        manifest = build_mix(
            args.source, args.out, name=args.name or args.out.name, seed=args.seed, recipe=args.recipe,
            evaluation_requests=args.evaluation_requests,
        )  # fmt: skip
    except ValueError as error:
        print(f"NOT built: {error}")
        return 1
    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for category, entry in manifest["categories"].items():
        modes = ", ".join(
            f"{mode} {entry['thinking'][mode]['rows']:,} rows / {entry['thinking'][mode]['supervised_tokens']:,} "
            f"({100 * entry['thinking'][mode]['share_of_the_category']:.2f}%)"
            for mode in THINKING_MODES
        )
        print(f"{category}: {entry['rows']:,} rows, {entry['supervised_tokens']:,} supervised tokens, share "
              f"{100 * entry['share_of_supervised_tokens']:.2f}% (target {100 * entry['target_share']:.0f}%); {modes}")
    training = manifest["training"]
    print(f"{manifest['rows']:,} rows, {manifest['supervised_tokens']:,} supervised tokens; "
          f"{training['optimizer_steps_one_epoch']:,} optimizer steps at batch "
          f"{training['per_device_train_batch_size']}x{training['gradient_accumulation_steps']}; "
          f"dataset {manifest['dataset']['bytes']:,} bytes; train ids sha256 {manifest['train_ids_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
