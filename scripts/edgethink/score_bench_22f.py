"""Workstation scoring of #22F runs: serving trials, completion lengths, the seed-0 queue gate and seed pooling.

    python scripts/edgethink/score_bench_22f.py serving --bench-dir <dir> --tag <target>_plain --out <json>
    python scripts/edgethink/score_bench_22f.py lengths --eval-dir <scored 710p dir> --out <json>
    python scripts/edgethink/score_bench_22f.py queue-gate --run <name>=<completions>,<requests the job read> --out <json>
    python scripts/edgethink/score_bench_22f.py pool --arm <name>=<seed0 dir>,<seed1 dir>,<seed2 dir> --out <json>

Grading needs the locked math grader, which the vLLM image does not hold; the job only times and stores.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import deploy_bench_22f as bench  # noqa: E402
import run_retention_eval as retention  # noqa: E402
import smpo_21d_data as seeds_21d  # noqa: E402
import unboxed_answer_audit as unboxed  # noqa: E402
import w3_asym_confirm_21b1 as confirm  # noqa: E402
from evaluation import require_locked_math_grader  # noqa: E402
from evaluation.general_retention import score_dev_math  # noqa: E402
from evaluation.generation import GenerationSettings, StoredBackend  # noqa: E402

DEV_MATH_SUITE = REPO_ROOT / "artifacts" / "retention_suites" / f"{bench.SERVING_SUITE}.jsonl"


def grade_dev_math_records(
    records: Sequence[Mapping[str, Any]], suite_items: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Request id to ``{"strict", "relaxed", "tokens"}`` of answered ``dev_math`` completions.

    ``strict`` is the retention scorer's verdict. ``relaxed`` also accepts an unboxed closing answer of a
    completion that was not truncated, the rule of the 710-prompt score.
    """
    by_id = {str(item["id"]): item for item in suite_items}
    items = [{**by_id[str(record["id"]).partition("::")[2]], "thinking": True} for record in records]
    completions = [
        {"id": item["id"], "text": record["text"], "num_tokens": record["num_tokens"]}
        for item, record in zip(items, records, strict=True)
    ]
    report = score_dev_math(items, completions, enforce_size=False)
    graded = {}
    for record, item, row in zip(records, items, report["items"], strict=True):
        strict = bool(row["correct"])
        unboxed_answer = not row["valid_format"] and not record["truncated"]
        relaxed = strict or (
            unboxed_answer and unboxed.relaxed_match(str(record["text"]), str(item["answer"])) is not None
        )
        graded[str(record["id"])] = {"strict": strict, "relaxed": relaxed, "tokens": int(record["num_tokens"])}
    return graded


def score_serving(bench_dir: Path, tag: str, suite_items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The serving summary of ``tag`` with every trial graded: GPU-seconds per correct, strict and relaxed.

    Raises ``ValueError`` when a trial holds a failed request: its cost per correct answer would be understated.
    """
    summary = json.loads((bench_dir / f"{tag}.serving.json").read_text(encoding="utf-8"))
    trials = []
    for trial in summary["trials"]:
        records = bench.read_jsonl(bench_dir / trial["completions_file"])
        if any("error" in record for record in records):
            raise ValueError(f"{trial['completions_file']} holds a failed request")
        graded = grade_dev_math_records(records, suite_items)
        scored = bench.summarize_trial(records, float(trial["wall_seconds"]), int(trial["concurrency"]), graded)
        scored["completion_lengths"] = bench.completion_length_distributions(graded)
        trials.append({**trial, **scored})
    concurrencies = sorted({int(trial["concurrency"]) for trial in trials})
    return {
        **summary,
        "trials": trials,
        "aggregate": {
            str(concurrency): bench.aggregate_trials([t for t in trials if t["concurrency"] == concurrency])
            for concurrency in concurrencies
        },
    }


def score_lengths(eval_dir: Path) -> dict[str, Any]:
    """Completion-length distributions of a scored 710-prompt run's ``dev_math``, by strict and relaxed verdict."""
    per_item = confirm.score_single_seed_dir(eval_dir)["per_item"][bench.SERVING_SUITE]
    return {"eval_dir": str(eval_dir), "dev_math": bench.completion_length_distributions(per_item)}


def seed0_queue_gate(
    completions: Path, used_requests: Path, manifest: Mapping[str, Any], seed: int = 0
) -> dict[str, Any]:
    """Whether a stored run answered the frozen queue of ``seed``, so that it may be pooled with the other seeds.

    ``used_requests`` is the request file the run's job read. The run passes when that file is the frozen one
    byte for byte (ids, order, prompts and per-item seeds with it) and its completions answer every request once,
    in file order, without an error, on the prompt-token count the request pins.
    """
    frozen = manifest["seeds"][str(seed)]
    used = bench.request_file_facts(used_requests)
    requests = bench.read_jsonl(used_requests)
    records = bench.read_jsonl(completions)
    same_tokens = len(records) == len(requests) and all(
        "error" not in record and record.get("prompt_tokens") == request.get("prompt_tokens")
        for record, request in zip(records, requests)
    )
    checks = {
        "request_file_sha256": used["sha256"] == frozen["sha256"],
        "queue_order": used["queue_order_sha256"] == frozen["queue_order_sha256"],
        "prompts": used["prompts_sha256"] == frozen["prompts_sha256"],
        "seeds": used["seeds_sha256"] == frozen["seeds_sha256"],
        "completions_in_queue_order": [record["id"] for record in records] == [row["id"] for row in requests],
        "no_failed_request_and_pinned_prompt_tokens": same_tokens,
        "no_prompt_token_mismatch": not any(record.get("prompt_tokens_match") is False for record in records),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "completions": str(completions),
        "completions_sha256": bench.c1.file_sha256(completions),
        "rows": len(records),
        "used_requests_sha256": used["sha256"],
        "frozen_requests_sha256": frozen["sha256"],
    }


def score_seed_dirs(seed_dirs: Sequence[Path], label: str) -> list[dict[str, Any]]:
    """The scored record of each seed directory, in seed order; a directory with no report is graded first."""
    suites = retention.load_suites(retention.DEFAULT_SUITES_DIR)
    records = []
    for seed, run_dir in enumerate(seed_dirs):
        if not (run_dir / "reports.json").is_file():
            retention.run_retention_eval(
                StoredBackend(run_dir / "completions.jsonl"),
                suites,
                GenerationSettings(seed=seed * bench.SEED_STRIDE),
                run_dir,
                label=f"{label}_seed{seed}",
            )
        records.append(seeds_21d.enrich_seed_record(confirm.score_single_seed_dir(run_dir)))
    return records


def pool_seed_records(
    arms: Mapping[str, Sequence[Mapping[str, Any]]], contrasts: Sequence[tuple[str, str]]
) -> dict[str, Any]:
    """Per-arm seed aggregates and the paired problem-level contrasts ``(arm, base)`` over seed-averaged items.

    Raises ``ValueError`` when the two sides of a contrast do not hold the same number of seeds: a pooled mean
    over three inference seeds is not compared with a single run.
    """
    pooled: dict[str, Any] = {
        "note": (
            "inference seeds of fixed checkpoints: the SD is across reruns of one checkpoint, the intervals "
            "resample problems with checkpoints fixed; neither covers training-seed variation"
        ),
        "arms": {name: seeds_21d.aggregate_seeds_21d(list(records)) for name, records in arms.items()},
        "contrasts": {},
    }
    for arm, base in contrasts:
        if len(arms[arm]) != len(arms[base]):
            raise ValueError(f"{arm} holds {len(arms[arm])} seeds and {base} {len(arms[base])}: not pooled")
        pooled["contrasts"][f"{arm}_minus_{base}"] = seeds_21d.paired_contrast_21d(arms[arm], arms[base])
    return pooled


def _named_paths(values: Sequence[str]) -> dict[str, list[Path]]:
    named = {}
    for value in values:
        name, _, paths = value.partition("=")
        named[name] = [Path(path) for path in paths.split(",") if path]
    return named


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    serving = commands.add_parser("serving", help="grade the trials of one serving benchmark")
    serving.add_argument("--bench-dir", type=Path, required=True)
    serving.add_argument("--tag", required=True)
    serving.add_argument("--suite", type=Path, default=DEV_MATH_SUITE)
    lengths = commands.add_parser("lengths", help="length distributions of a scored 710-prompt run")
    lengths.add_argument("--eval-dir", type=Path, required=True)
    gate = commands.add_parser("queue-gate", help="check stored seed-0 runs against the frozen seed-0 queue")
    gate.add_argument("--run", action="append", required=True, metavar="NAME=COMPLETIONS,REQUESTS")
    gate.add_argument("--manifest", type=Path, default=bench.LOG_DIR / bench.REQUESTS_MANIFEST)
    pool = commands.add_parser("pool", help="aggregate the seeds of each arm and contrast them pairwise")
    pool.add_argument("--arm", action="append", required=True, metavar="NAME=SEED0_DIR,SEED1_DIR,...")
    pool.add_argument("--contrast", action="append", default=[], metavar="ARM,BASE")
    for command in (serving, lengths, gate, pool):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    require_locked_math_grader()
    if args.command == "serving":
        result = score_serving(args.bench_dir, args.tag, bench.read_jsonl(args.suite))
    elif args.command == "queue-gate":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        result = {
            name: seed0_queue_gate(paths[0], paths[1], manifest) for name, paths in _named_paths(args.run).items()
        }
    elif args.command == "pool":
        arms = {name: score_seed_dirs(dirs, name) for name, dirs in _named_paths(args.arm).items()}
        result = pool_seed_records(arms, [tuple(pair.split(",")) for pair in args.contrast])
    else:
        result = score_lengths(args.eval_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
