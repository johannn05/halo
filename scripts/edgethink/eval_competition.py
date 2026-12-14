"""Score a model on math over three seeds with one command.

    python scripts/edgethink/eval_competition.py --model <hub id or checkpoint> --fresh-count 300 --fresh-seed 20261210
    python scripts/edgethink/eval_competition.py --model <checkpoint> --w3-grid --benchmark both --sealed-ok \
        --baseline-completions /tmp/edgethink_eval/base/completions.jsonl
    python scripts/edgethink/eval_competition.py --cpu-toy --fresh-count 60         # mock backend, no model

It runs on what the Halo 1.3.0 image ships, needs no token, and reads public data only: MATH-500 from the Hub at
a pinned revision, and fresh problems generated on the spot by ``evaluation.fresh_math_generator``, whose answers
are computed and verified, not written by a model. Outputs go outside the repository tree.

Each seed generates one completion per problem. Reported over all problems and seeds:

* ``pass_at_1``: the share of completions that are correct and well-formed (a boxed answer after the thought closer);
* **correct completion within token budget** at 512, 1,024, 2,048, 4,096 and 8,192 tokens: a completion counts when
  it is correct and used at most that many tokens. The numbers are derived from archived natural completions; they
  are not the accuracy of a model prompted or truncated to the budget. Both statements are stamped on the result;
* ``tokens_per_correct``: all generated tokens, failures included, over the number of correct completions
  (``null`` when nothing is correct);
* ``valid_format_rate`` and ``truncation_rate``.

With ``--baseline-completions`` (the ``completions.jsonl`` of an earlier run on the same problems) every budget
also gets a paired bootstrap interval for the difference.

MATH-500 is the sealed benchmark of the project. ``--benchmark math500`` and ``both`` refuse to run without
``--sealed-ok``, which is to be passed only after the checkpoints and this code are frozen.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation import (  # noqa: E402
    active_math_grader_backend,
    compute_budget_frontier,
    compute_cost_per_correct,
    score_dev_math,
)
from evaluation.fresh_math_generator import generate_fresh_problems  # noqa: E402
from evaluation.generation import GenerationRequest, GenerationSettings, build_backend, render_prompt  # noqa: E402
from evaluation.prompting import math_messages  # noqa: E402
from evaluation.stats import (  # noqa: E402
    BUDGET_FRONTIER_DISCLOSURE,
    BUDGET_FRONTIER_METRIC_LABEL,
    BUDGET_FRONTIER_TOKENS,
)

FRONTIER_LABEL = BUDGET_FRONTIER_METRIC_LABEL
MATH500 = {
    "repo_id": "HuggingFaceH4/MATH-500",
    "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    "filename": "test.jsonl",
    "num_rows": 500,
}
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_FRESH_SEED = 20261210
SEALED_REFUSAL = (
    "MATH-500 is the sealed benchmark: no completion is generated on it before the checkpoints, the decode settings "
    "and the analysis code are frozen. Pass --sealed-ok once they are, or use --benchmark fresh."
)


def default_out_dir(label: str) -> Path:
    return Path(tempfile.gettempdir()) / "edgethink_eval" / label


def require_outside_repo(path: Path) -> Path:
    resolved = path.resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise SystemExit(f"--out {path} is inside the repository; evaluation outputs are written outside the tree")
    return resolved


def load_math500(path: Optional[Path], download: bool) -> list[dict[str, Any]]:
    """MATH-500 as ``{"id", "problem", "answer"}``. Public, pinned, fetched without a token when asked to."""
    if path is None:
        if not download:
            raise SystemExit("give --math500-jsonl, or --download-math500 to fetch the pinned public file")
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        path = Path(
            hf_hub_download(
                MATH500["repo_id"], MATH500["filename"], repo_type="dataset", revision=MATH500["revision"], token=False
            )
        )
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if len(rows) != MATH500["num_rows"]:
        raise SystemExit(f"{path} holds {len(rows)} rows, expected the {MATH500['num_rows']} of MATH-500")
    return [
        {"id": f"math500-{row.get('unique_id', index)}", "problem": row["problem"], "answer": str(row["answer"])}
        for index, row in enumerate(rows)
    ]


def fresh_problems(count: int, seed: int) -> list[dict[str, Any]]:
    return [
        {"id": p["id"], "problem": p["prompt"], "answer": p["answer"], "family": p["family"]}
        for p in generate_fresh_problems(count, seed)
    ]


def generate_all(
    backend: Any, problems: Sequence[Mapping[str, Any]], seeds: Sequence[int], max_new_tokens: int
) -> list[dict[str, Any]]:
    """One completion per problem and seed, graded. Rows are in (seed, problem) order."""
    requests = [
        GenerationRequest(
            id=problem["id"],
            messages=math_messages(problem["problem"]),
            thinking=True,
            meta={"kind": "math", "answer": problem["answer"]},
        )
        for problem in problems
    ]
    items = [{"id": problem["id"], "answer": problem["answer"]} for problem in problems]
    rows = []
    for seed in seeds:
        completions = backend.generate(requests, GenerationSettings(max_new_tokens=max_new_tokens, seed=seed))
        if [c["id"] for c in completions] != [r.id for r in requests]:
            raise RuntimeError("the backend returned completions out of order or incomplete")
        graded = score_dev_math(items, completions, enforce_size=False)["items"]
        for completion, grade in zip(completions, graded):
            rows.append(
                {
                    "id": completion["id"],
                    "seed": seed,
                    "text": completion["text"],
                    "num_tokens": completion["num_tokens"],
                    "truncated": bool(completion["truncated"]),
                    "correct": bool(grade["correct"]),
                    "valid_format": bool(grade["valid_format"]),
                }
            )
    return rows


def rollout_groups(
    problems: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], backend: Any
) -> list[dict[str, Any]]:
    """One group per problem with its completions over the seeds: the input of ``train_grpo.py``'s readiness gate
    and offline path. ``prompt`` is the chat-template rendering when the backend has a tokenizer
    (``prompt_is_rendered``), and the bare user message otherwise."""
    by_problem: dict[str, list[dict[str, Any]]] = {problem["id"]: [] for problem in problems}
    for row in rows:
        by_problem[row["id"]].append({key: row[key] for key in ("seed", "text", "num_tokens", "truncated")})
    tokenizer = getattr(backend, "tokenizer", None)
    groups = []
    for problem in problems:
        messages = math_messages(problem["problem"])
        if tokenizer is not None:
            prompt = render_prompt(tokenizer, GenerationRequest(id=problem["id"], messages=messages, thinking=True))
        else:
            prompt = messages[0]["content"]
        groups.append(
            {
                "id": problem["id"],
                "prompt": prompt,
                "prompt_is_rendered": tokenizer is not None,
                "answer": problem["answer"],
                "completions": by_problem[problem["id"]],
            }
        )
    return groups


def as_matrix(rows: Sequence[Mapping[str, Any]], problem_ids: Sequence[str], key: str) -> list[list[Any]]:
    """``[problems, seeds]`` values of ``key``, problems in the given order and seeds in ascending order."""
    seeds = sorted({row["seed"] for row in rows})
    table = {(row["id"], row["seed"]): row[key] for row in rows}
    missing = [(pid, seed) for pid in problem_ids for seed in seeds if (pid, seed) not in table]
    if missing:
        raise ValueError(f"{len(missing)} (problem, seed) completions are missing, e.g. {missing[0]}")
    return [[table[(pid, seed)] for seed in seeds] for pid in problem_ids]


def summarize(
    rows: Sequence[Mapping[str, Any]],
    problem_ids: Sequence[str],
    *,
    baseline_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    bootstrap_seed: int = 0,
) -> dict[str, Any]:
    correct = as_matrix(rows, problem_ids, "correct")
    tokens = as_matrix(rows, problem_ids, "num_tokens")
    seeds = sorted({row["seed"] for row in rows})
    per_seed = [sum(row[i] for row in correct) / len(correct) for i in range(len(seeds))]
    flat_correct = [value for row in correct for value in row]
    flat_tokens = [value for row in tokens for value in row]
    num_correct = sum(flat_correct)

    baseline_args: dict[str, Any] = {}
    if baseline_rows is not None:
        baseline_args = {
            "baseline_correct": as_matrix(baseline_rows, problem_ids, "correct"),
            "baseline_tokens": as_matrix(baseline_rows, problem_ids, "num_tokens"),
        }
    frontier = compute_budget_frontier(correct, tokens, seed=bootstrap_seed, **baseline_args)
    # Stated here as well, so that no copy of this block travels without the label and the disclosure.
    frontier["metric_label"] = FRONTIER_LABEL
    frontier["disclosure"] = BUDGET_FRONTIER_DISCLOSURE
    unbounded = None
    if baseline_rows is not None:
        ceiling = int(max(max(flat_tokens), max(v for r in baseline_args["baseline_tokens"] for v in r), 1))
        unbounded = compute_budget_frontier(correct, tokens, budgets=[ceiling], seed=bootstrap_seed, **baseline_args)
    return {
        "num_problems": len(problem_ids),
        "seeds": seeds,
        "num_completions": len(flat_correct),
        "pass_at_1": num_correct / len(flat_correct),
        "pass_at_1_per_seed": per_seed,
        "pass_at_1_seed_std": statistics.pstdev(per_seed) if len(per_seed) > 1 else 0.0,
        "num_correct": int(num_correct),
        "tokens_per_correct": compute_cost_per_correct(flat_tokens, flat_correct) if num_correct else None,
        "tokens_per_correct_definition": (
            "all generated tokens, failures included, over the number of correct completions"
        ),
        "mean_tokens": sum(flat_tokens) / len(flat_tokens),
        "valid_format_rate": sum(row["valid_format"] for row in rows) / len(rows),
        "truncation_rate": sum(row["truncated"] for row in rows) / len(rows),
        "budget_frontier": frontier,
        "pass_at_1_vs_baseline": unbounded,
    }


def _budget_entries(frontier: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """One entry per token budget, in increasing order of the budget."""
    return list(frontier["frontier"])


def submission_snippet(
    summary: Mapping[str, Any], *, benchmark: str, conditions: str, baseline: Optional[float]
) -> str:
    """Section 3 of ``competition/submission.yaml``, ready to paste. Nothing is written to the manifest."""

    def number(value: Any) -> str:
        return "null" if value is None else f"{value:.4f}"

    lines = [
        "result:",
        f'  metric: "Pass@1 on {benchmark}"',
        '  unit: "fraction of completions correct"',
        f"  baseline: {number(baseline)}",
        f"  value: {number(summary['pass_at_1'])}",
        f"  repeats: {len(summary['seeds'])}",
        f"  seed: {summary['seeds'][0]}",
        f'  conditions: "{conditions}"',
        "  points:",
    ]
    for entry in _budget_entries(summary["budget_frontier"]):
        budget = entry["budget_tokens"]
        value = entry.get("within_budget_correct_rate")
        base = entry.get("baseline_within_budget_correct_rate")
        label = f"correct completion within {budget} tokens (archived natural completions)"
        lines.append(f'    - {{label: "{label}", baseline: {number(base)}, value: {number(value)}}}')
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None, help="Hub id or local checkpoint")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--vllm-url", default=None)
    parser.add_argument("--w3-grid", action="store_true", help="fake-quantize the decoder linears to W3 first")
    parser.add_argument("--cpu-toy", action="store_true", help="mock backend, no model")
    parser.add_argument("--toy-skill", type=float, default=0.75)
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--benchmark", choices=("fresh", "math500", "both"), default="fresh")
    parser.add_argument("--sealed-ok", action="store_true", help="the freeze has happened: MATH-500 may be scored")
    parser.add_argument("--math500-jsonl", type=Path, default=None)
    parser.add_argument("--download-math500", action="store_true")
    parser.add_argument("--fresh-count", type=int, default=300)
    parser.add_argument("--fresh-seed", type=int, default=DEFAULT_FRESH_SEED)
    parser.add_argument("--max-new-tokens", type=int, default=max(BUDGET_FRONTIER_TOKENS))
    parser.add_argument("--baseline-completions", type=Path, default=None)
    parser.add_argument("--label", default="model")
    parser.add_argument("--out", type=Path, default=None, help="output directory outside the repository")
    args = parser.parse_args(argv)

    seeds = [int(seed) for seed in args.seeds.split(",") if seed.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        raise SystemExit("--seeds needs distinct integers, e.g. 0,1,2")
    if args.benchmark in ("math500", "both") and not args.sealed_ok:
        raise SystemExit(SEALED_REFUSAL)
    out_dir = require_outside_repo(args.out or default_out_dir(args.label))

    problems: list[dict[str, Any]] = []
    parts = []
    if args.benchmark in ("fresh", "both"):
        problems += fresh_problems(args.fresh_count, args.fresh_seed)
        parts.append(f"{args.fresh_count} fresh problems (generator seed {args.fresh_seed})")
    if args.benchmark in ("math500", "both"):
        problems += load_math500(args.math500_jsonl, args.download_math500)
        parts.append("MATH-500")
    if not problems:
        raise SystemExit("no problems to score")
    problem_ids = [problem["id"] for problem in problems]

    backend = build_backend(
        cpu_toy=args.cpu_toy,
        model=args.model,
        vllm_url=args.vllm_url,
        revision=args.revision,
        w3_grid=args.w3_grid,
        toy_skill=args.toy_skill,
    )
    started = time.monotonic()
    rows = generate_all(backend, problems, seeds, args.max_new_tokens)
    baseline_rows = None
    if args.baseline_completions is not None:
        with open(args.baseline_completions, encoding="utf-8") as handle:
            baseline_rows = [json.loads(line) for line in handle if line.strip()]
    summary = summarize(rows, problem_ids, baseline_rows=baseline_rows)
    is_mock = getattr(backend, "name", "") == "cpu-toy"
    settings = GenerationSettings(max_new_tokens=args.max_new_tokens, seed=seeds[0])
    summary |= {
        "label": args.label,
        "benchmark": " + ".join(parts),
        "backend": getattr(backend, "name", type(backend).__name__),
        "is_mock_backend": is_mock,
        "w3_grid": bool(args.w3_grid),
        "settings": {k: v for k, v in asdict(settings).items() if k != "seed"},
        "math_grader_backend": active_math_grader_backend(),
        "families": sorted({p["family"] for p in problems if "family" in p}),
        "seconds": round(time.monotonic() - started, 2),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "completions.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out_dir / "rollouts.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for group in rollout_groups(problems, rows, backend):
            handle.write(json.dumps(group, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    mock_note = " (MOCK BACKEND: no model was scored)" if is_mock else ""
    print(f"{args.label} on {summary['benchmark']}, seeds {seeds}{mock_note}")
    print(f"  Pass@1 {summary['pass_at_1']:.4f} (per seed {[round(v, 4) for v in summary['pass_at_1_per_seed']]})")
    cost = summary["tokens_per_correct"]
    print(
        f"  tokens/correct {'null' if cost is None else round(cost, 1)}, "
        f"valid format {summary['valid_format_rate']:.4f}, truncated {summary['truncation_rate']:.4f}"
    )
    print(f"  {FRONTIER_LABEL} ({BUDGET_FRONTIER_DISCLOSURE}):")
    for entry in _budget_entries(summary["budget_frontier"]):
        print(f"    <= {entry['budget_tokens']} tokens: {entry['within_budget_correct_rate']:.4f}")
    baseline_value = None
    if baseline_rows is not None:
        baseline_value = sum(row["correct"] for row in baseline_rows) / len(baseline_rows)
    conditions = (
        f"{summary['benchmark']}; one completion per problem and seed; temperature {settings.temperature}, "
        f"top-p {settings.top_p}, top-k {settings.top_k}, max {settings.max_new_tokens} new tokens; "
        f"grader {summary['math_grader_backend']}"
    )
    print("\n# competition/submission.yaml, section 3 (paste by hand; nothing was written to the manifest)")
    print(submission_snippet(summary, benchmark=summary["benchmark"], conditions=conditions, baseline=baseline_value))
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
