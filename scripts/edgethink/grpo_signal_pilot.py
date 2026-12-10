"""How much learning signal one round of offline GRPO would get: G sampled rollouts per math problem, both arms.

    python scripts/edgethink/grpo_signal_pilot.py requests --out artifacts/grpo_signal/requests.jsonl \
        --selection-out artifacts/grpo_signal/selection.json
    # ... answered on a GPU: hf_jobs_vllm.py --requests artifacts/grpo_signal/requests.jsonl ...
    python scripts/edgethink/grpo_signal_pilot.py report --requests ... --completions ... --job-record \
        logs/hf_vllm_<run>.json --out artifacts/grpo_signal/<run>/report.json

``requests`` draws problems from the whole verified math pool, the problems the BF16 teacher got wrong included:
the gold answer of the dataset is the ground truth and the teacher's answer is only recorded. Problems of the
held-out split, problems whose text is a ``dev_math`` item's, and gold answers the grader cannot read are left out.
No sealed benchmark is read here (the pool was deduplicated against them when it was built).

``report`` scores every rollout under both arms of ``train_grpo`` (``control``: correctness only; ``flagship``:
the correctness-gated length hinge), applies ``BatchScaledGroupAdvantages`` and says how many groups would carry a
gradient, how long the rollouts are, and what a larger round would take on the same GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import offline_generation  # noqa: E402
import train_grpo  # noqa: E402
import unboxed_answer_audit  # noqa: E402
from evaluation import answers_match  # noqa: E402
from objectives import DEFAULT_LENGTH_BUDGET_TOKENS  # noqa: E402

ARTIFACTS = REPO_ROOT / "artifacts"
POOL_REQUESTS = (
    ARTIFACTS / "generation" / "train_math" / "requests_all.jsonl",
    ARTIFACTS / "generation" / "onpolicy_v4" / "requests.jsonl",
)
MIX_DIR = ARTIFACTS / "training_mix" / "mix_75_25_v4"
RETENTION_REQUESTS = ARTIFACTS / "generation" / "retention" / "requests.jsonl"
SEED = 20261216
PROBLEMS = 100
ROLLOUTS = 8
ROUND_ONE_PROBLEMS = 2000
THOUGHT_OPEN = "<|channel>thought\n"
VERDICTS = ("correct", "incorrect", "no_training_row")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _problem_key(text: str) -> str:
    return " ".join(text.split()).lower()


def _user_text(prompt: str) -> str:
    """The user turn of a rendered retention prompt, without the closing instruction."""
    user = prompt.split("<|turn>user\n", 1)[-1].split("<turn|>", 1)[0]
    return user.split("\n\nPut your final answer in", 1)[0]


def problem_pool(
    pool_requests: Sequence[Sequence[Mapping[str, Any]]],
    mix_rows: Sequence[Mapping[str, Any]],
    held_out_ids: Sequence[str],
    dev_math: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Every math problem of the request files once, with the teacher's verdict on it, and what was left out.

    The verdict is that of the training row the teacher's completion became (``mix_rows``), or
    ``no_training_row`` when its completion hit the token limit or was unusable. ``dev_math`` holds the
    retention requests of that suite: a problem with an item's text or source index is left out.
    """
    verdicts = {}
    for row in mix_rows:
        correct = (row.get("meta") or {}).get("teacher_correct")
        if correct is not None and str(row["id"]).startswith("train_math"):
            verdicts[str(row["id"]).rsplit("/", 1)[0]] = "correct" if correct else "incorrect"
    held = {str(row_id).rsplit("/", 1)[0] for row_id in held_out_ids}
    dev_texts = {_problem_key(_user_text(str(row["prompt"]))) for row in dev_math}
    dev_indices = {str(row["id"]).rsplit("-", 1)[-1] for row in dev_math}
    pool: dict[str, dict[str, Any]] = {}
    left_out = {"held_out": 0, "same_text_as_a_dev_math_item": 0, "gold_not_readable": 0, "repeated_request": 0}
    for rows in pool_requests:
        for request in rows:
            group = str(request.get("group") or "")
            if not group.startswith("train_math") or request.get("category", "math") != "math":
                continue
            if group in pool:
                left_out["repeated_request"] += 1
                continue
            if group in held:
                left_out["held_out"] += 1
                continue
            if _problem_key(str(request["problem"])) in dev_texts or group.rsplit("/", 1)[-1] in dev_indices:
                left_out["same_text_as_a_dev_math_item"] += 1
                continue
            if not answers_match(str(request["answer"]), str(request["answer"])):
                left_out["gold_not_readable"] += 1
                continue
            pool[group] = {
                "group": group,
                "prompt": request["prompt"],
                "prompt_tokens": int(request["prompt_tokens"]),
                "messages": request["messages"],
                "problem": request["problem"],
                "answer": str(request["answer"]),
                "teacher": verdicts.get(group, "no_training_row"),
            }
    return [pool[group] for group in sorted(pool)], left_out


def rollout_requests(
    problems: Sequence[Mapping[str, Any]], *, rollouts: int = ROLLOUTS, seed: int = SEED, max_tokens: int = 8192
) -> list[dict[str, Any]]:
    """``rollouts`` requests per problem, each with its own seed (``offline_generation.request_seed``)."""
    return [
        {
            "id": f"{problem['group']}/g{sample}",
            "group": problem["group"],
            "prompt": problem["prompt"],
            "prompt_tokens": problem["prompt_tokens"],
            "max_tokens": max_tokens,
            "seed": offline_generation.request_seed(seed, index, sample),
            "thinking": True,
            "messages": problem["messages"],
            "problem": problem["problem"],
            "answer": problem["answer"],
            "teacher": problem["teacher"],
        }
        for index, problem in enumerate(problems)
        for sample in range(rollouts)
    ]


def _quantiles(values: Sequence[float]) -> dict[str, Optional[float]]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p90": None}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "p90": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
    }


def _breakdown(counts: Sequence[int], size: int) -> dict[str, int]:
    return {
        "all_wrong": sum(count == 0 for count in counts),
        "mixed": sum(0 < count < size for count in counts),
        "all_right": sum(count == size for count in counts),
    }


def signal_report(
    requests: Sequence[Mapping[str, Any]], completions: Sequence[Mapping[str, Any]],
    job: Optional[Mapping[str, Any]] = None, *, round_one_problems: int = ROUND_ONE_PROBLEMS,
) -> dict[str, Any]:
    """Pass rates, group breakdowns, both arms' advantages, lengths and the cost of a round of
    ``round_one_problems`` problems at the same group size, from the throughput in ``job`` (an
    ``hf_jobs_vllm.py`` record)."""
    groups = offline_generation.rollout_groups(requests, completions, min_completions=train_grpo.MIN_NUM_GENERATIONS)
    if not groups:
        raise ValueError("no complete group: every problem lost a rollout")
    size = len(groups[0]["completions"])
    teacher = {request["group"]: request.get("teacher", "no_training_row") for request in requests}
    arms = {arm: train_grpo.score_rollouts(groups, arm) for arm in train_grpo.ARMS}
    strict, relaxed, lengths = [], [], {"all": [], "correct": [], "incorrect": []}
    stutters = truncated = 0
    for group, records in zip(groups, arms["control"]):
        flags, loose = [], []
        for completion, record in zip(group["completions"], records):
            text = str(completion["text"])
            right = bool(record["is_correct"] and record["valid_format"])
            unboxed = not record["valid_format"] and not completion["truncated"]
            flags.append(right)
            loose.append(right or (unboxed and unboxed_answer_audit.relaxed_match(text, group["answer"]) is not None))
            tokens = int(completion["num_tokens"])
            lengths["all"].append(tokens)
            lengths["correct" if right else "incorrect"].append(tokens)
            stutters += text.startswith(THOUGHT_OPEN + THOUGHT_OPEN)
            truncated += bool(completion["truncated"])
        strict.append(flags)
        relaxed.append(loose)
    completions_total = sum(len(flags) for flags in strict)
    arm_reports = {}
    for arm, scored in arms.items():
        rewards = [[float(record["reward"]) for record in records] for records in scored]
        scale = train_grpo.BatchScaledGroupAdvantages.from_reward_groups(rewards)
        spread_groups = sum(max(group) != min(group) for group in rewards)  # (r - mean) / divisor is 0 otherwise
        spreads = [statistics.pstdev(group) for group in rewards]
        wrong_rewards = [
            float(record["reward"]) for records in scored for record in records
            if not (record["is_correct"] and record["valid_format"])
        ]
        arm_reports[arm] = {
            "groups_with_a_nonzero_advantage": spread_groups,
            "share_of_groups_with_a_nonzero_advantage": spread_groups / len(groups),
            "batch_reward_std": scale.batch_std,
            "advantage_divisor": scale.divisor,
            "group_reward_std": {**_quantiles(spreads), "zero": sum(spread == 0.0 for spread in spreads)},
            "mean_reward": statistics.fmean(value for group in rewards for value in group),
            "largest_reward_of_a_wrong_completion": max(wrong_rewards, default=None),
            "readiness": train_grpo.readiness_from_rollouts(groups, arm),
        }
    correct_lengths = lengths["correct"]
    by_teacher = {}
    for verdict in VERDICTS:
        chosen = [flags for group, flags in zip(groups, strict) if teacher.get(group["id"]) == verdict]
        by_teacher[verdict] = {
            "problems": len(chosen),
            "pass_at_1": sum(map(sum, chosen)) / (len(chosen) * size) if chosen else None,
            "pass_at_k": sum(any(flags) for flags in chosen) / len(chosen) if chosen else None,
        }
    report = {
        "problems": len(groups),
        "group_size": size,
        "completions": completions_total,
        "pass_at_1": {"strict": sum(map(sum, strict)) / completions_total,
                      "relaxed": sum(map(sum, relaxed)) / completions_total},
        "pass_at_k": {"strict": sum(any(flags) for flags in strict) / len(groups),
                      "relaxed": sum(any(flags) for flags in relaxed) / len(groups)},
        "groups": {"strict": _breakdown([sum(flags) for flags in strict], size),
                   "relaxed": _breakdown([sum(flags) for flags in relaxed], size)},
        "by_teacher_verdict": by_teacher,
        "arms": arm_reports,
        "tokens": {key: _quantiles(values) for key, values in lengths.items()},
        "share_of_correct_longer_than_budget": (
            sum(tokens > DEFAULT_LENGTH_BUDGET_TOKENS for tokens in correct_lengths) / len(correct_lengths)
            if correct_lengths else None
        ),
        "length_budget": DEFAULT_LENGTH_BUDGET_TOKENS,
        "truncation_rate": truncated / completions_total,
        "thought_opened_twice_in_a_row": stutters,
    }
    summary, cost = (job or {}).get("summary") or {}, (job or {}).get("cost") or {}
    if summary.get("tokens_per_second") and cost.get("running_seconds") and cost.get("dollars_per_hour"):
        rate = float(summary["tokens_per_second"])
        tokens = sum(lengths["all"])
        generation = float(summary.get("generation_seconds") or tokens / rate)
        setup = float(cost["running_seconds"]) - generation
        rollouts = round_one_problems * size
        seconds = setup + rollouts * statistics.fmean(lengths["all"]) / rate
        report["throughput"] = {
            "tokens_per_second": rate,
            "completion_tokens": tokens,
            "running_seconds": float(cost["running_seconds"]),
            "seconds_outside_generation": setup,
            "dollars": float(cost["dollars"]),
            "dollars_per_hour": float(cost["dollars_per_hour"]),
            "flavor": cost.get("flavor"),
        }
        report["projection"] = {
            "problems": round_one_problems,
            "rollouts": rollouts,
            "assumes": "the same GPU, server settings and concurrency, and this pilot's mean completion length",
            "seconds": seconds,
            "hours": seconds / 3600,
            "dollars": seconds / 3600 * float(cost["dollars_per_hour"]),
        }
    return report


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("requests")
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--selection-out", type=Path, required=True)
    make.add_argument("--problems", type=int, default=PROBLEMS)
    make.add_argument("--rollouts", type=int, default=ROLLOUTS)
    make.add_argument("--seed", type=int, default=SEED)
    score = commands.add_parser("report")
    score.add_argument("--requests", type=Path, required=True)
    score.add_argument("--completions", type=Path, required=True)
    score.add_argument("--job-record", type=Path, default=None)
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "requests":
        retention = read_jsonl(RETENTION_REQUESTS)
        pool, left_out = problem_pool(
            [read_jsonl(path) for path in POOL_REQUESTS],
            read_jsonl(MIX_DIR / "mix_rows.jsonl"),
            [row["id"] for row in read_jsonl(MIX_DIR / "heldout.jsonl")],
            [row for row in retention if row["id"].startswith("dev_math::")],
        )
        chosen = random.Random(args.seed).sample(pool, args.problems)
        rows = rollout_requests(chosen, rollouts=args.rollouts, seed=args.seed)
        offline_generation.write_jsonl(args.out, rows)
        selection = {
            "seed": args.seed,
            "sampling": "random.Random(seed).sample of the pool sorted by group id",
            "pool_files": {str(path.relative_to(REPO_ROOT)): _sha256(path) for path in POOL_REQUESTS},
            "pool": len(pool),
            "pool_by_teacher_verdict": {
                verdict: sum(problem["teacher"] == verdict for problem in pool) for verdict in VERDICTS
            },
            "left_out": left_out,
            "problems": len(chosen),
            "chosen_by_teacher_verdict": {
                verdict: sum(problem["teacher"] == verdict for problem in chosen) for verdict in VERDICTS
            },
            "rollouts_per_problem": args.rollouts,
            "groups": [problem["group"] for problem in chosen],
            "requests_sha256": _sha256(args.out),
            "ground_truth": "the dataset's gold answer; the teacher's answer is recorded as a verdict only",
        }
        args.selection_out.parent.mkdir(parents=True, exist_ok=True)
        args.selection_out.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in selection.items() if key != "groups"}, indent=2))
        return 0

    job = json.loads(args.job_record.read_text(encoding="utf-8")) if args.job_record else None
    report = signal_report(read_jsonl(args.requests), read_jsonl(args.completions), job)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    brief = {key: value for key, value in report.items() if key not in ("arms",)}
    brief["arms"] = {arm: {k: v for k, v in body.items() if k != "readiness"} for arm, body in report["arms"].items()}
    print(json.dumps(brief, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
