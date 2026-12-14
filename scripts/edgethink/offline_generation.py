"""Requests for batched generation on a GPU, and what its completions are turned into. Everything here is CPU work.

    python scripts/edgethink/offline_generation.py requests-math --split reference/datasets/splits/train_math.jsonl \
        --out artifacts/generation/train_math/requests.jsonl --sanity-out artifacts/generation/sanity.json
    python scripts/edgethink/offline_generation.py math-rows --requests .../requests.jsonl \
        --completions .../completions.jsonl --out artifacts/training_sources/teacher_math/rows.jsonl
    python scripts/edgethink/offline_generation.py grpo-fixture --requests ... --completions ... --out ...

A request is ``{"id", "prompt", "prompt_tokens", "max_tokens", "seed", ...}``: the prompt is the rendered text of
the hub chat template with ``enable_thinking`` passed explicitly, made here with the real tokenizer, so the engine
is asked exactly what the tests tokenize. ``scripts/edgethink/modal_train_eval.py --job generate`` answers a file
of them with vLLM and writes one completion per line: ``{"id", "text", "num_tokens", "truncated", "token_ids"}``.

``requests-math``  one or more sampled completions for each problem of a math split, asked the way evaluation asks.
``math-rows``      teacher completions as chat rows for the training mix. A completion that hit the token limit or
                   failed is left out. Correctness is recorded per row and decides nothing: the rows are what the
                   teacher says, which is what distillation is to preserve.
``grpo-fixture``   rollout groups for ``train_grpo.py --path b``, one group per problem.

No sealed benchmark is read here: the math split is ``train_math`` (or ``dev_math``), built from DeepScaleR.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation import answers_match, extract_boxed_answer, parse_gemma4_thinking  # noqa: E402
from evaluation.gemma4_tokenizer import (  # noqa: E402
    GEMMA4_MODEL_ID,
    GEMMA4_MODEL_REVISION,
    assistant_message_from_generated,
    generated_roundtrips,
    load_gemma4_tokenizer,
    prompt_text,
)
from evaluation.prompting import math_messages  # noqa: E402

SEALED_NAMES = ("math500", "math-500", "aime")
TEACHER_SOURCE = f"teacher:{GEMMA4_MODEL_ID}@{GEMMA4_MODEL_REVISION[:8]}"
DEFAULT_MAX_TOKENS = 8192
SANITY_PROMPTS = (
    ("sanity/arithmetic", "What is 17 + 25? Reply with the number only.", "42"),
    ("sanity/capital", "What is the capital of France? Reply with one word.", "Paris"),
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def encode(tokenizer: Any, text: str) -> list[int]:
    """Token ids of rendered text, which already carries its special tokens."""
    if hasattr(tokenizer, "encode") and not hasattr(tokenizer, "backend_tokenizer"):
        return list(tokenizer.encode(text))
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def refuse_sealed(path: Path) -> None:
    lowered = path.as_posix().lower()
    if any(name in lowered for name in SEALED_NAMES):
        raise SystemExit(f"{path} looks like a sealed benchmark: no model output is generated on it here")


def request_seed(base: int, index: int, sample: int = 0) -> int:
    return base * 1_000_003 + index + 7919 * sample


def math_requests(
    problems: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    split: str,
    samples: int = 1,
    seed: int = 0,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    thinking: bool = True,
) -> list[dict[str, Any]]:
    requests = []
    for index, problem in enumerate(problems):
        messages = math_messages(problem["prompt"])
        prompt = prompt_text(tokenizer, messages, thinking=thinking)
        tokens = len(encode(tokenizer, prompt))
        key = problem.get("source_index", index)
        for sample in range(samples):
            requests.append(
                {
                    "id": f"{split}/{key}/s{sample}",
                    "group": f"{split}/{key}",
                    "prompt": prompt,
                    "prompt_tokens": tokens,
                    "max_tokens": max_tokens,
                    "seed": request_seed(seed, index, sample),
                    "thinking": thinking,
                    "messages": messages,
                    "problem": problem["prompt"],
                    "answer": problem["answer"],
                }
            )
    return requests


def sanity_requests(tokenizer: Any) -> list[dict[str, Any]]:
    """Two questions any working server answers, asked with thinking off, with their local token counts."""
    requests = []
    for request_id, question, expect in SANITY_PROMPTS:
        prompt = prompt_text(tokenizer, [{"role": "user", "content": question}], thinking=False)
        requests.append(
            {
                "id": request_id, "prompt": prompt, "prompt_tokens": len(encode(tokenizer, prompt)),
                "max_tokens": 64, "seed": 0, "expect": expect,
            }
        )
    return requests


def teacher_is_correct(text: str, gold: str) -> bool:
    """Graded as ``dev_math`` is graded: a thinking-compliant completion whose boxed answer matches."""
    parsed = parse_gemma4_thinking(text)
    boxed = extract_boxed_answer(parsed.answer_text) if parsed.compliant and parsed.answer_text else None
    return boxed is not None and bool(answers_match(boxed, str(gold)))


def _usable(completion: Optional[Mapping[str, Any]]) -> bool:
    return bool(completion) and "error" not in completion and not completion.get("truncated") and bool(
        str(completion.get("text", "")).strip()
    )


def math_rows(
    requests: Sequence[Mapping[str, Any]], completions: Sequence[Mapping[str, Any]], tokenizer: Any
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Teacher completions as chat rows, and what was left out and why."""
    by_id = {completion["id"]: completion for completion in completions}
    rows, left_out = [], defaultdict(int)
    correct = exact = with_ids = 0
    lengths = []
    for request in requests:
        completion = by_id.get(request["id"])
        if completion is None:
            left_out["no_completion"] += 1
        elif "error" in completion:
            left_out["request_failed"] += 1
        elif completion.get("truncated"):
            left_out["hit_token_limit"] += 1
        elif not str(completion.get("text", "")).strip():
            left_out["empty"] += 1
        if not _usable(completion):
            continue
        text = completion["text"]
        message = assistant_message_from_generated(text)
        is_correct = teacher_is_correct(text, request["answer"])
        sampled = completion.get("token_ids")
        roundtrip = generated_roundtrips(
            tokenizer, request["messages"], text, thinking=bool(request["thinking"]), sampled_ids=sampled
        )
        correct += is_correct
        exact += roundtrip
        with_ids += sampled is not None
        lengths.append(int(completion["num_tokens"]))
        rows.append(
            {
                "id": request["id"],
                "messages": [*request["messages"], message],
                "thinking": bool(request["thinking"]),
                "source": TEACHER_SOURCE,
                "license": "mit (prompts: agentica-org/DeepScaleR-Preview-Dataset); completions sampled here",
                "meta": {
                    "teacher_correct": is_correct,
                    "num_tokens": int(completion["num_tokens"]),
                    "renders_back_to_sampled_tokens": bool(roundtrip),
                    "compared_with_engine_token_ids": sampled is not None,
                },
            }
        )
    stats = {
        "requests": len(requests),
        "rows": len(rows),
        "left_out": dict(left_out),
        "teacher_accuracy_on_kept_rows": round(correct / len(rows), 4) if rows else None,
        "rows_rendering_back_to_sampled_tokens": exact,
        "rows_compared_with_engine_token_ids": with_ids,
        "completion_tokens_mean": round(statistics.mean(lengths), 1) if lengths else None,
        "completion_tokens_median": statistics.median(lengths) if lengths else None,
        "completion_tokens_max": max(lengths) if lengths else None,
    }
    return rows, stats


def rollout_groups(
    requests: Sequence[Mapping[str, Any]], completions: Sequence[Mapping[str, Any]], min_completions: int = 4
) -> list[dict[str, Any]]:
    """Groups for offline GRPO: every problem whose samples all came back. A sample that hit the limit stays in
    (it is a rollout, and the reward scores it); a failed request drops the whole group."""
    by_id = {completion["id"]: completion for completion in completions}
    grouped: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    for request in requests:
        completion = by_id.get(request["id"])
        if completion is not None and "error" not in completion:
            grouped[request["group"]].append((request, completion))
    expected = max((len(pairs) for pairs in grouped.values()), default=0)
    groups = []
    for group_id, pairs in grouped.items():
        if len(pairs) != expected or len(pairs) < min_completions:
            continue
        first = pairs[0][0]
        groups.append(
            {
                "id": group_id,
                "prompt": first["problem"],
                "messages": first["messages"],
                "answer": first["answer"],
                "completions": [
                    {
                        "text": completion["text"],
                        "num_tokens": int(completion["num_tokens"]),
                        "truncated": bool(completion.get("truncated")),
                    }
                    for _, completion in pairs
                ],
            }
        )
    return groups


def memory_probe_groups(
    requests: Sequence[Mapping[str, Any]],
    completions: Sequence[Mapping[str, Any]],
    *,
    groups: int = 3,
    group_size: int = 4,
    arm: str = "flagship",
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> list[dict[str, Any]]:
    """Groups for a peak-memory check of offline GRPO at the full completion length. NOT training data.

    Each group is one problem whose own sampled completion is correct and as long as any, followed by
    ``group_size - 1`` completions of OTHER problems that ran into the token limit. The borrowed completions do not
    answer the group's problem; they are there because they are exactly ``max_tokens`` long, and they earn no
    reward, so the group's rewards differ and Halo keeps it. Every row of such a group is close to the longest
    row a training run can hold, which is what the check needs and what no sampled group provides: one sample
    exists per problem. Each group says so in ``memory_probe_only``.
    """
    import train_grpo  # noqa: PLC0415 - the launcher holds the arms' rewards

    by_id = {completion["id"]: completion for completion in completions if "error" not in completion}
    owned, truncated = [], []
    for request in requests:
        completion = by_id.get(request["id"])
        if completion is None:
            continue
        record = {"text": completion["text"], "num_tokens": int(completion["num_tokens"]),
                  "truncated": bool(completion.get("truncated"))}
        if record["truncated"] and record["num_tokens"] >= max_tokens:
            truncated.append((request["id"], record))
        elif not record["truncated"]:
            owned.append((request, record))
    candidates = []
    for request, record in sorted(owned, key=lambda pair: (-pair[1]["num_tokens"], pair[0]["id"])):
        group = {"id": request["group"], "prompt": request["problem"], "messages": request["messages"],
                 "answer": request["answer"], "completions": [record]}
        if train_grpo.score_rollouts([group], arm)[0][0]["reward"] > 0:
            candidates.append(group)
        if len(candidates) == groups:
            break
    truncated.sort(key=lambda pair: pair[0])
    if len(candidates) < groups or len(truncated) < groups * (group_size - 1):
        raise ValueError("not enough long correct completions or completions at the token limit for the probe")
    probe = []
    for index, group in enumerate(candidates):
        borrowed = truncated[index * (group_size - 1) : (index + 1) * (group_size - 1)]
        probe.append({
            **group,
            "id": f"memory-probe/{group['id']}",
            "completions": [group["completions"][0], *(record for _, record in borrowed)],
            "memory_probe_only": "completions 2 onward were sampled for other problems; not training data",
            "borrowed_from": [request_id for request_id, _ in borrowed],
        })
    return probe


def groups_with_reward_spread(groups: Sequence[Mapping[str, Any]], arm: str) -> list[dict[str, Any]]:
    """The groups whose completions do not all earn the same reward under ``arm``. Halo's offline GRPO drops a
    group of equal rewards (``drop_degenerate_groups``) and refuses a split it leaves empty, so a fixture of a few
    groups keeps only these."""
    import train_grpo  # noqa: PLC0415 - the launcher holds the arms' rewards

    scored = train_grpo.score_rollouts(groups, arm)
    return [
        dict(group)
        for group, records in zip(groups, scored)
        if len({record["reward"] for record in records}) > 1
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("requests-math")
    make.add_argument("--split", type=Path, required=True, help="JSONL with prompt, answer, source_index")
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--sanity-out", type=Path, default=None)
    make.add_argument("--limit", type=int, default=None)
    make.add_argument("--offset", type=int, default=0)
    make.add_argument("--samples", type=int, default=1)
    make.add_argument("--seed", type=int, default=0)
    make.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    for name in ("math-rows", "grpo-fixture", "memory-probe"):
        sub = commands.add_parser(name)
        sub.add_argument("--requests", type=Path, required=True)
        sub.add_argument("--completions", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--stats", type=Path, default=None)
        if name == "grpo-fixture":
            sub.add_argument(
                "--reward-spread-for", choices=("control", "flagship"), default=None,
                help="keep only the groups whose rewards under this arm are not all equal",
            )  # fmt: skip
    args = parser.parse_args(argv)
    tokenizer = load_gemma4_tokenizer()

    if args.command == "requests-math":
        refuse_sealed(args.split)
        problems = read_jsonl(args.split)[args.offset :]
        problems = problems[: args.limit] if args.limit else problems
        requests = math_requests(
            problems,
            tokenizer,
            split=args.split.stem,
            samples=args.samples,
            seed=args.seed,
            max_tokens=args.max_tokens,
        )
        write_jsonl(args.out, requests)
        tokens = [request["prompt_tokens"] for request in requests]
        print(f"{len(requests)} requests for {len(problems)} problems -> {args.out}; "
              f"prompt tokens mean {statistics.mean(tokens):.1f}, max {max(tokens)}")
        if args.sanity_out is not None:
            args.sanity_out.parent.mkdir(parents=True, exist_ok=True)
            args.sanity_out.write_text(json.dumps(sanity_requests(tokenizer), indent=2) + "\n", encoding="utf-8")
            print(f"sanity prompts -> {args.sanity_out}")
        return 0

    requests, completions = read_jsonl(args.requests), read_jsonl(args.completions)
    if args.command == "math-rows":
        rows, stats = math_rows(requests, completions, tokenizer)
        write_jsonl(args.out, rows)
    elif args.command == "memory-probe":
        rows = memory_probe_groups(requests, completions)
        stats = {
            "groups": len(rows),
            "memory_probe_only": True,
            "completion_tokens": [[completion["num_tokens"] for completion in group["completions"]] for group in rows],
        }
        write_jsonl(args.out, rows)
    else:
        rows = rollout_groups(requests, completions)
        sampled = len(rows)
        if args.reward_spread_for is not None:
            rows = groups_with_reward_spread(rows, args.reward_spread_for)
        sizes = sorted({len(group["completions"]) for group in rows})
        stats = {"requests": len(requests), "groups_sampled": sampled, "groups": len(rows), "group_sizes": sizes,
                 "reward_spread_for": args.reward_spread_for}
        write_jsonl(args.out, rows)
    print(json.dumps(stats, indent=2))
    if args.stats is not None:
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        args.stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
