#!/usr/bin/env python3
"""Non-math training pools made of the BF16 teacher's own completions (the on-policy pools of ``mix_75_25_v3``).

    python scripts/edgethink/onpolicy_pools.py requests --pools artifacts/training_sources/pools \\
        --out artifacts/generation/onpolicy_v3/requests.jsonl
    # ... answered on a GPU: modal_train_eval.py --job generate ...
    python scripts/edgethink/onpolicy_pools.py rows --pools artifacts/training_sources/pools \\
        --requests artifacts/generation/onpolicy_v3/requests.jsonl \\
        --completions artifacts/generation/onpolicy_v3/completions.jsonl \\
        --out-dir artifacts/training_sources/pools_v3

Why: ``mix_75_25_v2`` rendered the dataset answers of its tool, instruction and QA rows under a thinking-on prompt
with no thought. The teacher opens a thought there, so the student was taught to open one and never shown what
follows; after 250 steps it re-opened the channel on 113 of 160 BFCL prompts. Here every non-math row is a prompt
of the deduplicated pools answered by the teacher itself, in the thinking mode the row is rendered in.

``requests`` takes the first user turn of pool rows, chosen by seed and row id: instruction following and general
QA in both thinking modes (disjoint prompts), tool calling with its declared tools and thinking on.

``rows`` keeps a completion only when

* it finished inside the token limit and is not empty;
* thinking on: it opens the thought channel once, closes it once, and the thought is not empty;
  thinking off: it holds no channel token at all;
* a tool call in it is in Gemma 4's native form and parses, and it is the only one of its turn; an instruction
  or QA answer holds none;
* the row built from it, rendered as Halo renders it under the pinned training template, is token for token the
  prompt followed by the tokens the engine sampled. One exception, counted apart: the teacher ends a turn that
  makes a tool call on ``<eos>``, and the chat template writes ``<|tool_response>`` after a call. Such a row is
  kept when it is identical up to that last token. Nothing predicts from the last token of a row, and what the
  student is taught to predict after ``<tool_call|>`` is the teacher's distribution there, whatever the row holds.

The math pool is copied with the rows whose completion carries no thought left out: a thinking-on row without a
thought is what this version removes. Nothing here reads a sealed benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import offline_generation as generation  # noqa: E402
from evaluation.gemma4_tokenizer import (  # noqa: E402
    BOS,
    CHANNEL_END,
    CHANNEL_START,
    EDGETHINK_TRAIN_TEMPLATE,
    EOS,
    THOUGHT_PREFIX,
    TURN_END,
    compile_chat_template,
    load_gemma4_tokenizer,
    prompt_text,
    training_messages,
)
from evaluation.general_retention import parse_gemma4_tool_calls  # noqa: E402

TOOL_CALL_START, TOOL_CALL_END, TOOL_RESPONSE_START = "<|tool_call>", "<tool_call|>", "<|tool_response>"
MAX_NEW_TOKENS = 4096
DEFAULT_SEED = 20261203
# (category, thinking) -> number of prompts; None takes every distinct prompt of the pool.
DEFAULT_PLAN: dict[tuple[str, bool], Optional[int]] = {
    ("instruction_following", True): 1200,
    ("instruction_following", False): 1600,
    ("general_qa", True): 800,
    ("general_qa", False): 1200,
    ("tool_calling", True): None,
}


# mix_75_25_v4: prompts not used for v3. Thinking-off turns are less than half as long as thinking-on ones, so
# the off halves take more prompts to hold half of a category's tokens.
V3_PROMPTS_USED = {"instruction_following": 2800, "general_qa": 2000}
V4_PLAN: dict[tuple[str, bool], Optional[int]] = {
    ("instruction_following", True): 800,
    ("instruction_following", False): 2200,
    ("general_qa", True): 600,
    ("general_qa", False): 1200,
}
V4_FRESH_MATH = 4200
V4_MATH_SPLIT = "train_math_v4"
V4_INDEX_OFFSET = 100_000
V4_TOOL_COPIES = 2


def fresh_math_problems(count: int = V4_FRESH_MATH) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Math problems of the DeepScaleR source that are in no existing split, in the frozen shuffle order.

    ``build_dataset_splits.py`` shuffles the source once and takes its first deduplicated survivors as ``dev_math``
    and ``train_math``. This walks the same order, leaves out every problem of those two splits, and deduplicates
    the rest against the sealed benchmarks, ``dev_math`` and ``train_math`` by the same procedure. Only prompts
    are compared; no benchmark is scored. The mixer checks the finished rows against all six evaluation splits again.
    """
    import random  # noqa: PLC0415

    import build_dataset_splits as splits  # noqa: PLC0415

    data_dir = REPO_ROOT / "reference" / "datasets"
    rows = {name: splits.load_rows(data_dir / name / spec[2]) for name, spec in splits.SOURCES.items()}
    sealed = {
        benchmark: [str(row["problem"]) for name in names for row in rows[name]]
        for benchmark, names in splits.SEALED_SOURCES.items()
    }
    existing = {
        name: generation.read_jsonl(data_dir / "splits" / f"{name}.jsonl") for name in ("dev_math", "train_math")
    }
    used = {record["source_index"] for records in existing.values() for record in records}
    candidates = [
        {"source_index": index, "prompt": str(row["problem"]), "answer": str(row["answer"])}
        for index, row in enumerate(rows[splits.CANDIDATE_SOURCE])
        if str(row["problem"]).strip() and str(row["answer"]).strip()
    ]
    random.Random(splits.SPLIT_SEED).shuffle(candidates)
    unused = [candidate for candidate in candidates if candidate["source_index"] not in used]
    references = {**sealed, **{name: [record["prompt"] for record in records] for name, records in existing.items()}}
    kept, selection = splits.deduplicate_against_sealed(unused, references, max_keep=count)
    if len(kept) != count:
        raise ValueError(f"only {len(kept)} fresh math problems survive deduplication; {count} were asked")
    report = {
        "source": splits.SOURCES[splits.CANDIDATE_SOURCE][0] + "@" + splits.SOURCES[splits.CANDIDATE_SOURCE][1],
        "candidates_not_in_dev_math_or_train_math": len(unused),
        "kept": len(kept),
        "removed_as_overlapping": selection.get("num_removed"),
        "deduplicated_against": sorted(references),
    }
    return kept, report


def first_turn(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The messages before the first assistant turn, with the keys a prompt needs."""
    prompt = []
    for message in row["messages"]:
        if message["role"] == "assistant":
            break
        prompt.append({"role": message["role"], "content": message["content"]})
    if not prompt or prompt[-1]["role"] != "user":
        raise ValueError(f"row {row['id']!r} does not start with a user turn")
    return prompt


def ranked(rows: Sequence[Mapping[str, Any]], seed: int) -> list[Mapping[str, Any]]:
    return sorted(rows, key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode("utf-8")).hexdigest())


def build_requests(
    pools: Mapping[str, Sequence[Mapping[str, Any]]],
    tokenizer: Any,
    *,
    plan: Mapping[tuple[str, bool], Optional[int]] = DEFAULT_PLAN,
    seed: int = DEFAULT_SEED,
    max_tokens: int = MAX_NEW_TOKENS,
    skip: Optional[Mapping[str, int]] = None,
    index_offset: int = 0,
) -> list[dict[str, Any]]:
    """One request per chosen prompt. A prompt is used once: the thinking-on and thinking-off halves of a category
    are disjoint, and two pool rows with the same first turn and tools give one request. ``skip`` leaves out the
    first prompts of a category's ranking (those an earlier mix used, with the same ``seed``); ``index_offset``
    keeps the sampling seeds of a later batch apart from the earlier one's."""
    requests: list[dict[str, Any]] = []
    for category in sorted({category for category, _ in plan}):
        seen: set[str] = set()
        distinct = []
        for row in ranked(pools[category], seed):
            messages = first_turn(row)
            key = json.dumps([messages, row.get("tools")], sort_keys=True, ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                distinct.append((row, messages))
        offset = int((skip or {}).get(category, 0))
        for thinking in (True, False):
            if (category, thinking) not in plan:
                continue
            count = plan[(category, thinking)]
            chosen = distinct[offset:] if count is None else distinct[offset : offset + count]
            if count is not None and len(chosen) < count:
                raise ValueError(f"{category}: {count} prompts asked with thinking={thinking}, {len(chosen)} left")
            offset += len(chosen)
            for row, messages in chosen:
                tools = list(row["tools"]) if row.get("tools") else None
                prompt = prompt_text(tokenizer, messages, thinking=thinking, tools=tools)
                index = len(requests)
                requests.append(
                    {
                        "id": f"{row['id']}/{'on' if thinking else 'off'}",
                        "category": category,
                        "prompt": prompt,
                        "prompt_tokens": len(generation.encode(tokenizer, prompt)),
                        "max_tokens": max_tokens,
                        "seed": generation.request_seed(seed, index + index_offset),
                        "thinking": thinking,
                        "messages": messages,
                        "tools": tools,
                        "source": row.get("source"),
                        "license": row.get("license"),
                    }
                )
    return requests


def assistant_message(text: str, thinking: bool, allow_tool_calls: bool) -> tuple[Optional[dict[str, Any]], str]:
    """The assistant message a completion becomes, or ``None`` and why it is left out."""
    body = text[: -len(TURN_END)] if text.endswith(TURN_END) else text
    thought: Optional[str] = None
    if thinking:
        if not body.startswith(THOUGHT_PREFIX):
            return None, "thinking on: no thought channel"
        if body.count(CHANNEL_START) != 1 or body.count(CHANNEL_END) != 1:
            return None, "thinking on: repeated or unclosed thought markers"
        thought, body = body[len(THOUGHT_PREFIX) :].split(CHANNEL_END, 1)
        if not thought.strip():
            return None, "thinking on: empty thought"
    elif CHANNEL_START in body or CHANNEL_END in body:
        return None, "thinking off: a channel token in the answer"
    message: dict[str, Any] = {"role": "assistant", "content": body}
    if thought is not None:
        message["reasoning_content"] = thought
    if TOOL_CALL_START in body or TOOL_CALL_END in body:
        if not allow_tool_calls:
            return None, "a tool call where no tool is declared"
        if body.endswith(TOOL_RESPONSE_START):
            body = body[: -len(TOOL_RESPONSE_START)]
        parsed = parse_gemma4_tool_calls(body)
        if parsed.malformed or not parsed.native_format or not parsed.calls:
            return None, "tool call not in native form"
        if len(parsed.calls) > 1:
            # The rendered mask check wants each call followed by its response; parallel calls were left out of
            # the earlier pools for the same reason.
            return None, "more than one tool call in the turn"
        message["content"] = ""
        message["tool_calls"] = [
            {"type": "function", "function": {"name": call.name, "arguments": dict(call.arguments)}}
            for call in parsed.calls
        ]
    elif not body.strip():
        return None, "empty answer"
    return message, ""


def render_as_halo(tokenizer: Any, row: Mapping[str, Any], template: str) -> list[int]:
    """Token ids of a row as Halo's loader renders it: the pinned template and no ``enable_thinking``; a
    thinking-off row carries the sentinel. The newline the template writes after a finished turn is dropped."""
    text = compile_chat_template(template).render(
        messages=training_messages(row["messages"], bool(row["thinking"])),
        tools=list(row["tools"]) if row.get("tools") else None,
        add_generation_prompt=False,
        bos_token=BOS,
        eos_token=EOS,
    )
    return generation.encode(tokenizer, text.rstrip("\n"))


def build_rows(
    requests: Sequence[Mapping[str, Any]], completions: Sequence[Mapping[str, Any]], tokenizer: Any
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Teacher completions as chat rows by category, and what was left out and why."""
    template = EDGETHINK_TRAIN_TEMPLATE.read_bytes().decode("utf-8").replace("\r\n", "\n")
    turn_end, tool_response = generation.encode(tokenizer, TURN_END), generation.encode(tokenizer, TOOL_RESPONSE_START)
    end_of_sequence = generation.encode(tokenizer, EOS)
    by_id = {completion["id"]: completion for completion in completions}
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    left_out: dict[str, Counter] = defaultdict(Counter)
    kept: dict[str, Counter] = defaultdict(Counter)
    tokens: dict[str, list[int]] = defaultdict(list)
    for request in requests:
        key = f"{request['category']}/{'on' if request['thinking'] else 'off'}"
        completion = by_id.get(request["id"])
        if completion is None or "error" in completion:
            left_out[key]["no completion"] += 1
            continue
        if completion.get("truncated"):
            left_out[key]["hit the token limit"] += 1
            continue
        sampled = list(completion.get("token_ids") or ())
        if not sampled or not str(completion.get("text", "")).strip():
            left_out[key]["empty"] += 1
            continue
        tools = request.get("tools")
        message, reason = assistant_message(completion["text"], bool(request["thinking"]), bool(tools))
        if message is None:
            left_out[key][reason] += 1
            continue
        row = {
            "id": request["id"],
            "messages": [*request["messages"], message],
            "thinking": bool(request["thinking"]),
            "source": f"{generation.TEACHER_SOURCE}; prompt: {request.get('source')}",
            "license": f"{request.get('license')} (prompt); completion sampled here",
        }
        if tools:
            row["tools"] = tools
        # The engine stops on <turn|> or, after a tool call, on <|tool_response>; both are in its token ids.
        ended = any(sampled[-len(stop) :] == stop for stop in (turn_end, tool_response, end_of_sequence))
        expected = [*generation.encode(tokenizer, request["prompt"]), *sampled, *([] if ended else turn_end)]
        rendered = render_as_halo(tokenizer, row, template)
        match = "exact" if rendered == expected else None
        if (
            match is None
            and message.get("tool_calls")
            and sampled[-len(end_of_sequence) :] == end_of_sequence
            and rendered[-len(tool_response) :] == tool_response
            and rendered[: -len(tool_response)] == expected[: -len(end_of_sequence)]
        ):
            match = "up to the final stop token"
        if match is None:
            left_out[key]["does not render back to the sampled tokens"] += 1
            continue
        row["meta"] = {
            "num_tokens": int(completion["num_tokens"]),
            "renders_back_to_sampled_tokens": match,
            "tool_calls": len(message.get("tool_calls") or ()),
        }
        kept[key][f"rows identical to the sampled tokens: {match}"] += 1
        rows[request["category"]].append(row)
        kept[key]["rows"] += 1
        kept[key]["rows with a tool call"] += bool(message.get("tool_calls"))
        tokens[key].append(int(completion["num_tokens"]))
    report = {
        "requests": dict(Counter(f"{r['category']}/{'on' if r['thinking'] else 'off'}" for r in requests)),
        "kept": {key: dict(value) for key, value in sorted(kept.items())},
        "left_out": {key: dict(value) for key, value in sorted(left_out.items())},
        "completion_tokens": {
            key: {"total": sum(values), "mean": sum(values) / len(values), "max": max(values)}
            for key, values in sorted(tokens.items())
        },
        "every_kept_row_renders_back_to_the_sampled_tokens": "exactly, or up to the final stop token of a tool call",
    }
    return dict(rows), report


def math_rows_with_thoughts(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The teacher's math rows that carry a thought: the mix holds no thinking-on row without one."""
    kept = [dict(row) for row in rows if any(m.get("reasoning_content") for m in row["messages"])]
    return kept, {"candidates": len(rows), "kept": len(kept), "left_out_without_a_thought": len(rows) - len(kept)}


def fresh_math_rows(
    requests: Sequence[Mapping[str, Any]], completions: Sequence[Mapping[str, Any]], tokenizer: Any
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Teacher completions of fresh math problems as rows: finished, with exactly one opened and closed thought."""
    by_id = {completion["id"]: completion for completion in completions}
    rows, stats = generation.math_rows(requests, completions, tokenizer)
    kept = []
    for row in rows:
        text = by_id[row["id"]]["text"]
        thought = any(message.get("reasoning_content") for message in row["messages"])
        if thought and text.count(CHANNEL_START) == 1 and text.count(CHANNEL_END) == 1:
            kept.append(row)
    stats = {**stats, "kept_with_exactly_one_thought": len(kept), "left_out_without_one": len(rows) - len(kept)}
    return kept, stats


def repeated(rows: Sequence[Mapping[str, Any]], copies: int) -> list[dict[str, Any]]:
    """``copies`` of every row, the second and later ones under the id ``<id>#<n>``. For a pool whose prompts are
    used up and whose share of the mix needs more tokens than it holds once."""
    out = [dict(row) for row in rows]
    for number in range(2, copies + 1):
        out += [{**row, "id": f"{row['id']}#{number}", "repeat_of": row["id"]} for row in rows]
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make4 = commands.add_parser("requests-v4", help="fresh math and fresh non-math prompts for mix_75_25_v4")
    make4.add_argument("--pools", type=Path, required=True)
    make4.add_argument("--out", type=Path, required=True)
    make4.add_argument("--math-problems-out", type=Path, required=True)
    rows4 = commands.add_parser("rows-v4", help="the v4 pools: the v3 pools plus the fresh rows")
    rows4.add_argument("--v3-pools", type=Path, required=True)
    rows4.add_argument("--requests", type=Path, required=True)
    rows4.add_argument("--completions", type=Path, required=True)
    rows4.add_argument("--out-dir", type=Path, required=True)
    make = commands.add_parser("requests")
    make.add_argument("--pools", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--seed", type=int, default=DEFAULT_SEED)
    rows_parser = commands.add_parser("rows")
    rows_parser.add_argument("--pools", type=Path, required=True, help="for the math pool")
    rows_parser.add_argument("--requests", type=Path, required=True)
    rows_parser.add_argument("--completions", type=Path, required=True)
    rows_parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    tokenizer = load_gemma4_tokenizer()

    if args.command == "requests-v4":
        pools = {c: generation.read_jsonl(args.pools / f"{c}.jsonl") for c in sorted(V3_PROMPTS_USED)}
        requests = build_requests(
            pools, tokenizer, plan=V4_PLAN, skip=V3_PROMPTS_USED, index_offset=V4_INDEX_OFFSET
        )
        problems, report = fresh_math_problems()
        generation.write_jsonl(args.math_problems_out, problems)
        math = generation.math_requests(problems, tokenizer, split=V4_MATH_SPLIT, seed=DEFAULT_SEED + 1)
        requests += [{**request, "category": "math"} for request in math]
        generation.write_jsonl(args.out, requests)
        counts = Counter(f"{r['category']}/{'on' if r['thinking'] else 'off'}" for r in requests)
        print(json.dumps({"requests": len(requests), **dict(sorted(counts.items())), "fresh_math": report}, indent=2))
        return 0
    if args.command == "rows-v4":
        requests, completions = generation.read_jsonl(args.requests), generation.read_jsonl(args.completions)
        rows, report = build_rows([r for r in requests if r["category"] != "math"], completions, tokenizer)
        math, report["fresh_math"] = fresh_math_rows(
            [r for r in requests if r["category"] == "math"], completions, tokenizer
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        merged = {
            "math": [*generation.read_jsonl(args.v3_pools / "math.jsonl"), *math],
            "instruction_following": [
                *generation.read_jsonl(args.v3_pools / "instruction_following.jsonl"),
                *rows.get("instruction_following", []),
            ],
            "general_qa": [*generation.read_jsonl(args.v3_pools / "general_qa.jsonl"), *rows.get("general_qa", [])],
            "tool_calling": repeated(generation.read_jsonl(args.v3_pools / "tool_calling.jsonl"), V4_TOOL_COPIES),
        }
        report["pool_rows"] = {category: len(category_rows) for category, category_rows in merged.items()}
        report["tool_rows"] = f"the v3 pool {V4_TOOL_COPIES} times: its prompts are used up"
        for category, category_rows in merged.items():
            if len({row["id"] for row in category_rows}) != len(category_rows):
                raise ValueError(f"{category}: a row id occurs twice")
            generation.write_jsonl(args.out_dir / f"{category}.jsonl", category_rows)
        (args.out_dir / "onpolicy_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "requests":
        pools = {
            category: generation.read_jsonl(args.pools / f"{category}.jsonl")
            for category in sorted({category for category, _ in DEFAULT_PLAN})
        }
        requests = build_requests(pools, tokenizer, seed=args.seed)
        generation.write_jsonl(args.out, requests)
        counts = Counter(f"{r['category']}/{'on' if r['thinking'] else 'off'}" for r in requests)
        print(json.dumps({"requests": len(requests), **dict(sorted(counts.items()))}, indent=2))
        return 0

    requests, completions = generation.read_jsonl(args.requests), generation.read_jsonl(args.completions)
    rows, report = build_rows(requests, completions, tokenizer)
    math, report["math"] = math_rows_with_thoughts(generation.read_jsonl(args.pools / "math.jsonl"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for category, category_rows in {**rows, "math": math}.items():
        generation.write_jsonl(args.out_dir / f"{category}.jsonl", category_rows)
    (args.out_dir / "onpolicy_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
