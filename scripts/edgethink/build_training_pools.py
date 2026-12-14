"""Turn the pinned public datasets into the three non-math pools of the training mix, and the evaluation prompts the
mix is deduplicated against.

    python scripts/edgethink/build_training_pools.py --download          # fetch the pinned files, then build
    python scripts/edgethink/build_training_pools.py                     # build from what is already there

==========================  ===============================================  ============  =========================
pool                        dataset (revision in ``SOURCES``)                license       what a row is
==========================  ===============================================  ============  =========================
``instruction_following``   allenai/tulu-3-sft-personas-instruction-following  ODC-BY        one request carrying
                                                                                             verifiable constraints
                                                                                             (format, length, words),
                                                                                             and a reply meeting them
``general_qa``              HuggingFaceH4/ultrachat_200k (``train_sft``)      MIT           the first two exchanges of
                                                                                             a non-math dialogue
``tool_calling``            NousResearch/hermes-function-calling-v1           Apache-2.0    a multi-turn dialogue with
                                                                                             declared tools, calls,
                                                                                             tool replies and answers
==========================  ===============================================  ============  =========================

Every row is ``{"id", "messages", "thinking", "source", "license"}`` plus ``tools`` for tool rows, in the schema
Halo's loader reads: tool calls are structured (``tool_calls`` with a name and an argument mapping, replies as
``role: tool``), and the chat template writes Gemma 4's native ``<|tool_call>`` syntax from them. Each tool row is
rendered and its tokens checked (``token_balanced_mix.make_rendered_tool_validator``); a row that fails is left
out and counted by reason.

``thinking`` is ``true`` on every row: a training run renders all rows under one pinned template, which cannot vary
thinking per row, and thinking on is what three of the four retention suites and the math evaluation use.

Raw files go to ``artifacts/training_sources/`` and the pools to ``artifacts/training_sources/pools/``; neither is
tracked. The sealed benchmarks are read here for their problem text only, to deduplicate against; no model output
is produced on them.
"""

from __future__ import annotations

import argparse
import ast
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

import token_balanced_mix as mixer  # noqa: E402
from evaluation.gemma4_tokenizer import load_gemma4_tokenizer  # noqa: E402

SOURCE_ROOT = REPO_ROOT / "artifacts" / "training_sources"
POOL_DIR = SOURCE_ROOT / "pools"
EVAL_PROMPT_DIR = REPO_ROOT / "artifacts" / "training_mix" / "eval_prompts"
POOL_SEED = 20261202
MAX_CANDIDATES = 9000
MAX_ASSISTANT_CHARS = 6000

# pool -> (Hub dataset id, pinned revision, files, license)
SOURCES: dict[str, dict[str, Any]] = {
    "instruction_following": {
        "repo_id": "allenai/tulu-3-sft-personas-instruction-following",
        "revision": "fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e",
        "files": ["data/train-00000-of-00001.parquet"],
        "license": "odc-by",
        "local": "tulu3_if",
    },
    "general_qa": {
        "repo_id": "HuggingFaceH4/ultrachat_200k",
        "revision": "8049631c405ae6576f93f445c6b8166f76f5505a",
        "files": ["data/train_sft-00000-of-00003-a3ecf92756993583.parquet"],
        "license": "mit",
        "local": "ultrachat",
    },
    "tool_calling": {
        "repo_id": "NousResearch/hermes-function-calling-v1",
        "revision": "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
        "files": ["func-calling.json", "glaive-function-calling-5k.json"],
        "license": "apache-2.0",
        "local": "hermes_fc",
    },
}
MATH_LIKE = re.compile(
    r"\\frac|\\sqrt|\$[^$]{1,80}\$|\bsolve for\b|\bequation\b|\bderivative\b|\bintegral\b|\bcalculate\b|\btheorem\b",
    re.IGNORECASE,
)
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
ESCAPED_EDGE = re.compile(r"^(?:\\n|\s)+|(?:\\n|\s)+$")  # a literal backslash-n left at either end of a block
TOOL_RESPONSE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)


def download(root: Path = SOURCE_ROOT) -> None:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    for spec in SOURCES.values():
        for filename in spec["files"]:
            hf_hub_download(
                spec["repo_id"], filename, revision=spec["revision"], repo_type="dataset",
                local_dir=root / spec["local"],
            )


def _source(pool: str) -> str:
    return f"{SOURCES[pool]['repo_id']}@{SOURCES[pool]['revision'][:8]}"


def _row(pool: str, row_id: str, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]] = None):
    row: dict[str, Any] = {
        "id": f"{pool}/{row_id}",
        "messages": messages,
        "thinking": True,
        "source": _source(pool),
        "license": SOURCES[pool]["license"],
    }
    if tools:
        row["tools"] = tools
    return row


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def instruction_following_rows(root: Path, dropped: Counter) -> list[dict[str, Any]]:
    import pandas as pd  # noqa: PLC0415

    frame = pd.read_parquet(root / "tulu3_if" / SOURCES["instruction_following"]["files"][0])
    rows = []
    for record in frame.to_dict(orient="records"):
        messages = [dict(message) for message in record["messages"]]
        roles = [message.get("role") for message in messages]
        pair = len(messages) == 2
        user = _text(messages[0].get("content")) if pair else ""
        reply = _text(messages[1].get("content")) if pair else ""
        if roles != ["user", "assistant"] or not user or not reply:
            dropped["instruction_following: not one request and one reply"] += 1
        elif len(reply) > MAX_ASSISTANT_CHARS:
            dropped["instruction_following: reply too long"] += 1
        else:
            rows.append(
                _row(
                    "instruction_following",
                    str(record["id"]),
                    [{"role": "user", "content": user}, {"role": "assistant", "content": reply}],
                )
            )
    return rows


def general_qa_rows(root: Path, dropped: Counter, exchanges: int = 2) -> list[dict[str, Any]]:
    import pandas as pd  # noqa: PLC0415

    frame = pd.read_parquet(root / "ultrachat" / SOURCES["general_qa"]["files"][0])
    rows = []
    for record in frame.to_dict(orient="records"):
        messages = [
            {"role": message.get("role"), "content": _text(message.get("content"))}
            for message in list(record["messages"])[: 2 * exchanges]
        ]
        roles = [message["role"] for message in messages]
        if len(messages) < 2 or len(messages) % 2 or roles != ["user", "assistant"] * (len(messages) // 2):
            dropped["general_qa: turns do not alternate"] += 1
        elif not all(message["content"] for message in messages):
            dropped["general_qa: empty turn"] += 1
        elif any(MATH_LIKE.search(message["content"]) for message in messages):
            dropped["general_qa: looks like math"] += 1
        elif sum(len(m["content"]) for m in messages if m["role"] == "assistant") > MAX_ASSISTANT_CHARS:
            dropped["general_qa: replies too long"] += 1
        else:
            rows.append(_row("general_qa", str(record["prompt_id"]), messages))
    return rows


def _json_objects(blocks: Sequence[str]) -> Optional[list[dict[str, Any]]]:
    """Each block as a mapping. Some of the source's calls are written as Python literals (single quotes, ``True``);
    those are read as literals, never evaluated as code."""
    parsed = []
    for block in blocks:
        try:
            value = json.loads(block)
        except ValueError:
            try:
                value = ast.literal_eval(ESCAPED_EDGE.sub("", block))
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                return None
        if not isinstance(value, dict):
            return None
        parsed.append(value)
    return parsed


def convert_tool_dialogue(record: Mapping[str, Any]) -> tuple[Optional[dict[str, Any]], str]:
    """One Hermes-format dialogue as chat messages with structured calls, or ``None`` and the reason."""
    try:
        tools = json.loads(record["tools"]) if isinstance(record.get("tools"), str) else record.get("tools")
    except ValueError:
        return None, "tools are not JSON"
    if not isinstance(tools, list) or not tools:
        return None, "no tools declared"
    declared = {tool.get("function", {}).get("name") for tool in tools if isinstance(tool, dict)}
    messages: list[dict[str, Any]] = []
    call_count = 0
    open_calls: list[tuple[str, str]] = []  # (call id, name) still waiting for their replies
    for turn in record["conversations"]:
        speaker, value = turn.get("from"), turn.get("value") or ""
        if speaker == "system":
            continue  # the tool list restated in prose for another model's template
        if speaker == "human":
            if open_calls or not value.strip():
                return None, "a user turn interrupts a tool call"
            messages.append({"role": "user", "content": value.strip()})
        elif speaker == "gpt":
            if open_calls:
                return None, "an answer before the tool replied"
            calls = _json_objects(TOOL_CALL.findall(value))
            if calls is None:
                return None, "a tool call is not a JSON object"
            text = TOOL_CALL.sub("", value).strip()
            message: dict[str, Any] = {"role": "assistant", "content": text}
            if calls:
                tool_calls = []
                for call in calls:
                    name, arguments = call.get("name"), call.get("arguments")
                    if name not in declared or not isinstance(arguments, dict):
                        return None, "a call names an undeclared tool or has no argument mapping"
                    call_id = f"call_{call_count}"
                    call_count += 1
                    open_calls.append((call_id, name))
                    tool_calls.append(
                        {"type": "function", "id": call_id, "function": {"name": name, "arguments": arguments}}
                    )
                message["tool_calls"] = tool_calls
            elif not text:
                return None, "an empty assistant turn"
            messages.append(message)
        elif speaker == "tool":
            replies = _json_objects(TOOL_RESPONSE.findall(value))
            if not replies or len(replies) != len(open_calls):
                return None, "tool replies do not match the calls"
            for (call_id, name), reply in zip(open_calls, replies):
                if reply.get("name") not in (None, name):
                    return None, "a tool reply answers another call"
                content = reply.get("content", reply)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                    }
                )
            open_calls = []
        else:
            return None, f"an unknown speaker {speaker!r}"
    if open_calls:
        return None, "the dialogue ends on an unanswered call"
    if call_count == 0:
        return None, "no tool is called"
    if not messages or messages[0]["role"] != "user":
        return None, "the dialogue does not start with the user"
    if messages[-1]["role"] != "assistant" or messages[-1].get("tool_calls") or not messages[-1]["content"]:
        return None, "the dialogue does not end on an answer"
    return {"messages": messages, "tools": tools}, ""


def tool_calling_rows(root: Path, dropped: Counter, validate: Any) -> list[dict[str, Any]]:
    rows = []
    for filename in SOURCES["tool_calling"]["files"]:
        records = json.loads((root / "hermes_fc" / filename).read_text(encoding="utf-8"))
        for index, record in enumerate(records):
            converted, reason = convert_tool_dialogue(record)
            if converted is None:
                dropped[f"tool_calling: {reason}"] += 1
                continue
            row = _row(
                "tool_calling", f"{Path(filename).stem}/{record.get('id', index)}", converted["messages"],
                converted["tools"],
            )
            try:
                validate(row)
            except Exception as error:  # the template or the mask refuses the row: left out, and counted
                reason = re.sub(r"[0-9]+", "N", str(error))[:90]
                dropped[f"tool_calling: rendered row refused ({type(error).__name__}: {reason})"] += 1
                continue
            rows.append(row)
    return rows


def sample(rows: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    """A seeded subset: the pools only need to be larger than what the mix takes."""
    ordered = sorted(rows, key=lambda row: row["id"])
    random.Random(seed).shuffle(ordered)
    return sorted(ordered[:limit], key=lambda row: row["id"])


def build_pools(root: Path = SOURCE_ROOT, tokenizer: Any = None, limit: int = MAX_CANDIDATES) -> dict[str, Any]:
    tokenizer = tokenizer or load_gemma4_tokenizer()
    validate = mixer.make_rendered_tool_validator(tokenizer)
    dropped: Counter = Counter()
    pools = {
        "instruction_following": instruction_following_rows(root, dropped),
        "general_qa": general_qa_rows(root, dropped),
        "tool_calling": tool_calling_rows(root, dropped, validate),
    }
    counter = mixer.make_tokenizer_counter(tokenizer)
    report: dict[str, Any] = {"dropped": dict(sorted(dropped.items())), "pools": {}}
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    for index, (name, rows) in enumerate(pools.items()):
        kept = sample(rows, limit, POOL_SEED + index)
        tokens = [counter(row) for row in kept]
        with open(POOL_DIR / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as handle:
            for row in kept:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        report["pools"][name] = {
            "source": SOURCES[name]["repo_id"],
            "revision": SOURCES[name]["revision"],
            "license": SOURCES[name]["license"],
            "files": SOURCES[name]["files"],
            "usable_rows": len(rows),
            "pool_rows": len(kept),
            "supervised_tokens": sum(tokens),
            "mean_supervised_tokens": round(sum(tokens) / len(tokens), 1) if tokens else 0.0,
        }
        if name == "tool_calling":
            report["pools"][name]["rendered_mask_validation"] = f"{len(rows)} of {len(rows)} usable rows pass"
            report["pools"][name]["multi_call_rows"] = sum(
                sum(len(m.get("tool_calls") or ()) for m in row["messages"]) > 1 for row in kept
            )
    return report


def write_eval_prompts(out: Path = EVAL_PROMPT_DIR) -> dict[str, int]:
    """Every evaluation prompt the mix must not overlap, one ``{"prompt"}`` per line and one file per set."""
    import pandas as pd  # noqa: PLC0415

    reference, suites = REPO_ROOT / "reference" / "datasets", REPO_ROOT / "artifacts" / "retention_suites"

    def lines(path: Path) -> list[dict[str, Any]]:
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    aime = []
    for year in ("2024", "2025", "2026"):
        (parquet,) = sorted((reference / f"aime_{year}").rglob("*.parquet"))
        aime += [str(problem) for problem in pd.read_parquet(parquet)["problem"]]
    sets = {
        "MATH-500": [str(row["problem"]) for row in lines(reference / "math500" / "test.jsonl")],
        "AIME-2024-2026": aime,
        "dev_math": [str(row["prompt"]) for row in lines(reference / "splits" / "dev_math.jsonl")],
        "ifeval_frozen_160": [str(row["prompt"]) for row in lines(suites / "ifeval.jsonl")],
        "mmlu_pro_non_math_frozen_240": [str(row["question"]) for row in lines(suites / "mmlu_pro_non_math.jsonl")],
        "bfcl_frozen_160": [
            " ".join(str(m.get("content") or "") for m in row["question"] if m.get("role") == "user")
            for row in lines(suites / "bfcl_tool_use.jsonl")
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, prompts in sets.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as handle:
            for prompt in prompts:
                handle.write(json.dumps({"prompt": prompt}, ensure_ascii=False) + "\n")
    return {name: len(prompts) for name, prompts in sets.items()}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--download", action="store_true", help="fetch the pinned source files first")
    parser.add_argument("--limit", type=int, default=MAX_CANDIDATES, help="rows kept per pool")
    args = parser.parse_args(argv)
    if args.download:
        download()
    report = build_pools(limit=args.limit)
    report["eval_prompt_sets"] = write_eval_prompts()
    (POOL_DIR / "pools_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
