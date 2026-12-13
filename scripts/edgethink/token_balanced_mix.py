"""Build the general-capability training mix, balanced by supervised assistant tokens.

    python scripts/edgethink/token_balanced_mix.py \
        --input math=math.jsonl --input instruction_following=if.jsonl \
        --input general_qa=qa.jsonl --input tool_calling=tools.jsonl \
        --eval-set MATH-500=math500.jsonl:problem --eval-set dev_math=dev_math.jsonl \
        --tokenizer google/gemma-4-E4B-it --out mix.jsonl --manifest mix_manifest.json

The mix is balanced by the tokens the loss supervises, never by row counts: a category of long rows and one of
short rows end at their target share of supervised tokens whatever their row counts are.

==========================  ===========  ========  ====================================================
category                    range        default   note
==========================  ===========  ========  ====================================================
``math``                    0.75 - 0.80  0.77
``instruction_following``   0.08 - 0.10  0.09      half thinking on, half thinking off, by tokens
``general_qa``              0.07 - 0.08  0.075     non-math
``tool_calling``            0.05 - 0.07  0.065     Gemma 4's native call syntax
==========================  ===========  ========  ====================================================

Rows are JSON objects with ``id``, ``messages`` and optionally ``thinking``, ``tools``, ``source``, ``license``.
How many tokens a row supervises is decided by ``count_supervised_tokens_fn``; with a Gemma 4 tokenizer that is the
number of unmasked labels under :func:`build_gemma4_multiturn_assistant_mask`.

Before selection every candidate is checked against all evaluation sets with ``data.dedup`` (exact, normalized and
13-gram matching) and matching rows are removed. The selected mix is then checked again, and any surviving overlap
is an error: the mix is not written.

A category that cannot supply its target share raises; nothing is topped up from another category.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.dedup import DEDUP_NGRAM_SIZE, deduplicate_against_sealed  # noqa: E402
from evaluation import parse_gemma4_tool_calls  # noqa: E402

IGNORE_INDEX = -100
SHARE_TOLERANCE = 0.01
CATEGORIES = ("math", "instruction_following", "general_qa", "tool_calling")
# category -> (lowest allowed share, highest allowed share, default share)
CATEGORY_SHARES: dict[str, tuple[float, float, float]] = {
    "math": (0.75, 0.80, 0.77),
    "instruction_following": (0.08, 0.10, 0.09),
    "general_qa": (0.07, 0.08, 0.075),
    "tool_calling": (0.05, 0.07, 0.065),
}
DEFAULT_SHARES = {category: spec[2] for category, spec in CATEGORY_SHARES.items()}
THINKING_SPLIT_CATEGORY = "instruction_following"
TOOL_CATEGORY = "tool_calling"
TOOL_RESPONSE_START_TEXT = "<|tool_response>"


class InsufficientTokensError(ValueError):
    """A category cannot supply the supervised tokens its share needs."""


class EvalLeakError(ValueError):
    """A training row overlaps an evaluation set."""


# ---------------------------------------------------------------------------
# Multi-turn assistant mask
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gemma4MaskTokens:
    """Token ids the mask reads. The special-token ids are those of ``manifests/gemma4_tokenizer_contract.json``.

    ``model_role_ids`` is what follows ``<|turn>`` at the start of a model turn (the tokens of ``model`` and the
    newline); it comes from the tokenizer. ``unsupervised_turn_prefixes`` are token runs that the chat template,
    not the model, writes right after that header, such as the empty closed thought channel of a thinking-off turn.
    """

    model_role_ids: tuple[int, ...]
    turn_start: int = 105
    turn_end: int = 106
    tool_call_start: int = 48
    tool_call_end: int = 49
    tool_response_start: int = 50
    tool_response_end: int = 51
    unsupervised_turn_prefixes: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self) -> None:
        if not self.model_role_ids:
            raise ValueError("model_role_ids must name the tokens that open a model turn")

    @classmethod
    def from_tokenizer(cls, tokenizer: Any, thinking_off_prefix: Optional[str] = "<|channel>thought\n<channel|>"):
        def encode(text: str) -> tuple[int, ...]:
            return tuple(tokenizer.encode(text, add_special_tokens=False))

        def token(text: str) -> int:
            return int(tokenizer.convert_tokens_to_ids(text))

        return cls(
            model_role_ids=encode("model\n"),
            turn_start=token("<|turn>"),
            turn_end=token("<turn|>"),
            tool_call_start=token("<|tool_call>"),
            tool_call_end=token("<tool_call|>"),
            tool_response_start=token("<|tool_response>"),
            tool_response_end=token("<tool_response|>"),
            unsupervised_turn_prefixes=(encode(thinking_off_prefix),) if thinking_off_prefix else (),
        )


def _starts_with(ids: Sequence[int], start: int, run: Sequence[int]) -> bool:
    return len(run) > 0 and list(ids[start : start + len(run)]) == list(run)


def build_gemma4_multiturn_assistant_mask(input_ids: Sequence[int], tokens: Gemma4MaskTokens) -> list[int]:
    """Labels for one rendered conversation: the token id where the loss applies, ``-100`` elsewhere.

    Supervised, inside each model turn (after its ``<|turn>model`` header):

    * what the model writes up to and including ``<turn|>``;
    * a tool call and the ``<|tool_response>`` that follows it, which is the stop token a served turn ends on.

    Masked:

    * every other turn (system, user) with its markers, and each model-turn header;
    * the tool's reply, from after ``<|tool_response>`` through ``<tool_response|>``. The template writes the reply
      inside the model turn and the answer after it without a new header, so supervision resumes right after the
      reply (``agent-docs/models/gemma4.md``, "Tool-call rows").

    A row that ends on a tool call supervises the call and its ``<|tool_response>`` and nothing after.
    """
    ids = list(input_ids)
    labels = [IGNORE_INDEX] * len(ids)
    index, in_model_turn = 0, False
    while index < len(ids):
        token = ids[index]
        if not in_model_turn:
            if token == tokens.turn_start and _starts_with(ids, index + 1, tokens.model_role_ids):
                index += 1 + len(tokens.model_role_ids)
                for prefix in tokens.unsupervised_turn_prefixes:
                    if _starts_with(ids, index, prefix):
                        index += len(prefix)
                        break
                in_model_turn = True
            else:
                index += 1
            continue
        labels[index] = token
        if token == tokens.turn_end:
            in_model_turn = False
            index += 1
        elif token == tokens.tool_response_start:
            index += 1
            while index < len(ids) and ids[index] != tokens.tool_response_end:
                index += 1  # the tool's reply
            index += 1  # and its closer
        else:
            index += 1
    return labels


def validate_gemma4_tool_call_mask(
    input_ids: Sequence[int], labels: Sequence[int], tokens: Gemma4MaskTokens, *, require_final_answer: bool = True
) -> dict[str, Any]:
    """Check the labels of a multi-turn tool-call row and raise ``ValueError`` naming the first violation.

    Required: every ``<|tool_call>...<tool_call|>`` and the ``<|tool_response>`` after it are supervised; every
    tool reply through ``<tool_response|>`` is masked; nothing outside a model turn is supervised; a supervised
    label equals its input id; and, with ``require_final_answer``, the answer after the last tool reply is
    supervised through ``<turn|>``.
    """
    ids, labels = list(input_ids), list(labels)
    if len(ids) != len(labels):
        raise ValueError(f"{len(ids)} input ids but {len(labels)} labels")
    wrong = [i for i, (token, label) in enumerate(zip(ids, labels)) if label not in (IGNORE_INDEX, token)]
    if wrong:
        raise ValueError(f"label differs from its input id at position {wrong[0]}")
    reference = build_gemma4_multiturn_assistant_mask(ids, tokens)

    calls, replies = [], []
    index = 0
    while index < len(ids):
        if ids[index] == tokens.tool_call_start and reference[index] != IGNORE_INDEX:
            end = next((j for j in range(index, len(ids)) if ids[j] == tokens.tool_call_end), None)
            if end is None:
                raise ValueError(f"tool call opened at position {index} is never closed")
            if end + 1 >= len(ids) or ids[end + 1] != tokens.tool_response_start:
                raise ValueError(f"the tool call ending at position {end} is not followed by <|tool_response>")
            calls.append((index, end + 1))
            close = next((j for j in range(end + 2, len(ids)) if ids[j] == tokens.tool_response_end), None)
            if close is not None:
                replies.append((end + 2, close))
            index = end + 2
        else:
            index += 1
    if not calls:
        raise ValueError("the row holds no tool call inside a model turn")

    for start, stop in calls:
        masked = [i for i in range(start, stop + 1) if labels[i] == IGNORE_INDEX]
        if masked:
            raise ValueError(f"tool call tokens are masked at position {masked[0]} (call spans {start}-{stop})")
    for start, stop in replies:
        supervised = [i for i in range(start, stop + 1) if labels[i] != IGNORE_INDEX]
        if supervised:
            raise ValueError(
                f"tool reply tokens are supervised at position {supervised[0]} (reply spans {start}-{stop})"
            )
    outside = [i for i, label in enumerate(labels) if label != IGNORE_INDEX and reference[i] == IGNORE_INDEX]
    if outside:
        raise ValueError(f"a token outside the model's own output is supervised at position {outside[0]}")
    missing = [i for i, label in enumerate(labels) if label == IGNORE_INDEX and reference[i] != IGNORE_INDEX]
    if missing:
        raise ValueError(f"a token the model writes is masked at position {missing[0]}")

    answer_tokens = 0
    if replies:
        after = replies[-1][1] + 1
        tail = [i for i in range(after, len(ids)) if labels[i] != IGNORE_INDEX]
        answer_tokens = len(tail)
        ends_turn = bool(tail) and ids[tail[-1]] == tokens.turn_end
        if require_final_answer and (answer_tokens < 2 or not ends_turn):
            raise ValueError("the final answer after the last tool reply is not supervised through <turn|>")
    elif require_final_answer:
        raise ValueError("the row ends on a tool call: there is no tool reply and no final answer")
    return {
        "num_tool_calls": len(calls),
        "num_tool_replies": len(replies),
        "supervised_tokens": sum(label != IGNORE_INDEX for label in labels),
        "masked_tokens": sum(label == IGNORE_INDEX for label in labels),
        "final_answer_tokens": answer_tokens,
    }


# ---------------------------------------------------------------------------
# Supervised-token counting
# ---------------------------------------------------------------------------


def assistant_text(row: Mapping[str, Any]) -> str:
    return "\n".join(str(m.get("content") or "") for m in row.get("messages", ()) if m.get("role") == "assistant")


def first_user_text(row: Mapping[str, Any]) -> str:
    for message in row.get("messages", ()):
        if message.get("role") == "user":
            return str(message.get("content") or "")
    raise ValueError(f"row {row.get('id')!r} has no user message")


def count_supervised_tokens_whitespace(row: Mapping[str, Any]) -> int:
    """A tokenizer-free estimate: whitespace-separated pieces of the assistant messages. For tests and dry runs."""
    return len(assistant_text(row).split())


def make_tokenizer_counter(
    tokenizer: Any, tokens: Optional[Gemma4MaskTokens] = None
) -> Callable[[Mapping[str, Any]], int]:
    """Count the labels left unmasked when the row is rendered by the chat template and masked as in training."""
    tokens = tokens or Gemma4MaskTokens.from_tokenizer(tokenizer)

    def count(row: Mapping[str, Any]) -> int:
        kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": False}
        if row.get("tools"):
            kwargs["tools"] = row["tools"]
        if "thinking" in row:
            kwargs["enable_thinking"] = bool(row["thinking"])
        ids = list(tokenizer.apply_chat_template([dict(m) for m in row["messages"]], **kwargs))
        return sum(label != IGNORE_INDEX for label in build_gemma4_multiturn_assistant_mask(ids, tokens))

    return count


def split_categories(thinking_split: Any) -> tuple[str, ...]:
    """The categories selected half thinking-on, half thinking-off: ``True`` is ``instruction_following`` alone,
    ``False`` none, a sequence of names is itself."""
    if thinking_split is True:
        return (THINKING_SPLIT_CATEGORY,)
    if not thinking_split:
        return ()
    names = tuple(thinking_split)
    unknown = sorted(set(names) - set(CATEGORIES))
    if unknown:
        raise ValueError(f"unknown categories for the thinking split: {unknown}")
    return names


def assign_thinking(
    rows: Sequence[Mapping[str, Any]], *, off_fraction: float = 0.5, seed: int = 0
) -> list[dict[str, Any]]:
    """Mark ``off_fraction`` of the rows thinking-off and the rest thinking-on.

    The choice depends on the seed and on each row's id, not on the order of the rows: the rows are ranked by
    ``sha256(f"{seed}:{id}")`` and the first ``round(off_fraction * n)`` of that ranking are thinking-off. A row
    that carries reasoning cannot be a thinking-off row and is refused.
    """
    if not 0.0 <= off_fraction <= 1.0:
        raise ValueError("off_fraction must be between 0 and 1")
    ranked = sorted(rows, key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode("utf-8")).hexdigest())
    off = {row["id"] for row in ranked[: round(off_fraction * len(ranked))]}
    marked = []
    for row in rows:
        thinking = row["id"] not in off
        if not thinking and any(m.get("reasoning_content") or m.get("reasoning") for m in row["messages"]):
            raise ValueError(f"row {row['id']!r} carries reasoning and cannot be a thinking-off row")
        marked.append({**row, "thinking": thinking})
    return marked


def render_row(tokenizer: Any, row: Mapping[str, Any]) -> list[int]:
    """Token ids of a row as training renders it. ``thinking`` must be stated on the row."""
    if not isinstance(row.get("thinking"), bool):
        raise ValueError(f"row {row.get('id')!r} does not say whether thinking is on")
    return list(
        tokenizer.apply_chat_template(
            [dict(message) for message in row["messages"]],
            tools=list(row["tools"]) if row.get("tools") else None,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=row["thinking"],
        )
    )


def make_rendered_tool_validator(
    tokenizer: Any, tokens: Optional[Gemma4MaskTokens] = None, *, single_turn: bool = False
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """A check for tool-calling rows whose calls are structured (``tool_calls``, tool messages), as Halo's loader
    reads them. The row is rendered by the chat template and the rendered tokens are checked: at least one native
    call, every call followed by its response, the responses masked, the answer after the last one supervised.

    ``single_turn`` is for rows that are one sampled model turn: a row may end on its tool call (the call and the
    ``<|tool_response>`` the turn stops on are supervised, and there is no reply or final answer), and a row in
    which the model chose not to call is checked to declare tools and to render no call."""
    tokens = tokens or Gemma4MaskTokens.from_tokenizer(tokenizer)

    def validate(row: Mapping[str, Any]) -> dict[str, Any]:
        if not row.get("tools"):
            raise ValueError(f"tool-calling row {row.get('id')!r} declares no tools")
        ids = render_row(tokenizer, row)
        labels = build_gemma4_multiturn_assistant_mask(ids, tokens)
        if single_turn:
            if not any(message.get("tool_calls") for message in row["messages"]):
                if tokens.tool_call_start in ids:
                    raise ValueError(f"row {row.get('id')!r} carries no structured call but renders one")
                return {"num_tool_calls": 0, "supervised_tokens": sum(label != IGNORE_INDEX for label in labels)}
            return validate_gemma4_tool_call_mask(ids, labels, tokens, require_final_answer=False)
        result = validate_gemma4_tool_call_mask(ids, labels, tokens)
        if ids.count(tokens.tool_call_start) < 1:
            raise ValueError(f"tool-calling row {row.get('id')!r} renders no <|tool_call> block")
        return result

    return validate


def validate_tool_row_syntax(row: Mapping[str, Any]) -> None:
    """A tool-calling row must hold a well-formed native Gemma 4 call followed by ``<|tool_response>``."""
    text = assistant_text(row)
    parsed = parse_gemma4_tool_calls(text.split(TOOL_RESPONSE_START_TEXT)[0])
    if not parsed.native_format or parsed.malformed:
        raise ValueError(f"tool-calling row {row.get('id')!r} holds no well-formed native <|tool_call> block")
    if TOOL_RESPONSE_START_TEXT not in text:
        raise ValueError(f"tool-calling row {row.get('id')!r} does not end its call with <|tool_response>")


# ---------------------------------------------------------------------------
# Deduplication against the evaluation sets
# ---------------------------------------------------------------------------


def remove_eval_overlap(
    rows_by_category: Mapping[str, Sequence[Mapping[str, Any]]], eval_sets: Mapping[str, Sequence[str]]
) -> tuple[dict[str, list[Mapping[str, Any]]], dict[str, Any]]:
    """Drop every candidate that matches an evaluation prompt (exact, normalized or 13-gram).

    Only a match with an evaluation set removes a row. Training rows that resemble each other (rows generated from
    one template share long runs of words) are kept; their number is reported.
    """
    kept: dict[str, list[Mapping[str, Any]]] = {}
    report: dict[str, Any] = {"ngram_size": DEDUP_NGRAM_SIZE, "eval_sets": {n: len(p) for n, p in eval_sets.items()}}
    report["categories"] = {}
    for category, rows in rows_by_category.items():
        records = [{"prompt": first_user_text(row), "row": row} for row in rows]
        _, detail = deduplicate_against_sealed(records, dict(eval_sets))
        leaked = {entry["index"] for entry in detail["removed"] if entry["matched"] != "internal"}
        kept[category] = [row for index, row in enumerate(rows) if index not in leaked]
        report["categories"][category] = {
            "candidates": len(rows),
            "kept": len(kept[category]),
            "removed": len(leaked),
            "similar_training_rows_kept": len(detail["removed"]) - len(leaked),
            "detail": {key: value for key, value in detail.items() if key not in ("removed", "internal_duplicates")},
        }
    return kept, report


def assert_no_eval_overlap(rows: Sequence[Mapping[str, Any]], eval_sets: Mapping[str, Sequence[str]]) -> None:
    """Fail closed: re-check the selected rows and raise if a single one still matches an evaluation set."""
    if not eval_sets:
        return
    records = [{"prompt": first_user_text(row), "id": row.get("id")} for row in rows]
    _, report = deduplicate_against_sealed(records, dict(eval_sets))
    # A duplicate inside the mix is reported as "internal"; only a match with an evaluation set is a leak.
    leaks = [records[entry["index"]]["id"] for entry in report["removed"] if entry["matched"] != "internal"]
    if leaks:
        raise EvalLeakError(f"{len(leaks)} selected row(s) overlap an evaluation set: {leaks[:5]}")


# ---------------------------------------------------------------------------
# Balancing
# ---------------------------------------------------------------------------


def validate_shares(shares: Mapping[str, float]) -> dict[str, float]:
    if set(shares) != set(CATEGORIES):
        raise ValueError(f"shares must name exactly {list(CATEGORIES)}, got {sorted(shares)}")
    for category, share in shares.items():
        low, high, _ = CATEGORY_SHARES[category]
        if not low - 1e-12 <= share <= high + 1e-12:
            raise ValueError(f"{category} share {share} is outside its range {low}-{high}")
    if abs(sum(shares.values()) - 1.0) > 1e-9:
        raise ValueError(f"shares sum to {sum(shares.values())}, not 1")
    return {category: float(shares[category]) for category in CATEGORIES}


def _pack(
    rows: Sequence[Mapping[str, Any]], counts: Mapping[str, int], target: float, slack: float, seed: str
) -> tuple[list[Mapping[str, Any]], int]:
    """A seeded selection whose supervised tokens land within ``slack`` of ``target``.

    Rows are visited in shuffled order and taken unless they would overshoot; that leaves the total short of the
    target by less than the smallest remaining row, or exactly on it.
    """
    order = list(rows)
    random.Random(seed).shuffle(order)
    chosen, total = [], 0
    for row in order:
        tokens = counts[row["id"]]
        if tokens <= 0:
            continue
        if total + tokens <= target + slack:
            chosen.append(row)
            total += tokens
        if total >= target - slack:
            break
    return chosen, total


def balance_by_supervised_tokens(
    rows_by_category: Mapping[str, Sequence[Mapping[str, Any]]],
    count_supervised_tokens_fn: Callable[[Mapping[str, Any]], int],
    *,
    shares: Optional[Mapping[str, float]] = None,
    total_tokens: Optional[int] = None,
    seed: int = 0,
    tolerance: float = SHARE_TOLERANCE,
    thinking_split: Any = True,
    tool_row_validator: Optional[Callable[[Mapping[str, Any]], Any]] = None,
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """Select rows so that each category holds its share of the supervised tokens, within ``tolerance``.

    ``thinking_split`` names the categories selected half thinking-on and half thinking-off by tokens (see
    :func:`split_categories`); ``False`` takes every category as one pool. ``tool_row_validator`` replaces the
    text check of tool rows.

    ``total_tokens`` is the supervised-token budget of the whole mix. Without it the largest budget every category
    can supply is used. With it, a category that cannot supply its share raises
    :class:`InsufficientTokensError`; so does a pool too coarse to land inside the tolerance.

    ``instruction_following`` rows carry a boolean ``thinking`` and are selected half and half by tokens.
    Returns ``(rows in a seeded shuffle, statistics)``.
    """
    shares = validate_shares(shares or DEFAULT_SHARES)
    split = split_categories(thinking_split)
    if set(rows_by_category) != set(CATEGORIES):
        raise ValueError(f"rows must be given for exactly {list(CATEGORIES)}, got {sorted(rows_by_category)}")
    counts: dict[str, int] = {}
    pools: dict[str, list[tuple[str, list[Mapping[str, Any]], float]]] = {}
    for category in CATEGORIES:
        rows = list(rows_by_category[category])
        for row in rows:
            if row["id"] in counts:
                raise ValueError(f"row id {row['id']!r} occurs twice")
            counts[row["id"]] = int(count_supervised_tokens_fn(row))
            if counts[row["id"]] < 0:
                raise ValueError(f"row {row['id']!r} has a negative supervised-token count")
        if category in split:
            if any(not isinstance(row.get("thinking"), bool) for row in rows):
                raise ValueError(f"every {category} row needs a boolean 'thinking' flag for the 50/50 split")
            pools[category] = [
                ("thinking_on", [row for row in rows if row["thinking"]], 0.5),
                ("thinking_off", [row for row in rows if not row["thinking"]], 0.5),
            ]
        else:
            if category == TOOL_CATEGORY:
                for row in rows:
                    (tool_row_validator or validate_tool_row_syntax)(row)
            pools[category] = [("all", rows, 1.0)]

    available = {
        (category, name): sum(counts[row["id"]] for row in rows)
        for category in CATEGORIES
        for name, rows, _ in pools[category]
    }
    limits = {
        (category, name): available[(category, name)] / (shares[category] * fraction)
        for category in CATEGORIES
        for name, _, fraction in pools[category]
    }
    feasible = min(limits.values())
    if total_tokens is None:
        total_tokens = int(feasible)
    if total_tokens <= 0:
        raise InsufficientTokensError("no supervised tokens to balance: a category is empty")
    short = {
        f"{category}/{name}": (
            f"needs {shares[category] * fraction * total_tokens:.0f}, has {available[(category, name)]}"
        )
        for category in CATEGORIES
        for name, _, fraction in pools[category]
        if available[(category, name)] < shares[category] * fraction * total_tokens
    }
    if short:
        raise InsufficientTokensError(
            f"cannot build a mix of {total_tokens} supervised tokens at the target shares; short of tokens: {short}"
        )

    # Each pool may miss its target by a quarter of the share tolerance, which keeps every share inside it.
    slack = 0.25 * tolerance * total_tokens
    selected: list[Mapping[str, Any]] = []
    stats: dict[str, Any] = {}
    for category in CATEGORIES:
        entry: dict[str, Any] = {"target_share": shares[category], "rows": 0, "supervised_tokens": 0, "pools": {}}
        for name, rows, fraction in pools[category]:
            target = shares[category] * fraction * total_tokens
            chosen, tokens = _pack(rows, counts, target, slack, f"{seed}:{category}:{name}")
            entry["pools"][name] = {
                "target_tokens": target,
                "supervised_tokens": tokens,
                "rows": len(chosen),
                "candidate_rows": len(rows),
                "candidate_tokens": available[(category, name)],
            }
            entry["rows"] += len(chosen)
            entry["supervised_tokens"] += tokens
            selected += chosen
        stats[category] = entry

    realized = sum(entry["supervised_tokens"] for entry in stats.values())
    off_target = {}
    for category, entry in stats.items():
        entry["share"] = entry["supervised_tokens"] / realized
        entry["mean_tokens_per_row"] = entry["supervised_tokens"] / entry["rows"] if entry["rows"] else 0.0
        if abs(entry["share"] - entry["target_share"]) > tolerance:
            off_target[category] = round(entry["share"], 4)
    for category in split:
        halves = stats[category]["pools"]
        on, off = halves["thinking_on"]["supervised_tokens"], halves["thinking_off"]["supervised_tokens"]
        on_fraction = on / (on + off) if on + off else 0.0
        stats[category]["thinking_on_token_fraction"] = on_fraction
        if abs(on_fraction - 0.5) > 0.05:
            off_target[f"{category} thinking split"] = on_fraction
    if off_target:
        raise InsufficientTokensError(
            f"the pools are too coarse to reach the target shares within {tolerance}: {off_target}. "
            "Add rows, or shorter rows, to the categories named."
        )
    random.Random(f"{seed}:order").shuffle(selected)
    summary = {
        "balanced_by": "supervised assistant tokens",
        "tolerance": tolerance,
        "seed": seed,
        "requested_total_tokens": total_tokens,
        "largest_feasible_total_tokens": int(feasible),
        "supervised_tokens": realized,
        "rows": len(selected),
        "categories": stats,
    }
    return selected, summary


def provenance(rows: Sequence[Mapping[str, Any]], counts_fn: Callable[[Mapping[str, Any]], int]) -> dict[str, Any]:
    """Rows and supervised tokens per ``source``, with its license. A row without a source is reported as such."""
    sources: dict[str, dict[str, Any]] = {}
    for row in rows:
        name = str(row.get("source") or "unspecified")
        license_name = row.get("license") or "unspecified"
        entry = sources.setdefault(name, {"license": license_name, "rows": 0, "supervised_tokens": 0})
        if license_name != entry["license"]:
            raise ValueError(f"source {name!r} is given two licenses")
        entry["rows"] += 1
        entry["supervised_tokens"] += int(counts_fn(row))
    return dict(sorted(sources.items()))


def build_mix(
    rows_by_category: Mapping[str, Sequence[Mapping[str, Any]]],
    count_supervised_tokens_fn: Callable[[Mapping[str, Any]], int],
    *,
    eval_sets: Optional[Mapping[str, Sequence[str]]] = None,
    shares: Optional[Mapping[str, float]] = None,
    total_tokens: Optional[int] = None,
    seed: int = 0,
    counter_name: str = "custom",
    thinking_split: Any = True,
    tool_row_validator: Optional[Callable[[Mapping[str, Any]], Any]] = None,
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """Deduplicate against the evaluation sets, balance by supervised tokens, verify, and describe the result."""
    eval_sets = dict(eval_sets or {})
    kept, dedup_report = remove_eval_overlap(rows_by_category, eval_sets)
    selected, summary = balance_by_supervised_tokens(
        kept,
        count_supervised_tokens_fn,
        shares=shares,
        total_tokens=total_tokens,
        seed=seed,
        thinking_split=thinking_split,
        tool_row_validator=tool_row_validator,
    )
    assert_no_eval_overlap(selected, eval_sets)
    payload = "\n".join(json.dumps(row, sort_keys=True, ensure_ascii=False) for row in selected) + "\n"
    manifest = {
        "format_version": 1,
        "builder": "scripts/edgethink/token_balanced_mix.py",
        "supervised_token_counter": counter_name,
        "instruction_following_thinking_split": THINKING_SPLIT_CATEGORY in split_categories(thinking_split),
        "thinking_split_categories": list(split_categories(thinking_split)),
        "tool_rows_validated": "rendered tokens" if tool_row_validator is not None else "assistant text",
        "share_ranges": {category: list(spec[:2]) for category, spec in CATEGORY_SHARES.items()},
        "balance": summary,
        "dedup": {**dedup_report, "selected_rows_rechecked": len(selected), "surviving_overlaps": 0},
        "provenance": provenance(selected, count_supervised_tokens_fn),
        "jsonl_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "jsonl_bytes": len(payload.encode("utf-8")),
    }
    return selected, manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _pairs(values: Sequence[str], what: str) -> dict[str, str]:
    out = {}
    for value in values:
        name, separator, rest = value.partition("=")
        if not separator or not name or not rest:
            raise SystemExit(f"{what} takes name=value, got {value!r}")
        out[name] = rest
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", action="append", default=[], help="category=rows.jsonl, once per category")
    parser.add_argument("--eval-set", action="append", default=[], help="name=prompts.jsonl[:text_key]")
    parser.add_argument("--share", action="append", default=[], help="category=share, overriding a default")
    parser.add_argument("--total-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tokenizer", default=None, help="Hub id or path of the Gemma 4 tokenizer")
    parser.add_argument("--whitespace-counter", action="store_true", help="count by whitespace (dry runs only)")
    parser.add_argument(
        "--no-thinking-split", action="store_true", help="take instruction_following as one pool, not half and half"
    )
    parser.add_argument(
        "--thinking-split", action="append", default=[],
        help="a category to select half thinking-on, half thinking-off by tokens (repeatable)",
    )  # fmt: skip
    parser.add_argument(
        "--assign-thinking-off", action="append", default=[],
        help="category=fraction: mark that fraction of the category's rows thinking-off first, by seed and row id",
    )  # fmt: skip
    parser.add_argument(
        "--single-turn-tool-rows", action="store_true",
        help="tool rows are one sampled model turn: they may end on their call, or hold none",
    )  # fmt: skip
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.no_thinking_split and args.thinking_split:
        raise SystemExit("give --no-thinking-split or --thinking-split, not both")
    thinking_split: Any = False if args.no_thinking_split else (tuple(args.thinking_split) or True)

    rows = {category: _read_jsonl(Path(path)) for category, path in _pairs(args.input, "--input").items()}
    assigned = {}
    for category, fraction in _pairs(args.assign_thinking_off, "--assign-thinking-off").items():
        rows[category] = assign_thinking(rows[category], off_fraction=float(fraction), seed=args.seed)
        assigned[category] = {
            "off_fraction": float(fraction),
            "seed": args.seed,
            "candidate_rows": len(rows[category]),
            "candidate_rows_thinking_off": sum(not row["thinking"] for row in rows[category]),
        }
    eval_sets = {}
    for name, spec in _pairs(args.eval_set, "--eval-set").items():
        path, _, key = spec.rpartition(":") if ":" in spec[2:] else (spec, "", "")
        eval_sets[name] = [str(record[key or "prompt"]) for record in _read_jsonl(Path(path))]
    shares = {**DEFAULT_SHARES, **{name: float(value) for name, value in _pairs(args.share, "--share").items()}}
    if args.whitespace_counter == bool(args.tokenizer):
        raise SystemExit("give exactly one of --tokenizer and --whitespace-counter")
    validator = None
    if args.tokenizer:
        from evaluation.gemma4_tokenizer import GEMMA4_MODEL_REVISION, load_gemma4_tokenizer  # noqa: PLC0415

        tokenizer = load_gemma4_tokenizer(args.tokenizer, GEMMA4_MODEL_REVISION)
        counter, counter_name = make_tokenizer_counter(tokenizer), f"{args.tokenizer}@{GEMMA4_MODEL_REVISION[:8]}"
        validator = make_rendered_tool_validator(tokenizer, single_turn=args.single_turn_tool_rows)
    else:
        counter, counter_name = count_supervised_tokens_whitespace, "whitespace estimate (not for training)"
    selected, manifest = build_mix(
        rows,
        counter,
        eval_sets=eval_sets,
        shares=shares,
        total_tokens=args.total_tokens,
        seed=args.seed,
        counter_name=counter_name,
        thinking_split=thinking_split,
        tool_row_validator=validator,
    )
    manifest["thinking_off_assignment"] = assigned
    manifest["single_turn_tool_rows"] = bool(args.single_turn_tool_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        for row in selected:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for category, entry in manifest["balance"]["categories"].items():
        print(f"{category}: {entry['rows']} rows, {entry['supervised_tokens']} supervised tokens, "
              f"share {entry['share']:.4f} (target {entry['target_share']})")
    print(f"wrote {len(selected)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
