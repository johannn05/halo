"""Write a selected training mix in the form Halo's loader reads, with a smoke subset and a compact manifest.

    python scripts/edgethink/finalize_training_mix.py --mix-dir artifacts/training_mix/mix_75_25_v1 \
        --name mix_75_25_v1 --manifest manifests/training_mix_sha256.json

``token_balanced_mix.py`` selects rows and writes them as it read them (``mix_rows.jsonl``, with a manifest). Halo
loads a ``.jsonl`` file through ``datasets``, which gives every row the union of all rows' nested keys: a tool
call's ``arguments`` mapping would come back holding every other tool's argument names as nulls, and the chat
template would write them; and a file read in several blocks fails where one block's nested schema differs from
the first's. So in the file Halo reads (``mix.jsonl``) the two nested columns are JSON text, which Halo parses
per row (``halo/data/conversation.py``, ``resolve_json_value``): ``messages`` and ``tools``. Nothing inside a
conversation is changed.

A thinking-off row is stored with the sentinel system message in front (``NO_THINK_SENTINEL``), which the pinned
training template removes: Halo's loader passes no ``enable_thinking``, so the row carries the switch.

Every row is rendered both ways with the real tokenizer and the token ids are compared: a row whose two forms
differ is an error, not a warning. Every stored row is also rendered as Halo renders it, by the pinned training
template with no ``enable_thinking``, and compared with the hub template's rendering of the same conversation
in the row's thinking mode: a row without reasoning must be identical token for token, a row with reasoning
identical up to its first thought (the hub writes a newline before ``<channel|>`` that the model does not
sample). ``smoke8.jsonl`` holds eight short rows (five math, one of each other
category) for the 2-step smoke run. The compact manifest records sources, revisions, licenses, row and
supervised-token counts, the shares, the deduplication counts and the SHA-256 of each file; it is the only file
of the mix that is tracked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import token_balanced_mix as mixer  # noqa: E402
from evaluation.gemma4_tokenizer import (  # noqa: E402
    BOS,
    EDGETHINK_TRAIN_TEMPLATE,
    EOS,
    GEMMA4_MODEL_ID,
    GEMMA4_MODEL_REVISION,
    compile_chat_template,
    load_gemma4_tokenizer,
    split_training_messages,
    training_messages,
)

SMOKE_PLAN = (("math", 5), ("instruction_following", 1), ("general_qa", 1), ("tool_calling", 1))
SMOKE_MAX_TOKENS = 3000
SMOKE_MATH_MIN_TOKENS = 1500
# The rows of the mix that come closest to the training length without passing it: what a memory check trains on.
VRAM_PROBE_ROWS = 16
VRAM_PROBE_MAX_TOKENS = 8192
MESSAGE_KEYS = ("role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name")


def category_of(row: Mapping[str, Any]) -> str:
    """The pool a row came from. Teacher completions of math prompts carry the split's name as their prefix."""
    prefix = str(row["id"]).split("/", 1)[0]
    return prefix if prefix in mixer.CATEGORIES else "math"


def to_halo_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """The row as Halo's loader should read it: flat columns, with the conversation and the tools as JSON text."""
    messages = [{key: message[key] for key in MESSAGE_KEYS if key in message} for message in row["messages"]]
    messages = training_messages(messages, bool(row["thinking"]))
    return {
        "id": row["id"],
        "category": category_of(row),
        "source": row.get("source"),
        "messages": json.dumps(messages, ensure_ascii=False),
        "tools": json.dumps(row["tools"], ensure_ascii=False) if row.get("tools") else None,
    }


def from_halo_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """What Halo makes of a stored row before it renders it (``resolve_json_value`` on both columns)."""
    messages, thinking = split_training_messages(json.loads(row["messages"]))
    restored: dict[str, Any] = {"id": row["id"], "messages": messages, "thinking": thinking}
    if row.get("tools"):
        restored["tools"] = json.loads(row["tools"])
    return restored


def train_template_text() -> str:
    """The pinned training template with LF line endings, as the launchers hand it to Halo."""
    return EDGETHINK_TRAIN_TEMPLATE.read_bytes().decode("utf-8").replace("\r\n", "\n")


def render_as_halo(tokenizer: Any, stored: Mapping[str, Any], template: str) -> list[int]:
    """Token ids of a stored row as Halo's distillation loader renders it: the pinned template, the row's own
    messages and tools, and no ``enable_thinking``."""
    text = compile_chat_template(template).render(
        messages=json.loads(stored["messages"]),
        tools=json.loads(stored["tools"]) if stored.get("tools") else None,
        add_generation_prompt=False,
        bos_token=BOS,
        eos_token=EOS,
    )
    return tokenizer.encode(text)


def has_reasoning(row: Mapping[str, Any]) -> bool:
    return any(message.get("reasoning_content") or message.get("reasoning") for message in row["messages"])


def common_prefix(first: Sequence[int], second: Sequence[int]) -> int:
    length = 0
    for a, b in zip(first, second):
        if a != b:
            break
        length += 1
    return length


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def iter_jsonl(path: Path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def stored_rows_by_id(path: Path, ids: Sequence[str]) -> list[dict[str, Any]]:
    """The stored rows with these ids, in the order of ``ids``, read from a file that is not held in memory."""
    wanted = set(ids)
    found = {row["id"]: row for row in iter_jsonl(path) if row["id"] in wanted}
    return [found[row_id] for row_id in ids]


class JsonlWriter:
    """Writes rows one at a time and knows the file's size and SHA-256 at the end."""

    def __init__(self, path: Path) -> None:
        self.path, self.rows, self.size, self.digest = path, 0, 0, hashlib.sha256()
        self.handle = open(path, "wb")

    def write(self, row: Mapping[str, Any]) -> None:
        line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        self.handle.write(line)
        self.digest.update(line)
        self.size += len(line)
        self.rows += 1

    def close(self) -> dict[str, Any]:
        self.handle.close()
        return {"file": self.path.name, "rows": self.rows, "bytes": self.size, "sha256": self.digest.hexdigest()}


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    digest, size = hashlib.sha256(), 0
    with open(path, "wb") as handle:  # line by line: a mix of 20,000 long rows does not fit in memory twice
        for row in rows:
            line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            handle.write(line)
            digest.update(line)
            size += len(line)
    return {"file": path.name, "rows": len(rows), "bytes": size, "sha256": digest.hexdigest()}


def finalize(
    mix_dir: Path, name: str, tokenizer: Any = None, *, require_thoughts: bool = False,
    held_out: Optional[Path] = None,
) -> dict[str, Any]:
    """``require_thoughts`` refuses a thinking-on row without reasoning: such a row shows the student an answer
    straight after a prompt at which the teacher opens a thought.

    ``held_out`` is a file of stored rows that are the run's evaluation split (the rows an earlier run held out,
    so that the two held-out losses are the same quantity). They are copied to ``heldout.jsonl`` and no selected
    row with one of their ids, or a repeat of one (``<id>#<n>``), is trained on."""
    tokenizer = tokenizer or load_gemma4_tokenizer()
    held_rows = read_jsonl(held_out) if held_out is not None else []
    held_ids = {row["id"] for row in held_rows}
    selection = json.loads((mix_dir / "mix_manifest.json").read_text(encoding="utf-8"))
    num_selected = 0
    writer = JsonlWriter(mix_dir / "mix.jsonl")  # rows are written as they are checked; the mix is never in memory
    counter = mixer.make_tokenizer_counter(tokenizer)
    halo_rows, lengths, supervised = [], {}, Counter()
    differing, not_hub = [], []
    template = train_template_text()
    channel_start = tokenizer.convert_tokens_to_ids("<|channel>")
    thinking_rows: dict[str, Counter] = {"on": Counter(), "off": Counter()}
    thinking_tokens: dict[str, Counter] = {"on": Counter(), "off": Counter()}
    parity = Counter()
    row_stats, bare, sampled = [], [], Counter()
    for row in iter_jsonl(mix_dir / "mix_rows.jsonl"):
        num_selected += 1
        if str(row["id"]).split("#", 1)[0] in held_ids:
            continue
        if not isinstance(row.get("thinking"), bool):
            raise ValueError(f"row {row['id']!r} does not say whether thinking is on")
        if not row["thinking"] and has_reasoning(row):
            raise ValueError(f"row {row['id']!r} is thinking-off and carries reasoning")
        stored = to_halo_row(row)
        ids = mixer.render_row(tokenizer, row)
        if mixer.render_row(tokenizer, from_halo_row(json.loads(json.dumps(stored)))) != ids:
            differing.append(row["id"])
        # As Halo will render it, against the hub template in the row's thinking mode.
        trained = render_as_halo(tokenizer, json.loads(json.dumps(stored)), template)
        mode = "on" if row["thinking"] else "off"
        if not has_reasoning(row):
            parity[f"thinking_{mode}_rows_identical_to_the_hub_rendering"] += trained == ids
            if trained != ids:
                not_hub.append(row["id"])
        else:
            # Identical up to the first thought; inside it the hub adds the newline the model does not sample.
            shared = common_prefix(trained, ids)
            first_thought = ids.index(channel_start) if channel_start in ids else len(ids)
            parity["rows_with_reasoning_identical_up_to_the_first_thought"] += shared > first_thought
            if shared <= first_thought:
                not_hub.append(row["id"])
        if row["thinking"] and not has_reasoning(row):
            bare.append(row["id"])
        meta = row.get("meta") or {}
        sampled[stored["category"]] += bool(meta.get("renders_back_to_sampled_tokens"))
        writer.write(stored)
        halo_rows.append({"id": stored["id"], "category": stored["category"]})  # the row itself is on disk
        lengths[row["id"]] = len(trained)
        tokens = counter(row)
        row_stats.append({"id": row["id"], "category": stored["category"], "thinking": row["thinking"],
                          "rendered_tokens": len(trained), "supervised_tokens": tokens,
                          "tool_calls": sum(len(m.get("tool_calls") or ()) for m in row["messages"])})
        supervised[stored["category"]] += tokens
        thinking_rows[mode][stored["category"]] += 1
        thinking_tokens[mode][stored["category"]] += tokens
    if differing:
        raise ValueError(f"{len(differing)} rows render differently once stored for Halo, e.g. {differing[:3]}")
    if not_hub:
        raise ValueError(
            f"{len(not_hub)} rows do not render under the training template as the hub template renders them, "
            f"e.g. {not_hub[:3]}"
        )

    if require_thoughts and bare:
        raise ValueError(f"{len(bare)} thinking-on rows carry no thought, e.g. {bare[:3]}")
    files = [writer.close(), write_jsonl(mix_dir / "row_stats.jsonl", row_stats)]
    if held_out is not None:
        files.append(write_jsonl(mix_dir / "heldout.jsonl", held_rows))
    smoke = []
    for category, count in SMOKE_PLAN:
        # Math rows of ordinary length, with their thought channel, not the few-token direct answers.
        low = SMOKE_MATH_MIN_TOKENS if category == "math" else 0
        fitting = [
            row
            for row in halo_rows
            if row["category"] == category and low <= lengths[row["id"]] <= SMOKE_MAX_TOKENS
        ]
        if len(fitting) < count:
            raise ValueError(f"fewer than {count} {category} rows of {low} to {SMOKE_MAX_TOKENS} tokens")
        smoke += sorted(fitting, key=lambda row: row["id"])[:count]
    smoke = stored_rows_by_id(mix_dir / "mix.jsonl", [row["id"] for row in smoke])
    files.append(write_jsonl(mix_dir / "smoke8.jsonl", smoke))
    fitting = [row for row in halo_rows if lengths[row["id"]] <= VRAM_PROBE_MAX_TOKENS]
    longest = sorted(fitting, key=lambda row: (-lengths[row["id"]], row["id"]))[:VRAM_PROBE_ROWS]
    files.append(
        write_jsonl(
            mix_dir / "vram8192_qad.jsonl", stored_rows_by_id(mix_dir / "mix.jsonl", [row["id"] for row in longest])
        )
    )
    for extra in ("mix_rows.jsonl", "grpo_fixture.jsonl", "grpo_fixture_smoke.jsonl", "vram8192_grpo.jsonl"):
        path = mix_dir / extra
        if path.exists():
            digest, size, count = hashlib.sha256(), 0, 0
            with open(path, "rb") as handle:
                for line in handle:
                    digest.update(line)
                    size += len(line)
                    count += bool(line.strip())
            files.append({"file": extra, "rows": count, "bytes": size, "sha256": digest.hexdigest()})

    total = sum(supervised.values())
    rows_by_category = Counter(row["category"] for row in halo_rows)
    token_lengths = sorted(lengths.values())
    return {
        "format_version": 1,
        "name": name,
        "builder": [
            "scripts/edgethink/offline_generation.py math-rows",
            "scripts/edgethink/build_training_pools.py",
            "scripts/edgethink/token_balanced_mix.py",
            "scripts/edgethink/finalize_training_mix.py",
        ],
        "tokenizer": f"{GEMMA4_MODEL_ID}@{GEMMA4_MODEL_REVISION}",
        "rows": len(halo_rows),
        "supervised_tokens": total,
        "categories": {
            category: {
                "rows": rows_by_category[category],
                "supervised_tokens": supervised[category],
                "share_of_supervised_tokens": round(supervised[category] / total, 5),
                "target_share": selection["balance"]["categories"][category]["target_share"],
            }
            for category in mixer.CATEGORIES
        },
        "math_share_of_supervised_tokens": round(supervised["math"] / total, 5),
        "non_math_share_of_supervised_tokens": round(1 - supervised["math"] / total, 5),
        "share_tolerance": mixer.SHARE_TOLERANCE,
        "thinking": {
            "switch": "a thinking-off row starts with the system message __EDGETHINK_NO_THINK__, which the pinned "
            "training template removes; every other row renders thinking on",
            "split_categories": selection.get("thinking_split_categories", []),
            "assignment": selection.get("thinking_off_assignment", {}),
            "rows": {
                category: {mode: thinking_rows[mode][category] for mode in ("on", "off")}
                for category in mixer.CATEGORIES
            },
            "supervised_tokens": {
                category: {mode: thinking_tokens[mode][category] for mode in ("on", "off")}
                for category in mixer.CATEGORIES
            },
            "rows_thinking_off": sum(thinking_rows["off"].values()),
            "rows_thinking_on": sum(thinking_rows["on"].values()),
            "token_id_parity_with_the_hub_template": dict(parity),
            "thinking_on_rows_without_a_thought": len(bare),
            "thoughts_required": bool(require_thoughts),
        },
        "rows_rendering_back_to_the_teachers_sampled_tokens": {
            category: sampled[category] for category in mixer.CATEGORIES
        },
        "tool_rows": {
            "with_a_call": sum(1 for row in row_stats if row["category"] == "tool_calling" and row["tool_calls"]),
            "without_a_call": sum(
                1 for row in row_stats if row["category"] == "tool_calling" and not row["tool_calls"]
            ),
            "single_turn": bool(selection.get("single_turn_tool_rows")),
        },
        "rendered_tokens_per_row": {
            "median": token_lengths[len(token_lengths) // 2],
            "p95": token_lengths[int(0.95 * (len(token_lengths) - 1))],
            "max": token_lengths[-1],
            "rows_over_4096": sum(length > 4096 for length in token_lengths),
            "rows_over_8192": sum(length > 8192 for length in token_lengths),
        },
        "vram_probe_rows": {
            "file": "vram8192_qad.jsonl",
            "rendered_tokens": [lengths[row["id"]] for row in longest],
            "categories": dict(Counter(row["category"] for row in longest)),
        },
        "halo_schema": {
            "conversation_field": "messages (JSON text, parsed by Halo per row)",
            "tools_field": "tools (JSON text or null)",
            "rows_rendering_identically_to_their_selected_form": len(halo_rows),
        },
        "held_out": {
            "file": "heldout.jsonl" if held_out is not None else None,
            "rows": len(held_rows),
            "selected_rows_left_out_of_training": num_selected - len(halo_rows),
            "repeated_rows": sum("#" in str(row["id"]) for row in halo_rows),
        },
        "dedup": selection["dedup"],
        "tool_rows_validated": selection.get("tool_rows_validated"),
        "files": files,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mix-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="the compact, tracked manifest to write")
    parser.add_argument("--sources", type=Path, default=None, help="pools_report.json and teacher statistics to embed")
    parser.add_argument("--supersedes", type=Path, default=None, help="the manifest of the mix this one replaces")
    parser.add_argument("--require-thoughts", action="store_true", help="refuse a thinking-on row without reasoning")
    parser.add_argument("--held-out", type=Path, default=None, help="stored rows that are the evaluation split")
    args = parser.parse_args(argv)
    previous = None
    if args.supersedes is not None:  # read first: --manifest may be the same file
        old = json.loads(args.supersedes.read_text(encoding="utf-8"))
        previous = {
            "name": old["name"],
            "rows": old["rows"],
            "supervised_tokens": old["supervised_tokens"],
            "math_share_of_supervised_tokens": old["math_share_of_supervised_tokens"],
            "thinking": old["thinking"] if isinstance(old["thinking"], str) else "per row",
            "files": {entry["file"]: entry["sha256"] for entry in old["files"]},
        }
    manifest = finalize(args.mix_dir, args.name, require_thoughts=args.require_thoughts, held_out=args.held_out)
    if previous is not None:
        if previous["name"] == manifest["name"]:
            previous = old.get("supersedes")  # a rebuild of the same mix keeps what it replaced
        manifest["supersedes"] = previous
    if args.sources is not None:
        manifest["sources"] = json.loads(args.sources.read_text(encoding="utf-8"))
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.mix_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for category, entry in manifest["categories"].items():
        print(f"{category}: {entry['rows']} rows, {entry['supervised_tokens']:,} supervised tokens, "
              f"share {entry['share_of_supervised_tokens']:.4f} (target {entry['target_share']})")
    print(f"math {manifest['math_share_of_supervised_tokens']:.4f} / "
          f"non-math {manifest['non_math_share_of_supervised_tokens']:.4f}; {manifest['rows']} rows; "
          f"manifest {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
