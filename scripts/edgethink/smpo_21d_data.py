"""Prompt #21D: Bounded SMPO data pipeline, separable header-mask & replay-zero-margin wrappers,
step-0 margin/length-bias audit, smoke/train/gate drivers, and strict+relaxed evaluation scorer.

    python scripts/edgethink/smpo_21d_data.py build-dataset --out artifacts/smpo_21d_arm_b/dataset
    python scripts/edgethink/smpo_21d_data.py preflight-smoke --out /mnt/halo/train_eval/<id>/preflight_audit.json
    python scripts/edgethink/smpo_21d_data.py train configs/edgethink/recipes/smpo_arm_b_21d.yaml --dry-run-config
    python scripts/edgethink/smpo_21d_data.py gate --checkpoint <ckpt> --out <json>
    python scripts/edgethink/smpo_21d_data.py score --smpo-dirs <dir...> --out logs/21d/scores_21d.json

All runtime modifications to Halo's SMPO path live strictly inside this separable wrapper (zero edits to ``halo/``).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import torch

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import launcher_common as common  # noqa: E402
import train_sft  # noqa: E402
import train_smpo  # noqa: E402
from evaluation.gemma4_tokenizer import (  # noqa: E402
    BOS,
    CHANNEL_END,
    EDGETHINK_TRAIN_TEMPLATE,
    EOS,
    MODEL_TURN_PREFIX,
    NO_THINK_SENTINEL,
    THOUGHT_PREFIX,
    TURN_END,
    compile_chat_template,
    load_gemma4_tokenizer,
    split_training_messages,
)

# --- Immutable Prompt #21D artifact pins & budgets --------------------------------------------------------------

VOLUME_ROOT = "/mnt/halo"
ARM_B_PINNED_CKPT = f"{VOLUME_ROOT}/runs/sft_21a_b1_shortest_natural/pinned/checkpoint-350"
ARM_B_MASTER_SHA256 = "6d288887332e091989a1aa6f605fe165f6b06ec6963c7b485051ad49d752eea5"
ARM_B_START_SNAP_SHA256 = "8a09f230b99ad5e03cd7c49103b630278844b3c78916c64698c0bbe7f98dbbdd"
B1_PINNED_CKPT = f"{VOLUME_ROOT}/runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600"
B1_QUANTIZER_REL = "configs/edgethink/exploratory/pilot_b1_w4_attn_down_act.json"
B1_QUANTIZER = REPO_ROOT / B1_QUANTIZER_REL
B1_CLIP_SHA256 = "07efb08dd06862b2588c3b34248f06f68b82ac12f251261ffa95e489c10e12e5"
SMPO_PAIRS_DEFAULT = REPO_ROOT / "artifacts" / "sft_efficiency_20a" / "smpo_pairs.jsonl"
SMPO_PAIRS_SHA256 = "d7227d0f0e9975cd7118a0207a56fadc89c4583e6ddaa43ae144c0b6d4d08dde"
SMPO_21D_RECIPE = REPO_ROOT / "configs" / "edgethink" / "recipes" / "smpo_arm_b_21d.yaml"
VOLUME_DATASET_DIR = f"{VOLUME_ROOT}/datasets/smpo_21d_arm_b/dataset"
GATE_PROMPTS_VOLUME = f"{VOLUME_ROOT}/diagnostics_21a/gate175_prompts.jsonl"

MODEL_HEADER_IDS: tuple[int, ...] = (105, 4368, 107)  # <|turn>model\n
REPLAY_DRAW_SEED = 20261221
REPLAY_TARGET_ROWS = 470
EXPECTED_MATH_PAIRS = 938
EXPECTED_TOTAL_TRAIN_ROWS = EXPECTED_MATH_PAIRS + REPLAY_TARGET_ROWS  # 1,408
EXPECTED_HELDOUT_ROWS = 137
MAX_PROMPT_TOKENS = 1024
MAX_COMPLETION_TOKENS = 8192
MAX_TOTAL_TOKENS = 9216
VRAM_LIMIT_BYTES = 125 * 10**9
MAX_GATE_CODE_FLIP_RATE = 0.03
AUDIT_SAMPLE_SIZE = 64
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261205
IGNORE_INDEX = -100


# --- Helpers ----------------------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            return list(tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            return list(tokenizer.encode(text))
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _normalize_tool_calls_wire(tool_calls: Any) -> Optional[list[dict[str, Any]]]:
    """Serialize tool call arguments to JSON strings so Arrow never unions dict keys across rows."""
    if not tool_calls:
        return None
    normalized = []
    for call in tool_calls:
        fn = dict(call["function"])
        args = fn.get("arguments")
        if isinstance(args, Mapping):
            fn["arguments"] = json.dumps(args, ensure_ascii=False, sort_keys=True)
        elif args is None:
            fn["arguments"] = "{}"
        elif not isinstance(args, str):
            raise ValueError(f"unsupported tool_calls.function.arguments type: {type(args).__name__}")
        normalized.append({"type": str(call.get("type") or "function"), "function": {"name": str(fn["name"]), "arguments": fn["arguments"]}})
    return normalized


def _parse_wire_tool_calls_for_local_render(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Mirror Halo's ``parse_tool_call_arguments`` for local Jinja rendering."""
    out = []
    for message in messages:
        copied = dict(message)
        tcs = copied.get("tool_calls")
        if tcs:
            parsed_calls = []
            for call in tcs:
                fn = dict(call["function"])
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                parsed_calls.append({**call, "function": fn})
            copied["tool_calls"] = parsed_calls
        out.append(copied)
    return out


def _uniform_prompt_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    return [{"role": str(m["role"]), "content": str(m.get("content") or "")} for m in messages]


def _uniform_assistant_message(message: Mapping[str, Any]) -> dict[str, Any]:
    if message.get("role") != "assistant":
        raise ValueError(f"expected assistant message, got role={message.get('role')!r}")
    reasoning = message.get("reasoning_content")
    return {
        "role": "assistant",
        "content": str(message.get("content") or ""),
        "reasoning_content": str(reasoning) if reasoning else None,
        "tool_calls": _normalize_tool_calls_wire(message.get("tool_calls")),
    }


def _sft_row_to_replay_pair(row: Mapping[str, Any], *, row_kind: str) -> dict[str, Any]:
    messages = json.loads(row["messages"]) if isinstance(row["messages"], str) else list(row["messages"])
    conv, thinking = split_training_messages(messages)
    if len(conv) != 2 or conv[-1].get("role") != "assistant":
        raise ValueError(f"row {row.get('id')!r} is not a single-turn user/assistant pair: roles={[m.get('role') for m in conv]}")
    prompt = _uniform_prompt_messages(messages[:-1])
    assistant = _uniform_assistant_message(messages[-1])
    tools_raw = row.get("tools")
    if tools_raw is None:
        tools_str = None
    elif isinstance(tools_raw, str):
        tools_str = tools_raw
    else:
        tools_str = json.dumps(tools_raw, ensure_ascii=False)
    return {
        "id": str(row["id"]),
        "row_kind": row_kind,
        "category": str(row.get("category") or "general"),
        "thinking": bool(thinking),
        "prompt": prompt,
        "chosen": [assistant],
        "rejected": [copy.deepcopy(assistant)],
        "tools": tools_str,
    }


def _math_pair_to_uniform_row(pair: Mapping[str, Any]) -> dict[str, Any]:
    prompt = _uniform_prompt_messages(pair["prompt"])
    chosen = [_uniform_assistant_message(m) for m in pair["chosen"]]
    rejected = [_uniform_assistant_message(m) for m in pair["rejected"]]
    if chosen == rejected:
        raise ValueError(f"math pair {pair.get('id')!r} has identical chosen and rejected")
    return {
        "id": str(pair["id"]),
        "row_kind": "math_pair",
        "category": "math",
        "thinking": True,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "tools": None,
    }


def _largest_remainder_quotas(counts: Mapping[Any, int], total_target: int) -> dict[Any, int]:
    total = sum(counts.values())
    if total < total_target:
        raise ValueError(f"pool size {total} is smaller than target {total_target}")
    exact = {k: (v * total_target) / total for k, v in counts.items()}
    floors = {k: min(counts[k], int(math.floor(exact[k]))) for k in counts}
    rem = total_target - sum(floors.values())
    order = sorted(counts.keys(), key=lambda k: (-(exact[k] - floors[k]), str(k)))
    for k in order:
        if rem <= 0:
            break
        if floors[k] < counts[k]:
            floors[k] += 1
            rem -= 1
    if sum(floors.values()) != total_target:
        raise RuntimeError(f"largest-remainder allocation failed: got {sum(floors.values())}, want {total_target}")
    return floors


def render_pair_tokens_local(
    row: Mapping[str, Any],
    tokenizer: Any,
    compiled_template: Any,
) -> dict[str, Any]:
    """Mirror Halo's ``render_preference_row`` + ``tokenize_preference_row`` locally for exact invariant checks."""
    tools = json.loads(row["tools"]) if isinstance(row.get("tools"), str) else row.get("tools")
    prompt_msgs = _parse_wire_tool_calls_for_local_render(row["prompt"])
    chosen_msgs = _parse_wire_tool_calls_for_local_render(row["chosen"])
    rejected_msgs = _parse_wire_tool_calls_for_local_render(row["rejected"])

    prompt_text = compiled_template.render(
        messages=prompt_msgs, tools=tools, add_generation_prompt=False, bos_token=BOS, eos_token=EOS
    )
    chosen_full = compiled_template.render(
        messages=prompt_msgs + chosen_msgs, tools=tools, add_generation_prompt=False, bos_token=BOS, eos_token=EOS
    )
    rejected_full = compiled_template.render(
        messages=prompt_msgs + rejected_msgs, tools=tools, add_generation_prompt=False, bos_token=BOS, eos_token=EOS
    )
    if not chosen_full.startswith(prompt_text) or not rejected_full.startswith(prompt_text):
        raise ValueError(f"prefix invariant violated on row {row.get('id')!r}")

    prompt_ids = _encode_text(tokenizer, prompt_text)
    chosen_full_ids = _encode_text(tokenizer, chosen_full)
    rejected_full_ids = _encode_text(tokenizer, rejected_full)
    split = len(prompt_ids)
    if chosen_full_ids[:split] != prompt_ids or rejected_full_ids[:split] != prompt_ids:
        split -= 1
    return {
        "prompt_text": prompt_text,
        "chosen_text": chosen_full[len(prompt_text) :],
        "rejected_text": rejected_full[len(prompt_text) :],
        "prompt_input_ids": prompt_ids[:split],
        "chosen_input_ids": chosen_full_ids[split:],
        "rejected_input_ids": rejected_full_ids[split:],
    }


def build_smpo_21d_dataset(
    out_dir: Path,
    *,
    pairs_path: Path = SMPO_PAIRS_DEFAULT,
    source_mix: Optional[Path] = None,
    prompt19_dataset: Optional[Path] = None,
    replay_target: int = REPLAY_TARGET_ROWS,
    seed: int = REPLAY_DRAW_SEED,
    check_sha: bool = True,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Build the #21D SMPO ``DatasetDict`` (938 math pairs + 470 stratified general replay rows; 137 held-out rows)."""
    import datasets  # noqa: PLC0415
    import finalize_training_mix as tm  # noqa: PLC0415
    import sft_efficiency_data as sed  # noqa: PLC0415

    source_mix = source_mix or sed.SOURCE_MIX
    if prompt19_dataset is None:
        default_p19 = sed.PROMPT19_DIR / "opd_w3_g32_mix" / "dataset"
        prompt19_dataset = default_p19 if default_p19.is_dir() else None

    pairs_sha = sha256_file(pairs_path)
    if check_sha and pairs_sha != SMPO_PAIRS_SHA256:
        raise ValueError(f"{pairs_path}: SHA-256 {pairs_sha} != expected {SMPO_PAIRS_SHA256}")

    raw_pairs = list(sed.iter_jsonl(pairs_path))
    if check_sha and len(raw_pairs) != EXPECTED_MATH_PAIRS:
        raise ValueError(f"expected {EXPECTED_MATH_PAIRS} math pairs, got {len(raw_pairs)}")

    tokenizer = tokenizer or load_gemma4_tokenizer()
    template_text = EDGETHINK_TRAIN_TEMPLATE.read_text(encoding="utf-8").replace("\r\n", "\n")
    compiled = compile_chat_template(template_text)

    math_rows = [_math_pair_to_uniform_row(pair) for pair in raw_pairs]

    # Exact Prompt #19 / #21A 3,193-row general replay block + unchanged 137-row held-out split.
    share = sed.prompt19_general_share()
    general_pool_raw, general_check = sed.general_rows(source_mix, share, prompt19_dataset)
    heldout_raw = list(sed.iter_jsonl(source_mix / "heldout.jsonl"))

    # Overlap check on math rows against held-out and retention evaluation prompts.
    math_overlap_rows = [
        {"id": f"sft20a/{p['id'].split('/', 1)[1]}/g0", "messages": json.dumps([*p["prompt"], *p["chosen"]], ensure_ascii=False)}
        for p in raw_pairs
    ]
    overlaps = sed.overlap_checks(math_overlap_rows, heldout_raw)

    # Filter the 3,193 general pool to prompt_tokens <= MAX_PROMPT_TOKENS so zero replay rows lose <bos> or tools.
    eligible_by_stratum: dict[tuple[str, bool], list[dict[str, Any]]] = {}
    filtered_over_prompt: list[dict[str, Any]] = []
    full_stratum_counts: Counter = Counter()
    for raw_row in general_pool_raw:
        pair_row = _sft_row_to_replay_pair(raw_row, row_kind="general_replay")
        stratum = (pair_row["category"], pair_row["thinking"])
        full_stratum_counts[stratum] += 1
        tok = render_pair_tokens_local(pair_row, tokenizer, compiled)
        if len(tok["prompt_input_ids"]) > MAX_PROMPT_TOKENS:
            filtered_over_prompt.append({"id": pair_row["id"], "category": pair_row["category"], "prompt_tokens": len(tok["prompt_input_ids"])})
            continue
        eligible_by_stratum.setdefault(stratum, []).append(pair_row)

    eligible_counts = {k: len(v) for k, v in eligible_by_stratum.items()}
    quotas = _largest_remainder_quotas(eligible_counts, replay_target)
    rng = random.Random(seed)
    replay_rows: list[dict[str, Any]] = []
    for stratum in sorted(quotas):
        pool = sorted(eligible_by_stratum[stratum], key=lambda r: r["id"])
        replay_rows.extend(rng.sample(pool, quotas[stratum]))

    heldout_rows = [_sft_row_to_replay_pair(r, row_kind="heldout_eval") for r in heldout_raw]

    train_rows = [*math_rows, *replay_rows]
    random.Random(seed).shuffle(train_rows)

    features = datasets.Features({
        "id": datasets.Value("string"),
        "row_kind": datasets.Value("string"),
        "category": datasets.Value("string"),
        "thinking": datasets.Value("bool"),
        "prompt": [{"role": datasets.Value("string"), "content": datasets.Value("string")}],
        "chosen": [{
            "role": datasets.Value("string"),
            "content": datasets.Value("string"),
            "reasoning_content": datasets.Value("string"),
            "tool_calls": [{
                "type": datasets.Value("string"),
                "function": {"name": datasets.Value("string"), "arguments": datasets.Value("string")},
            }],
        }],
        "rejected": [{
            "role": datasets.Value("string"),
            "content": datasets.Value("string"),
            "reasoning_content": datasets.Value("string"),
            "tool_calls": [{
                "type": datasets.Value("string"),
                "function": {"name": datasets.Value("string"), "arguments": datasets.Value("string")},
            }],
        }],
        "tools": datasets.Value("string"),
    })

    ds_dict = datasets.DatasetDict({
        "train": datasets.Dataset.from_list(train_rows, features=features),
        "test": datasets.Dataset.from_list(heldout_rows, features=features),
    })
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(out_dir))

    # Reload from Arrow on disk and verify every single row: lengths, header prefix, replay/math invariants,
    # and exact token-for-token parity against render_as_halo on all replay & held-out rows.
    reloaded = datasets.load_from_disk(str(out_dir))
    raw_by_id = {r["id"]: r for r in [*general_pool_raw, *heldout_raw]}
    split_stats: dict[str, Any] = {}
    for split_name in ("train", "test"):
        max_p = max_c = max_r = max_tot = 0
        trunc_p = trunc_c = header_ok = parity_checked = parity_ok = 0
        math_distinct = replay_identical = 0
        for row in reloaded[split_name]:
            tok = render_pair_tokens_local(row, tokenizer, compiled)
            p_ids, c_ids, r_ids = tok["prompt_input_ids"], tok["chosen_input_ids"], tok["rejected_input_ids"]
            max_p = max(max_p, len(p_ids))
            max_c = max(max_c, len(c_ids))
            max_r = max(max_r, len(r_ids))
            max_tot = max(max_tot, len(p_ids) + max(len(c_ids), len(r_ids)))
            if len(p_ids) > MAX_PROMPT_TOKENS:
                trunc_p += 1
            if len(c_ids) > MAX_COMPLETION_TOKENS or len(r_ids) > MAX_COMPLETION_TOKENS:
                trunc_c += 1
            if tuple(c_ids[: len(MODEL_HEADER_IDS)]) != MODEL_HEADER_IDS or tuple(r_ids[: len(MODEL_HEADER_IDS)]) != MODEL_HEADER_IDS:
                raise ValueError(f"row {row['id']} does not start with {MODEL_HEADER_IDS}")
            header_ok += 1
            if row["row_kind"] == "math_pair":
                if c_ids == r_ids:
                    raise ValueError(f"math pair {row['id']} collapsed to chosen == rejected after tokenization")
                math_distinct += 1
            else:
                if c_ids != r_ids:
                    raise ValueError(f"replay row {row['id']} has chosen != rejected after tokenization")
                replay_identical += 1
                expected_ids = tm.render_as_halo(tokenizer, raw_by_id[row["id"]], template_text)
                parity_checked += 1
                if p_ids + c_ids != expected_ids:
                    raise ValueError(f"Arrow roundtrip token mismatch on {row['id']}")
                parity_ok += 1
            if not row["thinking"]:
                if "<|think|>" in tok["prompt_text"] or THOUGHT_PREFIX in tok["chosen_text"]:
                    raise ValueError(f"thinking-off row {row['id']} leaked thought tokens")
        if trunc_p or trunc_c:
            raise ValueError(f"{split_name}: found truncated rows (prompt={trunc_p}, comp={trunc_c})")
        split_stats[split_name] = {
            "rows": len(reloaded[split_name]),
            "math_pairs_distinct": math_distinct,
            "replay_rows_identical": replay_identical,
            "header_prefix_verified": header_ok,
            "sft_parity_verified": f"{parity_ok}/{parity_checked}",
            "max_prompt_tokens": max_p,
            "max_chosen_tokens": max_c,
            "max_rejected_tokens": max_r,
            "max_total_tokens": max_tot,
            "truncated_prompt": trunc_p,
            "truncated_completion": trunc_c,
        }

    manifest = {
        "schema_version": 1,
        "dataset_dir": str(out_dir),
        "smpo_pairs_sha256": pairs_sha,
        "general_pool_check": general_check,
        "filtered_general_over_max_prompt": {"count": len(filtered_over_prompt), "rows": filtered_over_prompt},
        "replay_seed": seed,
        "replay_target_rows": replay_target,
        "replay_strata_full_pool": {f"{c}|{'on' if t else 'off'}": n for (c, t), n in sorted(full_stratum_counts.items())},
        "replay_strata_drawn": {f"{c}|{'on' if t else 'off'}": n for (c, t), n in sorted(quotas.items())},
        "train_composition": {
            "total": len(train_rows),
            "math_pairs": len(math_rows),
            "general_replay": len(replay_rows),
            "math_share": round(len(math_rows) / len(train_rows), 4),
            "replay_share": round(len(replay_rows) / len(train_rows), 4),
            "by_category": dict(Counter(r["category"] for r in train_rows)),
            "by_thinking": {"on": sum(r["thinking"] for r in train_rows), "off": sum(not r["thinking"] for r in train_rows)},
        },
        "overlaps": overlaps,
        "arrow_roundtrip_verification": split_stats,
    }
    _write_json(out_dir.parent / "manifest.json", manifest)
    return manifest


# --- Separable Runtime Wrappers (ZERO halo/ edits!) -------------------------------------------------------------


def shift_model_header_prefix_row(
    row: Mapping[str, Any],
    *,
    header_ids: Sequence[int] = MODEL_HEADER_IDS,
) -> dict[str, Any]:
    """Shift ONLY the exact leading 3-token ``<|turn>model\\n`` prefix from ``chosen_input_ids`` and
    ``rejected_input_ids`` onto the tail of ``prompt_input_ids``.

    Never strips later occurrences of ``header_ids`` inside the completion. Fails loud if either side does not open
    with ``header_ids`` or would become empty after shifting.
    """
    hdr = list(header_ids)
    n = len(hdr)
    prompt = list(row["prompt_input_ids"])
    chosen = list(row["chosen_input_ids"])
    rejected = list(row["rejected_input_ids"])
    if len(chosen) <= n or chosen[:n] != hdr:
        raise ValueError(
            f"chosen_input_ids does not start with expected {n}-token model header {hdr}: head={chosen[: n + 2]}"
        )
    if len(rejected) <= n or rejected[:n] != hdr:
        raise ValueError(
            f"rejected_input_ids does not start with expected {n}-token model header {hdr}: head={rejected[: n + 2]}"
        )
    return {
        **row,
        "prompt_input_ids": prompt + hdr,
        "chosen_input_ids": chosen[n:],
        "rejected_input_ids": rejected[n:],
    }


def _count_subsequence(seq: Sequence[int], sub: Sequence[int]) -> int:
    n = len(sub)
    if n == 0 or len(seq) < n:
        return 0
    return sum(1 for i in range(len(seq) - n + 1) if list(seq[i : i + n]) == list(sub))


def apply_header_prefix_shift(dataset: Any, *, header_ids: Sequence[int] = MODEL_HEADER_IDS) -> tuple[Any, dict[str, Any]]:
    """Map :func:`shift_model_header_prefix_row` once over a prepared tokenized SMPO dataset."""
    if dataset is None:
        return None, {"rows_shifted": 0}
    if isinstance(dataset, dict):
        shifted_map = {}
        stats_map = {}
        for key, split in dataset.items():
            shifted_map[key], stats_map[key] = apply_header_prefix_shift(split, header_ids=header_ids)
        return shifted_map, stats_map

    shifted = dataset.map(
        lambda row: shift_model_header_prefix_row(row, header_ids=header_ids),
        desc="Shifting leading 3-token model header into prompt_input_ids",
        load_from_cache_file=False,
    )
    min_c = min_r = None
    max_tot = 0
    mid_headers = 0
    for row in shifted:
        p_len, c_ids, r_ids = len(row["prompt_input_ids"]), row["chosen_input_ids"], row["rejected_input_ids"]
        min_c = len(c_ids) if min_c is None else min(min_c, len(c_ids))
        min_r = len(r_ids) if min_r is None else min(min_r, len(r_ids))
        max_tot = max(max_tot, p_len + max(len(c_ids), len(r_ids)))
        mid_headers += _count_subsequence(c_ids, header_ids) + _count_subsequence(r_ids, header_ids)
    return shifted, {
        "rows_shifted": len(shifted),
        "header_ids": list(header_ids),
        "min_chosen_len_after": min_c,
        "min_rejected_len_after": min_r,
        "max_total_len": max_tot,
        "mid_completion_header_occurrences_preserved": mid_headers,
    }


def detect_replay_rows(batch: Mapping[str, torch.Tensor]) -> list[bool]:
    """Identify general-capability replay rows in a collated SMPO batch via exact unpadded token equality
    ``torch.equal(chosen_ids_i, rejected_ids_i)``."""
    chosen_ids = batch["chosen_input_ids"]
    rejected_ids = batch["rejected_input_ids"]
    chosen_mask = batch.get("chosen_attention_mask")
    rejected_mask = batch.get("rejected_attention_mask")
    flags: list[bool] = []
    for i in range(chosen_ids.size(0)):
        c_i = chosen_ids[i][chosen_mask[i].bool()] if chosen_mask is not None else chosen_ids[i]
        r_i = rejected_ids[i][rejected_mask[i].bool()] if rejected_mask is not None else rejected_ids[i]
        flags.append(bool(torch.equal(c_i, r_i)))
    return flags


class ReplayAwareSMPOObjective:
    """Thin proxy around Halo's frozen ``SMPOObjective`` that zeroes ``margin_losses[i]`` on ``chosen == rejected``
    replay rows (eliminating spurious asymmetric-clipping margin gradients) while delegating all other behavior."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._active_replay_flags: Optional[list[bool]] = None
        self.last_call: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def set_active_replay_flags(self, flags: Optional[Sequence[bool]]) -> None:
        self._active_replay_flags = None if flags is None else [bool(x) for x in flags]

    def margin_loss(
        self, chosen_logps: torch.Tensor, rejected_logps: torch.Tensor, target_margin: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw_losses, chosen_rewards, rejected_rewards = self._inner.margin_loss(
            chosen_logps, rejected_logps, target_margin
        )
        flags = self._active_replay_flags
        if flags is None:
            replay_mask = torch.zeros(raw_losses.shape, dtype=torch.bool, device=raw_losses.device)
        else:
            if len(flags) != raw_losses.numel():
                raise ValueError(
                    f"replay mask length {len(flags)} does not match margin_losses size {raw_losses.numel()}"
                )
            replay_mask = torch.tensor(flags, dtype=torch.bool, device=raw_losses.device).view_as(raw_losses)
        # torch.where with a constant zero prevents any gradient from flowing through the replay margin branch.
        masked_losses = torch.where(replay_mask, raw_losses.new_zeros(()), raw_losses)
        scaled = self._inner.beta * (chosen_logps.detach() - rejected_logps.detach() - float(target_margin))
        self.last_call = {
            "replay_mask": replay_mask.detach(),
            "raw_margin_losses": raw_losses.detach(),
            "masked_margin_losses": masked_losses.detach(),
            "active_margin_mask": (scaled < 0).detach(),
            "chosen_rewards": chosen_rewards.detach(),
            "rejected_rewards": rejected_rewards.detach(),
            "target_margin": float(target_margin),
        }
        return masked_losses, chosen_rewards, rejected_rewards


def smpo_21d_observer(record: dict[str, Any], *, header_ids: Sequence[int] = MODEL_HEADER_IDS) -> train_sft.Observer:
    """Attach #21D's exact 3-token header prefix shift and replay zero-margin + telemetry wrappers to ``SMPOTrainer``."""

    def observe(trainer: Any, state: dict[str, Any]) -> Callable[[], None]:
        trainer.train_dataset, train_shift = apply_header_prefix_shift(trainer.train_dataset, header_ids=header_ids)
        trainer.eval_dataset, eval_shift = apply_header_prefix_shift(trainer.eval_dataset, header_ids=header_ids)
        record["header_shift"] = {"train": train_shift, "eval": eval_shift}
        state["smpo_21d_header_shift"] = record["header_shift"]

        orig_objective = trainer.objective
        replay_objective = ReplayAwareSMPOObjective(orig_objective)
        trainer.objective = replay_objective
        orig_get_batch_loss_metrics = trainer.get_batch_loss_metrics

        counters = {
            "train_math_rows": 0,
            "train_replay_rows": 0,
            "train_math_active_rows": 0,
            "eval_math_rows": 0,
            "eval_replay_rows": 0,
            "max_replay_masked_margin_loss": 0.0,
            "max_replay_raw_margin_loss": 0.0,
        }
        record["runtime_counters"] = counters

        def wrapped_get_batch_loss_metrics(model: Any, batch: dict[str, torch.Tensor], train_eval: str = "train"):
            prefix = "eval_" if train_eval == "eval" else ""
            replay_flags = detect_replay_rows(batch)
            replay_objective.set_active_replay_flags(replay_flags)
            try:
                total_loss, metrics, rewards = orig_get_batch_loss_metrics(model, batch, train_eval=train_eval)
            finally:
                replay_objective.set_active_replay_flags(None)

            last = replay_objective.last_call
            real_pairs = trainer.eval_split_rows(batch["prompt_input_ids"].size(0)) if train_eval == "eval" else None
            kept = len(replay_flags) if real_pairs is None else int(real_pairs)
            kept_flags = replay_flags[:kept]
            n_replay = sum(kept_flags)
            n_math = kept - n_replay

            replay_mask = last["replay_mask"][:kept]
            math_mask = ~replay_mask
            raw_ml = last["raw_margin_losses"][:kept]
            masked_ml = last["masked_margin_losses"][:kept]
            active_mask = last["active_margin_mask"][:kept]
            c_rew = last["chosen_rewards"][:kept]
            r_rew = last["rejected_rewards"][:kept]

            if n_replay > 0:
                max_masked = float(masked_ml[replay_mask].abs().max().item())
                max_raw = float(raw_ml[replay_mask].abs().max().item())
                if max_masked != 0.0:
                    raise RuntimeError(f"replay row had non-zero masked margin loss: {max_masked}")
                counters["max_replay_masked_margin_loss"] = max(counters["max_replay_masked_margin_loss"], max_masked)
                counters["max_replay_raw_margin_loss"] = max(counters["max_replay_raw_margin_loss"], max_raw)

            if train_eval == "train":
                counters["train_math_rows"] += n_math
                counters["train_replay_rows"] += n_replay
                counters["train_math_active_rows"] += int((active_mask & math_mask).sum().item())
            else:
                counters["eval_math_rows"] += n_math
                counters["eval_replay_rows"] += n_replay

            # Unconditional batch fractions returned in Halo's metrics dict.
            if kept > 0:
                metrics[f"{prefix}math_pair_fraction"] = n_math / kept
                metrics[f"{prefix}replay_row_fraction"] = n_replay / kept
            else:
                metrics[f"{prefix}math_pair_fraction"] = 0.0
                metrics[f"{prefix}replay_row_fraction"] = 0.0

            # Conditional means recorded directly into Halo's WorldMetrics with exact row weights (0-weight skips cleanly).
            stored = getattr(trainer, "_stored_metrics", None)
            if stored is not None:
                wm = stored[train_eval]
                chosen_sft = metrics[f"{prefix}sft_loss/chosen"]
                if n_math > 0:
                    math_active_rate = active_mask[math_mask].float().mean()
                    math_ml_mean = masked_ml[math_mask].mean()
                    math_margin_mean = (c_rew[math_mask] - r_rew[math_mask]).mean()
                    math_acc_mean = (c_rew[math_mask] > r_rew[math_mask]).float().mean()
                else:
                    zero = raw_ml.new_zeros(())
                    math_active_rate = math_ml_mean = math_margin_mean = math_acc_mean = zero
                wm.mean(f"{prefix}math_active_margin_rate", math_active_rate, n_math)
                wm.mean(f"{prefix}math_margin_loss", math_ml_mean, n_math)
                wm.mean(f"{prefix}math_rewards/margins", math_margin_mean, n_math)
                wm.mean(f"{prefix}math_rewards/accuracies", math_acc_mean, n_math)
                wm.mean(f"{prefix}sft_loss/math", chosen_sft, n_math if (n_math > 0 and n_replay == 0) else 0)
                wm.mean(f"{prefix}sft_loss/replay", chosen_sft, n_replay if (n_replay > 0 and n_math == 0) else 0)

            return total_loss, metrics, rewards

        trainer.get_batch_loss_metrics = wrapped_get_batch_loss_metrics

        def finish() -> None:
            trainer.objective = orig_objective
            trainer.get_batch_loss_metrics = orig_get_batch_loss_metrics

        return finish

    return observe


# --- Recipe validation & wrapped SMPO launcher ------------------------------------------------------------------


def validate_smpo_21d_recipe(halo: Mapping[str, Any], edge: Mapping[str, Any]) -> dict[str, Any]:
    plan = train_smpo.validate_smpo_recipe(halo, edge)
    problems = []
    if halo.get("chosen_sft_ratio") != 1.0:
        problems.append(f"chosen_sft_ratio is {halo.get('chosen_sft_ratio')!r}, required 1.0")
    if halo.get("tools_field") != "tools":
        problems.append(f"tools_field is {halo.get('tools_field')!r}, required 'tools' for tool-calling replay rows")
    if edge.get("start_checkpoint") != ARM_B_PINNED_CKPT:
        problems.append(f"start_checkpoint is {edge.get('start_checkpoint')!r}, required immutable Arm B-350 {ARM_B_PINNED_CKPT!r}")
    if edge.get("start_snap_sha256") != ARM_B_START_SNAP_SHA256:
        problems.append(f"start_snap_sha256 is {edge.get('start_snap_sha256')!r}, required {ARM_B_START_SNAP_SHA256!r}")
    if problems:
        raise common.RecipeError(problems)
    plan["smpo_21d_wrappers"] = [
        "shift_model_header_prefix_row ([105, 4368, 107] -> prompt_input_ids tail, dual-pathway mask)",
        "ReplayAwareSMPOObjective (exact 0.0 margin_loss on chosen == rejected general replay rows)",
    ]
    return plan


def run_train_21d(
    recipe_path: Path,
    *,
    sets: Sequence[str] = (),
    overrides: Sequence[str] = (),
    dry_run: bool = False,
    smoke_metrics: Optional[Path] = None,
    stop_at_step: Optional[int] = None,
    abort_above_eval_loss: Optional[float] = None,
    abort_eval_loss_jump: Optional[float] = None,
) -> int:
    halo, edge = common.load_recipe(recipe_path)
    try:
        common.apply_sets(halo, sets)
        plan = validate_smpo_21d_recipe(halo, edge)
    except common.RecipeError as error:
        for problem in error.problems:
            print(f"recipe problem: {problem}")
        return 2
    print(json.dumps(plan, indent=2))
    if dry_run:
        print("dry run: the #21D SMPO recipe is valid; nothing was loaded")
        return 0
    obs_record: dict[str, Any] = {}
    state = train_sft.run_halo_script(
        halo,
        plan,
        overrides,
        smoke_metrics=smoke_metrics,
        stop_at_step=stop_at_step,
        abort_above_eval_loss=abort_above_eval_loss,
        abort_eval_loss_jump=abort_eval_loss_jump,
        observers=[smpo_21d_observer(obs_record)],
    )
    if smoke_metrics is not None:
        stats_path = Path(smoke_metrics).with_name(Path(smoke_metrics).stem + "_21d_stats.json")
        _write_json(stats_path, obs_record)
    return train_sft.report_run(state)


# --- GPU Preflight, Step-0 64-Pair Audit & 2-Step Smoke (Halo hopper-1.3.0 image) -------------------------------


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else None


def _ranks(vals: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    return _pearson(_ranks(xs), _ranks(ys))


def _dist_summary(vals: Sequence[float]) -> dict[str, float]:
    ordered = sorted(vals)
    n = len(ordered)
    cuts = statistics.quantiles(ordered, n=100, method="inclusive") if n >= 2 else [ordered[0]] * 99
    return {
        "n": n,
        "mean": round(statistics.fmean(ordered), 6),
        "sd": round(statistics.stdev(ordered), 6) if n >= 2 else 0.0,
        "min": round(ordered[0], 6),
        "p10": round(cuts[9], 6),
        "p25": round(cuts[24], 6),
        "median": round(statistics.median(ordered), 6),
        "p75": round(cuts[74], 6),
        "p90": round(cuts[89], 6),
        "max": round(ordered[-1], 6),
    }


def run_preflight_and_smoke(
    out_json: Path,
    *,
    dataset_dir: str = VOLUME_DATASET_DIR,
    recipe_path: Path = SMPO_21D_RECIPE,
    audit_n: int = AUDIT_SAMPLE_SIZE,
) -> dict[str, Any]:
    """Full in-image GPU preflight & smoke audit under immutable Arm B-350:
    1. Hash check on Arm B-350 master safetensors + clip file.
    2. Halo's own ``prepare_preference_datasets`` + ``tokenize_preference_row`` on all 1,408 train + 137 eval rows.
    3. Live GPU autograd verification of dual-pathway 3-token header shift (incl. mid-completion header + NO_THINK
       thinking-off replay row) and replay zero-margin fix.
    4. Step-0 64-pair margin-activity & length-bias audit under live Arm B-350 (unclipped vs clipped) + 8 replay rows.
    5. Clean subprocess 2-step SMPO smoke in ``/tmp`` verifying 258/258 finite nonzero grads, peak VRAM < 125 GB,
       and save -> reload -> export snap parity.
    """
    import datasets  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    from halo.data.collators.smpo import DataCollatorForSMPO, concatenate_pairs  # noqa: PLC0415
    from halo.data.pipeline.preferences import prepare_preference_datasets, tokenize_preference_row  # noqa: PLC0415
    from halo.data.turn_markers import ends_with_terminator, resolve_eos_token_ids  # noqa: PLC0415
    from halo.entrypoints.model_setup import apply_text_path_padding_side, apply_tokenizer_window  # noqa: PLC0415
    from halo.kernels.logprobs import LABEL_IGNORE_INDEX, next_token_logprobs  # noqa: PLC0415
    from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer  # noqa: PLC0415
    from halo.trainers.preference.smpo_objective import SMPOObjective, cp_global_mean  # noqa: PLC0415
    from integrations.halo.runtime_patch import gemma4_attn_implementation  # noqa: PLC0415
    from quantization import wrap_decoder_linears  # noqa: PLC0415
    from quantization.fixed_clip import (  # noqa: PLC0415
        apply_exploratory_quantizer,
        load_exploratory_quantizer,
        stored_snap_sha256,
        wrapped_snap_sha256,
    )

    started = time.monotonic()
    scratch = Path("/tmp/edgethink_21d_preflight_smoke")
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "stage": "preflight_and_smoke_21d",
        "dataset_dir": dataset_dir,
        "recipe": str(recipe_path.relative_to(REPO_ROOT)),
        "passed": False,
    }
    try:
        # 1. Verify immutable Arm B-350 master & clip SHA-256 on Volume.
        arm_b_weights = Path(ARM_B_PINNED_CKPT) / "model.safetensors"
        arm_b_sha = sha256_file(arm_b_weights)
        if arm_b_sha != ARM_B_MASTER_SHA256:
            raise RuntimeError(f"Arm B-350 master SHA mismatch: {arm_b_sha} != {ARM_B_MASTER_SHA256}")
        spec = load_exploratory_quantizer(B1_QUANTIZER)
        clip_sha = sha256_file(Path(spec["clip_factors"]["file"]))
        if clip_sha != B1_CLIP_SHA256:
            raise RuntimeError(f"clip file SHA mismatch: {clip_sha} != {B1_CLIP_SHA256}")
        report["immutable_inputs"] = {
            "arm_b_master_sha256": arm_b_sha,
            "clip_file_sha256": clip_sha,
            "verified": True,
        }

        # 2. Parse recipe with Halo's own parser & tokenize all 1,408 train + 137 eval rows through Halo's pipeline.
        import check_recipes  # noqa: PLC0415

        halo_cfg, edge_cfg = common.load_recipe(recipe_path)
        plan = validate_smpo_21d_recipe(halo_cfg, edge_cfg)
        parser = check_recipes.parser_for(plan["halo_script"])
        parsed = parser.parse_dict(parser.load_values([str(common.write_halo_config(halo_cfg))]))
        script_args, smpo_config = parsed[0], parsed[1]

        processing = load_processing_class(ARM_B_PINNED_CKPT)
        tokenizer = apply_tokenizer_window(script_args, None, resolve_tokenizer(processing), smpo_config.max_length)
        apply_text_path_padding_side(tokenizer, False)
        hf_config = transformers.AutoConfig.from_pretrained(ARM_B_PINNED_CKPT)
        gen_config = transformers.GenerationConfig.from_pretrained(ARM_B_PINNED_CKPT)
        eos_ids = resolve_eos_token_ids(tokenizer, hf_config, gen_config)
        max_len, max_p, max_c = smpo_config.resolve_length_budget()

        raw_ds = datasets.load_from_disk(dataset_dir)
        train_rendered, eval_rendered = prepare_preference_datasets(
            raw_ds["train"], raw_ds["test"], tokenizer, num_proc=4, tools_field=script_args.tools_field
        )

        def tok_map(split_ds, raw_split):
            tok_rows = []
            max_p_seen = max_c_seen = max_r_seen = max_tot_seen = 0
            truncated = header_bad = nothink_checked = nothink_clean = 0
            for idx, (row, raw_row) in enumerate(zip(split_ds, raw_split)):
                item = tokenize_preference_row(
                    row,
                    tokenizer,
                    max_prompt_length=max_p,
                    max_completion_length=max_c,
                    truncation_mode=smpo_config.truncation_mode,
                    eos_token_ids=eos_ids,
                )
                p_ids, c_ids, r_ids = item["prompt_input_ids"], item["chosen_input_ids"], item["rejected_input_ids"]
                max_p_seen = max(max_p_seen, len(p_ids))
                max_c_seen = max(max_c_seen, len(c_ids))
                max_r_seen = max(max_r_seen, len(r_ids))
                max_tot_seen = max(max_tot_seen, len(p_ids) + max(len(c_ids), len(r_ids)))
                if tuple(c_ids[:3]) != MODEL_HEADER_IDS or tuple(r_ids[:3]) != MODEL_HEADER_IDS:
                    header_bad += 1
                if not ends_with_terminator(c_ids, tokenizer, eos_ids) or not ends_with_terminator(r_ids, tokenizer, eos_ids):
                    truncated += 1
                if not raw_row["thinking"]:
                    nothink_checked += 1
                    p_dec = tokenizer.decode(p_ids, skip_special_tokens=False)
                    c_dec = tokenizer.decode(c_ids, skip_special_tokens=False)
                    if "<|think|>" not in p_dec and THOUGHT_PREFIX not in c_dec and tuple(c_ids[:3]) == MODEL_HEADER_IDS:
                        nothink_clean += 1
                tok_rows.append({
                    **item,
                    "id": raw_row["id"],
                    "row_kind": raw_row["row_kind"],
                    "category": raw_row["category"],
                    "thinking": bool(raw_row["thinking"]),
                })
            return tok_rows, {
                "rows": len(tok_rows),
                "max_prompt_tokens": max_p_seen,
                "max_chosen_tokens": max_c_seen,
                "max_rejected_tokens": max_r_seen,
                "max_total_tokens": max_tot_seen,
                "header_bad": header_bad,
                "missing_terminator_or_truncated": truncated,
                "nothink_checked": nothink_checked,
                "nothink_clean": nothink_clean,
            }

        train_tok_rows, train_tok_stats = tok_map(train_rendered, raw_ds["train"])
        eval_tok_rows, eval_tok_stats = tok_map(eval_rendered, raw_ds["test"])
        if train_tok_stats["header_bad"] or eval_tok_stats["header_bad"]:
            raise RuntimeError(f"Halo tokenization header mismatch: {train_tok_stats} / {eval_tok_stats}")
        if train_tok_stats["missing_terminator_or_truncated"] or eval_tok_stats["missing_terminator_or_truncated"]:
            raise RuntimeError(f"Halo tokenization missing terminator: {train_tok_stats} / {eval_tok_stats}")
        if train_tok_stats["nothink_checked"] != train_tok_stats["nothink_clean"]:
            raise RuntimeError(f"thinking-off verification failed: {train_tok_stats}")
        report["halo_data_audit"] = {
            "parsed_dataclasses": [type(x).__name__ for x in parsed],
            "eos_token_ids": sorted(eos_ids),
            "budget": {"max_length": max_len, "max_prompt_length": max_p, "max_completion_length": max_c},
            "smpo_defaults": {
                "beta": smpo_config.beta,
                "initial_margin": smpo_config.initial_margin,
                "target_margin": smpo_config.target_margin,
                "use_margin_schedule": smpo_config.use_margin_schedule,
                "lower_clip_percentile": smpo_config.lower_clip_percentile,
                "upper_clip_percentile": smpo_config.upper_clip_percentile,
                "min_log_prob": smpo_config.min_log_prob,
                "chosen_sft_ratio": smpo_config.chosen_sft_ratio,
                "loss_type": smpo_config.loss_type,
            },
            "seq_logps_is_per_token_mean": True,
            "train": train_tok_stats,
            "eval": eval_tok_stats,
        }
        print(f"Halo data audit PASSED: train={train_tok_stats} eval={eval_tok_stats}", flush=True)

        # 3. Load Arm B-350 wrapped on GPU and verify start_snap_sha256.
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model = transformers.AutoModelForCausalLM.from_pretrained(
            ARM_B_PINNED_CKPT, attn_implementation=gemma4_attn_implementation(hf_config, "sdpa"), dtype=torch.bfloat16
        )
        wrap_manifest = wrap_decoder_linears(model, bits=3, group_size=64, allowed_target_prefixes=("model.language_model",))
        if wrap_manifest["wrap"]["num_wrapped_modules"] != 258 or wrap_manifest["summary"]["violations"]:
            raise RuntimeError(f"wrap failed: {wrap_manifest['wrap']}")
        apply_exploratory_quantizer(model, spec)
        model = model.to(device).eval()
        live_snap = wrapped_snap_sha256(model, device)
        if live_snap != ARM_B_START_SNAP_SHA256:
            raise RuntimeError(f"Arm B-350 live snap mismatch: {live_snap} != {ARM_B_START_SNAP_SHA256}")
        report["immutable_inputs"]["arm_b_live_snap_sha256"] = live_snap
        print(f"Arm B-350 loaded & snap verified: {live_snap[:16]}", flush=True)

        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        collator = DataCollatorForSMPO(pad_token_id=pad_id)
        objective = SMPOObjective.from_args(smpo_config)
        replay_objective = ReplayAwareSMPOObjective(objective)

        # 4. Live GPU autograd verification of dual-pathway header mask (incl. mid-completion header + NO_THINK replay).
        math_sample = min((r for r in train_tok_rows if r["row_kind"] == "math_pair"), key=lambda r: len(r["rejected_input_ids"]))
        nothink_sample = min(
            (r for r in train_tok_rows if r["row_kind"] == "general_replay" and not r["thinking"]),
            key=lambda r: len(r["chosen_input_ids"]),
        )
        # Inject synthetic mid-completion [105, 4368, 107] inside math_sample's chosen & rejected to verify ONLY 0:3 shifts.
        syn_math = copy.deepcopy(math_sample)
        inject_at = min(12, len(syn_math["chosen_input_ids"]) - 2)
        syn_math["chosen_input_ids"] = syn_math["chosen_input_ids"][:inject_at] + list(MODEL_HEADER_IDS) + syn_math["chosen_input_ids"][inject_at:]
        syn_math["rejected_input_ids"] = syn_math["rejected_input_ids"][:inject_at] + list(MODEL_HEADER_IDS) + syn_math["rejected_input_ids"][inject_at:]

        def gpu_dual_pathway_check(raw_row: Mapping[str, Any], expect_replay: bool) -> dict[str, Any]:
            shifted_row = shift_model_header_prefix_row(raw_row)
            b_raw = collator([raw_row])
            b_shift = collator([shifted_row])
            c_raw = concatenate_pairs(b_raw, pad_id, 1)
            c_shift = concatenate_pairs(b_shift, pad_id, 1)
            ids_identical = bool(torch.equal(c_raw["input_ids"], c_shift["input_ids"]))
            mask_identical = bool(torch.equal(c_raw["attention_mask"], c_shift["attention_mask"]))
            if not (ids_identical and mask_identical):
                raise RuntimeError("input_ids or attention_mask differed after 3-token prefix shift!")

            input_ids = c_shift["input_ids"].to(device)
            attn_mask = c_shift["attention_mask"].to(device)
            labels = c_shift["labels"].to(device)
            with torch.no_grad():
                logits_det = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
            logits = logits_det.detach().clone().requires_grad_(True)
            per_tok_logps, loss_mask = next_token_logprobs(logits, labels, 0)
            per_tok_logps = per_tok_logps.masked_fill(~loss_mask, 0)
            per_tok_nll = -per_tok_logps
            row_is_chosen = torch.arange(2, device=device) < 1
            clipped = objective.clip_log_probs(per_tok_logps, loss_mask, row_is_chosen.unsqueeze(1), None)
            seq_logps = cp_global_mean(clipped.sum(dim=-1), loss_mask.sum(dim=-1), None)

            replay_flags = detect_replay_rows(b_shift)
            if replay_flags != [expect_replay]:
                raise RuntimeError(f"detect_replay_rows got {replay_flags}, expected {[expect_replay]}")
            replay_objective.set_active_replay_flags(replay_flags)
            # Use large target margin (5.0) to guarantee active margin on math pair.
            margin_losses, _, _ = replay_objective.margin_loss(seq_logps[:1], seq_logps[1:], 5.0)
            replay_objective.set_active_replay_flags(None)
            chosen_sft_loss = cp_global_mean(per_tok_nll[:1].sum(), loss_mask[:1].sum(), None)
            total_loss = margin_losses.mean() + chosen_sft_loss

            (g_sft,) = torch.autograd.grad(chosen_sft_loss, logits, retain_graph=True)
            (g_margin,) = torch.autograd.grad(margin_losses.mean(), logits, retain_graph=True)
            (g_total,) = torch.autograd.grad(total_loss, logits)

            p_orig = len(raw_row["prompt_input_ids"])
            # Next-token shift: positions p_orig-1, p_orig, p_orig+1 predict indices p_orig, p_orig+1, p_orig+2 ([105,4368,107]).
            hdr_pred_slice = slice(p_orig - 1, p_orig + 2)
            hdr_mask_any = bool(loss_mask[:, hdr_pred_slice].any().item())
            hdr_sft_grad_max = float(g_sft[:, hdr_pred_slice].abs().max().item())
            hdr_margin_grad_max = float(g_margin[:, hdr_pred_slice].abs().max().item())
            # Position p_orig + 2 predicts the first post-header completion token.
            first_comp_masked = bool(loss_mask[0, p_orig + 2].item())
            rej_total_grad_max = float(g_total[1].abs().max().item())
            chosen_total_grad_max = float(g_total[0].abs().max().item())

            mid_check = None
            if not expect_replay:
                # Synthetic [105, 4368, 107] was injected at index `inject_at` of original chosen (shifted by -3 -> inject_at - 3 in shifted chosen).
                mid_pos = p_orig + inject_at
                mid_pred_slice = slice(mid_pos - 1, mid_pos + 2)
                mid_check = {
                    "mid_tokens": c_shift["input_ids"][0, mid_pos : mid_pos + 3].tolist(),
                    "all_unmasked": bool(loss_mask[0, mid_pred_slice].all().item()),
                    "sft_grad_nonzero": float(g_sft[0, mid_pred_slice].abs().sum().item()) > 0.0,
                    "margin_grad_nonzero": float(g_margin[0, mid_pred_slice].abs().sum().item()) > 0.0,
                }
                if not (mid_check["mid_tokens"] == list(MODEL_HEADER_IDS) and mid_check["all_unmasked"] and mid_check["sft_grad_nonzero"] and mid_check["margin_grad_nonzero"]):
                    raise RuntimeError(f"mid-completion header check failed: {mid_check}")

            if hdr_mask_any or hdr_sft_grad_max != 0.0 or hdr_margin_grad_max != 0.0 or not first_comp_masked:
                raise RuntimeError(
                    f"leading 3-token header mask check failed: mask_any={hdr_mask_any} sft_g={hdr_sft_grad_max} margin_g={hdr_margin_grad_max}"
                )
            if expect_replay and (float(margin_losses.item()) != 0.0 or rej_total_grad_max != 0.0 or chosen_total_grad_max <= 0.0):
                raise RuntimeError(
                    f"replay zero-margin check failed: ml={float(margin_losses.item())} rej_g={rej_total_grad_max} chosen_g={chosen_total_grad_max}"
                )
            if not expect_replay and (float(margin_losses.item()) <= 0.0 or rej_total_grad_max <= 0.0):
                raise RuntimeError(f"math pair active margin check failed: ml={float(margin_losses.item())} rej_g={rej_total_grad_max}")

            return {
                "id": raw_row["id"],
                "thinking": bool(raw_row["thinking"]),
                "expect_replay": expect_replay,
                "input_ids_bit_identical": ids_identical,
                "attention_mask_bit_identical": mask_identical,
                "leading_header_loss_mask_any": hdr_mask_any,
                "leading_header_sft_grad_max": hdr_sft_grad_max,
                "leading_header_margin_grad_max": hdr_margin_grad_max,
                "first_post_header_token_supervised": first_comp_masked,
                "margin_loss": float(margin_losses.item()),
                "chosen_sft_loss": float(chosen_sft_loss.item()),
                "chosen_total_grad_max": chosen_total_grad_max,
                "rejected_total_grad_max": rej_total_grad_max,
                "mid_completion_header_check": mid_check,
            }

        report["gpu_dual_pathway_and_replay_proof"] = {
            "math_with_synthetic_mid_header": gpu_dual_pathway_check(syn_math, expect_replay=False),
            "thinking_off_no_think_replay": gpu_dual_pathway_check(nothink_sample, expect_replay=True),
        }
        print("GPU dual-pathway header mask + replay zero-margin autograd proof PASSED", flush=True)

        # 5. Step-0 64-pair margin-activity & length-bias audit under live Arm B-350 + 8 replay rows.
        all_math = sorted((r for r in train_tok_rows if r["row_kind"] == "math_pair"), key=lambda r: r["id"])
        gaps = sorted(len(r["rejected_input_ids"]) - len(r["chosen_input_ids"]) for r in all_math)
        q1, q2 = gaps[len(gaps) // 3], gaps[2 * len(gaps) // 3]
        buckets: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
        for r in all_math:
            g = len(r["rejected_input_ids"]) - len(r["chosen_input_ids"])
            buckets[0 if g < q1 else (1 if g < q2 else 2)].append(r)
        rng = random.Random(REPLAY_DRAW_SEED)
        per_b = [audit_n // 3 + (1 if i < audit_n % 3 else 0) for i in range(3)]
        audit_pairs = [r for b_idx, cnt in enumerate(per_b) for r in rng.sample(buckets[b_idx], min(cnt, len(buckets[b_idx])))]

        per_pair_audit = []
        for idx, raw_row in enumerate(audit_pairs):
            shifted_row = shift_model_header_prefix_row(raw_row)
            batch = collator([shifted_row])
            concat = concatenate_pairs(batch, pad_id, 1)
            with torch.no_grad():
                logits = model(
                    input_ids=concat["input_ids"].to(device),
                    attention_mask=concat["attention_mask"].to(device),
                    use_cache=False,
                ).logits
                per_tok_logps, loss_mask = next_token_logprobs(logits, concat["labels"].to(device), 0)
                per_tok_logps = per_tok_logps.masked_fill(~loss_mask, 0)
                counts = loss_mask.sum(dim=-1)
                unclipped_seq = cp_global_mean(per_tok_logps.sum(dim=-1), counts, None)
                row_is_chosen = torch.arange(2, device=device) < 1
                clipped_tok = objective.clip_log_probs(per_tok_logps, loss_mask, row_is_chosen.unsqueeze(1), None)
                clipped_seq = cp_global_mean(clipped_tok.sum(dim=-1), counts, None)
                c_un, r_un = float(unclipped_seq[0].item()), float(unclipped_seq[1].item())
                c_cl, r_cl = float(clipped_seq[0].item()), float(clipped_seq[1].item())
                c_len, r_len = int(counts[0].item()), int(counts[1].item())
                per_pair_audit.append({
                    "id": raw_row["id"],
                    "chosen_tokens": c_len,
                    "rejected_tokens": r_len,
                    "len_gap": r_len - c_len,
                    "len_ratio": round(r_len / max(c_len, 1), 4),
                    "chosen_logp_unclipped": c_un,
                    "rejected_logp_unclipped": r_un,
                    "diff_unclipped": c_un - r_un,
                    "chosen_logp_clipped": c_cl,
                    "rejected_logp_clipped": r_cl,
                    "diff_clipped": c_cl - r_cl,
                    "clip_shift_on_diff": (c_cl - r_cl) - (c_un - r_un),
                })
            if (idx + 1) % 16 == 0 or (idx + 1) == len(audit_pairs):
                print(f"[step0-audit] {idx + 1}/{len(audit_pairs)} math pairs scored under Arm B-350", flush=True)

        diffs_un = [x["diff_unclipped"] for x in per_pair_audit]
        diffs_cl = [x["diff_clipped"] for x in per_pair_audit]
        len_gaps = [float(x["len_gap"]) for x in per_pair_audit]
        len_ratios = [float(x["len_ratio"]) for x in per_pair_audit]
        margin_grid = {}
        for beta_val in (1.2, 2.0):
            grid_b = {}
            for m_val in (0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50):
                active = [beta_val * (d - m_val) < 0 for d in diffs_cl]
                losses = [max(0.0, -beta_val * (d - m_val)) ** 2 for d in diffs_cl]
                grid_b[f"{m_val:.2f}"] = {
                    "active_rate": round(sum(active) / len(active), 4),
                    "mean_margin_loss": round(statistics.fmean(losses), 6),
                }
            margin_grid[f"beta_{beta_val:.1f}"] = grid_b

        # Quantify the asymmetric-clipping bug on 8 real general replay rows (chosen == rejected).
        replay_samples = []
        seen_stratum: set[tuple[str, bool]] = set()
        for r in train_tok_rows:
            if r["row_kind"] == "general_replay":
                key = (r["category"], bool(r["thinking"]))
                if key not in seen_stratum or len(replay_samples) < 8:
                    seen_stratum.add(key)
                    replay_samples.append(r)
                    if len(replay_samples) >= 8 and len(seen_stratum) >= 5:
                        break
        replay_bug_rows = []
        for raw_row in replay_samples[:8]:
            shifted_row = shift_model_header_prefix_row(raw_row)
            batch = collator([shifted_row])
            concat = concatenate_pairs(batch, pad_id, 1)
            with torch.no_grad():
                logits = model(
                    input_ids=concat["input_ids"].to(device),
                    attention_mask=concat["attention_mask"].to(device),
                    use_cache=False,
                ).logits
                per_tok_logps, loss_mask = next_token_logprobs(logits, concat["labels"].to(device), 0)
                per_tok_logps = per_tok_logps.masked_fill(~loss_mask, 0)
                counts = loss_mask.sum(dim=-1)
                unclipped_seq = cp_global_mean(per_tok_logps.sum(dim=-1), counts, None)
                row_is_chosen = torch.arange(2, device=device) < 1
                clipped_tok = objective.clip_log_probs(per_tok_logps, loss_mask, row_is_chosen.unsqueeze(1), None)
                clipped_seq = cp_global_mean(clipped_tok.sum(dim=-1), counts, None)
                unmod_ml, _, _ = objective.margin_loss(clipped_seq[:1], clipped_seq[1:], smpo_config.target_margin)
                replay_objective.set_active_replay_flags(detect_replay_rows(batch))
                fixed_ml, _, _ = replay_objective.margin_loss(clipped_seq[:1], clipped_seq[1:], smpo_config.target_margin)
                replay_objective.set_active_replay_flags(None)
                replay_bug_rows.append({
                    "id": raw_row["id"],
                    "category": raw_row["category"],
                    "thinking": bool(raw_row["thinking"]),
                    "unclipped_diff": float((unclipped_seq[0] - unclipped_seq[1]).item()),
                    "clipped_spurious_diff": float((clipped_seq[0] - clipped_seq[1]).item()),
                    "unmodified_spurious_margin_loss_at_target_margin": float(unmod_ml.item()),
                    "fixed_wrapper_margin_loss": float(fixed_ml.item()),
                })

        report["step0_64pair_audit"] = {
            "n_math_pairs": len(per_pair_audit),
            "unclipped_chosen_minus_rejected": _dist_summary(diffs_un),
            "clipped_chosen_minus_rejected": _dist_summary(diffs_cl),
            "frac_chosen_gt_rejected_unclipped": round(sum(d > 0 for d in diffs_un) / len(diffs_un), 4),
            "frac_chosen_gt_rejected_clipped": round(sum(d > 0 for d in diffs_cl) / len(diffs_cl), 4),
            "mean_clip_shift_on_diff": round(statistics.fmean(x["clip_shift_on_diff"] for x in per_pair_audit), 6),
            "length_bias_correlation": {
                "unclipped_diff_vs_len_gap_pearson": _pearson(diffs_un, len_gaps),
                "unclipped_diff_vs_len_gap_spearman": _spearman(diffs_un, len_gaps),
                "clipped_diff_vs_len_gap_pearson": _pearson(diffs_cl, len_gaps),
                "clipped_diff_vs_len_gap_spearman": _spearman(diffs_cl, len_gaps),
                "clipped_diff_vs_len_ratio_pearson": _pearson(diffs_cl, len_ratios),
                "clipped_diff_vs_len_ratio_spearman": _spearman(diffs_cl, len_ratios),
            },
            "margin_activity_grid": margin_grid,
            "replay_asymmetric_clip_bug_audit": replay_bug_rows,
            "per_pair_records": per_pair_audit,
        }
        print(
            f"Step-0 64-pair audit DONE: unclipped_diff_mean={report['step0_64pair_audit']['unclipped_chosen_minus_rejected']['mean']:.4f} "
            f"clipped_diff_mean={report['step0_64pair_audit']['clipped_chosen_minus_rejected']['mean']:.4f} "
            f"corr_clipped_gap={report['step0_64pair_audit']['length_bias_correlation']['clipped_diff_vs_len_gap_pearson']}",
            flush=True,
        )

        # Free GPU model before launching the clean 2-step smoke subprocess!
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 6. Build 2-row smoke dataset (1 near-8k math pair + 1 thinking-off general replay row) & run 2-step smoke.
        longest_math_idx = max(
            (i for i, r in enumerate(train_tok_rows) if r["row_kind"] == "math_pair"),
            key=lambda i: len(train_tok_rows[i]["rejected_input_ids"]),
        )
        nothink_idx = next(
            i for i, r in enumerate(train_tok_rows) if r["row_kind"] == "general_replay" and not r["thinking"]
        )
        smoke_ds_dir = scratch / "smoke_dataset"
        smoke_dd = datasets.DatasetDict({
            "train": raw_ds["train"].select([longest_math_idx, nothink_idx]),
            "test": raw_ds["test"].select([0, 1]),
        })
        smoke_dd.save_to_disk(str(smoke_ds_dir))

        smoke_out_dir = scratch / "smpo_run"
        smoke_metrics_path = scratch / "smpo_smoke_metrics.json"
        smoke_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "train",
            str(recipe_path),
            "--smoke-metrics",
            str(smoke_metrics_path),
            "--stop-at-step",
            "2",
            "--set",
            f"dataset={json.dumps([str(smoke_ds_dir)])}",
            "--set",
            f"output_dir={json.dumps(str(smoke_out_dir))}",
            "--set",
            "gradient_accumulation_steps=1",
            "--set",
            "max_steps=2",
            "--set",
            "warmup_steps=0",
            "--set",
            'eval_strategy="no"',
            "--set",
            "eval_on_start=false",
            "--set",
            "save_steps=2",
            "--set",
            "save_total_limit=2",
        ]
        smoke_res = subprocess.run(smoke_cmd, capture_output=True, text=True)
        smoke_rec = json.loads(smoke_metrics_path.read_text(encoding="utf-8")) if smoke_metrics_path.is_file() else {}
        stats_path = smoke_metrics_path.with_name(smoke_metrics_path.stem + "_21d_stats.json")
        smoke_21d_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}

        # Export step-2 checkpoint and check parity (258/258 on grid, stored snap == export snap).
        ckpt2 = smoke_out_dir / "checkpoint-2"
        export_dir = scratch / "export_step2"
        export_cmd = [
            sys.executable,
            str(SCRIPTS / "export_w3_ptq.py"),
            "--model",
            str(ckpt2),
            "--aux-from",
            "google/gemma-4-E4B-it",
            "--aux-revision",
            "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
            "--out",
            str(export_dir),
            "--exploratory-quantizer",
            str(B1_QUANTIZER),
        ]
        export_res = subprocess.run(export_cmd, capture_output=True, text=True) if ckpt2.is_dir() else None
        export_report = {}
        stored_sha = None
        if export_res is not None and export_res.returncode == 0 and (export_dir / "export_report.json").is_file():
            export_report = json.loads((export_dir / "export_report.json").read_text(encoding="utf-8"))
            targets = json.loads((REPO_ROOT / "manifests/gemma4_module_manifest.json").read_text(encoding="utf-8"))["wrap"]["wrapped_paths"]
            stored_sha = stored_snap_sha256(export_dir, targets)

        grads = smoke_rec.get("gradients", [])
        steps = smoke_rec.get("steps", [])
        peak_reserved = max((s.get("peak_reserved") or 0 for s in steps), default=0)
        rc = smoke_21d_stats.get("runtime_counters", {})
        smoke_gates = {
            "train_exit_zero": smoke_res.returncode == 0,
            "no_error": smoke_rec.get("error") is None,
            "wrapped_258": smoke_rec.get("manifest_wrapped") == 258,
            "two_steps_completed": smoke_rec.get("global_step") == 2,
            "finite_nonzero_grads_258": bool(grads) and all(g.get("finite") == 258 and g.get("nonzero") == 258 for g in grads),
            "finite_losses": bool(smoke_rec.get("logs")) and all(
                math.isfinite(e["loss"]) for e in smoke_rec["logs"] if "loss" in e
            ),
            "peak_vram_under_125gb": 0 < peak_reserved < VRAM_LIMIT_BYTES,
            "header_shifted_train_2": (smoke_21d_stats.get("header_shift") or {}).get("train", {}).get("rows_shifted") == 2,
            "replay_and_math_both_seen": rc.get("train_math_rows", 0) >= 1 and rc.get("train_replay_rows", 0) >= 1,
            "replay_margin_exact_zero": rc.get("max_replay_masked_margin_loss") == 0.0,
            "export_parity_passed": (
                export_res is not None
                and export_res.returncode == 0
                and export_report.get("passed") is True
                and export_report.get("exactly_on_grid") == 258
                and stored_sha is not None
                and stored_sha == export_report.get("snapped_decoder_linear_sha256")
            ),
        }
        report["smoke_2step"] = {
            "longest_math_row_id": train_tok_rows[longest_math_idx]["id"],
            "longest_math_rejected_tokens": len(train_tok_rows[longest_math_idx]["rejected_input_ids"]),
            "nothink_replay_row_id": train_tok_rows[nothink_idx]["id"],
            "train_returncode": smoke_res.returncode,
            "train_stderr_tail": smoke_res.stderr[-2000:] if smoke_res.returncode != 0 else "",
            "export_returncode": None if export_res is None else export_res.returncode,
            "export_stderr_tail": export_res.stderr[-2000:] if (export_res is not None and export_res.returncode != 0) else "",
            "peak_reserved_bytes": peak_reserved,
            "peak_reserved_gb": round(peak_reserved / 1e9, 2),
            "step_seconds": [s.get("seconds") for s in steps],
            "gradients": grads,
            "logs": smoke_rec.get("logs", []),
            "smpo_21d_stats": smoke_21d_stats,
            "export_report": {
                k: export_report.get(k)
                for k in ("passed", "exactly_on_grid", "snapped_decoder_linear_sha256")
            },
            "stored_snap_sha256": stored_sha,
            "gates": smoke_gates,
            "passed": all(smoke_gates.values()),
        }
        report["passed"] = bool(report["smoke_2step"]["passed"])
        print(f"2-step SMPO smoke gates: {smoke_gates}", flush=True)
    except Exception:
        report["error"] = traceback.format_exc()[-4000:]
        report["passed"] = False
    finally:
        if scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)
        report["seconds"] = round(time.monotonic() - started, 1)
        _write_json(out_json, report)
    return report


# --- Mid-Training Behavioral + Code-Flip Gate (Step 50 / 100) ---------------------------------------------------


def run_smpo_gate(
    checkpoint: Path,
    prompts_jsonl: Path,
    out_json: Path,
    *,
    reference_checkpoint: Path = Path(ARM_B_PINNED_CKPT),
    exploratory_config: Path = B1_QUANTIZER,
    max_code_flip_rate: float = MAX_GATE_CODE_FLIP_RATE,
    max_new_tokens: int = 1024,
) -> dict[str, Any]:
    """Run 16-prompt snapped behavioral probe (reusing #21A's gate175) PLUS code-flip rate vs Arm B-350."""
    import sft_21a_gate_and_score as gate21a  # noqa: PLC0415

    started = time.monotonic()
    behav_out = out_json.with_name(out_json.stem + "_behav.json")
    health_out = out_json.with_name(out_json.stem + "_drift.json")
    behav = gate21a.run_gate175(
        checkpoint,
        prompts_jsonl,
        behav_out,
        exploratory_config=exploratory_config,
        max_new_tokens=max_new_tokens,
    )
    moments = Path(VOLUME_ROOT) / "calibration" / "act_full" / "activation_moments.safetensors"
    health_cmd = [
        sys.executable,
        str(SCRIPTS / "fixed_clip_health.py"),
        "--checkpoint",
        str(checkpoint),
        "--stock",
        str(reference_checkpoint),
        "--moments",
        str(moments),
        "--exploratory-quantizer",
        str(exploratory_config),
        "--out",
        str(health_out),
    ]
    h_res = subprocess.run(health_cmd, capture_output=True, text=True)
    drift = json.loads(health_out.read_text(encoding="utf-8")) if health_out.is_file() else {}
    flip_rate = (drift.get("all") or {}).get("share_of_codes_changed_from_stock")
    flip_ok = flip_rate is not None and float(flip_rate) <= max_code_flip_rate
    healthy = bool(behav.get("healthy")) and h_res.returncode == 0 and flip_ok
    report = {
        "checkpoint": str(checkpoint),
        "reference_checkpoint": str(reference_checkpoint),
        "snapped_decoder_linear_sha256": behav.get("snapped_decoder_linear_sha256"),
        "behavioral": {k: behav.get(k) for k in ("healthy", "empty_count", "duplicate_model_header_total", "stutters", "collapsed", "degenerate_loop_rate", "math_boxed_count", "seconds")},
        "code_flip_rate_from_arm_b": flip_rate,
        "drift_all": drift.get("all"),
        "max_code_flip_rate": max_code_flip_rate,
        "code_flip_ok": flip_ok,
        "health_returncode": h_res.returncode,
        "health_stderr_tail": h_res.stderr[-1000:] if h_res.returncode != 0 else "",
        "healthy": healthy,
        "seconds": round(time.monotonic() - started, 1),
        "records": behav.get("records", []),
    }
    _write_json(out_json, report)
    print(
        f"SMPO gate healthy={healthy} flip_from_arm_b={flip_rate} dup_hdr={behav.get('duplicate_model_header_total')} "
        f"stutters={behav.get('stutters')} math_boxed={behav.get('math_boxed_count')}",
        flush=True,
    )
    return report


# --- Local Evaluation Scorer (Strict + Relaxed Pooled tpc + Duplicate Header Breakdown + 10k Bootstrap) ---------


def paired_bootstrap_tokens_per_correct_field(
    arm_math_seeds: Sequence[Mapping[str, Mapping[str, Any]]],
    base_math_seeds: Sequence[Mapping[str, Mapping[str, Any]]],
    *,
    field: str = "strict",
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired problem-level ratio bootstrap for strict OR relaxed pooled ``sum(tokens) / sum(correct)``."""
    ids = sorted(arm_math_seeds[0].keys())
    if set(ids) != set(base_math_seeds[0].keys()):
        raise ValueError("arm and baseline math item ids do not match")
    arm_tok = [sum(float(s[i]["tokens"]) for s in arm_math_seeds) / len(arm_math_seeds) for i in ids]
    arm_ok = [sum(float(s[i][field]) for s in arm_math_seeds) / len(arm_math_seeds) for i in ids]
    base_tok = [sum(float(s[i]["tokens"]) for s in base_math_seeds) / len(base_math_seeds) for i in ids]
    base_ok = [sum(float(s[i][field]) for s in base_math_seeds) / len(base_math_seeds) for i in ids]
    n = len(ids)
    arm_tpc = sum(arm_tok) / sum(arm_ok)
    base_tpc = sum(base_tok) / sum(base_ok)
    rng = random.Random(seed)
    diffs, rels = [], []
    for _ in range(draws):
        idxs = [rng.randrange(n) for _ in range(n)]
        at = sum(arm_tok[j] for j in idxs)
        ao = sum(arm_ok[j] for j in idxs)
        bt = sum(base_tok[j] for j in idxs)
        bo = sum(base_ok[j] for j in idxs)
        if ao > 0 and bo > 0:
            a_r, b_r = at / ao, bt / bo
            diffs.append(a_r - b_r)
            rels.append((a_r - b_r) / b_r)
    diffs.sort()
    rels.sort()
    m = len(diffs)
    return {
        "field": field,
        "n": n,
        "seeds": [len(arm_math_seeds), len(base_math_seeds)],
        "arm_pooled": arm_tpc,
        "base_pooled": base_tpc,
        "difference": arm_tpc - base_tpc,
        "ci95": [diffs[int(0.025 * m)], diffs[min(m - 1, int(0.975 * m))]],
        "relative": (arm_tpc - base_tpc) / base_tpc,
        "relative_ci95": [rels[int(0.025 * m)], rels[min(m - 1, int(0.975 * m))]],
        "valid_draws": m,
    }


def enrich_seed_record(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Add relaxed pooled tpc, premature-termination / incomplete-reasoning counts, and per-suite dup headers."""
    run_dir = Path(seed_rec["dir"])
    raw = [json.loads(ln) for ln in (run_dir / "completions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    per_math = seed_rec["per_item"]["dev_math"]
    tot_tok = sum(v["tokens"] for v in per_math.values())
    tot_relaxed = sum(int(v["relaxed"]) for v in per_math.values())
    seed_rec["metrics"]["tokens_per_correct_relaxed"] = tot_tok / tot_relaxed if tot_relaxed else float("inf")

    dup_by_suite: Counter = Counter()
    dup_at_pos0 = 0
    incomplete_reasoning = 0
    premature_stop = 0
    for rec in raw:
        cat, _, iid = rec["id"].partition("::")
        txt = str(rec.get("text") or "")
        if MODEL_TURN_PREFIX in txt:
            dup_by_suite[cat] += 1
            if txt.startswith(MODEL_TURN_PREFIX):
                dup_at_pos0 += 1
        if cat == "dev_math":
            tr = bool(rec.get("truncated"))
            has_open = THOUGHT_PREFIX in txt
            has_close = CHANNEL_END in txt
            if has_open and not has_close:
                incomplete_reasoning += 1
            if not tr and (not txt.strip() or (has_open and not has_close) or not per_math[iid]["valid_format"]):
                premature_stop += 1
    seed_rec["metrics"]["duplicate_model_header_by_suite"] = dict(dup_by_suite)
    seed_rec["metrics"]["duplicate_model_header_at_pos0"] = dup_at_pos0
    seed_rec["metrics"]["dev_math_incomplete_reasoning"] = incomplete_reasoning / len(per_math)
    seed_rec["metrics"]["dev_math_premature_or_unboxed_non_trunc"] = premature_stop / len(per_math)
    return seed_rec


def aggregate_seeds_21d(seed_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    import w3_asym_confirm_21b1 as confirm  # noqa: PLC0415

    agg = confirm.aggregate_seeds(seed_records)
    total_tok = sum(it["tokens"] for rec in seed_records for it in rec["per_item"]["dev_math"].values())
    total_rel = sum(int(it["relaxed"]) for rec in seed_records for it in rec["per_item"]["dev_math"].values())
    agg["pooled_tokens_per_correct_relaxed"] = total_tok / total_rel if total_rel else float("inf")
    agg["total_math_correct_relaxed"] = total_rel
    agg["total_duplicate_model_header_rows"] = sum(int(rec["metrics"]["duplicate_model_header_rows"]) for rec in seed_records)
    agg["total_completions_checked"] = sum(int(rec["metrics"]["completions_checked"]) for rec in seed_records)
    return agg


def paired_contrast_21d(
    arm_records: Sequence[Mapping[str, Any]],
    base_records: Sequence[Mapping[str, Any]],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    import w3_asym_confirm_21b1 as confirm  # noqa: PLC0415

    contrast = confirm.paired_contrast(arm_records, base_records, draws=draws, seed=seed)
    arm_m = [r["per_item"]["dev_math"] for r in arm_records]
    base_m = [r["per_item"]["dev_math"] for r in base_records]
    contrast["dev_math"]["tokens_per_correct_relaxed"] = paired_bootstrap_tokens_per_correct_field(
        arm_m, base_m, field="relaxed", draws=draws, seed=seed + 107
    )
    return contrast


def score_smpo_21d(
    smpo_dirs: Sequence[Path],
    out_json: Path,
    *,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Score #21D SMPO eval directory(ies) vs Arm B-350, Arm A-350, B1-600, and BF16 rtx (strict & relaxed tpc)."""
    import run_retention_eval as ret  # noqa: PLC0415
    import w3_asym_confirm_21b1 as confirm  # noqa: PLC0415
    from evaluation import require_locked_math_grader  # noqa: PLC0415
    from evaluation.generation import GenerationSettings, StoredBackend  # noqa: PLC0415

    require_locked_math_grader()
    suites = ret.load_suites(ret.DEFAULT_SUITES_DIR)

    def load_scored(dirs: Sequence[Path], prefix: str) -> list[dict[str, Any]]:
        out = []
        for idx, d in enumerate(dirs):
            if not (d / "reports.json").is_file():
                ret.run_retention_eval(
                    StoredBackend(d / "completions.jsonl"),
                    suites,
                    GenerationSettings(seed=idx * 100_000),
                    d,
                    label=f"{prefix}_seed{idx}",
                )
            out.append(enrich_seed_record(confirm.score_single_seed_dir(d)))
        return out

    rec_smpo = load_scored(smpo_dirs, "smpo_21d")
    arm_b_3s = load_scored([REPO_ROOT / f"artifacts/sft_21a_eval/shortest_s{i}" for i in range(3)], "arm_b")
    arm_a_3s = load_scored([REPO_ROOT / f"artifacts/sft_21a_eval/random_s{i}" for i in range(3)], "arm_a")
    b1_3s = load_scored(
        [
            REPO_ROOT / "artifacts/gate4_pilots/pilot_b1_step600",
            REPO_ROOT / "artifacts/gate4_pilots/pilot_b1_step600_seed1",
            REPO_ROOT / "artifacts/gate4_pilots/pilot_b1_step600_seed2",
        ],
        "b1_600",
    )
    bf16_s0 = load_scored([REPO_ROOT / "artifacts/gate4_pilots/bf16_rtx_seed0"], "bf16_rtx")

    matched_k = len(rec_smpo)
    arm_b_ref = arm_b_3s[:matched_k] if matched_k <= 3 else arm_b_3s
    arm_a_ref = arm_a_3s[:matched_k] if matched_k <= 3 else arm_a_3s
    b1_ref = b1_3s[:matched_k] if matched_k <= 3 else b1_3s

    contrasts = {
        "smpo_21d_minus_arm_b_seed0": paired_contrast_21d(rec_smpo[:1], arm_b_3s[:1], draws=draws),
        "smpo_21d_minus_arm_b_matched": paired_contrast_21d(rec_smpo, arm_b_ref, draws=draws),
        "smpo_21d_minus_arm_a_matched": paired_contrast_21d(rec_smpo, arm_a_ref, draws=draws),
        "smpo_21d_minus_b1_matched": paired_contrast_21d(rec_smpo, b1_ref, draws=draws),
        "smpo_21d_minus_bf16_rtx_seed0": paired_contrast_21d(rec_smpo, bf16_s0, draws=draws),
    }
    payload = {
        "bootstrap_draws": draws,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "smpo_21d": aggregate_seeds_21d(rec_smpo),
        "anchors": {
            "arm_b_seed0": aggregate_seeds_21d(arm_b_3s[:1]),
            "arm_b_3seed": aggregate_seeds_21d(arm_b_3s),
            "arm_a_seed0": aggregate_seeds_21d(arm_a_3s[:1]),
            "arm_a_3seed": aggregate_seeds_21d(arm_a_3s),
            "b1_600_seed0": aggregate_seeds_21d(b1_3s[:1]),
            "b1_600_3seed": aggregate_seeds_21d(b1_3s),
            "bf16_rtx_seed0": aggregate_seeds_21d(bf16_s0),
        },
        "contrasts": contrasts,
    }
    _write_json(out_json, payload)
    return payload


# --- CLI --------------------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    bd = sub.add_parser("build-dataset")
    bd.add_argument("--out", type=Path, required=True)
    bd.add_argument("--pairs", type=Path, default=SMPO_PAIRS_DEFAULT)
    bd.add_argument("--replay-target", type=int, default=REPLAY_TARGET_ROWS)
    bd.add_argument("--seed", type=int, default=REPLAY_DRAW_SEED)

    pf = sub.add_parser("preflight-smoke")
    pf.add_argument("--dataset", default=VOLUME_DATASET_DIR)
    pf.add_argument("--recipe", type=Path, default=SMPO_21D_RECIPE)
    pf.add_argument("--out", type=Path, required=True)
    pf.add_argument("--audit-n", type=int, default=AUDIT_SAMPLE_SIZE)

    tr = sub.add_parser("train")
    tr.add_argument("recipe", type=Path)
    tr.add_argument("--dry-run-config", action="store_true")
    tr.add_argument("--set", action="append", default=[])
    tr.add_argument("--smoke-metrics", type=Path, default=None)
    tr.add_argument("--stop-at-step", type=int, default=None)
    tr.add_argument("--abort-if-eval-loss-above", type=float, default=None)
    tr.add_argument("--abort-if-eval-loss-jump-above", type=float, default=None)
    tr.add_argument("overrides", nargs="*")

    gt = sub.add_parser("gate")
    gt.add_argument("--checkpoint", type=Path, required=True)
    gt.add_argument("--prompts", type=Path, default=Path(GATE_PROMPTS_VOLUME))
    gt.add_argument("--reference", type=Path, default=Path(ARM_B_PINNED_CKPT))
    gt.add_argument("--exploratory-quantizer", type=Path, default=B1_QUANTIZER)
    gt.add_argument("--max-code-flip-rate", type=float, default=MAX_GATE_CODE_FLIP_RATE)
    gt.add_argument("--max-new-tokens", type=int, default=1024)
    gt.add_argument("--out", type=Path, required=True)

    sc = sub.add_parser("score")
    sc.add_argument("--smpo-dirs", type=Path, nargs="+", required=True)
    sc.add_argument("--out", type=Path, required=True)
    sc.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "build-dataset":
        manifest = build_smpo_21d_dataset(
            args.out, pairs_path=args.pairs, replay_target=args.replay_target, seed=args.seed
        )
        print(json.dumps(manifest, indent=2))
        return 0
    if args.command == "preflight-smoke":
        res = run_preflight_and_smoke(args.out, dataset_dir=args.dataset, recipe_path=args.recipe, audit_n=args.audit_n)
        brief = {k: v for k, v in res.items() if k != "step0_64pair_audit"}
        if "step0_64pair_audit" in res:
            brief["step0_64pair_audit_summary"] = {
                k: v for k, v in res["step0_64pair_audit"].items() if k != "per_pair_records"
            }
        print(json.dumps(brief, indent=2, default=str))
        return 0 if res.get("passed") else 1
    if args.command == "train":
        return run_train_21d(
            args.recipe,
            sets=args.set,
            overrides=args.overrides,
            dry_run=args.dry_run_config,
            smoke_metrics=args.smoke_metrics,
            stop_at_step=args.stop_at_step,
            abort_above_eval_loss=args.abort_if_eval_loss_above,
            abort_eval_loss_jump=args.abort_if_eval_loss_jump_above,
        )
    if args.command == "gate":
        res = run_smpo_gate(
            args.checkpoint,
            args.prompts,
            args.out,
            reference_checkpoint=args.reference,
            exploratory_config=args.exploratory_quantizer,
            max_code_flip_rate=args.max_code_flip_rate,
            max_new_tokens=args.max_new_tokens,
        )
        return 0 if res.get("healthy") else 1
    if args.command == "score":
        res = score_smpo_21d(args.smpo_dirs, args.out, draws=args.draws)
        brief = {
            "n_seeds": res["smpo_21d"]["n_seeds"],
            "mean": res["smpo_21d"]["mean"],
            "pooled_tpc_strict": res["smpo_21d"]["pooled_tokens_per_correct"],
            "pooled_tpc_relaxed": res["smpo_21d"]["pooled_tokens_per_correct_relaxed"],
            "total_dup_headers": res["smpo_21d"]["total_duplicate_model_header_rows"],
        }
        print(json.dumps(brief, indent=2, default=str))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
