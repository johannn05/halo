"""Prompt 20a: SFT and SMPO smoke runs from Pilot B1's checkpoint-600 through Halo's own scripts, and data checks.

    python scripts/edgethink/sft_smpo_smoke.py make-smoke-data --out logs/20a/smoke_data.jsonl          (local)
    python scripts/edgethink/sft_smpo_smoke.py run --data smoke_data.jsonl --report report.json          (GPU)
    python scripts/edgethink/sft_smpo_smoke.py check-datasets --datasets DIR [DIR ...] --out checks.json (CPU)

``run`` makes separate processes, each a fresh Python: ``preflight`` (Halo's SFT row tokenization and masking, its
length filter at 8,192 and 9,216 tokens, its SMPO pair rendering and tokenization; no model), ``train --kind sft``
(``train_sft.py`` for two steps: 258 wrapped layers, finite loss, finite non-zero gradients, peak memory, the Gemma
softcap parity of the trainer loss), ``export-parity`` (the step-2 checkpoint reloaded and exported, its snap
compared with the live model's and with the stored export), then the same for SMPO. One JSON report. The exit code
is non-zero only when an SFT check fails; an SMPO failure marks SMPO deferred with its trace.

``check-datasets`` passes every row of ``save_to_disk`` SFT datasets through Halo's own row render, length filter and
completion-only collator, configured from the SFT smoke recipe, and counts what the loss would see.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import launcher_common as common  # noqa: E402
import train_sft  # noqa: E402
import train_smpo  # noqa: E402
from evaluation.gemma4_tokenizer import (  # noqa: E402
    CHANNEL_END,
    NO_THINK_SENTINEL,
    THOUGHT_PREFIX,
    TURN_END,
    assistant_message_from_generated,
    split_training_messages,
)

RECIPES = REPO_ROOT / "configs" / "edgethink" / "recipes"
KINDS = {
    "sft": (RECIPES / "sft_b1_step600_smoke.yaml", train_sft.validate_sft_recipe),
    "smpo": (RECIPES / "smpo_b1_step600_smoke.yaml", train_smpo.validate_smpo_recipe),
}
DEFAULT_GROUPS = REPO_ROOT / "artifacts" / "grpo_round1_b1_step600_notrunc" / "groups.jsonl"
DEFAULT_GRADES = REPO_ROOT / "artifacts" / "grpo_round1_b1_step600_notrunc" / "grades.jsonl"
DEFAULT_MIX = REPO_ROOT / "artifacts" / "training_mix" / "mix_55_22_13_10_correct" / "mix.jsonl"
SOURCE = "grpo_round1_b1_step600_notrunc"
IGNORE_INDEX = -100  # transformers' label ignore index, Halo's LABEL_IGNORE_INDEX
SFT_MAX_LENGTHS = (8192, 9216)
SMOKE_STEPS = 2
NEAR_8K = (7000, 8192)
# Kept between a near-8k row and the 8,192-token cap, so a token the image's tokenizer counts differently from the
# local one cannot push the row out of Halo's length filter or into SMPO's completion cut.
NEAR_8K_MARGIN = 64
SHORT_SFT_TOKENS = (800, 2000)
SHORT_PAIR_REJECTED_MAX = 4000
VRAM_LIMIT_BYTES = 130 * 10**9
WRAPPED = common.QUANTIZER["expected_wrapped_linears"]
# What a trainer loss may differ from the manual reference by: bf16 rounding of the capped logits.
SOFTCAP_TOLERANCE = 1e-2
SOFTCAP_CHUNK_ROWS = 1024
SFT_TRAIN_TAGS = ("near_8k_math", "no_think_general")
HALO_SFT_COLUMNS = ("id", "category", "source", "messages", "tools")
LOG_TAIL_CHARS = 4000


# --- the smoke data, built locally from real B1 rollouts ---------------------------------------------------------


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _finished_message(text: str) -> Optional[dict[str, Any]]:
    """The assistant message of a completion with a closed, non-empty thought and a non-empty answer, else ``None``.
    Every such message has the same three keys, so a ``datasets`` column of them keeps one schema."""
    message = assistant_message_from_generated(text)
    if not message.get("reasoning_content") or not message["content"].strip():
        return None
    return {"role": "assistant", "content": message["content"], "reasoning_content": message["reasoning_content"]}


def build_smoke_data(
    groups_path: Path, mix_path: Path, out_path: Path, grades_path: Optional[Path] = None
) -> dict[str, Any]:
    """Write the smoke bundle: two short thinking-on math SFT rows, one near-8k one (7,000-8,192 completion tokens,
    the rendered row ``NEAR_8K_MARGIN`` tokens inside 8,192), one thinking-off general row from the mix, and two SMPO
    pairs of one group's shortest correct completion against a longer correct one (one near 8k, its rendered
    completion inside the same margin). ``groups_path`` is read line by line. Completions are correct by
    ``grades_path`` (strict preferred), finished, with a closed thought."""
    from evaluation.gemma4_tokenizer import BOS, EOS, LocalGemma4Tokenizer, compile_chat_template  # noqa: PLC0415
    from finalize_training_mix import render_as_halo, train_template_text  # noqa: PLC0415

    grades_path = grades_path or Path(groups_path).with_name("grades.jsonl")
    grades = {row["id"]: row for row in _iter_jsonl(grades_path)}
    tokenizer = LocalGemma4Tokenizer.from_pretrained(local_files_only=True)
    template = train_template_text()

    def render_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
        text = compile_chat_template(template).render(
            messages=list(messages), tools=None, add_generation_prompt=False, bos_token=BOS, eos_token=EOS
        )
        return len(tokenizer.encode(text))

    def sft_row(group: Mapping[str, Any], index: int, message: Mapping[str, Any], tag: str) -> dict[str, Any]:
        return {
            "kind": "sft", "tag": tag, "id": f"{group['id']}/g{index}", "category": "math", "source": SOURCE,
            "messages": json.dumps([*group["messages"], dict(message)], ensure_ascii=False), "tools": None,
            "thinking": True, "completion_tokens": group["completions"][index]["num_tokens"],
        }  # fmt: skip

    shorts: list[dict[str, Any]] = []
    best_long: Optional[tuple[tuple[bool, int], dict[str, Any]]] = None
    short_pair: Optional[dict[str, Any]] = None
    best_long_pair: Optional[tuple[tuple[bool, int], dict[str, Any]]] = None
    for group in _iter_jsonl(groups_path):
        eligible = []
        for index, completion in enumerate(group["completions"]):
            grade = grades.get(f"{group['id']}/g{index}") or {}
            message = _finished_message(completion["text"])
            if message is None or grade.get("truncated") or not grade.get("valid_format"):
                continue
            if grade.get("correct_strict") or grade.get("correct_relaxed"):
                eligible.append((index, int(completion["num_tokens"]), bool(grade.get("correct_strict")), message))
        if not eligible:
            continue
        strict = [entry for entry in eligible if entry[2]]
        for index, tokens, _, message in strict:
            if len(shorts) < 2 and SHORT_SFT_TOKENS[0] <= tokens <= SHORT_SFT_TOKENS[1]:
                if all(not row["id"].startswith(f"{group['id']}/") for row in shorts):
                    shorts.append(sft_row(group, index, message, "short_math"))
        for index, tokens, is_strict, message in eligible:
            if NEAR_8K[0] <= tokens <= NEAR_8K[1]:
                row = sft_row(group, index, message, "near_8k_math")
                row["row_tokens"] = render_tokens(json.loads(row["messages"]))
                row["correct_strict"] = is_strict
                key = (is_strict, row["row_tokens"])
                fits = row["row_tokens"] <= NEAR_8K[1] - NEAR_8K_MARGIN
                if fits and (best_long is None or key > best_long[0]):
                    best_long = (key, row)
        if not strict:
            continue
        chosen = min(strict, key=lambda entry: entry[1])
        prompt = [{"role": message["role"], "content": message["content"]} for message in group["messages"]]
        prompt_tokens = render_tokens(prompt)
        for index, tokens, is_strict, message in eligible:
            if index == chosen[0] or tokens < 2 * chosen[1]:
                continue
            pair = {
                "kind": "smpo", "id": f"{group['id']}/g{chosen[0]}-vs-g{index}", "prompt": prompt,
                "chosen": [chosen[3]], "rejected": [message], "chosen_tokens": chosen[1], "rejected_tokens": tokens,
                "rejected_correct_strict": is_strict,
            }  # fmt: skip
            if short_pair is None and tokens <= SHORT_PAIR_REJECTED_MAX:
                short_pair = {**pair, "tag": "short"}
            if NEAR_8K[0] <= tokens <= NEAR_8K[1]:
                pair["rejected_completion_render_tokens"] = render_tokens([*prompt, message]) - prompt_tokens
                key = (is_strict, tokens)
                fits = pair["rejected_completion_render_tokens"] <= NEAR_8K[1] - NEAR_8K_MARGIN
                if fits and (best_long_pair is None or key > best_long_pair[0]):
                    best_long_pair = (key, {**pair, "tag": "near_8k"})
    general = None
    for row in _iter_jsonl(mix_path):
        messages = json.loads(row["messages"])
        conversation, thinking = split_training_messages(messages)
        if row.get("category") != "general_qa" or thinking or row.get("tools") or len(conversation) != 2:
            continue
        reply = conversation[-1]
        answered = reply.get("role") == "assistant" and reply.get("content", "").strip()
        if answered and not reply.get("reasoning_content"):
            general = {"kind": "sft", "tag": "no_think_general", **{key: row.get(key) for key in HALO_SFT_COLUMNS}}
            general.update({"thinking": False, "row_tokens": render_tokens(messages)})
            break
    missing = [
        name for name, found in (("two short math rows", len(shorts) == 2), ("a near-8k math row", best_long),
                                 ("a thinking-off general row", general), ("a short pair", short_pair),
                                 ("a near-8k pair", best_long_pair)) if not found
    ]  # fmt: skip
    if missing:
        raise ValueError(f"the inputs hold no {', '.join(missing)} meeting the smoke rules")
    rows = [*shorts, best_long[1], general, short_pair, best_long_pair[1]]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "out": str(out_path), "bytes": out_path.stat().st_size,
        "rows": [{key: row.get(key) for key in ("kind", "tag", "id", "completion_tokens", "row_tokens",
                                                "chosen_tokens", "rejected_tokens",
                                                "rejected_completion_render_tokens")} for row in rows],
    }  # fmt: skip
    return summary


def read_bundle(path: Path) -> dict[str, list[dict[str, Any]]]:
    """The bundle's SFT rows and SMPO pairs. Raises ``ValueError`` when a tag ``run`` needs is missing."""
    rows = list(_iter_jsonl(path))
    bundle = {kind: [row for row in rows if row.get("kind") == kind] for kind in KINDS}
    tags = {row.get("tag") for row in rows}
    needed = {"short_math", *SFT_TRAIN_TAGS, "short", "near_8k"}
    if not needed <= tags:
        raise ValueError(f"{path} lacks the rows tagged {sorted(needed - tags)}: rebuild it with make-smoke-data")
    return bundle


def write_training_data(bundle: Mapping[str, list[dict[str, Any]]], kind: str, directory: Path) -> Path:
    """The rows one smoke run trains on, as Halo's loader reads them: for SFT the near-8k math row and the
    thinking-off row (two steps of one row each train both), for SMPO both pairs."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{kind}_train.jsonl"
    if kind == "sft":
        chosen = [row for row in bundle["sft"] if row["tag"] in SFT_TRAIN_TAGS]
        rows = [{key: row.get(key) for key in HALO_SFT_COLUMNS} for row in chosen]
    else:
        rows = [{key: row[key] for key in ("prompt", "chosen", "rejected")} for row in bundle["smpo"]]
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


# --- label checks, shared by the preflight and check-datasets ----------------------------------------------------


def supervised_spans(labels: Sequence[int]) -> list[tuple[int, int]]:
    """``[start, end)`` of each run of positions whose label is not ignored."""
    spans, start = [], None
    for position, label in enumerate(labels):
        if label != IGNORE_INDEX and start is None:
            start = position
        elif label == IGNORE_INDEX and start is not None:
            spans.append((start, position))
            start = None
    if start is not None:
        spans.append((start, len(labels)))
    return spans


def span_findings(
    input_ids: Sequence[int],
    labels: Sequence[int],
    response_ids: Sequence[int],
    eos_ids: Iterable[int],
    is_blank: Callable[[int], bool],
) -> dict[str, Any]:
    """What a row's labels supervise. A problem: a supervised label that is not its input id, a span not starting
    right after ``response_ids`` (the assistant header), a span not ending on a terminator once trailing blank tokens
    are set aside. ``supervised_tokens`` counts the positions the shifted loss scores (position 0 never is);
    ``turn_ends`` is each span's end before its trailing blank tokens."""
    eos_ids, response_ids = set(eos_ids), list(response_ids)
    spans, problems, turn_ends, trailing = supervised_spans(labels), [], [], []
    for start, end in spans:
        if any(labels[position] != input_ids[position] for position in range(start, end)):
            problems.append(f"span {start}-{end}: a label differs from its input id")
        if start < len(response_ids) or list(input_ids[start - len(response_ids) : start]) != response_ids:
            problems.append(f"span {start}-{end} does not start right after the assistant header")
        stop = end
        while stop > start and input_ids[stop - 1] not in eos_ids and is_blank(input_ids[stop - 1]):
            stop -= 1
        if input_ids[stop - 1] not in eos_ids:
            problems.append(f"span {start}-{end} does not end on a terminator")
        turn_ends.append(stop)
        trailing.append(end - stop)
    return {
        "spans": spans,
        "turn_ends": turn_ends,
        "trailing_blank_tokens": trailing,
        "supervised_tokens": sum(label != IGNORE_INDEX for label in labels[1:]),
        "problems": problems,
    }


def expected_turn_text(message: Mapping[str, Any], thinking: bool) -> str:
    """An assistant turn as the training template writes it from the header on: the thought as sampled (thinking-on
    rows only), the answer with its outer whitespace trimmed, the turn end."""
    thought = message.get("reasoning_content")
    prefix = f"{THOUGHT_PREFIX}{thought}{CHANNEL_END}" if thinking and thought else ""
    return f"{prefix}{(message.get('content') or '').strip()}{TURN_END}"


def is_thinking_off(messages_json: str) -> bool:
    return not split_training_messages(json.loads(messages_json))[1]


# --- Halo, configured from a smoke recipe (Halo image only) -----------------------------------------------------


def halo_setup(kind: str) -> SimpleNamespace:
    """The recipe of ``kind`` parsed by Halo's own parser for its script, and the tokenizer as the script sets it up
    (processing class of ``model_name_or_path``, the run's token setup and window, right padding), the model and
    generation configs and the terminators Halo resolves from them."""
    import check_recipes  # noqa: PLC0415
    from transformers import AutoConfig, GenerationConfig  # noqa: PLC0415

    from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template  # noqa: PLC0415
    from halo.entrypoints.model_setup import apply_text_path_padding_side, apply_tokenizer_window  # noqa: PLC0415
    from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer  # noqa: PLC0415

    recipe, validate = KINDS[kind]
    halo, edge = common.load_recipe(recipe)
    plan = validate(halo, edge)
    check_recipes._report_bf16_as_supported()
    parser = check_recipes.parser_for(plan["halo_script"])
    parsed = parser.parse_dict(parser.load_values([str(common.write_halo_config(halo))]))
    args, config = parsed[0], parsed[1]
    model, revision = halo["model_name_or_path"], halo.get("model_revision")
    processing = load_processing_class(model, revision=revision)
    if processing is None:
        raise RuntimeError(f"{model} holds no tokenizer: the smoke checks read the run's own")
    tokenizer = apply_tokenizer_window(args, None, resolve_tokenizer(processing), config.max_length)
    apply_text_path_padding_side(tokenizer, False)
    hf_config = AutoConfig.from_pretrained(model, revision=revision)
    try:
        generation = GenerationConfig.from_pretrained(model, revision=revision)
    except OSError:
        generation = None
    eos = resolve_eos_token_ids(tokenizer, hf_config, generation)
    blank: dict[int, bool] = {}

    def is_blank(token_id: int) -> bool:
        if token_id not in blank:
            blank[token_id] = not tokenizer.decode([token_id]).strip()
        return blank[token_id]

    response = None
    if getattr(args, "assistant_message_template", None):
        response = list(tokenize_response_template(args.assistant_message_template, tokenizer))
    return SimpleNamespace(
        kind=kind, halo=halo, plan=plan, args=args, config=config, tokenizer=tokenizer, hf_config=hf_config,
        generation=generation, eos=eos, is_blank=is_blank, response_ids=response,
        parsed=[type(item).__name__ for item in parsed],
    )  # fmt: skip


def sft_processor(setup: SimpleNamespace, max_length: int) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Halo's SFT row map (``build_chat_row_processor``) at ``max_length``, with the run's render settings."""
    from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs  # noqa: PLC0415

    return build_chat_row_processor(
        tokenizer=setup.tokenizer, max_length=max_length, eos_token_ids=setup.eos, **text_render_kwargs(setup.args)
    )


def sft_collator(setup: SimpleNamespace) -> Any:
    """The collator ``scripts/training/sft.py`` builds for raw text rows (its ``_flat_text_collator``), one GPU."""
    module = common.load_script_module(common.halo_script(train_sft.SFT_SCRIPT), "edgethink_halo_sft_checks")
    parallelism = SimpleNamespace(cp_size=1, is_cp_mode=False, pp_size=1)
    return module._flat_text_collator(
        setup.args, setup.config, setup.tokenizer, parallelism, setup.hf_config, setup.generation,
        packs_rows=False, masks_completions=setup.args.train_on_completions_only,
    )  # fmt: skip


def collated_labels(collator: Any, tokenized: Mapping[str, Any]) -> list[int]:
    batch = collator([{"input_ids": tokenized["input_ids"], "attention_mask": tokenized["attention_mask"]}])
    return [int(label) for label in batch["labels"][0].tolist()]


def loss_normalization(hf_config: Any) -> dict[str, Any]:
    """How Halo's SFT trainer normalizes the loss, read from the model class transformers builds for this checkpoint.
    ``DistributedSFTTrainer.compute_loss`` calls ``Trainer.compute_loss`` with ``num_items_in_batch``; a model that
    accepts loss kwargs divides the micro-batch's summed token cross-entropy by that count, the supervised tokens of
    the whole optimizer step (all accumulation micro-batches). Otherwise each micro-batch is a token mean and the
    trainer divides by the accumulation steps. The training smoke records which the live trainer took."""
    import inspect  # noqa: PLC0415

    import transformers  # noqa: PLC0415

    architecture = (getattr(hf_config, "architectures", None) or [None])[0]
    model_class = getattr(transformers, architecture, None) if architecture else None
    var_keyword = model_class is not None and any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in inspect.signature(model_class.forward).parameters.values()
    )
    accepts = getattr(model_class, "accepts_loss_kwargs", None)
    token_mean = accepts if accepts is not None else var_keyword
    return {
        "model_class": architecture,
        "class_accepts_loss_kwargs": accepts,
        "forward_takes_var_keyword": var_keyword,
        "normalization": (
            "per supervised token over the optimizer step: sum of token CE / supervised tokens of all accumulation "
            "micro-batches (rows weighted by their supervised tokens)"
            if token_mean
            else "token mean per micro-batch, divided by gradient_accumulation_steps"
        ),
    }


# --- preflight: Halo's own data path on the real rows, no model ---------------------------------------------------


def _sft_row_check(row: Mapping[str, Any], setup: SimpleNamespace, processor: Any, collator: Any) -> dict[str, Any]:
    from halo.data.pipeline.rejected_rows import is_valid_example  # noqa: PLC0415

    tokenized = processor(dict(row))
    result: dict[str, Any] = {"id": row["id"], "tag": row.get("tag"), "kept": bool(is_valid_example(tokenized))}
    if not result["kept"]:
        result["passed"] = False
        return result
    ids = list(tokenized["input_ids"])
    findings = span_findings(ids, collated_labels(collator, tokenized), setup.response_ids, setup.eos, setup.is_blank)
    conversation, thinking = split_training_messages(json.loads(row["messages"]))
    expected = [expected_turn_text(message, thinking) for message in conversation if message["role"] == "assistant"]
    starts = [start for start, _ in findings["spans"]]
    got = [setup.tokenizer.decode(ids[start:stop]) for start, stop in zip(starts, findings["turn_ends"])]
    mismatches = [
        {"expected_head": want[:160], "got_head": have[:160], "expected_tail": want[-160:], "got_tail": have[-160:]}
        for want, have in zip(expected, got) if want != have
    ]  # fmt: skip
    result.update(
        tokens=len(ids), thinking=thinking, assistant_turns=len(expected), spans=findings["spans"],
        supervised_tokens=findings["supervised_tokens"], trailing_blank_tokens=findings["trailing_blank_tokens"],
        problems=findings["problems"], text_mismatches=mismatches,
        first_supervised_token=setup.tokenizer.decode(ids[starts[0]]) if starts else None,
        token_before_first_span=setup.tokenizer.decode(ids[starts[0] - 1]) if starts else None,
    )  # fmt: skip
    result["passed"] = bool(
        findings["spans"] and len(got) == len(expected) and not mismatches and not findings["problems"]
    )
    return result


def _over_length_check(row: Mapping[str, Any], setup: SimpleNamespace) -> dict[str, Any]:
    """Halo's length filter on the short math row with its thought repeated to fall between 8,192 and 9,216 tokens,
    and past 9,216: the first must be dropped at 8,192 and kept at 9,216, the second dropped at both."""
    from halo.data.pipeline.rejected_rows import is_valid_example  # noqa: PLC0415
    from halo.data.pipeline.text_rows import text_render_kwargs, tokenize_training_row  # noqa: PLC0415

    messages = json.loads(row["messages"])
    thought = messages[-1]["reasoning_content"]

    def repeated(times: int) -> dict[str, Any]:
        changed = copy.deepcopy(messages)
        changed[-1]["reasoning_content"] = thought * times
        return {**row, "messages": json.dumps(changed, ensure_ascii=False)}

    def length(candidate: Mapping[str, Any]) -> int:
        render = text_render_kwargs(setup.args)
        return len(tokenize_training_row(dict(candidate), setup.tokenizer, setup.eos, **render)["input_ids"])

    once, twice = length(repeated(1)), length(repeated(2))
    low, high = SFT_MAX_LENGTHS
    processors = {max_length: sft_processor(setup, max_length) for max_length in SFT_MAX_LENGTHS}
    result: dict[str, Any] = {"cases": []}
    for name, target, wanted in (("between", (low + high) // 2, {low: False, high: True}),
                                 ("over", high + 512, {low: False, high: False})):  # fmt: skip
        candidate = repeated(1 + math.ceil((target - once) / (twice - once)))
        kept = {cap: bool(is_valid_example(process(dict(candidate)))) for cap, process in processors.items()}
        result["cases"].append({"case": name, "tokens": length(candidate), "kept": kept, "expected": wanted})
    result["passed"] = all(case["kept"] == case["expected"] for case in result["cases"])
    return result


def _pair_check(pair: Mapping[str, Any], setup: SimpleNamespace) -> dict[str, Any]:
    from halo.data.pipeline.preferences import (  # noqa: PLC0415
        is_empty_reply,
        render_preference_row,
        tokenize_preference_row,
    )
    from halo.data.turn_markers import ends_with_terminator  # noqa: PLC0415

    config = setup.config
    max_length, max_prompt, max_completion = config.resolve_length_budget()
    result: dict[str, Any] = {"id": pair["id"], "tag": pair.get("tag"), "problems": []}
    sides = {side: pair[side] for side in ("chosen", "rejected")}
    result["empty_reply"] = {side: bool(is_empty_reply(messages[-1])) for side, messages in sides.items()}
    try:
        raw = copy.deepcopy({key: pair[key] for key in ("prompt", *sides)})
        rendered = render_preference_row(raw, setup.tokenizer)
    except ValueError as error:  # Halo refuses a pair whose template breaks the prefix invariant
        result["problems"].append(f"render_preference_row: {error}"[:800])
        result["passed"] = False
        return result
    result["prefix_invariant"] = True
    tokenized = tokenize_preference_row(
        rendered, setup.tokenizer, max_prompt_length=max_prompt, max_completion_length=max_completion,
        truncation_mode=config.truncation_mode, eos_token_ids=setup.eos,
    )  # fmt: skip
    result["budget"] = {
        "max_length": max_length, "max_prompt_length": max_prompt, "max_completion_length": max_completion
    }
    result["prompt_tokens"] = len(tokenized["prompt_input_ids"])
    for side, messages in sides.items():
        thought, text = messages[-1].get("reasoning_content"), rendered[side]
        ids = tokenized[f"{side}_input_ids"]
        verbatim = bool(thought) and f"{THOUGHT_PREFIX}{thought}{CHANNEL_END}" in text
        injected = bool(thought) and not thought.endswith("\n") and f"{thought}\n{CHANNEL_END}" in text
        result[side] = {
            "completion_tokens": len(ids),
            "truncated": len(ids) >= max_completion and not ends_with_terminator(ids, setup.tokenizer, setup.eos),
            "ends_with_terminator": bool(ends_with_terminator(ids, setup.tokenizer, setup.eos)),
            "thought_verbatim_before_channel_end": verbatim,
            "newline_injected_before_channel_end": injected,
            "completion_head": setup.tokenizer.decode(ids[:4]),
        }
        if not verbatim or injected:
            result["problems"].append(f"{side}: the thought is not written back as sampled")
        if result["empty_reply"][side]:
            result["problems"].append(f"{side}: empty reply")
        if result[side]["truncated"]:
            result["problems"].append(f"{side}: truncated at max_completion_length")
    # The prompt is rendered without a generation prompt, so each completion starts with the model's turn header,
    # which Halo then supervises on both sides: recorded, not a failure.
    result["completion_starts_with_model_header"] = all(
        rendered[side].startswith(train_sft.GEMMA4_MODEL_TURN) for side in sides
    )
    result["passed"] = not result["problems"]
    return result


def preflight(data: Path, out: Path) -> dict[str, Any]:
    """Halo's own SFT and SMPO data paths on the bundle's rows, on a CPU, with no model loaded."""
    bundle = read_bundle(data)
    report: dict[str, Any] = {"command": "preflight", "data": str(data), "sft": {}, "smpo": {}}
    try:
        setup = halo_setup("sft")
        report["sft"]["parsed_dataclasses"] = setup.parsed
        report["sft"]["eos_token_ids"] = sorted(setup.eos)
        report["sft"]["response_ids"] = setup.response_ids
        report["sft"]["loss_normalization"] = loss_normalization(setup.hf_config)
        processor, collator = sft_processor(setup, setup.config.max_length), sft_collator(setup)
        report["sft"]["collator"] = type(collator).__name__
        report["sft"]["rows"] = [_sft_row_check(row, setup, processor, collator) for row in bundle["sft"]]
        short = next(row for row in bundle["sft"] if row["tag"] == "short_math")
        report["sft"]["over_length"] = _over_length_check(short, setup)
        report["sft"]["passed"] = all(row["passed"] for row in report["sft"]["rows"]) and bool(
            report["sft"]["over_length"]["passed"]
        )
    except Exception:  # noqa: BLE001 - the report states what stopped the check
        report["sft"].update(passed=False, error=traceback.format_exc()[-LOG_TAIL_CHARS:])
    try:
        setup = halo_setup("smpo")
        report["smpo"]["parsed_dataclasses"] = setup.parsed
        report["smpo"]["pairs"] = [_pair_check(pair, setup) for pair in bundle["smpo"]]
        report["smpo"]["passed"] = all(pair["passed"] for pair in report["smpo"]["pairs"])
    except Exception:  # noqa: BLE001
        report["smpo"].update(passed=False, error=traceback.format_exc()[-LOG_TAIL_CHARS:])
    _write_json(out, report)
    return report


# --- check-datasets: every row of an SFT dataset through Halo's preprocessing -----------------------------------


def _empty_counts() -> dict[str, Any]:
    return {
        "rows_kept": 0, "rows_dropped_by_length": 0, "rows_zero_supervised": 0, "rows_with_structural_problems": 0,
        "supervised_tokens": 0, "supervised_tokens_by_category": {"math": 0, "other": 0},
        "supervised_tokens_by_thinking": {"on": 0, "off": 0}, "rows_by_thinking": {"on": 0, "off": 0},
        "max_row_tokens": 0, "problem_examples": [],
    }  # fmt: skip


def add_row_counts(counts: dict[str, Any], row: Mapping[str, Any], tokens: int, findings: Mapping[str, Any]) -> None:
    """Fold one kept row into ``counts``."""
    thinking = "off" if is_thinking_off(row["messages"]) else "on"
    category = "math" if row.get("category") == "math" else "other"
    supervised = int(findings["supervised_tokens"])
    counts["rows_kept"] += 1
    counts["rows_by_thinking"][thinking] += 1
    counts["supervised_tokens"] += supervised
    counts["supervised_tokens_by_category"][category] += supervised
    counts["supervised_tokens_by_thinking"][thinking] += supervised
    counts["max_row_tokens"] = max(counts["max_row_tokens"], tokens)
    if supervised == 0:
        counts["rows_zero_supervised"] += 1
    if findings["problems"]:
        counts["rows_with_structural_problems"] += 1
        if len(counts["problem_examples"]) < 5:
            counts["problem_examples"].append({"id": row.get("id"), "problems": list(findings["problems"])[:3]})


def check_datasets(directories: Sequence[Path], out: Path) -> dict[str, Any]:
    """Every row of each ``save_to_disk`` directory (train and test) through Halo's SFT row map at each of
    ``SFT_MAX_LENGTHS`` and its completion-only collator, as the SFT smoke recipe configures them."""
    import datasets  # noqa: PLC0415

    from halo.data.pipeline.rejected_rows import is_valid_example  # noqa: PLC0415

    setup = halo_setup("sft")
    processors = {max_length: sft_processor(setup, max_length) for max_length in SFT_MAX_LENGTHS}
    collator = sft_collator(setup)
    report: dict[str, Any] = {
        "command": "check-datasets",
        "recipe": str(KINDS["sft"][0].relative_to(REPO_ROOT)),
        "max_lengths": list(SFT_MAX_LENGTHS),
        "collator": type(collator).__name__,
        "response_ids": setup.response_ids,
        "eos_token_ids": sorted(setup.eos),
        "loss_normalization": loss_normalization(setup.hf_config),
        "datasets": {},
    }
    started = time.monotonic()
    for directory in directories:
        loaded = datasets.load_from_disk(str(directory))
        entry: dict[str, Any] = {}
        for split in ("train", "test"):
            if split not in loaded:
                continue
            counts = {"rows_in": 0, "tokenization_differs_between_lengths": 0}
            counts.update({str(max_length): _empty_counts() for max_length in SFT_MAX_LENGTHS})
            for row in loaded[split]:
                counts["rows_in"] += 1
                tokenized = {max_length: processors[max_length](dict(row)) for max_length in SFT_MAX_LENGTHS}
                kept = {max_length: bool(is_valid_example(tokenized[max_length])) for max_length in SFT_MAX_LENGTHS}
                findings = None
                for max_length in SFT_MAX_LENGTHS:
                    counts_here = counts[str(max_length)]
                    if not kept[max_length]:
                        counts_here["rows_dropped_by_length"] += 1
                        continue
                    ids = list(tokenized[max_length]["input_ids"])
                    if findings is None or ids != findings[0]:
                        if findings is not None:
                            counts["tokenization_differs_between_lengths"] += 1
                        labels = collated_labels(collator, tokenized[max_length])
                        findings = (ids, span_findings(ids, labels, setup.response_ids, setup.eos, setup.is_blank))
                    add_row_counts(counts_here, row, len(ids), findings[1])
            entry[split] = counts
        report["datasets"][str(directory)] = entry
    report["seconds"] = round(time.monotonic() - started, 1)
    _write_json(out, report)
    return report


# --- train: one smoke run in this process (Halo image, GPU) -------------------------------------------------------


def softcap_cross_entropy(raw: Any, labels: Any, cap: float, chunk_rows: int = SOFTCAP_CHUNK_ROWS) -> dict[str, Any]:
    """Summed next-token cross-entropy over the supervised positions of ``labels`` from the head's raw logits, in
    fp32, under four logit forms: uncapped, ``cap * tanh(raw / cap)`` once in fp32, the same in the logits' own
    dtype (the model's order of operations), and capped twice. Chunked over positions; no gradient."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    with torch.no_grad():
        targets = labels[:, 1:].to(raw.device)
        rows, positions = (targets != IGNORE_INDEX).nonzero(as_tuple=True)
        sums = dict.fromkeys(("uncapped", "capped_once", "capped_once_native_dtype", "capped_twice"), 0.0)
        for start in range(0, rows.numel(), chunk_rows):
            row, position = rows[start : start + chunk_rows], positions[start : start + chunk_rows]
            logits, wanted = raw[row, position], targets[row, position]
            once = cap * torch.tanh(logits.float() / cap)
            forms = {
                "uncapped": logits.float(),
                "capped_once": once,
                "capped_once_native_dtype": (torch.tanh(logits / cap) * cap).float(),
                "capped_twice": cap * torch.tanh(once / cap),
            }
            for name, values in forms.items():
                sums[name] += float(F.cross_entropy(values, wanted, reduction="sum"))
    return {"tokens": int(rows.numel()), "sums": sums}


def softcap_verdict(reference: Mapping[str, Any], trainer_loss: float, denominator: float) -> dict[str, Any]:
    """Whether the trainer's loss is the once-capped reference. Each form's mean is its sum over ``denominator``;
    a batch on which the forms lie closer together than twice the tolerance cannot tell them apart and passes on the
    match alone."""
    means = {name: total / max(denominator, 1.0) for name, total in reference["sums"].items()}
    mismatch = {name: abs(mean - trainer_loss) for name, mean in means.items()}
    once = min(mismatch["capped_once"], mismatch["capped_once_native_dtype"])
    separable = min(
        abs(means["uncapped"] - means["capped_once"]), abs(means["capped_twice"] - means["capped_once"])
    ) > 2 * SOFTCAP_TOLERANCE
    matches = once <= SOFTCAP_TOLERANCE
    closest = once < mismatch["uncapped"] and once < mismatch["capped_twice"]
    return {
        "trainer_loss": trainer_loss, "denominator": denominator, "means": means, "mismatch": mismatch,
        "forms_separable": separable, "passed": bool(matches and (closest or not separable)),
    }  # fmt: skip


def _text_config(config: Any) -> Any:
    getter = getattr(config, "get_text_config", None)
    return getter() if callable(getter) else config


def loss_observer(record: dict[str, Any], *, softcap: bool) -> train_sft.Observer:
    """Records each training batch (shapes, supervised tokens, the loss and ``num_items_in_batch``) and the trainer's
    loss settings; with ``softcap`` also the parity of the trainer loss with the manual cross-entropy of the head's
    raw logits (:func:`softcap_cross_entropy`), taken before the backward pass."""

    def observe(trainer: Any, state: dict[str, Any]) -> Callable[[], None]:
        model = trainer.model
        cap = getattr(_text_config(model.config), "final_logit_softcapping", None)
        record["trainer"] = {
            "class": type(trainer).__name__,
            "use_liger_kernel": bool(getattr(trainer.args, "use_liger_kernel", False)),
            "model_accepts_loss_kwargs": getattr(trainer, "model_accepts_loss_kwargs", None),
            "average_tokens_across_devices": getattr(trainer.args, "average_tokens_across_devices", None),
            "gradient_accumulation_steps": trainer.args.gradient_accumulation_steps,
            "final_logit_softcapping": cap,
        }
        record["batches"] = []
        captured: dict[str, Any] = {}
        handle = None
        if softcap:
            head = model.get_output_embeddings()
            record["trainer"]["output_head"] = type(head).__name__

            def keep_raw_logits(module: Any, inputs: Any, output: Any) -> None:
                if module.training and "raw" not in captured:
                    captured["raw"] = output.detach()

            handle = head.register_forward_hook(keep_raw_logits)
        original = trainer.compute_loss

        def compute_loss(model_: Any, inputs: Any, return_outputs: bool = False, num_items_in_batch: Any = None):
            captured.clear()
            labels = inputs.get("labels")
            labels = None if labels is None else labels.detach().clone()
            shapes = {key: list(value.shape) for key, value in inputs.items() if hasattr(value, "shape")}
            result = original(model_, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            loss = float((result[0] if return_outputs else result).detach())
            items = None if num_items_in_batch is None else int(num_items_in_batch)
            batch: dict[str, Any] = {"shapes": shapes, "loss": loss, "num_items_in_batch": items}
            if labels is not None:
                batch["supervised_tokens"] = int((labels[:, 1:] != IGNORE_INDEX).sum())
                batch["input_tokens"] = int(labels.shape[1])
            if softcap and model_.training and "raw" in captured and labels is not None:
                if cap is None:
                    batch["softcap"] = {"passed": False, "error": "the model config has no final_logit_softcapping"}
                else:
                    reference = softcap_cross_entropy(captured["raw"], labels, float(cap))
                    token_mean = items is not None and record["trainer"]["model_accepts_loss_kwargs"]
                    batch["softcap"] = softcap_verdict(reference, loss, items if token_mean else reference["tokens"])
            captured.clear()
            if model_.training:
                record["batches"].append(batch)
            return result

        trainer.compute_loss = compute_loss

        def finish() -> None:
            if handle is not None:
                handle.remove()
            del trainer.compute_loss

        return finish

    return observe


def live_snap_observer(record: dict[str, Any]) -> train_sft.Observer:
    """After training, the snap digest of the live wrapped model (``fixed_clip.wrapped_snap_sha256``)."""

    def observe(trainer: Any, state: dict[str, Any]) -> Callable[[], None]:
        def finish() -> None:
            from quantization.fixed_clip import wrapped_snap_sha256  # noqa: PLC0415

            try:
                record["live_snap_sha256"] = wrapped_snap_sha256(state["model"])
            except Exception as error:  # noqa: BLE001 - reported; the export parity still compares the checkpoint
                record["live_snap_error"] = f"{type(error).__name__}: {error}"[:2000]

        return finish

    return observe


def train_one(kind: str, data: Path, workdir: Path, out: Path) -> int:
    """One two-step smoke run of ``kind`` from the bundle's rows; writes its record to ``out``."""
    recipe, validate = KINDS[kind]
    halo, edge = common.load_recipe(recipe)
    record: dict[str, Any] = {"kind": kind, "recipe": str(recipe.relative_to(REPO_ROOT)), "error": None}
    try:
        halo["dataset"] = [str(write_training_data(read_bundle(data), kind, workdir))]
        plan = validate(halo, edge)
        record["plan"] = plan
        output_dir = Path(plan["output_dir"])
        if output_dir.exists() and any(output_dir.iterdir()):
            raise RuntimeError(f"{output_dir} is not empty: the smoke writes only into a fresh scratch directory")
        smoke = workdir / f"{kind}_smoke_metrics.json"
        observers = [loss_observer(record, softcap=kind == "sft"), live_snap_observer(record)]
        state = train_sft.run_halo_script(halo, plan, [], smoke_metrics=smoke, stop_at_step=SMOKE_STEPS,
                                          observers=observers)  # fmt: skip
        record.update({key: state.get(key) for key in (
            "start_snap_check", "start_snap_sha256", "final_checkpoint", "stopped_at_step", "final_step", "aborted",
            "stopped_without_checkpoint", "sidecar",
        )})  # fmt: skip
        record["wrapped"] = (state.get("manifest") or {}).get("wrap", {}).get("num_wrapped_modules")
        record["smoke"] = json.loads(smoke.read_text(encoding="utf-8"))
    except BaseException:  # noqa: BLE001 - an OOM or a refusal is the finding
        record["error"] = traceback.format_exc()[-LOG_TAIL_CHARS:]
    _write_json(out, record)
    return 1 if record["error"] else 0


def export_parity(checkpoint: Path, spec_path: Path, out_dir: Path, out: Path) -> int:
    """The checkpoint reloaded and exported on its quantizer (``export_w3_ptq.export``): every layer on the grid, and
    the snap of the reloaded master weights equal to the snap the stored export holds."""
    import torch  # noqa: PLC0415

    import export_w3_ptq as exporter  # noqa: PLC0415
    import gate12_probe as probe  # noqa: PLC0415
    from quantization.fixed_clip import stored_snap_sha256  # noqa: PLC0415

    record: dict[str, Any] = {"checkpoint": str(checkpoint), "export_dir": str(out_dir), "error": None}
    try:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        report = exporter.export(
            str(checkpoint), None, out_dir, device, aux_from=probe.MODEL_ID, aux_revision=probe.MODEL_REVISION,
            exploratory=spec_path,
        )  # fmt: skip
        record["export"] = {key: report.get(key) for key in (
            "passed", "wrapped_linears", "manifest_violations", "wrapped", "exactly_on_grid",
            "snapped_decoder_linear_sha256", "exploratory", "seconds",
        )}  # fmt: skip
        if report["passed"]:
            paths = json.loads(exporter.MODULE_MANIFEST.read_text(encoding="utf-8"))["wrap"]["wrapped_paths"]
            record["stored_snap_sha256"] = stored_snap_sha256(out_dir, paths)
    except Exception:  # noqa: BLE001
        record["error"] = traceback.format_exc()[-LOG_TAIL_CHARS:]
    _write_json(out, record)
    return 1 if record["error"] else 0


# --- gates and the orchestration ---------------------------------------------------------------------------------


def training_gates(record: Mapping[str, Any], kind: str, vram_limit: int = VRAM_LIMIT_BYTES) -> dict[str, Any]:
    """The pass/fail checks of one smoke run's record."""
    smoke = record.get("smoke") or {}
    gradients = smoke.get("gradients") or []
    peaks = [step.get("peak_reserved") or 0 for step in smoke.get("steps") or []]
    losses = [log["loss"] for log in smoke.get("logs") or [] if isinstance(log.get("loss"), (int, float))]
    batches = record.get("batches") or []
    gates = {
        "no_error": not record.get("error") and not smoke.get("error"),
        "wrapped_258": record.get("wrapped") == WRAPPED and smoke.get("manifest_wrapped") == WRAPPED,
        "start_snap_equal": record.get("start_snap_check") == "equal to the start checkpoint's snap",
        "two_steps_and_checkpoint": (
            smoke.get("global_step") == SMOKE_STEPS and record.get("stopped_at_step") == SMOKE_STEPS
            and bool(record.get("final_checkpoint")) and not record.get("stopped_without_checkpoint")
        ),
        "finite_loss": len(losses) >= SMOKE_STEPS and all(math.isfinite(loss) for loss in losses),
        "finite_nonzero_gradients_258": len(gradients) >= SMOKE_STEPS and all(
            entry.get(key) == WRAPPED
            for entry in gradients
            for key in ("wrapped", "with_gradient", "finite", "nonzero")
        ),
        "peak_vram_below_limit": bool(peaks) and max(peaks) < vram_limit,
    }  # fmt: skip
    if kind == "sft":
        longest = max((batch.get("input_tokens") or 0 for batch in batches), default=0)
        gates["near_8k_row_trained"] = longest >= NEAR_8K[0]
        verdicts = [batch.get("softcap") for batch in batches]
        gates["softcap_parity"] = bool(verdicts) and all(verdict and verdict.get("passed") for verdict in verdicts)
    else:
        shapes = [(key, shape) for batch in batches for key, shape in batch.get("shapes", {}).items()]
        widths = [shape[-1] for key, shape in shapes if "input_ids" in key]
        gates["near_8k_pair_trained"] = max(widths, default=0) >= NEAR_8K[0]
    return {"gates": gates, "passed": all(gates.values()), "peak_reserved_bytes": max(peaks, default=None),
            "step_seconds": [step.get("seconds") for step in smoke.get("steps") or []]}  # fmt: skip


def parity_gates(train: Mapping[str, Any], parity: Mapping[str, Any]) -> dict[str, Any]:
    """The export parity checks. The live digest is compared when the run could take it; if it could not, that is
    reported and the reloaded checkpoint's own snap still has to equal the stored export's."""
    export = parity.get("export") or {}
    exported = export.get("snapped_decoder_linear_sha256")
    gates = {
        "no_error": not parity.get("error"),
        "export_passed_258_on_grid": bool(export.get("passed")) and export.get("exactly_on_grid") == WRAPPED,
        "stored_equals_reloaded_snap": bool(exported) and parity.get("stored_snap_sha256") == exported,
    }
    if train.get("live_snap_sha256"):
        gates["live_equals_reloaded_snap"] = train["live_snap_sha256"] == exported
    return {"gates": gates, "passed": all(gates.values()), "live_snap_error": train.get("live_snap_error")}


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _subprocess(name: str, arguments: Sequence[str], workdir: Path) -> dict[str, Any]:
    """Run this script's ``arguments`` in a fresh Python from the repository root; output to ``<name>.log``."""
    log = workdir / f"{name}.log"
    started = time.monotonic()
    with open(log, "w", encoding="utf-8") as handle:
        completed = subprocess.run(
            [sys.executable, "-u", str(Path(__file__).resolve()), *arguments], cwd=REPO_ROOT, stdout=handle,
            stderr=subprocess.STDOUT, check=False,
        )  # fmt: skip
    text = log.read_text(encoding="utf-8", errors="replace")
    return {"returncode": completed.returncode, "seconds": round(time.monotonic() - started, 1), "log": str(log),
            "log_tail": text[-LOG_TAIL_CHARS:] if completed.returncode else None}  # fmt: skip


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) if path.exists() else 0


def run_smoke(kind: str, data: Path, workdir: Path, keep: bool) -> dict[str, Any]:
    """Train, then export from the checkpoint, each in its own process; then free the scratch disk."""
    result: dict[str, Any] = {"process": _subprocess(f"{kind}_train", [
        "train", "--kind", kind, "--data", str(data), "--workdir", str(workdir),
        "--out", str(workdir / f"{kind}_train.json"),
    ], workdir)}  # fmt: skip
    train = result["train"] = _read_json(workdir / f"{kind}_train.json")
    result.update(training_gates(train, kind))
    checkpoint = train.get("final_checkpoint")
    if checkpoint and not train.get("error"):
        export_dir = workdir / f"{kind}_export"
        result["export_process"] = _subprocess(f"{kind}_export", [
            "export-parity", "--checkpoint", checkpoint, "--exploratory-quantizer",
            str(REPO_ROOT / train["plan"]["exploratory_quantizer"]), "--out-dir", str(export_dir),
            "--out", str(workdir / f"{kind}_export.json"),
        ], workdir)  # fmt: skip
        result["export_parity"] = _read_json(workdir / f"{kind}_export.json")
        result["parity"] = parity_gates(train, result["export_parity"])
        if not keep:
            output_dir = Path(train["plan"]["output_dir"])
            result["scratch_bytes_freed"] = _directory_bytes(output_dir) + _directory_bytes(export_dir)
            shutil.rmtree(output_dir, ignore_errors=True)
            shutil.rmtree(export_dir, ignore_errors=True)
    else:
        result["parity"] = {"gates": {"checkpoint_written": False}, "passed": False}
    result["passed"] = bool(result["passed"] and result["parity"]["passed"])
    return result


def run(data: Path, report_path: Path, workdir: Path, keep: bool) -> int:
    """Preflight, the SFT smoke and the SMPO smoke, each in fresh processes; one report. Non-zero only when an SFT
    check fails."""
    workdir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"command": "run", "data": str(data), "workdir": str(workdir),
                              "vram_limit_bytes": VRAM_LIMIT_BYTES}  # fmt: skip
    report["preflight_process"] = _subprocess(
        "preflight", ["preflight", "--data", str(data), "--out", str(workdir / "preflight.json")], workdir
    )
    report["preflight"] = preflight_report = _read_json(workdir / "preflight.json")
    _write_json(report_path, report)
    report["sft"] = run_smoke("sft", data, workdir, keep)
    report["sft_passed"] = bool((preflight_report.get("sft") or {}).get("passed") and report["sft"]["passed"])
    _write_json(report_path, report)
    smpo = run_smoke("smpo", data, workdir, keep)
    smpo["preflight_passed"] = bool((preflight_report.get("smpo") or {}).get("passed"))
    smpo["status"] = "passed" if smpo["passed"] and smpo["preflight_passed"] else "deferred"
    if smpo["status"] == "deferred":
        smpo["trace"] = (smpo["train"].get("error") or smpo["process"].get("log_tail")
                         or (preflight_report.get("smpo") or {}).get("error"))  # fmt: skip
    report["smpo"] = smpo
    _write_json(report_path, report)
    print(f"SFT {'PASS' if report['sft_passed'] else 'FAIL'}; SMPO {smpo['status']}; report: {report_path}")
    return 0 if report["sft_passed"] else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("make-smoke-data", help="build the smoke bundle from B1 rollouts and the mix (local)")
    make.add_argument("--groups", type=Path, default=DEFAULT_GROUPS)
    make.add_argument("--grades", type=Path, default=DEFAULT_GRADES)
    make.add_argument("--mix", type=Path, default=DEFAULT_MIX)
    make.add_argument("--out", type=Path, required=True)
    smoke = commands.add_parser("run", help="preflight, SFT and SMPO smoke runs, one report (Halo image, GPU)")
    smoke.add_argument("--data", type=Path, required=True)
    smoke.add_argument("--report", type=Path, required=True)
    smoke.add_argument("--workdir", type=Path, default=Path("/tmp/edgethink_20a_smoke/work"))
    smoke.add_argument("--keep-checkpoints", action="store_true", help="leave the scratch checkpoints and exports")
    check = commands.add_parser("preflight", help="Halo's SFT and SMPO data paths on the bundle (no model)")
    check.add_argument("--data", type=Path, required=True)
    check.add_argument("--out", type=Path, required=True)
    train = commands.add_parser("train", help="one two-step smoke run in this process")
    train.add_argument("--kind", choices=sorted(KINDS), required=True)
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--workdir", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    export = commands.add_parser("export-parity", help="reload a checkpoint, export it, compare the snaps")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--exploratory-quantizer", type=Path, required=True)
    export.add_argument("--out-dir", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    sets = commands.add_parser("check-datasets", help="every row of SFT datasets through Halo's preprocessing (CPU)")
    sets.add_argument("--datasets", type=Path, nargs="+", required=True)
    sets.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "make-smoke-data":
        print(json.dumps(build_smoke_data(args.groups, args.mix, args.out, args.grades), indent=2))
        return 0
    if args.command == "run":
        return run(args.data, args.report, args.workdir, args.keep_checkpoints)
    if args.command == "preflight":
        report = preflight(args.data, args.out)
        return 0 if report["sft"].get("passed") else 1
    if args.command == "train":
        return train_one(args.kind, args.data, args.workdir, args.out)
    if args.command == "export-parity":
        return export_parity(args.checkpoint, args.exploratory_quantizer, args.out_dir, args.out)
    report = check_datasets(args.datasets, args.out)
    print(json.dumps({name: {split: {key: counts[key] for key in ("rows_in",)} for split, counts in entry.items()}
                      for name, entry in report["datasets"].items()}))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
