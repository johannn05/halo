"""The behavioral screen of the H3-Affine hybrid QAT-SFT run and the gate that reads it at the pause.

    python scripts/edgethink/h3_qat_screen.py build        # select the prompts, write them and their manifest

The screen is a small fixed set of math problems with gold answers and non-math multiple-choice questions, answered
greedily with thinking on, the mode the run trains and is evaluated in, by the fake-quantized model inside the
training job. Its prompts share no row with the
frozen 710-prompt evaluation, with the training and held-out rows of ``shortest_natural_sft`` or with a sealed
benchmark: the math comes from the DeepScaleR problems no split uses (``fresh_math_v4``), the questions from the
MMLU-Pro test rows the frozen suite did not draw. They are the same benchmark as the frozen suite's 240 questions,
other rows of it, so the screen says where a checkpoint is heading and is not a held-out estimate of that suite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import build_retention_suites as suites  # noqa: E402

from evaluation.general_retention import (  # noqa: E402
    MMLU_PRO_MATH_CATEGORIES,
    score_mmlu_pro,
    split_thinking_response,
)
from evaluation.generation import GenerationRequest, render_prompt  # noqa: E402
from evaluation.parsing import answers_match, extract_boxed_answer, require_locked_math_grader  # noqa: E402
from evaluation.prompting import math_messages, mmlu_messages  # noqa: E402

SCREEN_SEED = 20261207
SCREEN_COUNTS = {"math": 48, "mcq": 96}
# Thinking is on, as in training and in the frozen evaluation; with it off the step-0 model boxes one math answer
# in eight. The caps are what the job's minutes hold, under the frozen queue's, so many math completions are cut:
# the gate reads the truncation and boxed-valid rates against step 0, not against a fixed level.
SCREEN_THINKING = True
SCREEN_MAX_NEW_TOKENS = {"math": 3072, "mcq": 1536}
SCREEN_BATCH_SIZE = 96
STOP_TOKEN_IDS = (1, 106, 50)
SCREEN_FILE = REPO_ROOT / "artifacts" / "h3_qat_23" / "screen" / "screen.jsonl"
SCREEN_MANIFEST = REPO_ROOT / "manifests" / "h3_qat_screen_sha256.json"
MATH_POOL = "artifacts/training_sources/fresh_math_v4.jsonl"
MCQ_POOL = "artifacts/retention_sources/MMLU-Pro/data/test-00000-of-00001.parquet"
TRAINING_DATASET = "artifacts/sft_efficiency_20a/shortest_natural_sft/dataset"
FROZEN_MANIFEST = "logs/22f/frozen_requests_710_manifest.json"
# The gate at the pause. Rates are fractions of the screen's prompts; a drop is step 0 minus the pause.
GATE = {
    "stop_at_math_accuracy_drop": 0.08,
    "stop_at_mcq_accuracy_drop": 0.05,
    "stop_at_boxed_valid_rate_drop": 0.10,
    "stop_at_truncation_rate_rise": 0.10,
    "min_step0_math_accuracy": 0.15,
    "min_step0_mcq_accuracy": 0.30,
    "stop_when_held_out_loss_is_above_step0": True,
    "stop_when_nothing_improved": ("math_accuracy", "mcq_accuracy", "held_out_loss"),
}
GATE_INPUTS = ("math_accuracy", "mcq_accuracy", "boxed_valid_rate", "truncation_rate", "held_out_loss")
_KEY_PATTERNS = (
    ("mmlu_pro", re.compile(r"(?:^|[:/])mmlu-(\d+)$")),
    ("deepscaler", re.compile(r"(?:^|[:/])dev_math-(\d+)$")),
    ("deepscaler", re.compile(r"(?:^|/)train_math(?:_v4)?/(\d+)(?:/|$)")),
)


# ---------------------------------------------------------------------------
# Selection and disjointness
# ---------------------------------------------------------------------------


def source_key(identifier: str) -> Optional[tuple[str, int]]:
    """``(source, row number)`` of a frozen, training or held-out row id that names a DeepScaleR problem or an
    MMLU-Pro question, else ``None``."""
    for source, pattern in _KEY_PATTERNS:
        found = pattern.search(identifier)
        if found:
            return source, int(found.group(1))
    return None


def normalize_text(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def item_text(item: Mapping[str, Any]) -> str:
    return str(item["problem"] if item["suite"] == "math" else item["question"])


def require_disjoint(
    items: Sequence[Mapping[str, Any]],
    frozen: Sequence[Mapping[str, Any]],
    training: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Raises ``ValueError`` when a screen item shares its source row with a frozen request or a training or
    held-out row, or when its text is contained in one of their prompts. ``frozen`` rows are ``{"id", "prompt"}``,
    ``training`` rows ``{"id", "text"}``. Returns what was compared."""
    taken = {key for row in (*frozen, *training) for key in [source_key(str(row["id"]))] if key is not None}
    by_id = sorted(str(item["id"]) for item in items if tuple(item["key"]) in taken)
    prompts = [normalize_text(row["prompt"]) for row in frozen] + [normalize_text(row["text"]) for row in training]
    haystack = "\n".join(prompts)
    by_text = sorted(str(item["id"]) for item in items if normalize_text(item_text(item)) in haystack)
    if by_id or by_text:
        raise ValueError(
            f"{len(by_id)} screen items share a source row and {len(by_text)} a prompt text with the frozen "
            f"evaluation or the training rows, e.g. {(by_id + by_text)[:3]}"
        )
    return {"items": len(items), "frozen_requests": len(frozen), "training_rows": len(training),
            "source_rows_taken": len(taken)}  # fmt: skip


def select_screen(
    math_pool: Sequence[Mapping[str, Any]],
    mcq_pool: Sequence[Mapping[str, Any]],
    frozen: Sequence[Mapping[str, Any]],
    training: Sequence[Mapping[str, Any]],
    *,
    seed: int = SCREEN_SEED,
    counts: Mapping[str, int] = SCREEN_COUNTS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The screen's items and how they were drawn: ``counts["math"]`` DeepScaleR problems (``{"source_index",
    "prompt", "answer"}`` rows) by a seeded sample, ``counts["mcq"]`` non-math MMLU-Pro questions in equal numbers
    per category. A row whose source row or text a frozen or training row holds is not eligible; the result is
    checked again by :func:`require_disjoint`. Raises ``ValueError`` when a pool is too small."""
    taken = {key for row in (*frozen, *training) for key in [source_key(str(row["id"]))] if key is not None}
    haystack = "\n".join(
        [normalize_text(row["prompt"]) for row in frozen] + [normalize_text(row["text"]) for row in training]
    )
    math = sorted(
        (
            row
            for row in math_pool
            if ("deepscaler", int(row["source_index"])) not in taken
            and str(row["answer"]).strip()
            and normalize_text(row["prompt"]) not in haystack
        ),
        key=lambda row: int(row["source_index"]),
    )
    questions = [
        row
        for row in mcq_pool
        if str(row["category"]).strip().casefold() not in MMLU_PRO_MATH_CATEGORIES
        and 2 <= len(row["options"]) <= 10
        and ("mmlu_pro", int(row["question_id"])) not in taken
        and normalize_text(row["question"]) not in haystack
    ]
    if len(math) < counts["math"] or len(questions) < counts["mcq"]:
        raise ValueError(f"{len(math)} math and {len(questions)} question rows are eligible, short of {dict(counts)}")
    drawn = sorted(random.Random(f"{seed}:math").sample(range(len(math)), counts["math"]))
    chosen, quotas = suites.stratified_sample(
        questions, lambda row: str(row["category"]).strip().casefold(), counts["mcq"], seed, "h3_qat_screen",
        equal=True,
    )  # fmt: skip
    items: list[dict[str, Any]] = [
        {
            "id": f"h3qat_screen/math/{int(math[index]['source_index'])}", "suite": "math",
            "key": ["deepscaler", int(math[index]["source_index"])],
            "problem": str(math[index]["prompt"]), "answer": str(math[index]["answer"]),
        }
        for index in drawn
    ]  # fmt: skip
    items += [
        {
            "id": f"h3qat_screen/mcq/{int(row['question_id'])}", "suite": "mcq",
            "key": ["mmlu_pro", int(row["question_id"])],
            "category": str(row["category"]).strip().casefold(), "question": str(row["question"]),
            "options": [str(option) for option in row["options"]], "answer": str(row["answer"]),
        }
        for _, row in chosen
    ]  # fmt: skip
    compared = require_disjoint(items, frozen, training)
    selection = {
        "seed": seed, "eligible": {"math": len(math), "mcq": len(questions)}, "mcq_quota_by_category": quotas,
        "pools": {"math": len(math_pool), "mcq": len(mcq_pool)}, "compared": compared,
    }  # fmt: skip
    return items, selection


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _user_text(messages: Any) -> str:
    turns = json.loads(messages) if isinstance(messages, str) else messages
    return "\n".join(str(turn["content"]) for turn in turns if turn["role"] != "assistant")


def read_held_out_rows(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """``(frozen requests, training and held-out rows, the files read)`` of the checkout at ``root``: every
    request file the frozen 710-prompt manifest names, each required to be the frozen file, and both splits of
    ``shortest_natural_sft``. Raises ``ValueError`` on a request file that is not the frozen one."""
    import datasets  # noqa: PLC0415

    manifest = json.loads((root / FROZEN_MANIFEST).read_text(encoding="utf-8"))
    named = {f"seed{seed}": facts for seed, facts in manifest["seeds"].items()}
    named["concise_dev_math"] = manifest["concise_dev_math"]
    frozen: list[dict[str, Any]] = []
    files: dict[str, Any] = {}
    for label, facts in named.items():
        path = root / facts["path"]
        if _file_sha256(path) != facts["sha256"]:
            raise ValueError(f"{path} is not the frozen file ({facts['sha256']})")
        rows = suites.read_jsonl(path)
        frozen += [{"id": row["id"], "prompt": row["prompt"]} for row in rows]
        files[label] = {"path": facts["path"], "sha256": facts["sha256"], "rows": len(rows)}
    splits = datasets.load_from_disk(str(root / TRAINING_DATASET))
    training = [
        {"id": row["id"], "text": _user_text(row["messages"])} for split in sorted(splits) for row in splits[split]
    ]
    ids = hashlib.sha256("\n".join(sorted(row["id"] for row in training)).encode("utf-8")).hexdigest()
    files["shortest_natural_sft"] = {
        "path": TRAINING_DATASET, "rows": {split: len(splits[split]) for split in sorted(splits)},
        "row_ids_sha256": ids,
    }  # fmt: skip
    return frozen, training, files


def serialize(items: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n" for item in items).encode("utf-8")


def build_screen(root: Path = REPO_ROOT) -> tuple[bytes, dict[str, Any]]:
    """The screen file's bytes and its manifest, from the local sources of the checkout at ``root``."""
    frozen, training, files = read_held_out_rows(root)
    pools = {"math": root / MATH_POOL, "mcq": root / MCQ_POOL}
    items, selection = select_screen(suites.read_rows(pools["math"]), suites.read_rows(pools["mcq"]), frozen, training)
    body = serialize(items)
    manifest = {
        "file": str(SCREEN_FILE.relative_to(REPO_ROOT).as_posix()),
        "format": suites.RECORD_FORMAT,
        "sha256": hashlib.sha256(body).hexdigest(),
        "bytes": len(body),
        "counts": {suite: sum(item["suite"] == suite for item in items) for suite in SCREEN_COUNTS},
        "ids": [item["id"] for item in items],
        "selection": selection,
        "pools": {
            suite: {"path": path.relative_to(root).as_posix(), "sha256": _file_sha256(path)}
            for suite, path in pools.items()
        },
        "disjoint_from": files,
        "caveat": "the questions are MMLU-Pro test rows outside the frozen suite's 240: the same benchmark, other "
        "rows; no knowledge pool of another benchmark is in this checkout",
    }
    return body, manifest


def load_screen(path: Path = SCREEN_FILE, manifest: Path = SCREEN_MANIFEST) -> list[dict[str, Any]]:
    """The screen's items. Raises ``ValueError`` unless ``path`` is the file the tracked manifest records."""
    recorded = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if not Path(path).is_file() or _file_sha256(Path(path)) != recorded["sha256"]:
        raise ValueError(
            f"{path} is not the screen {Path(manifest).name} records ({recorded['sha256']}): write it with "
            "`python scripts/edgethink/h3_qat_screen.py build`"
        )
    items = suites.read_jsonl(Path(path))
    if [item["id"] for item in items] != recorded["ids"]:
        raise ValueError(f"{path} does not hold the ids {Path(manifest).name} records")
    return items


def evenly_spaced(items: Sequence[Mapping[str, Any]], limits: Mapping[str, Optional[int]]) -> list[dict[str, Any]]:
    """Per suite, ``limits[suite]`` items spread evenly over the suite's file order; all of a suite without one."""
    kept: list[dict[str, Any]] = []
    for suite in SCREEN_COUNTS:
        rows = [dict(item) for item in items if item["suite"] == suite]
        limit = limits.get(suite)
        if limit is not None and not 0 < limit <= len(rows):
            raise ValueError(f"the screen holds {len(rows)} {suite} items, asked for {limit}")
        kept += rows if limit is None else [rows[index * len(rows) // limit] for index in range(limit)]
    return kept


# ---------------------------------------------------------------------------
# Prompts, generation and scoring
# ---------------------------------------------------------------------------


def screen_request(item: Mapping[str, Any]) -> GenerationRequest:
    messages = math_messages(item["problem"]) if item["suite"] == "math" else mmlu_messages(item)
    return GenerationRequest(id=str(item["id"]), messages=messages, thinking=SCREEN_THINKING)


def generate_greedy(
    model: Any, tokenizer: Any, prompts: Sequence[str], max_new_tokens: int, batch_size: int = SCREEN_BATCH_SIZE
) -> list[dict[str, Any]]:
    """Greedy completions of rendered ``prompts`` in left-padded batches, longest prompts first, returned in the
    order given: ``{"text", "num_tokens", "truncated"}``, truncated meaning the cap was reached without a stop
    token."""
    import torch  # noqa: PLC0415

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0
    device = next(model.parameters()).device
    encoded = [tokenizer(prompt, add_special_tokens=False)["input_ids"] for prompt in prompts]
    order = sorted(range(len(prompts)), key=lambda index: -len(encoded[index]))
    completions: list[Optional[dict[str, Any]]] = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        inputs = tokenizer(
            [prompts[index] for index in batch], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=list(STOP_TOKEN_IDS),
                pad_token_id=tokenizer.pad_token_id, use_cache=True,
            )  # fmt: skip
        for index, sequence in zip(batch, generated, strict=True):
            ids = sequence[inputs["input_ids"].shape[1] :].tolist()
            stops = [position for position, token in enumerate(ids) if token in STOP_TOKEN_IDS]
            ids = ids[: stops[0] + 1] if stops else ids
            completions[index] = {
                "text": tokenizer.decode(ids, skip_special_tokens=False), "num_tokens": len(ids),
                "truncated": not stops and len(ids) >= max_new_tokens,
            }  # fmt: skip
    return [completion for completion in completions if completion is not None]


def score_screen(items: Sequence[Mapping[str, Any]], completions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The gate's inputs from one screen run and what each item did.

    Math is strict: a boxed answer in the response that the locked grader equates with the gold answer; a
    question is right when the extracted letter is the gold letter (``score_mmlu_pro``). Raises ``RuntimeError``
    where the locked grader is not installed and ``ValueError`` on a suite without items."""
    require_locked_math_grader()
    if len(items) != len(completions):
        raise ValueError(f"{len(items)} items, {len(completions)} completions")
    pairs = {suite: [(i, c) for i, c in zip(items, completions) if i["suite"] == suite] for suite in SCREEN_COUNTS}
    if not all(pairs.values()):
        raise ValueError(f"the screen needs both suites, got {[(suite, len(rows)) for suite, rows in pairs.items()]}")
    math_rows = []
    for item, completion in pairs["math"]:
        mode = split_thinking_response(completion["text"], SCREEN_THINKING)
        boxed = extract_boxed_answer(mode.response) if mode.response else None
        math_rows.append({
            "id": item["id"], "predicted": boxed, "boxed": boxed is not None,
            "correct": boxed is not None and answers_match(boxed, str(item["answer"])),
            "mode_compliant": mode.mode_compliant, "num_tokens": completion["num_tokens"],
            "truncated": bool(completion["truncated"]),
        })  # fmt: skip
    mcq = score_mmlu_pro(
        [{**item, "thinking": SCREEN_THINKING} for item, _ in pairs["mcq"]],
        [{"text": completion["text"]} for _, completion in pairs["mcq"]],
        enforce_size=False,
    )
    mcq_rows = [
        {**row, "num_tokens": completion["num_tokens"], "truncated": bool(completion["truncated"])}
        for row, (_, completion) in zip(mcq["items"], pairs["mcq"], strict=True)
    ]
    rows = math_rows + mcq_rows

    def rate(flags: Sequence[bool]) -> float:
        return sum(bool(flag) for flag in flags) / len(flags)

    return {
        "math_accuracy": rate([row["correct"] for row in math_rows]),
        "mcq_accuracy": rate([row["correct"] for row in mcq_rows]),
        "boxed_valid_rate": rate([row["boxed"] for row in math_rows]),
        "truncation_rate": rate([row["truncated"] for row in rows]),
        "counts": {"math": len(math_rows), "mcq": len(mcq_rows)},
        "math_correct": sum(row["correct"] for row in math_rows),
        "mcq_correct": sum(row["correct"] for row in mcq_rows),
        "mcq_valid_format_rate": rate([row["valid_format"] for row in mcq_rows]),
        "truncation_rate_by_suite": {
            "math": rate([row["truncated"] for row in math_rows]), "mcq": rate([row["truncated"] for row in mcq_rows]),
        },
        "mode_compliance": rate([row["mode_compliant"] for row in rows]),
        "mean_tokens": {
            "math": sum(row["num_tokens"] for row in math_rows) / len(math_rows),
            "mcq": sum(row["num_tokens"] for row in mcq_rows) / len(mcq_rows),
        },
        "items": {"math": math_rows, "mcq": mcq_rows},
    }  # fmt: skip


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def baseline_problems(baseline: Mapping[str, Any], constants: Mapping[str, Any] = GATE) -> list[str]:
    """Why the step-0 screen cannot gate a run, if it cannot: an accuracy so low at step 0 that the screen has
    no room to show a fall."""
    problems = []
    missing = [name for name in ("math_accuracy", "mcq_accuracy") if not _is_number(baseline.get(name))]
    if missing:
        return [f"step 0 has no finite {missing}"]
    if baseline["math_accuracy"] < constants["min_step0_math_accuracy"]:
        problems.append(f"the math accuracy is {baseline['math_accuracy']:.3f} at step 0")
    if baseline["mcq_accuracy"] < constants["min_step0_mcq_accuracy"]:
        problems.append(f"the question accuracy is {baseline['mcq_accuracy']:.3f} at step 0")
    return problems


def evaluate_gate(
    baseline: Mapping[str, Any], paused: Mapping[str, Any], constants: Mapping[str, Any] = GATE
) -> dict[str, Any]:
    """Whether the run continues past the pause: ``{"decision": "continue" | "stop", "stop_reasons", "inputs",
    "constants"}``. ``baseline`` (step 0) and ``paused`` hold the ``GATE_INPUTS``.

    It stops on a missing or non-finite input, on a math or question accuracy or a boxed-valid rate that fell by
    the stated points, on a truncation rate that rose by the stated points, on a held-out loss above step 0's, and
    when none of math accuracy, question accuracy and held-out loss improved at all.
    """
    inputs = {name: {"step0": baseline.get(name), "pause": paused.get(name)} for name in GATE_INPUTS}
    result = {"inputs": inputs, "constants": dict(constants)}
    missing = [
        f"{name} at {when}" for name, pair in inputs.items() for when, value in pair.items() if not _is_number(value)
    ]
    if missing:
        return {**result, "decision": "stop", "stop_reasons": [f"no finite value of {missing}"]}
    reasons = []
    tolerance = 1e-9
    for name in ("math_accuracy", "mcq_accuracy", "boxed_valid_rate"):
        drop, limit = baseline[name] - paused[name], constants[f"stop_at_{name}_drop"]
        if drop >= limit - tolerance:
            reasons.append(f"{name} fell by {drop:.4f}, at or over {limit}")
    rise, limit = paused["truncation_rate"] - baseline["truncation_rate"], constants["stop_at_truncation_rate_rise"]
    if rise >= limit - tolerance:
        reasons.append(f"truncation_rate rose by {rise:.4f}, at or over {limit}")
    if constants["stop_when_held_out_loss_is_above_step0"] and paused["held_out_loss"] > baseline["held_out_loss"]:
        reasons.append(f"held_out_loss {paused['held_out_loss']} is above step 0's {baseline['held_out_loss']}")
    improved = {
        "math_accuracy": paused["math_accuracy"] > baseline["math_accuracy"],
        "mcq_accuracy": paused["mcq_accuracy"] > baseline["mcq_accuracy"],
        "held_out_loss": paused["held_out_loss"] < baseline["held_out_loss"],
    }
    if not any(improved[name] for name in constants["stop_when_nothing_improved"]):
        reasons.append(f"none of {list(constants['stop_when_nothing_improved'])} improved")
    return {**result, "improved": improved, "decision": "stop" if reasons else "continue", "stop_reasons": reasons}


DEEPSCALER_REPO = "agentica-org/DeepScaleR-Preview-Dataset"
DEEPSCALER_REVISION = "b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29"
DEEPSCALER_FILE = "deepscaler.json"
DEEPSCALER_FILE_SHA256 = "4e9e7b18248d982b4498a54a6bdb37b1bb653cf5f77bc309fa67a6c2533c8ba4"
MMLU_PRO_REPO = "TIGER-Lab/MMLU-Pro"
MMLU_PRO_REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
MMLU_PRO_FILE = "data/test-00000-of-00001.parquet"
MMLU_PRO_FILE_SHA256 = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"


def reconstruct_screen_from_manifest(
    out_path: Path,
    *,
    manifest_path: Path = SCREEN_MANIFEST,
    anonymous: bool = True,
) -> dict[str, Any]:
    """Reconstruct the exact byte-identical step-125 behavioral screen directly from the tracked
    ``manifests/h3_qat_screen_sha256.json`` IDs plus pinned public Hugging Face datasets (DeepScaleR + MMLU-Pro),
    without requiring historical ``logs/22f/*`` or local pool artifacts. Verifies both upstream file digests and the
    exact output SHA-256 recorded in the manifest."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    recorded = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    tok_kw: dict[str, Any] = {"token": False} if anonymous else {}
    deep_fp = Path(
        hf_hub_download(DEEPSCALER_REPO, DEEPSCALER_FILE, repo_type="dataset", revision=DEEPSCALER_REVISION, **tok_kw)
    )
    deep_sha = _file_sha256(deep_fp)
    if deep_sha != DEEPSCALER_FILE_SHA256:
        raise ValueError(f"DeepScaleR SHA-256 {deep_sha} != expected {DEEPSCALER_FILE_SHA256}")
    mmlu_fp = Path(
        hf_hub_download(MMLU_PRO_REPO, MMLU_PRO_FILE, repo_type="dataset", revision=MMLU_PRO_REVISION, **tok_kw)
    )
    mmlu_sha = _file_sha256(mmlu_fp)
    if mmlu_sha != MMLU_PRO_FILE_SHA256:
        raise ValueError(f"MMLU-Pro SHA-256 {mmlu_sha} != expected {MMLU_PRO_FILE_SHA256}")

    deep_rows = json.loads(deep_fp.read_text(encoding="utf-8"))
    mmlu_rows = {int(r["question_id"]): r for r in pq.read_table(mmlu_fp).to_pylist()}
    items: list[dict[str, Any]] = []
    for item_id in recorded["ids"]:
        parts = str(item_id).split("/")
        if len(parts) != 3:
            raise ValueError(f"Unexpected screen item id format: {item_id!r}")
        suite, idx = parts[1], int(parts[2])
        if suite == "math":
            row = deep_rows[idx]
            items.append(
                {
                    "id": str(item_id),
                    "suite": "math",
                    "key": ["deepscaler", idx],
                    "problem": str(row["problem"]),
                    "answer": str(row["answer"]),
                }
            )
        elif suite == "mcq":
            row = mmlu_rows[idx]
            items.append(
                {
                    "id": str(item_id),
                    "suite": "mcq",
                    "key": ["mmlu_pro", idx],
                    "category": str(row["category"]).strip().casefold(),
                    "question": str(row["question"]),
                    "options": [str(opt) for opt in row["options"]],
                    "answer": str(row["answer"]),
                }
            )
        else:
            raise ValueError(f"Unknown screen suite {suite!r} in id {item_id!r}")

    body = serialize(items)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    load_screen(target, manifest=manifest_path)
    return {
        "file": str(target),
        "rows": len(items),
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "counts": {suite: sum(item["suite"] == suite for item in items) for suite in SCREEN_COUNTS},
        "verified_against_manifest": True,
        "anonymous": anonymous,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    building = commands.add_parser("build", help="select the screen from the local sources and write it")
    building.add_argument("--root", type=Path, default=REPO_ROOT, help="the checkout that holds artifacts/ and logs/")
    building.add_argument("--out", type=Path, default=SCREEN_FILE)
    building.add_argument("--manifest", type=Path, default=SCREEN_MANIFEST)
    reconstructing = commands.add_parser(
        "reconstruct",
        help="reconstruct the exact pinned screen.jsonl anonymously from tracked manifest IDs + public HF datasets",
    )
    reconstructing.add_argument("--out", type=Path, required=True)
    reconstructing.add_argument("--manifest", type=Path, default=SCREEN_MANIFEST)
    reconstructing.add_argument("--anonymous", action="store_true", default=True)
    args = parser.parse_args(argv)
    if args.command == "reconstruct":
        report = reconstruct_screen_from_manifest(args.out, manifest_path=args.manifest, anonymous=args.anonymous)
        print(json.dumps(report, indent=2))
        return 0
    body, manifest = build_screen(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(body)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: manifest[key] for key in ("file", "sha256", "bytes", "counts", "selection")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
