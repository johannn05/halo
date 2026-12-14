"""The token rows of the activation-weighted calibration: training rows to calibrate on, held-out rows to probe.

    python scripts/edgethink/calibration_rows.py --out-dir artifacts/act_calibration/rows

Two sets that share nothing, both rendered and masked as the trainer reads them. The calibration rows come from
the training mix, by rendered tokens near :data:`CALIBRATION_SHARES` (``activation_moments.py`` reads them). The
probe rows are :data:`PROBE_ROWS` rows of the mix's held-out split (``teacher_kl_probe.py`` scores them).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import finalize_training_mix as training_mix  # noqa: E402
import three_way_report  # noqa: E402
import token_balanced_mix as mixer  # noqa: E402
from evaluation.gemma4_tokenizer import LocalGemma4Tokenizer  # noqa: E402

MIX_DIR = REPO_ROOT / "artifacts" / "training_mix" / "mix_75_25_v4"
RETENTION_REQUESTS = REPO_ROOT / "artifacts" / "generation" / "retention" / "requests.jsonl"
SAMPLE_SEED = 20261207
CALIBRATION_SHARES = {"math": 0.55, "general_qa": 0.22, "instruction_following": 0.13, "tool_calling": 0.10}
CALIBRATION_TOKENS = 220_000  # rendered tokens over the four categories
PROBE_ROWS = 32
TRAINER_MAX_LENGTH = three_way_report.TRAINER_MAX_LENGTH
MIN_CHECKED_PROMPT_CHARACTERS = 50  # a shorter opening message is too generic to look for in an evaluation prompt


def largest_remainder(shares: Mapping[str, float], total: int) -> dict[str, int]:
    """``total`` split by ``shares`` into whole numbers that sum to it; ties go to the earlier key."""
    exact = {key: share * total for key, share in shares.items()}
    counts = {key: int(value) for key, value in exact.items()}
    by_remainder = sorted(shares, key=lambda key: counts[key] - exact[key])
    for key in by_remainder[: total - sum(counts.values())]:
        counts[key] += 1
    return counts


def draw_by_tokens(
    statistics: Sequence[Mapping[str, Any]], shares: Mapping[str, float], total_tokens: int, seed: int = SAMPLE_SEED
) -> dict[str, list[str]]:
    """Ids of each category whose rendered tokens come to its share of ``total_tokens`` and not above it.

    A category's eligible rows (no repeated copy, at most the trainer's length) are shuffled by ``seed`` and taken
    in that order, each unless it would pass the category's target. Raises ``ValueError`` when a category cannot
    reach nine tenths of its target.
    """
    chosen: dict[str, list[str]] = {}
    for category, share in shares.items():
        eligible = sorted(
            (row for row in statistics
             if row["category"] == category and "#" not in row["id"] and row["rendered_tokens"] <= TRAINER_MAX_LENGTH),
            key=lambda row: row["id"],
        )  # fmt: skip
        random.Random(f"{seed}:calibration:{category}").shuffle(eligible)
        target, taken, ids = share * total_tokens, 0, []
        for row in eligible:
            if taken + row["rendered_tokens"] <= target:
                ids.append(row["id"])
                taken += row["rendered_tokens"]
        if taken < 0.9 * target:
            raise ValueError(f"{category} holds {taken} eligible rendered tokens toward a target of {target:.0f}")
        chosen[category] = sorted(ids)
    return chosen


def draw_probe_ids(
    rendered_tokens: Mapping[str, int], categories: Mapping[str, str], count: int = PROBE_ROWS,
    seed: int = SAMPLE_SEED,
) -> dict[str, list[str]]:
    """``count`` held-out ids, split over the categories by :data:`CALIBRATION_SHARES` in whole rows.

    Raises ``ValueError`` when a category holds too few rows of at most the trainer's length.
    """
    chosen: dict[str, list[str]] = {}
    for category, wanted in largest_remainder(CALIBRATION_SHARES, count).items():
        eligible = sorted(
            row_id for row_id, tokens in rendered_tokens.items()
            if categories[row_id] == category and tokens <= TRAINER_MAX_LENGTH
        )  # fmt: skip
        if len(eligible) < wanted:
            raise ValueError(f"the held-out split holds {len(eligible)} usable {category} rows, {wanted} are wanted")
        chosen[category] = sorted(random.Random(f"{seed}:probe:{category}").sample(eligible, wanted))
    return chosen


def render_rows(
    stored: Mapping[str, Mapping[str, Any]], ids_by_category: Mapping[str, Sequence[str]], tokenizer: Any,
    template: str, *, set_name: str,
) -> list[dict[str, Any]]:
    """Scorer rows of the chosen stored rows: the trainer's rendering, with the assistant's tokens as spans."""
    tokens = mixer.Gemma4MaskTokens.from_tokenizer(tokenizer)
    rows = []
    for category, ids in ids_by_category.items():
        for row_id in ids:
            input_ids = training_mix.render_as_halo(tokenizer, stored[row_id], template)
            labels = mixer.build_gemma4_multiturn_assistant_mask(input_ids, tokens)
            rows.append({
                "id": row_id, "set": set_name, "group": category, "category": category, "input_ids": input_ids,
                "spans": three_way_report.label_spans(labels),
            })  # fmt: skip
    return rows


def count_evaluation_overlaps(
    stored: Sequence[Mapping[str, Any]], evaluation_prompts: Sequence[str]
) -> dict[str, int]:
    """How many rows open with a user message that an evaluation prompt contains, and how many were too short.

    A row's opening user message is looked for, whitespace collapsed, inside each rendered evaluation prompt;
    messages under :data:`MIN_CHECKED_PROMPT_CHARACTERS` characters are counted apart and not looked for.
    """
    haystack = [" ".join(prompt.split()) for prompt in evaluation_prompts]
    found = short = 0
    for row in stored:
        needle = " ".join(mixer.first_user_text({"id": row["id"], "messages": json.loads(row["messages"])}).split())
        if len(needle) < MIN_CHECKED_PROMPT_CHARACTERS:
            short += 1
        elif any(needle in prompt for prompt in haystack):
            found += 1
    return {"rows": len(stored), "found_in_an_evaluation_prompt": found, "too_short_to_check": short}


def write_rows(rows: Sequence[Mapping[str, Any]], out: Path, notes: Mapping[str, Any]) -> dict[str, Any]:
    """Write scorer rows as JSONL and, beside them, a manifest of what they hold."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    categories: dict[str, dict[str, int]] = {}
    for row in rows:
        entry = categories.setdefault(row["category"], {"rows": 0, "tokens": 0, "supervised_tokens": 0})
        entry["rows"] += 1
        entry["tokens"] += len(row["input_ids"])
        entry["supervised_tokens"] += sum(end - start for start, end in row["spans"])
    tokens = sum(entry["tokens"] for entry in categories.values())
    manifest = {
        "rows": len(rows),
        "tokens": tokens,
        "supervised_tokens": sum(entry["supervised_tokens"] for entry in categories.values()),
        "longest_row_tokens": max(len(row["input_ids"]) for row in rows),
        "categories": {
            name: {**entry, "share_of_tokens": entry["tokens"] / tokens} for name, entry in categories.items()
        },
        "seed": SAMPLE_SEED,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        **notes,
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_row_sets(mix_dir: Path, requests: Path, out_dir: Path, tokenizer: Any) -> dict[str, Any]:
    """Draw, render and write the calibration rows and the probe rows; returns both manifests.

    Raises ``ValueError`` when a calibration row is held out or opens with an evaluation prompt, or a probe row
    is a training row.
    """
    template = training_mix.train_template_text()
    statistics = training_mix.read_jsonl(mix_dir / "row_stats.jsonl")
    held_out = {row["id"]: row for row in training_mix.iter_jsonl(mix_dir / "heldout.jsonl")}
    calibration_ids = draw_by_tokens(statistics, CALIBRATION_SHARES, CALIBRATION_TOKENS)
    wanted = {row_id for ids in calibration_ids.values() for row_id in ids}
    training = {row["id"]: row for row in training_mix.iter_jsonl(mix_dir / "mix.jsonl") if row["id"] in wanted}
    evaluation_prompts = [row["prompt"] for row in training_mix.iter_jsonl(requests)]
    overlaps = count_evaluation_overlaps(list(training.values()), evaluation_prompts)
    if wanted & set(held_out) or overlaps["found_in_an_evaluation_prompt"]:
        raise ValueError(f"calibration rows must be training rows only: {len(wanted & set(held_out))} are held "
                         f"out, {overlaps['found_in_an_evaluation_prompt']} open with an evaluation prompt")
    calibration = render_rows(training, calibration_ids, tokenizer, template, set_name="calibration")

    rendered = {row_id: len(training_mix.render_as_halo(tokenizer, row, template)) for row_id, row in held_out.items()}
    probe_ids = draw_probe_ids(rendered, {row_id: row["category"] for row_id, row in held_out.items()})
    chosen = {row_id for ids in probe_ids.values() for row_id in ids}
    in_training = chosen & {row["id"] for row in statistics}
    if in_training or chosen & wanted:
        raise ValueError(f"{len(in_training)} probe rows are training rows")
    probe = render_rows(held_out, probe_ids, tokenizer, template, set_name="probe")
    source = {"mix": mix_dir.name, "template": "the pinned training template"}
    return {
        "calibration": write_rows(calibration, out_dir / "calibration_rows.jsonl", {
            **source, "from": "mix.jsonl", "target_tokens": CALIBRATION_TOKENS, "target_shares": CALIBRATION_SHARES,
            "rows_in_the_held_out_split": 0,
            "evaluation_prompts_checked": {"file": requests.name, "prompts": len(evaluation_prompts), **overlaps},
        }),  # fmt: skip
        "probe": write_rows(probe, out_dir / "probe_rows.jsonl", {
            **source, "from": "heldout.jsonl", "held_out_rows": len(held_out), "rows_in_the_training_mix": 0,
            "rows_among_the_calibration_rows": 0,
        }),  # fmt: skip
    }


EXPECTED_CALIB_ROWS_SHA256 = "0cf864e3ea1a575f5784797b82f683a6016c281ebdb83104b95d572d255c28c5"


def tokenize_reconstructed_calibration_rows(
    reconstructed_jsonl: Path,
    out_jsonl: Path,
    *,
    tokenizer: Any = None,
    anonymous: bool = True,
    expected_file_sha256: Optional[str] = EXPECTED_CALIB_ROWS_SHA256,
) -> dict[str, Any]:
    """Deterministically tokenize publicly reconstructed ``calibration_rows_172.jsonl`` into ``calibration_rows.jsonl``
    with exact ``input_ids`` and assistant ``spans``, verifying every row's ``input_ids_sha256``, ``num_tokens``,
    ``supervised_tokens``, and (when provided) the byte-exact file SHA-256 of the historical calibration artifact."""
    reconstructed_path = Path(reconstructed_jsonl)
    if not reconstructed_path.is_file():
        raise FileNotFoundError(f"Reconstructed calibration JSONL not found: {reconstructed_path}")
    if tokenizer is None:
        tokenizer = LocalGemma4Tokenizer.from_pretrained(local_files_only=False, anonymous=anonymous)
    template = training_mix.train_template_text()
    mask_tokens = mixer.Gemma4MaskTokens.from_tokenizer(tokenizer)
    src_rows = [json.loads(ln) for ln in reconstructed_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not src_rows:
        raise ValueError(f"No rows found in {reconstructed_path}")

    tokenized: list[dict[str, Any]] = []
    for idx, row in enumerate(src_rows):
        row_id = str(row["id"])
        cat = str(row["category"])
        stored = {
            "id": row_id,
            "messages": row["messages"] if isinstance(row["messages"], str) else json.dumps(row["messages"], ensure_ascii=False),
            "tools": None
            if row.get("tools") is None
            else (row["tools"] if isinstance(row["tools"], str) else json.dumps(row["tools"], ensure_ascii=False)),
        }
        input_ids = training_mix.render_as_halo(tokenizer, stored, template)
        labels = mixer.build_gemma4_multiturn_assistant_mask(input_ids, mask_tokens)
        spans = three_way_report.label_spans(labels)
        if "num_tokens" in row and len(input_ids) != int(row["num_tokens"]):
            raise ValueError(f"row[{idx}] ({row_id}): tokenized len {len(input_ids)} != expected num_tokens {row['num_tokens']}")
        sup_tokens = sum(end - start for start, end in spans)
        if "supervised_tokens" in row and sup_tokens != int(row["supervised_tokens"]):
            raise ValueError(
                f"row[{idx}] ({row_id}): supervised tokens {sup_tokens} != expected {row['supervised_tokens']}"
            )
        if "input_ids_sha256" in row:
            got_ids_sha = hashlib.sha256(json.dumps(input_ids, separators=(",", ":")).encode("utf-8")).hexdigest()
            if got_ids_sha != str(row["input_ids_sha256"]):
                raise ValueError(
                    f"row[{idx}] ({row_id}): input_ids SHA-256 {got_ids_sha} != expected {row['input_ids_sha256']}"
                )
        tokenized.append(
            {
                "id": row_id,
                "set": str(row.get("set") or "calibration"),
                "group": str(row.get("group") or cat),
                "category": cat,
                "input_ids": input_ids,
                "spans": spans,
            }
        )

    manifest = write_rows(
        tokenized,
        Path(out_jsonl),
        {
            "from": reconstructed_path.name,
            "template": "configs/edgethink/gemma4_edgethink_train.jinja",
            "reconstructed_from_public_dataset": True,
        },
    )
    if expected_file_sha256 is not None and manifest["sha256"] != expected_file_sha256:
        raise ValueError(
            f"Tokenized calibration file SHA-256 {manifest['sha256']} != expected {expected_file_sha256}"
        )
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--mix-dir", type=Path, default=MIX_DIR)
    parser.add_argument("--requests", type=Path, default=RETENTION_REQUESTS, help="the evaluation prompts")
    parser.add_argument(
        "--from-reconstructed",
        type=Path,
        default=None,
        help="tokenize publicly reconstructed calibration_rows_172.jsonl into calibration_rows.jsonl with SHA-256 parity verification",
    )
    parser.add_argument(
        "--out-jsonl",
        type=Path,
        default=None,
        help="output path for --from-reconstructed (default: <out-dir>/calibration_rows.jsonl)",
    )
    parser.add_argument("--anonymous", action="store_true", default=True, help="fetch pinned tokenizer anonymously (token=False)")
    args = parser.parse_args(argv)
    if args.from_reconstructed is not None:
        out_path = args.out_jsonl or (
            (args.out_dir / "calibration_rows.jsonl")
            if args.out_dir is not None
            else args.from_reconstructed.with_name("calibration_rows.jsonl")
        )
        manifest = tokenize_reconstructed_calibration_rows(
            args.from_reconstructed, out_path, anonymous=args.anonymous
        )
        print(json.dumps(manifest, indent=2))
        return 0
    if args.out_dir is None:
        parser.error("--out-dir is required unless --from-reconstructed is provided")
    tokenizer = LocalGemma4Tokenizer.from_pretrained(local_files_only=True)
    print(json.dumps(build_row_sets(args.mix_dir, args.requests, args.out_dir, tokenizer), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
