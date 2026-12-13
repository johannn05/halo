"""Publishable five-level contamination audit against public HuggingFaceH4/MATH-500 prompts.

Strictly reads ONLY public MATH-500 ``problem`` text (never ``answer`` or ``solution``) from
``HuggingFaceH4/MATH-500@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`` after verifying the exact
``test.jsonl`` SHA-256 ``35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132``.
Audits the full training split (4,612 rows), activation calibration split (172 rows), and
held-out validation/test split (137 rows) separately on BOTH wrapped training prompts and raw
source prompts (stripping appended answer-format instructions).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave_f_pool as wave_f  # noqa: E402
import wave_g_pool as wave_g  # noqa: E402
from data.dedup import normalize_prompt_text  # noqa: E402

MATH500_REPO = "HuggingFaceH4/MATH-500"
MATH500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
MATH500_FILE = "test.jsonl"
MATH500_EXPECTED_SHA256 = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"

DEFAULT_CONFIG: dict[str, Any] = {
    "near_duplicate": {
        "shingle_words": 5,
        "min_jaccard": 0.50,
        "min_containment": 0.70,
        "min_shingles_for_containment": 4,
    },
    "structural": {
        "min_numbers": 4,
        "min_tokens": 8,
    },
    "fuzzy_ngram_size": 13,
}

_BOXED_SUFFIX_RE = re.compile(
    r"(?:\s*(?:Put your final answer in \\boxed\{\}\.?|"
    r"Solve the following problem\.?\s*Put your final answer in \\boxed\{\}\.?|"
    r"Please reason step by step, and put your final answer within \\boxed\{\}\.?))\s*$",
    flags=re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_prompt_wrapper(text: str) -> str:
    """Strip appended EdgeThink boxed-answer wrapper instructions to expose the raw prompt."""
    cleaned = _BOXED_SUFFIX_RE.sub("", text.strip()).strip()
    return cleaned if cleaned else text.strip()


def extract_prompt_variants(row: Mapping[str, Any]) -> tuple[str, str]:
    """Return (wrapped_user_prompt, raw_source_prompt) from a messages-formatted row."""
    msgs = row.get("messages") or []
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    user_parts = [str(m.get("content") or "") for m in msgs if m.get("role") == "user" and m.get("content")]
    wrapped = "\n\n".join(user_parts).strip()
    raw = strip_prompt_wrapper(wrapped)
    return wrapped, raw


def _shingles(text: str, k: int) -> set[tuple[str, ...]]:
    words = normalize_prompt_text(text).split()
    if not words:
        return set()
    if len(words) < k:
        return {tuple(words)}
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _shingle_metrics(a: str, b: str, k: int = 5) -> tuple[float, float]:
    sa, sb = _shingles(a, k), _shingles(b, k)
    if not sa or not sb:
        return 0.0, 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    jacc = inter / union if union else 0.0
    cont = inter / min(len(sa), len(sb))
    return round(jacc, 4), round(cont, 4)


def audit_split(
    split_name: str,
    rows: Sequence[Mapping[str, Any]],
    ref_prompts: Sequence[str],
    config: Mapping[str, Any] = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Run all 5 contamination matching levels on both wrapped and raw prompt variants."""
    near = config["near_duplicate"]
    structural = config["structural"]
    k_shingle = int(near["shingle_words"])
    options = {k: near[k] for k in ("min_jaccard", "min_containment", "min_shingles_for_containment")}
    rank = {level: pos for pos, level in enumerate(wave_g.LEVELS)}

    # Build separate indices for wrapped, raw, and combined (union)
    index_wrapped = wave_f.GramIndex(k_shingle)
    index_raw = wave_f.GramIndex(k_shingle)
    shapes_wrapped: dict[tuple[str, ...], set[int]] = {}
    shapes_raw: dict[tuple[str, ...], set[int]] = {}

    row_meta: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        wrapped, raw = extract_prompt_variants(row)
        row_meta.append(
            {
                "id": str(row.get("id") or f"row_{idx}"),
                "category": str(row.get("category") or ""),
                "wrapped": wrapped,
                "raw": raw,
            }
        )
        if wrapped:
            index_wrapped.add(idx, [wrapped])
            sk_w = wave_g.skeleton(wrapped)
            if len(sk_w) >= structural["min_tokens"] and sum(t[0].isdigit() for t in sk_w) >= structural["min_numbers"]:
                shapes_wrapped.setdefault(sk_w, set()).add(idx)
        if raw:
            index_raw.add(idx, [raw])
            sk_r = wave_g.skeleton(raw)
            if len(sk_r) >= structural["min_tokens"] and sum(t[0].isdigit() for t in sk_r) >= structural["min_numbers"]:
                shapes_raw.setdefault(sk_r, set()).add(idx)

    best_wrapped: list[str | None] = [None] * len(rows)
    best_raw: list[str | None] = [None] * len(rows)
    best_combined: list[str | None] = [None] * len(rows)
    hit_details: dict[int, dict[str, Any]] = {}

    for ref_idx, ref_prompt in enumerate(ref_prompts):
        ref_sk = wave_g.skeleton(ref_prompt)

        hits_w = dict(index_wrapped.match(ref_prompt, **options))
        for owner in shapes_wrapped.get(ref_sk, ()):
            hits_w.setdefault(owner, "structural")

        hits_r = dict(index_raw.match(ref_prompt, **options))
        for owner in shapes_raw.get(ref_sk, ()):
            hits_r.setdefault(owner, "structural")

        for owner, lvl in hits_w.items():
            if best_wrapped[owner] is None or rank[lvl] < rank[best_wrapped[owner]]:
                best_wrapped[owner] = lvl
        for owner, lvl in hits_r.items():
            if best_raw[owner] is None or rank[lvl] < rank[best_raw[owner]]:
                best_raw[owner] = lvl

        for owner in set(hits_w) | set(hits_r):
            lvls = [l for l in (hits_w.get(owner), hits_r.get(owner)) if l is not None]
            strongest = min(lvls, key=lambda l: rank[l])
            if best_combined[owner] is None or rank[strongest] < rank[best_combined[owner]]:
                best_combined[owner] = strongest
            j_raw, c_raw = _shingle_metrics(row_meta[owner]["raw"], ref_prompt, k_shingle)
            j_wrap, c_wrap = _shingle_metrics(row_meta[owner]["wrapped"], ref_prompt, k_shingle)
            entry = hit_details.setdefault(
                owner,
                {
                    "candidate_id": row_meta[owner]["id"],
                    "category": row_meta[owner]["category"],
                    "matched_variants": set(),
                    "strongest_level": strongest,
                    "max_jaccard_raw": 0.0,
                    "max_containment_raw": 0.0,
                    "max_jaccard_wrapped": 0.0,
                    "max_containment_wrapped": 0.0,
                    "matched_ref_count": 0,
                    "candidate_raw_preview": row_meta[owner]["raw"][:180],
                },
            )
            if owner in hits_w:
                entry["matched_variants"].add("wrapped")
            if owner in hits_r:
                entry["matched_variants"].add("raw")
            if rank[strongest] < rank[entry["strongest_level"]]:
                entry["strongest_level"] = strongest
            entry["max_jaccard_raw"] = max(entry["max_jaccard_raw"], j_raw)
            entry["max_containment_raw"] = max(entry["max_containment_raw"], c_raw)
            entry["max_jaccard_wrapped"] = max(entry["max_jaccard_wrapped"], j_wrap)
            entry["max_containment_wrapped"] = max(entry["max_containment_wrapped"], c_wrap)
            entry["matched_ref_count"] += 1

    def _counts(arr: Sequence[str | None]) -> dict[str, int]:
        c = Counter(lvl for lvl in arr if lvl is not None)
        return {lvl: c.get(lvl, 0) for lvl in wave_g.LEVELS}

    flagged_cases = []
    for owner in sorted(hit_details):
        e = hit_details[owner]
        flagged_cases.append(
            {
                "candidate_id": e["candidate_id"],
                "category": e["category"],
                "matched_variants": sorted(e["matched_variants"]),
                "strongest_level": e["strongest_level"],
                "max_jaccard_raw": e["max_jaccard_raw"],
                "max_containment_raw": e["max_containment_raw"],
                "max_jaccard_wrapped": e["max_jaccard_wrapped"],
                "max_containment_wrapped": e["max_containment_wrapped"],
                "matched_ref_count": e["matched_ref_count"],
            }
        )

    return {
        "split": split_name,
        "audited_rows": len(rows),
        "category_counts": dict(sorted(Counter(m["category"] for m in row_meta).items())),
        "overlap_counts_combined": _counts(best_combined),
        "overlap_counts_raw_prompt": _counts(best_raw),
        "overlap_counts_wrapped_prompt": _counts(best_wrapped),
        "total_flagged_rows_combined": sum(x is not None for x in best_combined),
        "total_flagged_rows_raw_only_rescued": sum(r is not None and w is None for r, w in zip(best_raw, best_wrapped)),
        "flagged_cases_sanitized": flagged_cases,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publishable public MATH-500 five-level contamination audit.")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "logs/math500_public_contamination_audit.json")
    args = parser.parse_args(argv)

    from datasets import load_from_disk  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    fp = Path(
        hf_hub_download(
            repo_id=MATH500_REPO,
            filename=MATH500_FILE,
            repo_type="dataset",
            revision=MATH500_REVISION,
            token=False,
        )
    )
    actual_sha = sha256_file(fp)
    if actual_sha != MATH500_EXPECTED_SHA256:
        raise ValueError(f"MATH-500 test.jsonl SHA-256 mismatch: {actual_sha} != {MATH500_EXPECTED_SHA256}")

    # Extract public problem prompts ONLY; never read or store answer/solution fields.
    ref_prompts: list[str] = []
    with open(fp, encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            ref_prompts.append(str(obj["problem"]))
    if len(ref_prompts) != 500:
        raise ValueError(f"Expected 500 public MATH-500 prompts, got {len(ref_prompts)}")

    # Load splits separately
    sft_ds = load_from_disk(str(REPO_ROOT / "artifacts/sft_efficiency_20a/shortest_natural_sft/dataset"))
    train_rows = [dict(r) for r in sft_ds["train"]]
    test_rows = [dict(r) for r in sft_ds["test"]]

    cal_tok_rows = [
        json.loads(ln)
        for ln in (REPO_ROOT / "artifacts/act_calibration/rows/calibration_rows.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    cal_ids = {str(r["id"]) for r in cal_tok_rows}
    cal_rows_map: dict[str, dict[str, Any]] = {}
    with open(REPO_ROOT / "artifacts/training_mix/mix_75_25_v4/mix.jsonl", encoding="utf-8") as mfh:
        for ln in mfh:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if str(rec.get("id") or "") in cal_ids:
                cal_rows_map[str(rec["id"])] = rec
    cal_rows = [cal_rows_map[str(r["id"])] for r in cal_tok_rows]

    train_res = audit_split("shortest_natural_sft_train", train_rows, ref_prompts)
    cal_res = audit_split("activation_calibration_172", cal_rows, ref_prompts)
    test_res = audit_split("shortest_natural_sft_test_heldout", test_rows, ref_prompts)

    report = {
        "schema": "edgethink.public_math500_contamination_audit.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_reference": {
            "repo_id": MATH500_REPO,
            "revision": MATH500_REVISION,
            "filename": MATH500_FILE,
            "sha256": actual_sha,
            "sha256_verified": True,
            "reference_prompt_count": len(ref_prompts),
            "gold_answers_accessed": False,
            "private_sealed_files_accessed": False,
        },
        "matching_methods_and_thresholds": {
            "levels_in_priority_order": list(wave_g.LEVELS),
            "exact": "Exact raw string equality on prompt text.",
            "normalized": "Lowercase, drop math delimiters ($ \\( \\) \\[ \\] \\left \\right), collapse whitespace, strip outer punctuation.",
            "fuzzy_13gram": "At least 1 shared normalized 13-word n-gram (short prompts < 13 words emit a single full-word gram).",
            "near_duplicate": DEFAULT_CONFIG["near_duplicate"],
            "structural": DEFAULT_CONFIG["structural"],
            "prompt_variants_checked": [
                "wrapped_training_prompt (exact user message including appended boxed-answer instruction)",
                "raw_source_prompt (stripped of appended answer-format wrapper so short prompts cannot evade matching)",
            ],
        },
        "splits": {
            "train_4612": train_res,
            "calibration_172": cal_res,
            "heldout_test_137": test_res,
        },
        "historical_owner_adjudication_cross_reference": {
            "artifact": "logs/historical_audit/owner_adjudication_sanitized.json",
            "math500_flag_origin": "137-row held-out validation/test split (sft_test::train_math/35022/s0) — NOT the 172-row activation calibration set and NOT gradient training.",
            "calibration_172_historical_flags": 0,
            "dev_math_historical_flag": "sft20a/train_math_v4/38597/g1 in shortest_natural_sft/train (traced through earlier W4 training stage conv_w4_23); owner-adjudicated as template_similarity (same_answer_or_isomorphic: no, 0 genuine duplicates).",
            "genuine_duplicates_found": 0,
        },
        "scope_limitation": "This audit establishes overlap counts strictly against public HuggingFaceH4/MATH-500@6e4ed1a2 prompts under the five specified matching procedures and thresholds. It does not prove universal absence of contamination, deep semantic paraphrases, or upstream base-model pretraining overlap.",
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
