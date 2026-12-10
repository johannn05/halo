"""Read-only historical contamination audit bundle builder ($0 CPU-only).

Constructs verified ``messages``-schema candidate files and paired ``texts``-schema
``--source-texts`` maps (recovering unwrapped raw prompts for every wrapped math/STEM row)
for the complete training lineage of Flagship ``H3-QAT-4`` and ``G1 v4``, so the owner can
run the repaired 5-level ``wave_g_sealed_check.py`` locally against ``reference/``.

NEVER modifies any frozen dataset or checkpoint. NEVER accesses ``reference/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import datasets

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import wave_f_pool as wave_f  # noqa: E402
import wave_g_candidates as candidates_policy  # noqa: E402
import wave_g_curated as curated  # noqa: E402
import wave_g_pool as wave_g  # noqa: E402
from evaluation.prompting import MATH_ANSWER_INSTRUCTION  # noqa: E402

MATH_SUFFIX = f"\n\n{MATH_ANSWER_INSTRUCTION}"
SFT_DATASET_DIR = REPO_ROOT / "artifacts" / "sft_efficiency_20a" / "shortest_natural_sft" / "dataset"
GROUPS_FILE = REPO_ROOT / "artifacts" / "grpo_round1_b1_step600_notrunc" / "groups.jsonl"
CAL_ROWS_FILE = REPO_ROOT / "artifacts" / "act_calibration" / "rows" / "calibration_rows.jsonl"
MIX_V4_FILE = REPO_ROOT / "artifacts" / "training_mix" / "mix_75_25_v4" / "mix.jsonl"
G1_V4_ROWS_FILE = REPO_ROOT / "artifacts" / "wave_g_curated" / "g1_training_rows_v4.jsonl"
G1_V4_MAP_FILE = REPO_ROOT / "artifacts" / "wave_g_curated" / "id_text_map_v4.jsonl"
G1_COMPONENTS_DIR = REPO_ROOT / "artifacts" / "wave_g_curated" / "components"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "historical_audit"

FROZEN_INPUT_PINS = {
    "sft_train_arrow": "fe06004729a240c6b9405cd1f1851dd5ee061cccc04c14dc69e001402225eb71",
    "sft_test_arrow": "45e77b201d451f79f4585741acd43ec9cb73fffbdd4b6cc906ab85fa71828cab",
    "groups": "6b8b6eaf33cfd377d4ca0f30fbf68c4548226a5b68016fa1e87ca0e17b861758",
    "calibration_rows": "0cf864e3ea1a575f5784797b82f683a6016c281ebdb83104b95d572d255c28c5",
    "mix_v4": "bd184fc4916596444ca230f7e1475eab7a13b12d0601c12a5e274029dc205382",
    "g1_v4_rows": "df66969cf1d9319f57e6665c176f58531ebd84c84abd0f2da6e333937b21a5f6",
    "g1_v4_map": "00256548c82dd730e68322ffccc8a0365d4eae598de341cd9ae11910a09c8a9f",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _strip_math_suffix(user_text: str) -> Optional[str]:
    if user_text.endswith(MATH_SUFFIX):
        raw = user_text[: -len(MATH_SUFFIX)]
        if raw.strip():
            return raw
    return None


def _verify_roundtrip(cand_rows: Sequence[Mapping[str, Any]], source_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    loaded = candidates_policy.load_source_texts(source_rows)
    if set(loaded) != {str(r["id"]) for r in cand_rows}:
        raise ValueError("source_texts IDs do not match candidate IDs")
    checked = candidates_policy.screen_rows(cand_rows, loaded)
    bad = [
        (e.key, e.reason, e.hash_status)
        for e in checked
        if not e.valid or e.hash_status not in ("absent_with_source", "verified", "verified_with_source")
    ]
    if bad:
        raise ValueError(f"round-trip candidate screening failed: {bad[:5]}")
    return {
        "candidates": len(cand_rows),
        "unique_ids": len(loaded),
        "candidate_texts_indexed": sum(len(e.texts) for e in checked),
        "screen_hash_status": dict(sorted(Counter(e.hash_status for e in checked).items())),
        "schemas": dict(sorted(Counter(e.schema for e in checked).items())),
    }


def build_h3_sft_train_bundle(
    out_dir: Path,
    *,
    sft_dir: Path = SFT_DATASET_DIR,
    groups_path: Path = GROUPS_FILE,
    pin: bool = True,
) -> dict[str, Any]:
    """Export all 4,612 H3-QAT-4 / conv_w4_23 shortest_natural_sft train rows + unwrapped math source texts."""
    train_arrow = sft_dir / "train" / "data-00000-of-00001.arrow"
    train_sha = sha256_file(train_arrow)
    groups_sha = sha256_file(groups_path)
    if pin:
        if train_sha != FROZEN_INPUT_PINS["sft_train_arrow"]:
            raise ValueError(f"sft_train_arrow SHA mismatch: {train_sha}")
        if groups_sha != FROZEN_INPUT_PINS["groups"]:
            raise ValueError(f"groups.jsonl SHA mismatch: {groups_sha}")

    ds = datasets.load_from_disk(str(sft_dir))["train"]
    math_gids = {curated._g0_math_group_id(str(r["id"])) for r in ds if r["category"] == "math"}
    raw_prompts = curated._load_group_prompts(groups_path, math_gids)
    missing = sorted(math_gids - set(raw_prompts))
    if missing:
        raise ValueError(f"{len(missing)} math group IDs missing from groups.jsonl: {missing[:5]}")

    cand_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    math_recovered = 0
    ws_variants = 0
    for row in ds:
        rid = str(row["id"])
        msgs = json.loads(row["messages"])
        tools = json.loads(row["tools"]) if row.get("tools") else None
        cand: dict[str, Any] = {
            "id": rid,
            "category": str(row["category"]),
            "source": str(row["source"]),
            "messages": msgs,
        }
        if tools is not None:
            cand["tools"] = tools
        cand_rows.append(cand)

        user_text = next(m["content"] for m in msgs if m["role"] == "user")
        texts = [user_text]
        if row["category"] == "math":
            gid = curated._g0_math_group_id(rid)
            raw_prompt = raw_prompts[gid]
            if raw_prompt.strip() + MATH_SUFFIX != user_text:
                raise ValueError(f"math row {rid} user text does not match groups.jsonl + suffix")
            math_recovered += 1
            if raw_prompt != raw_prompt.strip():
                ws_variants += 1
            texts = list(dict.fromkeys([user_text, raw_prompt, raw_prompt.strip()]))
        source_rows.append({
            "id": rid,
            "category": str(row["category"]),
            "source": str(row["source"]),
            "text_sha256": wave_g.sha256_text(user_text),
            "texts": texts,
        })

    rt = _verify_roundtrip(cand_rows, source_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_path = out_dir / "h3_sft_train_candidates.jsonl"
    src_path = out_dir / "h3_sft_train_source_texts.jsonl"
    wave_f.write_jsonl(cand_path, cand_rows)
    wave_f.write_jsonl(src_path, source_rows)
    return {
        "name": "h3_sft_train_4612",
        "inputs": {"sft_train_arrow_sha256": train_sha, "groups_sha256": groups_sha},
        "candidates_path": _display_path(cand_path),
        "candidates_sha256": sha256_file(cand_path),
        "source_texts_path": _display_path(src_path),
        "source_texts_sha256": sha256_file(src_path),
        "math_raw_prompts_recovered": math_recovered,
        "math_whitespace_variants": ws_variants,
        "by_category": dict(sorted(Counter(r["category"] for r in cand_rows).items())),
        **rt,
    }


def build_h3_aux_bundle(
    out_dir: Path,
    *,
    sft_dir: Path = SFT_DATASET_DIR,
    cal_path: Path = CAL_ROWS_FILE,
    mix_v4_path: Path = MIX_V4_FILE,
    pin: bool = True,
) -> dict[str, Any]:
    """Export Wave C calibration rows (172) + shortest_natural_sft held-out test rows (137) with unwrapped math."""
    test_arrow = sft_dir / "test" / "data-00000-of-00001.arrow"
    test_sha = sha256_file(test_arrow)
    cal_sha = sha256_file(cal_path)
    mix_sha = sha256_file(mix_v4_path)
    if pin:
        if test_sha != FROZEN_INPUT_PINS["sft_test_arrow"]:
            raise ValueError(f"sft_test_arrow SHA mismatch: {test_sha}")
        if cal_sha != FROZEN_INPUT_PINS["calibration_rows"]:
            raise ValueError(f"calibration_rows SHA mismatch: {cal_sha}")
        if mix_sha != FROZEN_INPUT_PINS["mix_v4"]:
            raise ValueError(f"mix_v4 SHA mismatch: {mix_sha}")

    cal_rows = wave_f.read_jsonl(cal_path)
    cal_ids = {str(r["id"]) for r in cal_rows}
    mix_by_id: dict[str, dict[str, Any]] = {}
    with mix_v4_path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                if rec["id"] in cal_ids:
                    mix_by_id[str(rec["id"])] = rec
    missing_cal = sorted(cal_ids - set(mix_by_id))
    if missing_cal:
        raise ValueError(f"{len(missing_cal)} calibration IDs missing from mix_75_25_v4: {missing_cal[:5]}")

    cand_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    math_unwrapped = 0

    def add_record(prefix: str, rid: str, cat: str, src: str, msgs: list[dict[str, Any]], tools: Any) -> None:
        nonlocal math_unwrapped
        uid = f"{prefix}::{rid}"
        cand: dict[str, Any] = {"id": uid, "category": cat, "source": src, "messages": msgs}
        if tools is not None:
            cand["tools"] = tools
        cand_rows.append(cand)
        user_text = next(m["content"] for m in msgs if m["role"] == "user")
        texts = [user_text]
        if cat == "math":
            raw = _strip_math_suffix(user_text)
            if raw is None:
                raise ValueError(f"aux math row {uid} missing expected boxed suffix")
            math_unwrapped += 1
            texts = list(dict.fromkeys([user_text, raw, raw.strip()]))
        source_rows.append({
            "id": uid,
            "category": cat,
            "source": src,
            "text_sha256": wave_g.sha256_text(user_text),
            "texts": texts,
        })

    for crow in cal_rows:
        m = mix_by_id[str(crow["id"])]
        add_record(
            "wave_c_cal",
            str(m["id"]),
            str(m["category"]),
            str(m["source"]),
            json.loads(m["messages"]),
            json.loads(m["tools"]) if m.get("tools") else None,
        )

    test_ds = datasets.load_from_disk(str(sft_dir))["test"]
    for row in test_ds:
        add_record(
            "sft_test",
            str(row["id"]),
            str(row["category"]),
            str(row["source"]),
            json.loads(row["messages"]),
            json.loads(row["tools"]) if row.get("tools") else None,
        )

    rt = _verify_roundtrip(cand_rows, source_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_path = out_dir / "h3_cal172_and_test137_candidates.jsonl"
    src_path = out_dir / "h3_cal172_and_test137_source_texts.jsonl"
    wave_f.write_jsonl(cand_path, cand_rows)
    wave_f.write_jsonl(src_path, source_rows)
    return {
        "name": "h3_cal172_and_test137",
        "inputs": {"sft_test_arrow_sha256": test_sha, "calibration_rows_sha256": cal_sha, "mix_v4_sha256": mix_sha},
        "candidates_path": _display_path(cand_path),
        "candidates_sha256": sha256_file(cand_path),
        "source_texts_path": _display_path(src_path),
        "source_texts_sha256": sha256_file(src_path),
        "math_unwrapped": math_unwrapped,
        "by_category": dict(sorted(Counter(r["category"] for r in cand_rows).items())),
        **rt,
    }


def build_g1_v4_source_texts(
    out_path: Path,
    *,
    g1_rows_path: Path = G1_V4_ROWS_FILE,
    g1_map_path: Path = G1_V4_MAP_FILE,
    components_dir: Path = G1_COMPONENTS_DIR,
    pin: bool = True,
) -> dict[str, Any]:
    """Reconstruct verified texts-schema source-texts JSONL for frozen G1 v4 (all 543 raw_text + 657 replay)."""
    rows_sha = sha256_file(g1_rows_path)
    map_sha = sha256_file(g1_map_path)
    if pin:
        if rows_sha != FROZEN_INPUT_PINS["g1_v4_rows"]:
            raise ValueError(f"g1_v4_rows SHA mismatch: {rows_sha}")
        if map_sha != FROZEN_INPUT_PINS["g1_v4_map"]:
            raise ValueError(f"g1_v4_map SHA mismatch: {map_sha}")

    g1_rows = wave_f.read_jsonl(g1_rows_path)
    id_map = {str(r["id"]): r for r in wave_f.read_jsonl(g1_map_path)}
    comp_by_id: dict[str, dict[str, Any]] = {}
    for fn in ("math.jsonl", "chemistry.jsonl", "physics.jsonl", "replay.jsonl"):
        p = components_dir / fn
        if p.is_file():
            for rec in wave_f.read_jsonl(p):
                comp_by_id[str(rec["id"])] = rec

    source_rows: list[dict[str, Any]] = []
    raw_recovered = 0
    for row in g1_rows:
        rid = str(row["id"])
        m = id_map[rid]
        user_text = next(msg["content"] for msg in row["messages"] if msg["role"] == "user")
        if wave_g.sha256_text(user_text) != m["question_sha256"]:
            raise ValueError(f"G1 v4 question_sha256 mismatch on {rid}")
        texts = [user_text]
        if m["kind"] == "new":
            cr = comp_by_id[rid]
            raw_text = str(cr["raw_text"])
            if wave_g.sha256_text(raw_text) != m["raw_text_sha256"]:
                raise ValueError(f"G1 v4 raw_text_sha256 mismatch on {rid}")
            raw_recovered += 1
            extra = [raw_text, raw_text.strip()]
            stripped_math = _strip_math_suffix(user_text)
            if stripped_math is not None:
                extra.extend([stripped_math, stripped_math.strip()])
            texts = list(dict.fromkeys([user_text, *extra]))
        source_rows.append({
            "id": rid,
            "category": str(row["category"]),
            "source": str(row["source"]),
            "text_sha256": m["question_sha256"],
            "texts": texts,
        })

    rt = _verify_roundtrip(g1_rows, source_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wave_f.write_jsonl(out_path, source_rows)
    return {
        "name": "g1_v4_1200",
        "inputs": {"g1_v4_rows_sha256": rows_sha, "g1_v4_map_sha256": map_sha},
        "candidates_path": _display_path(g1_rows_path),
        "candidates_sha256": rows_sha,
        "source_texts_path": _display_path(out_path),
        "source_texts_sha256": sha256_file(out_path),
        "new_raw_texts_recovered": raw_recovered,
        "by_category": dict(sorted(Counter(r["category"] for r in g1_rows).items())),
        **rt,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build verified historical contamination audit bundles ($0 CPU).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--g1-source-out", type=Path, default=REPO_ROOT / "artifacts" / "wave_g_curated" / "g1_source_texts_v4.jsonl")
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "logs" / "wave_g_curated" / "historical_audit_bundles_report.json")
    args = parser.parse_args(argv)

    summary = {
        "h3_sft_train_4612": build_h3_sft_train_bundle(args.out_dir, pin=True),
        "h3_cal172_and_test137": build_h3_aux_bundle(args.out_dir, pin=True),
        "g1_v4_1200": build_g1_v4_source_texts(args.g1_source_out, pin=True),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
