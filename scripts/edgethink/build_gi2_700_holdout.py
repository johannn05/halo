"""Deterministic builder for S2 GI-2 MMLU-Pro 700 Holdout (50/discipline x 14 disciplines = 700).

Uses pinned `TIGER-Lab/MMLU-Pro@b189ec765aa7ed75c8acfea42df31fdae71f97be` (`parquet_sha256: 0e24a191...`),
excludes all known Frozen-710, SFT training, and accessible non-sealed project corpora via exact,
normalized, 13-gram fuzzy, and structural screening, and programmatically separates blind inference
and owner-gold directories strictly outside git WITHOUT printing or exposing any selected answers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import edgethink_eval_suite as eval_suite  # noqa: E402
import gi2_mmlu_pro_runner as gi2  # noqa: E402
from evaluation.general_retention import MMLU_PRO_OPTION_LETTERS  # noqa: E402
from evaluation.prompting import mmlu_messages  # noqa: E402

PINNED_REPO = "TIGER-Lab/MMLU-Pro"
PINNED_REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
EXPECTED_PARQUET_SHA256 = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
DEFAULT_PARQUET = REPO_ROOT / "artifacts" / "retention_sources" / "MMLU-Pro" / "data" / "test-00000-of-00001.parquet"
DEFAULT_FROZEN_MMLU = REPO_ROOT / "artifacts" / "retention_suites" / "mmlu_pro_non_math.jsonl"
PREREGISTERED_SEED = 20261210280  # Deterministic salted shuffle nesting 280 subset inside 700 holdout
PER_DISCIPLINE = 50


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _word_13grams(norm: str) -> set[str]:
    toks = norm.split()
    if len(toks) < 13:
        return set()
    return {" ".join(toks[i : i + 13]) for i in range(len(toks) - 12)}


def _struct_skeleton(text: str) -> str:
    # Structural fingerprint: lowercase alphanum with numbers collapsed to <N>, ignoring short boilerplate
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "<N>", text.lower())
    s = re.sub(r"[^a-z0-9<>\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _assert_outside_repo(path: Path) -> Path:
    resolved = path.resolve()
    repo_res = REPO_ROOT.resolve()
    if resolved == repo_res or repo_res in resolved.parents:
        raise ValueError(f"REFUSED: output directory must stay outside git repo: {resolved}")
    return resolved


def _load_exclusion_corpora(frozen_mmlu_path: Path) -> tuple[set[int], set[str], set[str], set[str], set[str], int]:
    """Load Frozen-710 MMLU-Pro question_ids + all accessible non-sealed project train/dev corpora."""
    frozen_qids: set[int] = set()
    raw_texts: list[str] = []

    if frozen_mmlu_path.is_file():
        for ln in frozen_mmlu_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                if row.get("source_key") is not None:
                    frozen_qids.add(int(row["source_key"]))
                if row.get("question"):
                    raw_texts.append(str(row["question"]))

    # Also scan all other Frozen 710 suites + local non-sealed corpora (SFT train, cal72, val160, etc.)
    for extra in (
        REPO_ROOT / "artifacts" / "retention_suites" / "ifeval.jsonl",
        REPO_ROOT / "artifacts" / "retention_suites" / "bfcl_tool_use.jsonl",
        REPO_ROOT / "artifacts" / "retention_suites" / "dev_math.jsonl",
    ):
        if extra.is_file():
            for ln in extra.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    row = json.loads(ln)
                    for k in ("prompt", "problem", "question"):
                        if isinstance(row.get(k), str) and row[k].strip():
                            raw_texts.append(row[k])

    non_sealed = eval_suite.load_local_non_sealed_corpora()
    if isinstance(non_sealed, dict):
        for lst in non_sealed.values():
            for txt in lst:
                if isinstance(txt, str) and txt.strip():
                    raw_texts.append(txt)
    for extra_train in (
        REPO_ROOT / "artifacts" / "historical_audit" / "h3_sft_train_source_texts.jsonl",
        REPO_ROOT / "artifacts" / "edgethink_eval" / "cal72_dev.jsonl",
    ):
        if extra_train.is_file():
            for ln in extra_train.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    row = json.loads(ln)
                    if isinstance(row.get("texts"), list):
                        for t_item in row["texts"]:
                            if isinstance(t_item, str) and t_item.strip():
                                raw_texts.append(t_item)
                    for k in ("text", "prompt", "problem", "question"):
                        if isinstance(row.get(k), str) and row[k].strip():
                            raw_texts.append(row[k])

    exact_set: set[str] = set()
    norm_set: set[str] = set()
    gram13_set: set[str] = set()
    struct_set: set[str] = set()
    for t in raw_texts:
        exact_set.add(t.strip())
        n = _norm_text(t)
        if n:
            norm_set.add(n)
            gram13_set |= _word_13grams(n)
        sk = _struct_skeleton(t)
        if len(sk) >= 40:
            struct_set.add(sk)

    return frozen_qids, exact_set, norm_set, gram13_set, struct_set, len(raw_texts)


def build_gi2_700(
    *,
    parquet_path: Path = DEFAULT_PARQUET,
    frozen_mmlu_path: Path = DEFAULT_FROZEN_MMLU,
    blind_dir: Path,
    owner_dir: Path,
    per_discipline: int = PER_DISCIPLINE,
    seed: int = PREREGISTERED_SEED,
) -> dict[str, Any]:
    b_dir = _assert_outside_repo(blind_dir)
    o_dir = _assert_outside_repo(owner_dir)
    if b_dir == o_dir or b_dir in o_dir.parents or o_dir in b_dir.parents:
        raise ValueError("blind_dir and owner_dir must be strictly distinct sibling directories")

    pq_bytes = parquet_path.read_bytes()
    pq_sha = hashlib.sha256(pq_bytes).hexdigest()
    if pq_sha != EXPECTED_PARQUET_SHA256:
        raise ValueError(f"MMLU-Pro parquet SHA mismatch: {pq_sha} != {EXPECTED_PARQUET_SHA256}")

    rows = pq.read_table(parquet_path).to_pylist()
    frozen_qids, exact_set, norm_set, gram13_set, struct_set, n_scanned = _load_exclusion_corpora(frozen_mmlu_path)

    counts = Counter()
    eligible_by_cat: dict[str, list[dict[str, Any]]] = {}

    for row in rows:
        cat = str(row.get("category") or "").strip().casefold()
        opts = list(row.get("options") or [])
        ans = str(row.get("answer") or "").strip().upper()
        qid = int(row["question_id"])
        qtxt = str(row.get("question") or "").strip()

        if not cat or not (2 <= len(opts) <= 10) or ans not in MMLU_PRO_OPTION_LETTERS[: len(opts)]:
            counts["dropped_malformed_or_na_gold"] += 1
            continue
        if qid in frozen_qids:
            counts["dropped_frozen710_qid"] += 1
            continue
        if qtxt in exact_set:
            counts["dropped_exact_overlap"] += 1
            continue
        ntxt = _norm_text(qtxt)
        if ntxt in norm_set:
            counts["dropped_normalized_overlap"] += 1
            continue
        if _word_13grams(ntxt) & gram13_set:
            counts["dropped_13gram_fuzzy_overlap"] += 1
            continue
        sk = _struct_skeleton(qtxt)
        if len(sk) >= 40 and sk in struct_set:
            counts["dropped_structural_overlap"] += 1
            continue

        eligible_by_cat.setdefault(cat, []).append(row)

    cats = sorted(eligible_by_cat.keys())
    if len(cats) != 14:
        raise RuntimeError(f"Expected 14 MMLU-Pro disciplines, found {len(cats)}: {cats}")

    blind_items: list[dict[str, Any]] = []
    owner_items: list[dict[str, Any]] = []
    per_cat_selected: dict[str, int] = {}
    natural_test_counts = Counter(str(r.get("category") or "").strip().casefold() for r in rows)

    for cat in cats:
        pool = sorted(eligible_by_cat[cat], key=lambda r: int(r["question_id"]))
        if len(pool) < per_discipline:
            raise RuntimeError(f"Discipline {cat!r} has only {len(pool)} eligible rows < {per_discipline}")
        rng = random.Random(f"{seed}:gi2_mmlu_pro:{cat}")
        idxs = list(range(len(pool)))
        rng.shuffle(idxs)
        chosen = [pool[i] for i in idxs[:per_discipline]]
        per_cat_selected[cat] = len(chosen)

        for rank, r in enumerate(chosen):
            item_id = f"gi2-mmlu-{cat.replace(' ', '_')}-{rank:02d}"
            opts = list(r["options"])
            msgs = mmlu_messages({"id": item_id, "question": str(r["question"]), "options": opts})
            prompt_text = str(msgs[-1]["content"])
            blind_rec = {
                "id": item_id,
                "split": "gi2_mmlu_pro_700_holdout",
                "domain": "mmlu_pro",
                "category": cat,
                "n_options": len(opts),
                "thinking": True,
                "prompt": prompt_text,
                "messages": msgs,
            }
            gi2.assert_gi2_item_blind(blind_rec)
            blind_items.append(blind_rec)
            owner_items.append(
                {
                    "id": item_id,
                    "source_question_id": int(r["question_id"]),
                    "category": cat,
                    "n_options": len(opts),
                    "answer": str(r["answer"]).strip().upper(),
                }
            )

    b_dir.mkdir(parents=True, exist_ok=True)
    o_dir.mkdir(parents=True, exist_ok=True)
    blind_file = b_dir / "gi2_mmlu_pro_700_inference_blind.jsonl"
    owner_file = o_dir / "gi2_mmlu_pro_700_owner_gold.jsonl"
    blind_payload = ("\n".join(json.dumps(x, ensure_ascii=False) for x in blind_items) + "\n").encode("utf-8")
    owner_payload = ("\n".join(json.dumps(x, ensure_ascii=False) for x in owner_items) + "\n").encode("utf-8")
    blind_file.write_bytes(blind_payload)
    owner_file.write_bytes(owner_payload)

    blind_sha = hashlib.sha256(blind_payload).hexdigest()
    owner_sha = hashlib.sha256(owner_payload).hexdigest()

    blind_manifest = {
        "schema": "edgethink.gi2_mmlu_pro_700_manifest.v1",
        "dataset_repo": PINNED_REPO,
        "dataset_revision": PINNED_REVISION,
        "parquet_sha256": pq_sha,
        "preregistered_seed": seed,
        "sampling_algorithm": "per-discipline sorted question_id -> salted random.Random(f'{seed}:gi2_mmlu_pro:{cat}').shuffle -> first 50",
        "n_items": len(blind_items),
        "n_disciplines": len(cats),
        "per_discipline_selected": per_cat_selected,
        "eligible_pool_per_discipline": {c: len(eligible_by_cat[c]) for c in cats},
        "natural_test_distribution_counts": dict(sorted(natural_test_counts.items())),
        "balanced_vs_natural_disclosure": (
            "The 700-item holdout uses balanced 50/discipline quotas (1/14 = 7.14% each), NOT the natural "
            "MMLU-Pro test distribution (where e.g. math/physics/law have larger shares); both balanced and "
            "natural-reweighted aggregates should be reported."
        ),
        "exclusions_applied": {
            "scanned_project_train_and_dev_texts": n_scanned,
            "frozen_mmlu240_qids_loaded": len(frozen_qids),
            **dict(sorted(counts.items())),
        },
        "upstream_pretraining_caveat": (
            "Zero detected overlap against local project training/development corpora does NOT claim "
            "universal zero contamination or absence of upstream google/gemma-4-E4B-it pretraining exposure."
        ),
        "isolation_disclosure": (
            "Programmatically separated into distinct outside-git directories (blind vs. owner). On this "
            "single-user Windows workstation this is procedural isolation (not OS-enforced ACL isolation); "
            "remote HF inference jobs strictly receive ONLY the blind JSONL verified by sha256sum -c."
        ),
        "strict_inference_blindness_verified": True,
        "inference_blind_file": blind_file.name,
        "inference_blind_sha256": blind_sha,
        "owner_gold_sha256_only_no_answers": owner_sha,
    }
    (b_dir / "gi2_700_blind_manifest.json").write_text(json.dumps(blind_manifest, indent=2) + "\n", encoding="utf-8")
    (o_dir / "gi2_700_owner_manifest.json").write_text(
        json.dumps({"owner_gold_file": owner_file.name, "owner_gold_sha256": owner_sha, "n_items": len(owner_items)}, indent=2) + "\n",
        encoding="utf-8",
    )
    return blind_manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind-dir", type=Path, default=REPO_ROOT.parent / "edgethink_gi2_700_blind")
    ap.add_argument("--owner-dir", type=Path, default=REPO_ROOT.parent / "edgethink_gi2_700_owner")
    ap.add_argument("--per-discipline", type=int, default=PER_DISCIPLINE)
    ap.add_argument("--seed", type=int, default=PREREGISTERED_SEED)
    args = ap.parse_args()
    manifest = build_gi2_700(
        blind_dir=args.blind_dir,
        owner_dir=args.owner_dir,
        per_discipline=args.per_discipline,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
