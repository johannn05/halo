"""Build the deduplicated ``dev_math`` and ``train_math`` splits and their manifests.

Candidates come from the DeepScaleR preview dataset. They are shuffled with a
fixed seed and filtered with ``data.dedup.deduplicate_against_sealed``
against the sealed benchmarks (MATH-500 and AIME 2024-2026) and against the
candidates already kept, until ``150 + 2500`` survivors are found. The first
150 survivors form ``dev_math`` and the next 2,500 form ``train_math``.

Raw problem text is read from and written to a local data directory that is
not tracked. The two tracked outputs are

* ``manifests/dedup_report.json``: removal counts by benchmark and match type,
* ``manifests/dataset_splits_sha256.json``: source revisions, file checksums,
  split sizes, the candidate row indices of each split and split checksums.

Download each source file at the pinned revision into ``<data-dir>/<name>/``
(see ``SOURCES``), then run

    python scripts/edgethink/build_dataset_splits.py --data-dir reference/datasets
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from data.dedup import (  # noqa: E402
    DEDUP_NGRAM_SIZE,
    DEV_MATH_SIZE,
    SEALED_PRIMARY,
    SEALED_SECONDARY,
    TRAIN_MATH_SIZE,
    deduplicate_against_sealed,
    write_dedup_report,
)

SPLIT_SEED = 20261128
SPLIT_FORMAT_VERSION = 1

# name -> (Hub dataset id, pinned revision, file inside the repository)
SOURCES = {
    "math500": (
        "HuggingFaceH4/MATH-500",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "test.jsonl",
    ),
    "aime_2024": (
        "HuggingFaceH4/aime_2024",
        "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
        "data/train-00000-of-00001.parquet",
    ),
    "aime_2025": (
        "MathArena/aime_2025",
        "c94da77eb22bbd6439e62a323bec18493a421302",
        "data/train-00000-of-00001.parquet",
    ),
    "aime_2026": (
        "MathArena/aime_2026",
        "d61f486805306e6e6b5913504c07763a99e1b112",
        "data/train-00000-of-00001.parquet",
    ),
    "deepscaler": (
        "agentica-org/DeepScaleR-Preview-Dataset",
        "b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29",
        "deepscaler.json",
    ),
}
SEALED_SOURCES = {SEALED_PRIMARY: ("math500",), SEALED_SECONDARY: ("aime_2024", "aime_2025", "aime_2026")}
EXPECTED_SEALED_SIZES = {SEALED_PRIMARY: 500, SEALED_SECONDARY: 90}
CANDIDATE_SOURCE = "deepscaler"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".parquet":
        import pandas as pd

        return pd.read_parquet(path).to_dict(orient="records")
    raise ValueError(f"unsupported source file: {path}")


def canonical_jsonl(records: list[dict[str, Any]]) -> bytes:
    """One JSON object per line, sorted keys, UTF-8, ``\\n`` line endings."""
    lines = [json.dumps(record, ensure_ascii=False, sort_keys=True) for record in records]
    return ("\n".join(lines) + "\n").encode("utf-8")


def prompt_set_sha256(prompts: list[str]) -> str:
    """Order-independent checksum of a set of prompts."""
    digests = sorted(sha256_bytes(prompt.encode("utf-8")) for prompt in prompts)
    return sha256_bytes("\n".join(digests).encode("ascii"))


def compact(report: dict[str, Any]) -> dict[str, Any]:
    """A dedup report without its per-candidate removal list."""
    return {key: value for key, value in report.items() if key != "removed"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "reference" / "datasets")
    parser.add_argument("--manifest-dir", type=Path, default=REPO_ROOT / "manifests")
    args = parser.parse_args()

    sources: dict[str, Any] = {}
    rows: dict[str, list[dict[str, Any]]] = {}
    for name, (repo_id, revision, filename) in SOURCES.items():
        path = args.data_dir / name / filename
        rows[name] = load_rows(path)
        sources[name] = {
            "repo_id": repo_id,
            "revision": revision,
            "filename": filename,
            "sha256": sha256_file(path),
            "num_rows": len(rows[name]),
        }

    sealed = {
        benchmark: [str(row["problem"]) for name in names for row in rows[name]]
        for benchmark, names in SEALED_SOURCES.items()
    }
    for benchmark, expected in EXPECTED_SEALED_SIZES.items():
        if len(sealed[benchmark]) != expected:
            raise SystemExit(f"{benchmark}: expected {expected} problems, found {len(sealed[benchmark])}")

    candidates = [
        {"source_index": index, "prompt": str(row["problem"]), "answer": str(row["answer"])}
        for index, row in enumerate(rows[CANDIDATE_SOURCE])
        if str(row["problem"]).strip() and str(row["answer"]).strip()
    ]
    num_empty = len(rows[CANDIDATE_SOURCE]) - len(candidates)
    random.Random(SPLIT_SEED).shuffle(candidates)

    target = DEV_MATH_SIZE + TRAIN_MATH_SIZE
    kept, selection = deduplicate_against_sealed(candidates, sealed, max_keep=target)
    if len(kept) != target:
        raise SystemExit(f"only {len(kept)} candidates survive deduplication; {target} are needed")
    for entry in selection["removed"]:
        entry["source_index"] = candidates[entry["index"]]["source_index"]
    splits = {"dev_math": kept[:DEV_MATH_SIZE], "train_math": kept[DEV_MATH_SIZE:]}

    # Independent re-checks of the frozen splits: each against the sealed
    # benchmarks, and train_math against dev_math as an extra sealed set.
    _, dev_check = deduplicate_against_sealed(splits["dev_math"], sealed)
    _, train_check = deduplicate_against_sealed(
        splits["train_math"], {**sealed, "dev_math": splits["dev_math"]}
    )
    if dev_check["num_removed"] or train_check["num_removed"]:
        raise SystemExit("frozen splits are not disjoint under the matching procedures")

    split_dir = args.data_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    split_manifest: dict[str, Any] = {}
    for name, records in splits.items():
        payload = canonical_jsonl(records)
        (split_dir / f"{name}.jsonl").write_bytes(payload)
        split_manifest[name] = {
            "num_prompts": len(records),
            "jsonl_sha256": sha256_bytes(payload),
            "jsonl_bytes": len(payload),
            "prompt_set_sha256": prompt_set_sha256([record["prompt"] for record in records]),
            "source_indices": [record["source_index"] for record in records],
        }

    report = {
        **selection,
        "candidate_pool": {
            "source": CANDIDATE_SOURCE,
            "num_rows": len(rows[CANDIDATE_SOURCE]),
            "num_dropped_empty": num_empty,
            "shuffle_seed": SPLIT_SEED,
            "target_survivors": target,
        },
        "sealed_sources": {benchmark: list(names) for benchmark, names in SEALED_SOURCES.items()},
        "split_checks": {
            "dev_math_vs_sealed": compact(dev_check),
            "train_math_vs_sealed_and_dev_math": compact(train_check),
        },
    }
    write_dedup_report(report, args.manifest_dir / "dedup_report.json")

    manifest = {
        "format_version": SPLIT_FORMAT_VERSION,
        "disclosure": selection["disclosure"],
        "shuffle_seed": SPLIT_SEED,
        "dedup_ngram_size": DEDUP_NGRAM_SIZE,
        "record_format": "JSON lines with keys answer, prompt, source_index; sorted keys, UTF-8, LF",
        "sources": sources,
        "candidate_source": CANDIDATE_SOURCE,
        "sealed_benchmarks": {
            benchmark: {
                "sources": list(names),
                "num_prompts": len(sealed[benchmark]),
                "prompt_set_sha256": prompt_set_sha256(sealed[benchmark]),
            }
            for benchmark, names in SEALED_SOURCES.items()
        },
        "splits": split_manifest,
        "dedup_hit_counts": {
            **{name: selection["benchmarks"][name] for name in sealed},
            "internal_duplicates": selection["internal_duplicates"],
            "num_candidates_considered": selection["num_candidates"]
            - selection["num_not_considered_after_max_keep"],
        },
        "dedup_report": "manifests/dedup_report.json",
    }
    path = args.manifest_dir / "dataset_splits_sha256.json"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(manifest, indent=2) + "\n")

    print(f"candidates: {len(candidates)} (dropped {num_empty} empty)")
    considered = manifest["dedup_hit_counts"]["num_candidates_considered"]
    print(f"considered: {considered}, removed: {selection['num_removed']}")
    for name in sealed:
        print(f"  {name}: {selection['benchmarks'][name]}")
    print(f"  internal: {selection['internal_duplicates']}")
    for name, entry in split_manifest.items():
        print(f"{name}: {entry['num_prompts']} prompts, sha256 {entry['jsonl_sha256']}")


if __name__ == "__main__":
    main()
