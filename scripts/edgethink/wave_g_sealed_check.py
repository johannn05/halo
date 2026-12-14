"""Isolated sealed-set check for Wave G candidates, run by the owner, never by an agent.

    python scripts/edgethink/wave_g_sealed_check.py --candidates artifacts/wave_g/pilot_180.jsonl \
        --source-texts artifacts/wave_g/sealed_candidates.jsonl --reference-dir <sealed folder> --out <file>

Candidate text comes from ``wave_g_candidates`` (pool items, ``texts`` rows and ``messages`` training rows). The
output holds a keep/exclude decision and a reason per candidate id, aggregate counts (invalid-input reasons apart
from overlap levels) and reference coverage counts per file format. It holds no reference text, id, file name,
n-gram, shingle or hash: only the candidates are indexed, in memory, and each reference text is scanned once and
discarded. Fail-closed: a reference file that cannot be parsed or yields no text stops the run.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave_f_pool as wave_f  # noqa: E402
import wave_g_candidates as candidates_policy  # noqa: E402
import wave_g_pool as wave_g  # noqa: E402

TEXT_KEYS = ("problem", "question", "prompt", "Question", "Problem", "input", "text")
FORMATS = {".jsonl": "jsonl", ".json": "json", ".parquet": "parquet", ".csv": "csv"}


def _texts_of(record: Any) -> list[str]:
    if isinstance(record, str):
        return [record] if record.strip() else []
    texts = [str(record[key]) for key in TEXT_KEYS if isinstance(record.get(key), str) and record[key].strip()]
    return texts + wave_g._row_texts({key: record[key] for key in ("messages",) if key in record})


def _records(path: Path, form: str) -> list[Any]:
    if form == "jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if form == "json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, list) else list(loaded.values()) if isinstance(loaded, dict) else [loaded]
    import pandas as pd  # noqa: PLC0415 - optional: only parquet and csv references need it

    frame = pd.read_parquet(path) if form == "parquet" else pd.read_csv(path)
    return frame.to_dict(orient="records")


class ReferenceTexts:
    """Every question-like text under a reference directory, yielded one at a time, with coverage counts that
    name only file formats. Iterating raises ``ValueError`` on a file that cannot be parsed or yields no text."""

    def __init__(self, reference_dir: Path) -> None:
        self.reference_dir = Path(reference_dir)
        self.files = sorted(path for path in self.reference_dir.rglob("*") if path.is_file()) if self.reference_dir.is_dir() else []
        self.coverage: dict[str, Any] = {
            "files_read": 0,
            "files_by_format": Counter(),
            "records_parsed_by_format": Counter(),
            "records_skipped_unparseable_by_format": Counter(),
            "records_without_text_by_format": Counter(),
            "texts_by_format": Counter(),
            "files_ignored_unsupported_format": sum(path.suffix not in FORMATS for path in self.files),
        }

    def __iter__(self) -> Iterator[str]:
        if not self.reference_dir.is_dir():
            raise ValueError("the reference directory does not exist; nothing was decided")
        readable = [path for path in self.files if path.suffix in FORMATS]
        if not readable:
            raise ValueError("the reference directory holds no .jsonl, .json, .parquet or .csv file")
        for path in readable:
            form = FORMATS[path.suffix]
            try:
                records = _records(path, form)
            except Exception as error:  # noqa: BLE001 - fail closed, without echoing content or the file name
                raise ValueError(f"a {form} reference file could not be parsed ({type(error).__name__}); nothing was decided") from None
            self.coverage["files_read"] += 1
            self.coverage["files_by_format"][form] += 1
            yielded = 0
            for record in records:
                if not isinstance(record, (str, Mapping)):
                    self.coverage["records_skipped_unparseable_by_format"][form] += 1
                    continue
                self.coverage["records_parsed_by_format"][form] += 1
                texts = _texts_of(record)
                if not texts:
                    self.coverage["records_without_text_by_format"][form] += 1
                for text in texts:
                    yielded += 1
                    self.coverage["texts_by_format"][form] += 1
                    yield text
            if yielded == 0:
                raise ValueError(f"a {form} reference file yielded no question text; nothing was decided")

    def report(self) -> dict[str, Any]:
        return {key: dict(sorted(value.items())) if isinstance(value, Counter) else value for key, value in self.coverage.items()}


def check(
    rows: Sequence[Any],
    references: Iterable[str],
    config: Mapping[str, Any],
    source: Optional[Mapping[str, list[str]]] = None,
) -> dict[str, Any]:
    """Decisions and reasons per candidate id and aggregate counts; see the module docstring for what is never
    returned. Raises ``ValueError`` when the references yield no text."""
    near, structural = config["near_duplicate"], config["structural"]
    screened = candidates_policy.screen_rows(rows, source)
    index = wave_f.GramIndex(int(near["shingle_words"]))
    shapes: dict[tuple[str, ...], set[int]] = {}
    for owner, entry in enumerate(screened):
        if not entry.valid:
            continue
        index.add(owner, list(entry.texts))
        for text in entry.texts:
            key = wave_g.skeleton(text)
            if len(key) >= structural["min_tokens"] and sum(t[0].isdigit() for t in key) >= structural["min_numbers"]:
                shapes.setdefault(key, set()).add(owner)
    rank = {level: position for position, level in enumerate(wave_g.LEVELS)}
    best: list[Optional[str]] = [None] * len(screened)
    scanned = 0
    options = {key: near[key] for key in ("min_jaccard", "min_containment", "min_shingles_for_containment")}
    for reference in references:
        scanned += 1
        found = dict(index.match(reference, **options))
        for owner in shapes.get(wave_g.skeleton(reference), ()):
            found.setdefault(owner, "structural")
        for owner, level in found.items():
            if best[owner] is None or rank[level] < rank[best[owner]]:
                best[owner] = level
        del reference
    if scanned == 0:
        raise ValueError("the reference directory yielded no question text; nothing was decided")
    # Rows sharing an id all carry ``duplicate_id``, so one reason per key is well defined.
    reasons = {entry.key: f"overlap:{level}" if level is not None else entry.reason for entry, level in zip(screened, best)}
    decisions = {key: "keep" if reason == candidates_policy.KEEP_REASON else "exclude" for key, reason in reasons.items()}
    invalid = Counter(entry.reason for entry in screened if not entry.valid)
    overlap = Counter(level for level in best if level is not None)
    return {
        "decisions": decisions,
        "reasons": reasons,
        "aggregate": {
            "candidates": len(screened), "decided_ids": len(decisions),
            "kept": sum(d == "keep" for d in decisions.values()), "excluded": sum(d == "exclude" for d in decisions.values()),
            "excluded_without_text": sum(invalid[r] for r in candidates_policy.TEXT_REASONS),
            "excluded_hash": sum(invalid[r] for r in candidates_policy.HASH_REASONS),
            "excluded_id": sum(invalid[r] for r in candidates_policy.ID_REASONS),
            "excluded_overlap": sum(overlap.values()),
            "invalid_by_reason": {reason: invalid.get(reason, 0) for reason in candidates_policy.INVALID_REASONS},
            "overlap_by_level": {level: overlap.get(level, 0) for level in wave_g.LEVELS},
            "schemas": dict(sorted(Counter(entry.schema for entry in screened).items())),
            "text_hash": dict(sorted(Counter(entry.hash_status for entry in screened).items())),
            "candidate_texts_indexed": sum(len(entry.texts) for entry in screened if entry.valid),
            "reference_texts_scanned": scanned,
            "reference_coverage": references.report() if isinstance(references, ReferenceTexts) else None,
        },
        "procedure": "candidate text by wave_g_candidates.extract_texts; exact, normalized, 13-gram (data.dedup), "
        "word-shingle near duplicate and number skeleton, as wave_g_pool.decontaminate; only the candidates are indexed",
    }  # fmt: skip


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--source-texts",
        help="texts-schema JSONL (id + texts, optional text_sha256) to verify hashes and merge raw candidate texts",
    )
    args = parser.parse_args(argv)
    try:
        rows = wave_f.read_jsonl(Path(args.candidates))
        source = candidates_policy.load_source_texts(wave_f.read_jsonl(Path(args.source_texts))) if args.source_texts else None
        result = check(rows, ReferenceTexts(Path(args.reference_dir)), wave_g.load_config(), source)
    except json.JSONDecodeError as error:
        print(f"stopped: a candidate or source-texts line is not JSON (line {error.lineno}); nothing was decided")
        return 2
    except ValueError as error:
        print(f"stopped: {error}")
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(result, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(json.dumps(result["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
