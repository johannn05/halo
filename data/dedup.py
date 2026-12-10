"""Deduplication of training and dev prompts against sealed benchmarks.

Implements the dataset hygiene step of ``docs/preregistration.md`` section
6.2. A candidate prompt is removed when it matches a sealed benchmark prompt
by any of three procedures, tried in this order:

1. exact raw string equality,
2. equality after text normalization,
3. sharing at least ``min_ngram_overlap`` normalized word 13-grams.

The same procedures remove duplicates within the candidate pool. The result
is a pool *deduplicated under specified matching procedures*; it is not a
guarantee that no paraphrased or translated copy of a sealed problem remains.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

DEDUP_NGRAM_SIZE = 13
TRAIN_MATH_SIZE = 2500
DEV_MATH_SIZE = 150
SEALED_PRIMARY = "MATH-500"
SEALED_SECONDARY = "AIME-2024-2026"
DEDUP_DISCLOSURE = "deduplicated under specified matching procedures"

_LEFT_RIGHT = re.compile(r"\\(?:left|right)(?![A-Za-z])")
_MATH_DELIMITERS = re.compile(r"\$|\\[()\[\]]")
_OUTER_PUNCTUATION = " \t\n.,;:!?\"'"


def normalize_prompt_text(text: str) -> str:
    """Normalize a prompt for matching.

    Lowercases, removes math delimiters (``$``, ``\\(``, ``\\)``, ``\\[``,
    ``\\]``) and ``\\left`` / ``\\right``, collapses runs of whitespace to
    one space and strips leading and trailing sentence punctuation.
    """
    text = text.lower()
    text = _MATH_DELIMITERS.sub("", text)
    text = _LEFT_RIGHT.sub("", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(_OUTER_PUNCTUATION)


def word_ngrams(text: str, n: int = DEDUP_NGRAM_SIZE) -> set[tuple[str, ...]]:
    """Set of word ``n``-grams of the normalized text.

    A text with fewer than ``n`` words yields a single shorter gram holding
    all of its words (and an empty text yields the empty set), so short
    prompts can only match prompts with the same normalized words.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    words = normalize_prompt_text(text).split()
    if not words:
        return set()
    if len(words) < n:
        return {tuple(words)}
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _text_of(record: Any, text_key: str) -> str:
    return record if isinstance(record, str) else record[text_key]


class _Index:
    """Exact, normalized and n-gram lookup for one collection of prompts."""

    def __init__(self, ngram_size: int) -> None:
        self.ngram_size = ngram_size
        self.raw: set[str] = set()
        self.normalized: set[str] = set()
        self.ngrams: set[tuple[str, ...]] = set()
        self.size = 0

    def add(self, text: str) -> None:
        self.raw.add(text)
        self.normalized.add(normalize_prompt_text(text))
        self.ngrams |= word_ngrams(text, self.ngram_size)
        self.size += 1


def deduplicate_against_sealed(
    candidates: Sequence[Any],
    sealed_benchmarks: Mapping[str, Sequence[Any]],
    *,
    ngram_size: int = DEDUP_NGRAM_SIZE,
    min_ngram_overlap: int = 1,
    max_keep: Optional[int] = None,
    text_key: str = "prompt",
) -> tuple[list[Any], dict[str, Any]]:
    """Remove candidates that match a sealed benchmark or an earlier candidate.

    ``candidates`` and each benchmark are sequences of prompt strings or of
    records holding the prompt under ``text_key``. ``sealed_benchmarks`` maps
    a name to its prompts; any collection that must stay disjoint from the
    result can be listed, so pass the selected ``dev_math`` prompts as an
    extra entry when filtering ``train_math``.

    Candidates are processed in order. Each is checked against all
    benchmarks for an exact match, then a normalized match, then an n-gram
    match, and is attributed to the first benchmark (in mapping order) that
    hits at the strongest level. Survivors are then checked the same way
    against the candidates already kept. ``max_keep`` stops after that many
    survivors.

    Returns ``(kept_records, report)``. The report is JSON-serializable and
    lists, per benchmark and for internal duplicates, the number of removals
    by match type, plus every removed candidate's index and reason.
    """
    if ngram_size < 1 or min_ngram_overlap < 1:
        raise ValueError("ngram_size and min_ngram_overlap must be at least 1")
    fuzzy_key = f"fuzzy_{ngram_size}gram"
    levels = ("exact", "normalized", fuzzy_key)

    indexes: dict[str, _Index] = {}
    for name, prompts in sealed_benchmarks.items():
        index = _Index(ngram_size)
        for record in prompts:
            index.add(_text_of(record, text_key))
        indexes[name] = index
    internal = _Index(ngram_size)

    def match(text: str, grams: set, index: _Index) -> Optional[str]:
        if text in index.raw:
            return "exact"
        if normalize_prompt_text(text) in index.normalized:
            return "normalized"
        if len(grams & index.ngrams) >= min_ngram_overlap:
            return fuzzy_key
        return None

    counts = {name: dict.fromkeys(levels, 0) for name in indexes}
    internal_counts = dict.fromkeys(levels, 0)
    kept: list[Any] = []
    removed: list[dict[str, Any]] = []
    num_not_considered = 0

    for position, record in enumerate(candidates):
        if max_keep is not None and len(kept) >= max_keep:
            num_not_considered = len(candidates) - position
            break
        text = _text_of(record, text_key)
        grams = word_ngrams(text, ngram_size)

        hits = {name: match(text, grams, index) for name, index in indexes.items()}
        best = next((level for level in levels if level in hits.values()), None)
        if best is not None:
            source = next(name for name, level in hits.items() if level == best)
            counts[source][best] += 1
            removed.append({"index": position, "matched": source, "match_type": best})
            continue

        duplicate = match(text, grams, internal)
        if duplicate is not None:
            internal_counts[duplicate] += 1
            removed.append({"index": position, "matched": "internal", "match_type": duplicate})
            continue

        internal.add(text)
        kept.append(record)

    report = {
        "disclosure": DEDUP_DISCLOSURE,
        "procedure": {
            "order": list(levels),
            "ngram_size": ngram_size,
            "min_ngram_overlap": min_ngram_overlap,
            "normalization": "lowercase; drop $ \\( \\) \\[ \\] \\left \\right; collapse whitespace; strip outer punctuation",
            "max_keep": max_keep,
        },
        "num_candidates": len(candidates),
        "num_kept": len(kept),
        "num_removed": len(removed),
        "num_not_considered_after_max_keep": num_not_considered,
        "benchmarks": {
            name: {"num_prompts": indexes[name].size, **counts[name], "total": sum(counts[name].values())}
            for name in indexes
        },
        "internal_duplicates": {**internal_counts, "total": sum(internal_counts.values())},
        "removed": removed,
    }
    return kept, report


def write_dedup_report(report: Mapping[str, Any], path: Union[str, Path]) -> Path:
    """Write a deduplication report as indented JSON (``manifests/dedup_report.json``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path
