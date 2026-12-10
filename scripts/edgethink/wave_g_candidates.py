"""The question text the owner's sealed check matches for each candidate row, by one deterministic policy per
schema the Wave G pipeline writes, fail-closed: a row whose text is missing, malformed or does not match its
recorded hash gets an exclusion reason instead of texts. Answers, gold, options keys and metadata are never read
as text. See ``extract_texts`` for the policy and ``screen_rows`` for ids and hash verification.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave_g_pool as wave_g  # noqa: E402

KEEP_REASON = "clean"
TEXT_REASONS = ("missing_text", "empty_text", "non_string_text", "unsupported_structure")
HASH_REASONS = ("text_hash_mismatch", "text_hash_unverifiable", "source_texts_mismatch")
ID_REASONS = ("missing_id", "duplicate_id")
INVALID_REASONS = (*ID_REASONS, *TEXT_REASONS, *HASH_REASONS)


class InvalidText(Exception):
    """A row's text fields break the policy; ``reason`` is one of ``TEXT_REASONS``."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Screened:
    """One candidate row after screening: ``key`` is its id (``row:<n>`` when it has none), ``texts`` the texts to
    match (empty when excluded), ``reason`` ``"clean"`` or an ``INVALID_REASONS`` entry."""

    key: str
    schema: str
    texts: tuple[str, ...]
    reason: str
    hash_status: str

    @property
    def valid(self) -> bool:
        return self.reason == KEEP_REASON


def _string(value: Any) -> str:
    if not isinstance(value, str):
        raise InvalidText("non_string_text")
    if not value.strip():
        raise InvalidText("empty_text")
    return value


def _first_user_content(messages: Any) -> str:
    if not isinstance(messages, list) or not all(isinstance(turn, Mapping) for turn in messages):
        raise InvalidText("unsupported_structure")
    user = next((turn for turn in messages if turn.get("role") == "user"), None)
    if user is None:
        raise InvalidText("missing_text")
    content = user.get("content")
    if content is None:
        raise InvalidText("missing_text")
    if isinstance(content, (list, Mapping)):
        raise InvalidText("unsupported_structure")
    return _string(content)


def _item_texts(row: Mapping[str, Any]) -> list[str]:
    if row.get("answer_type") == "mcq":
        if row.get("question") is None:
            raise InvalidText("missing_text")
        stem, options = _string(row["question"]), row.get("options")
        if not isinstance(options, list) or not options:
            raise InvalidText("unsupported_structure")
        return [stem, stem + "\n" + "\n".join(_string(option) for option in options)]
    if row.get("problem") is None:
        raise InvalidText("missing_text")
    return [_string(row["problem"])]


def schema_of(row: Mapping[str, Any]) -> str:
    """``texts`` (the pool's ``sealed_candidates.jsonl``), ``messages`` (a training row) or ``item`` (a Wave G
    pool, pilot or validation item); a field holding ``None`` counts as absent."""
    if row.get("texts") is not None:
        return "texts"
    if row.get("messages") is not None:
        return "messages"
    return "item"


def extract_texts(row: Any) -> list[str]:
    """The texts matched for one row, raising ``InvalidText`` on a row the policy refuses.

    * ``texts``: a non-empty list of strings, each matched as given.
    * ``messages``: a list of ``{"role", "content"}`` turns; the first ``user`` turn's string content is the question
      (content given as a list of parts is refused).
    * ``item``: ``answer_type == "mcq"`` reads ``question`` (the stem) and ``options`` (a non-empty list of strings)
      and matches both the stem and the stem with its options one per line, unlettered, as
      ``wave_g_pool.candidate_texts`` does, since a benchmark copy would carry the options. Every other item reads
      ``problem``.

    A ``raw_text`` string, when present, is matched too. ``gold``, ``answer`` and every other field are never read.
    """
    if not isinstance(row, Mapping):
        raise InvalidText("unsupported_structure")
    schema = schema_of(row)
    if schema == "texts":
        if not isinstance(row["texts"], list):
            raise InvalidText("unsupported_structure")
        if not row["texts"]:
            raise InvalidText("missing_text")
        texts = [_string(text) for text in row["texts"]]
    elif schema == "messages":
        texts = [_first_user_content(row["messages"])]
    else:
        texts = _item_texts(row)
    if row.get("raw_text") is not None:
        texts.insert(0, _string(row["raw_text"]))
    return list(dict.fromkeys(texts))


def load_source_texts(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """``id -> texts`` from a ``texts``-schema file (e.g. ``sealed_candidates.jsonl`` or ``g0_source_texts_v4.jsonl``),
    whose texts verify ``text_sha256`` and supply unwrapped raw forms for matching. Raises ``ValueError`` on a
    malformed, repeated or hash-mismatched row."""
    found: dict[str, list[str]] = {}
    for position, row in enumerate(rows, start=1):
        identifier = row.get("id") if isinstance(row, Mapping) else None
        if not isinstance(identifier, str) or not identifier or identifier in found or schema_of(row) != "texts":
            raise ValueError(f"source-texts row {position} has no unique id or no texts list; nothing was decided")
        try:
            texts = extract_texts(row)
        except InvalidText as error:
            raise ValueError(f"source-texts row {position} is malformed ({error.reason}); nothing was decided") from None
        digest = row.get("text_sha256")
        if digest is not None:
            if not isinstance(digest, str) or not any(wave_g.sha256_text(text) == digest for text in texts):
                raise ValueError(
                    f"source-texts row {position} has a text_sha256 that does not match its texts; nothing was decided"
                )
        found[identifier] = texts
    return found


def _verify_hash(
    identifier: str, texts: list[str], recorded: Any, source: Optional[Mapping[str, list[str]]]
) -> tuple[list[str], str]:
    """``(texts, status)``: ``text_sha256`` is ``wave_g_pool.sha256_text`` of the raw source text, the UTF-8 bytes
    with no normalization, so a rendered ``problem`` that was cleaned or an mcq stem without its lettered options
    needs the raw text from ``source`` to verify. When ``source`` is supplied for a row without ``text_sha256``,
    its id must be present in ``source``, every candidate text must appear in ``source[id]``, and all supplied
    source texts are merged for matching. Raises ``InvalidText`` with a ``HASH_REASONS`` entry."""
    if recorded is None:
        if source is None:
            return texts, "absent"
        if identifier not in source:
            raise InvalidText("source_texts_mismatch")
        supplied = source[identifier]
        if not set(texts) <= set(supplied):
            raise InvalidText("source_texts_mismatch")
        return list(dict.fromkeys([*supplied, *texts])), "absent_with_source"
    if not isinstance(recorded, str):
        raise InvalidText("unsupported_structure")
    if source is not None and identifier in source:
        supplied = source[identifier]
        if not set(texts) <= set(supplied):
            raise InvalidText("source_texts_mismatch")
        merged = list(dict.fromkeys([*supplied, *texts]))
        if any(wave_g.sha256_text(text) == recorded for text in texts):
            return merged, "verified"
        if any(wave_g.sha256_text(text) == recorded for text in supplied):
            return merged, "verified_with_source"
        raise InvalidText("text_hash_mismatch")
    if any(wave_g.sha256_text(text) == recorded for text in texts):
        return texts, "verified"
    raise InvalidText("text_hash_unverifiable")


def screen_rows(rows: Sequence[Any], source: Optional[Mapping[str, list[str]]] = None) -> list[Screened]:
    """One ``Screened`` per input row, in order. Every row sharing an id is excluded as ``duplicate_id``; a row with
    a ``text_sha256`` must verify (see ``_verify_hash``), else it is excluded."""
    keys = [row.get("id") if isinstance(row, Mapping) else None for row in rows]
    seen: dict[str, int] = {}
    for key in keys:
        if isinstance(key, str) and key:
            seen[key] = seen.get(key, 0) + 1
    screened = []
    for position, (row, key) in enumerate(zip(rows, keys), start=1):
        schema = schema_of(row) if isinstance(row, Mapping) else "unsupported"
        if not isinstance(key, str) or not key:
            screened.append(Screened(f"row:{position}", schema, (), "missing_id", "unchecked"))
            continue
        if seen[key] > 1:
            screened.append(Screened(key, schema, (), "duplicate_id", "unchecked"))
            continue
        try:
            texts, status = _verify_hash(key, extract_texts(row), row.get("text_sha256"), source)
        except InvalidText as error:
            status = "failed" if error.reason in HASH_REASONS else "unchecked"
            screened.append(Screened(key, schema, (), error.reason, status))
            continue
        screened.append(Screened(key, schema, tuple(texts), KEEP_REASON, status))
    return screened
