"""General-capability retention harness: four categories, scored separately.

Every checkpoint of the pipeline (``BF16 -> W3 PTQ -> QAD -> OPD -> GRPO``) is
scored on four small local suites, and each category is compared with the
BF16 baseline on its own:

``ifeval``
    Verifiable instruction following, half of the items with thinking on and
    half with thinking off. Deterministic constraint checkers only.
``mmlu_pro_non_math``
    MMLU-Pro multiple choice without the ``math`` category. Strict ``A``-``J``
    extraction after the thought closer, exact match with the gold letter.
``dev_math``
    The project's ``dev_math`` split, graded with the same parser and grader
    as the reward (``parse_gemma4_thinking``, ``extract_boxed_answer``,
    ``answers_match``).
``bfcl_tool_use``
    Function calling in Gemma 4's native ``<|tool_call>call:name{...}<tool_call|>``
    format, with canonical argument equality and no-call (irrelevance) items.

This module scores completions that were already generated. It loads no model
and calls no server. A completion is the text decoded with
``skip_special_tokens=False`` (the format checks depend on the channel and
tool-call markers), optionally with its generated-token count.

:func:`evaluate_general_retention` reports ``arm / bf16`` per category and
flags every category below the retention floor. The pass decision is the
conjunction over categories; no mean enters it.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Mapping, Optional, Sequence, Union

from evaluation.parsing import (
    DEFAULT_TRAILING_SPECIAL_TOKENS,
    THOUGHT_END,
    THOUGHT_START,
    answers_match,
    extract_boxed_answer,
    parse_gemma4_thinking,
)
from evaluation.stats import compute_cost_per_correct

RETENTION_CATEGORIES = ("ifeval", "mmlu_pro_non_math", "dev_math", "bfcl_tool_use")
RETENTION_CHECKPOINT_ORDER = ("bf16", "w3_ptq", "qad", "opd", "grpo")
RETENTION_BASELINE = "bf16"
MIN_RELATIVE_RETENTION = 0.95

# Inclusive item-count ranges of the 10-minute suite.
RETENTION_SUITE_SIZES: dict[str, tuple[int, int]] = {
    "ifeval": (150, 200),
    "mmlu_pro_non_math": (200, 250),
    "dev_math": (150, 150),
    "bfcl_tool_use": (150, 200),
}
# The number each category is retained on.
RETENTION_PRIMARY_METRIC: dict[str, str] = {
    "ifeval": "ifeval_overall",
    "mmlu_pro_non_math": "accuracy",
    "dev_math": "accuracy",
    "bfcl_tool_use": "accuracy",
}
# Sub-scores whose retention is reported next to the category's, never instead of it.
RETENTION_SUB_METRICS: dict[str, tuple[str, ...]] = {
    "ifeval": ("ifeval_thinking_on", "ifeval_thinking_off"),
    "mmlu_pro_non_math": (),
    "dev_math": ("valid_format_rate",),
    "bfcl_tool_use": ("call_accuracy", "irrelevance_accuracy"),
}

MMLU_PRO_MATH_CATEGORIES = frozenset({"math", "mathematics"})
MMLU_PRO_OPTION_LETTERS = "ABCDEFGHIJ"

TOOL_CALL_START = "<|tool_call>"
TOOL_CALL_END = "<tool_call|>"
TOOL_STRING_DELIMITER = '<|"|>'

Completion = Union[str, Mapping[str, Any]]


# ---------------------------------------------------------------------------
# Completions and thinking mode
# ---------------------------------------------------------------------------


def _completion_text(completion: Completion) -> str:
    if isinstance(completion, str):
        return completion
    text = completion.get("text")
    if not isinstance(text, str):
        raise TypeError("a completion mapping needs a string 'text' entry")
    return text


def _completion_tokens(completion: Completion) -> Optional[int]:
    if isinstance(completion, str):
        return None
    tokens = completion.get("num_tokens")
    if tokens is None:
        return None
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError(f"num_tokens must be a non-negative integer, got {tokens!r}")
    return tokens


def _align(items: Sequence[Mapping[str, Any]], completions: Sequence[Completion], what: str) -> None:
    if isinstance(completions, (str, Mapping)):
        raise TypeError(f"{what}: completions must be a sequence aligned with items")
    if len(items) != len(completions):
        raise ValueError(f"{what}: {len(items)} items but {len(completions)} completions")
    if not items:
        raise ValueError(f"{what}: no items to score")
    ids = [item.get("id") for item in items]
    if any(item_id is None for item_id in ids):
        raise ValueError(f"{what}: every item needs an 'id'")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{what}: item ids are not unique")


def _strip_trailing_specials(text: str, trailing_special_tokens: Sequence[str]) -> str:
    text = text.strip()
    stripped = True
    while stripped:
        stripped = False
        for token in trailing_special_tokens:
            if token and text.endswith(token):
                text = text[: -len(token)].rstrip()
                stripped = True
    return text


@dataclass(frozen=True)
class ModeResponse:
    """The scoreable part of a completion under a thinking mode."""

    thinking: bool
    response: Optional[str]
    mode_compliant: bool


def split_thinking_response(
    raw_text: str,
    thinking: bool,
    trailing_special_tokens: Sequence[str] = DEFAULT_TRAILING_SPECIAL_TOKENS,
) -> ModeResponse:
    """Split a completion into the text to score and its thinking-mode compliance.

    Thinking on: compliant when :func:`~evaluation.parsing.parse_gemma4_thinking`
    says so (one opener, one closer after it, a non-empty answer). The response
    is the text after the thought closer; a non-compliant completion has no
    response and scores zero.

    Thinking off: compliant when the completion holds no thought-channel
    marker at all and is non-empty. If the model opened a thought channel
    anyway, the completion is non-compliant; the text after a single
    well-formed block is still returned so that accuracy and mode compliance
    are measured separately.
    """
    parsed = parse_gemma4_thinking(raw_text, trailing_special_tokens)
    if thinking:
        return ModeResponse(True, parsed.answer_text if parsed.compliant else None, parsed.compliant)
    if THOUGHT_START not in raw_text and THOUGHT_END not in raw_text:
        text = _strip_trailing_specials(raw_text, trailing_special_tokens)
        return ModeResponse(False, text or None, bool(text))
    return ModeResponse(False, parsed.answer_text if parsed.compliant else None, False)


def _rate(flags: Sequence[bool]) -> float:
    return sum(bool(flag) for flag in flags) / len(flags) if flags else math.nan


# ---------------------------------------------------------------------------
# 1. IFEval: deterministic verifiable constraints
# ---------------------------------------------------------------------------

_RELATIONS: dict[str, Callable[[int, int], bool]] = {
    "at_least": lambda value, n: value >= n,
    "at_most": lambda value, n: value <= n,
    "exactly": lambda value, n: value == n,
    "less_than": lambda value, n: value < n,
    "more_than": lambda value, n: value > n,
}
_WORD = re.compile(r"\w[\w'’-]*")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
_BULLET_LINE = re.compile(r"^[ \t]*[*+-][ \t]+\S", re.MULTILINE)
_CODE_FENCE = re.compile(r"^```[A-Za-z0-9_-]*[ \t]*\n(.*?)\n?```$", re.DOTALL)


def count_words(text: str) -> int:
    return len(_WORD.findall(text))


def split_sentences(text: str) -> list[str]:
    """Sentences end at ``.``, ``!`` or ``?`` followed by whitespace. Abbreviations are not special-cased."""
    return [part for part in _SENTENCE_BREAK.split(text.strip()) if re.search(r"\w", part)]


def split_paragraphs(text: str) -> list[str]:
    """Paragraphs are separated by at least one blank line."""
    return [part for part in _PARAGRAPH_BREAK.split(text.strip()) if part.strip()]


def _compare(value: int, spec: Mapping[str, Any]) -> bool:
    relation, n = spec.get("relation"), spec.get("n")
    if relation not in _RELATIONS:
        raise ValueError(f"relation must be one of {sorted(_RELATIONS)}, got {relation!r}")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")
    return _RELATIONS[relation](value, n)


def _keyword_count(text: str, keyword: str) -> int:
    if not isinstance(keyword, str) or not keyword.strip():
        raise ValueError(f"keyword must be a non-empty string, got {keyword!r}")
    pattern = r"(?<!\w)" + re.escape(keyword.strip()) + r"(?!\w)"
    return len(re.findall(pattern, text, flags=re.IGNORECASE))


def _keywords(spec: Mapping[str, Any]) -> list[str]:
    keywords = spec.get("keywords")
    if isinstance(keywords, str) or not keywords:
        raise ValueError("keywords must be a non-empty list of strings")
    return list(keywords)


def _check_keywords_include(text: str, spec: Mapping[str, Any]) -> bool:
    match = spec.get("match", "all")
    if match not in ("all", "any"):
        raise ValueError(f"match must be 'all' or 'any', got {match!r}")
    hits = [_keyword_count(text, keyword) > 0 for keyword in _keywords(spec)]
    return all(hits) if match == "all" else any(hits)


def _check_letter_case(text: str, spec: Mapping[str, Any]) -> bool:
    case = spec.get("case")
    if case not in ("lower", "upper"):
        raise ValueError(f"case must be 'lower' or 'upper', got {case!r}")
    if not any(char.isalpha() for char in text):
        return False
    return text == (text.lower() if case == "lower" else text.upper())


def _unfenced(text: str) -> str:
    match = _CODE_FENCE.match(text.strip())
    return match.group(1) if match else text.strip()


def _check_json_format(text: str, spec: Mapping[str, Any]) -> bool:
    try:
        value = json.loads(_unfenced(text))
    except (ValueError, RecursionError):
        return False
    return isinstance(value, (dict, list))


def _check_markdown_headings(text: str, spec: Mapping[str, Any]) -> bool:
    level = spec.get("level")
    if level is not None and (isinstance(level, bool) or not isinstance(level, int) or not 1 <= level <= 6):
        raise ValueError(f"level must be an integer from 1 to 6, got {level!r}")
    hashes = "#{1,6}" if level is None else "#{%d}" % level
    return _compare(len(re.findall(rf"^[ \t]{{0,3}}{hashes}[ \t]+\S", text, flags=re.MULTILINE)), spec)


def _edge_phrase(spec: Mapping[str, Any]) -> tuple[str, bool]:
    phrase = spec.get("text")
    if not isinstance(phrase, str) or not phrase.strip():
        raise ValueError("text must be a non-empty string")
    return phrase.strip(), bool(spec.get("case_sensitive", False))


def _check_starts_with(text: str, spec: Mapping[str, Any]) -> bool:
    phrase, sensitive = _edge_phrase(spec)
    body = text.strip()
    return body.startswith(phrase) if sensitive else body.casefold().startswith(phrase.casefold())


def _check_ends_with(text: str, spec: Mapping[str, Any]) -> bool:
    phrase, sensitive = _edge_phrase(spec)
    body = text.strip()
    return body.endswith(phrase) if sensitive else body.casefold().endswith(phrase.casefold())


def _check_wrapped_in_quotes(text: str, spec: Mapping[str, Any]) -> bool:
    body = text.strip()
    return len(body) >= 2 and body[0] == '"' and body[-1] == '"'


IFEVAL_CHECKERS: dict[str, Callable[[str, Mapping[str, Any]], bool]] = {
    "word_count": lambda text, spec: _compare(count_words(text), spec),
    "sentence_count": lambda text, spec: _compare(len(split_sentences(text)), spec),
    "paragraph_count": lambda text, spec: _compare(len(split_paragraphs(text)), spec),
    "keywords_include": _check_keywords_include,
    "keywords_exclude": lambda text, spec: not any(_keyword_count(text, k) for k in _keywords(spec)),
    "keyword_frequency": lambda text, spec: _compare(_keyword_count(text, spec.get("keyword")), spec),
    "letter_case": _check_letter_case,
    "capital_word_count": lambda text, spec: _compare(
        sum(1 for word in _WORD.findall(text) if any(c.isalpha() for c in word) and word == word.upper()), spec
    ),
    "json_format": _check_json_format,
    "markdown_heading_count": _check_markdown_headings,
    "bullet_count": lambda text, spec: _compare(len(_BULLET_LINE.findall(text)), spec),
    "starts_with": _check_starts_with,
    "ends_with": _check_ends_with,
    "no_commas": lambda text, spec: "," not in text,
    "wrapped_in_quotes": _check_wrapped_in_quotes,
}


def check_ifeval_instruction(response: Optional[str], instruction: Mapping[str, Any]) -> bool:
    """Whether ``response`` follows one instruction ``{"kind": ..., ...}``.

    An unknown ``kind`` or a malformed specification raises ``ValueError``;
    a missing response fails every instruction.
    """
    kind = instruction.get("kind")
    checker = IFEVAL_CHECKERS.get(kind) or OFFICIAL_IFEVAL_CHECKERS.get(kind)
    if checker is None:
        known = sorted({*IFEVAL_CHECKERS, *OFFICIAL_IFEVAL_CHECKERS})
        raise ValueError(f"unknown IFEval instruction kind {kind!r}; known: {known}")
    if response is None:
        checker("", instruction)  # still validates the specification
        return False
    return bool(checker(response, instruction))


def validate_ifeval_items(items: Sequence[Mapping[str, Any]], enforce_size: bool = True) -> dict[str, int]:
    """Check the thinking split (half on, half off, off by at most one item) and the suite size."""
    on = off = 0
    for item in items:
        thinking = item.get("thinking")
        if not isinstance(thinking, bool):
            raise ValueError(f"IFEval item {item.get('id')!r} needs a boolean 'thinking' flag")
        if not item.get("instructions"):
            raise ValueError(f"IFEval item {item.get('id')!r} has no instructions")
        on += thinking
        off += not thinking
    if abs(on - off) > 1:
        raise ValueError(f"IFEval items must be split 50/50 between thinking on and off, got {on} on / {off} off")
    if enforce_size:
        _check_size("ifeval", len(items))
    return {"thinking_on": on, "thinking_off": off}


def score_ifeval(
    items: Sequence[Mapping[str, Any]],
    completions: Sequence[Completion],
    *,
    enforce_size: bool = True,
    trailing_special_tokens: Sequence[str] = DEFAULT_TRAILING_SPECIAL_TOKENS,
) -> dict[str, Any]:
    """Score instruction following.

    Each item is ``{"id", "thinking": bool, "instructions": [{"kind": ...}, ...]}``.
    An item is correct when every one of its instructions is followed
    (prompt-level strict accuracy). ``ifeval_instruction_accuracy`` is the
    share of single instructions followed.
    """
    _align(items, completions, "ifeval")
    split = validate_ifeval_items(items, enforce_size=enforce_size)
    rows = []
    for item, completion in zip(items, completions):
        mode = split_thinking_response(_completion_text(completion), item["thinking"], trailing_special_tokens)
        followed = [check_ifeval_instruction(mode.response, spec) for spec in item["instructions"]]
        rows.append(
            {
                "id": item["id"],
                "thinking": item["thinking"],
                "correct": all(followed),
                "instructions_followed": followed,
                "mode_compliant": mode.mode_compliant,
            }
        )
    on = [row for row in rows if row["thinking"]]
    off = [row for row in rows if not row["thinking"]]
    all_instructions = [flag for row in rows for flag in row["instructions_followed"]]
    return {
        "category": "ifeval",
        "n": len(rows),
        "n_thinking_on": split["thinking_on"],
        "n_thinking_off": split["thinking_off"],
        "ifeval_overall": _rate([row["correct"] for row in rows]),
        "ifeval_thinking_on": _rate([row["correct"] for row in on]),
        "ifeval_thinking_off": _rate([row["correct"] for row in off]),
        "ifeval_instruction_accuracy": _rate(all_instructions),
        "thinking_mode_compliance": _rate([row["mode_compliant"] for row in rows]),
        "thinking_on_compliance": _rate([row["mode_compliant"] for row in on]),
        "thinking_off_compliance": _rate([row["mode_compliant"] for row in off]),
        "items": rows,
    }


# ---------------------------------------------------------------------------
# 1b. Official google/IFEval instruction ids
# ---------------------------------------------------------------------------
#
# The public ``google/IFEval`` rows name each instruction by an id (``keywords:existence``) and carry its
# arguments in a ``kwargs`` dictionary. ``map_official_ifeval_instruction`` turns one such pair into a checker
# specification of this module. Where an existing checker already implements the rule it is reused; the rules it
# has no checker for are added below, following the regular expressions of the reference implementation
# (``instruction_following_eval/instructions.py``).
#
# Deviations from the reference, all deterministic simplifications:
#
# * words and sentences are counted by ``count_words`` / ``split_sentences``, not by NLTK;
# * ``change_case:english_capital`` / ``english_lowercase`` check the casing only, with no language detection;
# * ``language:response_language`` needs a language detector and is not supported.


class UnsupportedIFEvalInstruction(ValueError):
    """An official instruction id this module has no deterministic checker for."""


def _check_letter_frequency(text: str, spec: Mapping[str, Any]) -> bool:
    letter = spec.get("letter")
    if not isinstance(letter, str) or len(letter) != 1:
        raise ValueError(f"letter must be a single character, got {letter!r}")
    return _compare(text.lower().count(letter.lower()), spec)


def _nonnegative(spec: Mapping[str, Any], key: str = "n") -> int:
    value = spec.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must be a non-negative integer, got {value!r}")
    return value


def _check_divider_paragraph_count(text: str, spec: Mapping[str, Any]) -> bool:
    """Paragraphs separated by the markdown divider ``***``; an empty first or last piece is not a paragraph."""
    wanted = _nonnegative(spec)
    pieces = re.split(r"\s?\*\*\*\s?", text)
    count = len(pieces)
    for index, piece in enumerate(pieces):
        if not piece.strip():
            if index in (0, len(pieces) - 1):
                count -= 1
            else:
                return False
    return count == wanted


def _check_nth_paragraph_first_word(text: str, spec: Mapping[str, Any]) -> bool:
    """``num_paragraphs`` paragraphs separated by blank lines, the ``nth`` of them starting with ``first_word``."""
    wanted, nth = _nonnegative(spec, "num_paragraphs"), _nonnegative(spec, "nth")
    first_word = spec.get("first_word")
    if not isinstance(first_word, str) or not first_word.strip() or nth < 1:
        raise ValueError("first_word must be a non-empty string and nth at least 1")
    paragraphs = re.split(r"\n\n", text)
    count = sum(1 for paragraph in paragraphs if paragraph.strip())
    if nth > len(paragraphs) or not paragraphs[nth - 1].strip():
        return False
    word = paragraphs[nth - 1].split()[0].strip().lstrip("'\"")
    letters = ""
    for char in word:
        if char in ".,?!'\"":
            break
        letters += char.lower()
    return count == wanted and letters == first_word.strip().lower()


def _check_postscript(text: str, spec: Mapping[str, Any]) -> bool:
    marker = spec.get("marker")
    if not isinstance(marker, str) or not marker.strip():
        raise ValueError("marker must be a non-empty string")
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + re.escape(marker.lower()) + r".*$"
    return bool(re.findall(pattern, text.lower(), flags=re.MULTILINE))


def _check_official_bullet_count(text: str, spec: Mapping[str, Any]) -> bool:
    """Exactly ``n`` markdown bullets: lines starting with ``*`` (not ``**``) or ``-``."""
    stars = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", text, flags=re.MULTILINE)
    return len(stars) + len(dashes) == _nonnegative(spec)


def _highlighted_sections(text: str) -> int:
    single = [match for match in re.findall(r"\*[^\n\*]*\*", text) if match.strip("*").strip()]
    double = [
        match
        for match in re.findall(r"\*\*[^\n\*]*\*\*", text)
        if match.removeprefix("**").removesuffix("**").strip()
    ]
    return len(single) + len(double)


def _check_title(text: str, spec: Mapping[str, Any]) -> bool:
    return any(title.lstrip("<").rstrip(">").strip() for title in re.findall(r"<<[^\n]+>>", text))


def _check_repeat_prompt(text: str, spec: Mapping[str, Any]) -> bool:
    prompt = spec.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    return text.strip().lower().startswith(prompt.strip().lower())


CONSTRAINED_RESPONSE_OPTIONS = ("My answer is yes.", "My answer is no.", "My answer is maybe.")


def _check_multiple_sections(text: str, spec: Mapping[str, Any]) -> bool:
    splitter = spec.get("splitter")
    if not isinstance(splitter, str) or not splitter.strip():
        raise ValueError("splitter must be a non-empty string")
    pieces = re.split(r"\s?" + re.escape(splitter.strip()) + r"\s?\d+\s?", text)
    return len(pieces) - 1 >= _nonnegative(spec)


def _check_two_responses(text: str, spec: Mapping[str, Any]) -> bool:
    """Two different responses separated by six asterisks."""
    pieces = text.split("******")
    kept = []
    for index, piece in enumerate(pieces):
        if not piece.strip():
            if index not in (0, len(pieces) - 1):
                return False
        else:
            kept.append(piece)
    return len(kept) == 2 and kept[0].strip() != kept[1].strip()


# Checker kinds that exist for the official ids only. Kept apart from IFEVAL_CHECKERS, whose fifteen kinds are the
# harness's own vocabulary; ``check_ifeval_instruction`` accepts both.
OFFICIAL_IFEVAL_CHECKERS: dict[str, Callable[[str, Mapping[str, Any]], bool]] = {
    "letter_frequency": _check_letter_frequency,
    "divider_paragraph_count": _check_divider_paragraph_count,
    "nth_paragraph_first_word": _check_nth_paragraph_first_word,
    "placeholder_count": lambda text, spec: _compare(len(re.findall(r"\[.*?\]", text)), spec),
    "postscript": _check_postscript,
    "official_bullet_count": _check_official_bullet_count,
    "highlighted_section_count": lambda text, spec: _compare(_highlighted_sections(text), spec),
    "title": _check_title,
    "repeat_prompt": _check_repeat_prompt,
    "constrained_response": lambda text, spec: any(option in text.strip() for option in CONSTRAINED_RESPONSE_OPTIONS),
    "multiple_sections": _check_multiple_sections,
    "two_responses": _check_two_responses,
}

_OFFICIAL_RELATIONS = {"less than": "less_than", "at least": "at_least"}


def _official_relation(value: Any) -> str:
    if value not in _OFFICIAL_RELATIONS:
        raise ValueError(f"relation must be one of {sorted(_OFFICIAL_RELATIONS)}, got {value!r}")
    return _OFFICIAL_RELATIONS[value]


# id -> (argument names the row must supply, builder of the checker specification)
_OFFICIAL_IFEVAL: dict[str, tuple[tuple[str, ...], Callable[[Mapping[str, Any]], dict[str, Any]]]] = {
    "keywords:existence": (("keywords",), lambda kw: {"kind": "keywords_include", "keywords": list(kw["keywords"])}),
    "keywords:frequency": (
        ("keyword", "frequency", "relation"),
        lambda kw: {
            "kind": "keyword_frequency",
            "keyword": kw["keyword"],
            "relation": _official_relation(kw["relation"]),
            "n": kw["frequency"],
        },
    ),
    "keywords:forbidden_words": (
        ("forbidden_words",),
        lambda kw: {"kind": "keywords_exclude", "keywords": list(kw["forbidden_words"])},
    ),
    "keywords:letter_frequency": (
        ("letter", "let_frequency", "let_relation"),
        lambda kw: {
            "kind": "letter_frequency",
            "letter": kw["letter"],
            "relation": _official_relation(kw["let_relation"]),
            "n": kw["let_frequency"],
        },
    ),
    "length_constraints:number_sentences": (
        ("num_sentences", "relation"),
        lambda kw: {
            "kind": "sentence_count",
            "relation": _official_relation(kw["relation"]),
            "n": kw["num_sentences"],
        },
    ),
    "length_constraints:number_paragraphs": (
        ("num_paragraphs",),
        lambda kw: {"kind": "divider_paragraph_count", "n": kw["num_paragraphs"]},
    ),
    "length_constraints:number_words": (
        ("num_words", "relation"),
        lambda kw: {"kind": "word_count", "relation": _official_relation(kw["relation"]), "n": kw["num_words"]},
    ),
    "length_constraints:nth_paragraph_first_word": (
        ("num_paragraphs", "nth_paragraph", "first_word"),
        lambda kw: {
            "kind": "nth_paragraph_first_word",
            "num_paragraphs": kw["num_paragraphs"],
            "nth": kw["nth_paragraph"],
            "first_word": kw["first_word"],
        },
    ),
    "detectable_content:number_placeholders": (
        ("num_placeholders",),
        lambda kw: {"kind": "placeholder_count", "relation": "at_least", "n": kw["num_placeholders"]},
    ),
    "detectable_content:postscript": (
        ("postscript_marker",),
        lambda kw: {"kind": "postscript", "marker": kw["postscript_marker"]},
    ),
    "detectable_format:number_bullet_lists": (
        ("num_bullets",),
        lambda kw: {"kind": "official_bullet_count", "n": kw["num_bullets"]},
    ),
    "detectable_format:constrained_response": ((), lambda kw: {"kind": "constrained_response"}),
    "detectable_format:number_highlighted_sections": (
        ("num_highlights",),
        lambda kw: {"kind": "highlighted_section_count", "relation": "at_least", "n": kw["num_highlights"]},
    ),
    "detectable_format:multiple_sections": (
        ("section_spliter", "num_sections"),
        lambda kw: {"kind": "multiple_sections", "splitter": kw["section_spliter"], "n": kw["num_sections"]},
    ),
    "detectable_format:json_format": ((), lambda kw: {"kind": "json_format"}),
    "detectable_format:title": ((), lambda kw: {"kind": "title"}),
    "combination:two_responses": ((), lambda kw: {"kind": "two_responses"}),
    "combination:repeat_prompt": (
        ("prompt_to_repeat",),
        lambda kw: {"kind": "repeat_prompt", "prompt": kw["prompt_to_repeat"]},
    ),
    "startend:end_checker": (("end_phrase",), lambda kw: {"kind": "ends_with", "text": kw["end_phrase"]}),
    "change_case:capital_word_frequency": (
        ("capital_frequency", "capital_relation"),
        lambda kw: {
            "kind": "capital_word_count",
            "relation": _official_relation(kw["capital_relation"]),
            "n": kw["capital_frequency"],
        },
    ),
    "change_case:english_capital": ((), lambda kw: {"kind": "letter_case", "case": "upper"}),
    "change_case:english_lowercase": ((), lambda kw: {"kind": "letter_case", "case": "lower"}),
    "punctuation:no_comma": ((), lambda kw: {"kind": "no_commas"}),
    "startend:quotation": ((), lambda kw: {"kind": "wrapped_in_quotes"}),
}
OFFICIAL_IFEVAL_INSTRUCTION_IDS = tuple(sorted(_OFFICIAL_IFEVAL))
UNSUPPORTED_OFFICIAL_IFEVAL_IDS = ("language:response_language",)


def map_official_ifeval_instruction(instruction_id: str, kwargs: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """The checker specification for one official ``google/IFEval`` instruction.

    ``kwargs`` is the row's dictionary for this instruction; entries that are ``None`` (the Hub export pads every
    row with all argument names) are ignored. The result is a ``{"kind": ...}`` specification for
    :func:`check_ifeval_instruction`, with the id kept under ``official_id``.

    Raises :class:`UnsupportedIFEvalInstruction` for an id that has no deterministic checker here, and
    ``ValueError`` when an argument the instruction needs is missing or malformed.
    """
    if instruction_id not in _OFFICIAL_IFEVAL:
        raise UnsupportedIFEvalInstruction(
            f"no deterministic checker for IFEval instruction {instruction_id!r}; "
            f"supported: {len(_OFFICIAL_IFEVAL)} ids, unsupported by design: {list(UNSUPPORTED_OFFICIAL_IFEVAL_IDS)}"
        )
    required, build = _OFFICIAL_IFEVAL[instruction_id]
    supplied = {key: value for key, value in (kwargs or {}).items() if value is not None}
    missing = [name for name in required if name not in supplied]
    if missing:
        raise ValueError(f"IFEval instruction {instruction_id!r} needs {missing}")
    spec = build(supplied)
    spec["official_id"] = instruction_id
    check_ifeval_instruction("", spec)  # a malformed argument fails here, at mapping time
    return spec


def map_official_ifeval_row(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Specifications for every instruction of a ``google/IFEval`` row (``instruction_id_list`` and ``kwargs``)."""
    ids, arguments = row.get("instruction_id_list"), row.get("kwargs")
    if not ids or arguments is None or len(ids) != len(arguments):
        raise ValueError("an IFEval row needs instruction_id_list and one kwargs entry per instruction")
    return [map_official_ifeval_instruction(instruction_id, kw) for instruction_id, kw in zip(ids, arguments)]


def official_ifeval_row_supported(row: Mapping[str, Any]) -> bool:
    try:
        map_official_ifeval_row(row)
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------
# 2. Non-math MMLU-Pro
# ---------------------------------------------------------------------------

_LETTER = r"\(?([A-J])\)?"
_ANSWER_IS = re.compile(rf"(?i:answer)\s+(?i:is)\s*:?\s*\**\s*{_LETTER}(?![A-Za-z0-9])")
_ANSWER_COLON = re.compile(rf"(?i:answer)\s*:\s*\**\s*{_LETTER}(?![A-Za-z0-9])")
_BOXED_LETTER = re.compile(rf"\\boxed\s*\{{\s*(?:\\text\s*\{{\s*)?{_LETTER}\s*\}}")
_BARE_LETTER = re.compile(rf"^\**\s*{_LETTER}\s*[.)]?\s*\**$")


def extract_option_letter(
    answer_text: Optional[str], num_options: int = len(MMLU_PRO_OPTION_LETTERS)
) -> Optional[str]:
    """Strict ``A``-``J`` extraction from the text after the thought closer.

    Accepted forms, uppercase letter only: the whole answer is one letter
    (``C``, ``(C)``, ``C.``), ``answer is C`` / ``answer is (C)``,
    ``Answer: C``, or ``\\boxed{C}``. When a form occurs several times the
    last occurrence counts. There is no fallback to "last capital letter in
    the text", and a letter beyond the item's option count is rejected.
    """
    if not 2 <= num_options <= len(MMLU_PRO_OPTION_LETTERS):
        raise ValueError(f"num_options must be between 2 and {len(MMLU_PRO_OPTION_LETTERS)}, got {num_options}")
    if not answer_text:
        return None
    text = answer_text.strip()
    letter: Optional[str] = None
    bare = _BARE_LETTER.match(text)
    if bare:
        letter = bare.group(1)
    else:
        for pattern in (_ANSWER_IS, _ANSWER_COLON, _BOXED_LETTER):
            matches = pattern.findall(text)
            if matches:
                letter = matches[-1]
                break
    if letter is None or MMLU_PRO_OPTION_LETTERS.index(letter) >= num_options:
        return None
    return letter


def assert_non_math_mmlu_pro(items: Sequence[Mapping[str, Any]]) -> None:
    """Raise if any item belongs to a math category or lacks a category."""
    offenders = []
    for item in items:
        category = item.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"MMLU-Pro item {item.get('id')!r} has no category; math exclusion cannot be verified")
        if category.strip().casefold() in MMLU_PRO_MATH_CATEGORIES:
            offenders.append(item.get("id"))
    if offenders:
        raise ValueError(
            f"{len(offenders)} MMLU-Pro item(s) are in a math category and must be excluded: {offenders[:5]}"
        )


def score_mmlu_pro(
    items: Sequence[Mapping[str, Any]],
    completions: Sequence[Completion],
    *,
    enforce_size: bool = True,
    trailing_special_tokens: Sequence[str] = DEFAULT_TRAILING_SPECIAL_TOKENS,
) -> dict[str, Any]:
    """Score non-math MMLU-Pro.

    Each item is ``{"id", "category", "options": [...], "answer": "C"}`` with
    an optional ``"thinking"`` flag (default on). Correct means the extracted
    letter equals the gold letter exactly.
    """
    _align(items, completions, "mmlu_pro_non_math")
    assert_non_math_mmlu_pro(items)
    if enforce_size:
        _check_size("mmlu_pro_non_math", len(items))
    rows = []
    for item, completion in zip(items, completions):
        options, gold = item.get("options"), item.get("answer")
        if isinstance(options, str) or not options or not 2 <= len(options) <= len(MMLU_PRO_OPTION_LETTERS):
            raise ValueError(f"MMLU-Pro item {item['id']!r} needs 2 to 10 options")
        if gold not in MMLU_PRO_OPTION_LETTERS[: len(options)]:
            raise ValueError(f"MMLU-Pro item {item['id']!r} has gold answer {gold!r} outside its options")
        mode = split_thinking_response(
            _completion_text(completion), bool(item.get("thinking", True)), trailing_special_tokens
        )
        letter = extract_option_letter(mode.response, len(options))
        rows.append(
            {
                "id": item["id"],
                "subject": item["category"].strip().casefold(),
                "predicted": letter,
                "valid_format": letter is not None,
                "correct": letter is not None and letter == gold,
                "mode_compliant": mode.mode_compliant,
            }
        )
    by_subject: dict[str, list[bool]] = {}
    for row in rows:
        by_subject.setdefault(row["subject"], []).append(row["correct"])
    return {
        "category": "mmlu_pro_non_math",
        "n": len(rows),
        "accuracy": _rate([row["correct"] for row in rows]),
        "valid_format_rate": _rate([row["valid_format"] for row in rows]),
        "thinking_mode_compliance": _rate([row["mode_compliant"] for row in rows]),
        "accuracy_by_subject": {subject: _rate(flags) for subject, flags in sorted(by_subject.items())},
        "items": rows,
    }


# ---------------------------------------------------------------------------
# 3. dev_math
# ---------------------------------------------------------------------------


def score_dev_math(
    items: Sequence[Mapping[str, Any]],
    completions: Sequence[Completion],
    *,
    enforce_size: bool = True,
    trailing_special_tokens: Sequence[str] = DEFAULT_TRAILING_SPECIAL_TOKENS,
) -> dict[str, Any]:
    """Score ``dev_math`` with the reward's parser and grader.

    Each item is ``{"id", "answer"}``; each completion needs ``text`` and
    ``num_tokens`` (generated tokens, read from the completion ids). A valid
    format is a thinking-compliant completion with a ``\\boxed{...}`` answer
    after the thought closer. ``tokens_per_correct`` is the total of generated
    tokens over all completions divided by the number correct (``inf`` when
    none is correct).
    """
    _align(items, completions, "dev_math")
    if enforce_size:
        _check_size("dev_math", len(items))
    rows, tokens = [], []
    for item, completion in zip(items, completions):
        gold = item.get("answer")
        if gold is None or not str(gold).strip():
            raise ValueError(f"dev_math item {item['id']!r} has no gold answer")
        num_tokens = _completion_tokens(completion)
        if num_tokens is None:
            raise ValueError(f"dev_math completion for {item['id']!r} has no num_tokens; tokens_per_correct needs it")
        parsed = parse_gemma4_thinking(_completion_text(completion), trailing_special_tokens)
        boxed = extract_boxed_answer(parsed.answer_text) if parsed.compliant and parsed.answer_text else None
        valid = boxed is not None
        rows.append(
            {
                "id": item["id"],
                "predicted": boxed,
                "valid_format": valid,
                "correct": valid and answers_match(boxed, str(gold)),
                "mode_compliant": parsed.compliant,
                "num_tokens": num_tokens,
            }
        )
        tokens.append(num_tokens)
    corrects = [row["correct"] for row in rows]
    return {
        "category": "dev_math",
        "n": len(rows),
        "accuracy": _rate(corrects),
        "valid_format_rate": _rate([row["valid_format"] for row in rows]),
        "thinking_mode_compliance": _rate([row["mode_compliant"] for row in rows]),
        "tokens_per_correct": compute_cost_per_correct(tokens, corrects),
        "mean_tokens": sum(tokens) / len(tokens),
        "items": rows,
    }


# ---------------------------------------------------------------------------
# 4. BFCL tool use
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict


@dataclass(frozen=True)
class ToolCallParse:
    """Tool calls found in a response.

    ``native_format`` is true when at least one call was found and every call
    came from a well-formed ``<|tool_call>call:name{...}<tool_call|>`` block
    with strings in ``<|"|>`` delimiters. ``malformed`` marks a tool-call
    marker or body that could not be parsed.
    """

    calls: tuple[ToolCall, ...]
    native_format: bool
    used_json_fallback: bool
    malformed: bool


class _ToolSyntaxError(ValueError):
    pass


_TOOL_NAME = re.compile(r"call:([A-Za-z_][A-Za-z0-9_.\-]*)\s*(?=\{)")
_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
_INT = re.compile(r"[+-]?\d+")
_FLOAT = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_XML_TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


class _NativeArguments:
    """Recursive-descent parser for the argument syntax of Gemma 4's chat template."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.strict = True  # cleared by any tolerated deviation from the template's rendering

    def _skip(self, i: int) -> int:
        while i < len(self.text) and self.text[i].isspace():
            i += 1
        return i

    def parse_object(self, i: int) -> tuple[dict, int]:
        text = self.text
        if i >= len(text) or text[i] != "{":
            raise _ToolSyntaxError("expected '{'")
        i = self._skip(i + 1)
        out: dict = {}
        if i < len(text) and text[i] == "}":
            return out, i + 1
        while True:
            key, i = self._parse_key(i)
            i = self._skip(i)
            if i >= len(text) or text[i] != ":":
                raise _ToolSyntaxError("expected ':' after a key")
            value, i = self.parse_value(i + 1)
            if key in out:
                raise _ToolSyntaxError(f"duplicate key {key!r}")
            out[key] = value
            i = self._skip(i)
            if i < len(text) and text[i] == ",":
                i = self._skip(i + 1)
                continue
            if i < len(text) and text[i] == "}":
                return out, i + 1
            raise _ToolSyntaxError("expected ',' or '}'")

    def _parse_key(self, i: int) -> tuple[str, int]:
        text = self.text
        i = self._skip(i)
        if text.startswith(TOOL_STRING_DELIMITER, i):
            return self._delimited(i)
        if i < len(text) and text[i] == '"':
            self.strict = False
            return self._json_string(i)
        j = i
        while j < len(text) and text[j] not in ":,{}[]":
            j += 1
        key = text[i:j].strip()
        if not key:
            raise _ToolSyntaxError("empty key")
        return key, j

    def _delimited(self, i: int) -> tuple[str, int]:
        start = i + len(TOOL_STRING_DELIMITER)
        end = self.text.find(TOOL_STRING_DELIMITER, start)
        if end == -1:
            raise _ToolSyntaxError("unterminated string")
        return self.text[start:end], end + len(TOOL_STRING_DELIMITER)

    def _json_string(self, i: int) -> tuple[str, int]:
        match = _JSON_STRING.match(self.text, i)
        if not match:
            raise _ToolSyntaxError("unterminated quoted string")
        return json.loads(match.group(0)), match.end()

    def parse_value(self, i: int) -> tuple[Any, int]:
        text = self.text
        i = self._skip(i)
        if i >= len(text):
            raise _ToolSyntaxError("missing value")
        if text.startswith(TOOL_STRING_DELIMITER, i):
            return self._delimited(i)
        if text[i] == '"':
            self.strict = False
            return self._json_string(i)
        if text[i] == "{":
            return self.parse_object(i)
        if text[i] == "[":
            i = self._skip(i + 1)
            items: list = []
            if i < len(text) and text[i] == "]":
                return items, i + 1
            while True:
                value, i = self.parse_value(i)
                items.append(value)
                i = self._skip(i)
                if i < len(text) and text[i] == ",":
                    i += 1
                    continue
                if i < len(text) and text[i] == "]":
                    return items, i + 1
                raise _ToolSyntaxError("expected ',' or ']'")
        j = i
        while j < len(text) and text[j] not in ",}]":
            j += 1
        token = text[i:j].strip()
        if not token:
            raise _ToolSyntaxError("missing value")
        return self._literal(token), j

    def _literal(self, token: str) -> Any:
        if token == "null":
            return None
        if token in ("true", "false"):
            return token == "true"
        if _INT.fullmatch(token):
            return int(token)
        if _FLOAT.fullmatch(token):
            return float(token)
        self.strict = False  # an undelimited string: readable, but not what the template renders
        return token


def _json_calls(value: Any) -> Optional[list[ToolCall]]:
    """Tool calls from a decoded JSON value, or ``None`` when it is not a call structure."""
    if isinstance(value, list):
        calls: list[ToolCall] = []
        for entry in value:
            found = _json_calls(entry)
            if not found:
                return None
            calls.extend(found)
        return calls or None
    if not isinstance(value, dict):
        return None
    if isinstance(value.get("function"), dict):
        value = value["function"]
    name = value.get("name")
    arguments = value.get("arguments", value.get("parameters"))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return None
    if arguments is None:
        arguments = {}
    if not isinstance(name, str) or not name or not isinstance(arguments, dict):
        return None
    return [ToolCall(name, arguments)]


def _json_fallback(text: str) -> Optional[list[ToolCall]]:
    candidates = [block.strip() for block in _XML_TOOL_CALL.findall(text)] or [_unfenced(text)]
    calls: list[ToolCall] = []
    for candidate in candidates:
        try:
            decoded = json.loads(candidate)
        except (ValueError, RecursionError):
            return None
        found = _json_calls(decoded)
        if not found:
            return None
        calls.extend(found)
    return calls or None


def parse_gemma4_tool_calls(response: Optional[str]) -> ToolCallParse:
    """Parse tool calls from the text after the thought closer.

    Native form, as ``jinja-templates/gemma4/gemma4-reasoning-effort.jinja``
    renders it: ``<|tool_call>call:name{key:value,...}<tool_call|>`` with
    strings in ``<|"|>`` delimiters, bare keys, ``true`` / ``false`` /
    ``null`` and bare numbers, nested ``{...}`` and ``[...]``. Several blocks
    are several calls. JSON-quoted strings and undelimited words are read but
    clear ``native_format``.

    Without any native marker, a JSON fallback accepts a response that is
    (optionally inside a code fence or ``<tool_call>...</tool_call>``) an
    object ``{"name", "arguments" | "parameters"}``, an OpenAI-style
    ``{"function": {...}}``, or a list of those.
    """
    if not response:
        return ToolCallParse((), False, False, False)
    text = response
    starts, ends = text.count(TOOL_CALL_START), text.count(TOOL_CALL_END)
    if starts == 0 and ends == 0:
        fallback = _json_fallback(text)
        if fallback is None:
            return ToolCallParse((), False, False, False)
        return ToolCallParse(tuple(fallback), False, True, False)

    calls: list[ToolCall] = []
    strict = starts == ends
    malformed = starts != ends
    cursor = 0
    while True:
        start = text.find(TOOL_CALL_START, cursor)
        if start == -1:
            break
        body_start = start + len(TOOL_CALL_START)
        end = text.find(TOOL_CALL_END, body_start)
        if end == -1:
            malformed = True
            break
        body = text[body_start:end].strip()
        cursor = end + len(TOOL_CALL_END)
        name_match = _TOOL_NAME.match(body)
        if not name_match:
            malformed = True
            continue
        parser = _NativeArguments(body)
        try:
            arguments, stop = parser.parse_object(name_match.end())
        except _ToolSyntaxError:
            malformed = True
            continue
        if body[stop:].strip():
            malformed = True
            continue
        strict = strict and parser.strict
        calls.append(ToolCall(name_match.group(1), arguments))
    return ToolCallParse(tuple(calls), bool(calls) and strict and not malformed, False, malformed)


def canonicalize_argument(value: Any) -> Any:
    """Hashable canonical form used for argument equality.

    Mappings ignore key order. Numbers compare by value (``3 == 3.0``,
    ``1e3 == 1000``); booleans are not numbers. Strings are stripped, have
    runs of whitespace collapsed and are compared case-insensitively. Lists
    keep their order. A string never equals a number.
    """
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return ("num", repr(value))
        return ("num", Fraction(value))
    if value is None:
        return ("null",)
    if isinstance(value, str):
        return ("str", " ".join(value.split()).casefold())
    if isinstance(value, Mapping):
        return ("map", frozenset((str(key), canonicalize_argument(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return ("list", tuple(canonicalize_argument(item) for item in value))
    raise TypeError(f"unsupported argument type {type(value).__name__}")


def tool_call_matches(call: ToolCall, expected: Mapping[str, Any]) -> bool:
    """Whether ``call`` equals an expected call.

    ``expected`` is ``{"name", "arguments": {...}}`` with two optional
    entries: ``"alternatives": {arg: [other accepted values]}`` and
    ``"optional": [args that may be omitted]``. An argument that is not in
    ``arguments`` is never accepted.
    """
    if call.name != expected.get("name"):
        return False
    gold = expected.get("arguments") or {}
    alternatives = expected.get("alternatives") or {}
    optional = set(expected.get("optional") or ())
    unknown = (set(alternatives) | optional) - set(gold)
    if unknown:
        raise ValueError(f"alternatives/optional name arguments missing from 'arguments': {sorted(unknown)}")
    if set(call.arguments) - set(gold):
        return False
    for name, value in gold.items():
        if name not in call.arguments:
            if name in optional:
                continue
            return False
        accepted = {canonicalize_argument(value)}
        accepted.update(canonicalize_argument(other) for other in alternatives.get(name, ()))
        if canonicalize_argument(call.arguments[name]) not in accepted:
            return False
    return True


def tool_calls_match(calls: Sequence[ToolCall], expected_calls: Sequence[Mapping[str, Any]]) -> bool:
    """Order-invariant one-to-one match between predicted and expected calls."""
    if len(calls) != len(expected_calls):
        return False
    remaining = list(calls)

    def assign(index: int) -> bool:
        if index == len(expected_calls):
            return True
        for position, call in enumerate(remaining):
            if call is not None and tool_call_matches(call, expected_calls[index]):
                remaining[position] = None
                if assign(index + 1):
                    return True
                remaining[position] = call
        return False

    return assign(0)


def score_bfcl(
    items: Sequence[Mapping[str, Any]],
    completions: Sequence[Completion],
    *,
    enforce_size: bool = True,
    trailing_special_tokens: Sequence[str] = DEFAULT_TRAILING_SPECIAL_TOKENS,
) -> dict[str, Any]:
    """Score tool use.

    Each item is ``{"id", "expected_calls": [...]}`` with an optional
    ``"thinking"`` flag (default on); an empty ``expected_calls`` is an
    irrelevance item, correct only when the response makes no call. A call
    item is correct when the parsed calls match the expected ones
    (:func:`tool_calls_match`), whichever syntax carried them.
    ``structural_format_rate`` is measured separately: for a call item, a
    well-formed native block; for an irrelevance item, a response without a
    call and without a broken tool-call fragment.
    """
    _align(items, completions, "bfcl_tool_use")
    if enforce_size:
        _check_size("bfcl_tool_use", len(items))
    rows = []
    for item, completion in zip(items, completions):
        expected = item.get("expected_calls")
        if expected is None or isinstance(expected, (str, Mapping)):
            raise ValueError(f"BFCL item {item['id']!r} needs an 'expected_calls' list (empty for irrelevance)")
        mode = split_thinking_response(
            _completion_text(completion), bool(item.get("thinking", True)), trailing_special_tokens
        )
        parsed = parse_gemma4_tool_calls(mode.response)
        if expected:
            correct = not parsed.malformed and tool_calls_match(parsed.calls, expected)
            structural = parsed.native_format
        else:
            correct = mode.response is not None and not parsed.calls and not parsed.malformed
            structural = correct
        rows.append(
            {
                "id": item["id"],
                "expects_call": bool(expected),
                "correct": correct,
                "structural_format": structural,
                "used_json_fallback": parsed.used_json_fallback,
                "malformed": parsed.malformed,
                "num_calls": len(parsed.calls),
                "mode_compliant": mode.mode_compliant,
            }
        )
    call_rows = [row for row in rows if row["expects_call"]]
    none_rows = [row for row in rows if not row["expects_call"]]
    return {
        "category": "bfcl_tool_use",
        "n": len(rows),
        "n_call_items": len(call_rows),
        "n_irrelevance_items": len(none_rows),
        "accuracy": _rate([row["correct"] for row in rows]),
        "call_accuracy": _rate([row["correct"] for row in call_rows]),
        "irrelevance_accuracy": _rate([row["correct"] for row in none_rows]),
        "structural_format_rate": _rate([row["structural_format"] for row in rows]),
        "json_fallback_rate": _rate([row["used_json_fallback"] for row in rows]),
        "thinking_mode_compliance": _rate([row["mode_compliant"] for row in rows]),
        "items": rows,
    }


# ---------------------------------------------------------------------------
# 5. Suite and retention
# ---------------------------------------------------------------------------

CATEGORY_SCORERS: dict[str, Callable[..., dict[str, Any]]] = {
    "ifeval": score_ifeval,
    "mmlu_pro_non_math": score_mmlu_pro,
    "dev_math": score_dev_math,
    "bfcl_tool_use": score_bfcl,
}


def _check_size(category: str, count: int) -> None:
    low, high = RETENTION_SUITE_SIZES[category]
    if not low <= count <= high:
        wanted = str(low) if low == high else f"{low}-{high}"
        raise ValueError(f"{category}: the retention suite needs {wanted} items, got {count}")


def score_retention_suite(
    items_by_category: Mapping[str, Sequence[Mapping[str, Any]]],
    completions_by_category: Mapping[str, Sequence[Completion]],
    *,
    enforce_size: bool = True,
) -> dict[str, dict[str, Any]]:
    """Score one checkpoint on all four categories. A missing category raises."""
    reports = {}
    for category in RETENTION_CATEGORIES:
        if category not in items_by_category or category not in completions_by_category:
            raise ValueError(f"retention suite is missing category {category!r}")
        reports[category] = CATEGORY_SCORERS[category](
            items_by_category[category], completions_by_category[category], enforce_size=enforce_size
        )
    return reports


def _metric(report: Any, key: str, where: str) -> float:
    """The rate ``key`` of a scorer report, or the report itself when it is a bare number."""
    value = report.get(key) if isinstance(report, Mapping) else report
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: no numeric {key!r}")
    value = float(value)
    if math.isnan(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{where}: {key!r} must be a rate in [0, 1], got {value}")
    return value


def evaluate_general_retention(
    reports: Mapping[str, Mapping[str, Any]],
    baseline: str = RETENTION_BASELINE,
    min_relative_retention: float = MIN_RELATIVE_RETENTION,
    categories: Sequence[str] = RETENTION_CATEGORIES,
) -> dict[str, Any]:
    """Per-category accuracy and relative retention against the BF16 baseline.

    ``reports`` maps a checkpoint name to ``{category: report}``, a report
    being the dictionary of the category's scorer (or a bare accuracy).
    Relative retention is ``arm / baseline`` on the category's primary
    metric (:data:`RETENTION_PRIMARY_METRIC`).

    A category is flagged when its retention is strictly below
    ``min_relative_retention``. A baseline accuracy of zero makes retention
    undefined; that category is flagged too, since retention cannot be
    certified. An arm passes only if none of its categories is flagged.
    ``mean_relative_retention`` is reported as a diagnostic and takes no part
    in any flag or pass decision. A checkpoint that lacks a category raises:
    a category is never skipped.

    Sub-scores (:data:`RETENTION_SUB_METRICS`) get the same ratio under
    ``sub_metrics`` and are listed in ``sub_metric_warnings`` when below the
    floor. They do not change ``passes``.
    """
    if not 0.0 < min_relative_retention <= 1.0:
        raise ValueError("min_relative_retention must be in (0, 1]")
    categories = tuple(categories)
    unknown = [category for category in categories if category not in RETENTION_PRIMARY_METRIC]
    if unknown or not categories:
        raise ValueError(f"unknown or empty categories: {unknown}")
    if baseline not in reports:
        raise ValueError(f"baseline checkpoint {baseline!r} is missing from the reports")
    for checkpoint, by_category in reports.items():
        missing = [category for category in categories if category not in by_category]
        if missing:
            raise ValueError(f"checkpoint {checkpoint!r} has no result for {missing}; a category is never skipped")

    def ratio(arm_value: float, base_value: float) -> tuple[float, bool, Optional[str]]:
        if base_value == 0.0:
            return math.nan, True, "baseline_accuracy_is_zero"
        value = arm_value / base_value
        if value < min_relative_retention:
            return value, True, "below_min_relative_retention"
        return value, False, None

    base_scores = {
        category: _metric(reports[baseline][category], RETENTION_PRIMARY_METRIC[category], f"{baseline}/{category}")
        for category in categories
    }
    order = [name for name in RETENTION_CHECKPOINT_ORDER if name in reports]
    order += [name for name in reports if name not in order]

    arms: dict[str, Any] = {}
    flags: list[dict[str, Any]] = []
    sub_metric_warnings: list[dict[str, Any]] = []
    for checkpoint in order:
        per_category: dict[str, Any] = {}
        for category in categories:
            report = reports[checkpoint][category]
            where = f"{checkpoint}/{category}"
            accuracy = _metric(report, RETENTION_PRIMARY_METRIC[category], where)
            retention, flagged, reason = ratio(accuracy, base_scores[category])
            entry: dict[str, Any] = {
                "metric": RETENTION_PRIMARY_METRIC[category],
                "accuracy": accuracy,
                "baseline_accuracy": base_scores[category],
                "relative_retention": retention,
                "flagged": flagged and checkpoint != baseline,
                "reason": reason if checkpoint != baseline else None,
                "sub_metrics": {},
            }
            if entry["flagged"]:
                flags.append(
                    {
                        "checkpoint": checkpoint,
                        "category": category,
                        "accuracy": accuracy,
                        "baseline_accuracy": base_scores[category],
                        "relative_retention": retention,
                        "reason": reason,
                    }
                )
            if isinstance(report, Mapping) and isinstance(reports[baseline][category], Mapping):
                for key in RETENTION_SUB_METRICS[category]:
                    arm_value, base_value = report.get(key), reports[baseline][category].get(key)
                    numeric = (int, float)
                    if any(isinstance(v, bool) or not isinstance(v, numeric) for v in (arm_value, base_value)):
                        continue
                    if math.isnan(arm_value) or math.isnan(base_value):
                        continue
                    sub_retention, sub_flagged, sub_reason = ratio(float(arm_value), float(base_value))
                    entry["sub_metrics"][key] = {
                        "value": float(arm_value),
                        "baseline_value": float(base_value),
                        "relative_retention": sub_retention,
                    }
                    if sub_flagged and checkpoint != baseline:
                        sub_metric_warnings.append(
                            {
                                "checkpoint": checkpoint,
                                "category": category,
                                "metric": key,
                                "relative_retention": sub_retention,
                                "reason": sub_reason,
                            }
                        )
            per_category[category] = entry
        flagged_categories = [category for category in categories if per_category[category]["flagged"]]
        finite = [
            per_category[category]["relative_retention"]
            for category in categories
            if not math.isnan(per_category[category]["relative_retention"])
        ]
        arms[checkpoint] = {
            "is_baseline": checkpoint == baseline,
            "categories": per_category,
            "flagged_categories": flagged_categories,
            "passes": not flagged_categories,
            "min_relative_retention": min(finite) if finite else math.nan,
            "worst_category": (
                min(
                    (c for c in categories if not math.isnan(per_category[c]["relative_retention"])),
                    key=lambda category: per_category[category]["relative_retention"],
                )
                if finite
                else None
            ),
            "mean_relative_retention": sum(finite) / len(finite) if finite else math.nan,
        }
    return {
        "baseline": baseline,
        "min_relative_retention": min_relative_retention,
        "categories": list(categories),
        "decision_rule": "every category at or above the floor; the mean is a diagnostic only",
        "arms": arms,
        "flags": flags,
        "sub_metric_warnings": sub_metric_warnings,
        "passes": not flags,
    }
