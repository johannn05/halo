"""Completion parsing, answer extraction, loop detection and the warm-start gate.

Implements the text-level pieces of ``docs/preregistration.md`` sections 2,
4.2 and 6.2:

* parsing of Gemma 4 thinking-format completions,
* extraction and normalization of final ``\\boxed{...}`` answers,
* n-gram repetition detection with the loop-onset position,
* the four-criterion stopping rule for the shared QAD warm-start.

Everything here is pure Python and runs without a tokenizer or model.
"""

from __future__ import annotations

import importlib.util
import re
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Any, Optional, Sequence, Union

THOUGHT_START = "<|channel>thought\n"
THOUGHT_END = "<channel|>"
# Tokens that can close the answer of google/gemma-4-E4B-it: the content
# terminators of its response template and padding. Verified against the
# tokenizer in manifests/gemma4_tokenizer_contract.json.
DEFAULT_TRAILING_SPECIAL_TOKENS = ("<turn|>", "<|tool_response>", "<eos>", "<pad>")

REPETITION_NGRAM = 8

WARM_START_MILESTONES_PCT = (2.5, 5.0, 7.5, 10.0)
WARM_START_MAX_BUDGET_PCT = 10.0
MIN_THINKING_COMPLIANCE = 0.90
MIN_ANSWER_EXTRACTION = 0.85
MAX_8GRAM_REPETITION = 0.40
# A completion is in a degenerate loop when some 8-gram occurs at least 5 times or some 16-gram at least 3 times
# (Gate 4 amendment of 2026-12-02). An added diagnostic: the 8-gram repetition rate above is computed as before.
DEGENERATE_LOOP_RULES = ((8, 5), (16, 3))
W3_PTQ_ACCURACY_MARGIN = 0.05
BF16_ACCURACY_FRACTION = 0.50


# ---------------------------------------------------------------------------
# Thinking format
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedCompletion:
    """A completion split into its thought channel and final answer text."""

    compliant: bool
    thought: Optional[str]
    answer_text: Optional[str]
    has_thought_start: bool
    has_thought_end: bool
    has_repeated_channel_markers: bool = False


def parse_gemma4_thinking(
    raw_text: str,
    trailing_special_tokens: Sequence[str] = DEFAULT_TRAILING_SPECIAL_TOKENS,
) -> ParsedCompletion:
    """Parse a completion decoded with ``skip_special_tokens=False``.

    The expected layout is ``<|channel>thought\\n ... <channel|> answer``. A
    completion is compliant when the thought opener appears exactly once, the
    closer appears exactly once and after it, and the text after the closer
    is non-empty once whitespace and ``trailing_special_tokens`` (turn / EOS
    / padding markers) are stripped.

    ``thought`` holds the text between the first opener and the first closer
    after it, or everything after the opener when the thought is never
    closed. ``answer_text`` is the text after that closer, or ``None`` when
    there is no closer or nothing follows it.

    ``has_repeated_channel_markers`` is set when the opener or the closer
    occurs more than once anywhere in ``raw_text``. Such a completion reopens
    or re-closes the thought channel, its split into thought and answer is
    ambiguous, and it is never compliant. The ``<|think|>`` control token
    belongs to the prompt and is not a channel marker.
    """
    start = raw_text.find(THOUGHT_START)
    has_start = start != -1
    search_from = start + len(THOUGHT_START) if has_start else 0
    end = raw_text.find(THOUGHT_END, search_from)
    has_end = end != -1

    thought: Optional[str] = None
    if has_start:
        thought = raw_text[search_from : end if has_end else len(raw_text)].strip()

    answer: Optional[str] = None
    if has_end:
        answer = raw_text[end + len(THOUGHT_END) :].strip()
        stripped = True
        while stripped:
            stripped = False
            for token in trailing_special_tokens:
                if token and answer.endswith(token):
                    answer = answer[: -len(token)].rstrip()
                    stripped = True
        answer = answer or None

    repeated = raw_text.count(THOUGHT_START) > 1 or raw_text.count(THOUGHT_END) > 1
    return ParsedCompletion(
        compliant=has_start and has_end and answer is not None and not repeated,
        thought=thought,
        answer_text=answer,
        has_thought_start=has_start,
        has_thought_end=has_end,
        has_repeated_channel_markers=repeated,
    )


# ---------------------------------------------------------------------------
# Final answers
# ---------------------------------------------------------------------------

_BOXED = re.compile(r"\\boxed\s*\{")
_LEFT_RIGHT = re.compile(r"\\(?:left|right)(?![A-Za-z])")
_INT_WITH_COMMAS = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_DECIMAL = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)")
_SLASH_FRACTION = re.compile(r"([+-]?\d+)/([+-]?\d+)")
_LATEX_FRACTION = re.compile(r"([+-]?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}")
_LATEX_SHORT_FRACTION = re.compile(r"([+-]?)\\frac(\d)(\d)")


def extract_boxed_answer(text: str) -> Optional[str]:
    """Return the contents of the last ``\\boxed{...}`` in ``text``.

    Braces are matched by depth, so nested groups such as
    ``\\boxed{\\frac{1}{2}}`` come back whole; escaped braces (``\\{``,
    ``\\}``) are not counted. Returns ``None`` when there is no ``\\boxed``
    or when the last one is never closed.
    """
    matches = list(_BOXED.finditer(text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    index = start
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:index]
        index += 1
    return None


def _parse_rational(text: str) -> Optional[Fraction]:
    try:
        if _DECIMAL.fullmatch(text):
            return Fraction(text)
        match = _SLASH_FRACTION.fullmatch(text)
        if match:
            return Fraction(int(match.group(1)), int(match.group(2)))
        match = _LATEX_FRACTION.fullmatch(text) or _LATEX_SHORT_FRACTION.fullmatch(text)
        if match:
            value = Fraction(int(match.group(2)), int(match.group(3)))
            return -value if match.group(1) == "-" else value
    except (ValueError, ZeroDivisionError):
        return None
    return None


def normalize_math_answer(answer: str) -> str:
    """Canonical string form of a final answer.

    Removes ``$``, ``\\left`` / ``\\right``, LaTeX thin spaces, all
    whitespace and trailing periods; rewrites ``\\dfrac`` / ``\\tfrac`` as
    ``\\frac``; drops grouping commas when the whole answer is a
    comma-grouped number (``1,000`` becomes ``1000``, while ``(1,2)`` is left
    alone). An answer that is a plain integer, decimal or ratio of integers
    is reduced with :class:`fractions.Fraction`, so ``0.5``, ``1/2`` and
    ``\\frac{2}{4}`` all normalize to ``1/2``.

    This is string normalization, not symbolic equivalence: ``x+1`` and
    ``1+x`` remain different here and are reconciled, when a symbolic backend
    is installed, by :func:`answers_match`.
    """
    text = answer.strip().replace("$", "")
    text = _LEFT_RIGHT.sub("", text)
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    for spacing in ("\\!", "\\,", "\\;", "\\:", "\\ "):
        text = text.replace(spacing, "")
    text = re.sub(r"\s+", "", text).rstrip(".")
    if _INT_WITH_COMMAS.fullmatch(text):
        text = text.replace(",", "")
    value = _parse_rational(text)
    return str(value) if value is not None else text


def answers_match(pred: Optional[str], gold: Optional[str], symbolic: bool = True) -> bool:
    """True when both answers are present and mathematically equal.

    The comparison runs in two stages:

    1. String normalization with exact rational arithmetic
       (:func:`normalize_math_answer`). Equal normalized strings match. Two
       answers that both reduce to rational numbers and differ do not match,
       and no further work is done.
    2. Otherwise, with ``symbolic`` enabled, the optional symbolic backend
       reported by :func:`active_math_grader_backend` decides. It fails
       closed: an answer it cannot parse, an error, or a missing backend all
       count as no match.

    Which backend is active changes which answers are accepted, so it is part
    of the evaluation definition and must be recorded with every result.
    """
    if pred is None or gold is None:
        return False
    pred_norm, gold_norm = normalize_math_answer(pred), normalize_math_answer(gold)
    if pred_norm == gold_norm:
        return True
    if not symbolic:
        return False
    if _parse_rational(pred_norm) is not None and _parse_rational(gold_norm) is not None:
        return False
    return _symbolic_match(pred_norm, gold_norm)


# ---------------------------------------------------------------------------
# Symbolic equivalence (optional backends)
# ---------------------------------------------------------------------------

MATH_GRADER_BACKENDS = ("math_verify", "sympy", "none")

_MAX_SYMBOLIC_LENGTH = 200
_MAX_EXPONENT_DIGITS = 4
_NUMBER = re.compile(r"\d+\.?\d*|\.\d+")
_LETTERS = re.compile(r"[A-Za-z]+")
_COMMAND = re.compile(r"\\([A-Za-z]+)")
_FUNCTION_NAMES = {"sqrt": "sqrt", "sin": "sin", "cos": "cos", "tan": "tan", "log": "log", "ln": "log", "exp": "exp"}
_CONSTANT_NAMES = {"pi": "pi", "infty": "oo"}
_OPERATOR_COMMANDS = {"cdot": "*", "times": "*", "div": "/"}
_KNOWN_COMMANDS = {"frac", "sqrt", *_FUNCTION_NAMES, *_CONSTANT_NAMES, *_OPERATOR_COMMANDS}
_SPLITTABLE_COMMANDS = sorted({*_CONSTANT_NAMES, *_OPERATOR_COMMANDS}, key=len, reverse=True)


# The backend the competition evaluation is locked to (path lock of 2026-12-02): SymPy is what Halo's
# hopper-1.3.0 image holds (1.14.0), and math_verify is not installed there, so SymPy is what grades in the
# organizer's environment. It is preferred even where math_verify is installed, so that a development machine and
# the image grade alike.
LOCKED_MATH_GRADER_BACKEND = "sympy"


@lru_cache(maxsize=None)
def active_math_grader_backend() -> str:
    """Name of the symbolic backend used by :func:`answers_match`.

    ``"sympy"`` (the locked backend) when SymPy is installed, otherwise
    ``"math_verify"`` when that package is installed, otherwise ``"none"``
    (string and rational matching only). The result is cached for the life of
    the process.
    """
    for name in (LOCKED_MATH_GRADER_BACKEND, "math_verify"):
        if importlib.util.find_spec(name) is not None:
            return name
    return "none"


def require_locked_math_grader() -> str:
    """Raise unless answers are graded by the locked backend. Called by the evaluations whose numbers are
    reported, so a machine without SymPy cannot quietly grade by string matching alone."""
    backend = active_math_grader_backend()
    if backend != LOCKED_MATH_GRADER_BACKEND:
        raise RuntimeError(
            f"the math grader backend here is {backend!r}; reported evaluations are locked to "
            f"{LOCKED_MATH_GRADER_BACKEND!r} (install sympy)"
        )
    return backend


class _Unparseable(Exception):
    """The answer is outside the grammar the symbolic grader accepts."""


def _matching_brace(text: str, open_index: int) -> int:
    depth = 0
    index = open_index
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    raise _Unparseable("unbalanced braces")


def _read_argument(text: str, index: int) -> tuple[str, int]:
    """Read ``{...}`` or a single character starting at ``index``."""
    if index >= len(text):
        raise _Unparseable("missing argument")
    if text[index] == "{":
        close = _matching_brace(text, index)
        return text[index + 1 : close], close + 1
    if text[index].isalnum():
        return text[index], index + 1
    raise _Unparseable("unsupported argument")


def _latex_to_python(text: str) -> str:
    """Translate a normalized answer into an explicit arithmetic expression.

    Accepts numbers, one- and two-letter products of variables, ``+ - * /``,
    parentheses, ``^``, ``\\frac``, ``\\sqrt`` (with optional index), ``\\pi``,
    ``\\infty``, ``\\cdot`` / ``\\times`` / ``\\div`` and the elementary
    functions in ``_FUNCTION_NAMES`` applied to a parenthesized or braced
    argument. Adjacent operands are multiplied. Anything else raises
    :class:`_Unparseable`: words, text commands, commas, equations, mixed
    numbers such as ``1\\frac{1}{2}`` (ambiguous with a product), chained
    exponents and exponents with more than four digits.
    """
    out: list[str] = []
    after_operand = False
    after_number = False
    after_exponent = False

    def operand(piece: str) -> None:
        nonlocal after_operand
        if after_operand:
            out.append("*")
        out.append(piece)
        after_operand = True

    index = 0
    while index < len(text):
        char = text[index]
        was_number, was_exponent = after_number, after_exponent
        after_number = after_exponent = False

        number = _NUMBER.match(text, index)
        if number:
            operand(number.group())
            after_number = True
            index = number.end()
        elif char.isalpha():
            if not char.isascii():
                raise _Unparseable("non-ASCII letter")
            run = _LETTERS.match(text, index).group()
            index += len(run)
            if run in _FUNCTION_NAMES and index < len(text) and text[index] == "(":
                if after_operand:
                    out.append("*")
                out.append(_FUNCTION_NAMES[run])
                after_operand = False
            elif run in _CONSTANT_NAMES:
                operand(_CONSTANT_NAMES[run])
            elif len(run) <= 2:
                for letter in run:
                    operand(f"sym_{letter}")
            else:
                raise _Unparseable(f"word {run!r}")
        elif char == "\\":
            command = _COMMAND.match(text, index)
            if not command:
                raise _Unparseable("unsupported escape")
            name = command.group(1)
            index = command.end()
            if name not in _KNOWN_COMMANDS:
                # Whitespace is already removed, so ``\pi r`` arrives as ``\pir``.
                for known in _SPLITTABLE_COMMANDS:
                    if name.startswith(known):
                        name = known
                        index = command.start() + 1 + len(known)
                        break
            if name == "frac":
                if was_number:
                    raise _Unparseable("mixed number")
                numerator, index = _read_argument(text, index)
                denominator, index = _read_argument(text, index)
                operand(f"(({_latex_to_python(numerator)})/({_latex_to_python(denominator)}))")
            elif name == "sqrt":
                root = "2"
                if index < len(text) and text[index] == "[":
                    close = text.find("]", index)
                    if close == -1:
                        raise _Unparseable("unbalanced root index")
                    root = _latex_to_python(text[index + 1 : close])
                    index = close + 1
                radicand, index = _read_argument(text, index)
                operand(f"(({_latex_to_python(radicand)})**(1/({root})))")
            elif name in _CONSTANT_NAMES:
                operand(_CONSTANT_NAMES[name])
            elif name in _OPERATOR_COMMANDS:
                out.append(_OPERATOR_COMMANDS[name])
                after_operand = False
            elif name in _FUNCTION_NAMES:
                if index >= len(text) or text[index] not in "({":
                    raise _Unparseable("function without a delimited argument")
                if text[index] == "{":
                    argument, index = _read_argument(text, index)
                    operand(f"{_FUNCTION_NAMES[name]}({_latex_to_python(argument)})")
                else:
                    if after_operand:
                        out.append("*")
                    out.append(_FUNCTION_NAMES[name])
                    after_operand = False
            else:
                raise _Unparseable(f"unsupported command \\{name}")
        elif char == "{":
            close = _matching_brace(text, index)
            operand(f"({_latex_to_python(text[index + 1 : close])})")
            index = close + 1
        elif char == "^":
            if not after_operand or was_exponent:
                raise _Unparseable("dangling or chained exponent")
            exponent, index = _read_argument(text, index + 1)
            inner = _latex_to_python(exponent)
            if "**" in inner or sum(c.isdigit() for c in inner) > _MAX_EXPONENT_DIGITS:
                raise _Unparseable("exponent too large or nested")
            out.append(f"**({inner})")
            after_exponent = True
        elif char == "(":
            if after_operand:
                out.append("*")
            out.append("(")
            after_operand = False
            index += 1
        elif char == ")":
            out.append(")")
            after_operand = True
            index += 1
        elif char in "+-*/":
            out.append(char)
            after_operand = False
            index += 1
        else:
            raise _Unparseable(f"unsupported character {char!r}")
    if not out:
        raise _Unparseable("empty expression")
    return "".join(out)


def _sympy_expression(text: str) -> Any:
    import sympy
    from sympy.parsing.sympy_parser import parse_expr, rationalize, standard_transformations

    source = _latex_to_python(text)
    # ``source`` holds only digits, operators, parentheses and the names bound
    # below, so evaluating it cannot reach anything else.
    names: dict[str, Any] = {
        "sqrt": sympy.sqrt,
        "sin": sympy.sin,
        "cos": sympy.cos,
        "tan": sympy.tan,
        "log": sympy.log,
        "exp": sympy.exp,
        "pi": sympy.pi,
        "oo": sympy.oo,
    }
    for letter in set(re.findall(r"sym_([A-Za-z])", source)):
        names[f"sym_{letter}"] = {"e": sympy.E, "i": sympy.I}.get(letter, sympy.Symbol(letter))
    expression = parse_expr(
        source,
        local_dict=names,
        global_dict={"Integer": sympy.Integer, "Float": sympy.Float, "Rational": sympy.Rational},
        transformations=standard_transformations + (rationalize,),
    )
    if not isinstance(expression, sympy.Expr):
        raise _Unparseable("not a scalar expression")
    return expression


def _sympy_match(pred: str, gold: str) -> bool:
    import sympy

    difference = sympy.simplify(_sympy_expression(pred) - _sympy_expression(gold))
    if difference == 0:
        return True
    if difference.free_symbols:
        return False
    return difference.equals(0) is True


def _math_verify_match(pred: str, gold: str) -> bool:
    from math_verify import parse, verify

    return bool(verify(parse(f"${gold}$"), parse(f"${pred}$")))


@lru_cache(maxsize=8192)
def _symbolic_match(pred: str, gold: str) -> bool:
    backend = active_math_grader_backend()
    if backend == "none" or max(len(pred), len(gold)) > _MAX_SYMBOLIC_LENGTH:
        return False
    try:
        if backend == "math_verify":
            return _math_verify_match(pred, gold)
        return _sympy_match(pred, gold)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Repetition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepetitionResult:
    """Outcome of :func:`detect_ngram_repetition`."""

    has_repetition_loop: bool
    loop_start_token_idx: Optional[int]
    repeated_ngram_ratio: float


def detect_ngram_repetition(
    tokens: Union[Sequence[int], str],
    n: int = REPETITION_NGRAM,
    min_repeats: int = 2,
) -> RepetitionResult:
    """Detect repeated ``n``-grams in a token sequence.

    ``tokens`` is a sequence of token ids, or a string that is split on
    whitespace. A loop is flagged when some ``n``-gram occurs at least
    ``min_repeats`` times (occurrences may overlap).

    ``loop_start_token_idx`` is the loop onset: the earliest index at which a
    qualifying ``n``-gram starts its second occurrence.
    ``repeated_ngram_ratio`` is the fraction of ``n``-gram positions that
    repeat an earlier ``n``-gram, ``1 - unique / total``, and is 0.0 for
    sequences shorter than ``n``.
    """
    if n < 1 or min_repeats < 2:
        raise ValueError("n must be at least 1 and min_repeats at least 2")
    items = tokens.split() if isinstance(tokens, str) else list(tokens)
    total = len(items) - n + 1
    if total <= 0:
        return RepetitionResult(False, None, 0.0)

    positions: dict[tuple, list[int]] = defaultdict(list)
    for start in range(total):
        positions[tuple(items[start : start + n])].append(start)

    onsets = [starts[1] for starts in positions.values() if len(starts) >= min_repeats]
    ratio = 1.0 - len(positions) / total
    if not onsets:
        return RepetitionResult(False, None, ratio)
    return RepetitionResult(True, min(onsets), ratio)


def compute_repetition_8gram_rate(
    completions: Sequence[Union[Sequence[int], str]],
    n: int = REPETITION_NGRAM,
    min_repeats: int = 2,
) -> dict[str, Any]:
    """Repetition rate of a set of completions, as used by the warm-start gate.

    ``repetition_8gram_rate`` is the fraction of completions that contain at
    least one repeated ``n``-gram, that is, completions for which
    :func:`detect_ngram_repetition` reports ``has_repetition_loop``. This is
    the value compared against the ``< 0.40`` criterion of
    :func:`evaluate_warm_start_gate`.

    ``mean_repeated_ngram_ratio`` is the mean per-completion
    ``repeated_ngram_ratio`` and is logged as a secondary diagnostic only.

    Each completion is a sequence of token ids, or a string split on
    whitespace. The gate value must be computed on token ids of the
    completion (thought and answer, without the prompt); whitespace words
    give a different rate.
    """
    if isinstance(completions, str):
        raise TypeError("completions must be a sequence of completions, not a single string")
    results = [detect_ngram_repetition(completion, n=n, min_repeats=min_repeats) for completion in completions]
    if not results:
        raise ValueError("repetition rate needs at least one completion")
    looping = sum(result.has_repetition_loop for result in results)
    return {
        "repetition_8gram_rate": looping / len(results),
        "mean_repeated_ngram_ratio": sum(result.repeated_ngram_ratio for result in results) / len(results),
        "num_completions": len(results),
        "num_looping_completions": looping,
    }


def compute_degenerate_loop_rate(
    completions: Sequence[Union[Sequence[int], str]],
    rules: Sequence[tuple[int, int]] = DEGENERATE_LOOP_RULES,
) -> dict[str, Any]:
    """Share of completions stuck in a loop, by a stricter test than :func:`compute_repetition_8gram_rate`.

    A long derivation restates its own formulas, so "some 8-gram occurs twice" holds for every long completion
    of the BF16 teacher. A completion counts here when, for one ``(n, min_repeats)`` of ``rules``, some ``n``-gram
    occurs at least ``min_repeats`` times: by default an 8-gram 5 times or a 16-gram 3 times. Occurrences may
    overlap, as in :func:`detect_ngram_repetition`. Completions are token ids (or strings split on whitespace).

    This is a diagnostic added beside ``repetition_8gram_rate`` and ``mean_repeated_ngram_ratio``; it replaces
    neither.
    """
    if isinstance(completions, str):
        raise TypeError("completions must be a sequence of completions, not a single string")
    rules = tuple((int(n), int(min_repeats)) for n, min_repeats in rules)
    if not rules:
        raise ValueError("at least one (n, min_repeats) rule is needed")
    completions = list(completions)
    if not completions:
        raise ValueError("the degenerate-loop rate needs at least one completion")
    by_rule = {f"{n}gram_x{min_repeats}": 0 for n, min_repeats in rules}
    degenerate = 0
    for completion in completions:
        hit = False
        for n, min_repeats in rules:
            if detect_ngram_repetition(completion, n=n, min_repeats=min_repeats).has_repetition_loop:
                by_rule[f"{n}gram_x{min_repeats}"] += 1
                hit = True
        degenerate += hit
    return {
        "degenerate_loop_rate": degenerate / len(completions),
        "num_degenerate_loop_completions": degenerate,
        "degenerate_loop_rules": [list(rule) for rule in rules],
        "num_completions_by_rule": by_rule,
    }


# ---------------------------------------------------------------------------
# Automatic answer-abandonment label (Stage 1)
# ---------------------------------------------------------------------------

AUTO_ABANDONMENT_LABEL_SOURCE = "auto_abandonment_v1"

_ANSWER_PHRASE = re.compile(r"\b(?:answer|result)\s*(?:is|=|:)\s*", re.IGNORECASE)
_CONCLUSION_WORD = re.compile(r"\b(?:therefore|thus|hence)\b[,:]?[ \t]*", re.IGNORECASE)
_STATEMENT_END = re.compile(r"\n|\.(?=\s|$)|;|,\s+(?=[A-Za-z]{2})")
_SENTENCE_END = re.compile(r"\n|\.(?=\s|$)|;")
_CLAUSE_BREAK = re.compile(r"(,\s+(?=[A-Za-z]{2}))")
_LAST_ASSIGNMENT = re.compile(r".*(?:=|\bis\b|\bequals\b)", re.IGNORECASE | re.DOTALL)
_CANDIDATE_WRAPPERS = ("$", "*", "\\(", "\\)", "\\[", "\\]")


def _boxed_spans(text: str) -> list[tuple[int, str]]:
    """``(content_start, content)`` of every closed ``\\boxed{...}`` in ``text``."""
    spans = []
    for match in _BOXED.finditer(text):
        try:
            close = _matching_brace(text, match.end() - 1)
        except _Unparseable:
            continue
        spans.append((match.end(), text[match.end() : close]))
    return spans


def _trim_span(source: str, start: int, stop: int) -> Optional[tuple[int, str]]:
    """Shrink ``source[start:stop]`` past whitespace, math delimiters and emphasis."""
    while start < stop:
        current = source[start:stop]
        left = len(current) - len(current.lstrip())
        right = len(current) - len(current.rstrip(" \t\r\n."))
        if left or right:
            start += left
            stop -= right
            continue
        for wrapper in _CANDIDATE_WRAPPERS:
            if current.startswith(wrapper):
                start += len(wrapper)
                break
            if current.endswith(wrapper):
                stop -= len(wrapper)
                break
        else:
            break
    if start >= stop:
        return None
    return start, source[start:stop]


def _thought_candidates(text: str, lo: int, hi: int) -> list[tuple[int, str]]:
    """Candidate conclusions in ``text[lo:hi]`` as ``(char_idx, candidate)``, in order."""
    found: dict[int, str] = {}

    def add(start: int, stop: int) -> None:
        trimmed = _trim_span(text, start, stop)
        if trimmed is not None:
            found.setdefault(*trimmed)

    for offset, content in _boxed_spans(text[lo:hi]):
        add(lo + offset, lo + offset + len(content))

    for match in _ANSWER_PHRASE.finditer(text, lo, hi):
        start = match.end()
        end_match = _STATEMENT_END.search(text, start, hi)
        stop = end_match.start() if end_match else hi
        statement = text[start:stop]
        if "\\boxed" in statement:
            continue
        add(start + statement.rfind("=") + 1, stop)

    for match in _CONCLUSION_WORD.finditer(text, lo, hi):
        start = match.end()
        end_match = _SENTENCE_END.search(text, start, hi)
        stop = end_match.start() if end_match else hi
        if "\\boxed" in text[start:stop]:
            continue
        clause_start = start
        for clause in _CLAUSE_BREAK.split(text[start:stop]):
            assignment = _LAST_ASSIGNMENT.match(clause)
            if assignment:
                add(clause_start + assignment.end(), clause_start + len(clause))
            clause_start += len(clause)
    return sorted(found.items())


def detect_auto_abandonment_v1(
    raw_text: str,
    gold_answer: Optional[str],
    trailing_special_tokens: Sequence[str] = DEFAULT_TRAILING_SPECIAL_TOKENS,
) -> dict[str, Any]:
    """Automatic Stage 1 label for the ``answer_abandoned`` category.

    This is a text heuristic, tagged ``label_source = "auto_abandonment_v1"``.
    It is not a substitute for the blinded manual Stage 2A labels and must be
    reported separately from them.

    The completion is parsed with :func:`parse_gemma4_thinking`. Inside the
    thought channel, candidate conclusions are collected from

    * every closed ``\\boxed{...}``,
    * the text following ``answer is`` / ``result is`` (also with ``=`` or
      ``:``), which covers "so the answer is ..." and "thus the final answer
      is ...", up to the end of the statement,
    * sentences opened by ``therefore`` / ``thus`` / ``hence``: in each
      comma-separated clause, the text after the last ``=``, ``is`` or
      ``equals``.

    A candidate is correct when :func:`answers_match` accepts it against
    ``gold_answer``. The final answer is the last ``\\boxed{...}`` after the
    thought closer. ``answer_abandoned`` is true when a correct candidate
    occurs in the thought and the final answer is missing or incorrect. A
    thought that is never closed therefore counts as abandoned if it held a
    correct candidate; such a trajectory may also be ``truncated``.

    ``first_correct_char_idx`` is the character offset in ``raw_text`` of the
    first correct candidate; map it to a token index with the tokenizer's
    offset mapping. The heuristic cannot tell whether a matching value was
    stated as a conclusion about the quantity asked for, so
    ``correct_intermediate_found`` over-counts when the gold answer is a
    common intermediate value.
    """
    parsed = parse_gemma4_thinking(raw_text, trailing_special_tokens)
    candidates: list[tuple[int, str]] = []
    if parsed.has_thought_start:
        lo = raw_text.find(THOUGHT_START) + len(THOUGHT_START)
        hi = raw_text.find(THOUGHT_END, lo)
        candidates = _thought_candidates(raw_text, lo, len(raw_text) if hi == -1 else hi)

    correct = [index for index, candidate in candidates if answers_match(candidate, gold_answer)]
    final_answer = extract_boxed_answer(parsed.answer_text) if parsed.answer_text else None
    final_correct = answers_match(final_answer, gold_answer)
    return {
        "label_source": AUTO_ABANDONMENT_LABEL_SOURCE,
        "correct_intermediate_found": bool(correct),
        "answer_abandoned": bool(correct) and not final_correct,
        "intermediate_candidates": [candidate for _, candidate in candidates],
        "first_correct_char_idx": correct[0] if correct else None,
        "final_answer_correct": final_correct,
    }


# ---------------------------------------------------------------------------
# Warm-start stopping rule
# ---------------------------------------------------------------------------


def evaluate_warm_start_gate(
    *,
    thinking_compliance: float,
    answer_extraction_rate: float,
    repetition_8gram_rate: float,
    dev_accuracy: float,
    w3_ptq_dev_acc: float,
    bf16_dev_acc: float,
    budget_pct: float,
) -> dict[str, Any]:
    """Apply the shared warm-start stopping rule at a budget milestone.

    All rates and accuracies are fractions in ``[0, 1]`` measured on
    ``dev_math``; ``budget_pct`` is the cumulative share of the sprint budget
    spent and must be one of the fixed milestones (2.5, 5.0, 7.5, 10.0).

    Criteria, all required:

    1. ``thinking_compliance >= 0.90``
    2. ``answer_extraction_rate >= 0.85``
    3. ``repetition_8gram_rate < 0.40`` (strict)
    4. ``dev_accuracy >= max(w3_ptq_dev_acc + 0.05, 0.50 * bf16_dev_acc)``

    ``decision`` is ``"stop_and_fork"`` when all four hold,
    ``"cap_reached_unmet"`` when they do not and the 10% cap is reached, and
    ``"continue"`` otherwise. At the cap the run halts or proceeds only under
    a documented weak-initialization branch.
    """
    rates = {
        "thinking_compliance": thinking_compliance,
        "answer_extraction_rate": answer_extraction_rate,
        "repetition_8gram_rate": repetition_8gram_rate,
        "dev_accuracy": dev_accuracy,
        "w3_ptq_dev_acc": w3_ptq_dev_acc,
        "bf16_dev_acc": bf16_dev_acc,
    }
    for name, value in rates.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be a fraction in [0, 1], got {value!r}")
    if budget_pct not in WARM_START_MILESTONES_PCT:
        raise ValueError(
            f"budget_pct must be one of the milestones {WARM_START_MILESTONES_PCT}, got {budget_pct!r}"
        )

    accuracy_floor = max(w3_ptq_dev_acc + W3_PTQ_ACCURACY_MARGIN, BF16_ACCURACY_FRACTION * bf16_dev_acc)
    criteria = {
        "thinking_compliance": thinking_compliance >= MIN_THINKING_COMPLIANCE,
        "answer_extraction_rate": answer_extraction_rate >= MIN_ANSWER_EXTRACTION,
        "repetition_8gram_rate": repetition_8gram_rate < MAX_8GRAM_REPETITION,
        "dev_accuracy": dev_accuracy >= accuracy_floor,
    }
    passed = all(criteria.values())
    cap_reached = budget_pct >= WARM_START_MAX_BUDGET_PCT
    if passed:
        decision = "stop_and_fork"
    elif cap_reached:
        decision = "cap_reached_unmet"
    else:
        decision = "continue"
    later = [m for m in WARM_START_MILESTONES_PCT if m > budget_pct]
    return {
        "passed": passed,
        "decision": decision,
        "budget_pct": budget_pct,
        "cap_reached": cap_reached,
        "next_milestone_pct": later[0] if later and not passed else None,
        "criteria": criteria,
        "failed_criteria": [name for name, ok in criteria.items() if not ok],
        "accuracy_floor": accuracy_floor,
        "thresholds": {
            "min_thinking_compliance": MIN_THINKING_COMPLIANCE,
            "min_answer_extraction": MIN_ANSWER_EXTRACTION,
            "max_8gram_repetition": MAX_8GRAM_REPETITION,
            "w3_ptq_accuracy_margin": W3_PTQ_ACCURACY_MARGIN,
            "bf16_accuracy_fraction": BF16_ACCURACY_FRACTION,
        },
        "observed": rates,
    }
