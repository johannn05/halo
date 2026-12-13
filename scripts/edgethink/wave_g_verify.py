"""Wave G verifier: deterministic answer and trace checks of untrusted model text against a Wave G pool item.

    verify_answer(item, text)        -> {"correct", "extracted", "reason"}
    trace_checks(item, completion)   -> {"ok", "reasons", "heuristics", "tokens"}

Both are version 2 (unit, precision and answer-chain aware) unless ``verifier_version("v1")`` selects Pilot 1's
version, kept as ``verify_answer_v1`` / ``trace_checks_v1`` so its numbers stay reproducible.

Model text is never evaluated or executed. Numbers are read with regular expressions and ``float``/``Fraction``;
symbolic answers go only through the locked grader (``evaluation.parsing.answers_match``, SymPy backend), which
translates an answer into a whitelisted arithmetic grammar before SymPy parses it and refuses anything over 200
characters; this module also refuses longer answers and longer completions before any parsing, and refuses symbolic
grading unless SymPy is the active backend. Passing both functions is necessary, not sufficient, for a sound
solution: a right final answer can follow wrong reasoning, and the heuristics see only surface contradictions.
"""

from __future__ import annotations

import contextlib
import math
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from evaluation.general_retention import extract_option_letter, split_thinking_response  # noqa: E402
from evaluation.parsing import (  # noqa: E402
    LOCKED_MATH_GRADER_BACKEND,
    THOUGHT_END,
    THOUGHT_START,
    _boxed_spans,
    active_math_grader_backend,
    answers_match,
    compute_degenerate_loop_rate,
    extract_boxed_answer,
    normalize_math_answer,
    parse_gemma4_thinking,
)

ANSWER_TYPES = ("numeric", "integer", "symbolic", "mcq", "math")
TOKEN_CAPS = {"stem": 4096, "math": 6144}
MAX_COMPLETION_CHARS = 200_000
MAX_ANSWER_CHARS = 200
DEFAULT_RELATIVE_TOLERANCE = 0.01
MAX_RELATIVE_TOLERANCE = 0.05
MODEL_HEADER = "<|turn>model"
CHANNEL_OPEN = "<|channel>"
_MAGNITUDE_WORDS = re.compile(r"\b(?:hundred|thousand|million|billion|trillion|lakh|crore|dozen)s?\b", re.I)
_TEXT_WRAPPER = re.compile(r"\\(?:text|mathrm|textrm|mbox|operatorname|rm)\s*\{([^{}]*)\}")
_NUMBER = re.compile(
    r"""^(?P<sign>[-+]?)\s*
    (?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d*)?|\.\d+)
    (?:\s*/\s*(?P<den>\d+(?:\.\d+)?))?
    (?:\s*[eE]\s*(?P<e1>[-+]?\d+)
      |\s*(?:\\times|\\cdot|×|x|\*)\s*10\s*\^\s*\{?\s*(?P<e2>[-+]?\d+)\s*\}?)?
    \s*(?P<unit>.*)$""",
    re.X | re.S,
)
_ASSIGNMENT = re.compile(r"^\s*[A-Za-z](?:_\{?[A-Za-z0-9]+\}?)?(?:\([A-Za-z]\))?\s*=\s*(?!=)")
_UNIT_OK = re.compile(r"^[A-Za-z°µΩ%/\^\-\s\.\*\(\)·0-9\\{}]*$")


# ---------------------------------------------------------------------------
# Quantities
# ---------------------------------------------------------------------------


def _clean(text: str) -> str:
    """LaTeX and currency noise removed: ``$``, ``\\$``, ``\\,``-style spaces, ``\\left``/``\\right``, ``{eq}``
    tags, text wrappers (their content kept) and unicode minus signs."""
    text = text.replace("{eq}", " ").replace("{/eq}", " ").replace("\\%", "%").replace("\\$", "")
    text = text.replace("$", "").replace("−", "-").replace("–", "-").replace("\u2009", " ").replace("~", " ")
    for spacing in ("\\!", "\\,", "\\;", "\\:", "\\ ", "\\left", "\\right"):
        text = text.replace(spacing, " ")
    previous = None
    while previous != text:
        previous, text = text, _TEXT_WRAPPER.sub(r"\1", text)
    text = re.sub(r"\\d?frac\s*\{\s*(\d+)\s*\}\s*\{\s*(\d+)\s*\}", r"\1/\2", text)
    return re.sub(r"\s+", " ", text).strip().rstrip(".").strip()


def parse_quantity(text: Optional[str]) -> Optional[dict[str, Any]]:
    """``{"value", "unit", "percent", "sig_figs"}`` of a single number with an optional unit, else ``None``.

    Accepts grouped thousands, decimals, a ratio of two numbers, ``e``-notation and ``x 10^k``. Refuses an empty or
    over-long text, a magnitude word (``2 billion``), and a unit holding a second number (``5 and 6``)."""
    if text is None or len(text) > MAX_ANSWER_CHARS:
        return None
    cleaned = _clean(str(text))
    found = _NUMBER.match(cleaned)
    if not found or _MAGNITUDE_WORDS.search(cleaned):
        return None
    unit = found.group("unit").strip()
    if len(unit) > 30 or not _UNIT_OK.match(unit) or re.search(r"(?<![\^\w{])\d+(?:\.\d+)?(?![\w}])", unit):
        return None
    if re.search(r"\b(?:and|or)\b|[,;=]", unit):
        return None
    try:
        value = Fraction(found.group("num").replace(",", ""))
        if found.group("den"):
            value /= Fraction(found.group("den"))
    except (ValueError, ZeroDivisionError):
        return None
    exponent = found.group("e1") or found.group("e2")
    if exponent is not None:
        if abs(int(exponent)) > 400:
            return None
        value *= Fraction(10) ** int(exponent)
    if found.group("sign") == "-":
        value = -value
    percent = unit.startswith("%") or unit.lower().startswith("percent")
    digits = found.group("num").replace(",", "")
    return {
        "value": float(value), "unit": unit, "percent": percent,
        "sig_figs": None if found.group("den") else significant_figures(digits),
        "last_place": None if found.group("den") else last_significant_place(digits) + int(exponent or 0),
    }  # fmt: skip


def significant_figures(digits: str) -> int:
    """Significant figures of an unsigned decimal string; trailing zeros of an integer are not counted."""
    if "." in digits:
        stripped = digits.replace(".", "").lstrip("0")
        return max(len(stripped), 1)
    stripped = digits.lstrip("0").rstrip("0")
    return max(len(stripped), 1)


def last_significant_place(digits: str) -> int:
    """The power of ten of the last significant digit (``"0.077"`` -> -3, ``"250"`` -> 1, ``"13"`` -> 0)."""
    if "." in digits:
        return -len(digits.split(".", 1)[1])
    stripped = digits.lstrip("0")
    return len(stripped) - len(stripped.rstrip("0")) if stripped else 0


def numeric_tolerance(gold: Mapping[str, Any], relative: float = DEFAULT_RELATIVE_TOLERANCE) -> float:
    """``max(relative, half a unit in the gold's last significant place / |gold|)``; ``inf`` for a zero gold."""
    value = abs(float(gold["value"]))
    if value == 0:
        return math.inf
    place = gold.get("last_place")
    rounding = 0.5 * 10.0 ** place / value if place is not None else 0.0
    return max(float(relative), rounding)


def numbers_agree(pred: Mapping[str, Any], gold: Mapping[str, Any], tolerance: float) -> bool:
    """Within ``tolerance`` relative to the gold. A percent gold also accepts the same quantity written as a
    fraction (``0.15`` for ``15%``) when the prediction carries no percent sign."""
    target = float(gold["value"])
    candidates = [float(pred["value"])]
    if gold.get("percent") and not pred.get("percent"):
        candidates.append(float(pred["value"]) * 100.0)
    if target == 0:
        return any(abs(value) <= 1e-9 for value in candidates)
    return any(abs(value - target) <= tolerance * abs(target) + 1e-12 for value in candidates)


def strip_assignment(text: str) -> str:
    """``F = kq^2`` -> ``kq^2``: one leading single-variable left-hand side removed."""
    return _ASSIGNMENT.sub("", text, count=1).strip()


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------


def final_answer_text(text: str) -> Optional[str]:
    """The text after the single thought block of a thinking-compliant completion, else ``None``."""
    parsed = parse_gemma4_thinking(text)
    return parsed.answer_text if parsed.compliant else None


def _result(correct: bool, extracted: Optional[str], reason: str) -> dict[str, Any]:
    return {"correct": bool(correct), "extracted": extracted, "reason": reason}


def verify_answer_v1(item: Mapping[str, Any], text: Optional[str]) -> dict[str, Any]:
    """Pilot 1's verifier, kept unchanged so its numbers can be reproduced. Whether ``text`` (a full completion,
    thought included) answers ``item`` correctly.

    The answer is read only after a thinking-compliant thought block, as the frozen evaluation reads it: the last
    ``\\boxed{}`` for ``math``, ``numeric``, ``integer`` and ``symbolic``; the frozen MMLU-Pro letter extraction for
    ``mcq``. ``math`` is the frozen dev_math reading (locked grader). ``numeric`` compares one number within the
    item's relative ``tolerance`` with units stripped; ``integer`` needs exact equality; ``symbolic`` needs the
    locked SymPy grader to find the two expressions equal. Raises ``ValueError`` on an unknown answer type."""
    answer_type = item.get("answer_type")
    if answer_type not in ANSWER_TYPES:
        raise ValueError(f"unknown answer_type {answer_type!r}; expected one of {ANSWER_TYPES}")
    if not isinstance(text, str):
        return _result(False, None, "no_completion")
    if len(text) > MAX_COMPLETION_CHARS:
        return _result(False, None, "completion_too_long")
    if answer_type == "mcq":
        mode = split_thinking_response(text, True)
        if not mode.mode_compliant:
            return _result(False, None, "not_thinking_compliant")
        letter = extract_option_letter(mode.response, len(item["options"]))
        if letter is None:
            return _result(False, None, "no_option_letter")
        return _result(letter == item["gold"], letter, "match" if letter == item["gold"] else "wrong_letter")
    answer = final_answer_text(text)
    if answer is None:
        return _result(False, None, "not_thinking_compliant")
    boxed = extract_boxed_answer(answer)
    if boxed is None:
        return _result(False, None, "no_boxed_answer")
    boxed = boxed.strip()
    if len(boxed) > MAX_ANSWER_CHARS:
        return _result(False, boxed[:MAX_ANSWER_CHARS], "answer_too_long")
    gold = str(item["gold"])
    if answer_type in ("math", "symbolic"):
        if active_math_grader_backend() != LOCKED_MATH_GRADER_BACKEND:
            return _result(False, boxed, "grader_backend_not_locked")
        if answer_type == "symbolic":
            pred_text, gold_text = strip_assignment(boxed), strip_assignment(gold)
        else:
            pred_text, gold_text = boxed, gold
        matched = bool(answers_match(pred_text, gold_text))
        return _result(matched, boxed, "match" if matched else "mismatch")
    pred = parse_quantity(strip_assignment(boxed))
    if pred is None:
        return _result(False, boxed, "unparseable_number")
    gold_quantity = parse_quantity(gold)
    if gold_quantity is None:
        raise ValueError(f"item {item.get('id')!r} has a gold {gold!r} that is not a single number")
    if answer_type == "integer":
        matched = float(pred["value"]).is_integer() and pred["value"] == gold_quantity["value"]
        return _result(matched, boxed, "match" if matched else "mismatch")
    tolerance = float(item.get("tolerance") or numeric_tolerance(gold_quantity))
    matched = numbers_agree(pred, gold_quantity, tolerance)
    return _result(matched, boxed, "match" if matched else "outside_tolerance")


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------


def _distinct_boxed(text: str) -> set[str]:
    return {normalize_math_answer(content) for _, content in _boxed_spans(text) if content.strip()}


def _unit_key(unit: str) -> str:
    return re.sub(r"[\s\\{}]", "", unit).lower()


def trace_checks_v1(item: Mapping[str, Any], completion: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Pilot 1's trace checks, kept unchanged. Structural checks of a completion as a reasoning trace, every failing reason listed.

    Hard checks: finished (not truncated, ``finish_reason`` stop); exactly one channel block, opened as
    ``<|channel>thought\n`` at the start and closed once; no model header inside the completion; no degenerate loop (an 8-gram five
    times or a 16-gram three times, the repo's detector); a final answer after the thought (a boxed answer, or an
    option letter for ``mcq``); at most the stratum's token cap (stem 4096, math 6144). Heuristics (also reasons,
    listed under ``heuristics``): more than one distinct boxed answer anywhere in the completion; for a numeric item
    whose gold has a unit, the unit absent from the final answer. ``ok`` is true only with no reason at all."""
    reasons: list[str] = []
    heuristics: list[str] = []
    text = completion.get("text") if completion else None
    tokens = int(completion.get("num_tokens") or 0) if completion else 0
    if not isinstance(text, str) or not text:
        return {"ok": False, "reasons": ["no_completion"], "heuristics": [], "tokens": tokens}
    if len(text) > MAX_COMPLETION_CHARS:
        return {"ok": False, "reasons": ["completion_too_long"], "heuristics": [], "tokens": tokens}
    finish = completion.get("finish_reason")
    if completion.get("truncated") or finish not in (None, "stop"):
        reasons.append("truncated")
    if text.count(CHANNEL_OPEN) != 1 or text.count(THOUGHT_END) != 1:
        reasons.append("not_exactly_one_thought_block")
    elif not text.lstrip().startswith(THOUGHT_START) or text.find(THOUGHT_END) < text.find(CHANNEL_OPEN):
        reasons.append("not_native_channel_structure")
    if MODEL_HEADER in text:
        reasons.append("duplicate_model_header")
    if compute_degenerate_loop_rate([text])["degenerate_loop_rate"] > 0:
        reasons.append("degenerate_loop")
    answer = final_answer_text(text)
    if item.get("answer_type") == "mcq":
        present = answer is not None and extract_option_letter(answer, len(item["options"])) is not None
    else:
        present = answer is not None and extract_boxed_answer(answer) is not None
    if not present:
        reasons.append("no_final_answer_after_thought")
    cap = int(item.get("max_tokens") or TOKEN_CAPS[item["stratum"]])
    if tokens > cap:
        reasons.append("over_token_cap")
    if item.get("answer_type") != "mcq" and len(_distinct_boxed(text)) > 1:
        heuristics.append("multiple_distinct_boxed_answers")
    unit = str(item.get("gold_unit") or "")
    if item.get("answer_type") == "numeric" and unit and not unit.startswith("%") and answer is not None:
        if _unit_key(unit) not in _unit_key(_clean(answer)):
            heuristics.append("unit_missing_from_final_answer")
    reasons += heuristics
    return {"ok": not reasons, "reasons": reasons, "heuristics": heuristics, "tokens": tokens}


# ---------------------------------------------------------------------------
# Version 2: units, precision and answer chains
# ---------------------------------------------------------------------------
#
# Decision order for ``numeric`` (``integer`` needs exact equality after the same parsing and unit conversion):
#   1. exact: the normalized answer equals the normalized gold;
#   2. symbolic: for a gold without a unit, the locked grader finds the two equal;
#   3. units: the answer's quantity is converted to the gold's unit; recognized but incompatible dimensions are wrong
#      whatever the numbers, and an unrecognized unit against a gold with a physical dimension is refused;
#   4. precision: the converted value lies within half a unit of the gold's last significant digit, or the answer is
#      at most one significant figure coarser than the gold, has at least the problem's significant figures (the
#      fewest of the decimals written in the problem; when the problem has none, the gold's) and at least two, and
#      the gold rounds to it;
#   5. the item's own declared ``tolerance`` (relative), when it has one.
# An answer chain (``T ≈ 5078 s ≈ 84.6 min ≈ 1.41 h``) is read as its final quantity, and every other quantity in
# the chain must agree with that final one; a link matching the gold is never picked out of a chain. A compound
# answer (``505.5 km/h at a bearing of 075.6°``) yields its one quantity of the gold's dimension, or nothing.

VERIFIER_VERSIONS = ("v1", "v2")
_DIMENSIONS = ("L", "M", "T", "I", "K", "N", "angle")
_PREFIXES = {"T": 1e12, "G": 1e9, "M": 1e6, "k": 1e3, "h": 1e2, "d": 1e-1, "c": 1e-2, "m": 1e-3, "µ": 1e-6,
             "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15}  # fmt: skip
_WORD_PREFIXES = {"tera": 1e12, "giga": 1e9, "mega": 1e6, "kilo": 1e3, "hecto": 1e2, "deci": 1e-1, "centi": 1e-2,
                  "milli": 1e-3, "micro": 1e-6, "nano": 1e-9, "pico": 1e-12}  # fmt: skip
_INEQUALITY = re.compile(
    r"\b(?:at\s+least|at\s+most|less\s+than|more\s+than|greater\s+than|fewer\s+than|up\s+to|between|no\s+more|"
    r"no\s+less|not|over|under)\b|[<>≤≥]|\\(?:le|ge|leq|geq|lt|gt|neq|pm)(?![a-z])|±",
    re.I,
)
_CHAIN_SPLIT = re.compile(r"\\approx|≈|\\simeq|≃|\\sim(?![a-z])|∼|(?<![<>!=])=(?!=)|\\Rightarrow|\\implies|⇒")
_PART_SPLIT = re.compile(r"\s*(?:;|,(?!\d{3}(?!\d))|\s\bat\b\s|\s\band\b\s|\s\bwith\b\s)\s*")
_NUMBER_V2 = re.compile(
    r"""^(?P<sign>[-+]?)\s*
    (?:10\s*\^\s*\{?\s*(?P<e3>[-+]?\s*\d+)\s*\}?
      |(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d*)?|\.\d+)
        (?:\s*/\s*(?P<den>\d+(?:\.\d+)?)(?![\d.]))?
        (?:\s*[eE]\s*(?P<e1>[-+]?\d+)(?![\d.])
          |\s*(?:\\times|\\cdot|×|·|⋅|x|X|\*)\s*10\s*\^\s*\{?\s*(?P<e2>[-+]?\s*\d+)\s*\}?)?)
    \s*(?P<unit>.*)$""",
    re.X | re.S,
)
_RATIO = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*$")
_LABEL = re.compile(r"^(?:[A-Za-z\\][A-Za-z\\_{}\s']*?\s*(?:\bof\b|\bis\b|\bequals\b|:)\s*)(?=[-+.\d])")
_PROBLEM_DECIMAL = re.compile(r"(?<![\w.^_{])(\d+\.\d+|\.\d+)(?![\w.])")
_UNIT_TOKEN = re.compile(r"(°[CF]?|%|[A-Za-zµΩÅ][A-Za-z0-9µΩÅ_]*)(?:\^\(?(-?\d+)\)?)?")
_COUNT_WORDS = {"atom", "molecule", "ion", "electron", "photon", "particle", "nucleus", "nuclei", "proton", "neutron"}


def _dims(**powers: int) -> tuple[int, ...]:
    return tuple(int(powers.get(name, 0)) for name in _DIMENSIONS)


_NONE = _dims()
_VOLUME = _dims(L=3)
_PRESSURE = _dims(L=-1, M=1, T=-2)
_ENERGY = _dims(L=2, M=1, T=-2)
_POWER = _dims(L=2, M=1, T=-3)
# symbol -> (factor to SI, dimensions, takes an SI prefix)
_SYMBOLS: dict[str, tuple[float, tuple[int, ...], bool]] = {
    "m": (1.0, _dims(L=1), True), "g": (1e-3, _dims(M=1), True), "s": (1.0, _dims(T=1), True),
    "A": (1.0, _dims(I=1), True), "K": (1.0, _dims(K=1), True), "mol": (1.0, _dims(N=1), True),
    "L": (1e-3, _VOLUME, True), "Pa": (1.0, _PRESSURE, True), "J": (1.0, _ENERGY, True),
    "W": (1.0, _POWER, True), "N": (1.0, _dims(L=1, M=1, T=-2), True), "C": (1.0, _dims(T=1, I=1), True),
    "V": (1.0, _dims(L=2, M=1, T=-3, I=-1), True), "Hz": (1.0, _dims(T=-1), True), "Bq": (1.0, _dims(T=-1), True),
    "eV": (1.602176634e-19, _ENERGY, True), "M": (1e3, _dims(L=-3, N=1), True),
    "Ω": (1.0, _dims(L=2, M=1, T=-3, I=-2), True), "F": (1.0, _dims(L=-2, M=-1, T=4, I=2), True),
    "T": (1.0, _dims(M=1, T=-2, I=-1), True), "Wb": (1.0, _dims(L=2, M=1, T=-2, I=-1), True),
    "cal": (4.184, _ENERGY, True), "bar": (1e5, _PRESSURE, True),
    "min": (60.0, _dims(T=1), False), "h": (3600.0, _dims(T=1), False), "hr": (3600.0, _dims(T=1), False),
    "d": (86400.0, _dims(T=1), False), "yr": (3.15576e7, _dims(T=1), False),
    "atm": (101325.0, _PRESSURE, False), "torr": (101325.0 / 760, _PRESSURE, False),
    "Torr": (101325.0 / 760, _PRESSURE, False), "mmHg": (133.322387415, _PRESSURE, False),
    "psi": (6894.757293168, _PRESSURE, False), "kWh": (3.6e6, _ENERGY, False), "Wh": (3600.0, _ENERGY, False),
    "Cal": (4184.0, _ENERGY, False), "hp": (745.69987158227, _POWER, False), "lb": (0.45359237, _dims(M=1), False),
    "lbs": (0.45359237, _dims(M=1), False), "lbf": (4.4482216152605, _dims(L=1, M=1, T=-2), False),
    "ftlbf": (1.3558179483314, _ENERGY, False), "oz": (0.028349523125, _dims(M=1), False),
    "ft": (0.3048, _dims(L=1), False), "mi": (1609.344, _dims(L=1), False), "yd": (0.9144, _dims(L=1), False),
    "mph": (0.44704, _dims(L=1, T=-1), False), "Å": (1e-10, _dims(L=1), False), "cc": (1e-6, _VOLUME, False),
    "°": (math.pi / 180, _dims(angle=1), False), "rad": (1.0, _dims(angle=1), False),
    "rev": (2 * math.pi, _dims(angle=1), False), "rpm": (2 * math.pi / 60, _dims(T=-1, angle=1), False),
    "°C": (1.0, _dims(K=1), False), "°F": (5.0 / 9.0, _dims(K=1), False), "%": (0.01, _NONE, False),
    "Nm": (1.0, _ENERGY, False),
}  # fmt: skip
_TEMPERATURE_OFFSETS = {"K": 0.0, "°C": 273.15, "°F": 459.67 * 5.0 / 9.0}
_WORDS: dict[str, str] = {
    "meter": "m", "metre": "m", "second": "s", "sec": "s", "minute": "min", "mins": "min", "hour": "h",
    "hrs": "hr", "day": "d", "year": "yr", "yrs": "yr", "gram": "g", "liter": "L", "litre": "L", "mole": "mol",
    "mols": "mol", "joule": "J", "watt": "W", "newton": "N", "coulomb": "C", "volt": "V", "ampere": "A",
    "amp": "A", "ohm": "Ω", "hertz": "Hz", "pascal": "Pa", "atmosphere": "atm", "calorie": "cal", "kelvin": "K",
    "degree": "°", "deg": "°", "radian": "rad", "revolution": "rev", "revs": "rev", "celsius": "°C",
    "fahrenheit": "°F", "percent": "%", "mile": "mi", "foot": "ft", "feet": "ft", "inch": "in", "inches": "in",
    "pound": "lb", "farad": "F", "tesla": "T", "becquerel": "Bq", "electronvolt": "eV", "horsepower": "hp",
}  # fmt: skip
_NOT_UNITS = {"Mg", "Cs", "Ca", "Na", "Hg", "Pb", "Pm", "Pt", "Ts", "Mm", "Ga", "Cd", "Md"}
_INCH = (0.0254, _dims(L=1))


def _symbol(token: str) -> Optional[tuple[float, tuple[int, ...]]]:
    """Factor to SI and dimensions of one unit symbol or word (prefixes resolved), else ``None``."""
    if token in _NOT_UNITS:
        return None
    if token in _SYMBOLS:
        return _SYMBOLS[token][:2]
    for prefix, scale in _PREFIXES.items():
        base = token[len(prefix):]
        if token.startswith(prefix) and base in _SYMBOLS and _SYMBOLS[base][2]:
            return (scale * _SYMBOLS[base][0], _SYMBOLS[base][1])
    word, scale, prefixed = token.lower(), 1.0, False
    for prefix, value in _WORD_PREFIXES.items():
        if word.startswith(prefix) and len(word) > len(prefix) + 2:
            word, scale, prefixed = word[len(prefix):], value, True
            break
    for candidate in (word, word[:-1] if word.endswith("s") else "", word[:-2] if word.endswith("es") else ""):
        symbol = _WORDS.get(candidate)
        if symbol == "in":
            return None if prefixed else _INCH
        if symbol is not None and (not prefixed or _SYMBOLS[symbol][2]):
            return (scale * _SYMBOLS[symbol][0], _SYMBOLS[symbol][1])
    found = re.fullmatch(r"([cdk]?)m([23])", token)
    if found:
        side = _symbol(found.group(1) + "m")
        return (side[0] ** int(found.group(2)), _dims(L=int(found.group(2)))) if side else None
    return None


def _is_count_word(token: str) -> bool:
    word = token.lower()
    return word in _COUNT_WORDS or word[:-1] in _COUNT_WORDS or word[:-2] in _COUNT_WORDS


_UNIT_REWRITES = (
    (r"\^\s*\{?\s*\\circ\s*\}?", "°", 0), (r"\\circ|\\degree|º", "°", 0), (r"\\mu\s*|μ", "µ", 0),
    (r"\\Omega|\\ohm", "Ω", 0), (r"\\AA|\\mathring\{A\}", "Å", 0), (r"\\cdot|·|⋅|\*|\\times", " ", 0),
    (r"²", "^2", 0), (r"³", "^3", 0), (r"⁻¹", "^-1", 0), (r"⁻²", "^-2", 0), (r"\\%", "%", 0), (r"[{}]", "", 0),
    (r"\\,|\\;|\\!|\\ ", " ", 0),
    (r"\b(?:ft|foot|feet)\s*[-.]?\s*(?:lbs?|lbf|pounds?)\b|\b(?:lbs?|lbf)\s*[-.]?\s*ft\b", "ftlbf", re.I),
    (r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", 0), (r"\bmm\s+Hg\b", "mmHg", 0), (r"°\s+(?=[CF]\b)", "°", 0),
    (r"\bdeg(?:rees?)?\s*(?:C\b|celsius\b)", "°C", re.I), (r"\bdeg(?:rees?)?\s*(?:F\b|fahrenheit\b)", "°F", re.I),
    (r"\b(?:degrees?\s+)?kelvins?\b", "K", re.I), (r"\s+per\s+", "/", re.I), (r"\s*\^\s*", "^", 0),
    (r"\s*/\s*", "/", 0),
)  # fmt: skip


def normalize_unit_text(unit: str) -> str:
    """A unit string with LaTeX degree, micro, ohm, products, superscripts and ``per`` rewritten to plain symbols."""
    text = unit
    for pattern, repl, flags in _UNIT_REWRITES:
        text = re.sub(pattern, repl, text, flags=flags)
    return re.sub(r"\s+", " ", text).strip()


def _unit_result(status: str, factor: float = 1.0, dims: tuple[int, ...] = _NONE, offset: float = 0.0,
                 descriptor: str = "") -> dict[str, Any]:  # fmt: skip
    return {"status": status, "factor": factor, "dims": dims, "offset": offset, "descriptor": descriptor}


def parse_unit(unit: str) -> dict[str, Any]:
    """``{"status", "factor", "dims", "offset", "descriptor"}`` of a unit string.

    ``status`` is ``none`` (empty), ``recognized`` (a product and quotient of known units, with any words outside
    a quotient kept as ``descriptor``: ``g NH3``, ``moles of Li2CO3``), ``descriptor`` (words only, no known unit:
    ``expected NPW``) or ``unrecognized`` (an unknown symbol in a quotient or power, or stray characters). A lone
    temperature carries its absolute ``offset``; inside a compound unit a temperature is a difference."""
    text = normalize_unit_text(unit)
    if not text:
        return _unit_result("none")
    if re.search(r"[^A-Za-z0-9µΩÅ°%\s/^\-()_.']", text):
        return _unit_result("unrecognized", descriptor=text)
    groups = text.replace("(", " ").replace(")", " ").split("/")
    factor, dims, known, descriptor, temperature = 1.0, [0] * len(_DIMENSIONS), [], [], []
    for index, group in enumerate(groups):
        sign = 1 if index == 0 else -1
        for word in group.split():
            found = _UNIT_TOKEN.fullmatch(word)
            if not found:
                return _unit_result("unrecognized", descriptor=text)
            token, power = found.group(1), int(found.group(2) or 1)
            resolved = _INCH if token == "in" and (len(groups) > 1 or text.strip() == word) else _symbol(token)
            if resolved is None and found.group(2) and len(token) <= 5:
                for cut in range(1, len(token)):
                    left, right = _symbol(token[:cut]), _symbol(token[cut:])
                    if left and right:
                        factor *= left[0] ** sign
                        dims = [d + sign * e for d, e in zip(dims, left[1])]
                        resolved = right
                        break
            if resolved is None:
                if _is_count_word(token) and not found.group(2):
                    known.append(token)
                    continue
                if len(groups) > 1 or found.group(2):
                    return _unit_result("unrecognized", descriptor=text)
                descriptor.append(token)
                continue
            known.append(token)
            if token in _TEMPERATURE_OFFSETS:
                temperature.append(token)
            factor *= resolved[0] ** (sign * power)
            dims = [d + sign * power * e for d, e in zip(dims, resolved[1])]
    if not known:
        return _unit_result("descriptor", descriptor=" ".join(descriptor))
    lone_temperature = len(known) == 1 and len(temperature) == 1 and len(groups) == 1 and "^" not in text
    offset = _TEMPERATURE_OFFSETS[temperature[0]] if lone_temperature else 0.0
    return _unit_result("recognized", factor, tuple(dims), offset, " ".join(descriptor))


def _clean_v2(text: str) -> str:
    text = text.replace("{,}", ",").replace("\\!", "")
    text = re.sub(r"\\(?:textbf|boldsymbol|mathbf|vec|overline|bar|hat)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(?:textbf|boldsymbol|mathbf|vec|overline|bar|hat)(?![a-z])", "", text)
    text = _clean(text)
    return re.sub(r"\s+", " ", text).strip()


def parse_quantity_v2(text: Optional[str]) -> Optional[dict[str, Any]]:
    """One number with an optional unit (``value``, ``unit``, ``sig_figs``, ``last_place``, ``exact``), else ``None``.

    Reads grouped thousands, decimals, ``a/b`` and ``\\frac``, ``e``-notation, ``×10^k`` (``\\times``, ``\\cdot``,
    ``·``, ``x``), a bare ``10^k`` and a ratio ``a:b``; a short leading label ending in ``of``, ``is`` or ``:`` and a
    leading ``about``/``approximately`` are dropped. Refuses magnitude words, inequality and ``±`` wording, and a
    unit holding another number."""
    if text is None or len(text) > MAX_ANSWER_CHARS:
        return None
    cleaned = text.strip().rstrip(".").strip()
    if not cleaned or _MAGNITUDE_WORDS.search(cleaned) or _INEQUALITY.search(cleaned):
        return None
    cleaned = re.sub(r"^(?:approximately|approx\.?|about|roughly|around)\s+", "", cleaned, flags=re.I)
    cleaned = _LABEL.sub("", cleaned, count=1)
    ratio = _RATIO.match(cleaned)
    if ratio:
        den = Fraction(ratio.group(2))
        if den == 0:
            return None
        return {"value": float(Fraction(ratio.group(1)) / den), "unit": "", "sig_figs": None, "last_place": None,
                "exact": True}  # fmt: skip
    found = _NUMBER_V2.match(cleaned)
    if not found:
        return None
    unit = found.group("unit").strip()
    if len(unit) > 40 or re.search(r"(?<![\^\w{(\-])[-+]?\d+(?:\.\d+)?(?![\w}])", unit):
        return None
    if re.search(r"\b(?:and|or)\b|[,;=]", unit):
        return None
    try:
        value = Fraction(1) if found.group("num") is None else Fraction(found.group("num").replace(",", ""))
        if found.group("den"):
            value /= Fraction(found.group("den"))
    except (ValueError, ZeroDivisionError):
        return None
    exponent_text = found.group("e1") or found.group("e2") or found.group("e3")
    exponent = int(exponent_text.replace(" ", "")) if exponent_text else 0
    if abs(exponent) > 400:
        return None
    value *= Fraction(10) ** exponent
    if found.group("sign") == "-":
        value = -value
    digits = (found.group("num") or "").replace(",", "")
    plain = bool(digits) and not found.group("den")
    return {
        "value": float(value), "unit": unit,
        "sig_figs": significant_figures(digits) if plain else None,
        "last_place": last_significant_place(digits) + exponent if plain else None,
        "exact": not plain,
    }  # fmt: skip


def _with_unit(quantity: dict[str, Any]) -> dict[str, Any]:
    return {**quantity, "parsed_unit": parse_unit(quantity["unit"])}


def answer_quantities(answer: str) -> tuple[list[dict[str, Any]], str]:
    """Each part's final chain quantity, with its parsed unit and the chain's other quantities, else a reason.

    Parts are split at ``;``, a comma that is not a thousands separator, and the words ``at``, ``and``, ``with``;
    chains at ``=``, ``≈``, ``\\approx``, ``\\sim`` and ``\\Rightarrow``. A part without digits (``at STP``) is
    skipped; a part with digits whose final segment is not one quantity fails the whole answer."""
    if answer is None or len(answer) > MAX_ANSWER_CHARS:
        return [], "answer_too_long"
    cleaned = _clean_v2(answer)
    found = []
    for part in (p for p in _PART_SPLIT.split(cleaned) if p and p.strip()):
        segments = [s.strip() for s in _CHAIN_SPLIT.split(part) if s.strip()]
        final = parse_quantity_v2(segments[-1]) if segments else None
        if final is None:
            if re.search(r"\d", part):
                return [], "unparseable_number"
            continue
        others = [q for q in (parse_quantity_v2(s) for s in segments[:-1]) if q is not None]
        found.append({**_with_unit(final), "chain": [_with_unit(q) for q in others]})
    return (found, "") if found else ([], "unparseable_number")


def problem_significant_figures(item: Mapping[str, Any]) -> Optional[int]:
    """The fewest significant figures among the decimals written in the problem (``6.0``, ``0.280``), else ``None``."""
    problem = str(item.get("problem") or item.get("question") or "")
    figures = [significant_figures(d) for d in _PROBLEM_DECIMAL.findall(problem)]
    return min(figures) if figures else None


def _half_unit(quantity: Mapping[str, Any]) -> float:
    place = quantity.get("last_place")
    return 0.0 if place is None else 0.5 * 10.0 ** place


def unit_text_key(unit: str) -> str:
    """A unit's text with LaTeX wrappers, thin spaces, braces and spacing removed: two units with equal keys are the
    same unit even when the conversion table does not know it (``mol\\,s^{-1}`` and ``mol s^-1``)."""
    text = re.sub(r"\\(?:mathrm|text|operatorname|mathit)\s*", "", str(unit))
    text = re.sub(r"\\[,;:! ]", " ", text)
    text = text.replace("{", "").replace("}", "").replace("\\cdot", " ").replace("·", " ")
    return re.sub(r"\s+", "", normalize_unit_text(text))


def _to_gold_unit(pred: Mapping[str, Any], gold: Mapping[str, Any]) -> tuple[Optional[list[tuple[float, float]]], str]:
    """Candidate ``(value, half_unit)`` pairs of the answer in the gold's unit, or ``None`` and a reason."""
    p_unit, g_unit = pred["parsed_unit"], gold["parsed_unit"]
    value, half = float(pred["value"]), _half_unit(pred)
    g_physical = g_unit["status"] == "recognized" and g_unit["dims"] != _NONE
    p_text, g_text = pred.get("unit") or "", gold.get("unit") or ""
    if p_unit["status"] != "recognized" and p_text and unit_text_key(p_text) == unit_text_key(g_text):
        return [(value, half)], "same_unit_text"
    if p_unit["status"] == "unrecognized" or (p_unit["status"] == "descriptor" and g_physical):
        return None, "unit_not_recognized"
    if p_unit["status"] in ("none", "descriptor"):
        candidates = [(value, half)]
        if g_unit["status"] == "recognized" and g_unit["factor"] == 0.01 and g_unit["dims"] == _NONE:
            candidates.append((value * 100.0, half * 100.0))
        return candidates, "unitless_answer"
    if g_unit["status"] != "recognized":
        candidates = [(value, half)]
        if p_unit["dims"] == _NONE and p_unit["factor"] != 1.0:
            candidates.append((value * p_unit["factor"], half * p_unit["factor"]))
        return candidates, "gold_without_unit"
    if p_unit["dims"] != g_unit["dims"]:
        return None, "incompatible_units"
    si = value * p_unit["factor"] + p_unit["offset"]
    return [((si - g_unit["offset"]) / g_unit["factor"], half * p_unit["factor"] / g_unit["factor"])], "converted"


def _chain_consistent(entry: Mapping[str, Any]) -> bool:
    """Every other quantity of the chain converts to the final one's unit and agrees with it (to either one's
    rounding or 1%)."""
    target = float(entry["value"])
    for link in entry["chain"]:
        converted, _ = _to_gold_unit(link, entry)
        if converted is None:
            return False
        slack = max(_half_unit(entry), converted[0][1], 0.01 * abs(target)) * 1.000001
        if not any(abs(v - target) <= slack for v, _ in converted):
            return False
    return True


def _select(entries: list[dict[str, Any]], gold: Mapping[str, Any]) -> tuple[Optional[dict[str, Any]], str]:
    """The one answer quantity to grade: the only one, or the only one of the gold's physical dimension."""
    if len(entries) == 1:
        return entries[0], ""
    g_unit = gold["parsed_unit"]
    if g_unit["status"] != "recognized" or g_unit["dims"] == _NONE:
        return None, "multiple_quantities"
    if any(e["parsed_unit"]["status"] != "recognized" for e in entries):
        return None, "multiple_quantities"
    same = [e for e in entries if e["parsed_unit"]["dims"] == g_unit["dims"]]
    return (same[0], "") if len(same) == 1 else (None, "multiple_quantities")


def compare_quantities(pred: Mapping[str, Any], gold: Mapping[str, Any], *, tolerance: Optional[float],
                       problem_figures: Optional[int], integer: bool = False) -> tuple[bool, str]:  # fmt: skip
    """Decision steps 3-5 for one answer quantity against the gold quantity (both carrying ``parsed_unit``)."""
    candidates, how = _to_gold_unit(pred, gold)
    if candidates is None:
        return False, how
    target, gold_half = float(gold["value"]), _half_unit(gold)
    if integer:
        hit = any(abs(v - target) <= 1e-9 * max(1.0, abs(target)) for v, _ in candidates)
        return hit, ("match" if hit else "mismatch")
    p_figs, g_figs = pred.get("sig_figs"), gold.get("sig_figs")
    for value, pred_half in candidates:
        if abs(value - target) <= 1e-12 * max(abs(target), 1e-300):
            return True, f"equal_{how}"
        if gold_half and abs(value - target) <= gold_half * (1 + 1e-9):
            return True, f"within_gold_precision_{how}"
        if pred_half and p_figs is not None and g_figs is not None and p_figs < g_figs:
            needed = max(2, g_figs - 1, problem_figures if problem_figures is not None else g_figs)
            if p_figs >= needed and abs(value - target) <= pred_half * (1 + 1e-9):
                return True, f"gold_rounds_to_answer_{how}"
        # Relative slack only: v1's absolute 1e-12 accepted any answer to a gold below about 1e-10.
        if tolerance is not None and abs(value - target) <= float(tolerance) * abs(target) * (1 + 1e-9):
            return True, f"within_declared_tolerance_{how}"
    return False, "outside_precision"


def _mcq_letter_v2(response: str, options: int) -> Optional[str]:
    letter = extract_option_letter(response, options)
    if letter is not None:
        return letter
    boxed = extract_boxed_answer(response)
    if boxed is None:
        return None
    found = re.fullmatch(r"\s*(?:[Oo]ption\s*)?\(?([A-J])\)?\s*[.)]?\s*", _clean_v2(boxed))
    if not found or "ABCDEFGHIJ".index(found.group(1)) >= options:
        return None
    return found.group(1)


def gold_quantity_v2(item: Mapping[str, Any]) -> dict[str, Any]:
    """The gold as one quantity with its parsed unit. Raises ``ValueError`` when it is not one number."""
    entries, _ = answer_quantities(str(item["gold"]))
    if len(entries) != 1:
        raise ValueError(f"item {item.get('id')!r} has a gold {item['gold']!r} that is not a single number")
    return entries[0]


def grade_numeric_v2(item: Mapping[str, Any], boxed: str) -> tuple[bool, str, str]:
    """``(correct, extracted, reason)`` of a boxed ``numeric`` or ``integer`` answer."""
    gold_text = str(item["gold"])
    gold = gold_quantity_v2(item)
    if normalize_math_answer(_clean_v2(boxed)) == normalize_math_answer(_clean_v2(gold_text)):
        return True, boxed, "exact"
    entries, reason = answer_quantities(boxed)
    if not entries:
        if gold["parsed_unit"]["status"] == "none" and active_math_grader_backend() == LOCKED_MATH_GRADER_BACKEND:
            if answers_match(_clean_v2(boxed), _clean_v2(gold_text)):
                return True, boxed, "symbolic"
        return False, boxed, reason
    chosen, reason = _select(entries, gold)
    if chosen is None:
        return False, boxed, reason
    if not _chain_consistent(chosen):
        return False, boxed, "inconsistent_chain"
    integer = item["answer_type"] == "integer"
    if integer and not float(chosen["value"]).is_integer():
        return False, boxed, "not_an_integer"
    tolerance = item.get("tolerance")
    matched, why = compare_quantities(chosen, gold, tolerance=None if tolerance is None else float(tolerance),
                                      problem_figures=problem_significant_figures(item), integer=integer)  # fmt: skip
    return matched, boxed, why


def verify_answer_v2(item: Mapping[str, Any], text: Optional[str]) -> dict[str, Any]:
    """Whether ``text`` (a full completion, thought included) answers ``item`` correctly, unit and precision aware.

    ``math`` and ``symbolic`` are graded exactly as by :func:`verify_answer_v1` (locked grader only); ``mcq`` also
    reads a boxed letter written ``(C)``, ``\\textbf{C}`` or ``Option C``; ``numeric`` and ``integer`` follow the
    decision order at the head of this section. Raises ``ValueError`` on an unknown answer type or a gold that is not
    one number."""
    answer_type = item.get("answer_type")
    if answer_type not in ANSWER_TYPES:
        raise ValueError(f"unknown answer_type {answer_type!r}; expected one of {ANSWER_TYPES}")
    if answer_type in ("math", "symbolic"):
        return verify_answer_v1(item, text)
    if not isinstance(text, str):
        return _result(False, None, "no_completion")
    if len(text) > MAX_COMPLETION_CHARS:
        return _result(False, None, "completion_too_long")
    if answer_type == "mcq":
        mode = split_thinking_response(text, True)
        if not mode.mode_compliant:
            return _result(False, None, "not_thinking_compliant")
        letter = _mcq_letter_v2(mode.response, len(item["options"]))
        if letter is None:
            return _result(False, None, "no_option_letter")
        return _result(letter == item["gold"], letter, "match" if letter == item["gold"] else "wrong_letter")
    answer = final_answer_text(text)
    if answer is None:
        return _result(False, None, "not_thinking_compliant")
    boxed = extract_boxed_answer(answer)
    if boxed is None:
        return _result(False, None, "no_boxed_answer")
    boxed = boxed.strip()
    if len(boxed) > MAX_ANSWER_CHARS:
        return _result(False, boxed[:MAX_ANSWER_CHARS], "answer_too_long")
    return _result(*grade_numeric_v2(item, boxed))


def _unit_present_v2(item: Mapping[str, Any], answer: str) -> bool:
    boxed = extract_boxed_answer(answer)
    if boxed is None:
        return False
    try:
        gold = gold_quantity_v2(item)
    except ValueError:
        return False
    entries, _ = answer_quantities(boxed)
    chosen = _select(entries, gold)[0] if entries else None
    if chosen is None:
        return False
    p_unit, g_unit = chosen["parsed_unit"], gold["parsed_unit"]
    return p_unit["status"] == "recognized" and g_unit["status"] == "recognized" and p_unit["dims"] == g_unit["dims"]


def trace_checks_v2(item: Mapping[str, Any], completion: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """:func:`trace_checks_v1` with one change: the gold's unit also counts as present when the boxed answer's
    quantity carries a recognized unit of the gold's dimension (``1.41 h`` for a gold in ``hr``)."""
    result = trace_checks_v1(item, completion)
    if "unit_missing_from_final_answer" not in result["heuristics"]:
        return result
    answer = final_answer_text(completion["text"])
    if answer is None or not _unit_present_v2(item, answer):
        return result
    heuristics = [h for h in result["heuristics"] if h != "unit_missing_from_final_answer"]
    reasons = [r for r in result["reasons"] if r != "unit_missing_from_final_answer"]
    return {**result, "ok": not reasons, "reasons": reasons, "heuristics": heuristics}


_IMPLEMENTATIONS = {"v1": (verify_answer_v1, trace_checks_v1), "v2": (verify_answer_v2, trace_checks_v2)}
_active = {"version": "v2"}


def verify_answer(item: Mapping[str, Any], text: Optional[str]) -> dict[str, Any]:
    """The active version's answer check: :func:`verify_answer_v2` unless :func:`verifier_version` selects v1."""
    return _IMPLEMENTATIONS[_active["version"]][0](item, text)


def trace_checks(item: Mapping[str, Any], completion: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """The active version's trace checks: :func:`trace_checks_v2` unless :func:`verifier_version` selects v1."""
    return _IMPLEMENTATIONS[_active["version"]][1](item, completion)


@contextlib.contextmanager
def verifier_version(version: str) -> Iterator[None]:
    """Within the block, :func:`verify_answer` and :func:`trace_checks` are the given version's (``v1``: Pilot 1's)."""
    if version not in VERIFIER_VERSIONS:
        raise ValueError(f"unknown verifier version {version!r}; expected one of {VERIFIER_VERSIONS}")
    previous, _active["version"] = _active["version"], version
    try:
        yield
    finally:
        _active["version"] = previous
