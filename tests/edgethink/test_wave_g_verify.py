"""Wave G verifier: answer checks per answer type, tolerance and unit handling, the no-eval guarantee, and the
trace checks."""

from __future__ import annotations

import builtins
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave_g_verify as verify  # noqa: E402

pytest.importorskip("sympy")


def text(answer: str, thought: str = "work it out") -> str:
    return f"<|channel>thought\n{thought}<channel|>{answer}"


def completion(answer: str, *, tokens: int = 100, finish: str = "stop", truncated: bool = False, thought: str = "work") -> dict:
    return {"text": text(answer, thought), "num_tokens": tokens, "finish_reason": finish, "truncated": truncated}


NUMERIC = {"id": "n", "stratum": "stem", "answer_type": "numeric", "gold": "13.3 atm", "tolerance": 0.01, "gold_unit": "atm"}
INTEGER = {"id": "i", "stratum": "stem", "answer_type": "integer", "gold": "32"}
SYMBOLIC = {"id": "s", "stratum": "stem", "answer_type": "symbolic", "gold": "v^2/g"}
MCQ = {"id": "c", "stratum": "stem", "answer_type": "mcq", "gold": "C", "options": ["w", "x", "y", "z"]}
MATH = {"id": "m", "stratum": "math", "answer_type": "math", "gold": "\\frac{1}{75}"}


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "value", "unit"),
    [
        ("13.3 atm", 13.3, "atm"),
        ("$12,672.96", 12672.96, ""),
        ("6.022e+23", 6.022e23, ""),
        ("2.5236 \\times 10^{-2} m^3/s", 0.025236, "m^3/s"),
        ("5/3 A", 5 / 3, "A"),
        ("\\frac{5}{3}", 5 / 3, ""),
        ("15\\%", 15.0, "%"),
        ("−4.2 \\text{ kJ}", -4.2, "kJ"),
    ],
)
def test_parse_quantity_reads_one_number_and_strips_the_unit(raw, value, unit):
    found = verify.parse_quantity(raw)
    assert found is not None and found["value"] == pytest.approx(value) and found["unit"] == unit


@pytest.mark.parametrize("raw", ["2 billion", "5 and 6 m", "x = 3, y = 4", "", "a" * 300, "about five"])
def test_parse_quantity_refuses_what_is_not_one_number(raw):
    assert verify.parse_quantity(raw) is None


def test_tolerance_is_one_percent_or_the_golds_rounding_whichever_is_wider():
    assert verify.numeric_tolerance(verify.parse_quantity("13.3 atm")) == pytest.approx(0.01)
    assert verify.numeric_tolerance(verify.parse_quantity("250 years")) == pytest.approx(0.02)
    assert verify.numeric_tolerance(verify.parse_quantity("4%")) == pytest.approx(0.125)
    assert verify.significant_figures("0.077") == 2 and verify.significant_figures("250") == 2


@pytest.mark.parametrize(
    ("answer", "correct"),
    [
        ("\\boxed{13.3 \\text{ atm}}", True),
        ("\\boxed{13.4}", True),  # 0.75% off: inside 1%
        ("\\boxed{13.6 atm}", False),  # 2.3% off
        ("\\boxed{1.33 \\times 10^{1}\\ \\mathrm{atm}}", True),
        ("The pressure is 13.3 atm.", False),
        ("\\boxed{about 13}", False),
    ],
)
def test_numeric_answers_compare_within_the_items_tolerance(answer, correct):
    assert verify.verify_answer(NUMERIC, text(answer))["correct"] is correct


def test_a_percent_gold_also_accepts_the_same_fraction():
    item = {**NUMERIC, "gold": "65%", "gold_unit": "%"}
    assert verify.verify_answer(item, text("\\boxed{65\\%}"))["correct"]
    assert verify.verify_answer(item, text("\\boxed{0.65}"))["correct"]
    assert not verify.verify_answer(item, text("\\boxed{0.65\\%}"))["correct"]


def test_integer_needs_exact_equality():
    assert verify.verify_answer(INTEGER, text("\\boxed{32}"))["correct"]
    assert verify.verify_answer(INTEGER, text("\\boxed{32 minutes}"))["correct"]
    assert not verify.verify_answer(INTEGER, text("\\boxed{32.2}"))["correct"]
    assert not verify.verify_answer(INTEGER, text("\\boxed{31}"))["correct"]


# ---------------------------------------------------------------------------
# Symbolic, multiple choice, math
# ---------------------------------------------------------------------------


def test_symbolic_answers_go_through_the_locked_grader():
    assert verify.verify_answer(SYMBOLIC, text("\\boxed{\\frac{v^2}{g}}"))["correct"]
    assert verify.verify_answer(SYMBOLIC, text("\\boxed{H = \\frac{v^{2}}{g}}"))["correct"]
    assert not verify.verify_answer(SYMBOLIC, text("\\boxed{\\frac{v^2}{2g}}"))["correct"]


def test_symbolic_grading_refuses_an_unlocked_backend(monkeypatch):
    monkeypatch.setattr(verify, "active_math_grader_backend", lambda: "math_verify")
    result = verify.verify_answer(SYMBOLIC, text("\\boxed{\\frac{v^2}{g}}"))
    assert result == {"correct": False, "extracted": "\\frac{v^2}{g}", "reason": "grader_backend_not_locked"}


def test_mcq_reads_the_frozen_letter():
    assert verify.verify_answer(MCQ, text("The answer is (C)"))["correct"]
    assert verify.verify_answer(MCQ, text("The answer is (A)"))["reason"] == "wrong_letter"
    assert verify.verify_answer(MCQ, text("The answer is (H)"))["extracted"] is None


def test_math_matches_the_wave_f_strict_reading():
    import wave_f_mining as mining

    for answer in ("\\boxed{\\frac{1}{75}}", "\\boxed{1/75}", "\\boxed{0.0133}", "1/75", "\\boxed{\\frac{2}{150}}"):
        ours = verify.verify_answer(MATH, text(answer))["correct"]
        theirs = mining.grade({"stratum": "math", "answer": MATH["gold"]}, {"text": text(answer)})["correct"]
        assert ours == theirs


def test_the_answer_is_read_only_after_one_thought_block():
    assert verify.verify_answer(MATH, "\\boxed{\\frac{1}{75}}")["reason"] == "not_thinking_compliant"
    doubled = text("\\boxed{\\frac{1}{75}}") + "<|channel>thought\nagain<channel|>\\boxed{1}"
    assert not verify.verify_answer(MATH, doubled)["correct"]


def test_unknown_answer_type_and_oversized_inputs():
    with pytest.raises(ValueError):
        verify.verify_answer({"answer_type": "essay"}, text("x"))
    assert verify.verify_answer(MATH, "x" * (verify.MAX_COMPLETION_CHARS + 1))["reason"] == "completion_too_long"
    assert verify.verify_answer(SYMBOLIC, text("\\boxed{" + "x+" * 150 + "x}"))["reason"] == "answer_too_long"
    assert verify.verify_answer(MATH, None)["reason"] == "no_completion"


def test_model_text_never_reaches_eval_or_exec(monkeypatch):
    payload = "__import__('os').system('echo pwned')"
    seen = []
    real_eval = builtins.eval

    def watching_eval(source, *args, **kwargs):
        seen.append(str(source))
        return real_eval(source, *args, **kwargs)

    monkeypatch.setattr(builtins, "eval", watching_eval)
    monkeypatch.setattr(builtins, "exec", lambda *a, **k: pytest.fail("exec was called"))
    for item in (NUMERIC, INTEGER, SYMBOLIC, MATH, MCQ):
        assert not verify.verify_answer(item, text(f"\\boxed{{{payload}}}"))["correct"]
    assert not any("__import__" in source or "system" in source for source in seen)


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------


def test_a_clean_trace_passes_and_long_final_answers_are_allowed():
    long_answer = " ".join(f"Step {i} adds {i * i}." for i in range(700)) + " So \\boxed{\\frac{1}{75}}."
    assert len(long_answer) > 2000
    result = verify.trace_checks(MATH, completion(long_answer, tokens=6000))
    assert result == {"ok": True, "reasons": [], "heuristics": [], "tokens": 6000}


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (completion("\\boxed{1}", truncated=True), "truncated"),
        (completion("\\boxed{1}", finish="length"), "truncated"),
        ({"text": "<|channel>thought\na<channel|>b<|channel>thought\nc<channel|>\\boxed{1}", "num_tokens": 9}, "not_exactly_one_thought_block"),
        ({"text": "<|channel>reasoning\na<channel|>\\boxed{1}", "num_tokens": 9}, "not_native_channel_structure"),
        (completion("\\boxed{1}<turn|>\n<|turn>model\nagain"), "duplicate_model_header"),
        (completion("\\boxed{1}", thought=" ".join(["the same sixteen words keep coming back again and again in this long loop now"] * 6)), "degenerate_loop"),
        (completion("I am not sure."), "no_final_answer_after_thought"),
        (completion("\\boxed{1}", tokens=6145), "over_token_cap"),
    ],
)
def test_each_hard_failure_is_reported(record, reason):
    result = verify.trace_checks(MATH, record)
    assert not result["ok"] and reason in result["reasons"]


def test_the_token_cap_follows_the_stratum():
    assert verify.trace_checks(MATH, completion("\\boxed{1}", tokens=5000))["ok"]
    stem = {**MATH, "stratum": "stem"}
    assert "over_token_cap" in verify.trace_checks(stem, completion("\\boxed{1}", tokens=5000))["reasons"]


def test_heuristics_flag_contradictory_boxes_and_missing_units():
    two = verify.trace_checks(MATH, completion("\\boxed{2}", thought="maybe \\boxed{3}"))
    assert two["heuristics"] == ["multiple_distinct_boxed_answers"] and not two["ok"]
    same = verify.trace_checks(MATH, completion("\\boxed{2}", thought="so \\boxed{2}"))
    assert same["ok"]
    unitless = verify.trace_checks(NUMERIC, completion("\\boxed{13.3}"))
    assert "unit_missing_from_final_answer" in unitless["heuristics"]
    assert verify.trace_checks(NUMERIC, completion("\\boxed{13.3 \\text{ atm}}"))["ok"]


def test_mcq_trace_needs_a_letter_and_no_box():
    assert verify.trace_checks(MCQ, completion("The answer is (C)"))["ok"]
    assert "no_final_answer_after_thought" in verify.trace_checks(MCQ, completion("No idea."))["reasons"]


# ---------------------------------------------------------------------------
# Version 2: units, precision, chains
# ---------------------------------------------------------------------------


def v2(item: dict, answer: str) -> dict:
    return verify.verify_answer_v2(item, text(f"\\boxed{{{answer}}}"))


def num(gold: str, tolerance=0.01, problem: str = "", answer_type: str = "numeric") -> dict:
    item = {"id": "x", "stratum": "stem", "answer_type": answer_type, "gold": gold, "problem": problem}
    return item | ({"tolerance": tolerance} if tolerance is not None else {})


@pytest.mark.parametrize(
    ("gold", "answer"),
    [
        ("0.051 L", "50.7\\ \\text{mL}"),
        ("375nm", "3.76\\times 10^{-7}\\ \\text{m} \\approx 376\\ \\text{nm}"),
        ("1.41 hr", "T \\approx 5078 \\text{ s} \\approx 84.6 \\text{ min} \\approx 1.41 \\text{ h}"),
        ("149.63 minutes", "1.50 \\times 10^2 \\text{ min} \\approx 149.6 \\text{ min}"),
        ("$42,480.04", "\\$42{,}472.03 \\text{ expected NPW}"),
        ("0.2340L", "234\\ \\text{mL}"),
        ("101.3 kPa", "1.000 atm"),
        ("760 mmHg", "1.000 atm"),
        ("4.184 kJ", "1000 cal"),
        ("1.602e-19 J", "1 eV"),
        ("745.7 W", "1.000 hp"),
        ("25 m/s", "90 km/h"),
        ("202 mM", "0.2037 \\, \\text{M}"),
        ("0.454 moles Na2S2O3", "0.455 \\text{ mol } Na_2S_2O_3"),
        ("4.037e23 atoms", "4.04\\times 10^{23}\\ \\text{chlorine atoms}"),
        ("300.0 K", "26.85 °C"),
        ("373.15 K", "100^{\\circ}\\text{C}"),
        ("1.88e-13 N m", "1.88 \\times 10^{-13} \\text{ N}\\cdot\\text{m}"),
        ("0.40 Wm^{-1}K^{-1}", "0.40 W/(m K)"),
        ("868587 ft-lb", "868587 \\text{ ft}\\cdot\\text{lb}"),
        ("143.67 m", "\\frac{431}{3}\\text{ m}\\approx 143.67\\text{ m}"),
        ("6.4e-4 m^3", "640 \\text{ cm}^3"),
        ("1.3e4 N/C", "1.3 · 10^4 N/C"),
        ("3.76e-7 m", "3.76 × 10^{−7} m"),
        ("1.0e-3 m", "10^{-3} m"),
        ("15%", "0.15"),
        ("0.15", "15\\%"),
        ("505.5 km/h", "505.5\\text{ km/h at a bearing of }075.6^\\circ"),
        ("573.4 km/h", "\\text{Speed} \\approx 573.37 \\text{ km/h}, \\text{ Bearing} \\approx 085.75^\\circ"),
    ],
)
def test_v2_accepts_unit_notation_and_chain_equivalents(gold, answer):
    result = v2(num(gold), answer)
    assert result["correct"], result


@pytest.mark.parametrize(
    ("gold", "answer", "reason"),
    [
        ("221.7 g", "3.0\\text{ moles of }Li_2CO_3", "incompatible_units"),  # same quantity, different dimension
        ("0.051 L", "0.051 kg", "incompatible_units"),  # same number, wrong dimension
        ("1.41 hr", "1.41 m", "incompatible_units"),
        ("0.051 L", "50.7 L", "outside_precision"),  # off by 10^3
        ("375 nm", "375 m", "outside_precision"),
        ("4.2 kJ", "4.2 J", "outside_precision"),
        ("5.0 m", "4.93 m", "outside_precision"),  # rounding beyond the gold's precision
        ("1.45", "-1.45", "outside_precision"),  # sign
        ("4.2 kJ", "-4.2 kJ", "outside_precision"),
        ("20 m", "20 furlongs", "unit_not_recognized"),
        ("300.0 K", "300.0 °C", "outside_precision"),  # absolute temperatures convert with their offset
        ("7 m", "5 m \\approx 7 m", "inconsistent_chain"),  # a hedge: the chain disagrees with itself
        ("5 m", "5 m \\approx 7 m", "inconsistent_chain"),  # a matching link is never picked from a chain
        ("3 m", "x = 3 m, y = 4 m", "multiple_quantities"),
        ("6 m", "5 and 6 m", "multiple_quantities"),
        ("5 m", "at least 5 m", "unparseable_number"),
        ("5.0 m", "5.0 \\pm 0.1 m", "unparseable_number"),
        ("1.138e-14", "1.19 \\times 10^{-14}", "outside_precision"),  # v1's absolute epsilon accepted this
    ],
)
def test_v2_rejects_superficially_similar_wrong_answers(gold, answer, reason):
    result = v2(num(gold), answer)
    assert not result["correct"] and result["reason"] == reason, result


def test_v1_accepted_any_answer_to_a_tiny_gold_and_v2_does_not():
    item = num("1.138e-14")
    assert verify.verify_answer_v1(item, text("\\boxed{6.9 \\times 10^{-15}}"))["correct"]
    assert not v2(item, "6.9 \\times 10^{-15}")["correct"]
    assert v2(item, "1.14 \\times 10^{-14}")["correct"]


def test_precision_rule_is_bounded_by_the_problem_and_the_gold():
    two_figures = "Two spheres attract with 3.0 nN at 25 cm."
    three_figures = "Two spheres attract with 3.00 nN at 25.0 cm."
    assert v2(num("1.68 kg", tolerance=None, problem=two_figures), "1.7 kg")["reason"].startswith("gold_rounds_to_answer")
    assert not v2(num("1.68 kg", tolerance=None, problem=three_figures), "1.7 kg")["correct"]
    assert not v2(num("1.68 kg", tolerance=None, problem=two_figures), "2 kg")["correct"]  # one figure is too coarse
    assert not v2(num("1.68 kg", tolerance=None), "1.7 kg")["correct"]  # problem precision unknown: gold's figures
    assert not v2(num("1.683 kg", tolerance=None, problem=two_figures), "1.7 kg")["correct"]  # two figures coarser
    assert v2(num("1.4", tolerance=None), "1.45")["reason"].startswith("within_gold_precision")  # boundary of 1.4 +/- 0.05
    assert not v2(num("1.4", tolerance=None), "1.46")["correct"]


def test_declared_tolerance_applies_only_when_the_item_declares_it():
    assert v2(num("13.3 atm", tolerance=0.01), "13.4 atm")["reason"].startswith("within_declared_tolerance")
    assert not v2(num("13.3 atm", tolerance=None), "13.4 atm")["correct"]
    assert not v2(num("13.3 atm", tolerance=0.01), "13.6 atm")["correct"]


def test_v2_integer_needs_exact_equality_after_parsing():
    item = num("1755800", tolerance=None, answer_type="integer")
    assert v2(item, "\\$1,755,800")["correct"]
    assert v2(item, "1{,}755{,}800")["correct"]
    assert not v2(item, "1755800.5")["correct"]
    assert not v2(item, "1755801")["correct"]


def test_v2_math_and_symbolic_stay_exact():
    for answer in ("\\boxed{0.0133}", "\\boxed{\\frac{1}{75}}", "\\boxed{1/75}"):
        assert verify.verify_answer_v2(MATH, text(answer)) == verify.verify_answer_v1(MATH, text(answer))
    assert not verify.verify_answer_v2(SYMBOLIC, text("\\boxed{\\frac{v^2}{2g}}"))["correct"]


def test_v2_mcq_reads_boxed_letter_variants_only_within_the_options():
    assert verify.verify_answer_v2(MCQ, text("\\boxed{(C)}"))["correct"]
    assert verify.verify_answer_v2(MCQ, text("\\boxed{\\textbf{C}}"))["correct"]
    assert verify.verify_answer_v2(MCQ, text("\\boxed{\\text{Option C}}"))["correct"]
    assert verify.verify_answer_v2(MCQ, text("\\boxed{(H)}"))["extracted"] is None
    assert not verify.verify_answer_v2(MCQ, text("\\boxed{c}"))["correct"]


@pytest.mark.parametrize(
    ("unit", "status", "factor"),
    [
        ("mL", "recognized", 1e-6),
        ("km/hr", "recognized", 1000 / 3600),
        ("J/(kg K)", "recognized", 1.0),
        ("g NH3", "recognized", 1e-3),
        ("expected NPW", "descriptor", 1.0),
        ("", "none", 1.0),
        ("frobs/s", "unrecognized", 1.0),
        ("revolutions per minute", "recognized", 2 * 3.141592653589793 / 60),
    ],
)
def test_parse_unit(unit, status, factor):
    parsed = verify.parse_unit(unit)
    assert parsed["status"] == status and parsed["factor"] == pytest.approx(factor)


def test_only_a_lone_temperature_carries_an_offset():
    assert verify.parse_unit("°C")["offset"] == pytest.approx(273.15)
    assert verify.parse_unit("J/(kg °C)")["offset"] == 0.0


@pytest.mark.parametrize(
    "answer",
    ["__import__('os').system('x')", "1e999999", "9" * 400, "{" * 150, "1/0 m", "10^{99999}", "\\frac{1}{0}"],
)
def test_v2_parsing_is_safe_on_hostile_text(answer, monkeypatch):
    monkeypatch.setattr(builtins, "exec", lambda *a, **k: pytest.fail("exec was called"))
    assert not v2(num("5 m"), answer)["correct"]


def test_verifier_version_switches_the_module_entry_points():
    item, answer = num("0.051 L"), text("\\boxed{50.7 mL}")
    assert verify.verify_answer(item, answer)["correct"]
    with verify.verifier_version("v1"):
        assert not verify.verify_answer(item, answer)["correct"]
    assert verify.verify_answer(item, answer)["correct"]
    with pytest.raises(ValueError):
        with verify.verifier_version("v3"):
            pass


def test_trace_v2_counts_an_equivalent_unit_as_present():
    item = {**num("1.41 hr"), "gold_unit": "hr"}
    record = completion("\\boxed{1.41 \\text{ h}}")
    assert "unit_missing_from_final_answer" in verify.trace_checks_v1(item, record)["reasons"]
    assert verify.trace_checks_v2(item, record)["ok"]
    assert "unit_missing_from_final_answer" in verify.trace_checks_v2(item, completion("\\boxed{1.41 m}"))["reasons"]


def _boxed(answer):
    return "<|channel>thought\nx<channel|>\\boxed{" + answer + "}"


def test_identical_unit_text_outside_the_table_is_the_same_unit():
    item = {"answer_type": "numeric", "gold": r"3.96\times10^{-4} mol s^{-1}", "problem": "x", "stratum": "stem",
            "domain": "chemistry"}
    assert verify.verify_answer(item, _boxed(r"3.96\times 10^{-4}\ \mathrm{mol\,s^{-1}}"))["correct"]
    assert not verify.verify_answer(item, _boxed(r"3.96\times 10^{-4}\ \mathrm{mol\,g^{-1}}"))["correct"]
    assert not verify.verify_answer(item, _boxed(r"3.96\times 10^{-3}\ \mathrm{mol\,s^{-1}}"))["correct"]


def test_unit_text_key_ignores_latex_wrappers_and_spacing_only():
    assert verify.unit_text_key(r"\mathrm{kJ\,mol^{-1}}") == verify.unit_text_key("kJ mol^{-1}")
    assert verify.unit_text_key("kJ mol^{-1}") != verify.unit_text_key("kcal mol^{-1}")
