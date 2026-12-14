"""Pilot 2 acceptance: gold quarantine, origins, the easy cap and the registered denominator."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "edgethink"))

import wave_g2_yield as y  # noqa: E402


def _item(qid, stratum="stem", solution="", verified=None):
    item = {"id": qid, "stratum": stratum, "domain": stratum, "answer_type": "integer", "gold": "7",
            "reference_solution": {"text": solution, "model_generated": True}}
    if verified is not None:
        item["eligibility"] = {"gold_independently_verified": verified}
    return item


def _q(success, r1):
    return {"student_success": success, "round1_correct": r1}


def test_unscreened_stem_golds_are_quarantined_even_with_a_student_success():
    items = {"s1": _item("s1"), "s2": _item("s2")}
    rows = y.accept(items, {"s1": _q(True, 1), "s2": _q(True, 1)}, screen_agree={"s2"})
    assert rows["s1"]["origin"] == "quarantined_gold" and rows["s2"]["origin"] == "student"


def test_existing_solution_counts_only_when_its_own_final_answer_verifies():
    items = {"a": _item("a", solution="so the answer is \\boxed{7}"), "b": _item("b", solution="so it is 7.")}
    rows = y.accept(items, {"a": _q(False, 0), "b": _q(False, 0)}, screen_agree={"a", "b"})
    assert rows["a"]["origin"] == "existing_solution_model" and rows["b"]["origin"] == "rejected"


def test_math_gold_follows_the_source_verification_flag():
    items = {"m": _item("m", "math", verified=False), "n": _item("n", "math", verified=True)}
    rows = y.accept(items, {"m": _q(True, 2), "n": _q(True, 2)}, screen_agree=set())
    assert rows["m"]["origin"] == "quarantined_gold" and rows["n"]["origin"] == "student_easy"


def test_easy_cap_holds_easy_rows_to_a_quarter_of_the_accepted_rows():
    rows = {f"e{i}": {"origin": "student_easy"} for i in range(30)} | {f"h{i}": {"origin": "student"} for i in range(9)}
    cap = y.capped(rows)
    assert cap["total"] == 12 and len(cap["easy_kept"]) == 3 and len(cap["easy_dropped"]) == 27
