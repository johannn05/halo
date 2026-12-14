"""Wave G scoring: selection under the easy cap, audit stratification, denominators and teacher layout."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "edgethink"))

import wave_g_score as score  # noqa: E402


def _q(r1, success=True, stratum="math"):
    return {"round1_correct": r1, "student_success": success, "stratum": stratum, "domain": stratum}


def test_easy_questions_are_held_to_a_quarter_of_accepted_examples():
    questions = {f"e{i}": _q(2) for i in range(10)} | {f"h{i}": _q(1) for i in range(6)}
    selection = score.select_accepted(questions, teacher_accepted=["t0", "t1", "t2"])
    kept = len(selection["student_easy_kept"])
    assert kept == 3 and selection["total"] == 12
    assert kept / selection["total"] <= score.EASY_SHARE_CAP
    assert len(selection["student_easy_dropped"]) == 7


def test_easy_cap_order_is_fixed_by_the_salted_hash_not_by_input_order():
    questions = {f"e{i}": _q(2) for i in range(10)} | {f"h{i}": _q(0) for i in range(9)}
    reversed_questions = dict(reversed(list(questions.items())))
    assert score.select_accepted(questions)["student_easy_kept"] == score.select_accepted(reversed_questions)["student_easy_kept"]


def test_audit_sample_is_reproducible_and_includes_teacher_rows():
    selection = {"student_easy_kept": [f"e{i}" for i in range(5)], "student_hard": [f"h{i}" for i in range(40)],
                 "teacher": [f"t{i}" for i in range(4)]}
    first = score.audit_sample(selection)
    assert first == score.audit_sample(selection) and len(first) == 20
    assert sum(row["type"] == "B_teacher" for row in first) == 4


def test_rate_keeps_its_denominator():
    assert score.rate(3, 4) == {"n": 3, "of": 4, "rate": 0.75}
    assert score.rate(0, 0)["rate"] is None


def test_teacher_completion_is_laid_out_as_one_native_thought_block():
    completion = score.teacher_completion({"reasoning": "r", "answer": "\boxed{2}", "finish_reason": "stop",
                                           "usage": {"completion_tokens": 9}})
    assert completion["text"] == "<|channel>thought\nr<channel|>\boxed{2}"
    assert completion["truncated"] is False and completion["num_tokens"] == 9
