"""Wave G re-scoring: both verifier versions through the unchanged scorer, the quarantine kept out of the primary
denominator, changed verdicts, and the agreement counts against hand labels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave_g_rescore as rescore  # noqa: E402

pytest.importorskip("sympy")


def _text(answer: str) -> str:
    return f"<|channel>thought\nwork<channel|>\\boxed{{{answer}}}"


def _record(qid: str, k: int, answer: str) -> dict:
    return {"id": f"{qid}#a{k}", "text": _text(answer), "num_tokens": 50, "finish_reason": "stop", "truncated": False}


ITEMS = {
    "vol": {"id": "vol", "stratum": "stem", "domain": "chemistry", "answer_type": "numeric", "gold": "0.051 L",
            "gold_unit": "L", "tolerance": 0.01},
    "bad": {"id": "bad", "stratum": "stem", "domain": "physics", "answer_type": "numeric", "gold": "110 hp",
            "gold_unit": "hp", "tolerance": 0.045455},
    "m": {"id": "m", "stratum": "math", "domain": "math", "answer_type": "math", "gold": "2"},
}  # fmt: skip
RECORDS = {"round1": [_record("vol", 0, "50.7 mL"), _record("vol", 1, "0.051 L"), _record("bad", 0, "197 hp"),
                      _record("bad", 1, "197 hp"), _record("m", 0, "2"), _record("m", 1, "3")]}  # fmt: skip
TEACHER = [{"id": "bad", "reasoning": "r", "answer": "\\boxed{197 hp}", "finish_reason": "stop",
            "usage": {"completion_tokens": 9}}]  # fmt: skip


def test_v2_recognizes_the_unit_equivalent_and_v1_does_not():
    v1 = rescore.score_version("v1", ITEMS, RECORDS, TEACHER)
    v2 = rescore.score_version("v2", ITEMS, RECORDS, TEACHER)
    assert v1["summary"]["chemistry"]["round1_attempt_accuracy"]["n"] == 1
    assert v2["summary"]["chemistry"]["round1_attempt_accuracy"]["n"] == 2
    changes = rescore.attempt_changes(v1, v2, ITEMS, {})
    assert [c["id"] for c in changes["newly_correct"]] == ["vol#a0"] and changes["newly_incorrect"] == []


def test_quarantine_leaves_only_the_conditional_denominator():
    primary = rescore.score_version("v2", ITEMS, RECORDS, TEACHER)
    conditional = rescore.score_version("v2", ITEMS, RECORDS, TEACHER, frozenset({"bad"}))
    assert primary["questions"] == 3 and primary["summary"]["all"]["round1_pass_at_2"]["of"] == 3
    assert conditional["questions"] == 2 and conditional["summary"]["all"]["round1_pass_at_2"]["of"] == 2
    assert conditional["teacher"]["requested"] == 0 and primary["teacher"]["requested"] == 1


def test_agreement_counts_false_accepts_and_false_rejects():
    items = {"vol": ITEMS["vol"]}
    records = {"vol#a0": _record("vol", 0, "50.7 mL"), "vol#a1": _record("vol", 1, "50.7 L"),
               "vol#a2": _record("vol", 2, "0.051 kg")}  # fmt: skip
    cases = [{"case_id": "vol#a0", "item_id": "vol", "label": "correct"},
             {"case_id": "vol#a1", "item_id": "vol", "label": "incorrect"},
             {"case_id": "vol#a2", "item_id": "vol", "label": "incorrect"}]  # fmt: skip
    v1 = rescore.agreement(cases, items, records, "v1")
    v2 = rescore.agreement(cases, items, records, "v2")
    assert v1["false_rejects"] == ["vol#a0"] and v1["false_accepts"] == ["vol#a2"]  # v1 strips units
    assert v2["false_rejects"] == [] and v2["false_accepts"] == [] and v2["agreement"]["rate"] == 1.0


def test_development_expectations_skip_ambiguous_cases():
    cases = [{"id": "vol", "answer": "50.7 mL", "expected": "accept"},
             {"id": "bad", "answer": "197 hp", "expected": "reject_against_original_gold"},
             {"id": "m", "answer": "3", "expected": "excluded"}]  # fmt: skip
    assert rescore.development(cases, ITEMS, "v2")["meets_expectation"] == {"n": 2, "of": 2, "rate": 1.0}
    assert rescore.development(cases, ITEMS, "v1")["missed"] == ["vol"]


@pytest.mark.skipif(not (rescore.RUN_DIR / "round1.completions.jsonl").is_file() or not rescore.ORIGINAL_YIELD.is_file(),
                    reason="Pilot 1 run artifacts are not present here")  # fmt: skip
def test_v1_reproduces_pilot_1s_recorded_numbers(tmp_path):
    out = tmp_path / "rescore.json"
    assert rescore.main(["pilot1", "--out", str(out)]) == 0
    body = json.loads(out.read_text(encoding="utf-8"))
    assert all(body["v1_reproduces_original"].values()) and body["v1_reproduces_original"]
    assert body["primary_all_180"]["v1_original"]["accepted_after_easy_cap"]["total"] == 53
    assert body["conditional_excluding_quarantine"]["questions"] == 180 - len(body["quarantined"])
