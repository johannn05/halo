"""Prompt 20a ECN pilot, local stages: the strata, the candidate cut, the seeded draw, the review pack, the SMPO
pairs and the report that records Baseten as blocked."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "edgethink"))
sys.path.insert(0, str(REPO))

import ecn_pilot  # noqa: E402
import opd_traces  # noqa: E402

THOUGHT = "<|channel>thought\nwork<channel|>"
A, B, C, D, E = ecn_pilot.STRATA


def _rollout(**overrides):
    base = {"num_tokens": 1000, "usable": True, "correct_strict": True, "early_mention": False, "markers": 0,
            "markers_after_mention": 0, "first_mention": None}  # fmt: skip
    return {**base, **overrides}


def test_each_stratum_takes_the_rollouts_its_rule_names():
    assert ecn_pilot.strata_of(_rollout(num_tokens=3000, markers=2), 5, "7") == [A]
    assert ecn_pilot.strata_of(_rollout(num_tokens=3000, early_mention=True), 2, "7") == [A, E]
    assert ecn_pilot.strata_of(_rollout(num_tokens=3000), 5, "7") == []
    failed = _rollout(usable=False, correct_strict=False, early_mention=True, markers_after_mention=1, first_mention=4)
    assert ecn_pilot.strata_of(failed, 0, "7") == [B, C]
    assert ecn_pilot.strata_of(failed, 0, "\\frac{1}{2}") == [B]                    # not a numeric gold answer
    assert ecn_pilot.strata_of({**failed, "markers_after_mention": 0}, 0, "x") == []
    assert ecn_pilot.strata_of(_rollout(num_tokens=1499), 8, "7") == [D]
    assert ecn_pilot.strata_of(_rollout(num_tokens=1500), 8, "7") == []


def test_the_cut_ends_the_sentence_or_line_of_the_first_mention():
    text = "So x is 5.5 here. Then we check again."
    mention_end = text.index("5.5") + 3
    assert text[: ecn_pilot.candidate_cut(text, mention_end)] == "So x is 5.5 here."
    lines = "We get \\boxed{4}\nWait, maybe not."
    assert lines[: ecn_pilot.candidate_cut(lines, lines.index("}") + 1)] == "We get \\boxed{4}"
    assert ecn_pilot.candidate_cut("the answer is 4", 15) == 15
    assert ecn_pilot.candidate_cut("no mention", None) is None


def test_the_draw_is_seeded_capped_and_takes_a_rollout_once():
    members = {A: [f"r{i}" for i in range(50)], B: [f"r{i}" for i in range(40, 60)], C: ["r1"], D: [], E: ["x"]}
    drawn = ecn_pilot.draw_candidates(members, per_stratum=10, seed=1)
    assert drawn == ecn_pilot.draw_candidates(members, per_stratum=10, seed=1)
    assert drawn != ecn_pilot.draw_candidates(members, per_stratum=10, seed=2)
    assert [len(drawn[s]) for s in ecn_pilot.STRATA] == [10, 10, 1 - ("r1" in drawn[A]), 0, 1]
    every = [row_id for ids in drawn.values() for row_id in ids]
    assert len(every) == len(set(every))


def _scanned(k, tokens, text_id, usable=True, empty=False):
    return {"k": k, "num_tokens": tokens, "usable": usable, "empty_content": empty, "text_sha256": text_id,
            "teacher": "correct"}  # fmt: skip


def test_pairs_put_the_shortest_answer_against_the_longest_and_keep_wide_gaps():
    rollouts = {
        "p/wide": [_scanned(0, 900, "a"), _scanned(1, 300, "b"), _scanned(2, 5000, "c", empty=True),
                   _scanned(3, 9000, "d", usable=False)],
        "p/narrow": [_scanned(0, 500, "a"), _scanned(1, 700, "b")],
        "p/same": [_scanned(0, 300, "a"), _scanned(1, 2000, "a")],
    }  # fmt: skip
    pairs, gaps = ecn_pilot.smpo_pairs(rollouts, min_gap=512)
    assert pairs == [{"group": "p/wide", "teacher": "correct", "chosen_k": 1, "rejected_k": 0, "chosen_tokens": 300,
                      "rejected_tokens": 900, "gap_tokens": 600}]  # fmt: skip
    assert gaps["problems_with_two_distinct_answered_usable_rollouts"] == 2
    assert gaps["pairs_with_gap_at_least"] == {"256": 1, "512": 1, "1024": 0, "2048": 0}


def test_pair_rows_hold_halo_preference_columns_and_drop_unrenderable_replies(monkeypatch):
    monkeypatch.setattr(ecn_pilot, "generated_roundtrips", lambda tok, m, text, **kw: "BAD" not in text)
    pairs = [{"group": g, "teacher": "correct", "chosen_k": 1, "rejected_k": 0, "chosen_tokens": 3,
              "rejected_tokens": 900, "gap_tokens": 897} for g in ("p/1", "p/2")]  # fmt: skip
    meta = {g: {"messages": [{"role": "user", "content": f"Q {g}"}]} for g in ("p/1", "p/2")}
    texts = {("p/1", 1): THOUGHT + "4", ("p/1", 0): THOUGHT + "long 4", ("p/2", 1): "x", ("p/2", 0): "BAD"}
    rows, failed = ecn_pilot.pair_rows(pairs, meta, texts, tokenizer=None, template="t")
    assert failed == 1 and len(rows) == 1
    assert rows[0]["prompt"] == [{"role": "user", "content": "Q p/1"}]
    assert rows[0]["chosen"] == [{"role": "assistant", "content": "4", "reasoning_content": "work"}]
    assert rows[0]["rejected"][0]["content"] == "long 4" and rows[0]["chosen_id"] == "p/1/g1"


def test_the_review_pack_elides_long_prefixes_and_asks_a_verdict_per_trace():
    text = "a" * 3000 + " so \\boxed{7}. Then more text."
    cut = text.index("7}.") + 3
    candidates = [{"id": f"p/{s}/g0", "stratum": s, "gold": "7", "num_tokens": 900, "usable": True,
                   "truncated": False, "teacher": "correct", "first_mention_char": 3004,
                   "candidate_cut_char": cut if s != D else None} for s in ecn_pilot.STRATA]  # fmt: skip
    pack = ecn_pilot.review_pack(candidates, {c["id"]: text for c in candidates})
    assert pack.count("Reviewer verdict: ___") == 5 and "No auditor model ran" in pack
    assert f"[... {cut - 2000:,} characters elided ...]" in pack and "Then more text." in pack
    assert "No gold mention: no cut." in pack and ecn_pilot.CUT_LABEL in pack


def test_the_run_records_baseten_as_blocked_and_builds_no_ecn_mix(tmp_path, monkeypatch):
    groups, grades = [], []
    for g in range(4):
        texts = [THOUGHT + "\\boxed{7}" + " step" * (40 * k) for k in range(8)]
        tokens = [300 + 700 * k for k in range(8)]
        groups.append({"id": f"p/{g}", "answer": "7", "messages": [{"role": "user", "content": "Q"}],
                       "completions": [{"text": t, "num_tokens": n, "truncated": False}
                                       for t, n in zip(texts, tokens)]})  # fmt: skip
        grades += [{"id": f"p/{g}/g{k}", "group": f"p/{g}", "teacher": "correct", "num_tokens": tokens[k],
                    "truncated": False, "valid_format": True, "correct_strict": k < 2 + g}
                   for k in range(8)]  # fmt: skip
    opd_traces.write_jsonl(tmp_path / "groups.jsonl", groups)
    opd_traces.write_jsonl(tmp_path / "grades.jsonl", grades)
    monkeypatch.setattr(ecn_pilot, "generated_roundtrips", lambda *a, **k: True)
    report = ecn_pilot.run(tmp_path / "logs", tmp_path / "out", groups_path=tmp_path / "groups.jsonl",
                           grades_path=tmp_path / "grades.jsonl", tokenizer=object(), template="t",
                           check_sha=False)  # fmt: skip
    assert report["baseten"] == ecn_pilot.BASETEN and report["baseten"]["spent_usd"] == 0
    assert set(report["not_built"]) == {"ecn_pruned_sft", "rescued_abandoned_correct"}
    assert report["smpo_pairs"]["pairs"] == 4 == len((tmp_path / "out" / "smpo_pairs.jsonl").read_text().splitlines())
    candidates = [json.loads(line) for line in (tmp_path / "logs" / "ecn_candidates_150.jsonl").open()]
    assert all(c["cut_label"] == ecn_pilot.CUT_LABEL for c in candidates)
    assert sum(report["candidates"]["drawn"].values()) == len(candidates) > 0
    assert (tmp_path / "logs" / "ecn_manual_audit_30.md").exists()
    with pytest.raises(ValueError, match="differs from the recorded"):
        ecn_pilot.run(tmp_path / "logs", tmp_path / "out", groups_path=tmp_path / "groups.jsonl",
                      grades_path=tmp_path / "grades.jsonl", tokenizer=object(), template="t")  # fmt: skip
