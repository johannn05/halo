"""Prompt 20a data: the gold-mention screen, the per-problem selections, the oracle frontier, the two matched SFT
mixes and the provenance of their rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import datasets
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "edgethink"))
sys.path.insert(0, str(REPO))

import calibration_rows  # noqa: E402
import opd_traces  # noqa: E402
import sft_efficiency_data as data  # noqa: E402
import token_balanced_mix as mixer  # noqa: E402
from evaluation.gemma4_tokenizer import (  # noqa: E402
    GEMMA4_MODEL_ID,
    GEMMA4_MODEL_REVISION,
    LocalGemma4Tokenizer,
    completion_text,
)
from finalize_training_mix import train_template_text  # noqa: E402

THOUGHT = "<|channel>thought\nwork<channel|>"
FAIL = {"strict": False, "valid": True, "truncated": False}


def _rollout(text, tokens, strict=True, valid=True, truncated=False):
    return {"text": text, "tokens": tokens, "strict": strict, "valid": valid, "truncated": truncated}


def _write(tmp_path, problems):
    """``groups.jsonl`` and ``grades.jsonl`` of ``(group, answer, teacher, eight rollouts)``."""
    groups, grades = [], []
    for group, answer, teacher, rollouts in problems:
        groups.append({"id": group, "prompt": f"q {group}", "answer": answer,
                       "messages": [{"role": "user", "content": f"Question {group}?"}],
                       "completions": [{"text": r["text"], "num_tokens": r["tokens"], "truncated": r["truncated"]}
                                       for r in rollouts]})  # fmt: skip
        grades += [{"id": f"{group}/g{k}", "group": group, "teacher": teacher, "num_tokens": r["tokens"],
                    "truncated": r["truncated"], "valid_format": r["valid"], "correct_strict": r["strict"]}
                   for k, r in enumerate(rollouts)]  # fmt: skip
    opd_traces.write_jsonl(tmp_path / "groups.jsonl", groups)
    opd_traces.write_jsonl(tmp_path / "grades.jsonl", grades)
    return tmp_path / "groups.jsonl", tmp_path / "grades.jsonl"


def _failures(count, text=THOUGHT + "no idea"):
    return [_rollout(text, 900, **FAIL) for _ in range(count)]


def _problems():
    return [
        # two usable rollouts with the same text: one distinct, no spread
        ("p/a", "12", "correct", [_rollout(THOUGHT + "\\boxed{12}", 300)] * 2 + _failures(6)),
        # two distinct usable rollouts 1,200 tokens apart
        ("p/b", "7", "incorrect", [_rollout(THOUGHT + "so \\boxed{7}", 1600), _rollout(THOUGHT + "\\boxed{7}", 400)]
         + _failures(6)),
        # nothing usable; one failure names the gold answer early, then rambles on
        ("p/c", "9", "correct", [_rollout(THOUGHT + "\\boxed{9} " + "x" * 200 + " Wait, \\boxed{8}", 900, **FAIL)]
         + _failures(7)),
    ]  # fmt: skip


def test_the_gold_answer_is_found_boxed_or_standing_alone_and_never_inside_another_number():
    assert data.gold_mentions("x = 15, 2.5, 5.25 and 5.", "5")[0][0] == len("x = 15, 2.5, 5.25 and ")
    assert data.gold_mentions("x = 15 or 25", "5") == []
    text = "first 1/75 then \\boxed{\\dfrac{1}{75}}"
    assert data.gold_mentions(text, "\\frac{1}{75}") == [(text.index("\\boxed"), len(text))]
    early = data.text_features("\\boxed{3} " + "y" * 50, "3")
    late = data.text_features("y" * 50 + " \\boxed{3}", "3")
    assert early["early_mention"] and early["first_mention"] == 0 and not late["early_mention"]
    hesitant = data.text_features("it is 3. Wait, let me double-check", "3")
    assert hesitant["markers"] == 2 and hesitant["markers_after_mention"] == 2


def test_the_selections_take_usable_rollouts_and_break_ties_by_index():
    rows = [{"k": k, "usable": k in (1, 3, 5), "num_tokens": n} for k, n in enumerate([10, 50, 5, 50, 9, 80, 1, 1])]
    assert data.shortest_natural(rows) == 1 and data.longest_correct(rows) == 5
    picks = {data.random_correct(f"g{i}", rows) for i in range(40)}
    assert picks == {1, 3, 5} and data.random_correct("g0", rows) == data.random_correct("g0", rows)
    assert data.random_correct("g", [{**r, "usable": False} for r in rows]) is None
    assert [data.difficulty(n) for n in (0, 2, 3, 7, 8)] == ["none", "few", "some", "most", "all"]


def test_the_frontier_counts_problems_budgets_and_screened_failures(tmp_path):
    groups, grades = _write(tmp_path, _problems())
    report = data.build_frontier(groups, grades, tmp_path / "frontier.json", check_sha=False)
    assert report["problems"] == {"with_a_usable_rollout": 2, "with_two_distinct_usable_rollouts": 1,
                                  "usable_length_spread": {">=512": 1, ">=1024": 1}}  # fmt: skip
    oracle = report["oracle"]
    assert oracle["label"] == data.ORACLE_LABEL
    assert oracle["overall"]["oracle_pass_at_8"] == pytest.approx(2 / 3)
    assert oracle["overall"]["oracle_A@512"] == pytest.approx(2 / 3)
    assert oracle["by_teacher"]["incorrect"]["oracle_A@512"] == 1.0
    assert oracle["by_difficulty"]["few"]["problems"] == 2 and oracle["by_difficulty"]["none"]["problems"] == 1
    assert report["lengths_in_tokens"]["shortest_natural"]["mean"] == 350
    assert report["screening"]["with_an_early_gold_mention"] == 1
    assert report["screening"]["of_them_with_a_hesitation_marker_after_the_mention"] == 1
    with pytest.raises(ValueError, match="differs from the recorded"):
        data.build_frontier(groups, grades, tmp_path / "frontier.json")


def test_the_grades_must_hold_eight_rollouts_per_group(tmp_path):
    groups, grades = _write(tmp_path, _problems())
    lines = grades.read_text(encoding="utf-8").splitlines()
    grades.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 0-7"):
        data.load_rollouts(grades)


def _stored(i, category, thinking=True):
    messages = ([{"role": "system", "content": "__EDGETHINK_NO_THINK__"}] if not thinking else []) + [
        {"role": "user", "content": f"general question {i}"}, {"role": "assistant", "content": f"a{i}"}]
    return {"id": f"{category}/{i}/{'on' if thinking else 'off'}", "category": category, "source": "teacher",
            "messages": json.dumps(messages), "tools": None}


def _source(tmp_path):
    source = tmp_path / "mix"
    rows = [_stored(i, "math") for i in range(5)] + [_stored(i, "general_qa", i % 2 == 0) for i in range(40)]
    stats = [{"id": r["id"], "supervised_tokens": 10} for r in rows]
    held = [_stored(100, "general_qa"), {**_stored(5, "math"), "id": "train_math/5/s0"}]
    for name, items in (("mix.jsonl", rows), ("row_stats.jsonl", stats), ("heldout.jsonl", held)):
        opd_traces.write_jsonl(source / name, items)
    return source, held


def test_the_two_arms_share_problems_general_rows_and_test_and_differ_only_in_the_rollout(tmp_path, monkeypatch):
    problems = [*_problems(), ("p/d", "4", "correct", [_rollout(THOUGHT + "UNRENDERABLE \\boxed{4}", 500)]
                               + _failures(7))]  # fmt: skip
    groups, grades = _write(tmp_path, problems)
    source, held = _source(tmp_path)
    opd_traces.write_jsonl(tmp_path / "eval.jsonl", [{"prompt": "an evaluation prompt nobody trains on"}])
    monkeypatch.setattr(calibration_rows, "RETENTION_REQUESTS", tmp_path / "eval.jsonl")
    monkeypatch.setattr(data, "generated_roundtrips", lambda tok, messages, text, **kw: "UNRENDERABLE" not in text)
    report = data.build_mixes(tmp_path / "out", groups_path=groups, grades_path=grades, source=source, prompt19=None,
                              general_share=0.5, tokenizer=object(), template="t", check_sha=False)  # fmt: skip
    assert report["cohort"]["problems_with_a_usable_rollout"] == 3 and report["cohort"]["problems"] == 2
    assert report["cohort"]["dropped_from_both_arms"] == {"does not render back to its text": 1}
    loaded = {arm: datasets.load_from_disk(str(tmp_path / "out" / arm / "dataset")) for arm in data.ARMS}
    math = {arm: sorted(r["id"] for r in d["train"] if r["category"] == "math") for arm, d in loaded.items()}
    assert math["shortest_natural_sft"] == ["sft20a/p/a/g0", "sft20a/p/b/g1"]
    assert {data.row_problem(i) for i in math["random_correct_sft"]} == {"p/a", "p/b"}
    general = [{r["id"] for r in d["train"] if r["category"] != "math"} for d in loaded.values()]
    assert general[0] == general[1] and len(general[0]) == report["general"]["rows"] > 0
    assert all([r["id"] for r in d["test"]] == [r["id"] for r in held] for d in loaded.values())
    row = next(r for r in loaded["shortest_natural_sft"]["train"] if r["id"] == "sft20a/p/b/g1")
    expected = {"role": "assistant", "content": "\\boxed{7}", "reasoning_content": "work"}
    assert json.loads(row["messages"])[-1] == expected
    assert report["arms"]["shortest_natural_sft"]["math_completion_tokens"] == 300 + 400


def test_a_math_problem_that_is_held_out_is_refused(tmp_path, monkeypatch):
    _, held = _source(tmp_path)
    opd_traces.write_jsonl(tmp_path / "eval.jsonl", [{"prompt": "unrelated"}])
    monkeypatch.setattr(calibration_rows, "RETENTION_REQUESTS", tmp_path / "eval.jsonl")
    row = data._math_row("train_math/5", 0, [{"role": "user", "content": "Question five?"}], THOUGHT + "1", "x")
    with pytest.raises(ValueError, match="held_out_problems': 1"):
        data.overlap_checks([row], held)


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return LocalGemma4Tokenizer.from_pretrained(GEMMA4_MODEL_ID, GEMMA4_MODEL_REVISION, local_files_only=True)
    except Exception:
        pytest.skip("google/gemma-4-E4B-it's tokenizer.json and chat_template.jinja are not in the local cache")


def test_a_math_row_supervises_exactly_its_rollout_and_an_empty_turn_is_found(tokenizer):
    template = train_template_text()
    tokens = mixer.Gemma4MaskTokens.from_tokenizer(tokenizer)
    text = THOUGHT + "The answer is \\boxed{7}."
    row = data._math_row("p/b", 1, [{"role": "user", "content": "What is 3 + 4?"}], text, "shortest_natural")
    record = data.row_provenance(row, tokenizer, template, tokens)
    assert record["problems"] == [] and record["empty_turns"] == 0 and record["thinking"] == "on"
    assert record["supervised"] == len(tokenizer.encode(completion_text(text)))
    empty = {**row, "messages": json.dumps([{"role": "user", "content": "q"}, {"role": "assistant", "content": ""}])}
    assert data.row_provenance(empty, tokenizer, template, tokens)["empty_turns"] == 1


def test_an_arm_counts_long_rows_token_shares_and_exposure():
    rows = [{"id": "sft20a/p/a/g0", "category": "math", "thinking": "on", "rendered": 9000, "supervised": 600,
             "problems": [], "empty_turns": 0, "thoughts": 1},
            {"id": "sft20a/p/b/g1", "category": "math", "thinking": "on", "rendered": 10000, "supervised": 300,
             "problems": [], "empty_turns": 0, "thoughts": 1},
            {"id": "g/1", "category": "general_qa", "thinking": "off", "rendered": 200, "supervised": 100,
             "problems": ["supervision does not end on <turn|>"], "empty_turns": 1, "thoughts": 1},
            {"id": "g/2", "category": "tool_calling", "thinking": "on", "rendered": 100, "supervised": 50,
             "problems": [], "empty_turns": 0, "thoughts": 1}]  # fmt: skip
    summary = data.arm_provenance(rows, {"g/1": 99, "g/2": 51})
    assert summary["rows_over_max_length"]["8192"] == {"rows": 2, "math_rows": 2, "supervised_tokens": 900}
    assert summary["rows_over_max_length"]["9216"]["rows"] == 1
    assert summary["math_token_share"] == pytest.approx(0.9 / 1.05)
    assert summary["thinking"]["off"]["token_share"] == pytest.approx(0.1 / 1.05)
    assert summary["structural_mismatches"] == 1 and summary["empty_turns"] == 1
    assert summary["general_rows_whose_supervised_count_differs_from_row_stats"] == 2
    assert summary["general_rows_off_row_stats_by_other_than_one_token_per_thought"] == 1      # g/1: 100 != 98
    exposure = summary["exposure_at_8_rows_per_step"]
    assert exposure["500_steps"]["epochs"] == pytest.approx(4000 / 4)
    assert exposure["1000_steps"]["epochs_if_rows_over_8192_are_dropped"] == 4000
    assert summary["unique_math_problems"] == 2
