"""Wave G candidate text policy on synthetic rows: one schema each (pool item, mcq item, ``texts``, ``messages``),
every fail-closed reason, ids, and ``text_sha256`` verification against the pool's own hash."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave_g_candidates as policy  # noqa: E402
import wave_g_pool  # noqa: E402

STEM = "Which dummy gadget spins fastest on a frictionless table?"
OPTIONS = ["the red one", "the blue one", "the green one", "the grey one"]
RAW_MCQ = STEM + "\nA. the red one\nB. the blue one\nC. the green one\nD. the grey one"
PROBLEM = "Compute the dummy sum of 17 and 25."


def mcq(**extra):
    return {"id": "m/1", "answer_type": "mcq", "question": STEM, "options": list(OPTIONS), "gold": "C", **extra}


def test_problem_item_reads_problem_only():
    row = {"id": "p/1", "answer_type": "numeric", "problem": PROBLEM, "gold": "42", "question": None}
    assert policy.extract_texts(row) == [PROBLEM]


def test_mcq_item_reads_stem_and_stem_with_options_never_gold():
    texts = policy.extract_texts(mcq(problem=None))
    assert texts == [STEM, STEM + "\n" + "\n".join(OPTIONS)]
    assert not any(text.strip() == "C" or text.endswith("\nC") for text in texts)


def test_mcq_matches_the_pool_candidate_texts():
    candidate = {"raw_text": RAW_MCQ, "answer_type": "mcq", "question": STEM, "options": OPTIONS}
    assert policy.extract_texts({"id": "m/1", **candidate}) == wave_g_pool.candidate_texts(candidate)


def test_messages_row_reads_first_user_turn():
    row = {"id": "t/1", "messages": [{"role": "system", "content": "be terse"}, {"role": "user", "content": PROBLEM},
                                      {"role": "assistant", "content": "the answer is 42"},
                                      {"role": "user", "content": "second turn"}]}  # fmt: skip
    assert policy.extract_texts(row) == [PROBLEM]


def test_texts_row_reads_every_text():
    assert policy.extract_texts({"id": "s/1", "texts": [RAW_MCQ, STEM]}) == [RAW_MCQ, STEM]


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        ({"id": "x", "answer_type": "numeric"}, "missing_text"),
        ({"id": "x", "answer_type": "numeric", "problem": None}, "missing_text"),
        ({"id": "x", "answer_type": "numeric", "problem": "   "}, "empty_text"),
        ({"id": "x", "answer_type": "numeric", "problem": 17}, "non_string_text"),
        ({"id": "x", "answer_type": "numeric", "problem": {"text": PROBLEM}}, "non_string_text"),
        ({"id": "x", "answer_type": "mcq", "problem": PROBLEM, "options": OPTIONS}, "missing_text"),
        ({"id": "x", "answer_type": "mcq", "question": STEM}, "unsupported_structure"),
        ({"id": "x", "answer_type": "mcq", "question": STEM, "options": "A or B"}, "unsupported_structure"),
        ({"id": "x", "answer_type": "mcq", "question": STEM, "options": ["ok", 3]}, "non_string_text"),
        ({"id": "x", "texts": []}, "missing_text"),
        ({"id": "x", "texts": PROBLEM}, "unsupported_structure"),
        ({"id": "x", "texts": [PROBLEM, ""]}, "empty_text"),
        ({"id": "x", "messages": [{"role": "assistant", "content": "hi"}]}, "missing_text"),
        ({"id": "x", "messages": [{"role": "user", "content": [{"type": "text", "text": PROBLEM}]}]}, "unsupported_structure"),
        ({"id": "x", "messages": "user: hi"}, "unsupported_structure"),
        ({"id": "x", "answer_type": "numeric", "problem": PROBLEM, "raw_text": 5}, "non_string_text"),
    ],
)
def test_refused_rows_carry_their_reason(row, reason):
    with pytest.raises(policy.InvalidText) as error:
        policy.extract_texts(row)
    assert error.value.reason == reason
    (screened,) = policy.screen_rows([row])
    assert screened.reason == reason and screened.texts == () and not screened.valid


def test_ids_missing_or_duplicated_are_excluded_once_per_row():
    rows = [{"answer_type": "numeric", "problem": PROBLEM}, {"id": "d", "answer_type": "numeric", "problem": PROBLEM},
            {"id": "d", "answer_type": "numeric", "problem": "other"}, ["not", "a", "row"],
            {"id": "ok", "answer_type": "numeric", "problem": PROBLEM}]  # fmt: skip
    screened = policy.screen_rows(rows)
    assert [(s.key, s.reason) for s in screened] == [
        ("row:1", "missing_id"), ("d", "duplicate_id"), ("d", "duplicate_id"), ("row:4", "missing_id"), ("ok", "clean"),
    ]  # fmt: skip


def test_hash_verifies_on_the_raw_text_without_normalization():
    row = {"id": "p/1", "answer_type": "numeric", "problem": PROBLEM, "text_sha256": wave_g_pool.sha256_text(PROBLEM)}
    (screened,) = policy.screen_rows([row])
    assert screened.reason == "clean" and screened.hash_status == "verified"
    shifted = {**row, "problem": PROBLEM.upper()}
    (screened,) = policy.screen_rows([shifted])
    assert screened.reason == "text_hash_unverifiable" and screened.hash_status == "failed"


def test_mcq_hash_needs_the_raw_text_from_source():
    row = mcq(text_sha256=wave_g_pool.sha256_text(RAW_MCQ))
    assert policy.screen_rows([row])[0].reason == "text_hash_unverifiable"
    source = policy.load_source_texts([{"id": "m/1", "texts": [RAW_MCQ, STEM, STEM + "\n" + "\n".join(OPTIONS)]}])
    (screened,) = policy.screen_rows([row], source)
    assert screened.reason == "clean" and screened.hash_status == "verified_with_source"
    assert screened.texts[0] == RAW_MCQ and STEM in screened.texts
    assert policy.screen_rows([{**row, "id": "m/2"}], source)[0].reason == "text_hash_unverifiable"


def test_source_with_a_tampered_raw_text_or_another_question_fails_closed():
    row = mcq(text_sha256=wave_g_pool.sha256_text(RAW_MCQ))
    tampered = policy.load_source_texts([{"id": "m/1", "texts": [RAW_MCQ + " (edited)", STEM, STEM + "\n" + "\n".join(OPTIONS)]}])
    assert policy.screen_rows([row], tampered)[0].reason == "text_hash_mismatch"
    other = policy.load_source_texts([{"id": "m/1", "texts": [RAW_MCQ, "another stem"]}])
    assert policy.screen_rows([row], other)[0].reason == "source_texts_mismatch"
    assert policy.screen_rows([mcq(text_sha256=12)])[0].reason == "unsupported_structure"


def test_malformed_source_file_stops():
    with pytest.raises(ValueError):
        policy.load_source_texts([{"id": "a", "texts": ["x"]}, {"id": "a", "texts": ["y"]}])
    with pytest.raises(ValueError):
        policy.load_source_texts([{"id": "a", "texts": []}])
    with pytest.raises(ValueError):
        policy.load_source_texts([{"id": "a", "problem": "x"}])
    with pytest.raises(ValueError):
        policy.load_source_texts([{"id": "a", "category": "math", "source": "s", "text_sha256": wave_g_pool.sha256_text("x")}])


def test_load_source_texts_validates_optional_text_sha256():
    digest = wave_g_pool.sha256_text(PROBLEM)
    loaded = policy.load_source_texts([{"id": "a", "texts": [PROBLEM, "raw"], "text_sha256": digest}])
    assert loaded == {"a": [PROBLEM, "raw"]}
    with pytest.raises(ValueError, match="text_sha256"):
        policy.load_source_texts([{"id": "a", "texts": [PROBLEM], "text_sha256": "0" * 64}])
    with pytest.raises(ValueError, match="text_sha256"):
        policy.load_source_texts([{"id": "a", "texts": [PROBLEM], "text_sha256": 123}])


def test_hashless_messages_with_source_texts_merges_and_fails_closed():
    wrapped = PROBLEM + "\n\nPut your final answer in \\boxed{}."
    row = {"id": "g0/1", "messages": [{"role": "user", "content": wrapped}, {"role": "assistant", "content": "42"}]}
    source = policy.load_source_texts([{"id": "g0/1", "texts": [wrapped, PROBLEM], "text_sha256": wave_g_pool.sha256_text(wrapped)}])
    (screened,) = policy.screen_rows([row], source)
    assert screened.valid and screened.hash_status == "absent_with_source"
    assert screened.texts == (wrapped, PROBLEM)
    missing = policy.screen_rows([{**row, "id": "g0/missing"}], source)[0]
    assert not missing.valid and missing.reason == "source_texts_mismatch" and missing.hash_status == "failed"
    tampered = policy.load_source_texts([{"id": "g0/1", "texts": ["different prompt", PROBLEM]}])
    bad = policy.screen_rows([row], tampered)[0]
    assert not bad.valid and bad.reason == "source_texts_mismatch" and bad.hash_status == "failed"


def test_hashed_candidate_in_source_merges_extra_texts_and_checks_consistency():
    wrapped = PROBLEM + "\n\nPut your final answer in \\boxed{}."
    row = {"id": "p/1", "answer_type": "numeric", "problem": wrapped, "text_sha256": wave_g_pool.sha256_text(wrapped)}
    source = policy.load_source_texts([{"id": "p/1", "texts": [wrapped, PROBLEM]}])
    (screened,) = policy.screen_rows([row], source)
    assert screened.valid and screened.hash_status == "verified"
    assert screened.texts == (wrapped, PROBLEM)
    bad_source = policy.load_source_texts([{"id": "p/1", "texts": [PROBLEM]}])
    bad = policy.screen_rows([row], bad_source)[0]
    assert not bad.valid and bad.reason == "source_texts_mismatch" and bad.hash_status == "failed"
