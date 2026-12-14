"""CPU unit tests for S4 Advanced Mathematics K=5 logprob extraction, blindness, formatting vs reasoning, and scoring."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "edgethink"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gi2_mmlu_pro_runner as gi2  # noqa: E402
import s4_advmath_runner as s4  # noqa: E402


def _make_reply(text: str, tokens: list[str], lps: list[float], *, prompt_len: int = 80, offset_base: int = 0) -> gi2.LogprobCompletionReply:
    offsets = []
    pos = offset_base
    for t in tokens:
        offsets.append(pos)
        pos += len(t)
    return gi2.LogprobCompletionReply(
        text=text,
        prompt_tokens=20,
        completion_tokens=len(tokens),
        finish_reason="stop",
        wall_seconds=0.1,
        tokens=tokens,
        token_logprobs=lps,
        top_logprobs=[{} for _ in tokens],
        text_offset=offsets,
    )


def test_s4_blindness_rejects_gold() -> None:
    with pytest.raises(ValueError, match="blindness violation"):
        s4.assert_s4_item_blind({"id": "s4-1", "prompt": "Solve x", "gold_answer": "42"})
    s4.assert_s4_item_blind({"id": "s4-1", "prompt": "Solve x", "source_subset": "omni_math"})


def test_extract_math_confidence_boxed_span_and_fail_loud() -> None:
    toks = ["<|channel>thought\n", "work", "<channel|>", "So ", "\\boxed{", "42", "}"]
    lps = [-0.01, -0.5, -0.01, -0.05, -0.02, math.log(0.8), -0.01]
    for base in (0, 80):
        rep = _make_reply("".join(toks), toks, lps, prompt_len=80, offset_base=base)
        conf = s4.extract_math_confidence_summary(rep, prompt_len=80)
        assert conf["valid_format"] is True
        assert conf["extracted_boxed"] == "42"
        assert conf["confidence_valid"] is True
        assert conf["boxed_token_count"] == 1
        assert abs(conf["boxed_span_mean_lp"] - math.log(0.8)) < 1e-4

    # Fail loud on unboxed answer
    toks_bad = ["<|channel>thought\n", "work", "<channel|>", "The answer is 42"]
    rep_bad = _make_reply("".join(toks_bad), toks_bad, [-0.1] * 4, prompt_len=50, offset_base=0)
    conf_bad = s4.extract_math_confidence_summary(rep_bad, prompt_len=50)
    assert conf_bad["valid_format"] is False
    assert conf_bad["confidence_valid"] is False
    assert conf_bad["boxed_span_mean_lp"] is None
    assert conf_bad["missing_confidence_reason"] == "no_valid_boxed_answer"


def test_s4_k5_pool_and_scorer_separates_formatting_from_reasoning() -> None:
    blind = [
        {"id": "q1", "source_subset": "omni_math", "subdomain": "Algebra", "difficulty": 6.0, "difficulty_tier": "medium_hard_5_6", "answer_type": "exact_sympy", "prompt": "P1"},
        {"id": "q2", "source_subset": "aime_pre2024", "subdomain": "AIME", "difficulty": 6.5, "difficulty_tier": "aime_2016_2023", "answer_type": "aime_integer", "prompt": "P2"},
        {"id": "q3", "source_subset": "theoremqa_math", "subdomain": "TQA", "difficulty": 6.0, "difficulty_tier": "tqa_float", "answer_type": "theoremqa_float", "prompt": "P3"},
    ]
    gold = [
        {"id": "q1", "source_subset": "omni_math", "difficulty_tier": "medium_hard_5_6", "answer_type": "exact_sympy", "gold_answer": "7"},
        {"id": "q2", "source_subset": "aime_pre2024", "difficulty_tier": "aime_2016_2023", "answer_type": "aime_integer", "gold_answer": "123"},
        {"id": "q3", "source_subset": "theoremqa_math", "difficulty_tier": "tqa_float", "answer_type": "theoremqa_float", "gold_answer": "3.14"},
    ]

    class _MockBackend:
        backend_kind = "cpu_mock_test"

        def complete(self, prompt: str, *, max_tokens: int, seed: int, logprobs: int = 20) -> gi2.LogprobCompletionReply:
            if prompt == "P1":
                # c0 unboxed correct (formatting loss only!), c1..c4 boxed correct -> separates format vs reasoning!
                if seed == 0:
                    toks = ["<|channel>thought\n", "ok", "<channel|>", "The answer is 7"]
                    return _make_reply("".join(toks), toks, [-0.1] * 4, prompt_len=len(prompt))
                toks = ["<|channel>thought\n", "ok", "<channel|>", "\\boxed{", "7", "}"]
                return _make_reply("".join(toks), toks, [-0.05] * 6, prompt_len=len(prompt))
            if prompt == "P2":
                # c0 wrong boxed (low conf), c1..c4 right boxed (high conf) -> genuine math reasoning gain!
                ans, lp = ("99", -0.8) if seed == 0 else ("123", -0.05)
                toks = ["<|channel>thought\n", "ok", "<channel|>", "\\boxed{", ans, "}"]
                return _make_reply("".join(toks), toks, [-0.05, -0.05, -0.05, -0.05, lp, -0.01], prompt_len=len(prompt))
            # P3: TheoremQA float within 1% tolerance (3.141 vs 3.14)
            toks = ["<|channel>thought\n", "ok", "<channel|>", "\\boxed{", "3.141", "}"]
            return _make_reply("".join(toks), toks, [-0.05] * 6, prompt_len=len(prompt))

    recs, timing = s4.run_s4_full_k5_pool(blind_items=blind, backend=_MockBackend(), concurrency=2)
    assert len(recs) == 3 and all(len(r["candidates"]) == 5 for r in recs)
    assert timing["actual_batch_wall_seconds"] >= 0.0
    rep = s4.score_s4_pool(gold_items=gold, pool_records=recs, n_random_seeds=40, n_bootstrap=200)
    ov = rep["overall_200"]
    # k1 strict = 1/3 (P3 tol), k1 relaxed = 2/3 (P1 unboxed + P3) -> format gap = +33.33 pp!
    assert ov["standalone_k1_strict"] == round(1 / 3, 4)
    assert ov["standalone_k1_relaxed"] == round(2 / 3, 4)
    assert abs(ov["standalone_format_gap_pp"] - 33.33) < 0.1
    # k5 majority strict & relaxed = 3/3 -> genuine reasoning gain (k5 relaxed - k1 relaxed) = +33.33 pp!
    assert ov["uniform_k5_majority_strict"] == 1.0
    assert abs(ov["genuine_reasoning_gain_k5_relaxed_minus_k1_relaxed_pp"] - 33.33) < 0.1
    assert ov["oracle_pass_at_5_strict"] == 1.0
    assert ov["pct_incremental_headroom_recovered"]["uniform_k5_majority"] == 100.0
