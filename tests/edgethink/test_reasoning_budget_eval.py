"""CPU unit tests for scripts/edgethink/reasoning_budget_eval.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import reasoning_budget_eval as rb  # noqa: E402


def test_serve_command_and_matched_request_builders():
    cmd = rb.build_reasoning_serve_command("/tmp/h3_qat_4", enable_reasoning_parser=True)
    assert "--reasoning-parser" in cmd and "gemma4" in cmd

    req_a = rb.build_matched_request_payload(
        condition="cutoff_a",
        model_name="h3_qat_4",
        total_budget_tokens=1024,
        seed=0,
        endpoint="chat_completions",
        messages=[{"role": "user", "content": "Solve x+1=3."}],
    )
    req_b = rb.build_matched_request_payload(
        condition="closure_b",
        model_name="h3_qat_4",
        total_budget_tokens=1024,
        seed=0,
        answer_reserve_tokens=256,
        endpoint="chat_completions",
        messages=[{"role": "user", "content": "Solve x+1=3."}],
    )
    assert req_a["max_tokens"] == req_b["max_tokens"] == 1024
    assert "thinking_token_budget" not in req_a
    assert req_b["thinking_token_budget"] == 768

    with pytest.raises(ValueError, match="answer_reserve_tokens"):
        rb.build_matched_request_payload(
            condition="closure_b",
            model_name="h3_qat_4",
            total_budget_tokens=256,
            seed=0,
            answer_reserve_tokens=256,
            messages=[{"role": "user", "content": "x"}],
        )


def test_channel_structure_detects_unclosed_duplicate_empty_and_trapped_box():
    clean = rb.inspect_channel_structure("step 1 -> x=2<channel|>Therefore \\boxed{2}<turn|>")
    assert clean["thought_closed"] and not clean["malformed_transition"] and clean["boxed_answer"] == "2"

    unclosed = rb.inspect_channel_structure("still thinking endlessly... \\boxed{2}")
    assert not unclosed["thought_closed"]
    assert "unclosed_thought_channel" in unclosed["anomalies"]
    assert "boxed_only_in_thought" in unclosed["anomalies"]
    assert unclosed["boxed_answer"] is None

    empty_ans = rb.inspect_channel_structure("thought text<channel|><turn|>")
    assert "empty_answer_after_closure" in empty_ans["anomalies"]

    dup = rb.inspect_channel_structure("<|channel>thought\na<|channel>thought\nb<channel|>x<channel|>\\boxed{1}")
    assert "duplicate_thought_open" in dup["anomalies"]
    assert "multiple_channel_close" in dup["anomalies"]


def test_compare_cutoff_vs_closure_computes_exact_deltas():
    golds = {"p1": "42", "p2": "7"}
    cutoff_a = [
        {"id": "p1", "text": "long thought cut off at 1024", "truncated": True, "completion_tokens": 1024, "thought_tokens": 1024},
        {"id": "p2", "text": "done<channel|>\\boxed{7}<turn|>", "truncated": False, "completion_tokens": 400, "thought_tokens": 350},
    ]
    closure_b = [
        {"id": "p1", "text": "thought closed early<channel|>So \\boxed{42}<turn|>", "truncated": False, "completion_tokens": 820, "thought_tokens": 768},
        {"id": "p2", "text": "done<channel|>\\boxed{7}<turn|>", "truncated": False, "completion_tokens": 400, "thought_tokens": 350},
    ]
    comp = rb.compare_cutoff_vs_closure(cutoff_a, closure_b, golds, total_budget_tokens=1024, answer_reserve_tokens=256)
    assert comp["condition_a_hard_cutoff"]["strict_accuracy"] == 0.5
    assert comp["condition_b_explicit_closure"]["strict_accuracy"] == 1.0
    assert comp["delta_b_minus_a"]["strict_accuracy_pp"] == 50.0
    assert comp["delta_b_minus_a"]["unclosed_thought_pp"] == -50.0
    assert comp["delta_b_minus_a"]["truncation_pp"] == -50.0


def test_reasoning_budget_smoke_runner_bundle_and_parsers():
    import hf_jobs_bundle as bundles  # noqa: PLC0415
    import run_reasoning_budget_smoke as rbs  # noqa: PLC0415

    # 1. Bundle budget safety (<= $0.55 cap)
    b = rbs.job_bundle("rb_smoke_run1", "c" * 64)
    assert b.flavor == "rtx-pro-6000"
    assert b.timeout_minutes == 11
    assert b.cap_dollars == 0.55
    assert bundles.worst_case_dollars(b) <= 0.55

    # 2. Raw prompt user extraction
    raw = "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nFind 2+2.\n\nPut your final answer in \\boxed{}.<turn|>\n<|turn>model\n"
    assert rbs.extract_user_content_from_raw_prompt(raw) == "Find 2+2.\n\nPut your final answer in \\boxed{}."

    # 3. Chat parser verifies actual token counts and channel closure (not HTTP 200 alone)
    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return text.split()

    row = {"id": "dev_math-1", "req_id": "dev_math::dev_math-1", "seed": 0}
    closed = rbs.parse_chat_choice(
        {"message": {"reasoning": "a b c d", "content": "So \\boxed{4}"}, "finish_reason": "stop"},
        {"prompt_tokens": 20, "completion_tokens": 8},
        _FakeTok(),
        prompt_row=row,
        condition="closure_b",
        http_status=200,
        wall_seconds=1.2,
    )
    assert closed["channel_closed"] is True
    assert closed["thought_tokens"] == 4
    assert closed["answer_tokens"] == 2
    assert closed["boxed_in_answer"] == "4"
    assert closed["leaked_channel_tags_in_content"] is False

    unclosed = rbs.parse_chat_choice(
        {"message": {"reasoning": "still thinking " * 20, "content": None}, "finish_reason": "length"},
        {"prompt_tokens": 20, "completion_tokens": 1024},
        _FakeTok(),
        prompt_row=row,
        condition="cutoff_a",
        http_status=200,
        wall_seconds=3.1,
    )
    assert unclosed["channel_closed"] is False
    assert unclosed["truncated"] is True
    assert unclosed["boxed_in_answer"] is None


def test_reasoning_budget_stage0_bundle_controls_and_concise_prompt():
    import hf_jobs_bundle as bundles  # noqa: PLC0415
    import run_reasoning_budget_stage0 as st0  # noqa: PLC0415

    # Strict <= $0.64 cap (13m * $2.75/h = $0.5958 <= $0.64)
    b = st0.job_bundle("stage0_run1", "e" * 64)
    assert b.timeout_minutes == 13
    assert b.cap_dollars == 0.64
    assert bundles.worst_case_dollars(b) <= 0.64

    # All 6 matched conditions incl. matched concise-answer hard cutoff control
    ids = {c["id"] for c in st0.STAGE0_CONDITIONS}
    assert ids == {
        "b1024_concise_cutoff_a",
        "b1024_concise_closure_b",
        "b2048_cutoff_a",
        "b2048_closure_b",
        "b4096_cutoff_a",
        "b4096_closure_b",
    }
    m_conc = st0.build_stage0_messages("Find x.", concise=True)
    m_std = st0.build_stage0_messages("Find x.", concise=False)
    assert len(m_conc) == 2 and m_conc[0]["role"] == "system" and "\\boxed{}" in m_conc[0]["content"]
    assert len(m_std) == 1 and m_std[0]["role"] == "user"
