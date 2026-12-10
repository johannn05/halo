"""CPU unit tests for scripts/edgethink/predictive_compression.py (mocked vLLM prompt_logprobs)."""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import predictive_compression as pc  # noqa: E402


@dataclasses.dataclass
class FakeLogprob:
    logprob: float


def _mock_prompt_logprobs(token_ids: tuple[int, ...], lp_per_token: float) -> list[dict[int, FakeLogprob] | None]:
    return [None] + [{int(tok): FakeLogprob(lp_per_token)} for tok in token_ids[1:]]


def test_chunk_stride_scores_every_document_token_exactly_once():
    bos = 2
    doc_ids = list(range(100, 125))  # 25 tokens
    windows = pc.build_raw_text_chunks("doc1", doc_ids, bos_token_id=bos, max_chunk_tokens=10, stride_tokens=5)
    # Chunk 0: BOS + 9 tokens (0..9), scores 9 tokens
    # Chunk 1: BOS + [5..14], scores tail 5 tokens (9..14)
    # Chunk 2: BOS + [10..19], scores tail 5 tokens (14..19)
    # Chunk 3: BOS + [15..24], scores tail 5 tokens (19..24)
    # Chunk 4: BOS + [16..25], scores tail 1 token (24..25)
    assert len(windows) == 5
    scored_ids = []
    for w in windows:
        assert w.prompt_token_ids[0] == bos
        assert len(w.prompt_token_ids) <= 10
        scored_ids.extend(w.prompt_token_ids[w.score_start_pos:])
    assert scored_ids == doc_ids


def test_track_a_scoring_exact_nll_bpt_bpb_and_fail_loud_checks():
    bos = 2
    docs = [
        {"doc_id": "sci_1", "domain": "scientific", "text": "quantum entropy!", "token_ids": [10, 11, 12, 13]},  # 16 UTF-8 bytes
        {"doc_id": "math_1", "domain": "math", "text": "x^2+1=0", "token_ids": [20, 21, 22, 23, 24, 25]},        # 7 UTF-8 bytes
    ]
    # Exact logprob = -ln(2) => exactly 1.0 bit per token
    chunk_lps = {}
    for d in docs:
        for w in pc.build_raw_text_chunks(d["doc_id"], d["token_ids"], bos_token_id=bos, max_chunk_tokens=16, stride_tokens=8):
            chunk_lps[(w.doc_id, w.chunk_index)] = _mock_prompt_logprobs(w.prompt_token_ids, -math.log(2.0))

    res = pc.score_track_a_documents(docs, chunk_lps, bos_token_id=bos, max_chunk_tokens=16, stride_tokens=8)
    assert res["total_tokens"] == 10
    assert res["total_utf8_bytes"] == 23
    assert math.isclose(res["bits_per_token"], 1.0, rel_tol=1e-6)
    assert math.isclose(res["bits_per_utf8_byte"], 10.0 / 23.0, rel_tol=1e-6)
    assert res["by_domain"]["scientific"]["bits_per_utf8_byte"] == round(4.0 / 16.0, 6)

    # Fail-loud when token ID is missing from prompt_logprobs
    bad_lps = dict(chunk_lps)
    bad_lps[("sci_1", 0)] = [None, {999: FakeLogprob(-1.0)}, {11: FakeLogprob(-1.0)}, {12: FakeLogprob(-1.0)}, {13: FakeLogprob(-1.0)}]
    with pytest.raises(KeyError, match="absent"):
        pc.score_track_a_documents(docs, bad_lps, bos_token_id=bos, max_chunk_tokens=16, stride_tokens=8)

    # Fail-loud when position 0 is not None
    bad_pos0 = dict(chunk_lps)
    bad_pos0[("sci_1", 0)] = [{2: FakeLogprob(-1.0)}] + bad_pos0[("sci_1", 0)][1:]
    with pytest.raises(ValueError, match="must be None"):
        pc.score_track_a_documents(docs, bad_pos0, bos_token_id=bos, max_chunk_tokens=16, stride_tokens=8)


def test_track_b_isolates_supervised_target_from_prompt_and_header():
    # BOS(2), user prompt(10,11), 3-token Gemma-4 header(105,400,108), supervised target(50,51,52)
    seq = (2, 10, 11, 105, 400, 108, 50, 51, 52)
    # Give huge penalty (-100) on prompt & header tokens, exact -2*ln(2) on supervised tokens!
    lps = [
        None,
        {10: FakeLogprob(-100.0)},
        {11: FakeLogprob(-100.0)},
        {105: FakeLogprob(-100.0)},
        {400: FakeLogprob(-100.0)},
        {108: FakeLogprob(-100.0)},
        {50: FakeLogprob(-2.0 * math.log(2.0))},
        {51: FakeLogprob(-2.0 * math.log(2.0))},
        {52: FakeLogprob(-2.0 * math.log(2.0))},
    ]
    res = pc.score_track_b_worked_solutions(
        [{"id": "sol_1", "prompt_token_ids": seq, "supervised_positions": [6, 7, 8], "target_utf8_bytes": 12}],
        {"sol_1": lps},
    )
    assert res["total_supervised_tokens"] == 3
    assert math.isclose(res["bits_per_supervised_token"], 2.0, rel_tol=1e-6)
    assert math.isclose(res["conditional_bits_per_target_byte"], 6.0 / 12.0, rel_tol=1e-6)
    assert "style/distribution" in res["caveat"]


def test_track_c_two_part_mdl_and_breakeven_with_verified_model_sizes():
    # Use REAL verified serialized byte sizes, synthetic bpb for CPU math validation only
    synthetic_bpb = {
        "stock_bf16": 0.90,
        "google_w4_qat": 0.94,
        "h3_qat_4": 0.96,
        "h3_affine_4": 1.01,
    }
    table = pc.build_two_part_curve_table(synthetic_bpb)
    assert len(table["curves"]) == 4
    # H3-QAT-4 (5.914 GB, bpb 0.96) vs Stock BF16 (15.882 GB, bpb 0.90):
    # Delta bytes = 9,968,008,392 B; delta bpb = 0.06 => breakeven = 8 * 9,968,008,392 / 0.06 bytes (~1,238 GiB!)
    be_stock = [b for b in table["pairwise_breakevens"] if {b["smaller_model"], b["larger_model"]} == {"h3_qat_4", "stock_bf16"}][0]
    expected_bytes = 8.0 * (15_882_477_500 - 5_914_469_108) / 0.06
    assert be_stock["relation"] == "crossover"
    assert math.isclose(be_stock["breakeven_bytes"], expected_bytes, rel_tol=1e-6)

    # Same size (H3-QAT-4 vs H3-Affine-4): lower bpb dominates immediately
    be_same = [b for b in table["pairwise_breakevens"] if b.get("dominant_model") == "h3_qat_4"][0]
    assert be_same["relation"] == "h3_qat_4_dominates_same_size"

    # Smaller model also has lower bpb -> smaller model dominates at ALL corpus sizes
    dom = pc.pairwise_breakeven("h3_qat_4", 5_914_469_108, 0.92, "google_w4_qat", 11_513_861_828, 0.94)
    assert dom["relation"] == "smaller_model_dominates_all_corpora"
    assert dom["breakeven_bytes"] is None


def test_p02_runner_bundle_cap_and_header_masking_and_analyze(tmp_path):
    import json  # noqa: PLC0415

    import hf_jobs_bundle as bundles  # noqa: PLC0415
    import run_predictive_compression as runner  # noqa: PLC0415

    bundle = runner.job_bundle("p02_test", "a" * 64, "b" * 64)
    assert bundle.flavor == "rtx-pro-6000"
    assert bundle.cap_dollars == 1.75
    assert bundle.timeout_minutes == 30
    assert bundles.worst_case_dollars(bundle) <= 1.75

    class _MockTok:
        bos_token_id = 2

        def apply_chat_template(self, msgs, **kwargs):
            return "<|turn>user\nhi<turn|>\n<|turn>model\nhello!<turn|>\n"

        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
            ids = [ord(c) + 100 for c in text]
            offsets = [(i, i + 1) for i in range(len(text))]
            return {"input_ids": ids, "offset_mapping": offsets}

    ids, sup, tbytes = runner.compute_track2_target_positions(
        _MockTok(),
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello!"}]},
        template_text="",
    )
    assert ids[0] == 2
    rendered = "<|turn>user\nhi<turn|>\n<|turn>model\nhello!<turn|>\n"
    expected_span = "hello!<turn|>"
    assert tbytes == len(expected_span.encode("utf-8"))
    # Position 0 is BOS; prompt + '<|turn>model\n' strictly excluded; supervised positions match expected_span
    decoded = "".join(chr(ids[p] - 100) for p in sup)
    assert decoded == expected_span

    # Verify analyze_results computes paired bootstrap, dominance, and Track 2 contrasts
    for mid, sbytes, bpb, t2_bpt in (
        ("stock_bf16", 15_882_477_500, 0.90, None),
        ("google_w4_qat", 11_513_861_828, 0.96, None),
        ("h3_qat_4", 5_914_469_108, 0.95, 0.55),
        ("h3_affine_4", 5_914_469_108, 1.00, 0.72),
    ):
        payload = {
            "model_id": mid,
            "label": mid,
            "serialized_bytes": sbytes,
            "track1": {
                "docs": 2,
                "total_tokens": 100,
                "total_utf8_bytes": 400,
                "nll_nats_per_token": bpb * 2.0,
                "bits_per_token": bpb * 4.0,
                "bits_per_utf8_byte": bpb,
                "by_domain": {},
                "per_document": [
                    {"doc_id": "d1", "utf8_bytes": 200, "bits_per_utf8_byte": bpb},
                    {"doc_id": "d2", "utf8_bytes": 200, "bits_per_utf8_byte": bpb},
                ],
            },
        }
        if t2_bpt is not None:
            payload["track2"] = {
                "examples": 2,
                "total_supervised_tokens": 20,
                "conditional_nll_nats": t2_bpt * pc.LN2,
                "bits_per_supervised_token": t2_bpt,
                "conditional_bits_per_target_byte": t2_bpt / 4.0,
                "by_category": {},
                "per_example": [
                    {"id": "e1", "supervised_tokens": 10, "bits_per_supervised_token": t2_bpt},
                    {"id": "e2", "supervised_tokens": 10, "bits_per_supervised_token": t2_bpt},
                ],
            }
        (tmp_path / f"{mid}_compression.json").write_text(json.dumps(payload), encoding="utf-8")

    summary = runner.analyze_results(tmp_path, tmp_path / "summary.json")
    assert summary["track1_paired_contrasts"]["h3_qat_4_minus_stock_bf16"]["delta_bpb"] == 0.05
    assert summary["track2_paired_contrasts"]["h3_qat_4_minus_h3_affine_4"]["delta_bpt"] == -0.17
    dom_ids = {d["model_id"] for d in summary["track3_mdl"]["dominated_models"]}
    assert "google_w4_qat" in dom_ids
    assert "h3_affine_4" in dom_ids
    assert "h3_qat_4" not in dom_ids
    assert "stock_bf16" not in dom_ids
