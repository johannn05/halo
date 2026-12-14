"""CPU unit tests for GI-2 MMLU-Pro live-logprob extraction, blindness, calibration, and scoring."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "edgethink"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gi2_mmlu_pro_runner as gi2  # noqa: E402


def _make_reply(text: str, tokens: list[str], top_lps: list[dict[str, float]], *, prompt_len: int = 100, offset_base: int = 100) -> gi2.LogprobCompletionReply:
    offsets = []
    pos = offset_base
    for tok in tokens:
        offsets.append(pos)
        pos += len(tok)
    tok_lps = [max(d.values()) if d else -0.1 for d in top_lps]
    return gi2.LogprobCompletionReply(
        text=text,
        prompt_tokens=32,
        completion_tokens=len(tokens),
        finish_reason="stop",
        wall_seconds=0.1,
        tokens=tokens,
        token_logprobs=tok_lps,
        top_logprobs=top_lps,
        text_offset=offsets,
    )


def test_blindness_rejects_gold_fields() -> None:
    with pytest.raises(ValueError, match="blindness violation"):
        gi2.assert_gi2_item_blind({"id": "m1", "prompt": "Q?", "num_options": 4, "answer": "A"})
    gi2.assert_gi2_item_blind({"id": "m1", "prompt": "Q?", "num_options": 4, "category": "physics"})


def test_extract_option_confidence_aggregates_surface_variants_and_handles_both_offset_bases() -> None:
    tokens = ["<|channel>thought\n", "check", "<channel|>", "The answer is (", "C", ")"]
    text = "".join(tokens)
    top_lps = [
        {"<|channel>thought\n": -0.01},
        {"check": -0.2},
        {"<channel|>": -0.01},
        {"The answer is (": -0.05},
        # Decision token at index 4: both "C" and " C" should aggregate; "Choice" must NOT match!
        {"C": math.log(0.60), " C": math.log(0.20), "A": math.log(0.10), "Choice": math.log(0.09)},
        {")": -0.01},
    ]
    for base in (0, 100):
        rep = _make_reply(text, tokens, top_lps, prompt_len=100, offset_base=base)
        conf = gi2.extract_option_confidence(rep, num_options=4, prompt_len=100, thinking=True)
        assert conf["mode_compliant"] is True
        assert conf["extracted_letter"] == "C"
        assert conf["confidence_valid"] is True
        assert conf["decision_token_pos"] == 4
        # P(C) = 0.80, P(A) = 0.10 -> norm P(C) = 0.80 / 0.90 = 0.88889; "Choice" ignored!
        assert abs(conf["p_opt_chosen"] - (0.80 / 0.90)) < 1e-4
        assert abs(conf["opt_margin"] - ((0.80 - 0.10) / 0.90)) < 1e-4
        assert conf["opt_entropy"] > 0.0
        assert conf["decision_top_logprobs"] is not None


def test_extract_option_confidence_fails_loud_never_substitutes_minus_half() -> None:
    tokens = ["<|channel>thought\n", "stuck without closing"]
    rep = _make_reply("".join(tokens), tokens, [{"a": -0.1}, {"b": -0.2}], prompt_len=50, offset_base=0)
    conf = gi2.extract_option_confidence(rep, num_options=4, prompt_len=50, thinking=True)
    assert conf["confidence_valid"] is False
    assert conf["p_opt_chosen"] is None
    assert conf["missing_confidence_reason"] == "mode_non_compliant"


def test_full_k3_collection_and_offline_scoring_all_comparators() -> None:
    blind_items = [
        {"id": "q1", "category": "physics", "num_options": 4, "prompt": "P1", "thinking": True},
        {"id": "q2", "category": "history", "num_options": 4, "prompt": "P2", "thinking": True},
        {"id": "q3", "category": "math", "num_options": 4, "prompt": "P3", "thinking": True},
    ]
    gold_items = [
        {"id": "q1", "category": "physics", "answer": "B"},
        {"id": "q2", "category": "history", "answer": "A"},
        {"id": "q3", "category": "math", "answer": "C"},
    ]

    class _MockBackend:
        backend_kind = "cpu_mock_test"

        def complete(self, prompt: str, *, max_tokens: int, seed: int, logprobs: int = 20) -> gi2.LogprobCompletionReply:
            # q1: seed 0 wrong (A, low conf 0.55) -> escalates -> seed 1009 & 2018 right (B, high conf 0.90)
            if prompt == "P1":
                letter, p = ("A", 0.55) if seed == 0 else ("B", 0.90)
                other = "B" if letter == "A" else "A"
            elif prompt == "P2":
                letter, p, other = "A", 0.92, "C"
            else:
                letter, p, other = "C", 0.85, "D"
            toks = ["<|channel>thought\n", "ok", "<channel|>", "The answer is (", letter, ")"]
            top = [{}, {}, {}, {}, {letter: math.log(p), other: math.log(1.0 - p)}, {}]
            return _make_reply("".join(toks), toks, top, prompt_len=len(prompt), offset_base=len(prompt))

    recs, _ = gi2.run_gi2_full_k3_pool(blind_items=blind_items, backend=_MockBackend(), concurrency=2)
    assert len(recs) == 3
    report = gi2.score_gi2_pool(gold_items=gold_items, pool_records=recs, n_random_seeds=50, n_bootstrap=200)
    ov = report["primary_groups"]["balanced_14_overall"]
    assert ov["k1_standalone"] == round(2 / 3, 4)
    assert ov["adaptive_core"] == 1.0  # Rescued q1 while keeping q2 & q3 at K=1!
    assert ov["k3_shortest_valid"] == round(2 / 3, 4) or ov["k3_shortest_valid"] == 1.0
    assert ov["adaptive_length_routing"] == round(2 / 3, 4)  # Short length does NOT trigger length-routing
    assert ov["rescues_and_regressions_vs_k1"]["adaptive_core"] == {"rescued": 1, "regressed": 0, "net": 1}
    assert ov["adaptive_pct_of_incremental_headroom_recovered"] == 100.0
    assert ov["mean_adaptive_k"] == round((3 + 1 + 1) / 3, 3)
    assert report["primary_groups"]["natural_distribution_reweighted_overall"]["adaptive_core"] == 1.0
    assert report["missing_confidence_k1_count"] == 0
    assert report["k1_calibration"]["n"] == 3
    assert report["matched_random_500seed"]["n_simulations"] == 50


def test_stage_trained_w4_8_verifies_historical_digests_and_cleans_temp_bf16(tmp_path, monkeypatch) -> None:
    import hashlib
    import json

    bucket = tmp_path / "bucket"
    train_dir = bucket / "conv_w4_23" / "train"
    train_dir.mkdir(parents=True)
    master_bytes = b"dummy-conv-w4-master-bytes"
    (train_dir / "decoder_master.safetensors").write_bytes(master_bytes)
    master_sha = hashlib.sha256(master_bytes).hexdigest()

    packed_bytes = b"dummy-w4-8-packed-bytes"
    served_sha = gi2.TRAINED_W4_8_SPEC["expected_served_decoder_sha256"]
    embed_sha = gi2.TRAINED_W4_8_SPEC["expected_embed_tokens_sha256"]
    monkeypatch.setitem(gi2.TRAINED_W4_8_SPEC, "expected_master_sha256", master_sha)
    monkeypatch.setitem(gi2.TRAINED_W4_8_SPEC, "expected_safetensors_bytes", len(packed_bytes))

    seen: dict[str, object] = {}

    def fake_overlay(tdir: Path, wdir: Path):
        seen["overlay_tdir"] = tdir
        src = wdir / "source"
        src.mkdir(parents=True, exist_ok=True)
        (wdir / "stock").mkdir(parents=True, exist_ok=True)
        return src, {"passed": True}

    def fake_run(cmd: list[str], check: bool = False) -> None:
        assert check is True
        seen["cmd"] = cmd
        pdir = Path(cmd[cmd.index("--out-dir") + 1])
        pjson = Path(cmd[cmd.index("--out") + 1])
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "model.safetensors").write_bytes(packed_bytes)
        pjson.write_text(
            json.dumps(
                {
                    "served_decoder_linear_sha256": served_sha,
                    "embed_tokens_sha256": embed_sha,
                    "key_audit": {"passed": True},
                    "ple_stats": {"scheme_name": "int8_pack_g128"},
                    "serialized_checkpoint_gib": 6.989,
                }
            ),
            encoding="utf-8",
        )

    work = tmp_path / "ephemeral_w4_8"
    packed_dir, digest = gi2.stage_trained_w4_8_packed_checkpoint(
        bucket_mount=bucket, work_dir=work, overlay_fn=fake_overlay, run_fn=fake_run
    )
    assert packed_dir == work / "trained_w4_8_packed"
    assert seen["overlay_tdir"] == train_dir
    assert "--config" in seen["cmd"] and "stock_w4_marlin_ple_int8" in seen["cmd"]
    assert digest["verified"] is True
    assert digest["served_decoder_linear_sha256"] == served_sha
    assert digest["ephemeral_tmp_only_zero_hf_upload"] is True
    assert not (work / "source").exists()
    assert not (work / "stock").exists()

    # Master SHA mismatch must fail loud
    (train_dir / "decoder_master.safetensors").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="master SHA-256"):
        gi2.stage_trained_w4_8_packed_checkpoint(
            bucket_mount=bucket, work_dir=work, overlay_fn=fake_overlay, run_fn=fake_run
        )


def test_score_gi2_paired_k1_exact_mcnemar_and_bootstrap_and_cli(tmp_path, capsys) -> None:
    import json

    gold = [
        {"id": "q1", "category": "physics", "answer": "A"},
        {"id": "q2", "category": "physics", "answer": "B"},
        {"id": "q3", "category": "history", "answer": "C"},
        {"id": "q4", "category": "math", "answer": "D"},
    ]
    # W4-8 gets q1, q2, q3 (3/4); H3 gets q1 only (1/4) -> cand_wins=2, ref_wins=0 -> exact McNemar p=0.5
    cand_pool = [
        {"id": "q1", "category": "physics", "candidates": [{"attempt_idx": 0, "seed": 0, "extracted_letter": "A", "completion_tokens": 100, "confidence_valid": True, "p_opt_chosen": 0.9, "truncated": False}]},
        {"id": "q2", "category": "physics", "candidates": [{"attempt_idx": 0, "seed": 0, "extracted_letter": "B", "completion_tokens": 120, "confidence_valid": True, "p_opt_chosen": 0.8, "truncated": False}]},
        {"id": "q3", "category": "history", "candidates": [{"attempt_idx": 0, "seed": 0, "extracted_letter": "C", "completion_tokens": 80, "confidence_valid": True, "p_opt_chosen": 0.7, "truncated": False}]},
        {"id": "q4", "category": "math", "candidates": [{"attempt_idx": 0, "seed": 0, "extracted_letter": "A", "completion_tokens": 200, "confidence_valid": False, "p_opt_chosen": None, "truncated": True}]},
    ]
    ref_pool = [
        {"id": "q1", "category": "physics", "candidates": [{"attempt_idx": 0, "seed": 0, "extracted_letter": "A", "completion_tokens": 110}, {"attempt_idx": 1, "seed": 1009, "extracted_letter": "A", "completion_tokens": 110}]},
        {"id": "q2", "category": "physics", "candidates": [{"attempt_idx": 0, "seed": 0, "extracted_letter": "C", "completion_tokens": 130}]},
        {"id": "q3", "category": "history", "candidates": [{"attempt_idx": 0, "seed": 0, "extracted_letter": "D", "completion_tokens": 90}]},
        {"id": "q4", "category": "math", "candidates": [{"attempt_idx": 0, "seed": 0, "extracted_letter": "B", "completion_tokens": 210}]},
    ]
    gold_p = tmp_path / "gold.jsonl"
    cand_p = tmp_path / "cand.jsonl"
    ref_p = tmp_path / "ref.jsonl"
    out_p = tmp_path / "paired.json"
    gold_p.write_text("\n".join(json.dumps(r) for r in gold) + "\n", encoding="utf-8")
    cand_p.write_text("\n".join(json.dumps(r) for r in cand_pool) + "\n", encoding="utf-8")
    ref_p.write_text("\n".join(json.dumps(r) for r in ref_pool) + "\n", encoding="utf-8")

    rc = gi2.main(
        [
            "score-paired",
            "--gold-items", str(gold_p),
            "--cand-pool", str(cand_p),
            "--cand-label", "trained_w4_8",
            "--ref-pool", str(ref_p),
            "--ref-label", "h3_qat_4",
            "--n-bootstrap", "500",
            "--out-json", str(out_p),
        ]
    )
    assert rc == 0
    rep = json.loads(out_p.read_text(encoding="utf-8"))
    assert rep["flagship_auto_switch"] is False
    assert rep["frozen_flagship"] == "h3_qat_4"
    ov = rep["primary_groups"]["balanced_14_overall"]
    assert ov["trained_w4_8_k1_correct"] == 3
    assert ov["h3_qat_4_k1_correct"] == 1
    assert ov["delta_cand_minus_ref_pp"] == 50.0
    assert ov["contingency"]["cand_only_correct"] == 2
    assert ov["contingency"]["ref_only_correct"] == 0
    assert ov["mcnemar_exact_two_sided_p"] == 0.5
    assert rep["cand_k1_operational"]["missing_confidence_count"] == 1
    assert rep["cand_k1_operational"]["truncation_count"] == 1

    # Dry-run CLI for trained_w4_8 K=1
    blind_p = tmp_path / "blind.jsonl"
    blind_p.write_text(json.dumps({"id": "q1", "category": "physics", "num_options": 4, "prompt": "Q?"}) + "\n", encoding="utf-8")
    capsys.readouterr()
    rc2 = gi2.main(["run", "--model", "trained_w4_8", "--blind-items", str(blind_p), "--seeds", "0"])
    assert rc2 == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["model"] == "trained_w4_8" and dry["seeds"] == [0] and dry["k_samples"] == 1 and dry["zero_gpu_launched"] is True

