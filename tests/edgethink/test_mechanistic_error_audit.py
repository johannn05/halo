"""CPU unit tests for scripts/edgethink/mechanistic_error_audit.py."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mechanistic_error_audit as mea  # noqa: E402


def test_pretransmission_gate_rejects_sealed_and_unknown_sources(tmp_path):
    dummy = tmp_path / "ok.jsonl"
    dummy.write_text("{}\n", encoding="utf-8")
    gate = mea.verify_pretransmission_gate(
        source_paths=[dummy],
        item_sources=["deepscaler_dev_math", "nemotron_science_mcq", "openr1_math"],
        repo_root=tmp_path,
    )
    assert gate["passed"] is True
    assert gate["baseten_data_use_terms"]["zero_data_retention_synchronous"] is True
    assert gate["baseten_data_use_terms"]["no_training_on_customer_data"] is True

    # Sealed reference/ path must be refused
    ref_dir = tmp_path / "reference"
    ref_dir.mkdir()
    sealed_file = ref_dir / "math500.jsonl"
    sealed_file.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="sealed reference"):
        mea.verify_pretransmission_gate(
            source_paths=[sealed_file], item_sources=["deepscaler_dev_math"], repo_root=tmp_path
        )

    # Unapproved source must be refused
    with pytest.raises(RuntimeError, match="unapproved"):
        mea.verify_pretransmission_gate(
            source_paths=[dummy], item_sources=["unknown_scraped_source"], repo_root=tmp_path
        )


def test_blinding_payload_and_human_packet_zero_leakage(tmp_path):
    items, keys, _ = mea.build_blinded_pilot_items(seed=20261209)
    assert len(items) == 200
    assert sum(1 for r in items if r["suite"] == "dev_math") == 140
    assert sum(1 for r in items if r["suite"] == "validation_160_v2") == 60
    assert len({r["blind_id"] for r in items}) == 200

    # Verify all 7 models present on dev_math and both models on val160
    dm_models = {k["model_id"] for k in keys if k["suite"] == "dev_math"}
    v160_models = {k["model_id"] for k in keys if k["suite"] == "validation_160_v2"}
    assert dm_models == {"stock_bf16", "google_w4_qat", "trained_w4_4", "h3_affine_4", "h3_qat_4", "g0_v5", "g1_v4"}
    assert v160_models == {"h3_qat_4", "g0_v5"}

    # Every judge payload must pass strict blinding assertion
    for it in items[:15]:
        payload = {"model": mea.CHEAP_MODEL, "messages": mea.build_judge_messages(it)}
        mea.assert_blind_payload_clean(payload)

    # Leaking a model tag must fail loudly
    with pytest.raises(RuntimeError, match="Blinding violation"):
        mea.assert_blind_payload_clean({"text": "output from h3_qat_4 model"})

    # Clean human packet export
    hp = tmp_path / "human_check_30.jsonl"
    info = mea.export_clean_human_packet(items, selected_blind_ids=[r["blind_id"] for r in items[:30]], out_path=hp)
    assert info["count"] == 30
    txt = hp.read_text(encoding="utf-8")
    for forbidden in ("h3_qat_4", "g0_v5", "g1_v4", "stock_bf16", "gold_strict_correct", "flash_label"):
        assert forbidden not in txt.lower()


def test_agreement_metrics_kappa_confusion_and_budget_cap():
    y1 = ["valid_reasoning", "valid_reasoning", "arithmetic_slip", "logic_leap", "loop_degeneration", "setup_misread"]
    y2 = ["valid_reasoning", "valid_reasoning", "arithmetic_slip", "setup_misread", "loop_degeneration", "setup_misread"]
    res = mea.compute_agreement_metrics(y1, y2, bootstrap_resamples=200, seed=42)
    assert res["n_paired"] == 6
    assert math.isclose(res["raw_agreement"], 5 / 6, rel_tol=1e-4)
    assert res["cohens_kappa"] > 0.75
    assert res["confusion_matrix_flash_rows_pro_cols"]["logic_leap"]["setup_misread"] == 1
    assert res["per_class"]["valid_reasoning"]["binary_kappa"] == 1.0

    # Parse and quote grounding
    parsed = mea.parse_judge_json(
        '{"label": "arithmetic_slip", "secondary_label": null, "ambiguous": false, '
        '"confidence": "high", "first_error_stage": "mid_derivation", '
        '"first_error_quote": "3 * 7 = 24", "rationale": "Miscomputed 3*7."}'
    )
    assert parsed["parse_ok"] is True and parsed["label"] == "arithmetic_slip"
    loc = mea.locate_first_error_token_position("Step 1: x=3. Step 2: 3 * 7 = 24. Done.", 100, "3 * 7 = 24", "mid_derivation")
    assert loc["matched"] is True and 40 <= loc["est_token_pos"] <= 70

    # Budget cap refusal works strictly
    tiny_budget = mea.Budget(cap_usd=0.00001)
    dummy_item = {
        "blind_id": "blind_000000000001",
        "suite": "dev_math",
        "problem": "Find 2+2.",
        "trajectory": "2+2=4",
        "raw_num_tokens": 10,
        "raw_truncated_flag": False,
    }
    out = mea.annotate_one(dummy_item, model=mea.CHEAP_MODEL, budget=tiny_budget, max_tokens=2048, headers={})
    assert out["skipped_budget"] is True
    assert tiny_budget.spent == 0.0
