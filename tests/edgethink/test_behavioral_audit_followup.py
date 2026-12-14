"""CPU unit tests for human_check_review.py, --score-human-check, and pilot200_controlled_analysis.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.edgethink import human_check_review as hcr
from scripts.edgethink import mechanistic_error_audit as mea
from scripts.edgethink import pilot200_controlled_analysis as pca


def _write_synthetic_audit_fixture(tmp_path: Path):
    packet = []
    flash_rows = []
    pro_rows = []
    bk_rows = []
    labels = ["valid_reasoning", "logic_leap", "arithmetic_slip", "valid_reasoning"]
    for i, lbl in enumerate(labels):
        bid = f"blind_00000000000{i}"
        packet.append({
            "blind_id": bid,
            "suite": "dev_math",
            "problem": f"Solve x + {i} = {i + 2}.",
            "trajectory": f"<|channel>thought\nx = 2 step {i}<channel|>\\boxed{{2}}",
            "trajectory_truncated_for_audit": False,
            "raw_num_tokens": 100 + i * 50,
            "raw_truncated_flag": False,
            "allowed_labels": list(hcr.ALLOWED_LABELS),
        })
        flash_rows.append({
            "blind_id": bid,
            "parsed": {"parse_ok": True, "label": lbl, "ambiguous": False, "first_error_quote": None, "first_error_stage": "none", "rationale": "ok"},
            "usage": {"prompt_tokens": 500, "completion_tokens": 120},
        })
        # Item 3 simulates Pro length truncation -> unclassifiable
        pro_lbl = mea.UNCLASSIFIABLE_LABEL if i == 3 else lbl
        pro_rows.append({
            "blind_id": bid,
            "finish_reason": "length" if i == 3 else "stop",
            "parsed": {"parse_ok": i != 3, "label": pro_lbl, "ambiguous": False, "first_error_quote": None, "first_error_stage": "none", "rationale": ""},
        })
        bk_rows.append({
            "blind_id": bid,
            "suite": "dev_math",
            "prompt_id": f"p_{i}",
            "source": "deepscaler_dev_math",
            "domain": "math",
            "model_id": "h3_qat_4",
            "seed": 0,
            "gold_strict_correct": lbl == "valid_reasoning",
            "raw_num_tokens": 100 + i * 50,
            "raw_truncated_flag": False,
            "trajectory_sha256": "0" * 64,
        })

    pkt_path = tmp_path / "human_check_30.jsonl"
    pkt_path.write_text("\n".join(json.dumps(r) for r in packet) + "\n", encoding="utf-8")
    flash_path = tmp_path / "pilot200_flash_raw.jsonl"
    flash_path.write_text("\n".join(json.dumps(r) for r in flash_rows) + "\n", encoding="utf-8")
    pro_path = tmp_path / "pilot50_pro_raw.jsonl"
    pro_path.write_text("\n".join(json.dumps(r) for r in pro_rows) + "\n", encoding="utf-8")
    bk_path = tmp_path / "blinding_key.json"
    bk_path.write_text(json.dumps({"rows": bk_rows}), encoding="utf-8")
    return pkt_path, flash_path, pro_path, bk_path, packet, labels


def test_blinding_guard_rejects_leaked_keys():
    with pytest.raises(ValueError, match="blinding violation"):
        hcr.assert_packet_strictly_blind([{"blind_id": "b1", "model_id": "h3_qat_4"}])
    with pytest.raises(ValueError, match="blinding violation"):
        hcr.assert_packet_strictly_blind([{"blind_id": "b1", "flash_label": "logic_leap"}])


def test_human_review_save_resume_lock_and_score_human_check(tmp_path):
    pkt_path, flash_path, pro_path, bk_path, packet, labels = _write_synthetic_audit_fixture(tmp_path)
    out_path = tmp_path / "completed.jsonl"
    lock_path = tmp_path / "locked.json"

    # Partial save -> locking must refuse
    saved = {}
    for row, lbl in zip(packet[:2], labels[:2]):
        saved[row["blind_id"]] = hcr.validate_human_annotation(
            {
                "blind_id": row["blind_id"],
                "suite": row["suite"],
                "human_derivation_valid": lbl == "valid_reasoning",
                "human_final_answer_correct": "correct" if lbl == "valid_reasoning" else "incorrect",
                "human_label": lbl,
                "human_error_location_stage": "none" if lbl == "valid_reasoning" else "mid_25_60pct",
                "human_self_correction": "none",
                "human_uncertainty": "low",
                "human_ambiguous": False,
                "human_notes": "test note",
            },
            trajectory=row["trajectory"],
        )
    hcr.save_annotations_atomic(packet, saved, out_path, lock_path)
    with pytest.raises(ValueError, match="incomplete"):
        hcr.lock_human_annotations(pkt_path, out_path, lock_path)

    # Scoring before lock must refuse!
    with pytest.raises(RuntimeError, match="Human lockfile missing"):
        mea.score_human_check(
            human_completed_path=out_path,
            human_lock_path=lock_path,
            flash_raw_path=flash_path,
            pro_raw_path=pro_path,
            blinding_key_path=bk_path,
        )

    # Finish remaining items, lock, and verify edits after lock are refused
    for row, lbl in zip(packet[2:], labels[2:]):
        saved[row["blind_id"]] = hcr.validate_human_annotation(
            {
                "blind_id": row["blind_id"],
                "suite": row["suite"],
                "human_derivation_valid": lbl == "valid_reasoning",
                "human_final_answer_correct": "correct" if lbl == "valid_reasoning" else "incorrect",
                "human_label": lbl,
                "human_error_location_stage": "none" if lbl == "valid_reasoning" else "late_60_100pct",
                "human_self_correction": "successful_self_correction" if lbl == "valid_reasoning" else "none",
                "human_uncertainty": "medium",
                "human_ambiguous": False,
                "human_notes": "",
            },
            trajectory=row["trajectory"],
        )
    hcr.save_annotations_atomic(packet, saved, out_path, lock_path)
    lock_doc = hcr.lock_human_annotations(pkt_path, out_path, lock_path)
    assert lock_doc["count"] == 4
    assert lock_doc["locked_before_auditor_reveal"] is True

    with pytest.raises(RuntimeError, match="LOCKED"):
        hcr.save_annotations_atomic(packet, saved, out_path, lock_path)

    # Now --score-human-check succeeds and separates ITT vs parsed Pro denominators!
    score = mea.score_human_check(
        human_completed_path=out_path,
        human_lock_path=lock_path,
        flash_raw_path=flash_path,
        pro_raw_path=pro_path,
        blinding_key_path=bk_path,
        bootstrap_resamples=100,
    )
    den = score["denominators_and_overlap"]
    assert den["flash_overlap_n"] == 4
    assert den["pro_overlap_itt_n"] == 4
    assert den["pro_overlap_parsed_n"] == 3
    assert den["pro_truncated_in_human_packet_n"] == 1
    assert score["human_vs_flash"]["cohens_kappa"] == 1.0
    assert score["human_vs_pro_parsed"]["cohens_kappa"] == 1.0
    assert score["human_vs_pro_itt"]["raw_agreement"] == 0.75
    assert score["scaling_validation_gate"]["scaling_authorized"] is False


def test_controlled_analysis_runs_cleanly_on_pilot200():
    log_dir = mea.REPO_ROOT / "logs" / "mechanistic_audit"
    if not (log_dir / "blinding_key.json").is_file():
        pytest.skip("local untracked pilot200 logs not present")
    report = pca.run_controlled_analysis(log_dir=log_dir)
    assert report["integrity"]["total_rows"] == 200
    assert report["integrity"]["trajectory_sha256_verified"] == 200
    assert report["human_check_30_overlap_and_denominators"]["pro_overlap_itt_n"] == 30
    assert report["human_check_30_overlap_and_denominators"]["pro_overlap_parsed_n"] == 27
    adj = report["strict_vs_validity_adjudication"]
    assert adj["strict_agreement_rate"] == 0.715
    assert adj["cell_30_gold_ok_flash_error_count"] == 30
    assert adj["cell_27_gold_wrong_flash_valid_count"] == 27
    assert all(x["requires_human_adjudication"] for x in adj["cell_30_items"])
    assert all(x["requires_human_adjudication"] for x in adj["cell_27_items"])
    # Verify prefix censoring includes all four cutoffs
    dm_h3 = report["controlled_first_error_timing"]["by_suite_and_model"]["dev_math"]["h3_qat_4"]
    assert set(dm_h3["prefix_censoring"].keys()) == {"T_512", "T_1024", "T_2048", "T_3072"}
    assert report["validated_flash_scaling_costs"]["scaling_authorized"] is False
