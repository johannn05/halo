"""CPU unit tests for scripts/edgethink/build_dataset_release_bundle.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.edgethink import build_dataset_release_bundle as bdr


def test_pointer_mode_strips_quarantined_solutions_and_roundtrips_with_sha_check():
    # OpenR1 row with quarantined NuminaMath human solution + Nemotron CC BY 4.0 row
    rows = [
        {
            "id": "wave_g2/openr1_math/uuid-1",
            "source": "openr1_math",
            "problem": "Prove that x^2 + 1 != 0 for real x.",
            "raw_text": "raw copy",
            "gold": "0",
            "normalized_text_sha256": "abc123",
            "provenance": {"row_identity": {"file": "train-0.parquet", "row": 5, "uuid": "uuid-1"}},
            "reference_solution": {"model_generated": False, "text": "COPYRIGHTED SCRAPED HUMAN SOLUTION"},
        },
        {
            "id": "wave_g2/nemotron/uuid-2",
            "source": "nemotron_science_rqa",
            "problem": "What is the molar mass of H2O?",
            "gold": "18.015",
        },
    ]
    ptr_rows, stats = bdr.sanitize_validation_160_rows(rows, mode="pointer")
    assert stats["quarantined_reference_solutions_stripped"] == 1
    assert stats["pointer_replaced_rows"] == 1
    assert stats["permissive_direct_rows"] == 1
    assert "reference_solution" not in ptr_rows[0]
    assert "problem" not in ptr_rows[0]
    assert "raw_text" not in ptr_rows[0]
    assert ptr_rows[0]["problem_pointer"]["upstream_repo"] == "open-r1/OpenR1-Math-220k"
    assert ptr_rows[1]["problem"] == "What is the molar mass of H2O?"

    # Even in full mode, quarantined NuminaMath human solutions MUST be stripped!
    full_rows, stats_full = bdr.sanitize_validation_160_rows(rows, mode="full")
    assert "reference_solution" not in full_rows[0]
    assert stats_full["quarantined_reference_solutions_stripped"] == 1

    # Hash-verified reconstruction succeeds on exact upstream text and fails loud on altered text!
    rebuilt = bdr.reconstruct_pointer_rows(
        ptr_rows, {"wave_g2/openr1_math/uuid-1": "Prove that x^2 + 1 != 0 for real x."}
    )
    assert rebuilt[0]["problem"] == "Prove that x^2 + 1 != 0 for real x."

    with pytest.raises(ValueError, match="SHA-256"):
        bdr.reconstruct_pointer_rows(ptr_rows, {"wave_g2/openr1_math/uuid-1": "TAMPERED TEXT"})


def test_sft_pointer_keeps_locally_generated_assistant_trace_and_blocks_sealed_paths():
    sft_rows = [
        {
            "id": "sft20a/train_math/7967/g6",
            "category": "math",
            "source": "student:pilot_b1",
            "messages": json.dumps([
                {"role": "user", "content": "Find 2+2."},
                {"role": "assistant", "content": "<|channel>thought\n4<channel|>\\boxed{4}"},
            ]),
        },
        {
            "id": "instruction_following/tulu-1",
            "category": "instruction_following",
            "source": "allenai/tulu-3",
            "messages": json.dumps([
                {"role": "user", "content": "Write 3 sentences."},
                {"role": "assistant", "content": "One. Two. Three."},
            ]),
        },
    ]
    out, stats = bdr.sanitize_sft_rows(sft_rows, mode="pointer")
    assert stats["pointer_replaced_math_rows"] == 1
    assert stats["direct_text_rows"] == 1
    assert out[0]["messages"][0]["content"] is None
    assert out[0]["messages"][0]["prompt_pointer"]["source_key"] == "7967"
    assert out[0]["messages"][1]["content"] == "<|channel>thought\n4<channel|>\\boxed{4}"
    assert out[1]["messages"][0]["content"] == "Write 3 sentences."

    rebuilt = bdr.reconstruct_pointer_rows(out, {"7967": "Find 2+2."})
    assert rebuilt[0]["messages"][0]["content"] == "Find 2+2."

    # Verify train_math_v4/ source_key extraction & legacy-pointer normalization both reconstruct cleanly
    v4_rows = [
        {
            "id": "sft20a/train_math_v4/1708/g7",
            "category": "math",
            "source": "student:pilot_b1",
            "messages": json.dumps([
                {"role": "user", "content": "Solve x+1=3."},
                {"role": "assistant", "content": "<|channel>thought\n2<channel|>\\boxed{2}"},
            ]),
        }
    ]
    out_v4, _ = bdr.sanitize_sft_rows(v4_rows, mode="pointer")
    assert out_v4[0]["messages"][0]["prompt_pointer"]["source_key"] == "1708"
    # Simulate legacy a7af9386 unnormalized source_key still reconstructing deterministically
    out_v4[0]["messages"][0]["prompt_pointer"]["source_key"] = "sft20a/train_math_v4/1708/g7"
    rebuilt_v4 = bdr.reconstruct_pointer_rows(out_v4, {"1708": "Solve x+1=3."})
    assert rebuilt_v4[0]["messages"][0]["content"] == "Solve x+1=3."

    with pytest.raises(RuntimeError, match="forbidden"):
        bdr.assert_path_allowed_for_public_dataset(Path("reference/datasets/math500.jsonl"))
    with pytest.raises(RuntimeError, match="forbidden"):
        bdr.assert_path_allowed_for_public_dataset(Path("owner/final300_gold.jsonl"))


def test_tokenize_reconstructed_calibration_fails_closed_on_hash_mismatch(tmp_path, monkeypatch):
    import calibration_rows as cal_mod

    src = tmp_path / "calibration_rows_172.jsonl"
    src.write_text(
        json.dumps(
            {
                "id": "train_math/1/s0",
                "set": "calibration",
                "group": "math",
                "category": "math",
                "messages": [{"role": "user", "content": "1+1?"}, {"role": "assistant", "content": "2"}],
                "tools": None,
                "num_tokens": 5,
                "supervised_tokens": 2,
                "input_ids_sha256": "0" * 64,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class _FakeTok:
        pass

    monkeypatch.setattr(cal_mod.mixer.Gemma4MaskTokens, "from_tokenizer", classmethod(lambda cls, tok: object()))
    monkeypatch.setattr(cal_mod.training_mix, "train_template_text", lambda: "tmpl")
    monkeypatch.setattr(cal_mod.training_mix, "render_as_halo", lambda tok, row, tmpl: [1, 2, 3, 4, 5])
    monkeypatch.setattr(cal_mod.mixer, "build_gemma4_multiturn_assistant_mask", lambda ids, t: [-100, -100, -100, 4, 5])
    with pytest.raises(ValueError, match="input_ids SHA-256"):
        cal_mod.tokenize_reconstructed_calibration_rows(src, tmp_path / "out.jsonl", tokenizer=_FakeTok())
