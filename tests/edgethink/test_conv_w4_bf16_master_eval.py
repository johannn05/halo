"""CPU unit tests for Option C continuous-master BF16 diagnostic runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import conv_w4_bf16_master_eval as diag  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402


def _make_synthetic_stock_and_master(tmp_path: Path) -> tuple[Path, Path, Path, list[str]]:
    stock_dir = tmp_path / "stock"
    stock_dir.mkdir()
    dec_keys = [
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.mlp.down_proj.weight",
    ]
    non_dec_keys = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
    ]
    stock_tensors = {
        dec_keys[0]: torch.ones((4, 4), dtype=torch.bfloat16),
        dec_keys[1]: torch.full((4, 4), 2.0, dtype=torch.bfloat16),
        non_dec_keys[0]: torch.full((8, 4), 3.0, dtype=torch.bfloat16),
        non_dec_keys[1]: torch.ones((4,), dtype=torch.bfloat16),
    }
    save_file(stock_tensors, str(stock_dir / "model.safetensors"), metadata={"format": "pt"})
    (stock_dir / "config.json").write_text(json.dumps({"model_type": "gemma4", "dtype": "bfloat16"}), encoding="utf-8")
    (stock_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    # Ensure any stray index json is NOT copied into single-file output
    (stock_dir / "model.safetensors.index.json").write_text("{}", encoding="utf-8")

    master_path = tmp_path / "decoder_master.safetensors"
    master_tensors = {
        dec_keys[0]: torch.full((4, 4), 1.5, dtype=torch.bfloat16),
        dec_keys[1]: torch.full((4, 4), 2.5, dtype=torch.bfloat16),
    }
    save_file(master_tensors, str(master_path), metadata={"format": "pt"})

    sha = diag._file_sha256(master_path)
    train_report = tmp_path / "train_report.json"
    train_report.write_text(
        json.dumps({"passed": True, "decoder_master": {"sha256": sha, "bytes": master_path.stat().st_size}}),
        encoding="utf-8",
    )
    return stock_dir, master_path, train_report, dec_keys


def test_build_and_verify_bf16_master_checkpoint_passes_and_verifies_invariants(tmp_path: Path) -> None:
    stock_dir, master_path, train_report, dec_keys = _make_synthetic_stock_and_master(tmp_path)
    out_dir = tmp_path / "merged"

    res = diag.build_and_verify_bf16_master_checkpoint(
        stock_dir=stock_dir,
        master_path=master_path,
        train_report_path=train_report,
        out_dir=out_dir,
        decoder_keys=dec_keys,
        expected_master_sha256=diag._file_sha256(master_path),
        expected_master_bytes=master_path.stat().st_size,
        expected_non_decoder_count=2,
    )
    assert res["decoder_tensors_verified_bf16"] == 2
    assert res["decoder_tensors_changed_vs_stock"] == 2
    assert res["non_decoder_tensors_verified_unchanged"] == 2
    assert res["config_has_quantization_config"] is False
    assert res["deployment_quantization_absent"] is True
    assert res["stock_decoder_bf16_sha256"] != res["merged_decoder_bf16_sha256"]
    assert not (out_dir / "model.safetensors.index.json").exists()
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "tokenizer.json").is_file()

    written = load_file(str(out_dir / "model.safetensors"))
    assert torch.equal(written[dec_keys[0]], torch.full((4, 4), 1.5, dtype=torch.bfloat16))
    assert torch.equal(written["model.language_model.embed_tokens.weight"], torch.full((8, 4), 3.0, dtype=torch.bfloat16))


def test_build_and_verify_rejects_bad_sha_quant_config_and_noop_overlay(tmp_path: Path) -> None:
    stock_dir, master_path, train_report, dec_keys = _make_synthetic_stock_and_master(tmp_path)

    # 1. SHA mismatch rejected
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        diag.build_and_verify_bf16_master_checkpoint(
            stock_dir=stock_dir,
            master_path=master_path,
            train_report_path=train_report,
            out_dir=tmp_path / "m1",
            decoder_keys=dec_keys,
            expected_master_sha256="0" * 64,
            expected_master_bytes=master_path.stat().st_size,
            expected_non_decoder_count=2,
        )

    # 2. quantization_config in config.json rejected
    (stock_dir / "config.json").write_text(
        json.dumps({"model_type": "gemma4", "quantization_config": {"quant_method": "compressed-tensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="quantization_config"):
        diag.build_and_verify_bf16_master_checkpoint(
            stock_dir=stock_dir,
            master_path=master_path,
            train_report_path=train_report,
            out_dir=tmp_path / "m2",
            decoder_keys=dec_keys,
            expected_master_sha256=diag._file_sha256(master_path),
            expected_master_bytes=master_path.stat().st_size,
            expected_non_decoder_count=2,
        )

    # 3. No-op overlay (identical to stock) rejected
    (stock_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
    noop_master = tmp_path / "noop.safetensors"
    stock_t = load_file(str(stock_dir / "model.safetensors"))
    save_file({k: stock_t[k] for k in dec_keys}, str(noop_master), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="0 changed decoder tensors"):
        diag.build_and_verify_bf16_master_checkpoint(
            stock_dir=stock_dir,
            master_path=noop_master,
            train_report_path=None,
            out_dir=tmp_path / "m3",
            decoder_keys=dec_keys,
            expected_master_sha256=diag._file_sha256(noop_master),
            expected_master_bytes=noop_master.stat().st_size,
            expected_non_decoder_count=2,
        )


def test_audit_vllm_bf16_log_distinguishes_bf16_from_quantized() -> None:
    clean_log = (
        "INFO: dtype=torch.bfloat16, quantization=None\n"
        "INFO: Model loading took 15.65 GiB and 21.3 seconds\n"
    )
    ok = diag.audit_vllm_bf16_log(clean_log)
    assert ok["unquantized_bf16_confirmed"] is True
    assert ok["loaded_model_weights_gib"] == pytest.approx(15.65)

    quant_log = (
        "INFO: quantization=compressed-tensors\n"
        "INFO: Using MarlinLinearKernel\n"
        "INFO: Model loading took 5.97 GiB\n"
    )
    bad = diag.audit_vllm_bf16_log(quant_log)
    assert bad["unquantized_bf16_confirmed"] is False
    assert bad["quantization_log_hits"]


def test_option_c_bundle_cap_and_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = diag.eval_bundle()
    assert bundle.flavor == "rtx-pro-6000"
    assert bundle.timeout_minutes == 17
    assert bundle.cap_dollars == pytest.approx(0.83)
    assert bundles.worst_case_dollars(bundle) == pytest.approx(17 * 2.75 / 60.0)
    assert bundles.require_within_cap(bundle, 0.033) <= 0.83
    assert bundle.staged_bytes <= 25_000_000  # compact reports only; zero model weights

    # Use real local frozen manifest when present; in a clean clone (where untracked artifacts/generation/
    # and logs/22f/ are excluded from git), exercise the identical SHA-256 verification path on a
    # public-safe synthetic fixture without publishing restricted/untracked files.
    real_manifest = diag.conv_w4.LOG_DIR_22F / "frozen_requests_710_manifest.json"
    if not real_manifest.is_file():
        log_dir = tmp_path / "logs_22f"
        gen_dir = tmp_path / "gen"
        log_dir.mkdir(parents=True)
        gen_dir.mkdir(parents=True)
        req_file = gen_dir / "requests.jsonl"
        req_file.write_text('{"id":"dev_math::synth-1","prompt":"Compute 2+2.","seed":0}\n', encoding="utf-8")
        sanity_file = gen_dir / "sanity.json"
        sanity_file.write_text('[{"id":"sanity-1","prompt":"Hi"}]\n', encoding="utf-8")
        (log_dir / "frozen_requests_710_manifest.json").write_text(
            json.dumps(
                {
                    "seeds": {"0": {"path": str(req_file), "sha256": diag._file_sha256(req_file)}},
                    "sanity": {"path": str(sanity_file), "sha256": diag._file_sha256(sanity_file)},
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(diag.conv_w4, "LOG_DIR_22F", log_dir)
        monkeypatch.setattr(diag.conv_w4, "GENERATION_DIR", gen_dir)

    uploads = diag.eval_uploads()
    assert set(uploads.keys()) == {"requests_seed0.jsonl", "sanity.json"}
