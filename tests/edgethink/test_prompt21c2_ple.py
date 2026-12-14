"""CPU unit tests for Prompt #21C2 native PLE compression probe."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import ple_probe_21c2 as ple  # noqa: E402

pytestmark = pytest.mark.cpu
MANIFEST = json.loads((REPO_ROOT / "manifests" / "gemma4_module_manifest.json").read_text(encoding="utf-8"))
DECODER_PATHS = [m["path"] for m in MANIFEST["modules"] if m["quantized"]]


def test_ple_ignore_list_excludes_ple_and_protects_all_decoder_linears_and_embed_tokens():
    ignore = ple.ple_only_ignore_list(MANIFEST["modules"])
    ignore_set = set(ignore)
    assert len(ignore) == len(ignore_set)
    # PLE must NOT be ignored under any prefix variant.
    assert "model.language_model.embed_tokens_per_layer" not in ignore_set
    assert "language_model.embed_tokens_per_layer" not in ignore_set
    assert "language_model.model.embed_tokens_per_layer" not in ignore_set
    # embed_tokens and lm_head MUST be ignored.
    assert {"model.language_model.embed_tokens", "language_model.model.embed_tokens"} <= ignore_set
    assert {"lm_head", "model.lm_head", "language_model.lm_head"} <= ignore_set
    # Every single one of the 258 decoder linears MUST be ignored (strict isolation).
    assert len(DECODER_PATHS) == 258
    for path in DECODER_PATHS:
        assert path in ignore_set, f"decoder linear missing from PLE-only ignore: {path}"
    # Fused vLLM projections (qkv_proj, gate_up_proj) MUST also be ignored.
    assert "language_model.model.layers.0.self_attn.qkv_proj" in ignore_set
    assert "language_model.model.layers.41.mlp.gate_up_proj" in ignore_set
    # Per-layer projections and towers MUST be ignored.
    assert "model.language_model.per_layer_model_projection" in ignore_set
    assert "model.language_model.layers.0.per_layer_input_gate" in ignore_set
    assert "model.language_model.layers.0.per_layer_projection" in ignore_set


def test_quantize_embedding_int8_channel_and_group_and_fp8_and_int4():
    torch.manual_seed(42)
    w = (torch.randn((32, 256), dtype=torch.float32) * 0.1).to(torch.bfloat16)

    # INT8 per-channel
    scheme_i8c = next(s for s in ple.STAGE0_SCHEME_CANDIDATES if s["name"] == "int8_channel")
    qt, deq = ple.quantize_embedding_tensor(w, scheme_i8c, scale_dtype=torch.bfloat16, scale_ndim=2)
    assert qt["weight"].dtype == torch.int8 and qt["weight"].shape == (32, 256)
    assert qt["weight_scale"].dtype == torch.bfloat16 and qt["weight_scale"].shape == (32, 1)
    assert (deq.float() - w.float()).abs().max().item() < 0.01

    # INT8 per-group g=128
    scheme_i8g = next(s for s in ple.STAGE0_SCHEME_CANDIDATES if s["name"] == "int8_group128")
    qt_g, deq_g = ple.quantize_embedding_tensor(w, scheme_i8g, scale_dtype=torch.bfloat16, scale_ndim=2)
    assert qt_g["weight"].dtype == torch.int8 and qt_g["weight_scale"].shape == (32, 2)
    assert (deq_g.float() - w.float()).abs().max().item() < 0.01

    # FP8 per-channel
    scheme_fp8 = next(s for s in ple.STAGE0_SCHEME_CANDIDATES if s["name"] == "fp8_channel")
    qt_f, deq_f = ple.quantize_embedding_tensor(w, scheme_fp8, scale_dtype=torch.float32, scale_ndim=2)
    assert qt_f["weight"].dtype == torch.float8_e4m3fn and qt_f["weight_scale"].shape == (32, 1)
    assert (deq_f.float() - w.float()).abs().max().item() < 0.03

    # INT4 pack-quantized g=128
    scheme_i4 = next(s for s in ple.STAGE0_SCHEME_CANDIDATES if s["name"] == "int4_pack_g128")
    qt_4, deq_4 = ple.quantize_embedding_tensor(
        w, scheme_i4, scale_dtype=torch.bfloat16, scale_ndim=2, weight_param_name="weight_packed"
    )
    assert qt_4["weight_packed"].dtype == torch.int32 and qt_4["weight_packed"].shape == (32, 32)
    assert qt_4["weight_scale"].shape == (32, 2)
    assert qt_4["weight_shape"].tolist() == [32, 256]
    # Verify exact packed bytes represent 4x compression on weights alone.
    assert qt_4["weight_packed"].numel() * 4 == (w.numel() * 2) // 4


def test_pack_ple_preserves_embed_tokens_and_all_258_decoder_linears(tmp_path, monkeypatch):
    # Create a tiny synthetic checkpoint containing PLE, embed_tokens, and all 258 tiny decoder weights.
    stock_dir = tmp_path / "stock"
    stock_dir.mkdir()
    torch.manual_seed(7)
    tensors = {
        ple.PLE_WEIGHT_KEY: (torch.randn((64, 128), dtype=torch.float32) * 0.05).to(torch.bfloat16),
        ple.EMBED_TOKENS_KEY: (torch.randn((64, 16), dtype=torch.float32) * 0.05).to(torch.bfloat16),
    }
    for path in DECODER_PATHS:
        tensors[f"{path}.weight"] = (torch.randn((4, 4), dtype=torch.float32) * 0.05).to(torch.bfloat16)
    save_file(tensors, str(stock_dir / "model.safetensors"))
    (stock_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
    (stock_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    scheme = dict(next(s for s in ple.STAGE0_SCHEME_CANDIDATES if s["name"] == "int8_channel"))
    scheme["winning_attempt"] = {
        "scale_dtype": "torch.bfloat16",
        "scale_ndim": 2,
        "weight_param_name": "weight",
        "targets": [r"re:.*embed_tokens_per_layer$"],
    }
    scheme_path = tmp_path / "scheme.json"
    scheme_path.write_text(json.dumps(scheme), encoding="utf-8")
    out_dir = tmp_path / "packed"
    out_json = tmp_path / "pack_report.json"

    args = ple.argparse.Namespace(stock_dir=stock_dir, scheme_json=scheme_path, out_dir=out_dir, out=out_json)
    assert ple.pack_ple(args) == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["embed_tokens_unchanged"] is True
    assert rep["lm_head_tie_preserved"] is True
    assert rep["decoder_linears_all_unchanged"] is True
    assert rep["decoder_linears_unchanged_count"] == 258
    assert rep["serialized_ple_total_bytes"] < rep["stock_ple_bytes"] * 0.55

    packed_tensors = load_file(str(out_dir / "model.safetensors"))
    assert packed_tensors[ple.PLE_WEIGHT_KEY].dtype == torch.int8
    assert f"{ple.PLE_MODULE_PATH}.weight_scale" in packed_tensors
    assert torch.equal(packed_tensors[ple.EMBED_TOKENS_KEY], tensors[ple.EMBED_TOKENS_KEY])
    assert "lm_head.weight" not in packed_tensors


def test_filter_screen_requests_and_job_command_timeout_enforcement():
    reqs = (
        [{"id": f"dev_math::{i}", "prompt": "p", "seed": 0} for i in range(150)]
        + [{"id": f"mmlu_pro_non_math::{i}", "prompt": "p", "seed": 0} for i in range(240)]
        + [{"id": f"ifeval::{i}", "prompt": "p", "seed": 0} for i in range(160)]
        + [{"id": f"bfcl_tool_use::{i}", "prompt": "p", "seed": 0} for i in range(160)]
    )
    screen = ple.filter_screen_requests(reqs)
    assert len(screen) == 390
    lat = ple.latency_prompts(reqs)
    assert len(lat) == 4

    cmd = ple.job_command(bucket="u/b", mode="int8", timeout="30m", submit=False)
    assert "--name" in cmd and cmd[cmd.index("--name") + 1] == "edgethink-21c2-int8"
    assert "deploy_21c2/_inputs/int8" in cmd[-1]
    with pytest.raises(ValueError, match="exceeds"):
        ple.job_command(bucket="u/b", mode="int8", timeout="45m", submit=False)


def test_evaluate_int8_gates_strictly_requires_all_four():
    passing = {
        "stage0": {"best_int4_scheme": {"name": "int4_pack_g128"}},
        "stage1": {
            "ple_kept_quantized_in_vram": True,
            "served": {
                "stock_bf16": {"weights_gib": 15.36},
                "ple_quant": {
                    "returncode": 0,
                    "weights_gib": 12.60,
                    "parity_against_stock_bf16": {"top1_agreement": 0.992, "has_non_finite": False},
                },
            },
            "behavioral_screen": {"passed": True},
        },
    }
    res = ple.evaluate_int8_gates(passing)
    assert res["ready_for_job2_pending_score_review"] is True
    assert res["resident_vram_drop_gib"] == pytest.approx(2.76)

    # Failing VRAM drop (< 2.0 GiB) must block Job 2
    failing = json.loads(json.dumps(passing))
    failing["stage1"]["served"]["ple_quant"]["weights_gib"] = 14.50
    assert ple.evaluate_int8_gates(failing)["ready_for_job2_pending_score_review"] is False

    # Missing INT4 support in Stage 0 must block Job 2
    no_int4 = json.loads(json.dumps(passing))
    no_int4["stage0"]["best_int4_scheme"] = None
    assert ple.evaluate_int8_gates(no_int4)["ready_for_job2_pending_score_review"] is False
