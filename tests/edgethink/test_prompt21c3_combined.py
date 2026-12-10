"""CPU unit tests for Prompt #21C3 combined decoder + PLE deployment verification."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import combined_deploy_21c3 as c3  # noqa: E402
import ple_probe_21c2 as ple  # noqa: E402

pytestmark = pytest.mark.cpu
MANIFEST = json.loads((REPO_ROOT / "manifests" / "gemma4_module_manifest.json").read_text(encoding="utf-8"))
MODULES = MANIFEST["modules"]
DECODER_PATHS = [m["path"] for m in MODULES if m["quantized"]]


def test_combined_ignore_list_excludes_all_258_decoder_linears_and_ple_while_keeping_frozen_modules():
    ignore = c3.combined_ignore_list(MODULES)
    ignore_set = set(ignore)
    assert len(ignore) == len(ignore_set)
    assert len(DECODER_PATHS) == 258

    # 1) ZERO of the 258 decoder linears (or their bare/vLLM/fused variants) may appear in ignore.
    for path in DECODER_PATHS:
        bare = path.removeprefix("model.")
        vllm_name = "language_model.model." + bare.removeprefix("language_model.")
        assert path not in ignore_set, f"decoder linear unexpectedly ignored: {path}"
        assert bare not in ignore_set, f"bare decoder linear unexpectedly ignored: {bare}"
        assert vllm_name not in ignore_set, f"vLLM decoder linear unexpectedly ignored: {vllm_name}"
    assert "language_model.model.layers.0.self_attn.qkv_proj" not in ignore_set
    assert "language_model.model.layers.41.mlp.gate_up_proj" not in ignore_set

    # 2) PLE must NOT be in ignore under any prefix variant.
    assert "model.language_model.embed_tokens_per_layer" not in ignore_set
    assert "language_model.embed_tokens_per_layer" not in ignore_set
    assert "language_model.model.embed_tokens_per_layer" not in ignore_set

    # 3) embed_tokens, lm_head, vision/audio towers, norms, and per-layer projections/gates MUST be ignored.
    assert {"model.language_model.embed_tokens", "language_model.model.embed_tokens"} <= ignore_set
    assert {"lm_head", "model.lm_head", "language_model.lm_head"} <= ignore_set
    assert "model.vision_tower.patch_embedder.input_proj" in ignore_set
    assert "model.audio_tower.layers.0.feed_forward.ffw_layer_1.linear" in ignore_set or any(
        "audio_tower" in x for x in ignore_set
    )
    assert "model.language_model.per_layer_model_projection" in ignore_set
    assert "model.language_model.layers.0.per_layer_input_gate" in ignore_set
    assert "model.language_model.layers.0.per_layer_projection" in ignore_set
    assert "model.language_model.norm" in ignore_set
    assert "model.language_model.layers.0.input_layernorm" in ignore_set


def test_combined_quantization_config_schema_for_all_four_combined_configs_and_mixed_w3w4():
    # 1) Arm B Marlin + INT8 / INT4 PLE
    for cfg_name, ple_bits in (("arm_b_marlin_ple_int8", 8), ("arm_b_marlin_ple_int4", 4)):
        qcfg = c3.build_combined_quantization_config(cfg_name, MODULES)
        assert qcfg["quant_method"] == "compressed-tensors"
        assert qcfg["format"] == "pack-quantized"
        assert qcfg["quantization_status"] == "compressed"
        assert set(qcfg["config_groups"]) == {"group_0", "group_1"}
        g0 = qcfg["config_groups"]["group_0"]
        g1 = qcfg["config_groups"]["group_1"]
        assert g0["targets"] == ["Linear"] and g0["format"] == "pack-quantized"
        assert g0["weights"]["num_bits"] == 4 and g0["weights"]["group_size"] == 64 and g0["weights"]["symmetric"] is True
        assert g1["targets"] == [r"re:.*embed_tokens_per_layer$"] and g1["format"] == "pack-quantized"
        assert (
            g1["weights"]["num_bits"] == ple_bits
            and g1["weights"]["group_size"] == 128
            and g1["weights"]["symmetric"] is True
            and g1["weights"]["type"] == "int"
        )
        assert ple.PLE_MODULE_PATH not in set(qcfg["ignore"])
        assert DECODER_PATHS[0] not in set(qcfg["ignore"])

    # 2) 5c_nosmooth Humming + INT8 / INT4 PLE
    for cfg_name, ple_bits in (("5c_humming_ple_int8", 8), ("5c_humming_ple_int4", 4)):
        qcfg = c3.build_combined_quantization_config(cfg_name, MODULES)
        assert qcfg["format"] == "pack-quantized"
        g0 = qcfg["config_groups"]["group_0"]
        g1 = qcfg["config_groups"]["group_1"]
        assert g0["targets"] == ["Linear"] and g0["format"] == "pack-quantized"
        assert g0["weights"]["num_bits"] == 3 and g0["weights"]["group_size"] == 32 and g0["weights"]["symmetric"] is False
        assert g1["targets"] == [r"re:.*embed_tokens_per_layer$"] and g1["format"] == "pack-quantized"
        assert g1["weights"]["num_bits"] == ple_bits and g1["weights"]["group_size"] == 128 and g1["weights"]["symmetric"] is True

    # 3) Mixed W3/W4 (g=64) Humming retry on Arm B-350 (BF16 PLE)
    qcfg_mx = c3.build_combined_quantization_config("arm_b_mixed_w3w4_humming", MODULES)
    assert qcfg_mx["format"] == "pack-quantized"
    assert set(qcfg_mx["config_groups"]) == {"group_0", "group_1"}
    w0 = qcfg_mx["config_groups"]["group_0"]["weights"]
    w1 = qcfg_mx["config_groups"]["group_1"]["weights"]
    assert (w0["num_bits"], w0["group_size"], w0["symmetric"]) == (4, 64, True)
    assert (w1["num_bits"], w1["group_size"], w1["symmetric"]) == (3, 64, True)
    assert ple.PLE_MODULE_PATH in set(qcfg_mx["ignore"])


def test_combined_tensor_key_accounting_catches_missing_or_leaked_keys():
    # Build valid Marlin+PLE key list
    base_keys = [ple.EMBED_TOKENS_KEY]
    for path in DECODER_PATHS:
        base_keys.extend([f"{path}.weight_packed", f"{path}.weight_scale", f"{path}.weight_shape"])
    ple_packed_keys = [
        f"{ple.PLE_MODULE_PATH}.weight_packed",
        f"{ple.PLE_MODULE_PATH}.weight_scale",
        f"{ple.PLE_MODULE_PATH}.weight_shape",
    ]

    # Valid Marlin + PLE
    ok_marlin = c3.audit_combined_tensor_keys(
        base_keys + ple_packed_keys, DECODER_PATHS, expect_decoder_zp=False, expect_ple_packed=True
    )
    assert ok_marlin["passed"] is True
    assert ok_marlin["decoder_layers_packed_ok"] == 258
    assert ok_marlin["ple_packed_ok"] is True

    # Valid 5c_nosmooth + PLE (requires weight_zero_point on all 258 decoder linears)
    zp_keys = [f"{path}.weight_zero_point" for path in DECODER_PATHS]
    ok_5c = c3.audit_combined_tensor_keys(
        base_keys + zp_keys + ple_packed_keys, DECODER_PATHS, expect_decoder_zp=True, expect_ple_packed=True
    )
    assert ok_5c["passed"] is True
    assert ok_5c["decoder_zero_points_present"] == 258

    # Missing ZP fails 5c audit
    bad_no_zp = c3.audit_combined_tensor_keys(
        base_keys + ple_packed_keys, DECODER_PATHS, expect_decoder_zp=True, expect_ple_packed=True
    )
    assert bad_no_zp["passed"] is False

    # Untied lm_head or leaked raw PLE weight fails audit
    bad_lm_head = c3.audit_combined_tensor_keys(
        base_keys + ple_packed_keys + ["lm_head.weight"], DECODER_PATHS, expect_decoder_zp=False, expect_ple_packed=True
    )
    assert bad_lm_head["passed"] is False
    bad_raw_ple = c3.audit_combined_tensor_keys(
        base_keys + ple_packed_keys + [ple.PLE_WEIGHT_KEY], DECODER_PATHS, expect_decoder_zp=False, expect_ple_packed=True
    )
    assert bad_raw_ple["passed"] is False


def test_engine_core_inspection_helpers_are_module_level_pickle_serializable_and_inspect_live_tensors():
    # Must pickle cleanly with zero closure failure under vLLM 0.32 EngineCore RPC.
    for fn in (c3.inspect_loaded_vllm_model, c3.inspect_cuda_peak_memory):
        blob = pickle.dumps(fn)
        assert pickle.loads(blob) is fn

    class CompressedTensorsEmbeddingWNA16Int:
        pass

    class UnquantizedEmbeddingMethod:
        pass

    class MarlinLinearKernel:
        pass

    class CompressedTensorsWNA16:
        def __init__(self):
            self.kernel = MarlinLinearKernel()

    class CompressedTensorsLinearMethod:
        pass

    class UnquantizedLinearMethod:
        pass

    class FakeLinear(nn.Module):
        def __init__(self, quant_method, scheme=None):
            super().__init__()
            self.quant_method = quant_method
            self.scheme = scheme
            self.weight_packed = nn.Parameter(torch.zeros((4, 4), dtype=torch.int32), requires_grad=False)

    class FakeEmbed(nn.Module):
        def __init__(self, quant_method, quantized: bool):
            super().__init__()
            self.quant_method = quant_method
            if quantized:
                self.weight_packed = nn.Parameter(torch.zeros((16, 4), dtype=torch.int32), requires_grad=False)
                self.weight_scale = nn.Parameter(torch.zeros((16, 1), dtype=torch.bfloat16), requires_grad=False)
            else:
                self.weight = nn.Parameter(torch.zeros((16, 16), dtype=torch.bfloat16), requires_grad=False)

    root = nn.Module()
    # Vision tower precedes language_model in named_modules() — must NOT shadow language_model layers.0!
    vt = nn.Module()
    vt_enc = nn.Module()
    vt_l0 = nn.Module()
    vt_l0.mlp = nn.Module()
    vt_l0.mlp.down_proj = FakeLinear(UnquantizedLinearMethod())
    vt_l0.self_attn = nn.Module()
    vt_l0.self_attn.o_proj = FakeLinear(UnquantizedLinearMethod())
    vt_enc.layers = nn.ModuleList([vt_l0])
    vt.encoder = vt_enc
    root.vision_tower = vt

    lm = nn.Module()
    lm_model = nn.Module()
    layer0 = nn.Module()
    layer0.mlp = nn.Module()
    layer0.mlp.gate_up_proj = FakeLinear(CompressedTensorsLinearMethod(), CompressedTensorsWNA16())
    layer0.mlp.down_proj = FakeLinear(CompressedTensorsLinearMethod(), CompressedTensorsWNA16())
    layer0.self_attn = nn.Module()
    layer0.self_attn.qkv_proj = FakeLinear(CompressedTensorsLinearMethod(), CompressedTensorsWNA16())
    layer0.self_attn.o_proj = FakeLinear(CompressedTensorsLinearMethod(), CompressedTensorsWNA16())
    layer0.per_layer_input_gate = FakeLinear(UnquantizedLinearMethod())
    lm_model.layers = nn.ModuleList([layer0])
    lm_model.embed_tokens_per_layer = FakeEmbed(CompressedTensorsEmbeddingWNA16Int(), quantized=True)
    lm_model.embed_tokens = FakeEmbed(UnquantizedEmbeddingMethod(), quantized=False)
    lm_model.per_layer_model_projection = FakeLinear(UnquantizedLinearMethod())
    lm.model = lm_model
    root.language_model = lm

    info = c3.inspect_loaded_vllm_model(root)
    assert info["ple_module"]["quant_method"] == "CompressedTensorsEmbeddingWNA16Int"
    assert info["ple_module"]["has_bf16_weight"] is False
    assert info["embed_tokens_module"]["quant_method"] == "UnquantizedEmbeddingMethod"
    assert info["decoder_linears"]["gate_up_proj"]["module_path"] == "language_model.model.layers.0.mlp.gate_up_proj"
    assert info["decoder_linears"]["gate_up_proj"]["kernel"] == "MarlinLinearKernel"
    assert info["decoder_linears"]["down_proj"]["module_path"] == "language_model.model.layers.0.mlp.down_proj"
    assert info["decoder_linears"]["down_proj"]["kernel"] == "MarlinLinearKernel"
    assert info["decoder_linears"]["o_proj"]["module_path"] == "language_model.model.layers.0.self_attn.o_proj"
    assert info["decoder_linears"]["o_proj"]["kernel"] == "MarlinLinearKernel"
    assert info["non_decoder_linears"]["per_layer_model_projection"]["quant_method"] == "UnquantizedLinearMethod"
    assert info["linear_kernel_histogram"]["CompressedTensorsLinearMethod:MarlinLinearKernel"] == 4
    assert info["linear_kernel_histogram"]["UnquantizedLinearMethod:none"] == 4


def test_hf_job_commands_enforce_budget_timeouts_and_env_serialization_flag():
    cmd1 = c3.build_hf_job_command(
        bucket="u/b", name=c3.JOB1_NAME, sub_tag="job1", run_subcommand="run-job1",
        timeout="32m", max_timeout_min=c3.JOB1_MAX_TIMEOUT_MIN, submit=False,
    )
    assert "VLLM_ALLOW_INSECURE_SERIALIZATION=1" in cmd1
    assert cmd1[cmd1.index("--name") + 1] == "edgethink-21c3-armb-ple"
    assert "deploy_21c3/_inputs/job1" in cmd1[-1]

    with pytest.raises(ValueError, match="exceeds cap"):
        c3.build_hf_job_command(
            bucket="u/b", name=c3.JOB1_NAME, sub_tag="job1", run_subcommand="run-job1",
            timeout="35m", max_timeout_min=c3.JOB1_MAX_TIMEOUT_MIN, submit=False,
        )

    with pytest.raises(ValueError, match="exceeds cap"):
        c3.build_hf_job_command(
            bucket="u/b", name=c3.JOB_MIXED_NAME, sub_tag="mixed_w3w4", run_subcommand="run-mixed",
            timeout="15m", max_timeout_min=c3.JOB_MIXED_MAX_TIMEOUT_MIN, submit=False,
        )
