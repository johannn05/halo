"""CPU unit tests for the #22F deployment benchmark: configs, accounting, packing, serving metrics, manifests."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import combined_deploy_21c3 as c3  # noqa: E402
import deploy_bench_22f as bench  # noqa: E402
import ple_probe_21c2 as ple  # noqa: E402
import score_bench_22f as scoring  # noqa: E402
from evaluation.parsing import THOUGHT_END, THOUGHT_START  # noqa: E402
from quantization.ste import SCALE_CLAMP_MIN, dequantize, snap_weight  # noqa: E402

pytestmark = pytest.mark.cpu
MODULES = bench.load_modules()
DECODER_PATHS = [m["path"] for m in MODULES if m["quantized"]]
B1_SPEC = bench.load_b1_spec()
PACKED = sorted(name for name, target in bench.TARGETS.items() if target.decoder)
LAYER0 = "model.language_model.layers.0"
WEIGHT_KEYS = {
    "actorder", "block_structure", "dynamic", "group_size", "num_bits", "observer", "observer_kwargs",
    "scale_dtype", "strategy", "symmetric", "type", "zp_dtype",
}  # fmt: skip
FOUR_BIT = [r"re:.*\.(down_proj|k_proj|o_proj|q_proj|v_proj)$"]
THREE_BIT = [r"re:.*\.(gate_proj|up_proj)$"]
PLE_TARGET = [r"re:.*embed_tokens_per_layer$"]
# Live #21C3 pack of the mixed W3/W4 decoder (logs/21c3/job1a_report.json) and live INT8 PLE GPU bytes.
LIVE_MIXED = {"params": 3890216960, "scales": 60784640, "code_bits": 13358858240, "packed_word_bits": 14331412480}
LIVE_PLE_INT8_BYTES = 2862612496
BUCKET_BYTES = 66_705_768_634
ARM_B_MASTER_BYTES = 15_882_477_500


def _config(name: str) -> dict:
    return bench.build_quantization_config(name, MODULES, b1_spec=B1_SPEC)


def _groups(name: str) -> list[tuple]:
    return [
        (group["targets"], group["weights"]["num_bits"], group["weights"]["group_size"], group["weights"]["symmetric"])
        for group in _config(name)["config_groups"].values()
    ]


def _claims(target: str, path: str, class_name: str) -> bool:
    if target.startswith("re:"):
        return re.match(target.removeprefix("re:"), path) is not None
    return target == class_name


def _fallback_unpack(words: torch.Tensor, bits: int, shape: torch.Size) -> torch.Tensor:
    per_word = 32 // bits
    unsigned = words.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(per_word, dtype=torch.int64) * bits
    codes = ((unsigned.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).flatten(1)[:, : shape[1]]
    return (codes - (1 << (bits - 1))).to(torch.int8)


def think(answer: str) -> str:
    return f"{THOUGHT_START}reasoning{THOUGHT_END}{answer}<turn|>"


# ---------------------------------------------------------------------------
# quantization_config schema, coverage and the ignore list
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", PACKED)
def test_quantization_config_has_the_compressed_tensors_schema(name):
    config = _config(name)
    assert set(config) == {
        "quant_method", "format", "quantization_status", "config_groups", "ignore", "kv_cache_scheme",
        "global_compression_ratio",
    }  # fmt: skip
    assert (config["quant_method"], config["format"], config["quantization_status"]) == (
        "compressed-tensors", "pack-quantized", "compressed",
    )  # fmt: skip
    assert config["kv_cache_scheme"] is None and config["global_compression_ratio"] is None
    assert list(config["config_groups"]) == [f"group_{index}" for index in range(len(config["config_groups"]))]
    for group in config["config_groups"].values():
        assert set(group) == {"targets", "weights", "input_activations", "output_activations", "format"}
        assert group["format"] == "pack-quantized"
        assert group["input_activations"] is None and group["output_activations"] is None
        assert set(group["weights"]) == WEIGHT_KEYS
        assert (group["weights"]["strategy"], group["weights"]["type"], group["weights"]["dynamic"]) == (
            "group", "int", False,
        )  # fmt: skip
    assert config["ignore"] == sorted(set(config["ignore"]))
    assert json.loads(json.dumps(config)) == config


def test_config_groups_of_every_target():
    assert _groups("arm_b_mixed_w3w4_ple_int8") == [
        (FOUR_BIT, 4, 64, True), (THREE_BIT, 3, 64, True), (PLE_TARGET, 8, 128, True),
    ]  # fmt: skip
    assert _groups("arm_b_mixed_w3w4_ple_int4")[2] == (PLE_TARGET, 4, 128, True)
    assert _groups("stock_w4_marlin_ple_int8") == [(["Linear"], 4, 64, True), (PLE_TARGET, 8, 128, True)]
    assert _groups("stock_w4_marlin_ple_int4") == [(["Linear"], 4, 64, True), (PLE_TARGET, 4, 128, True)]
    assert _groups("arm_b_marlin_ple_int8") == _groups("stock_w4_marlin_ple_int8")
    assert _groups("arm_b_affine_w3_ple_int8") == [(["Linear"], 3, 32, False), (PLE_TARGET, 8, 128, True)]
    for anchor in ("stock_bf16", "quasar_w4a16_g64"):
        with pytest.raises(ValueError, match="served as it is"):
            bench.build_quantization_config(anchor, MODULES)


@pytest.mark.parametrize("name", PACKED)
def test_all_258_decoder_linears_are_claimed_once_and_ignore_overlaps_no_quantized_target(name):
    config, target = _config(name), bench.TARGETS[name]
    ignore = set(config["ignore"])
    groups = list(config["config_groups"].values())
    covered = 0
    for module in MODULES:
        path, class_name = module["path"], module["class_name"]
        claims = [group for group in groups if any(_claims(t, path, class_name) for t in group["targets"])]
        variants = c3._path_variants(path)
        if module["quantized"]:
            assert len(claims) == 1, path
            assert claims[0]["weights"]["num_bits"] == bench.word_bits(target.decoder, path, B1_SPEC), path
            assert not variants & ignore, path
            covered += 1
        elif path == ple.PLE_MODULE_PATH:
            assert [claim["weights"]["num_bits"] for claim in claims] == [{"int8": 8, "int4": 4}[target.ple]]
            assert not variants & ignore
        elif claims:
            assert variants <= ignore, f"{path} is claimed by a group and not ignored: it would load as quantized"
    assert covered == len(DECODER_PATHS) == 258
    for index in range(ple.NUM_DECODER_LAYERS):
        for fused in (f"layers.{index}.self_attn.qkv_proj", f"layers.{index}.mlp.gate_up_proj"):
            assert not {f"language_model.model.{fused}", f"model.language_model.{fused}"} & ignore


@pytest.mark.parametrize("name", PACKED)
def test_embed_tokens_stays_bf16_and_tied_to_the_head(name):
    config = _config(name)
    embed_path = ple.EMBED_TOKENS_KEY.removesuffix(".weight")
    assert c3._path_variants(embed_path) <= set(config["ignore"])
    assert {"lm_head", "model.lm_head", "language_model.lm_head"} <= set(config["ignore"])
    regex_targets = [t for g in config["config_groups"].values() for t in g["targets"] if t.startswith("re:")]
    assert not any(_claims(target, embed_path, "Gemma4TextScaledWordEmbedding") for target in regex_targets)

    keys = [*bench.theoretical_accounting(name, MODULES, B1_SPEC)["tensors"], ple.EMBED_TOKENS_KEY]

    def audit(tensor_keys):
        return bench.audit_packed_keys(name, tensor_keys, DECODER_PATHS)

    assert audit(keys)["passed"]
    assert not audit([*keys, "lm_head.weight"])["passed"]
    assert not audit([*keys, f"{ple.EMBED_TOKENS_KEY}_packed"])["passed"]
    assert not audit(keys[:-1])["passed"]
    assert not audit([*keys, ple.PLE_WEIGHT_KEY])["passed"]


# ---------------------------------------------------------------------------
# Theoretical bits per weight and tensor shapes
# ---------------------------------------------------------------------------


def test_theoretical_accounting_reproduces_the_live_mixed_pack_and_each_grid():
    hybrid = bench.theoretical_accounting("arm_b_mixed_w3w4_ple_int8", MODULES, B1_SPEC)
    assert hybrid["decoder_layers"] == 258
    assert {key: hybrid[key] for key in LIVE_MIXED} == LIVE_MIXED
    assert hybrid["zero_point_elems"] == 0
    live_bpw = LIVE_MIXED["packed_word_bits"] / LIVE_MIXED["params"]
    assert hybrid["numerical_decoder_bpw"] == hybrid["physical_decoder_bpw"] == live_bpw
    assert round(live_bpw, 3) == 3.684

    marlin = bench.theoretical_accounting("arm_b_marlin_ple_int8", MODULES, B1_SPEC)
    assert marlin["numerical_decoder_bpw"] == live_bpw and marlin["physical_decoder_bpw"] == 4.25

    stock = bench.theoretical_accounting("stock_w4_marlin_ple_int4", MODULES, B1_SPEC)
    assert stock["numerical_decoder_bpw"] == stock["physical_decoder_bpw"] == 4.25

    affine = bench.theoretical_accounting("arm_b_affine_w3_ple_int8", MODULES, B1_SPEC)
    assert affine["numerical_decoder_bpw"] == affine["physical_decoder_bpw"] == 3.59375
    assert affine["zero_point_elems"] == affine["scales"] == LIVE_MIXED["params"] // 32


def test_expected_tensor_shapes_of_decoder_linears_and_the_ple():
    hybrid = bench.theoretical_accounting("arm_b_mixed_w3w4_ple_int8", MODULES, B1_SPEC)["tensors"]
    assert hybrid[f"{LAYER0}.mlp.gate_proj.weight_packed"] == [10240, 240]
    assert hybrid[f"{LAYER0}.mlp.gate_proj.weight_scale"] == [10240, 40]
    assert hybrid[f"{LAYER0}.mlp.gate_proj.weight_shape"] == [2]
    assert hybrid[f"{LAYER0}.mlp.down_proj.weight_packed"] == [2560, 1280]
    assert hybrid[f"{LAYER0}.self_attn.q_proj.weight_packed"] == [2048, 320]
    assert not any(key.endswith("weight_zero_point") for key in hybrid)
    assert len(hybrid) == 258 * 3 + 3

    marlin = bench.theoretical_accounting("arm_b_marlin_ple_int8", MODULES, B1_SPEC)["tensors"]
    assert marlin[f"{LAYER0}.mlp.gate_proj.weight_packed"] == [10240, 320]

    affine = bench.theoretical_accounting("arm_b_affine_w3_ple_int8", MODULES, B1_SPEC)["tensors"]
    assert affine[f"{LAYER0}.mlp.gate_proj.weight_packed"] == [10240, 240]
    assert affine[f"{LAYER0}.mlp.gate_proj.weight_scale"] == [10240, 80]
    assert affine[f"{LAYER0}.mlp.gate_proj.weight_zero_point"] == [960, 80]
    assert affine[f"{LAYER0}.self_attn.k_proj.weight_zero_point"] == [48, 80]
    assert len(affine) == 258 * 4 + 3

    int8 = bench.expected_ple_tensors("int8", MODULES)
    assert int8["shapes"] == {"weight_packed": [262144, 2688], "weight_scale": [262144, 84], "weight_shape": [2]}
    assert int8["total_bytes"] == LIVE_PLE_INT8_BYTES and int8["bits_per_weight"] == pytest.approx(8.125)
    int4 = bench.expected_ple_tensors("int4", MODULES)
    assert int4["shapes"]["weight_packed"] == [262144, 1344]
    assert int4["total_bytes"] == 1453326352 and int4["bits_per_weight"] == pytest.approx(4.125)
    for suffix, shape in int8["shapes"].items():
        assert hybrid[f"{ple.PLE_MODULE_PATH}.{suffix}"] == shape


# ---------------------------------------------------------------------------
# Grid recovery and packing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [3, 4])
def test_recover_symmetric_grid_rebuilds_a_snapped_export_byte_for_byte(bits):
    torch.manual_seed(bits)
    weight = torch.randn(48, 256) * torch.logspace(-3, 1, 48).unsqueeze(1)
    weight[0, :64] = 0
    snap = snap_weight(weight, bits, 64, SCALE_CLAMP_MIN)
    snapped = snap.snapped_weight.clone()
    snapped[1, :64] = torch.tensor([2, -2] * 32).to(torch.bfloat16) * snap.scales[1, 0]
    snapped[2, :64] = torch.tensor([3, -3] * 32).to(torch.bfloat16) * snap.scales[2, 0]

    codes, scales = bench.recover_symmetric_grid(snapped, bits, 64)
    assert codes.dtype == torch.int8 and codes.shape == snapped.shape
    assert scales.dtype == torch.bfloat16 and scales.shape == (48, 4)
    assert int(codes.abs().max()) <= 2 ** (bits - 1) - 1 and bool((scales > 0).all())
    assert torch.equal(dequantize(codes, scales, 64).view(torch.int16), snapped.view(torch.int16))
    assert not codes[0, :64].any()

    path = f"{LAYER0}.mlp.gate_proj" if bits == 3 else f"{LAYER0}.self_attn.q_proj"
    grid = bench.snap_layer("arm_b_mixed", path, snapped, B1_SPEC, None)
    assert grid.bits == bits and grid.snapped is snapped and grid.zero_points is None


def test_recover_symmetric_grid_refuses_a_weight_on_no_such_grid():
    torch.manual_seed(1)
    with pytest.raises(ValueError, match="lie on no symmetric 3-bit grid"):
        bench.recover_symmetric_grid(torch.randn(4, 64).to(torch.bfloat16), 3, 64)
    four_bit = snap_weight(torch.randn(4, 64), 4, 64, SCALE_CLAMP_MIN).snapped_weight
    with pytest.raises(ValueError, match="lie on no symmetric 3-bit grid"):
        bench.recover_symmetric_grid(four_bit, 3, 64)
    with pytest.raises(ValueError, match="2D bfloat16"):
        bench.recover_symmetric_grid(four_bit.float(), 4, 64)


@pytest.mark.parametrize(("bits", "word"), [(3, 3), (4, 4), (3, 4)])
def test_pack_layer_dequantizes_exactly_and_writes_the_accounted_shapes(bits, word):
    torch.manual_seed(7)
    snap = snap_weight(torch.randn(64, 256), bits, 64, SCALE_CLAMP_MIN)
    grid = bench.LayerGrid(snap.codes, snap.scales, None, snap.snapped_weight, bits)
    tensors, exact, max_diff = bench.pack_layer(grid, word, 64, ple._pack_int32_fallback, _fallback_unpack)
    assert exact and max_diff == 0.0
    assert {suffix: list(tensor.shape) for suffix, tensor in tensors.items()} == bench.packed_tensor_shapes(
        64, 256, word, 64, False
    )
    assert tensors["weight_packed"].dtype == torch.int32 and tensors["weight_scale"].dtype == torch.bfloat16
    assert tensors["weight_shape"].tolist() == [64, 256]

    drifted = dataclasses.replace(grid, snapped=snap.snapped_weight * 2)
    _, exact, max_diff = bench.pack_layer(drifted, word, 64, ple._pack_int32_fallback, _fallback_unpack)
    assert not exact and max_diff > 0


def test_pack_layer_packs_affine_int3_zero_points_for_humming_only():
    torch.manual_seed(11)
    weight = (torch.randn(64, 128) + 0.3).to(torch.bfloat16)
    grid = bench.snap_layer("arm_b_affine_w3", f"{LAYER0}.mlp.gate_proj", weight, B1_SPEC, None)
    assert grid.bits == 3 and grid.zero_points is not None
    tensors, exact, max_diff = bench.pack_layer(grid, 3, 32, ple._pack_int32_fallback, _fallback_unpack)
    assert exact and max_diff == 0.0
    assert {suffix: list(tensor.shape) for suffix, tensor in tensors.items()} == bench.packed_tensor_shapes(
        64, 128, 3, 32, True
    )
    assert list(tensors["weight_zero_point"].shape) == [6, 4]
    with pytest.raises(ValueError, match="three-bit words only"):
        bench.pack_layer(grid, 4, 32, ple._pack_int32_fallback, _fallback_unpack)


def test_stock_w4_is_plain_group_absmax_rtn():
    torch.manual_seed(13)
    weight = torch.randn(32, 128).to(torch.bfloat16)
    grid = bench.snap_layer("stock_w4", f"{LAYER0}.mlp.gate_proj", weight, B1_SPEC, None)
    reference = snap_weight(weight, 4, 64, SCALE_CLAMP_MIN)
    assert grid.bits == 4 and grid.zero_points is None
    assert torch.equal(grid.codes, reference.codes)
    assert torch.equal(grid.snapped.view(torch.int16), reference.snapped_weight.view(torch.int16))
    assert bench.word_bits("stock_w4", f"{LAYER0}.mlp.gate_proj", B1_SPEC) == 4


# ---------------------------------------------------------------------------
# Live dispatch gate
# ---------------------------------------------------------------------------


def _served(name: str, *, kernels=None, histogram=None, ple_quantized=True, weights=7.2, top1=0.99, finite=True):
    target = bench.TARGETS[name]
    decoder = bench.DECODERS[target.decoder]
    ple_bytes = bench.expected_ple_tensors(target.ple, MODULES)["total_bytes"]
    ple_method = "CompressedTensorsEmbeddingWNA16Int" if ple_quantized else "UnquantizedEmbeddingMethod"
    return {
        "returncode": 0,
        "weights_gib": weights,
        "served": {
            "gpu_inspect_error": None,
            "has_non_finite_logprob": not finite,
            "gpu_inspect": {
                "ple_module": {
                    "quant_method": ple_method,
                    "has_bf16_weight": not ple_quantized,
                    "total_gpu_bytes": ple_bytes if ple_quantized else ple.STOCK_PLE_BYTES,
                },
                "embed_tokens_module": {"quant_method": "UnquantizedEmbeddingMethod"},
                "decoder_linears": {label: {"kernel": k} for label, k in (kernels or decoder.kernels).items()},
                "non_decoder_linears": {"per_layer_projection": {"quant_method": "UnquantizedLinearMethod"}},
                "linear_kernel_histogram": histogram or bench.expected_kernel_histogram(target.decoder),
            },
        },
        target.parity_key: {"top1_agreement": top1, "has_non_finite": False},
    }


def test_hybrid_gate_needs_humming_on_gate_up_marlin_elsewhere_and_the_full_histogram():
    name = "arm_b_mixed_w3w4_ple_int8"
    assert bench.expected_kernel_histogram("arm_b_mixed") == {
        "UnquantizedLinearMethod:none": 334,
        "CompressedTensorsLinearMethod:HummingLinearKernel": 42,
        "CompressedTensorsLinearMethod:MarlinLinearKernel": 126,
    }
    gate = bench.evaluate_dispatch(_served(name), name)
    assert gate["passed"] and gate["dispatch_ok"] and gate["resident_within_target"] is True
    assert gate["decoder_kernels"]["gate_up_proj"] == "HummingLinearKernel"
    assert gate["vram_drop_gib"] == pytest.approx(2.58)

    all_marlin = dict.fromkeys(bench.DECODERS["arm_b_mixed"].kernels, "MarlinLinearKernel")
    wrong_kernel = bench.evaluate_dispatch(_served(name, kernels=all_marlin), name)
    assert not wrong_kernel["passed"] and not wrong_kernel["decoder_kernel_ok"]
    wrong_histogram = bench.evaluate_dispatch(
        _served(name, histogram=bench.expected_kernel_histogram("arm_b_marlin")), name
    )
    assert not wrong_histogram["passed"] and not wrong_histogram["histogram_ok"]
    assert not bench.evaluate_dispatch(_served(name, ple_quantized=False), name)["passed"]
    assert not bench.evaluate_dispatch(_served(name, weights=9.0), name)["passed"]
    assert not bench.evaluate_dispatch(_served(name, top1=0.9), name)["passed"]
    assert not bench.evaluate_dispatch(_served(name, finite=False), name)["passed"]
    over_target = bench.evaluate_dispatch(_served(name, weights=7.4), name)
    assert over_target["passed"] and over_target["resident_within_target"] is False

    one_kernel_gate = c3.evaluate_combined_dispatch_and_gates(
        _served(name), expected_decoder_kernel="MarlinLinearKernel", expect_ple_quantized=True,
        baseline_weights_gib=9.78, min_vram_drop_gib=2.0, min_parity_top1=0.97,
        parity_key=bench.TARGETS[name].parity_key,
    )  # fmt: skip
    assert not one_kernel_gate["passed"]


def test_single_kernel_targets_and_hub_anchors_gate():
    stock = "stock_w4_marlin_ple_int8"
    assert bench.expected_kernel_histogram("stock_w4") == {
        "UnquantizedLinearMethod:none": 334, "CompressedTensorsLinearMethod:MarlinLinearKernel": 168,
    }  # fmt: skip
    assert bench.evaluate_dispatch(_served(stock, top1=0.8), stock)["passed"]
    without_reference = _served(stock)
    del without_reference[bench.TARGETS[stock].parity_key]
    assert not bench.evaluate_dispatch(without_reference, stock)["passed"]

    affine = "arm_b_affine_w3_ple_int8"
    assert bench.expected_kernel_histogram("arm_b_affine_w3") == {
        "UnquantizedLinearMethod:none": 334, "CompressedTensorsLinearMethod:HummingLinearKernel": 168,
    }  # fmt: skip
    assert bench.evaluate_dispatch(_served(affine), affine)["passed"]
    mixed = bench.DECODERS["arm_b_mixed"].kernels
    assert not bench.evaluate_dispatch(_served(affine, kernels=mixed), affine)["passed"]

    anchor = {"returncode": 0, "weights_gib": 15.36, "served": {"gpu_inspect": {"x": 1}, "gpu_inspect_error": None}}
    assert bench.evaluate_dispatch(anchor, "stock_bf16") == {
        "passed": True, "inspect_only": True, "rpc_ok": True, "finite_ok": True, "weights_gib": 15.36,
        "linear_kernel_histogram": None,
    }  # fmt: skip
    anchor["served"]["gpu_inspect_error"] = "RuntimeError: rpc"
    assert not bench.evaluate_dispatch(anchor, "quasar_w4a16_g64")["passed"]


# ---------------------------------------------------------------------------
# Serving metrics
# ---------------------------------------------------------------------------


def test_distribution_reports_mean_percentiles_and_max():
    assert bench.distribution(list(range(11, 0, -1))) == {
        "n": 11, "mean": 6.0, "p10": 2.0, "p25": 3.5, "p50": 6.0, "p75": 8.5, "p90": 10.0, "max": 11,
    }  # fmt: skip
    assert bench.distribution([]) == {
        "n": 0, "mean": None, "p10": None, "p25": None, "p50": None, "p75": None, "p90": None, "max": None,
    }  # fmt: skip
    assert bench.percentile([4.0], 90) == 4.0
    assert bench.percentile([1, 2, 3, 4], 50) == 2.5
    assert bench.percentile([10, 20], 25) == 12.5


def test_completion_lengths_split_by_strict_and_relaxed_correctness():
    per_item = {
        "a": {"tokens": 100, "strict": True, "relaxed": True},
        "b": {"tokens": 300, "strict": False, "relaxed": True},
        "c": {"tokens": 900, "strict": False, "relaxed": False},
    }
    lengths = bench.completion_length_distributions(per_item)
    assert set(lengths) == {"all", "correct_strict", "incorrect_strict", "correct_relaxed", "incorrect_relaxed"}
    for stats in lengths.values():
        assert set(stats) == {"n", "mean", "p10", "p25", "p50", "p75", "p90", "max"}
    assert (lengths["all"]["n"], lengths["all"]["p50"], lengths["all"]["max"]) == (3, 300, 900)
    assert lengths["all"]["p10"] == pytest.approx(140) and lengths["all"]["p90"] == pytest.approx(780)
    assert (lengths["correct_strict"]["n"], lengths["correct_strict"]["mean"]) == (1, 100)
    assert (lengths["incorrect_strict"]["n"], lengths["incorrect_strict"]["mean"]) == (2, 600)
    assert (lengths["correct_relaxed"]["n"], lengths["correct_relaxed"]["mean"]) == (2, 200)
    assert (lengths["incorrect_relaxed"]["n"], lengths["incorrect_relaxed"]["p50"]) == (1, 900)


def test_parse_completion_stream_times_the_first_text_chunk_and_reads_usage():
    ticks = iter([10.5, 12.0])
    lines = [
        b": keep-alive\n",
        b'data: {"choices":[{"text":"","finish_reason":null}]}\n',
        b'data: {"choices":[{"text":"Hel"}]}\n',
        b"\n",
        b'data: {"choices":[{"text":"lo","finish_reason":"length"}]}\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}\n',
        b"data: [DONE]\n",
        b'data: {"choices":[{"text":"after the end"}]}\n',
    ]
    parsed = bench.parse_completion_stream(lines, 10.0, lambda: next(ticks))
    assert parsed == {
        "text": "Hello", "ttft_seconds": 0.5, "e2e_seconds": 2.0, "finish_reason": "length",
        "completion_tokens": 2, "prompt_tokens": 7,
    }  # fmt: skip
    record = bench.stream_record({"id": "dev_math::x", "prompt_tokens": 7}, parsed)
    assert record["num_tokens"] == 2 and record["truncated"] is True and record["prompt_tokens_match"] is True
    assert (record["ttft_seconds"], record["e2e_seconds"], record["decode_ms_per_token"]) == (0.5, 2.0, 1500.0)
    assert bench.stream_record({"id": "x"}, {**parsed, "completion_tokens": 1})["decode_ms_per_token"] is None
    with pytest.raises(ValueError, match="usage"):
        bench.stream_record({"id": "x"}, {**parsed, "completion_tokens": None})
    with pytest.raises(ValueError, match="without text"):
        bench.stream_record({"id": "x"}, {**parsed, "ttft_seconds": None})


def _record(item: str, tokens: int, ttft: float, e2e: float, *, truncated: bool = False) -> dict:
    return {
        "id": f"dev_math::{item}", "num_tokens": tokens, "truncated": truncated, "prompt_tokens_match": True,
        "ttft_seconds": ttft, "e2e_seconds": e2e, "decode_ms_per_token": 1000.0 * (e2e - ttft) / (tokens - 1),
    }  # fmt: skip


def test_summarize_trial_reports_ttft_e2e_throughput_and_gpu_seconds_per_correct():
    records = [
        _record("a", 101, 0.2, 1.2),
        _record("b", 201, 0.4, 4.4, truncated=True),
        {"id": "dev_math::c", "error": "boom"},
    ]
    correct = {"dev_math::a": {"strict": True, "relaxed": True}, "dev_math::b": {"strict": False, "relaxed": True}}
    trial = bench.summarize_trial(records, 8.0, 32, correct)
    assert (trial["concurrency"], trial["requests"], trial["failed_requests"], trial["truncated"]) == (32, 3, 1, 1)
    assert trial["completion_tokens"] == 302 and trial["tokens_per_second"] == 37.75
    assert trial["wall_seconds"] == trial["gpu_seconds"] == 8.0
    assert trial["ttft_seconds"]["p50"] == pytest.approx(0.3) and trial["ttft_seconds"]["max"] == 0.4
    assert trial["e2e_seconds"]["mean"] == pytest.approx(2.8) and trial["e2e_seconds"]["max"] == 4.4
    assert trial["decode_ms_per_token"]["mean"] == pytest.approx(15.0)
    assert trial["completion_tokens_distribution"]["max"] == 201
    assert (trial["correct_strict"], trial["correct_relaxed"]) == (1, 2)
    assert trial["gpu_seconds_per_correct_strict"] == 8.0 and trial["gpu_seconds_per_correct_relaxed"] == 4.0

    ungraded = bench.summarize_trial(records, 8.0, 32)
    assert "gpu_seconds_per_correct_strict" not in ungraded and "correct_strict" not in ungraded
    assert bench.gpu_seconds_per_correct(8.0, 0) is None
    assert bench.gpu_seconds_per_correct(8.0, 4, gpus=2) == 4.0


def _trial(tokens_per_second: float, wall: float, ttft: float, strict, failed: int = 0) -> dict:
    return {
        "concurrency": 32, "failed_requests": failed, "tokens_per_second": tokens_per_second, "wall_seconds": wall,
        "completion_tokens": 1000, "ttft_seconds": {"p50": ttft}, "e2e_seconds": {"p50": wall / 2},
        "decode_ms_per_token": {"p50": 5.0}, "gpu_seconds_per_correct_strict": strict,
        "gpu_seconds_per_correct_relaxed": 1.0,
    }  # fmt: skip


def test_aggregate_trials_needs_three_clean_repeats_and_reports_mean_and_sd():
    trials = [_trial(100, 10, 0.2, 2.0), _trial(110, 9, 0.3, 3.0), _trial(120, 8, 0.4, 4.0)]
    aggregate = bench.aggregate_trials(trials)
    assert aggregate["trials"] == 3 and aggregate["complete"] is True
    assert aggregate["tokens_per_second"] == {
        "mean": 110.0, "sd": 10.0, "min": 100, "max": 120, "values": [100, 110, 120],
    }  # fmt: skip
    assert aggregate["ttft_seconds"]["mean"] == pytest.approx(0.3)
    assert aggregate["e2e_seconds"]["values"] == [5.0, 4.5, 4.0]
    assert aggregate["gpu_seconds_per_correct_strict"]["mean"] == 3.0
    assert aggregate["gpu_seconds_per_correct_strict"]["sd"] == 1.0

    assert bench.aggregate_trials(trials[:2])["complete"] is False
    assert bench.aggregate_trials([*trials[:2], _trial(120, 8, 0.4, 4.0, failed=1)])["complete"] is False
    none_correct = bench.aggregate_trials([*trials[:2], _trial(120, 8, 0.4, None)])
    assert "gpu_seconds_per_correct_strict" not in none_correct and "gpu_seconds_per_correct_relaxed" in none_correct
    assert bench.aggregate_trials([]) == {"trials": 0, "failed_requests": 0, "complete": False}
    assert bench.aggregate_trials(trials[:1])["wall_seconds"]["sd"] is None


def test_serving_bench_warms_every_prompt_then_times_three_repeats_per_concurrency(tmp_path, monkeypatch):
    requests = [{"id": f"dev_math::{index}", "prompt": "p", "max_tokens": 8192, "seed": index} for index in range(8)]
    requests_path = tmp_path / "serving.jsonl"
    bench.write_jsonl(requests_path, requests)
    calls = []

    @contextlib.contextmanager
    def fake_server(model_dir, log_path):
        yield 12.5

    def fake_trial(batch, concurrency):
        calls.append((concurrency, [row["id"] for row in batch], {row["max_tokens"] for row in batch}))
        return [_record(row["id"].partition("::")[2], 11, 0.1, 1.1) for row in batch], 2.0

    monkeypatch.setattr(bench, "vllm_server", fake_server)
    monkeypatch.setattr(bench, "run_trial", fake_trial)
    monkeypatch.setattr(bench.modal_eval, "answer", lambda request: {"id": request["id"]})
    monkeypatch.setattr(bench.modal_eval, "sanity_problems", lambda checked, sanity: [])

    summary = bench.run_serving_bench(
        tmp_path / "model", requests_path, [{"id": "sanity/x"}], tmp_path, "t", concurrencies=(1, 32),
        deadline=float("inf"),
    )  # fmt: skip
    ids = [row["id"] for row in requests]
    assert calls[0] == (32, ids, {c3.WARMUP_MAX_TOKENS})
    assert calls[1:4] == [(1, ids[: bench.SERVING_C1_PROMPTS], {8192})] * 3
    assert calls[4:] == [(32, ids, {8192})] * 3
    assert summary["complete"] is True and summary["server_ready_seconds"] == 12.5
    assert summary["requests_sha256"] == hashlib.sha256(requests_path.read_bytes()).hexdigest()
    assert [(t["concurrency"], t["repeat"]) for t in summary["trials"]] == [(c, r) for c in (1, 32) for r in range(3)]
    assert summary["aggregate"]["32"]["tokens_per_second"]["mean"] == pytest.approx(8 * 11 / 2.0)
    assert len(bench.read_jsonl(tmp_path / "t.c32.r2.completions.jsonl")) == 8
    assert json.loads((tmp_path / "t.serving.json").read_text(encoding="utf-8"))["complete"] is True

    stopped = bench.run_serving_bench(
        tmp_path / "model", requests_path, [], tmp_path, "late", concurrencies=(1, 32), deadline=0.0
    )
    assert stopped["stopped_for_budget"] is True and stopped["complete"] is False and stopped["trials"] == []

    monkeypatch.setattr(bench.modal_eval, "sanity_problems", lambda checked, sanity: ["sanity prompt x: empty"])
    refused = bench.run_serving_bench(
        tmp_path / "model", requests_path, [{"id": "sanity/x"}], tmp_path, "bad", concurrencies=(32,),
        deadline=float("inf"),
    )  # fmt: skip
    assert refused["error"] == "sanity prompt x: empty" and refused["complete"] is False


def test_serving_trials_are_graded_strict_and_relaxed(tmp_path):
    items = [{"id": "dm-1", "answer": "42"}, {"id": "dm-2", "answer": "7"}, {"id": "dm-3", "answer": "5"},
             {"id": "dm-4", "answer": "9"}]  # fmt: skip
    texts = {
        "dm-1": think("So \\boxed{42}"),
        "dm-2": think("The answer is 7"),
        "dm-3": think("So \\boxed{4}"),
        "dm-4": think("The answer is 9"),
    }
    records = [
        {**_record(item, 101, 0.1, 1.1, truncated=item == "dm-4"), "text": text} for item, text in texts.items()
    ]
    graded = scoring.grade_dev_math_records(records, list(reversed(items)))
    assert graded == {
        "dev_math::dm-1": {"strict": True, "relaxed": True, "tokens": 101},
        "dev_math::dm-2": {"strict": False, "relaxed": True, "tokens": 101},
        "dev_math::dm-3": {"strict": False, "relaxed": False, "tokens": 101},
        "dev_math::dm-4": {"strict": False, "relaxed": False, "tokens": 101},
    }

    trials = []
    for repeat in range(3):
        name = f"t.c32.r{repeat}.completions.jsonl"
        bench.write_jsonl(tmp_path / name, records)
        trials.append({"repeat": repeat, "completions_file": name, **bench.summarize_trial(records, 6.0, 32)})
    (tmp_path / "t.serving.json").write_text(json.dumps({"tag": "t", "trials": trials}), encoding="utf-8")
    scored = scoring.score_serving(tmp_path, "t", items)
    assert scored["aggregate"]["32"]["gpu_seconds_per_correct_strict"]["mean"] == 6.0
    assert scored["aggregate"]["32"]["gpu_seconds_per_correct_relaxed"]["mean"] == 3.0
    assert scored["trials"][0]["completion_lengths"]["correct_relaxed"]["n"] == 2

    bench.write_jsonl(tmp_path / "t.c32.r0.completions.jsonl", [*records[:3], {"id": "dev_math::dm-4", "error": "x"}])
    with pytest.raises(ValueError, match="failed request"):
        scoring.score_serving(tmp_path, "t", items)


# ---------------------------------------------------------------------------
# Frozen manifests
# ---------------------------------------------------------------------------


def _queue(seed: int) -> list[dict]:
    return [
        {
            "id": f"{suite}::{suite}-{index}", "prompt": f"<bos>{suite} {index}", "prompt_tokens": 5,
            "max_tokens": 8192, "seed": index + seed * bench.SEED_STRIDE, "thinking": True,
        }  # fmt: skip
        for suite, count in bench.EXPECTED_SUITES.items()
        for index in range(count)
    ]


def _frozen_files(tmp_path: Path) -> tuple[dict[int, Path], Path, Path]:
    seeds = {seed: tmp_path / f"seed{seed}.jsonl" for seed in (0, 1, 2)}
    for seed, path in seeds.items():
        bench.write_jsonl(path, _queue(seed))
    concise = tmp_path / "concise.jsonl"
    bench.write_jsonl(
        concise,
        [{**row, "prompt": row["prompt"] + " Be concise."} for row in _queue(0) if row["id"].startswith("dev_math::")],
    )
    sanity = tmp_path / "sanity.json"
    sanity.write_text("[]", encoding="utf-8")
    return seeds, concise, sanity


def test_frozen_requests_manifest_pins_the_queue_the_seeds_and_the_contract(tmp_path):
    seeds, concise, sanity = _frozen_files(tmp_path)
    manifest = bench.build_frozen_requests_manifest(seeds, concise, sanity)
    assert manifest["image"] == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
    assert manifest["flavor"] == "rtx-pro-6000" and manifest["concurrency"] == 96
    assert manifest["sampling"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    command = manifest["server_command"]
    assert command[command.index("--max-model-len") + 1] == "16384"
    assert command[command.index("--gpu-memory-utilization") + 1] == "0.85"
    assert set(manifest["seeds"]) == {"0", "1", "2"}
    for seed, path in seeds.items():
        facts = manifest["seeds"][str(seed)]
        assert facts["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert facts["bytes"] == path.stat().st_size
        assert facts["rows"] == 710 and facts["suites"] == bench.EXPECTED_SUITES and facts["max_tokens"] == [8192]
    orders = {facts["queue_order_sha256"] for facts in manifest["seeds"].values()}
    prompts = {facts["prompts_sha256"] for facts in manifest["seeds"].values()}
    assert len(orders) == len(prompts) == 1
    assert len({facts["seeds_sha256"] for facts in manifest["seeds"].values()}) == 3
    assert manifest["concise_dev_math"]["rows"] == 150
    assert manifest["concise_dev_math"]["sha256"] == hashlib.sha256(concise.read_bytes()).hexdigest()
    assert manifest["sanity"]["sha256"] == hashlib.sha256(b"[]").hexdigest()


def test_frozen_requests_manifest_refuses_a_queue_or_seed_that_differs(tmp_path):
    seeds, concise, sanity = _frozen_files(tmp_path)
    rows = _queue(1)

    bench.write_jsonl(seeds[1], [rows[1], rows[0], *rows[2:]])
    with pytest.raises(ValueError, match="ids, order or prompts"):
        bench.build_frozen_requests_manifest(seeds, concise, sanity)
    bench.write_jsonl(seeds[1], [{**rows[0], "seed": 7}, *rows[1:]])
    with pytest.raises(ValueError, match="seeds are not those of seed 0 moved by 100000"):
        bench.build_frozen_requests_manifest(seeds, concise, sanity)
    bench.write_jsonl(seeds[1], rows)

    math_rows = [row for row in _queue(0) if row["id"].startswith("dev_math::")]
    bench.write_jsonl(concise, math_rows)
    with pytest.raises(ValueError, match="without the concise instruction"):
        bench.build_frozen_requests_manifest(seeds, concise, sanity)
    bench.write_jsonl(concise, [{**row, "prompt": "c", "seed": row["seed"] + 1} for row in math_rows])
    with pytest.raises(ValueError, match="ids, order or seeds"):
        bench.build_frozen_requests_manifest(seeds, concise, sanity)

    bench.write_jsonl(seeds[0], _queue(0)[:-1])
    with pytest.raises(ValueError, match="holds"):
        bench.build_frozen_requests_manifest(seeds, concise, sanity)


def test_frozen_serving_manifest_fixes_the_prompt_subset_repeats_and_definitions(tmp_path):
    seeds, concise, _ = _frozen_files(tmp_path)
    out_dir = tmp_path / "frozen"
    manifest = bench.build_frozen_serving_manifest(seeds[0], concise, out_dir)
    expected = [row for row in _queue(0) if row["id"].startswith("dev_math::")][:64]
    plain = bench.read_jsonl(out_dir / "serving_requests.jsonl")
    concise_rows = bench.read_jsonl(out_dir / "serving_requests_concise.jsonl")
    assert plain == expected and bench.SERVING_PROMPTS == 64
    assert [(row["id"], row["seed"]) for row in concise_rows] == [(row["id"], row["seed"]) for row in expected]
    assert all(row["prompt"].endswith(" Be concise.") for row in concise_rows)
    for label, name in (("plain", "serving_requests.jsonl"), ("concise", "serving_requests_concise.jsonl")):
        facts = manifest["prompt_set"][label]
        assert facts["rows"] == 64 and facts["suites"] == {"dev_math": 64}
        assert facts["sha256"] == hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
    assert manifest["prompt_set"]["source_sha256"] == hashlib.sha256(seeds[0].read_bytes()).hexdigest()
    assert manifest["concurrency"] == [1, 32] and manifest["optional_concurrency"] == [8]
    assert manifest["repeats"] == bench.SERVING_REPEATS >= 3 and manifest["gpus"] == 1
    assert manifest["c1_subset"]["ids"] == [row["id"] for row in expected[:4]]
    assert {"ttft_seconds", "e2e_seconds", "gpu_seconds_per_correct"} <= set(manifest["definitions"])

    bench.write_jsonl(seeds[0], [row for row in _queue(0) if not row["id"].startswith("dev_math::")])
    with pytest.raises(ValueError, match="fewer than 64"):
        bench.build_frozen_serving_manifest(seeds[0], concise, out_dir)


def test_frozen_inputs_refuse_a_request_file_that_changed_after_the_freeze(tmp_path):
    seeds, concise, sanity = _frozen_files(tmp_path)
    log_dir = tmp_path / "logs"
    serving = bench.build_frozen_serving_manifest(seeds[0], concise, log_dir)
    requests = bench.build_frozen_requests_manifest(seeds, concise, sanity)
    (log_dir / bench.SERVING_MANIFEST).write_text(json.dumps(serving), encoding="utf-8")
    (log_dir / bench.REQUESTS_MANIFEST).write_text(json.dumps(requests), encoding="utf-8")

    files = bench.frozen_inputs(["seed0", "seed2", "concise"], log_dir)
    assert files == {
        "requests_seed0.jsonl": seeds[0].resolve(),
        "requests_seed2.jsonl": seeds[2].resolve(),
        "requests_concise.jsonl": concise.resolve(),
        "serving_requests.jsonl": (log_dir / "serving_requests.jsonl").resolve(),
        "serving_requests_concise.jsonl": (log_dir / "serving_requests_concise.jsonl").resolve(),
    }
    bench.write_jsonl(seeds[2], _queue(2)[::-1])
    with pytest.raises(SystemExit, match="is not the frozen file"):
        bench.frozen_inputs(["seed2"], log_dir)
    with pytest.raises(SystemExit, match="run `freeze` first"):
        bench.frozen_inputs(["seed0"], tmp_path / "nowhere")


def _answers(queue: list[dict]) -> list[dict]:
    return [
        {"id": row["id"], "text": "x", "num_tokens": 1, "truncated": False, "prompt_tokens": row["prompt_tokens"],
         "prompt_tokens_match": True}
        for row in queue
    ]  # fmt: skip


def test_seed0_queue_gate_pools_only_a_run_that_answered_the_frozen_queue(tmp_path):
    seeds, concise, sanity = _frozen_files(tmp_path)
    manifest = bench.build_frozen_requests_manifest(seeds, concise, sanity)
    completions = tmp_path / "completions.jsonl"
    bench.write_jsonl(completions, _answers(_queue(0)))
    gate = scoring.seed0_queue_gate(completions, seeds[0], manifest)
    assert gate["passed"] is True and all(gate["checks"].values()) and gate["rows"] == 710
    assert gate["used_requests_sha256"] == manifest["seeds"]["0"]["sha256"]

    def failed(completion_rows, requests_path):
        bench.write_jsonl(completions, completion_rows)
        verdict = scoring.seed0_queue_gate(completions, requests_path, manifest)
        assert verdict["passed"] is False
        return {name for name, ok in verdict["checks"].items() if not ok}

    assert failed(_answers(_queue(0)), seeds[1]) == {"request_file_sha256", "seeds"}
    reworded = tmp_path / "reworded.jsonl"
    bench.write_jsonl(reworded, [{**row, "prompt": row["prompt"] + "!"} for row in _queue(0)])
    assert failed(_answers(_queue(0)), reworded) == {"request_file_sha256", "prompts"}
    assert failed(_answers(_queue(0))[::-1], seeds[0]) == {"completions_in_queue_order"}
    assert failed(_answers(_queue(0))[:-1], seeds[0]) == {
        "completions_in_queue_order", "no_failed_request_and_pinned_prompt_tokens",
    }  # fmt: skip
    drifted = _answers(_queue(0))
    drifted[3] = {**drifted[3], "prompt_tokens": 6, "prompt_tokens_match": False}
    assert failed(drifted, seeds[0]) == {"no_failed_request_and_pinned_prompt_tokens", "no_prompt_token_mismatch"}
    broken = _answers(_queue(0))
    broken[5] = {"id": broken[5]["id"], "error": "timeout"}
    assert failed(broken, seeds[0]) == {"no_failed_request_and_pinned_prompt_tokens"}


def _seed_record(strict: list[bool], tag: str) -> dict:
    math = {
        f"dm-{index}": {
            "strict": ok, "relaxed": ok, "valid_format": True, "tokens": 100, "truncated": False,
            "a1024": ok, "a2048": ok, "a4096": ok,
        }  # fmt: skip
        for index, ok in enumerate(strict)
    }
    flags = {f"i-{index}": ok for index, ok in enumerate(strict)}
    return {
        "dir": tag,
        "metrics": {"dev_math": sum(strict) / len(strict), "duplicate_model_header_rows": 0, "completions_checked": 4},
        "per_item": {"dev_math": math, "ifeval": flags, "mmlu_pro_non_math": flags, "bfcl_tool_use": flags},
    }


def test_pool_seed_records_averages_seeds_per_problem_and_refuses_unequal_seed_counts():
    arms = {
        "hybrid": [_seed_record([True, True, True, False], f"h{seed}") for seed in range(3)],
        "stock": [
            _seed_record([True, False, False, False], "s0"),
            _seed_record([True, True, False, False], "s1"),
            _seed_record([True, False, False, False], "s2"),
        ],
    }
    pooled = scoring.pool_seed_records(arms, [("hybrid", "stock")])
    assert "training-seed" in pooled["note"]
    stock = pooled["arms"]["stock"]
    assert stock["n_seeds"] == 3 and stock["mean"]["dev_math"] == pytest.approx(1 / 3)
    assert stock["sd"]["dev_math"] == pytest.approx(0.14433756729740643)
    assert stock["pooled_tokens_per_correct"] == pytest.approx(1200 / 4)
    strict = pooled["contrasts"]["hybrid_minus_stock"]["dev_math"]["strict"]
    assert strict["n"] == 4 and strict["seeds"] == [3, 3]
    assert strict["difference"] == pytest.approx(0.75 - 1 / 3)
    assert strict["arm_gt_base"] == 2 and strict["base_gt_arm"] == 0
    assert strict["ci95"][0] <= strict["difference"] <= strict["ci95"][1]
    assert pooled["contrasts"]["hybrid_minus_stock"]["ifeval"]["difference"] == pytest.approx(0.75 - 1 / 3)

    with pytest.raises(ValueError, match="not pooled"):
        scoring.pool_seed_records({**arms, "single": arms["stock"][:1]}, [("hybrid", "single")])


# ---------------------------------------------------------------------------
# Jobs, budget caps and the staging guard
# ---------------------------------------------------------------------------


def test_job_caps_stay_inside_the_authorized_budget():
    table = bench.job_table("user/bucket")
    assert [row["job"] for row in table] == [
        "hybrid", "stock_controls", "bf16_anchors", "quasar", "pregate", "hybrid_int4", "seeds",
    ]  # fmt: skip
    assert [row["job"] for row in table if row["optional"]] == ["hybrid_int4", "seeds"]
    assert bench.cost_ceiling(60) == 2.75
    core = sum(bench.cost_ceiling(row["timeout_minutes"]) for row in table if row["job"] != "seeds")
    assert core <= bench.HF_ABORT_DOLLARS <= bench.HF_CAP_DOLLARS == 14.00
    seeds = next(row for row in table if row["job"] == "seeds")
    assert bench.cost_ceiling(seeds["timeout_minutes"]) <= bench.SEEDS_CAP_DOLLARS == 3.50
    for row in table:
        assert row["expected_minutes"] < row["timeout_minutes"]
        assert row["launch"].endswith(f"submit --job {row['job']} --bucket user/bucket --submit")
        assert all(step["target"] in bench.TARGETS for step in row["steps"])
    assert [row["job"] for row in table if row["staged_inputs"]] == ["pregate"]
    assert all((REPO_ROOT / name).is_file() for name in bench.JOB_FILES)


def test_job_command_runs_the_unmodified_image_under_its_timeout_cap():
    command = bench.build_hf_job_command(bucket="user/bucket", job="hybrid", timeout="40m")
    assert command[:4] == ["hf", "jobs", "run", "--dry-run"]
    assert command[command.index("--flavor") + 1] == "rtx-pro-6000"
    assert command[command.index("--timeout") + 1] == "40m"
    assert command[command.index("-v") + 1] == "hf://buckets/user/bucket:/outputs"
    assert "VLLM_ALLOW_INSECURE_SERIALIZATION=1" in command
    assert command[command.index("--") - 1] == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
    shell = command[-1]
    assert "scripts/edgethink/deploy_bench_22f.py run-job" in shell
    assert "/outputs/deploy_22f/_inputs/hybrid/" in shell and "--publish-dir /outputs/deploy_22f/hybrid" in shell
    assert "pip" not in shell
    assert "--detach" in bench.build_hf_job_command(bucket="user/bucket", job="hybrid", timeout="30m", submit=True)
    with pytest.raises(ValueError, match="over the 40m cap"):
        bench.build_hf_job_command(bucket="user/bucket", job="hybrid", timeout="41m")


def test_staging_guard_refuses_the_arm_b_master_at_the_current_bucket_size():
    assert bench.require_staging_headroom(BUCKET_BYTES) == BUCKET_BYTES
    assert bench.require_staging_headroom(BUCKET_BYTES, 15_000_000_000) == BUCKET_BYTES + 15_000_000_000
    with pytest.raises(SystemExit, match="82.5 GB guard"):
        bench.require_staging_headroom(BUCKET_BYTES, ARM_B_MASTER_BYTES)
    assert bench.require_staging_headroom(bench.STAGING_GUARD_BYTES - 1) == 82_499_999_999
    with pytest.raises(SystemExit):
        bench.require_staging_headroom(bench.STAGING_GUARD_BYTES)


def test_plans_resolve_sources_requests_and_parity_references():
    stock = bench.build_plan("stock_controls", bench.job_steps("stock_controls"), [{"id": "sanity/x"}], "58m")
    assert stock["budget_seconds"] == 3480 and stock["concurrency"] == 96
    assert stock["requests"] == {"seed0": "/tmp/22f_io/requests_seed0.jsonl"}
    assert stock["sources"]["stock"] == {
        "repo_id": "google/gemma-4-E4B-it", "revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
    }  # fmt: skip
    assert stock["sources"]["quasar"]["revision"] == "2847dd018aec5d82a823c0d9ce3ceff609c17f9a"
    assert [step["target"] for step in stock["steps"]] == [
        "stock_bf16", "stock_w4_marlin_ple_int8", "stock_w4_marlin_ple_int4",
    ]  # fmt: skip
    assert stock["steps"][1]["parity_refs"] == [("parity_against_stock_bf16", "/tmp/22f_out/stock_bf16.json")]
    assert json.loads(json.dumps(stock))["steps"][1]["bench_concurrency"] == [1, 32]

    hybrid = bench.build_plan("hybrid", bench.job_steps("hybrid"), [], "40m")
    assert dict(hybrid["steps"][0]["parity_refs"])["parity_against_arm_b_mixed_bf16_ple"] == (
        "/outputs/deploy_21c3/job1/arm_b_mixed_w3w4_humming.json"
    )
    assert hybrid["sources"]["arm_b_export"] == {"path": "/outputs/checkpoints/sft_21a_b1_shortest_natural_step350"}
    assert hybrid["steps"][1] == {**hybrid["steps"][1], "target": "arm_b_marlin_ple_int8", "probe": False, "evals": ()}

    fallback = bench.job_steps("seeds", ["arm_b_marlin_ple_int8"])
    assert [step.target for step in fallback] == ["arm_b_marlin_ple_int8"]
    seeds = bench.build_plan("seeds", fallback, [], "22m")
    assert sorted(seeds["requests"]) == ["seed0", "seed1", "seed2"]
    concise = bench.build_plan("bf16_anchors", bench.job_steps("bf16_anchors"), [], "50m")
    assert concise["requests"]["concise"] == "/tmp/22f_io/requests_concise.jsonl"
    assert concise["steps"][1]["bench"] == "concise" and concise["steps"][1]["bench_concurrency"] == (32,)
    with pytest.raises(ValueError, match="seeds job evaluates only"):
        bench.job_steps("hybrid", ["arm_b_marlin_ple_int8"])
    with pytest.raises(ValueError, match="named twice"):
        bench.job_steps("seeds", ["stock_bf16", "stock_bf16"])


BASELINE_TARGETS = ["arm_b_marlin_ple_int8", "stock_w4_marlin_ple_int8", "stock_bf16"]


def test_seeds_job_takes_several_targets_in_a_folder_of_their_own_under_a_scaled_cap():
    own = bench.job_steps("seeds")
    assert bench.remote_job_dir("seeds", own) == "seeds" and bench.timeout_cap_minutes("seeds", own) == 22
    steps = bench.job_steps("seeds", BASELINE_TARGETS)
    assert [(step.target, step.evals, step.probe, step.bench) for step in steps] == [
        (target, ("seed1", "seed2"), False, None) for target in BASELINE_TARGETS
    ]
    with pytest.raises(ValueError, match="needs --run-tag"):
        bench.remote_job_dir("seeds", steps)
    with pytest.raises(ValueError, match="not a plain name"):
        bench.remote_job_dir("seeds", steps, "../hybrid")
    assert bench.remote_job_dir("seeds", steps, "baselines") == "seeds_baselines"
    assert bench.timeout_cap_minutes("seeds", steps) == 66
    assert bench.cost_ceiling(bench.timeout_cap_minutes("seeds", steps)) <= bench.SEEDS_CAP_DOLLARS

    command = bench.build_hf_job_command(
        bucket="user/bucket", job="seeds", timeout="60m", steps=steps, run_tag="baselines"
    )
    shell = command[-1]
    assert "/outputs/deploy_22f/_inputs/seeds_baselines/" in shell
    assert shell.endswith("--publish-dir /outputs/deploy_22f/seeds_baselines")
    assert command[command.index("--") - 1] == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
    with pytest.raises(ValueError, match="over the 66m cap"):
        bench.build_hf_job_command(bucket="user/bucket", job="seeds", timeout="67m", steps=steps, run_tag="baselines")
    with pytest.raises(ValueError, match="over the 22m cap"):
        bench.build_hf_job_command(bucket="user/bucket", job="seeds", timeout="23m")

    plan = bench.build_plan("seeds_baselines", steps, [], "60m")
    assert sorted(plan["requests"]) == ["seed0", "seed1", "seed2"] and plan["budget_seconds"] == 3600
    assert [step["target"] for step in plan["steps"]] == BASELINE_TARGETS


def test_run_job_evaluates_seeds_one_and_two_of_each_target_packing_only_the_packed_ones(tmp_path, monkeypatch):
    plan = bench.build_plan("seeds_baselines", bench.job_steps("seeds", BASELINE_TARGETS), [], "60m")
    code, report, parts = _run_plan(tmp_path, monkeypatch, plan)
    assert code == 0 and [step["verdict"] for step in report["steps"]] == ["COMPLETED"] * 3
    assert parts == [
        ("source", "arm_b_export"),
        ("pack", "arm_b_marlin_ple_int8"),
        ("eval", "arm_b_marlin_ple_int8_seed1", 96),
        ("eval", "arm_b_marlin_ple_int8_seed2", 96),
        ("source", "stock"),
        ("pack", "stock_w4_marlin_ple_int8"),
        ("eval", "stock_w4_marlin_ple_int8_seed1", 96),
        ("eval", "stock_w4_marlin_ple_int8_seed2", 96),
        ("source", "stock"),
        ("eval", "stock_bf16_seed1", 96),
        ("eval", "stock_bf16_seed2", 96),
    ]


def test_submit_from_a_changed_tree_needs_allow_dirty(monkeypatch, capsys):
    monkeypatch.setattr(bench.shutil, "which", lambda name: "hf")
    monkeypatch.setattr(bench.jobs, "tracked_changes", lambda: [" M scripts/edgethink/x.py"])
    args = argparse.Namespace(
        job="seeds", bucket="user/bucket", target=BASELINE_TARGETS, run_tag="baselines", timeout="60m",
        submit=True, allow_dirty=False, stage_dir=Path("unused"),
    )  # fmt: skip
    with pytest.raises(SystemExit, match="differ from HEAD"):
        bench.submit(args)

    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop

    monkeypatch.setattr(bench.jobs, "require_private_bucket", stop)
    args.allow_dirty = True
    with pytest.raises(Stop):
        bench.submit(args)
    assert "the job runs HEAD's code" in capsys.readouterr().out


def _run_plan(tmp_path, monkeypatch, plan, *, gate_passes=True):
    """Run ``run_job`` with every GPU part replaced; returns ``(exit code, report, parts in call order)``."""
    parts = []

    def fake_child(command, log, timeout):
        part = "probe" if "serve-probe" in command else "pack"
        parts.append((part, command[command.index("--config") + 1] if part == "pack" else Path(command[2]).name))
        if part == "probe":
            name = Path(command[command.index("--out") + 1]).stem
            body = _served(name, top1=0.99 if gate_passes else 0.5)["served"] if bench.TARGETS[name].decoder else {
                "gpu_inspect": {"x": 1}, "gpu_inspect_error": None,
            }  # fmt: skip
            Path(command[command.index("--out") + 1]).write_text(json.dumps({**body, "parity": []}), encoding="utf-8")
        return {"returncode": 0, "seconds": 1.0, "weights_gib": 7.2}

    def fake_eval(model_dir, requests, sanity, out, tag, *, concurrency):
        parts.append(("eval", tag, concurrency))
        return {"tag": tag, "passed": True}

    def fake_bench(model_dir, requests, sanity, out, tag, *, concurrencies, deadline):
        parts.append(("bench", tag, tuple(concurrencies)))
        return {"tag": tag, "complete": True}

    def fake_source(kind, plan_, work, sources):
        parts.append(("source", kind))
        return work / "src" / kind

    monkeypatch.setattr(bench, "WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setattr(bench, "_source_dir", fake_source)
    monkeypatch.setattr(bench, "run_serving_bench", fake_bench)
    monkeypatch.setattr(c3, "_child", fake_child)
    monkeypatch.setattr(c3, "run_vllm_eval", fake_eval)
    monkeypatch.setattr(c3, "_prepare_prompts_bundle", lambda requests, out: out / "prompts_probe.json")
    monkeypatch.setattr(c3, "_load_parity_ref", lambda path: [])
    top1 = 0.99 if gate_passes else 0.5
    monkeypatch.setattr(
        c3, "_compare_against_refs",
        lambda body, refs: {key: {"top1_agreement": top1, "has_non_finite": False} for key in refs},
    )  # fmt: skip
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    args = argparse.Namespace(plan=plan_path, out_dir=tmp_path / "out", publish_dir=tmp_path / "published")
    code = bench.run_job(args)
    return code, json.loads((tmp_path / "published" / "report.json").read_text(encoding="utf-8")), parts


def test_run_job_packs_probes_evaluates_and_benchmarks_in_order(tmp_path, monkeypatch):
    plan = bench.build_plan("hybrid", bench.job_steps("hybrid"), [], "40m")
    code, report, parts = _run_plan(tmp_path, monkeypatch, plan)
    assert code == 0 and report["tmp_cleaned"] is True
    assert [step["verdict"] for step in report["steps"]] == ["COMPLETED", "COMPLETED"]
    assert parts == [
        ("source", "arm_b_export"),
        ("pack", "arm_b_mixed_w3w4_ple_int8"),
        ("probe", "combined_deploy_21c3.py"),
        ("eval", "arm_b_mixed_w3w4_ple_int8_seed0", 96),
        ("bench", "arm_b_mixed_w3w4_ple_int8_plain", (1, 32)),
        ("source", "arm_b_export"),
        ("pack", "arm_b_marlin_ple_int8"),
        ("bench", "arm_b_marlin_ple_int8_plain", (1, 32)),
    ]
    assert report["steps"][0]["gate"]["passed"] is True
    assert report["steps"][0]["gate"]["decoder_kernels"]["gate_up_proj"] == "HummingLinearKernel"


def test_run_job_spends_no_evaluation_on_a_failed_gate_or_an_exhausted_budget(tmp_path, monkeypatch):
    plan = bench.build_plan("hybrid_int4", bench.job_steps("hybrid_int4"), [], "20m")
    code, report, parts = _run_plan(tmp_path, monkeypatch, plan, gate_passes=False)
    assert code == 1 and report["steps"][0]["verdict"] == "GATE_FAILED"
    assert [part[0] for part in parts] == ["source", "pack", "probe"]

    exhausted = {**bench.build_plan("quasar", bench.job_steps("quasar"), [], "32m"), "budget_seconds": 300}
    code, report, parts = _run_plan(tmp_path, monkeypatch, exhausted)
    assert code == 1 and report["steps"][0]["verdict"] == "SKIPPED_BUDGET"
    assert [part[0] for part in parts] == ["source", "probe"]


# ---------------------------------------------------------------------------
# Prompt 23: INT4 PLE confirmation and the deterministic parity probe
# ---------------------------------------------------------------------------


def test_prompt_23_jobs_fit_their_shared_cap_and_stay_out_of_the_22f_table():
    confirm, parity = bench.JOBS["int4_confirm"], bench.JOBS["parity"]
    assert confirm.steps == (bench.Step("arm_b_mixed_w3w4_ple_int4", evals=("seed1", "seed2"), bench="plain"),)
    assert [(step.target, step.parity, step.evals, step.bench) for step in parity.steps] == [
        ("arm_b_mixed_w3w4_ple_int8", True, (), None), ("arm_b_marlin_ple_int8", True, (), None),
    ]  # fmt: skip
    assert bench.cost_ceiling(confirm.timeout_minutes) + bench.cost_ceiling(parity.timeout_minutes) <= 1.85
    assert not {row["job"] for row in bench.job_table("user/bucket")} & set(bench.PROMPT_23_JOBS)
    plan = bench.build_plan("parity", bench.job_steps("parity"), [], "12m")
    assert [step["parity"] for step in plan["steps"]] == [True, True] and plan["budget_seconds"] == 720
    assert bench.DECODERS["arm_b_mixed"].expected_sha256 == bench.DECODERS["arm_b_marlin"].expected_sha256


def test_parity_probe_takes_the_first_prompts_of_each_suite_in_file_order():
    requests = [{"id": f"{suite}::{index}", "prompt": "p"} for index in range(6) for suite in bench.packed_probe.SUITES]
    rows = bench.parity_probe_rows(requests)
    assert len(rows) == 16 and [row["id"] for row in rows[:5]] == [
        "dev_math::0", "dev_math::1", "dev_math::2", "dev_math::3", "ifeval::0",
    ]  # fmt: skip


def parity_record(greedy, tables, prompt_tables=({7: -0.1, 8: -3.0},)):
    return {"id": "s::0", "prompt_token_ids": [1, 2], "prompt_logprobs": [dict(t) for t in prompt_tables],
            "greedy_token_ids": list(greedy), "greedy_logprobs": [dict(t) for t in tables]}  # fmt: skip


def test_parity_contrast_stops_counting_greedy_positions_after_the_first_divergence():
    reference = parity_record([5, 6, 9], [{5: -0.2, 4: -2.0}, {6: -0.5, 3: -1.0}, {9: -0.1}])
    candidate = parity_record([5, 3, 2], [{5: -0.3, 4: -1.9}, {3: -0.6, 6: -0.9}, {2: -0.1}])
    report = bench.parity_contrast([reference], [candidate])
    assert report["prompt_positions"] == 1 and report["aligned_greedy_positions"] == 2
    assert report["top1_agreement"] == pytest.approx(2 / 3)
    assert report["top1_agreement_aligned_greedy_positions"] == 0.5
    assert report["mean_abs_logprob_difference_on_reference_top1"] == pytest.approx((0.0 + 0.1 + 0.4) / 3)
    assert report["identical_greedy_continuations"] == 0
    assert report["divergence"] == [{"id": "s::0", "first_divergent_greedy_token": 1, "greedy_tokens": 3}]
    same = bench.parity_contrast([reference], [reference])
    assert same["top1_agreement"] == 1.0 and same["identical_greedy_continuations"] == 1
    assert same["aligned_greedy_positions"] == 3 and same["max_abs_logprob_difference_on_reference_top1"] == 0.0


def test_parity_contrast_counts_a_top_token_the_candidate_does_not_list_and_refuses_other_prompts():
    reference = parity_record([], [], prompt_tables=({7: -0.1},))
    candidate = parity_record([], [], prompt_tables=({8: -0.1},))
    report = bench.parity_contrast([reference], [candidate])
    assert report["top1_agreement"] == 0.0 and report["reference_top1_not_in_candidate_top_list"] == 1
    assert report["mean_abs_logprob_difference_on_reference_top1"] is None
    with pytest.raises(ValueError, match="differ in prompt or order"):
        bench.parity_contrast([reference], [{**candidate, "prompt_token_ids": [1, 3]}])
