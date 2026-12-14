"""Wave C: the two-grid decoder of the conventional-W4 master, its config groups, its job and its parity gate."""

from __future__ import annotations

import argparse
import base64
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
import conventional_w4_23 as control  # noqa: E402
import deploy_bench_22f as bench  # noqa: E402
import h3_affine_23 as wave  # noqa: E402
import h3_affine_vllm_preflight as preflight  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import ple_probe_21c2 as ple  # noqa: E402
from quantization.mixed_precision import module_kind  # noqa: E402
from quantization.ste import SCALE_CLAMP_MIN, snap_weight  # noqa: E402

pytestmark = pytest.mark.cpu
MODULES = bench.load_modules()
B1_SPEC = bench.load_b1_spec()
DECODER_PATHS = [str(module["path"]) for module in MODULES if module["quantized"]]
LAYER0 = "model.language_model.layers.0"
H3_INT8, H3_INT4 = "conv_w4_h3_affine_ple_int8", "conv_w4_h3_affine_ple_int4"
U3, W4 = "conv_w4_u3_ple_int8", "conv_w4_marlin_ple_int4"
W4_KINDS = ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj")
MARLIN, HUMMING = "MarlinLinearKernel", "HummingLinearKernel"
SHA = "ab" * 32
# SHA-256 of ``json.dumps(build_quantization_config(...))`` of each target that existed before Wave C, at 917c559c.
CONFIG_SHA256_BEFORE_WAVE_C = {
    "arm_b_mixed_w3w4_ple_int8": "e212826f936d3968a8e92a16cf7c54a09f96e0157c9c5a2ec4bbac95c0f5ef87",
    "arm_b_mixed_w3w4_ple_int4": "3f8a98627ef70f20d6aa7bc0bb29ad3442b27ddb818384b1bcc4786bb69834cf",
    "arm_b_marlin_ple_int8": "9b386f57b0678fe1a087d8539e3033e5624e61c8790cdea33c60a79ad07175d1",
    "stock_w4_marlin_ple_int8": "9b386f57b0678fe1a087d8539e3033e5624e61c8790cdea33c60a79ad07175d1",
    "stock_w4_marlin_ple_int4": "d17ae045ce5b71c0243be36b516c06e6211374d43322026b08029b093c356635",
    "arm_b_affine_w3_ple_int8": "7fc62d50c1044b6037daea8eb43dfd326eaa416cdd2bc73697a0909fe979edf6",
}
ACCOUNTING_SHA256_BEFORE_WAVE_C = {
    "arm_b_mixed_w3w4_ple_int8": "9c62daf38f32f968c3bb042622d2655a27e13f07c2f22c0d14f3c43883510096",
    "arm_b_marlin_ple_int8": "2bf264b244af28992658aa5814a98190999317bdedc46563839325a06dfd4b81",
    "stock_w4_marlin_ple_int4": "0cb3bf2d30188564574c1a82a92c0979ab31f4c019b3514485930f645cd596a1",
    "arm_b_affine_w3_ple_int8": "250aca221a2524e5afa829206d099ef87e65b3063770a139f857508ae25a6baf",
}


def _config(name: str) -> dict:
    return bench.build_quantization_config(name, MODULES, b1_spec=B1_SPEC)


def _unpack_int32(words: torch.Tensor, bits: int, shape: torch.Size) -> torch.Tensor:
    per_word = 32 // bits
    shifts = torch.arange(per_word, dtype=torch.int64) * bits
    unsigned = ((words.to(torch.int64) & 0xFFFFFFFF).unsqueeze(-1) >> shifts) & ((1 << bits) - 1)
    return (unsigned.flatten(1)[:, : shape[1]] - (1 << (bits - 1))).to(torch.int8)


def _weight(seed: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    weight = (torch.randn(64, 128, generator=generator) * 0.05 + 0.01).to(torch.bfloat16)
    return weight, torch.rand(128, generator=generator) + 0.1


def _round_trip(decoder: str, path: str) -> tuple[bench.LayerGrid, bench.LayerGrid, dict[str, torch.Tensor]]:
    weight, channel = _weight()
    rule = bench.DECODERS[bench.layer_decoder(decoder, path)]
    word = bench.word_bits(decoder, path, B1_SPEC)
    reference = bench.snap_layer(decoder, path, weight, B1_SPEC, channel if rule.affine else None)
    tensors, exact, max_diff = bench.pack_layer(
        reference, word, rule.group_size, ple._pack_int32_fallback, _unpack_int32
    )
    assert exact and max_diff == 0.0
    return reference, bench.unpack_grid(tensors, word, rule.group_size, _unpack_int32), tensors


# ---------------------------------------------------------------------------
# The two-grid decoder: pack, unpack, and the grid of each kind
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["mlp.gate_proj", "mlp.up_proj"])
def test_h3_gate_and_up_round_trip_as_affine_int3_in_groups_of_32(kind):
    reference, held, tensors = _round_trip("conv_w4_h3_affine", f"{LAYER0}.{kind}")
    assert reference.bits == 3 and reference.zero_points is not None
    assert set(tensors) == set(bench.PACKED_SUFFIXES)
    assert list(tensors["weight_scale"].shape) == [64, 128 // 32]
    assert int(reference.codes.min()) >= 0 and int(reference.codes.max()) <= 7
    assert bench._same_codes(held.codes, reference.codes)
    assert bench._same_tensor(held.scales, reference.scales.to(torch.bfloat16))
    assert bench._same_codes(held.zero_points, reference.zero_points)
    assert held.snapped.dtype == torch.bfloat16 and bench._same_tensor(held.snapped, reference.snapped)
    # The Arm B anchor's algorithm, on the continuous master and not on its W4 snap.
    weight, channel = _weight()
    anchor = bench.snap_layer("arm_b_affine_w3", f"{LAYER0}.{kind}", weight, B1_SPEC, channel)
    assert bench._same_codes(anchor.codes, reference.codes) and bench._same_tensor(anchor.snapped, reference.snapped)


@pytest.mark.parametrize(
    "kind", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.down_proj"]
)
def test_h3_attention_and_down_round_trip_on_exactly_the_trained_w4_grid(kind):
    path = f"{LAYER0}.{kind}"
    reference, held, tensors = _round_trip("conv_w4_h3_affine", path)
    assert reference.bits == 4 and reference.zero_points is None and held.zero_points is None
    assert "weight_zero_point" not in tensors and list(tensors["weight_scale"].shape) == [64, 128 // 64]
    assert bench._same_codes(held.codes, reference.codes)
    assert bench._same_tensor(held.scales, reference.scales)
    assert bench._same_tensor(held.snapped, reference.snapped)
    weight, _ = _weight()
    trained = snap_weight(weight, 4, 64, SCALE_CLAMP_MIN)
    conventional = bench.snap_layer("conv_w4", path, weight, B1_SPEC, None)
    for grid in (reference, conventional):
        assert bench._same_codes(grid.codes, trained.codes)
        assert bench._same_tensor(grid.scales, trained.scales.to(torch.bfloat16))
        assert bench._same_tensor(grid.snapped, trained.snapped_weight)


def test_a_changed_code_scale_or_zero_point_is_not_the_reference():
    reference, held, tensors = _round_trip("conv_w4_h3_affine", f"{LAYER0}.mlp.gate_proj")
    flipped = held.codes.clone()
    flipped[0, 0] = (flipped[0, 0] + 1) % 8
    assert not bench._same_codes(flipped, reference.codes)
    nudged = dict(tensors, weight_scale=torch.nextafter(tensors["weight_scale"].float(), torch.tensor(9.0)) * 1.01)
    assert not bench._same_tensor(
        bench.unpack_grid(nudged, 3, 32).snapped.float().to(torch.bfloat16), reference.snapped
    )
    moved = held.zero_points.clone()
    moved[0, 0] = (moved[0, 0] + 1) % 8
    assert not bench._same_codes(moved, reference.zero_points)


@pytest.mark.parametrize(
    ("decoder", "expected"),
    [
        (
            "conv_w4_h3_affine",
            {"gate_up_proj": (3, 3, 32, True), **dict.fromkeys(("down_proj", "qkv_proj", "o_proj"), (4, 4, 64, False))},
        ),
        ("conv_w4_u3", dict.fromkeys(bench.FUSED_KIND.values(), (3, 3, 32, True))),
        ("conv_w4", dict.fromkeys(bench.FUSED_KIND.values(), (4, 4, 64, False))),
    ],
)  # fmt: skip
def test_every_member_of_a_fused_linear_is_on_one_grid(decoder, expected):
    grids: dict[str, set] = {}
    for path in DECODER_PATHS:
        rule = bench.DECODERS[bench.layer_decoder(decoder, path)]
        bits, word = bench.grid_bits(decoder, path, B1_SPEC), bench.word_bits(decoder, path, B1_SPEC)
        grids.setdefault(bench.FUSED_KIND[module_kind(path)], set()).add((bits, word, rule.group_size, rule.affine))
    assert grids == {fused: {grid} for fused, grid in expected.items()}
    assert bench.DECODERS[decoder].source == bench.CONV_W4_MASTER and bench.DECODERS[decoder].expected_sha256 is None


def test_only_a_humming_kernel_is_given_three_bit_words_or_zero_points():
    for decoder in ("conv_w4_h3_affine", "conv_w4_u3", "conv_w4"):
        for path in DECODER_PATHS:
            rule = bench.DECODERS[bench.layer_decoder(decoder, path)]
            kernel = bench.DECODERS[decoder].kernels[bench.FUSED_KIND[module_kind(path)]]
            assert (kernel == HUMMING) == rule.affine == (bench.word_bits(decoder, path, B1_SPEC) == 3)


# ---------------------------------------------------------------------------
# quantization_config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "ple_mode"), [(H3_INT8, "int8"), (H3_INT4, "int4")])
def test_h3_config_groups_are_disjoint_cover_the_decoder_and_keep_the_ple_apart(name, ple_mode):
    config = _config(name)
    groups = config["config_groups"]
    assert list(groups) == ["group_0", "group_1", "group_2"]
    assert groups["group_0"]["targets"] == [r"re:.*\.(down_proj|k_proj|o_proj|q_proj|v_proj)$"]
    assert groups["group_1"]["targets"] == [r"re:.*\.(gate_proj|up_proj)$"]
    grid = {
        group: (body["weights"]["num_bits"], body["weights"]["symmetric"], body["weights"]["group_size"])
        for group, body in groups.items()
    }
    ple_weights = c3.PLE_SCHEME_SPECS[ple_mode]["weights"]
    assert grid == {
        "group_0": (4, True, 64), "group_1": (3, False, 32),
        "group_2": (ple_weights["num_bits"], ple_weights["symmetric"], ple_weights["group_size"]),
    }  # fmt: skip
    assert all(body["weights"]["strategy"] == "group" and body["weights"]["type"] == "int" for body in groups.values())
    assert config["format"] == "pack-quantized" and all(body["format"] == "pack-quantized" for body in groups.values())
    claimed = {path: bench.claiming_groups(config, path) for path in DECODER_PATHS}
    assert all(len(found) == 1 for found in claimed.values())
    assert {path for path, found in claimed.items() if found == ["group_1"]} == {
        path for path in DECODER_PATHS if module_kind(path) in ("gate_proj", "up_proj")
    }
    assert {path for path, found in claimed.items() if found == ["group_0"]} == {
        path for path in DECODER_PATHS if module_kind(path) in W4_KINDS
    }
    ple_class = next(str(module["class_name"]) for module in MODULES if module["path"] == ple.PLE_MODULE_PATH)
    assert bench.claiming_groups(config, ple.PLE_MODULE_PATH, ple_class) == ["group_2"]
    assert config["ignore"] == c3.combined_ignore_list(MODULES)
    assert not set(config["ignore"]) & {*DECODER_PATHS, ple.PLE_MODULE_PATH}


def test_h3_decoder_groups_are_the_weights_of_the_single_grid_configs():
    h3 = _config(H3_INT8)["config_groups"]
    assert h3["group_0"]["weights"] == _config(W4)["config_groups"]["group_0"]["weights"]
    assert h3["group_1"]["weights"] == _config(U3)["config_groups"]["group_0"]["weights"]
    assert h3["group_0"]["weights"] == _config("arm_b_marlin_ple_int8")["config_groups"]["group_0"]["weights"]
    assert h3["group_1"]["weights"] == _config("arm_b_affine_w3_ple_int8")["config_groups"]["group_0"]["weights"]
    int8, int4 = _config(H3_INT8), _config(H3_INT4)
    assert int8["config_groups"]["group_2"] != int4["config_groups"]["group_2"]
    for config in (int8, int4):
        del config["config_groups"]["group_2"]
    assert int8 == int4


def test_a_config_whose_groups_overlap_or_miss_a_linear_is_refused(monkeypatch):
    mixed = c3.build_combined_quantization_config

    def overlapping(name, *args, **kwargs):
        config = mixed(name, *args, **kwargs)
        if name.startswith("arm_b_mixed_w3w4_humming"):
            wider = r"re:.*\.(down_proj|gate_proj|k_proj|o_proj|q_proj|v_proj)$"
            config["config_groups"]["group_0"]["targets"] = [wider]
        return config

    monkeypatch.setattr(c3, "build_combined_quantization_config", overlapping)
    with pytest.raises(ValueError, match="not one grid"):
        _config(H3_INT8)


def test_single_grid_targets_of_the_master_reuse_the_existing_configs():
    assert _config(W4) == _config("stock_w4_marlin_ple_int4")
    assert _config(U3) == _config("arm_b_affine_w3_ple_int8")


@pytest.mark.parametrize("name", sorted(CONFIG_SHA256_BEFORE_WAVE_C))
def test_configs_of_the_earlier_targets_are_byte_for_byte_unchanged(name):
    assert hashlib.sha256(json.dumps(_config(name)).encode()).hexdigest() == CONFIG_SHA256_BEFORE_WAVE_C[name]
    target = bench.TARGETS[name]
    twin = bench.DECODERS[target.decoder].c3_twin
    if twin is not None:
        assert _config(name) == c3.build_combined_quantization_config(f"{twin}_ple_{target.ple}", MODULES)


@pytest.mark.parametrize("name", sorted(ACCOUNTING_SHA256_BEFORE_WAVE_C))
def test_packing_of_the_earlier_targets_is_unchanged(name):
    accounting = json.dumps(bench.theoretical_accounting(name, MODULES), sort_keys=True)
    assert hashlib.sha256(accounting.encode()).hexdigest() == ACCOUNTING_SHA256_BEFORE_WAVE_C[name]
    decoder = bench.TARGETS[name].decoder
    spec = bench.DECODERS[decoder]
    assert not spec.kind_decoders
    assert {bench.layer_decoder(decoder, path) for path in DECODER_PATHS} == {decoder}
    words = {bench.FUSED_KIND[module_kind(path)]: bench.word_bits(decoder, path, B1_SPEC) for path in DECODER_PATHS}
    assert words == {fused: 3 if kernel == HUMMING else 4 for fused, kernel in spec.kernels.items()}


def test_accounting_of_the_two_grid_decoder_is_the_sum_of_its_grids():
    h3 = bench.theoretical_accounting(H3_INT8, MODULES)
    shapes = {str(m["path"]): [int(n) for n in m["weight_shape"]] for m in MODULES if m["quantized"]}
    affine = [shape for path, shape in shapes.items() if module_kind(path) in ("gate_proj", "up_proj")]
    plain = [shape for path, shape in shapes.items() if module_kind(path) in W4_KINDS]
    assert len(affine) == 84 and len(plain) == 174
    assert h3["zero_point_elems"] == sum(rows * cols // 32 for rows, cols in affine)
    assert h3["scales"] == h3["zero_point_elems"] + sum(rows * cols // 64 for rows, cols in plain)
    assert h3["code_bits"] == 3 * sum(r * c for r, c in affine) + 4 * sum(r * c for r, c in plain)
    u3, w4 = bench.theoretical_accounting(U3, MODULES), bench.theoretical_accounting(W4, MODULES)
    assert u3["code_bits"] < h3["code_bits"] < w4["code_bits"] and w4["zero_point_elems"] == 0


def test_key_audit_expects_zero_points_on_gate_and_up_alone():
    core = ("weight_packed", "weight_scale", "weight_shape")
    keys = [f"{path}.{suffix}" for path in DECODER_PATHS for suffix in core]
    keys += [f"{path}.weight_zero_point" for path in DECODER_PATHS if module_kind(path) in ("gate_proj", "up_proj")]
    keys += [f"{ple.PLE_MODULE_PATH}.{suffix}" for suffix in core]
    keys.append(ple.EMBED_TOKENS_KEY)
    assert bench.audit_packed_keys(H3_INT8, keys, DECODER_PATHS)["passed"]
    everywhere = keys + [f"{LAYER0}.mlp.down_proj.weight_zero_point"]
    assert not bench.audit_packed_keys(H3_INT8, everywhere, DECODER_PATHS)["passed"]
    missing = [key for key in keys if key != f"{LAYER0}.mlp.up_proj.weight_zero_point"]
    assert not bench.audit_packed_keys(H3_INT8, missing, DECODER_PATHS)["passed"]


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def test_expected_kernel_histograms():
    unquantized = {"UnquantizedLinearMethod:none": bench.UNQUANTIZED_SERVED_LINEARS}
    humming, marlin = (f"CompressedTensorsLinearMethod:{kernel}" for kernel in (HUMMING, MARLIN))
    assert bench.expected_kernel_histogram("conv_w4_h3_affine") == {**unquantized, humming: 42, marlin: 126}
    assert bench.expected_kernel_histogram("conv_w4_u3") == {**unquantized, humming: 168}
    assert bench.expected_kernel_histogram("conv_w4") == {**unquantized, marlin: 168}
    assert bench.DECODERS["conv_w4_h3_affine"].kernels == {
        "gate_up_proj": HUMMING, "down_proj": MARLIN, "qkv_proj": MARLIN, "o_proj": MARLIN,
    }  # fmt: skip


def test_preflight_payload_states_the_scheme_and_kernel_of_each_served_module():
    payload = wave.preflight_config(H3_INT8)
    probes = {probe["label"]: probe for probe in payload["probes"]}
    assert list(probes) == ["gate_up_proj", "down_proj", "qkv_proj", "o_proj", "embed_tokens_per_layer"]
    assert probes["gate_up_proj"]["expected"] == {
        "groups": ["group_1"], "num_bits": 3, "symmetric": False, "group_size": 32, "strategy": "group",
        "kernel": HUMMING,
    }  # fmt: skip
    for label in ("down_proj", "qkv_proj", "o_proj"):
        assert probes[label]["expected"] == {
            "groups": ["group_0"], "num_bits": 4, "symmetric": True, "group_size": 64, "strategy": "group",
            "kernel": MARLIN,
        }  # fmt: skip
    assert (probes["gate_up_proj"]["in_features"], probes["gate_up_proj"]["out_features"]) == (2560, 20480)
    assert (probes["qkv_proj"]["in_features"], probes["qkv_proj"]["out_features"]) == (2560, 3072)
    assert probes["embed_tokens_per_layer"]["expected"]["groups"] == ["group_2"]
    assert payload["quantization_config"] == _config(H3_INT8) and payload["decoder_paths"] == DECODER_PATHS
    assert payload["packed_modules_mapping"] == {
        "gate_up_proj": ["gate_proj", "up_proj"], "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    }  # fmt: skip


def test_preflight_reads_the_exported_payload_and_matches_targets_as_the_driver_does(tmp_path, monkeypatch):
    assert wave.main(["export-config", "--out", str(tmp_path / "plain.json")]) == 0
    assert wave.main(["export-config", "--out", str(tmp_path / "packed.b64"), "--base64"]) == 0
    payload = preflight.read_payload(str(tmp_path / "plain.json"))
    assert payload == wave.preflight_config(H3_INT8)
    encoded = (tmp_path / "packed.b64").read_text(encoding="utf-8")
    assert len(encoded) < 100_000 and base64.b64decode(encoded)
    monkeypatch.setenv(preflight.CONFIG_ENV, encoded)
    assert preflight.read_payload(None) == payload
    monkeypatch.delenv(preflight.CONFIG_ENV)
    with pytest.raises(ValueError, match=preflight.CONFIG_ENV):
        preflight.read_payload(None)
    config = payload["quantization_config"]
    for path in DECODER_PATHS:
        assert preflight.own_claims(config, path, "Linear") == bench.claiming_groups(config, path)
    assert preflight.own_claims(config, "vision_tower.encoder.layers.0.norm", "LayerNorm") == []


# ---------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------


def test_the_targets_of_the_wave_are_the_four_on_the_conventional_w4_master():
    assert wave.TARGETS == (H3_INT4, H3_INT8, W4, U3)
    assert wave.require_targets("smoke", []) == (H3_INT8,)
    with pytest.raises(ValueError, match="--target"):
        wave.require_targets("eval", [])
    with pytest.raises(ValueError, match="each target once"):
        wave.require_targets("eval", [U3, U3])
    with pytest.raises(ValueError, match="each target once"):
        wave.require_targets("eval", ["arm_b_marlin_ple_int8"])


def test_smoke_bundle_is_one_capped_gpu_job_on_the_unmodified_vllm_image():
    bundle = wave.job_bundle("smoke", (H3_INT8,))
    assert (bundle.flavor, bundle.image, bundle.cap_dollars) == ("rtx-pro-6000", wave.jobs.VLLM_IMAGE, 4.00)
    assert wave.HF_CAP_DOLLARS == 4.00
    assert bundle.timeout_minutes == 6 + 3 + (3 + 3 + 5) == 20
    assert bundles.worst_case_dollars(bundle) == pytest.approx(20 * 2.75 / 60)
    assert bundle.remote == "conv_w4_23/wave_c/smoke__h3_affine_ple_int8"
    assert f"--target {H3_INT8} " in bundle.shell and "--stage smoke" in bundle.shell
    assert f"--train-dir /outputs/{control.REMOTE_ROOT}/train" in bundle.shell
    assert "--calibration-dir /outputs/conv_w4_23/wave_c/calibration" in bundle.shell
    assert f"--budget-seconds {20 * 60 - 120}" in bundle.shell and "--moments-sha256" not in bundle.shell
    command = bundles.job_command(bundle, "user/bucket")
    assert "--dry-run" in command and "--detach" not in command
    # The moments and the affine parameters of gate/up are all the run adds to the bucket: no packed checkpoint.
    zero_points = bench.theoretical_accounting(H3_INT8, MODULES)["zero_point_elems"]
    assert bundle.staged_bytes == 3 * zero_points + wave.MOMENTS_BYTES < 250e6


def test_worst_case_of_each_run_counts_every_part_and_the_cap_counts_what_was_spent():
    eval_one = wave.job_bundle("eval", (H3_INT8,), moments_sha256=SHA)
    assert eval_one.timeout_minutes == 6 + (3 + 3 + 5 + 8 + 10) == 35
    assert f"--moments-sha256 {SHA}" in eval_one.shell
    assert bundles.require_within_cap(eval_one, spent_dollars=0.92) == pytest.approx(0.92 + 35 * 2.75 / 60)
    with pytest.raises(ValueError, match="over the \\$4.00 cap"):
        bundles.require_within_cap(eval_one, spent_dollars=2.50)
    no_bench = wave.job_bundle("eval", (H3_INT8, U3), moments_sha256=SHA, bench_trials=False)
    assert no_bench.timeout_minutes == 6 + 2 * (3 + 3 + 5 + 8) and "--no-bench" in no_bench.shell
    with pytest.raises(ValueError, match="over the \\$4.00 cap"):
        bundles.require_within_cap(wave.job_bundle("eval", wave.TARGETS, moments_sha256=SHA))
    plain_w4 = wave.job_bundle("eval", (W4,))
    assert plain_w4.timeout_minutes == 35 and plain_w4.staged_bytes == 0
    with pytest.raises(ValueError, match="--moments-sha256"):
        wave.job_bundle("eval", (W4,), moments_sha256=SHA)
    with pytest.raises(ValueError, match="--moments-sha256"):
        wave.job_bundle("eval", (U3,), moments_sha256="not-a-digest")
    with pytest.raises(ValueError, match="plain name"):
        wave.job_bundle("smoke", (H3_INT8,), run_tag="../elsewhere")
    assert wave.job_bundle("smoke", (H3_INT8,), run_tag="retry1").remote == "conv_w4_23/wave_c/smoke_retry1"


def _uploads(tmp_path: Path, monkeypatch) -> list[bool]:
    asked = []

    def uploads(*, collect: bool, eval_seeds=wave.EVAL_SEEDS) -> dict[str, Path]:
        asked.append(collect)
        path = tmp_path / "requests_seed0.jsonl"
        path.write_text("{}\n", encoding="utf-8")
        return {"requests_seed0.jsonl": path}

    monkeypatch.setattr(wave, "job_uploads", uploads)
    monkeypatch.setattr(bundles.jobs, "run_cli", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran a CLI")))
    monkeypatch.setattr(bundles.jobs, "submit_job", lambda *a, **k: (_ for _ in ()).throw(AssertionError("submitted")))
    return asked


def test_submit_defaults_to_a_dry_run_of_the_smallest_run(tmp_path, monkeypatch, capsys):
    asked = _uploads(tmp_path, monkeypatch)
    assert wave.main(["submit", "--stage", "smoke", "--bucket", "user/bucket"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["submitted"] is False and printed["targets"] == [H3_INT8]
    assert printed["parts"] == ["pack", "reference", "probe"] and printed["collects_moments"] is True
    assert printed["worst_case_dollars"] == 0.92 and printed["cap_dollars"] == 4.0
    assert "--dry-run" in printed["command"] and asked == [True]
    assert wave.main(
        ["submit", "--stage", "eval", "--bucket", "user/bucket", "--target", H3_INT8, "--moments-sha256", SHA]
    ) == 0  # fmt: skip
    printed = json.loads(capsys.readouterr().out)
    assert printed["collects_moments"] is False and printed["worst_case_dollars"] == 1.6 and asked == [True, False]
    assert printed["parts"] == ["pack", "reference", "probe", "eval", "bench"]


def test_submit_stops_over_the_cap_without_touching_the_bucket(tmp_path, monkeypatch, capsys):
    _uploads(tmp_path, monkeypatch)
    arguments = ["submit", "--stage", "eval", "--bucket", "user/bucket", "--target", H3_INT8, "--moments-sha256", SHA]
    assert wave.main([*arguments, "--spent-dollars", "2.41", "--submit"]) == 2
    assert "over the $4.00 cap" in capsys.readouterr().out
    assert wave.main(["submit", "--stage", "eval", "--bucket", "user/bucket"]) == 2
    assert "--target" in capsys.readouterr().out


def test_moments_are_collected_on_the_rows_the_arm_b_moments_used(tmp_path, monkeypatch):
    rows = tmp_path / "calibration_rows.jsonl"
    rows.write_text('{"text": "other rows"}\n', encoding="utf-8")
    monkeypatch.setattr(wave, "CALIBRATION_ROWS", rows)
    monkeypatch.setattr(control, "deploy_uploads", lambda: {})
    monkeypatch.setattr(
        wave.bench,
        "frozen_inputs",
        lambda labels, **k: {f"requests_{lbl}.jsonl": tmp_path / f"requests_{lbl}.jsonl" for lbl in labels},
    )
    pinned = "0cf864e3ea1a575f5784797b82f683a6016c281ebdb83104b95d572d255c28c5"
    assert wave.pregate.EXPECTED_CALIB_ROWS_SHA256 == pinned
    with pytest.raises(ValueError, match="calibration rows"):
        wave.job_uploads(collect=True)
    assert "calibration_rows.jsonl" not in wave.job_uploads(collect=False)
    monkeypatch.setattr(wave.c3, "_child", lambda *a, **k: (_ for _ in ()).throw(AssertionError("collected")))
    with pytest.raises(ValueError, match="calibration rows"):
        wave.collect_moments(tmp_path, rows, tmp_path / "calibration", tmp_path, tmp_path)


def test_published_moments_are_read_only_under_their_sha256(tmp_path):
    calibration, work = tmp_path / "calibration", tmp_path / "work"
    assert wave.fetch_published_moments(calibration, work, None) is None
    calibration.mkdir()
    published = calibration / wave.MOMENTS_FILE
    published.write_bytes(b"moments")
    digest = hashlib.sha256(b"moments").hexdigest()
    with pytest.raises(RuntimeError, match="--moments-sha256"):
        wave.fetch_published_moments(calibration, work, None)
    with pytest.raises(ValueError):
        wave.fetch_published_moments(calibration, work, SHA)
    local = wave.fetch_published_moments(calibration, work, digest)
    assert local == work / wave.MOMENTS_FILE and local.read_bytes() == b"moments"


def test_a_file_is_published_once_and_a_second_one_is_compared_with_it(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.write_bytes(b"affine parameters")
    second.write_bytes(b"other parameters")
    published = tmp_path / "calibration" / "affine_params.safetensors"
    record = wave.publish_once(first, published)
    assert record == {
        "file": str(published), "bytes": 17, "sha256": hashlib.sha256(b"affine parameters").hexdigest(),
        "already_published": False, "identical_to_published": True,
    }  # fmt: skip
    assert wave.publish_once(first, published)["identical_to_published"] is True
    again = wave.publish_once(second, published)
    assert again["already_published"] is True and again["identical_to_published"] is False
    assert published.read_bytes() == b"affine parameters"


def _train_dir(tmp_path: Path, *, recorded: bytes = b"master", passed: bool = True) -> Path:
    train = tmp_path / "train"
    train.mkdir()
    (train / control.DECODER_MASTER).write_bytes(b"master")
    report = {
        "passed": passed, "final_snap_sha256": "f" * 64,
        "decoder_master": {"sha256": hashlib.sha256(recorded).hexdigest(), "bytes": 6},
    }  # fmt: skip
    (train / "train_report.json").write_text(json.dumps(report), encoding="utf-8")
    return train


def _job_args(tmp_path: Path, monkeypatch, targets: list[str], stage: str = "smoke", **extra) -> argparse.Namespace:
    monkeypatch.setattr(wave, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(bundles, "IO_DIR", str(tmp_path / "io"))
    (tmp_path / "io").mkdir()
    (tmp_path / "io" / "sanity.json").write_text("[]", encoding="utf-8")
    return argparse.Namespace(**{
        "stage": stage, "target": targets, "train_dir": str(tmp_path / "train"), "no_bench": False,
        "calibration_dir": str(tmp_path / "calibration"), "publish_dir": str(tmp_path / "published"),
        "budget_seconds": 1080.0, "moments_sha256": None, "eval_seed": [], **extra,
    })  # fmt: skip


def test_job_refuses_a_staged_master_that_is_not_the_one_training_hashed(tmp_path, monkeypatch):
    _train_dir(tmp_path, recorded=b"another master")
    args = _job_args(tmp_path, monkeypatch, [W4])
    monkeypatch.setattr(bench, "_run_step", lambda *a, **k: (_ for _ in ()).throw(AssertionError("packed")))
    assert wave.run_job(args) == 1
    report = json.loads((tmp_path / "published" / "report.json").read_text(encoding="utf-8"))
    assert report["passed"] is False and report["steps"] == [] and "master" not in report
    assert "is not the file the training job hashed" in report["error"]
    assert not (tmp_path / "work" / "stock").exists()
    with pytest.raises(RuntimeError, match="is not the file the training job hashed"):
        control.overlay_source(tmp_path / "train", tmp_path / "elsewhere")
    assert not (tmp_path / "elsewhere").exists()


def test_job_refuses_a_training_record_that_did_not_pass(tmp_path):
    with pytest.raises(RuntimeError, match="does not say it passed"):
        control.overlay_source(_train_dir(tmp_path, passed=False), tmp_path / "work")


def _served_job(tmp_path: Path, monkeypatch, verdicts: dict[str, str]) -> list[dict]:
    """``run_job`` with the overlay, the moments and the steps replaced; returns what each step was given."""
    train = _train_dir(tmp_path)
    trained = json.loads((train / "train_report.json").read_text(encoding="utf-8"))
    source = tmp_path / "work" / "source"
    monkeypatch.setattr(control, "overlay_source", lambda train_dir, work: (source, trained))
    monkeypatch.setattr(c3, "_prepare_prompts_bundle", lambda requests, out: out / "prompts_probe.json")
    calls: list[dict] = []

    def collect(model, rows, calibration, work, out):
        calls.append({"moments_for": model, "rows": rows})
        return work / "moments.safetensors", {"reused": False, "sha256": SHA, "bytes": 7, "rows": 172}

    def run_step(step, plan, record, *, sources, after_pack, publish, **kwargs):
        calls.append({"step": step, "plan": plan, "sources": dict(sources), "gate": after_pack})
        record["pack"] = {"serialized_checkpoint_bytes": 123, "numerical_decoder_bpw": 3.9}
        record["reference"] = {
            "model_safetensors_sha256": "c" * 64, "reference_decoder_linear_sha256": "d" * 64,
            "affine_params": {"sha256": "e" * 64, "bytes": 99},
        }  # fmt: skip
        record["gate"] = {"weights_gib": 6.5, "decoder_kernels": {"gate_up_proj": HUMMING}}
        publish()
        return verdicts[step["target"]]

    monkeypatch.setattr(wave, "collect_moments", collect)
    monkeypatch.setattr(bench, "_run_step", run_step)
    return calls


def test_job_collects_moments_once_and_runs_each_target_through_the_parity_gate(tmp_path, monkeypatch):
    calls = _served_job(tmp_path, monkeypatch, {H3_INT8: "COMPLETED", H3_INT4: "COMPLETED"})
    args = _job_args(tmp_path, monkeypatch, [H3_INT8, H3_INT4], stage="eval")
    assert wave.run_job(args) == 0
    moments, first, second = calls
    assert moments["moments_for"] == tmp_path / "work" / "source"
    assert moments["rows"] == tmp_path / "io" / "calibration_rows.jsonl"
    assert [call["step"]["target"] for call in (first, second)] == [H3_INT8, H3_INT4]
    assert first["sources"] == {bench.CONV_W4_MASTER: tmp_path / "work" / "source"}
    assert first["plan"]["moments"] == str(tmp_path / "work" / "moments.safetensors")
    step = first["step"]
    assert step["probe"] is True and step["evals"] == ("seed0",) and step["bench"] == "plain"
    assert step["packed"] is None and callable(first["gate"])
    assert step["parity_refs"] == (("parity_against_stock_bf16", str(tmp_path / "io" / "stock_bf16_parity.json")),)
    report = json.loads((tmp_path / "published" / "report.json").read_text(encoding="utf-8"))
    assert report["passed"] is True and report["master"]["verified"] is True
    assert report["master"]["trained_snap_sha256"] == "f" * 64 and report["moments"]["sha256"] == SHA
    assert report["evidence"][H3_INT8] == {
        "serialized_checkpoint_bytes": 123, "model_safetensors_sha256": "c" * 64,
        "reference_decoder_linear_sha256": "d" * 64, "numerical_decoder_bpw": 3.9, "physical_decoder_bpw": None,
        "moments_sha256": SHA, "affine_params_sha256": "e" * 64, "affine_params_bytes": 99,
        "resident_weights_gib": 6.5, "decoder_kernels": {"gate_up_proj": HUMMING},
    }  # fmt: skip


def test_smoke_job_neither_evaluates_nor_benchmarks_and_fails_on_a_failed_target(tmp_path, monkeypatch):
    calls = _served_job(tmp_path, monkeypatch, {H3_INT8: "FAILED_AT_REFERENCE"})
    assert wave.run_job(_job_args(tmp_path, monkeypatch, [], stage="smoke")) == 1
    step = calls[1]["step"]
    assert step["target"] == H3_INT8 and step["evals"] == () and step["bench"] is None and step["probe"] is True
    report = json.loads((tmp_path / "published" / "report.json").read_text(encoding="utf-8"))
    assert report["passed"] is False and report["steps"][0]["verdict"] == "FAILED_AT_REFERENCE"


def test_a_decoder_without_an_affine_grid_collects_no_moments(tmp_path, monkeypatch):
    calls = _served_job(tmp_path, monkeypatch, {W4: "COMPLETED"})
    assert wave.run_job(_job_args(tmp_path, monkeypatch, [W4], stage="eval")) == 0
    assert [sorted(call) for call in calls] == [["gate", "plan", "sources", "step"]]
    assert calls[0]["plan"]["moments"] is None
    report = json.loads((tmp_path / "published" / "report.json").read_text(encoding="utf-8"))
    assert "moments" not in report


def _reference_gate(tmp_path: Path, monkeypatch, body: dict, returncode: int = 0, remaining: float = 900.0, **over):
    commands: list[list[str]] = []

    def child(command, log, timeout):
        commands.append(list(command))
        out = Path(command[command.index("--out") + 1])
        out.write_text(json.dumps(body), encoding="utf-8")
        if body.get("affine_params"):
            Path(command[command.index("--affine-params-out") + 1]).write_bytes(over.get("params", b"params"))
        return {"returncode": returncode, "seconds": 1.0, "tail": []}

    monkeypatch.setattr(c3, "_child", child)
    record: dict = {}
    for directory in ("work", "out"):
        (tmp_path / directory).mkdir(exist_ok=True)
    verdict = wave.check_reference(
        tmp_path / "packed", name=over.get("name", H3_INT8), source=tmp_path / "source",
        moments=tmp_path / "m.safetensors", trained_snap_sha256="f" * 64, calibration=tmp_path / "calibration",
        work=tmp_path / "work", out=tmp_path / "out", record=record, remaining=lambda: remaining,
        publish=lambda: None,
    )  # fmt: skip
    return verdict, record, commands


def test_parity_gate_passes_only_an_exact_reference_and_publishes_its_affine_parameters(tmp_path, monkeypatch):
    body = {"passed": True, "affine_params": {"sha256": hashlib.sha256(b"params").hexdigest(), "bytes": 6}}
    verdict, record, commands = _reference_gate(tmp_path, monkeypatch, body)
    assert verdict is None
    command = commands[0]
    assert command[command.index("--config") + 1] == H3_INT8 and "verify-reference" in command
    assert command[command.index("--trained-snap-sha256") + 1] == "f" * 64
    assert command[command.index("--moments") + 1] == str(tmp_path / "m.safetensors")
    published = tmp_path / "calibration" / "affine_params_conv_w4_h3_affine.safetensors"
    assert published.read_bytes() == b"params"
    assert record["reference"]["affine_params_published"]["already_published"] is False
    assert not (tmp_path / "work" / published.name).exists()
    # The INT4-PLE target of the same decoder must be on the same affine grid as the published one.
    verdict, record, _ = _reference_gate(tmp_path, monkeypatch, body, name=H3_INT4)
    assert verdict is None and record["reference"]["affine_params_published"]["already_published"] is True
    verdict, _, _ = _reference_gate(tmp_path, monkeypatch, body, name=H3_INT4, params=b"drifted")
    assert verdict == "AFFINE_PARAMS_DIFFER_FROM_PUBLISHED"


def test_parity_gate_fails_a_pack_that_is_not_its_reference_and_skips_without_budget(tmp_path, monkeypatch):
    verdict, record, _ = _reference_gate(tmp_path, monkeypatch, {"passed": False, "layers_exact": {"codes": 257}}, 1)
    assert verdict == "FAILED_AT_REFERENCE" and record["reference"]["layers_exact"] == {"codes": 257}
    assert not (tmp_path / "calibration").exists()
    verdict, _, _ = _reference_gate(tmp_path, monkeypatch, {"passed": True}, 1)
    assert verdict == "FAILED_AT_REFERENCE"
    verdict, record, commands = _reference_gate(tmp_path, monkeypatch, {"passed": True}, remaining=100.0)
    assert verdict == "SKIPPED_BUDGET" and commands == [] and record == {}
    verdict, _, commands = _reference_gate(tmp_path, monkeypatch, {"passed": True}, name=W4)
    assert verdict is None and "--moments" not in commands[0]


def test_step_runs_the_parity_gate_between_the_pack_and_the_first_server(tmp_path, monkeypatch):
    order: list[str] = []

    def child(command, log, timeout):
        order.append(next(word for word in ("pack", "serve-probe") if word in command))
        return {"returncode": 0, "seconds": 1.0, "tail": []}

    monkeypatch.setattr(c3, "_child", child)

    def gate(model_dir: Path) -> str:
        order.append(f"gate:{model_dir.name}")
        return "FAILED_AT_REFERENCE"

    step = {"target": H3_INT8, "probe": True, "evals": (), "bench": None, "parity_refs": ()}
    verdict = bench._run_step(
        step, {"moments": "m"}, {}, work=tmp_path, out=tmp_path, sources={bench.CONV_W4_MASTER: tmp_path},
        prompts_file=tmp_path / "p.json", remaining=lambda: 900.0, publish=lambda: None, after_pack=gate,
    )  # fmt: skip
    assert verdict == "FAILED_AT_REFERENCE" and order == ["pack", f"gate:{H3_INT8}"]


def test_calibration_rows_are_never_the_frozen_evaluation_prompts():
    assert "retention_seed" not in str(wave.CALIBRATION_ROWS) and "reference" not in wave.CALIBRATION_ROWS.parts
    assert wave.CALIBRATION_ROWS.parts[-3:] == ("act_calibration", "rows", "calibration_rows.jsonl")
    assert re.fullmatch(r"conv_w4_23/wave_c/calibration", wave.CALIBRATION_REMOTE)


def test_a_confirmation_run_evaluates_the_other_frozen_seeds_under_its_own_cap(tmp_path, monkeypatch):
    plain = wave.job_bundle("eval", (W4,), bench_trials=False)
    confirm = wave.job_bundle("eval", (W4,), bench_trials=False, eval_seeds=(1, 2), run_tag="confirm_w4")
    assert "--eval-seed" not in plain.shell and plain.cap_dollars == wave.HF_CAP_DOLLARS
    assert confirm.shell.endswith(" --eval-seed 1 --eval-seed 2")
    assert confirm.cap_dollars == wave.CONFIRMATION_CAP_DOLLARS == 4.50
    assert confirm.timeout_minutes - plain.timeout_minutes == wave.PART_MINUTES["eval"]
    assert confirm.remote.endswith("/eval_confirm_w4")
    for bad in ((), (1, 1), (3,)):
        with pytest.raises(ValueError, match="each request seed once"):
            wave.job_bundle("eval", (W4,), eval_seeds=bad)
    files = {f"requests_seed{seed}.jsonl": tmp_path / f"r{seed}.jsonl" for seed in (0, 1, 2)}
    asked = []
    monkeypatch.setattr(wave.control, "deploy_uploads", lambda: {"requests_seed0.jsonl": files["requests_seed0.jsonl"]})
    monkeypatch.setattr(wave.bench, "frozen_inputs", lambda labels: asked.append(list(labels)) or files)
    uploads = wave.job_uploads(collect=False, eval_seeds=(1, 2))
    assert asked == [["seed1", "seed2"]]
    assert {name: uploads[name] for name in files} == files


def test_pack_stage_uploads_require_zero_logs_22f_or_stock_bf16_files(tmp_path, monkeypatch):
    def forbidden(*_a, **_kw):
        raise AssertionError("pack stage must not access logs/22f or stock_bf16 parity files")

    monkeypatch.setattr(wave.control, "deploy_uploads", forbidden)
    monkeypatch.setattr(wave.bench, "frozen_inputs", forbidden)
    assert wave.job_uploads(collect=False, stage="pack") == {}

    cal = tmp_path / "calibration_rows.jsonl"
    cal.write_text('{"id":"x","input_ids":[1,2],"spans":[[0,1]]}\n', encoding="utf-8")
    monkeypatch.setattr(wave.pregate, "EXPECTED_CALIB_ROWS_SHA256", wave.c1.file_sha256(cal))
    uploads = wave.job_uploads(collect=True, calibration_rows=cal, stage="pack")
    assert uploads == {"calibration_rows.jsonl": cal}

    b_stage2 = wave.job_bundle("pack", (H3_INT8,))
    assert b_stage2.remote == "conv_w4_23/wave_c/pack__h3_affine_ple_int8"
    b_stage4 = wave.job_bundle(
        "pack",
        ("h3_qat_ple_int4",),
        persist_dir="/outputs/h3_qat_23/export",
        affine_params_sha256="a" * 64,
        step0_sha256="b" * 64,
    )
    assert b_stage4.remote == "h3_qat_23/deploy/pack__h3_qat_ple_int4"
    assert "--persist-dir /outputs/h3_qat_23/export" in b_stage4.shell
    assert b_stage4.staged_bytes >= wave.PERSIST_EXPORT_BYTES
