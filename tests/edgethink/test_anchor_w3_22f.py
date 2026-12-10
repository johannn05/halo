"""The uniform-W3 anchor of #22F: packing a snapped affine export, verifying the packed file, serving it prepacked."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import combined_deploy_21c3 as c3  # noqa: E402
import deploy_bench_22f as bench  # noqa: E402
import humming_int3_probe_21c1 as c1  # noqa: E402
import modal_pack_22f as runner  # noqa: E402
import ple_probe_21c2 as ple  # noqa: E402
from quantization import affine_ste  # noqa: E402
from quantization.fixed_clip import bf16_bytes_sha256  # noqa: E402
from quantization.ste import SCALE_CLAMP_MIN, snap_weight  # noqa: E402

pytestmark = pytest.mark.cpu

B1_SPEC = bench.load_b1_spec()
TARGET = "arm_b_affine_w3_ple_int8"
DECODER = "arm_b_affine_w3"
TINY_PATHS = ("model.language_model.layers.0.mlp.gate_proj", "model.language_model.layers.0.mlp.down_proj")
TINY_SHAPE = (64, 128)


def _fallback_unpack(words: torch.Tensor, bits: int, shape: torch.Size) -> torch.Tensor:
    per_word = 32 // bits
    unsigned = words.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(per_word, dtype=torch.int64) * bits
    codes = ((unsigned.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).flatten(1)[:, : shape[1]]
    return (codes - (1 << (bits - 1))).to(torch.int8)


def _affine_export(seed: int) -> tuple[torch.Tensor, bench.LayerGrid]:
    torch.manual_seed(seed)
    master = (torch.randn(*TINY_SHAPE) * 0.05 + 0.01).to(torch.bfloat16)
    grid = bench.snap_layer(DECODER, TINY_PATHS[0], master, B1_SPEC, None)
    return grid.snapped, grid


def _tiny_modules() -> list[dict[str, object]]:
    return [{"path": path, "quantized": True, "weight_shape": list(TINY_SHAPE)} for path in TINY_PATHS]


def _write_tiny_packed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, torch.Tensor]]:
    """A two-linear packed checkpoint of the affine decoder, with ``bench`` pointed at it."""
    tensors: dict[str, torch.Tensor] = {}
    digests: dict[str, bytes] = {}
    scales, zero_points = {}, {}
    for index, path in enumerate(TINY_PATHS):
        export, grid = _affine_export(20 + index)
        packed, exact, _ = bench.pack_layer(grid, 3, 32, ple._pack_int32_fallback, _fallback_unpack)
        assert exact
        tensors.update({f"{path}.{suffix}": tensor for suffix, tensor in packed.items()})
        digests[f"{path}.weight"] = bf16_bytes_sha256(export)
        scales[path], zero_points[path] = grid.scales.to(torch.bfloat16), grid.zero_points
    decoder_sha = c1.named_digest_sha256(digests)
    model = tmp_path / "packed"
    model.mkdir()
    save_file(tensors, str(model / "model.safetensors"))
    groups = {"group_0": {"targets": ["Linear"], "weights": {"num_bits": 3}}}
    config = {"quantization_config": {"config_groups": groups}}
    (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
    params = tmp_path / "affine_params.safetensors"
    saved = affine_ste.save_affine_params(
        params, scales, zero_points, metadata={"reference_snapped_decoder_linear_sha256": decoder_sha}
    )
    monkeypatch.setattr(bench, "load_modules", _tiny_modules)
    monkeypatch.setattr(bench, "ARM_B_AFFINE_PARAMS_SHA256", saved["sha256"])
    monkeypatch.setitem(
        bench.DECODERS, DECODER, dataclasses.replace(bench.DECODERS[DECODER], expected_sha256=decoder_sha)
    )
    return model, tensors


def test_fixed_affine_snap_reads_an_export_back_to_its_codes_and_refuses_one_off_the_grid():
    export, grid = _affine_export(3)
    fixed = (grid.scales.to(torch.bfloat16), grid.zero_points)
    read = bench.snap_layer(DECODER, TINY_PATHS[0], export, B1_SPEC, None, fixed)
    assert torch.equal(read.codes, grid.codes) and torch.equal(read.zero_points, grid.zero_points)
    assert torch.equal(read.snapped.view(torch.int16), export.view(torch.int16)) and read.bits == 3

    tensors, exact, max_diff = bench.pack_layer(read, 3, 32, ple._pack_int32_fallback, _fallback_unpack)
    assert exact and max_diff == 0.0
    rebuilt, zero_points = bench.unpack_layer(tensors, 3, 32)
    assert torch.equal(rebuilt.view(torch.int16), export.view(torch.int16))
    assert torch.equal(zero_points, grid.zero_points.to(torch.int8))

    drifted = export.clone()
    drifted[0, 0] = drifted[0, 0] + grid.scales[0, 0].to(torch.bfloat16) * 0.25
    with pytest.raises(ValueError, match="does not lie on its calibrated affine grid"):
        bench.snap_layer(DECODER, TINY_PATHS[0], drifted, B1_SPEC, None, fixed)


@pytest.mark.parametrize("word", [3, 4])
def test_unpack_layer_inverts_pack_layer_on_symmetric_words(word: int):
    torch.manual_seed(5)
    snap = snap_weight(torch.randn(32, 128).to(torch.bfloat16), 3, 64, SCALE_CLAMP_MIN)
    grid = bench.LayerGrid(snap.codes, snap.scales.to(torch.bfloat16), None, snap.snapped_weight, 3)
    tensors, exact, _ = bench.pack_layer(grid, word, 64, ple._pack_int32_fallback, _fallback_unpack)
    rebuilt, zero_points = bench.unpack_layer(tensors, word, 64, _fallback_unpack)
    assert exact and zero_points is None
    assert torch.equal(rebuilt.view(torch.int16), snap.snapped_weight.view(torch.int16))


def test_pack_inputs_pin_the_export_and_refuse_mixed_sources(tmp_path: Path):
    affine, symmetric = bench.DECODERS[DECODER], bench.DECODERS["arm_b_marlin"]
    with pytest.raises(ValueError, match="without --moments"):
        bench._verify_pack_inputs(affine, tmp_path, tmp_path / "moments", tmp_path / "params")
    with pytest.raises(ValueError, match="affine decoder"):
        bench._verify_pack_inputs(symmetric, tmp_path, None, tmp_path / "params")
    (tmp_path / "model.safetensors").write_bytes(b"not the export")
    with pytest.raises(Exception, match="Arm B-350 affine W3 snapped export"):
        bench._verify_pack_inputs(affine, tmp_path, None, tmp_path / "params")
    assert bench.ARM_B_AFFINE_EXPORT_FILE_SHA256.startswith("75506cea")
    assert bench.ARM_B_AFFINE_PARAMS_SHA256.startswith("fa79702f") and affine.expected_sha256.startswith("785d7c7e")


def test_fixed_affine_params_must_be_the_pinned_file_calibrated_with_the_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pinned = bench.ARM_B_AFFINE_PARAMS_SHA256
    _write_tiny_packed(tmp_path, monkeypatch)
    params, decoder = tmp_path / "affine_params.safetensors", bench.DECODERS[DECODER]
    fixed, binding = bench.load_fixed_affine(params, decoder, bench.load_modules())
    assert sorted(fixed) == sorted(TINY_PATHS) and binding["layers"] == 2
    assert fixed[TINY_PATHS[0]][0].shape == (64, 4) and fixed[TINY_PATHS[0]][1].dtype == torch.int8
    with pytest.raises(ValueError, match="calibrated with another snap"):
        bench.load_fixed_affine(params, dataclasses.replace(decoder, expected_sha256="0" * 64), bench.load_modules())
    monkeypatch.setattr(bench, "ARM_B_AFFINE_PARAMS_SHA256", pinned)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bench.load_fixed_affine(params, decoder, bench.load_modules())


def test_verify_packed_rebuilds_the_decoder_digest_and_fails_on_one_changed_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model, tensors = _write_tiny_packed(tmp_path, monkeypatch)
    args = argparse.Namespace(
        config=TARGET, model=model, affine_params=tmp_path / "affine_params.safetensors", anchor=None,
        expected_decoder_sha256=None, out=tmp_path / "verify.json",
    )  # fmt: skip
    assert bench.verify_packed(args) == 0
    report = json.loads(args.out.read_text(encoding="utf-8"))
    assert report["passed"] and report["decoder_codes_exact"] and report["decoder_layers"] == 2
    assert report["layers_on_calibrated_scales_and_zero_points"] == 2
    assert report["model_safetensors_sha256"] == c1.file_sha256(model / "model.safetensors")
    assert bench.verify_packed(argparse.Namespace(**{**vars(args), "affine_params": None})) == 0
    assert json.loads(args.out.read_text(encoding="utf-8"))["layers_on_calibrated_scales_and_zero_points"] is None

    key = f"{TINY_PATHS[1]}.weight_packed"
    changed = {**tensors, key: tensors[key].clone()}
    changed[key][0, 0] ^= 1
    save_file(changed, str(model / "model.safetensors"))
    with pytest.raises(RuntimeError, match="decoder digest"):
        bench.verify_packed(args)
    assert json.loads(args.out.read_text(encoding="utf-8"))["passed"] is False

    key = f"{TINY_PATHS[0]}.weight_zero_point"
    shifted = {**tensors, key: tensors[key] ^ 1}
    save_file(shifted, str(model / "model.safetensors"))
    with pytest.raises(RuntimeError, match="of 2 layers on the calibrated"):
        bench.verify_packed(args)


def test_the_anchor_job_serves_the_staged_packed_checkpoint_under_its_digest():
    spec = bench.JOBS["pregate"]
    assert [step.target for step in spec.steps] == [TARGET]
    step = spec.steps[0]
    assert step.probe and step.evals == ("seed0",) and step.bench == "plain" and step.bench_concurrency == (1, 32)
    assert step.packed == bench.ARM_B_AFFINE_PACKED_BUCKET == "tmp_22f/arm_b_affine_w3_ple_int8_packed"
    assert spec.staged == (bench.ARM_B_AFFINE_PACKED_BUCKET,)
    assert bench.cost_ceiling(spec.timeout_minutes) <= 1.60
    with pytest.raises(ValueError, match="--packed-sha256"):
        bench.build_plan("pregate", spec.steps, [], "34m")
    with pytest.raises(ValueError, match="--packed-sha256"):
        bench.build_plan("pregate", spec.steps, [], "34m", "ABC")
    plan = bench.build_plan("pregate", spec.steps, [], "34m", "ab" * 32)
    assert plan["packed_sha256"] == "ab" * 32
    assert plan["steps"][0]["packed"] == "/outputs/tmp_22f/arm_b_affine_w3_ple_int8_packed"
    hybrid = bench.build_plan("hybrid", bench.job_steps("hybrid"), [], "40m")
    assert hybrid["packed_sha256"] is None and all(step["packed"] is None for step in hybrid["steps"])


def test_fetch_packed_passes_only_on_the_expected_file_digest_and_a_passing_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    staged, out = tmp_path / "staged", tmp_path / "out"
    staged.mkdir()
    out.mkdir()
    (staged / "model.safetensors").write_bytes(b"packed bytes")
    digest = c1.file_sha256(staged / "model.safetensors")
    step = {"target": TARGET, "packed": str(staged)}
    verdicts = iter([True, True, False])

    def child(command: list[str], log: Path, timeout: int) -> dict[str, object]:
        assert command[command.index("--config") + 1] == TARGET and "verify-packed" in command
        assert timeout == bench.FETCH_PACKED_TIMEOUT_SECONDS
        passed = next(verdicts)
        Path(command[command.index("--out") + 1]).write_text(json.dumps({"passed": passed}), encoding="utf-8")
        return {"returncode": 0 if passed else 1}

    monkeypatch.setattr(c3, "_child", child)
    good = bench._fetch_packed(step, {"packed_sha256": digest}, tmp_path / "work_a", out)
    assert good["passed"] and good["model_safetensors_sha256"] == digest
    assert (tmp_path / "work_a" / "model.safetensors").read_bytes() == b"packed bytes"
    assert not bench._fetch_packed(step, {"packed_sha256": "0" * 64}, tmp_path / "work_b", out)["passed"]
    assert not bench._fetch_packed(step, {"packed_sha256": digest}, tmp_path / "work_c", out)["passed"]


def test_modal_pack_command_refuses_an_existing_directory_and_stays_inside_its_budget():
    command = runner.pack_shell_command()
    assert command.startswith(f"set -euo pipefail; test ! -e {runner.PACKED_DIR}; ")
    assert (
        f"pack --config {TARGET} --source {runner.EXPORT_DIR} --affine-params {runner.AFFINE_PARAMS} "
        f"--out-dir {runner.WORK_DIR} "
    ) in command
    verify = f"verify-packed --config {TARGET} --model {runner.WORK_DIR} --affine-params {runner.AFFINE_PARAMS}"
    assert verify in command
    copy = command.index(f"cp {runner.WORK_DIR}/* {runner.PACKED_DIR}/")
    assert command.index(" pack ") < command.index(" verify-packed ") < copy < command.index("sha256sum -c")
    assert command.count(f"test ! -e {runner.PACKED_DIR}") == 2
    assert "--moments" not in command and " rm " not in command and "pip install" not in command
    assert runner.EXPORT_DIR == "/mnt/halo/checkpoints/pregate_21b2_arm_b_350_5c_nosmooth"
    assert runner.AFFINE_PARAMS.endswith("affine_params_arm_b_350_own_moments_5c_nosmooth.safetensors")
    assert runner.PACKED_DIR.startswith("/mnt/halo/checkpoints/") and runner.PACKED_DIR != runner.EXPORT_DIR
    assert runner.worst_case_dollars() <= runner.PACK_CAP_DOLLARS == 0.45
    assert runner.require_budget(0.0)["worst_case_gross_usd"] <= runner.WORKSTREAM_CAP_DOLLARS == 0.85
    with pytest.raises(SystemExit, match="budget gate"):
        runner.require_budget(0.30)
    with pytest.raises(SystemExit, match="gross-spend-usd"):
        runner.require_budget(-1.0)

    lines = ["noise", f"{runner.REPORT_MARKER}pack_report.json " + json.dumps({"a": 1}), "tail"]
    assert runner.marked_reports(lines) == {"pack_report.json": {"a": 1}}
    assert runner.marked_reports(["nothing"]) == {}
