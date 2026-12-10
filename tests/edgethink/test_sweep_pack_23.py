"""Packing and serving the fixed-affine SFT sweep: the anchor's grid and PLE with a checkpoint's own codes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import combined_deploy_21c3 as c3  # noqa: E402
import deploy_bench_22f as bench  # noqa: E402
import humming_int3_probe_21c1 as c1  # noqa: E402
import modal_pack_22f as runner  # noqa: E402
import packed_probe  # noqa: E402
import ple_probe_21c2 as ple  # noqa: E402
from quantization import affine_ste  # noqa: E402
from quantization.fixed_clip import bf16_bytes_sha256  # noqa: E402

pytestmark = pytest.mark.cpu

B1_SPEC = bench.load_b1_spec()
TARGET = bench.sweep_target("cpdi", 125)
DECODER = "arm_b_affine_w3"
PATHS = ("model.language_model.layers.0.mlp.gate_proj", "model.language_model.layers.0.mlp.down_proj")
SHAPE = (64, 128)
OTHER_KEY = "model.vision_tower.patch.weight"
QUANTIZATION = {"config_groups": {"group_0": {"targets": ["Linear"], "weights": {"num_bits": 3}}}, "ignore": []}


def _fallback_unpack(words: torch.Tensor, bits: int, shape: torch.Size) -> torch.Tensor:
    per_word = 32 // bits
    unsigned = words.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(per_word, dtype=torch.int64) * bits
    codes = ((unsigned.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).flatten(1)[:, : shape[1]]
    return (codes - (1 << (bits - 1))).to(torch.int8)


def _tiny_modules() -> list[dict[str, object]]:
    return [{"path": path, "quantized": True, "weight_shape": list(SHAPE)} for path in PATHS]


class Tiny:
    """A two-linear anchor pack, stock snapshot and trained checkpoint on disk, with ``bench`` pointed at them."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.anchor, self.stock, self.checkpoint = root / "anchor", root / "stock", root / "checkpoint-125"
        for directory in (self.anchor, self.stock, self.checkpoint):
            directory.mkdir()
        torch.manual_seed(7)
        self.other = {
            ple.EMBED_TOKENS_KEY: torch.randn(8, 16).to(torch.bfloat16),
            OTHER_KEY: torch.randn(4, 4).to(torch.bfloat16),
        }
        self.ple_weight = (torch.randn(8, 256) * 0.1).to(torch.bfloat16)
        save_file({ple.PLE_WEIGHT_KEY: self.ple_weight, **self.other}, str(self.stock / "model.safetensors"))
        ple_packed, _ = c3._quantize_ple_from_safetensors(
            self.stock, "int8", ple._pack_int32_fallback, torch.device("cpu")
        )
        self.anchor_tensors = {**self.other, **{key: tensor.cpu() for key, tensor in ple_packed.items()}}
        self.master: dict[str, torch.Tensor] = {}
        self.buffers: dict[str, torch.Tensor] = {}
        self.flips = 0
        digests: dict[str, bytes] = {}
        for index, path in enumerate(PATHS):
            torch.manual_seed(40 + index)
            start = (torch.randn(*SHAPE) * 0.05 + 0.01).to(torch.bfloat16)
            grid = bench.snap_layer(DECODER, path, start, B1_SPEC, None)
            scales, zero_points = grid.scales.to(torch.bfloat16), grid.zero_points.to(affine_ste.AFFINE_ZP_DTYPE)
            packed, exact, _ = bench.pack_layer(grid, 3, 32, ple._pack_int32_fallback, _fallback_unpack)
            assert exact
            self.anchor_tensors.update({f"{path}.{suffix}": tensor for suffix, tensor in packed.items()})
            # A trained master: the anchor's snap with a third of its weights moved one bin up.
            moved = torch.rand(*SHAPE) < 0.3
            trained = (grid.snapped.float() + moved * scales.float().repeat_interleave(32, dim=1)).to(torch.bfloat16)
            snap = affine_ste.snap_affine_weight(trained, scales, zero_points, 32)
            self.flips += int((snap.codes != grid.codes).sum())
            digests[f"{path}.weight"] = bf16_bytes_sha256(snap.snapped_weight)
            self.master[f"{path}.weight"] = trained
            self.buffers[path + affine_ste.AFFINE_SCALES_SUFFIX] = scales
            self.buffers[path + affine_ste.AFFINE_ZP_SUFFIX] = zero_points
        self.digest = c1.named_digest_sha256(digests)
        save_file(self.anchor_tensors, str(self.anchor / "model.safetensors"))
        for name in bench.PACKED_AUX_FILES:
            (self.anchor / name).write_text(f"anchor {name}", encoding="utf-8")
        (self.anchor / "config.json").write_text(json.dumps({"quantization_config": QUANTIZATION}), encoding="utf-8")
        self.write_checkpoint()
        monkeypatch.setattr(bench, "load_modules", _tiny_modules)
        monkeypatch.setattr(bench, "build_quantization_config", lambda *args, **kwargs: QUANTIZATION)
        monkeypatch.setattr(packed_probe, "_packer", lambda: (ple._pack_int32_fallback, _fallback_unpack, "test"))
        monkeypatch.setattr(bench, "ARM_B_AFFINE_PACKED_SHA256", c1.file_sha256(self.anchor / "model.safetensors"))
        self.out_dir, self.out = root / "packed", root / "pack_report.json"

    def write_checkpoint(self, **changed: torch.Tensor) -> None:
        tensors = {**self.other, ple.PLE_WEIGHT_KEY: self.ple_weight, **self.master, **self.buffers, **changed}
        save_file(tensors, str(self.checkpoint / "model.safetensors"))

    def args(self, **changed: object) -> argparse.Namespace:
        values = {
            "config": TARGET, "checkpoint": self.checkpoint, "anchor": self.anchor, "stock": self.stock,
            "expected_decoder_sha256": self.digest, "out_dir": self.out_dir, "out": self.out,
        }  # fmt: skip
        return argparse.Namespace(**{**values, **changed})


def test_sweep_pack_writes_the_anchor_with_the_checkpoints_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tiny = Tiny(tmp_path, monkeypatch)
    assert tiny.flips > 0
    assert bench.pack_sweep_checkpoint(tiny.args()) == 0
    report = json.loads(tiny.out.read_text(encoding="utf-8"))
    assert report["served_decoder_linear_sha256"] == tiny.digest and (report["arm"], report["step"]) == ("cpdi", 125)
    checks = report["checks"]
    assert checks["dequantizes_exact"] == checks["checkpoint_buffers_are_anchors"] == 2
    assert checks["packed_scales_and_zero_points_are_anchors"] == 2
    assert checks["codes_changed_from_anchor"] == tiny.flips and checks["layers_with_changed_codes"] == 2
    assert report["non_decoder"]["compared_with_checkpoint"] == 2 and report["non_decoder"]["differing"] == 0
    assert report["model_safetensors_sha256"] == c1.file_sha256(tiny.out_dir / "model.safetensors")

    with safe_open(str(tiny.out_dir / "model.safetensors"), framework="pt") as handle:
        packed = {key: handle.get_tensor(key) for key in handle.keys()}
    assert sorted(packed) == sorted(tiny.anchor_tensors)
    for key, tensor in tiny.anchor_tensors.items():
        same = bench._same_tensor(packed[key], tensor)
        assert same != key.endswith(".weight_packed") or key.startswith(ple.PLE_MODULE_PATH), key
    for path in PATHS:
        tensors = {suffix: packed[f"{path}.{suffix}"] for suffix in bench.PACKED_SUFFIXES}
        rebuilt, _ = bench.unpack_layer(tensors, 3, 32)
        scales = tiny.buffers[path + affine_ste.AFFINE_SCALES_SUFFIX]
        zero_points = tiny.buffers[path + affine_ste.AFFINE_ZP_SUFFIX]
        snapped = affine_ste.snap_affine_weight(tiny.master[f"{path}.weight"], scales, zero_points, 32).snapped_weight
        assert torch.equal(rebuilt.view(torch.int16), snapped.view(torch.int16))
    assert sorted(file.name for file in tiny.out_dir.iterdir()) == sorted(runner.STAGED_FILES)
    assert (tiny.out_dir / "config.json").read_bytes() == (tiny.anchor / "config.json").read_bytes()

    verify = argparse.Namespace(
        config=TARGET, model=tiny.out_dir, affine_params=None, anchor=tiny.anchor,
        expected_decoder_sha256=tiny.digest, out=tmp_path / "verify.json",
    )  # fmt: skip
    assert bench.verify_packed(verify) == 0
    verified = json.loads(verify.out.read_text(encoding="utf-8"))
    assert verified["passed"] and verified["layers_on_anchor_scales_and_zero_points"] == 2
    assert verified["expected_decoder_linear_sha256"] == tiny.digest
    with pytest.raises(RuntimeError, match="decoder digest"):
        bench.verify_packed(argparse.Namespace(**{**vars(verify), "expected_decoder_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="--expected-decoder-sha256 from its arm record"):
        bench.verify_packed(argparse.Namespace(**{**vars(verify), "expected_decoder_sha256": None}))
    key = f"{PATHS[0]}.weight_scale"
    drifted = {**packed, key: (packed[key].view(torch.int16) + 1).view(torch.bfloat16)}
    save_file(drifted, str(tiny.out_dir / "model.safetensors"))
    with pytest.raises(RuntimeError, match="1 on the anchor's"):
        bench.verify_packed(verify)


def test_sweep_pack_fails_loud_and_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tiny = Tiny(tmp_path, monkeypatch)

    def refused(match: str, error: type[Exception] = RuntimeError, **changed: object) -> None:
        with pytest.raises(error, match=match):
            bench.pack_sweep_checkpoint(tiny.args(**changed))
        assert not tiny.out_dir.exists() and not tiny.out.exists()

    refused("its arm record says", expected_decoder_sha256="0" * 64)
    refused("deployed decoder digest", ValueError, expected_decoder_sha256="abc")
    refused("not a sweep target", ValueError, config="arm_b_affine_w3_ple_int8")

    # One zero point moved in the checkpoint: its codes still deploy what its record says, on another grid.
    path = PATHS[1]
    zero_key = path + affine_ste.AFFINE_ZP_SUFFIX
    moved = tiny.buffers[zero_key].clone()
    moved[0, 0] = (moved[0, 0] + 1) % 8
    scales = tiny.buffers[path + affine_ste.AFFINE_SCALES_SUFFIX]
    digests = {}
    for name in PATHS:
        zero = moved if name == path else tiny.buffers[name + affine_ste.AFFINE_ZP_SUFFIX]
        own = tiny.buffers[name + affine_ste.AFFINE_SCALES_SUFFIX]
        snap = affine_ste.snap_affine_weight(tiny.master[f"{name}.weight"], own, zero, 32)
        digests[f"{name}.weight"] = bf16_bytes_sha256(snap.snapped_weight)
    tiny.write_checkpoint(**{zero_key: moved})
    refused(
        "checkpoint_buffers_are_anchors holds for 1 of 2", expected_decoder_sha256=c1.named_digest_sha256(digests)
    )
    bumped = (scales.view(torch.int16) + 1).view(torch.bfloat16)
    tiny.write_checkpoint(**{path + affine_ste.AFFINE_SCALES_SUFFIX: bumped})
    with pytest.raises(RuntimeError, match="its arm record says|checkpoint_buffers_are_anchors"):
        bench.pack_sweep_checkpoint(tiny.args())
    assert not tiny.out_dir.exists()

    tiny.write_checkpoint(**{OTHER_KEY: tiny.other[OTHER_KEY] + 1})
    refused("1 of 2 tensors outside the decoder differ")
    tiny.write_checkpoint(**{ple.PLE_WEIGHT_KEY: tiny.ple_weight * 2})
    refused("checkpoint's PLE is not the stock snapshot's")
    tiny.write_checkpoint()

    monkeypatch.setattr(bench, "build_quantization_config", lambda *args, **kwargs: {"config_groups": {}})
    refused("quantization_config is not this target's")
    monkeypatch.setattr(bench, "build_quantization_config", lambda *args, **kwargs: QUANTIZATION)

    ple_key = f"{ple.PLE_MODULE_PATH}.weight_packed"
    other_ple = {**tiny.anchor_tensors, ple_key: tiny.anchor_tensors[ple_key] ^ 1}
    save_file(other_ple, str(tiny.anchor / "model.safetensors"))
    refused("uniform-W3 anchor's packed checkpoint", ValueError)
    monkeypatch.setattr(bench, "ARM_B_AFFINE_PACKED_SHA256", c1.file_sha256(tiny.anchor / "model.safetensors"))
    refused("anchor's PLE is not the int8 PLE of the stock snapshot")

    save_file(tiny.anchor_tensors, str(tiny.anchor / "model.safetensors"))
    monkeypatch.setattr(bench, "ARM_B_AFFINE_PACKED_SHA256", c1.file_sha256(tiny.anchor / "model.safetensors"))
    tiny.out_dir.mkdir()
    with pytest.raises(FileExistsError, match="packed into a new directory"):
        bench.pack_sweep_checkpoint(tiny.args())
    assert list(tiny.out_dir.iterdir()) == []


def test_sweep_targets_are_the_anchors_served_target_under_six_names():
    assert sorted(bench.SWEEP_TARGETS.values()) == sorted(
        (arm, step) for arm in ("orig", "centered", "cpdi") for step in (125, 350)
    )
    anchor = bench.TARGETS["arm_b_affine_w3_ple_int8"]
    assert all(bench.TARGETS[name] == anchor for name in bench.SWEEP_TARGETS)
    assert bench.sweep_target("cpdi", 350) == "affine_sft_23_cpdi_s350_ple_int8"
    assert bench.ARM_B_AFFINE_PACKED_SHA256.startswith("58372df6")


def test_sweep_jobs_serve_one_staged_checkpoint_under_both_digests():
    with pytest.raises(ValueError, match="one sweep checkpoint"):
        bench.job_steps("sweep_gate")
    with pytest.raises(ValueError, match="one sweep checkpoint"):
        bench.job_steps("sweep_full", ["arm_b_affine_w3_ple_int8"])
    with pytest.raises(ValueError, match="one sweep checkpoint"):
        bench.job_steps("sweep_gate", [TARGET, bench.sweep_target("orig", 125)])

    (gate,) = bench.job_steps("sweep_gate", [TARGET])
    assert (gate.target, gate.probe, gate.evals, gate.bench) == (TARGET, False, ("seed0",), None)
    assert gate.packed == f"tmp_22f/{TARGET}_packed"
    full_target = bench.sweep_target("orig", 350)
    (full,) = bench.job_steps("sweep_full", [full_target])
    assert (full.target, full.probe, full.evals, full.bench) == (full_target, True, ("seed0",), "plain")
    assert full.bench_concurrency == (1, 32) and full.packed == f"tmp_22f/{full_target}_packed"
    assert bench.cost_ceiling(bench.JOBS["sweep_gate"].timeout_minutes) <= 0.70
    assert bench.cost_ceiling(bench.JOBS["sweep_full"].timeout_minutes) <= 1.40
    assert bench.remote_job_dir("sweep_gate", (gate,), TARGET) == f"sweep_gate_{TARGET}"
    with pytest.raises(ValueError, match="--run-tag"):
        bench.remote_job_dir("sweep_gate", (gate,))

    with pytest.raises(ValueError, match="--decoder-sha256"):
        bench.build_plan("sweep_gate", (gate,), [], "15m", "ab" * 32)
    with pytest.raises(ValueError, match="--decoder-sha256"):
        bench.build_plan("sweep_gate", (gate,), [], "15m", "ab" * 32, "XYZ")
    with pytest.raises(ValueError, match="--packed-sha256"):
        bench.build_plan("sweep_gate", (gate,), [], "15m", None, "cd" * 32)
    with pytest.raises(ValueError, match="--decoder-sha256"):
        bench.build_plan("pregate", bench.JOBS["pregate"].steps, [], "34m", "ab" * 32, "cd" * 32)
    plan = bench.build_plan("sweep_gate", (gate,), [], "15m", "ab" * 32, "cd" * 32)
    assert (plan["packed_sha256"], plan["decoder_sha256"]) == ("ab" * 32, "cd" * 32)
    assert plan["steps"][0]["packed"] == f"/outputs/tmp_22f/{TARGET}_packed" and plan["budget_seconds"] == 900
    command = bench.build_hf_job_command(
        bucket="user/bucket", job="sweep_gate", timeout="15m", steps=(gate,), run_tag=TARGET
    )
    assert command[command.index("--flavor") + 1] == c3.FLAVOR == "rtx-pro-6000"
    assert f"deploy_22f/sweep_gate_{TARGET}" in command[-1]
    with pytest.raises(ValueError, match="over the 15m cap"):
        bench.build_hf_job_command(bucket="user/bucket", job="sweep_gate", timeout="16m", steps=(gate,), run_tag="x")


def test_fetch_packed_verifies_a_sweep_checkpoint_against_its_own_decoder_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    staged, out = tmp_path / "staged", tmp_path / "out"
    staged.mkdir()
    out.mkdir()
    (staged / "model.safetensors").write_bytes(b"packed bytes")
    digest = c1.file_sha256(staged / "model.safetensors")
    seen: list[list[str]] = []

    def child(command: list[str], log: Path, timeout: int) -> dict[str, object]:
        seen.append(command)
        Path(command[command.index("--out") + 1]).write_text(json.dumps({"passed": True}), encoding="utf-8")
        return {"returncode": 0}

    monkeypatch.setattr(c3, "_child", child)
    step = {"target": TARGET, "packed": str(staged)}
    plan = {"packed_sha256": digest, "decoder_sha256": "cd" * 32}
    assert bench._fetch_packed(step, plan, tmp_path / "work_a", out)["passed"]
    assert seen[0][seen[0].index("--expected-decoder-sha256") + 1] == "cd" * 32
    assert bench._fetch_packed(step, {"packed_sha256": digest}, tmp_path / "work_b", out)["passed"]
    assert "--expected-decoder-sha256" not in seen[1]


def test_a_public_only_arm_is_packed_and_staged_on_the_public_volume_alone():
    public = [bench.sweep_target(arm, step) for arm in ("centered", "cpdi") for step in (125, 350)]
    orig = [bench.sweep_target("orig", step) for step in (125, 350)]
    assert runner.PUBLIC_VOLUME == "edgethink-public-23b" != runner.base.VOLUME_NAME == "edgethink-runs"
    assert runner.require_volume(runner.PUBLIC_VOLUME, public) == runner.PUBLIC_VOLUME
    assert runner.require_volume(runner.base.VOLUME_NAME, orig) == "edgethink-runs"
    for target in public:
        with pytest.raises(ValueError, match="lives on the Volume edgethink-public-23b"):
            runner.require_volume(runner.base.VOLUME_NAME, [target])
    with pytest.raises(ValueError, match="lives on the Volume edgethink-runs"):
        runner.require_volume(runner.PUBLIC_VOLUME, [*public, orig[0]])
    with pytest.raises(ValueError, match="not a sweep target"):
        runner.require_volume(runner.base.VOLUME_NAME, ["arm_b_affine_w3_ple_int8"])
    with pytest.raises(ValueError, match="each sweep target once"):
        runner.require_volume(runner.PUBLIC_VOLUME, [public[0], public[0]])
    with pytest.raises(ValueError, match="each sweep target once"):
        runner.require_volume(runner.PUBLIC_VOLUME, [])


def test_sweep_pack_command_packs_verifies_then_copies_into_a_new_directory():
    targets = [bench.sweep_target("centered", 125), bench.sweep_target("cpdi", 125)]
    digests = {targets[0]: "ab" * 32, targets[1]: "cd" * 32}
    assert runner.parse_digests(f"{targets[0]}={'ab' * 32}, {targets[1]}={'cd' * 32}") == digests
    for bad in (f"{targets[0]}=abc", f"{targets[0]}={'ab' * 32},{targets[0]}={'ab' * 32}", targets[0]):
        with pytest.raises(ValueError, match="64 lowercase hex digits"):
            runner.parse_digests(bad)
    command = runner.sweep_pack_shell_command(digests)
    packed = [runner.sweep_packed_dir(target) for target in targets]
    assert packed[0] == f"/mnt/halo/checkpoints/packed_23_{targets[0]}"
    assert command.startswith(f"set -euo pipefail; test ! -e {packed[0]}; test ! -e {packed[1]}; ")
    for target, directory in zip(targets, packed, strict=True):
        arm, step = bench.SWEEP_TARGETS[target]
        pack = (
            f"pack-sweep --config {target} --checkpoint /mnt/halo/runs/affine_sft_23_{arm}/checkpoint-{step} "
            f"--anchor {runner.PACKED_DIR} --stock {runner.base.STOCK_SNAPSHOT} "
            f"--expected-decoder-sha256 {digests[target]} --out-dir /tmp/packed_23/{target} "
        )
        verify = (
            f"verify-packed --config {target} --model /tmp/packed_23/{target} --anchor {runner.PACKED_DIR} "
            f"--expected-decoder-sha256 {digests[target]} "
        )
        copy = f"cp /tmp/packed_23/{target}/* {directory}/"
        check = f"(cd {directory} && sha256sum -c /tmp/packed_23/{target}.SHA256SUMS)"
        order = [command.index(part) for part in (pack, verify, copy, check)]
        assert order == sorted(order) and command.count(f"test ! -e {directory}") == 2
        assert f"rm -rf /tmp/packed_23/{target}" in command and f"rm -rf {directory}" not in command
    assert " rm -rf /mnt" not in command and "pip install" not in command


def test_stage_command_checks_the_volume_copy_before_it_copies_what_a_job_serves():
    target = bench.sweep_target("orig", 350)
    command = runner.stage_shell_command("user/bucket", [target])
    packed = runner.sweep_packed_dir(target)
    assert command.startswith(f"set -euo pipefail; (cd {packed} && sha256sum -c SHA256SUMS); ")
    for name in ("model.safetensors", *bench.PACKED_AUX_FILES):
        assert f"hf buckets cp {packed}/{name} hf://buckets/user/bucket/tmp_22f/{target}_packed/{name}" in command
    assert command.count("hf buckets cp") == 8 and " rm " not in command
    assert "pack_report.json hf://" not in command


def test_sweep_budget_gate_refuses_a_sandbox_that_could_pass_the_cap():
    worst = runner.sandbox_dollars(runner.SWEEP_PACK_TIMEOUT_S[0] + 4 * runner.SWEEP_PACK_TIMEOUT_S[1], 4, 32768)
    assert 0.5 < worst < 0.6 and runner.SWEEP_CAP_DOLLARS == 1.60
    assert runner.require_sweep_budget(1.0, worst)["worst_case_gross_usd"] == round(1.0 + worst, 4)
    with pytest.raises(SystemExit, match="budget gate"):
        runner.require_sweep_budget(1.2, worst)
    with pytest.raises(SystemExit, match="gross-spend-usd"):
        runner.require_sweep_budget(-1.0, worst)
