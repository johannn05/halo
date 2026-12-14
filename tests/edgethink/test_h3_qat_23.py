"""CPU tests for the H3-Affine hybrid QAT-SFT run: the mixed wrapping, its digest, the pause and resume route, the
screen and its gate, the staged master, the two jobs and the deployment of the trained grids."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import combined_deploy_21c3 as c3  # noqa: E402
import conventional_w4_23 as control  # noqa: E402
import deploy_bench_22f as bench  # noqa: E402
import h3_affine_23 as wave  # noqa: E402
import h3_qat_23 as qat  # noqa: E402
import h3_qat_screen as screen  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import launcher_common as common  # noqa: E402
import packed_probe  # noqa: E402
import ple_probe_21c2 as ple  # noqa: E402
import train_sft  # noqa: E402
import w3_rep_screen as rep  # noqa: E402

from evaluation import parsing  # noqa: E402
from quantization import STEQuantizedLinear, affine_ste, hybrid_affine  # noqa: E402
from quantization.fixed_clip import bf16_bytes_sha256, load_exploratory_quantizer  # noqa: E402
from quantization.mixed_precision import named_digest_sha256  # noqa: E402
from quantization.ste import SCALE_CLAMP_MIN, snap_weight  # noqa: E402
from quantization.w3_representations import dequantize_grid  # noqa: E402

pytestmark = pytest.mark.cpu
SPEC = load_exploratory_quantizer(REPO_ROOT / control.QUANTIZER_FILE)
GRID = {"bits": SPEC["default_bits"], "group_size": SPEC["group_size"], "device": "cpu"}
B1_SPEC = bench.load_b1_spec()
LAYER0 = "model.language_model.layers.0"
KINDS = {
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}
PATHS = [f"{LAYER0}.{block}.{kind}" for block, kinds in KINDS.items() for kind in kinds]
AFFINE_PATHS = [path for path in PATHS if path.rsplit(".", 1)[-1] in hybrid_affine.FIXED_AFFINE_KINDS]
SHAPE = (64, 128)
INT8, INT4 = "h3_qat_ple_int8", "h3_qat_ple_int4"


# ---------------------------------------------------------------------------
# A tiny decoder
# ---------------------------------------------------------------------------


class Block(nn.Module):
    def __init__(self, kinds: tuple[str, ...]) -> None:
        super().__init__()
        for kind in kinds:
            setattr(self, kind, nn.Linear(SHAPE[1], SHAPE[0], bias=False, dtype=torch.bfloat16))


class Tiny(nn.Module):
    """Seven linears under the decoder's own names; the output is the sum of what each makes of the input."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        layer = nn.Module()
        for block, kinds in KINDS.items():
            setattr(layer, block, Block(kinds))
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([layer])
        self.embed = nn.Parameter(torch.randn(4, 4).to(torch.bfloat16), requires_grad=False)
        with torch.no_grad():
            for path in PATHS:
                weight = self.get_submodule(path).weight
                weight.copy_((torch.randn(*SHAPE) * 0.05 + 0.01).to(torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum(self.get_submodule(path)(x).float().square().mean() for path in PATHS)


def wrap_w4(model: Tiny) -> Tiny:
    """Every linear on live symmetric W4 g=64, as the wrapping and exploratory loaders leave the real model."""
    for path in PATHS:
        parent, _, leaf = path.rpartition(".")
        layer = STEQuantizedLinear.from_linear(model.get_submodule(path), bits=3, group_size=64)
        layer.use_exploratory_grid(bits=4, group_size=64)
        setattr(model.get_submodule(parent), leaf, layer)
    return model


def channel_weights(index: int) -> torch.Tensor:
    return torch.rand(SHAPE[1], generator=torch.Generator().manual_seed(100 + index)) + 0.1


def published_grid(model: nn.Module) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], str]:
    """What Wave C publishes for a master: the searched affine scales and zero points of gate/up, and the digest of
    the decoder ``deploy_bench_22f`` builds as ``conv_w4_h3_affine`` from it."""
    scales, zero_points, digests = {}, {}, {}
    for index, path in enumerate(PATHS):
        weight = model.get_submodule(path).weight.detach()
        grid = bench.snap_layer("conv_w4_h3_affine", path, weight, B1_SPEC, channel_weights(index))
        digests[f"{path}.weight"] = bf16_bytes_sha256(grid.snapped)
        if grid.zero_points is not None:
            scales[path], zero_points[path] = grid.scales.to(torch.bfloat16), grid.zero_points.to(torch.int8)
    return scales, zero_points, named_digest_sha256(digests)


def hybrid_model(seed: int = 0) -> tuple[Tiny, dict[str, torch.Tensor], dict[str, torch.Tensor], str]:
    model = wrap_w4(Tiny(seed))
    scales, zero_points, reference = published_grid(model)
    hybrid_affine.apply_fixed_affine(model, scales, zero_points)
    return model, scales, zero_points, reference


def masters(model: nn.Module) -> dict[str, torch.Tensor]:
    return {f"{path}.weight": model.get_submodule(path).weight.detach().clone() for path in PATHS}


def train_one_step(model: nn.Module, lr: float = 0.05) -> None:
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr)
    model(torch.randn(8, SHAPE[1]).to(torch.bfloat16)).backward()
    optimizer.step()


# ---------------------------------------------------------------------------
# The mixed wrapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_published_scales_and_zero_points_reproduce_the_searched_grid_from_its_master(seed):
    torch.manual_seed(seed)
    weight = (torch.randn(*SHAPE) * 0.05 + 0.01).to(torch.bfloat16)
    searched = rep.snap_uniform(weight, "affine8_int3_iter", channel_weights(seed))
    fixed = affine_ste.snap_affine_weight(weight, searched.scales.to(torch.bfloat16), searched.offsets.to(torch.int8))
    assert torch.equal(fixed.codes, searched.codes)
    assert torch.equal(fixed.snapped_weight.view(torch.int16), searched.snapped_weight.view(torch.int16))


def test_gate_and_up_compute_with_the_fixed_affine_grid_and_the_rest_with_live_w4():
    model, scales, zero_points, _ = hybrid_model()
    assert hybrid_affine.apply_fixed_affine.__name__ == "apply_fixed_affine"
    for path in PATHS:
        layer, weight = model.get_submodule(path), model.get_submodule(path).weight.detach()
        if path in AFFINE_PATHS:
            assert isinstance(layer, affine_ste.AffineSTEQuantizedLinear) and layer.group_size == 32
            codes = affine_ste.affine_quantize_to_codes(weight, scales[path], zero_points[path], 32)
            expected = dequantize_grid(codes, scales[path], zero_points[path], "int3", 32)
            assert len(torch.unique(codes)) > 4
        else:
            assert isinstance(layer, STEQuantizedLinear) and (layer.bits, layer.group_size) == (4, 64)
            expected = snap_weight(weight, 4, 64, SCALE_CLAMP_MIN).snapped_weight
        assert torch.equal(layer.quantized_weight().view(torch.int16), expected.view(torch.int16))
        assert torch.equal(hybrid_affine.snap_hybrid_layer(layer).view(torch.int16), expected.view(torch.int16))
        assert torch.equal(hybrid_affine.snap_hybrid_layer(layer, "cpu").view(torch.int16), expected.view(torch.int16))
    assert [name for name, _ in hybrid_affine.named_hybrid_layers(model)] == PATHS


def test_the_affine_wrapper_adopts_the_master_and_only_gate_and_up_carry_buffers():
    model = wrap_w4(Tiny())
    before = {path: model.get_submodule(path).weight for path in PATHS}
    scales, zero_points, _ = published_grid(model)
    counts = hybrid_affine.apply_fixed_affine(model, scales, zero_points)
    assert counts == {"fixed_affine_layers": 2, "live_symmetric_layers": 5}
    assert all(model.get_submodule(path).weight is before[path] for path in PATHS)
    buffers = sorted(key for key in model.state_dict() if "affine" in key)
    names = ("affine_scales", "affine_zero_points")
    assert buffers == sorted(f"{path}.{name}" for path in AFFINE_PATHS for name in names)
    assert sorted(key for key in model.state_dict() if key.endswith(".weight")) == sorted(f"{p}.weight" for p in PATHS)


@pytest.mark.parametrize("change", ["missing", "extra", "shape"])
def test_affine_parameters_must_cover_exactly_gate_and_up_or_nothing_is_replaced(change):
    model = wrap_w4(Tiny())
    scales, zero_points, _ = published_grid(model)
    if change == "missing":
        del scales[AFFINE_PATHS[0]], zero_points[AFFINE_PATHS[0]]
    elif change == "extra":
        down = f"{LAYER0}.mlp.down_proj"
        scales[down], zero_points[down] = scales[AFFINE_PATHS[0]], zero_points[AFFINE_PATHS[0]]
    else:
        scales[AFFINE_PATHS[1]] = scales[AFFINE_PATHS[1]][:, :2]
    with pytest.raises(ValueError):
        hybrid_affine.apply_fixed_affine(model, scales, zero_points)
    assert all(isinstance(model.get_submodule(path), STEQuantizedLinear) for path in PATHS)


def test_gradients_reach_every_layer_and_a_step_moves_w4_scales_but_no_affine_buffer():
    model, scales, zero_points, _ = hybrid_model()
    w4_before = {
        path: snap_weight(model.get_submodule(path).weight.detach(), 4, 64, SCALE_CLAMP_MIN).scales.clone()
        for path in PATHS
        if path not in AFFINE_PATHS
    }
    masters_before = masters(model)
    torch.manual_seed(7)
    model(torch.randn(8, SHAPE[1]).to(torch.bfloat16)).backward()
    counts = hybrid_affine.hybrid_gradient_counts(model)
    assert counts == {
        "wrapped": 7, "with_gradient": 7, "finite": 7, "nonzero": 7, "finite_and_nonzero": 7,
        "finite_and_nonzero_on_fixed_affine": 2,
    }  # fmt: skip
    assert model.embed.grad is None
    assert all(not buffer.requires_grad for name, buffer in model.named_buffers() if "affine" in name)
    torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.5).step()
    assert all(not torch.equal(masters_before[f"{path}.weight"], model.get_submodule(path).weight) for path in PATHS)
    assert hybrid_affine.affine_buffers_equal(model, scales, zero_points) == {
        "fixed_affine_layers": 2, "identical_to_given": 2,
    }  # fmt: skip
    for path in AFFINE_PATHS:
        layer = model.get_submodule(path)
        assert layer.affine_scales.dtype == torch.bfloat16 and layer.affine_zero_points.dtype == torch.int8
        expected = affine_ste.snap_affine_weight(layer.weight.detach(), scales[path], zero_points[path]).snapped_weight
        assert torch.equal(layer.quantized_weight().view(torch.int16), expected.view(torch.int16))
    for path, before in w4_before.items():
        layer = model.get_submodule(path)
        snap = snap_weight(layer.weight.detach(), 4, 64, SCALE_CLAMP_MIN)
        assert not torch.equal(snap.scales, before)
        assert torch.equal(layer.quantized_weight().view(torch.int16), snap.snapped_weight.view(torch.int16))


def test_a_layer_without_a_usable_gradient_is_counted_out():
    model, *_ = hybrid_model()
    model(torch.randn(8, SHAPE[1]).to(torch.bfloat16)).backward()
    model.get_submodule(AFFINE_PATHS[0]).weight.grad.zero_()
    model.get_submodule(PATHS[0]).weight.grad[0, 0] = float("nan")
    counts = hybrid_affine.hybrid_gradient_counts(model)
    assert (counts["nonzero"], counts["finite"], counts["finite_and_nonzero"]) == (6, 6, 5)
    assert counts["finite_and_nonzero_on_fixed_affine"] == 1


def test_a_changed_affine_buffer_is_seen():
    model, scales, zero_points, _ = hybrid_model()
    model.get_submodule(AFFINE_PATHS[0]).affine_zero_points[0, 0] ^= 1
    assert hybrid_affine.affine_buffers_equal(model, scales, zero_points)["identical_to_given"] == 1


def test_frozen_layers_compute_what_the_fake_quantized_layers_did():
    model, *_ = hybrid_model()
    x = torch.randn(4, SHAPE[1]).to(torch.bfloat16)
    before = {path: model.get_submodule(path)(x).clone() for path in PATHS}
    assert hybrid_affine.freeze_hybrid_layers(model) == 7 and hybrid_affine.named_hybrid_layers(model) == []
    assert all(torch.equal(model.get_submodule(path)(x), before[path]) for path in PATHS)
    with pytest.raises(ValueError, match="no fake-quantized linear"):
        hybrid_affine.hybrid_snap_sha256(model)


# ---------------------------------------------------------------------------
# The digest
# ---------------------------------------------------------------------------


def test_step0_digest_is_the_reference_decoder_deploy_bench_builds_from_the_master():
    model, scales, zero_points, reference = hybrid_model()
    assert hybrid_affine.hybrid_snap_sha256(model) == hybrid_affine.hybrid_snap_sha256(model, "cpu") == reference
    start = qat.HybridStart(masters(model), scales, zero_points, {})
    digest, live = hybrid_affine.snap_hybrid_masters(start.master, scales, zero_points, **GRID)
    assert digest == reference and sorted(live) == sorted(f"{p}.weight" for p in PATHS if p not in AFFINE_PATHS)
    model.get_submodule(PATHS[0]).weight.data[0, 0] += 0.5
    assert hybrid_affine.hybrid_snap_sha256(model) != reference


def test_trained_digest_is_the_decoder_deploy_bench_packs_on_the_published_grid():
    model, scales, zero_points, reference = hybrid_model()
    train_one_step(model)
    trained = hybrid_affine.hybrid_snap_sha256(model)
    assert trained != reference
    digests = {}
    for path in PATHS:
        fixed = (scales[path], zero_points[path]) if path in AFFINE_PATHS else None
        weight = model.get_submodule(path).weight.detach()
        grid = bench.snap_layer("h3_qat", path, weight, B1_SPEC, None, fixed)
        digests[f"{path}.weight"] = bf16_bytes_sha256(grid.snapped)
        assert grid.bits == (3 if path in AFFINE_PATHS else 4)
        assert (grid.zero_points is not None) == (path in AFFINE_PATHS)
    assert named_digest_sha256(digests) == trained
    start = qat.HybridStart(masters(model), scales, zero_points, {})
    assert hybrid_affine.snap_hybrid_masters(start.master, scales, zero_points, **GRID)[0] == trained
    # A decoder that reads a snapped export still refuses a master that left its grid.
    gate = AFFINE_PATHS[0]
    with pytest.raises(ValueError, match="does not lie on its calibrated affine grid"):
        bench.snap_layer(
            "arm_b_affine_w3", gate, model.get_submodule(gate).weight.detach(), B1_SPEC, None,
            (scales[gate], zero_points[gate]),
        )  # fmt: skip


# ---------------------------------------------------------------------------
# The hybrid start
# ---------------------------------------------------------------------------


def start_files(tmp_path: Path, seed: int = 0) -> tuple[Path, Path, dict[str, str], Tiny]:
    source = wrap_w4(Tiny(seed))
    scales, zero_points, reference = published_grid(source)
    master, params = tmp_path / "master.safetensors", tmp_path / "params.safetensors"
    save_file(masters(source), str(master))
    saved = affine_ste.save_affine_params(
        params, scales, zero_points, metadata={"reference_snapped_decoder_linear_sha256": reference}
    )
    pins = {"master_sha256": control._file_sha256(master), "params_sha256": saved["sha256"],
            "reference_sha256": reference}  # fmt: skip
    return master, params, pins, source


def tiny_shapes() -> dict[str, tuple[int, int]]:
    return {path: (SHAPE[0], SHAPE[1] // 32) for path in AFFINE_PATHS}


def test_start_lays_the_master_over_stock_weights_and_passes_only_on_the_reference_digest(tmp_path):
    master, params, pins, _ = start_files(tmp_path)
    start = qat.load_start(master, params, shapes=tiny_shapes(), **pins)
    assert sorted(start.master) == sorted(f"{path}.weight" for path in PATHS) and sorted(start.scales) == AFFINE_PATHS
    assert start.binding["master_sha256"] == pins["master_sha256"]
    assert start.binding["affine_params"]["sha256"] == pins["params_sha256"]
    stock = wrap_w4(Tiny(seed=9))
    facts = qat.start_hybrid(stock, start, reference_sha256=pins["reference_sha256"])
    assert facts["step0_fake_quant_sha256"] == pins["reference_sha256"]
    assert (facts["fixed_affine_layers"], facts["live_symmetric_layers"]) == (2, 5)
    assert all(torch.equal(stock.get_submodule(path).weight, start.master[f"{path}.weight"]) for path in PATHS)
    with pytest.raises(ValueError, match="the served hybrid decoder is"):
        qat.start_hybrid(wrap_w4(Tiny(seed=9)), start, reference_sha256="0" * 64)


def test_start_refuses_a_changed_master_other_parameters_and_a_foreign_calibration(tmp_path):
    master, params, pins, _ = start_files(tmp_path)
    with pytest.raises(ValueError, match="not the decoder master"):
        qat.load_start(master, params, shapes=tiny_shapes(), **{**pins, "master_sha256": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        qat.load_start(master, params, shapes=tiny_shapes(), **{**pins, "params_sha256": "0" * 64})
    with pytest.raises(ValueError, match="calibrated with another snap"):
        qat.load_start(master, params, shapes=tiny_shapes(), **{**pins, "reference_sha256": "0" * 64})
    with pytest.raises(ValueError, match="layer set mismatch"):
        qat.load_start(master, params, shapes={**tiny_shapes(), f"{LAYER0}.mlp.down_proj": (64, 4)}, **pins)
    start = qat.load_start(master, params, shapes=tiny_shapes(), **pins)
    first = f"{PATHS[0]}.weight"
    drifted = dataclasses.replace(start, master={**start.master, first: start.master[first] * 2})
    with pytest.raises(ValueError, match="the served hybrid decoder is"):
        qat.start_hybrid(wrap_w4(Tiny(seed=9)), drifted, reference_sha256=pins["reference_sha256"])
    fewer = dataclasses.replace(start, master={k: v for k, v in start.master.items() if "q_proj" not in k})
    with pytest.raises(ValueError, match="other weights"):
        qat.start_hybrid(wrap_w4(Tiny(seed=9)), fewer, reference_sha256=pins["reference_sha256"])


def test_the_pinned_start_is_what_the_earlier_jobs_published():
    assert qat.MASTER_REMOTE == f"{control.REMOTE_ROOT}/train/{control.DECODER_MASTER}"
    assert qat.AFFINE_PARAMS_REMOTE == f"{wave.CALIBRATION_REMOTE}/{wave.AFFINE_PARAMS_FILE}"
    assert qat.AFFINE_PARAMS_SHA256 == bench.CONV_W4_H3_AFFINE_PARAMS_SHA256
    assert qat.STEP0_FAKE_QUANT_SHA256 == bench.CONV_W4_H3_AFFINE_DECODER_SHA256
    assert bench.DECODERS["h3_qat"].fixed_affine_sha256 == qat.AFFINE_PARAMS_SHA256
    shapes = qat.affine_shapes()
    assert len(shapes) == 84 and {path.rsplit(".", 1)[-1] for path in shapes} == {"gate_proj", "up_proj"}
    assert len(control.decoder_weight_keys()) - len(shapes) == 174


# ---------------------------------------------------------------------------
# The loader route and the observer
# ---------------------------------------------------------------------------


def fake_run(tmp_path, monkeypatch, *, start_model=None, **options):
    calls: dict = {"order": []}
    model = object()
    monkeypatch.setattr(common, "wrap_student", lambda loaded, quantizer: {})
    monkeypatch.setattr(common, "staged_runner", lambda state, stop: lambda original: original)
    monkeypatch.setattr(
        qat, "hybrid_observer", lambda **kw: lambda trainer, state: calls.setdefault("observer", kw) and None
    )
    collator = types.SimpleNamespace(stats={"rows": 3})
    monkeypatch.setattr(
        train_sft, "header_masking_sft_collator",
        lambda original, holder: lambda *a, **k: holder.setdefault("collator", collator),
    )  # fmt: skip
    module = types.SimpleNamespace(
        load_policy_model=lambda: (model, "tokenizer"),
        run_trainer=lambda trainer=None: calls["order"].append("train"),
        _flat_text_collator=lambda: None,
    )

    def main():
        module.load_policy_model()
        calls["order"].append("loaded")
        module._flat_text_collator()
        module.run_trainer(object())

    module.main = main

    def start(loaded, given, *, device, **how):
        assert loaded is model
        calls["order"].append("hybrid_start")
        calls["start_options"] = how
        return {"step0_fake_quant_sha256": "a" * 64, "fixed_affine_layers": 84}

    halo = {"output_dir": str(tmp_path / "run")}
    plan = {"halo_script": "scripts/training/sft.py", "output_dir": halo["output_dir"], "stage": "sft",
            "quantizer": common.QUANTIZER}  # fmt: skip
    given = qat.HybridStart({}, {}, {}, {"master_sha256": "m" * 64})
    state = qat.run_training(
        halo, plan, SPEC, given, module=module, enable_attn=lambda: None,
        apply=lambda loaded, spec: calls["order"].append("w4_grid") or {"exploratory": spec["name"]},
        verify_snap=lambda loaded, spec, device: calls["order"].append("stock_check") or "d" * 64,
        start_model=start_model or start, **options,
    )  # fmt: skip
    return state, calls


def test_training_builds_the_hybrid_and_checks_its_digest_before_any_step(tmp_path, monkeypatch):
    state, calls = fake_run(tmp_path, monkeypatch, stop_at_step=125)
    assert calls["order"] == ["w4_grid", "stock_check", "hybrid_start", "loaded", "train"]
    assert calls["observer"] == {"evaluate_at": 125, "resumed": None}
    sidecar = json.loads((tmp_path / "run" / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8"))
    assert sidecar["hybrid"]["step0_fake_quant_sha256"] == "a" * 64 and sidecar["hybrid"]["master_sha256"] == "m" * 64
    assert sidecar["exploratory"] == "conventional_w4_g64" and sidecar[common.STEP0_SNAP_KEY] == "d" * 64
    assert state["hybrid"]["fixed_affine_layers"] == 84 and state["header_masking_stats"] == {"rows": 3}
    # A second run of the script in the same directory (the resume) finds the same quantizer recorded.
    resumed = {"step": 125, "fake_quant_sha256": "b" * 64}
    _, again = fake_run(tmp_path, monkeypatch, resumed=resumed)
    assert again["observer"] == {"evaluate_at": None, "resumed": resumed}


def test_a_resume_keeps_the_checkpoint_weights_and_checks_them_against_its_stage_record(tmp_path, monkeypatch):
    fake_run(tmp_path, monkeypatch, stop_at_step=125)
    checkpoint = tmp_path / "run" / "checkpoint-125"
    checkpoint.mkdir()
    recorded = json.loads((tmp_path / "run" / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8"))
    recorded[common.STEP0_SNAP_KEY] = SPEC["reference_snapped_decoder_linear_sha256"]
    (checkpoint / common.QUANTIZER_SIDECAR).write_text(json.dumps(recorded), encoding="utf-8")
    resumed = {"step": 125, "fake_quant_sha256": "b" * 64}
    state, calls = fake_run(tmp_path, monkeypatch, resumed=resumed, resume_from=str(checkpoint))
    # Halo loaded the checkpoint: no stock snap is asked of it, and its masters are not overlaid.
    assert calls["order"] == ["w4_grid", "hybrid_start", "loaded", "train"]
    assert calls["start_options"] == {"overlay": False, "reference_sha256": "b" * 64}
    assert state["step0_snap_sha256"] == SPEC["reference_snapped_decoder_linear_sha256"]
    (checkpoint / common.QUANTIZER_SIDECAR).unlink()
    (tmp_path / "run" / common.QUANTIZER_SIDECAR).unlink()
    with pytest.raises(ValueError, match="is missing"):
        fake_run(tmp_path, monkeypatch, resumed=resumed, resume_from=str(checkpoint))


def test_a_resumed_start_leaves_the_masters_alone_and_passes_only_on_the_checkpoint_digest(tmp_path):
    master, params, pins, _ = start_files(tmp_path)
    start = qat.load_start(master, params, shapes=tiny_shapes(), **pins)
    trained = wrap_w4(Tiny(seed=3))
    hybrid_affine.apply_fixed_affine(trained, start.scales, start.zero_points)
    digest = hybrid_affine.hybrid_snap_sha256(trained)
    assert digest != pins["reference_sha256"]
    loaded = wrap_w4(Tiny(seed=3))
    before = {path: loaded.get_submodule(path).weight.clone() for path in PATHS}
    facts = qat.start_hybrid(loaded, start, reference_sha256=digest, overlay=False)
    assert facts["resumed_fake_quant_sha256"] == digest and facts["fixed_affine_layers"] == 2
    assert all(torch.equal(loaded.get_submodule(path).weight, before[path]) for path in PATHS)
    with pytest.raises(ValueError, match="the checkpoint is"):
        qat.start_hybrid(wrap_w4(Tiny(seed=3)), start, reference_sha256=pins["reference_sha256"], overlay=False)


def test_training_never_starts_on_a_model_that_is_not_the_served_hybrid(tmp_path, monkeypatch):
    def refuse(loaded, given, *, device):
        raise ValueError("the served hybrid decoder is another one")

    with pytest.raises(ValueError, match="served hybrid decoder"):
        fake_run(tmp_path, monkeypatch, start_model=refuse)
    assert "hybrid" not in json.loads((tmp_path / "run" / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8"))


def observed(monkeypatch, state, **options):
    """The callback ``hybrid_observer`` adds to a trainer, with a control object as the trainer passes it."""
    added = []
    trainer = types.SimpleNamespace(add_callback=added.append)
    assert qat.hybrid_observer(**options)(trainer, state) is None
    control_flags = types.SimpleNamespace(should_evaluate=False, should_training_stop=False)
    return added[0], control_flags


def test_observer_asks_for_the_held_out_loss_at_the_pause_and_records_every_one():
    state: dict = {"model": hybrid_model()[0]}
    callback, flags = observed(None, state, evaluate_at=5)
    for step in (4, 5):
        flags.should_evaluate = False
        callback.on_step_end(None, types.SimpleNamespace(global_step=step), flags)
        assert flags.should_evaluate is (step == 5)
    callback.on_evaluate(None, types.SimpleNamespace(global_step=5), flags, metrics={"eval_loss": 0.75})
    assert state["hybrid_run"]["eval_losses"] == [{"step": 5, "eval_loss": 0.75}]
    run = state["hybrid_run"]
    assert qat.held_out_loss_at(run, 5) == 0.75 and qat.held_out_loss_at(run, 6) is None


def test_observer_ends_a_run_whose_gradient_misses_a_wrapped_layer():
    model = hybrid_model()[0]
    state: dict = {"model": model}
    callback, flags = observed(None, state)
    model(torch.randn(8, SHAPE[1]).to(torch.bfloat16)).backward()
    callback.on_pre_optimizer_step(None, types.SimpleNamespace(global_step=0), flags, model=model)
    assert flags.should_training_stop is False and "aborted" not in state
    assert state["hybrid_run"]["gradients"][0] == {"step": 1, **hybrid_affine.hybrid_gradient_counts(model)}
    model.get_submodule(AFFINE_PATHS[1]).weight.grad = None
    callback.on_pre_optimizer_step(None, types.SimpleNamespace(global_step=1), flags, model=model)
    assert flags.should_training_stop is True and "reached 6 of 7 wrapped layers" in state["aborted"]
    for step in range(2, 10):
        callback.on_pre_optimizer_step(None, types.SimpleNamespace(global_step=step), flags, model=model)
    assert len(state["hybrid_run"]["gradients"]) == qat.GRADIENT_RECORDS


def test_a_resumed_run_must_begin_on_its_checkpoint_step_and_fake_quantized_weights():
    model = hybrid_model()[0]
    digest = hybrid_affine.hybrid_snap_sha256(model)
    state: dict = {"model": model}
    callback, flags = observed(None, state, resumed={"step": 125, "fake_quant_sha256": digest})
    callback.on_train_begin(None, types.SimpleNamespace(global_step=125), flags)
    assert state["hybrid_run"]["resumed"]["fake_quant_sha256"] == digest
    with pytest.raises(RuntimeError, match="begins on step 0"):
        callback.on_train_begin(None, types.SimpleNamespace(global_step=0), flags)
    train_one_step(model)
    with pytest.raises(RuntimeError, match="its checkpoint is step 125"):
        callback.on_train_begin(None, types.SimpleNamespace(global_step=125), flags)


# ---------------------------------------------------------------------------
# Recipe and schedule
# ---------------------------------------------------------------------------


def test_recipe_is_the_conventional_w4_recipe_on_a_250_step_horizon_paused_at_125():
    halo, edge = common.load_recipe(REPO_ROOT / qat.RECIPE)
    conv_halo, conv_edge = common.load_recipe(REPO_ROOT / control.RECIPE)
    differing = {key for key in set(halo) | set(conv_halo) if halo.get(key) != conv_halo.get(key)}
    assert differing == {"model_name_or_path", "output_dir", "max_steps", "save_steps"} and edge == conv_edge
    assert (halo["max_steps"], halo["save_steps"]) == (qat.TOTAL_STEPS, qat.PAUSE_STEP) == (250, 125)
    assert (conv_halo["max_steps"], conv_halo["save_steps"]) == (350, 175)
    assert (halo["learning_rate"], halo["warmup_steps"], halo["seed"], halo["weight_decay"]) == (2.5e-6, 18, 42, 0.0)
    assert halo["per_device_train_batch_size"] * halo["gradient_accumulation_steps"] == 8
    assert halo["eval_on_start"] is True and halo["save_only_model"] is False and halo["save_total_limit"] == 2
    plan = train_sft.validate_sft_recipe(halo, edge)
    assert plan["mask_assistant_header"] is True and plan["halo_script"] == "scripts/training/sft.py"
    planned = {0, *range(halo["eval_steps"], qat.TOTAL_STEPS + 1, halo["eval_steps"]), qat.PAUSE_STEP}
    assert tuple(sorted(planned)) == qat.HELD_OUT_LOSS_STEPS == (0, 50, 100, 125, 150, 200, 250)


def test_scheduled_learning_rate_is_one_cosine_over_the_whole_run():
    halo, _ = common.load_recipe(REPO_ROOT / qat.RECIPE)
    rate = lambda step: qat.scheduled_learning_rate(step, halo)  # noqa: E731
    assert rate(0) == 0.0 and rate(9) == pytest.approx(1.25e-6) and rate(18) == pytest.approx(2.5e-6)
    assert rate(134) == pytest.approx(1.25e-6) and rate(250) == pytest.approx(0.0, abs=1e-18)
    assert rate(125) > rate(126) > rate(127) > 0


def test_changed_scale_groups_are_counted_per_group_and_per_layer():
    before = {"a": torch.ones(2, 3).to(torch.bfloat16), "b": torch.ones(1, 4).to(torch.bfloat16)}
    after = {"a": before["a"].clone(), "b": before["b"].clone()}
    assert qat.count_changed_scale_groups(before, after)["groups_changed"] == 0
    after["a"][0, 1] = 2
    after["a"][1, 2] = 3
    assert qat.count_changed_scale_groups(before, after) == {
        "layers": 2, "groups": 10, "groups_changed": 2, "layers_with_a_changed_group": 1,
    }  # fmt: skip
    with pytest.raises(ValueError, match="not the same set"):
        qat.count_changed_scale_groups(before, {"a": after["a"]})


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------

STEP0 = {"math_accuracy": 0.50, "mcq_accuracy": 0.40, "boxed_valid_rate": 0.90, "truncation_rate": 0.10,
         "held_out_loss": 0.800}  # fmt: skip
BETTER = {"math_accuracy": 0.52, "mcq_accuracy": 0.41, "boxed_valid_rate": 0.92, "truncation_rate": 0.08,
          "held_out_loss": 0.780}  # fmt: skip


def test_gate_constants_are_the_prespecified_ones():
    assert screen.GATE == {
        "stop_at_math_accuracy_drop": 0.08, "stop_at_mcq_accuracy_drop": 0.05,
        "stop_at_boxed_valid_rate_drop": 0.10, "stop_at_truncation_rate_rise": 0.10,
        "min_step0_math_accuracy": 0.15, "min_step0_mcq_accuracy": 0.30,
        "stop_when_held_out_loss_is_above_step0": True,
        "stop_when_nothing_improved": ("math_accuracy", "mcq_accuracy", "held_out_loss"),
    }  # fmt: skip
    assert screen.GATE_INPUTS == tuple(STEP0)


def test_gate_continues_when_no_clause_trips():
    verdict = screen.evaluate_gate(STEP0, BETTER)
    assert verdict["decision"] == "continue" and verdict["stop_reasons"] == []
    assert verdict["inputs"]["math_accuracy"] == {"step0": 0.50, "pause": 0.52}
    assert verdict["constants"] == screen.GATE and all(verdict["improved"].values())
    # One of the three improving is headroom enough, and a fall short of a limit does not stop.
    only_loss = {**STEP0, "math_accuracy": 0.43, "mcq_accuracy": 0.36, "held_out_loss": 0.79}
    assert screen.evaluate_gate(STEP0, only_loss)["decision"] == "continue"
    assert screen.evaluate_gate(STEP0, {**STEP0, "mcq_accuracy": 0.41})["decision"] == "continue"
    at_limits = {**BETTER, "boxed_valid_rate": 0.81, "truncation_rate": 0.19}
    assert screen.evaluate_gate(STEP0, at_limits)["decision"] == "continue"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"math_accuracy": 0.42}, "math_accuracy fell by 0.0800"),
        ({"math_accuracy": 0.30}, "math_accuracy fell by 0.2000"),
        ({"mcq_accuracy": 0.35}, "mcq_accuracy fell by 0.0500"),
        ({"boxed_valid_rate": 0.80}, "boxed_valid_rate fell by 0.1000"),
        ({"truncation_rate": 0.20}, "truncation_rate rose by 0.1000"),
        ({"held_out_loss": 0.801}, "held_out_loss 0.801 is above step 0's 0.8"),
        ({"held_out_loss": float("nan")}, "no finite value of ['held_out_loss at pause']"),
        ({"held_out_loss": float("inf")}, "no finite value of"),
        ({"mcq_accuracy": None}, "no finite value of ['mcq_accuracy at pause']"),
    ],
)
def test_each_clause_stops_the_run_on_its_own(change, reason):
    verdict = screen.evaluate_gate(STEP0, {**BETTER, **change})
    assert verdict["decision"] == "stop" and len(verdict["stop_reasons"]) == 1
    assert reason in verdict["stop_reasons"][0]


def test_gate_stops_when_nothing_improved_and_on_a_missing_baseline():
    same = screen.evaluate_gate(STEP0, dict(STEP0))
    assert same["decision"] == "stop" and same["stop_reasons"] == [
        "none of ['math_accuracy', 'mcq_accuracy', 'held_out_loss'] improved"
    ]
    slightly_worse = {**STEP0, "math_accuracy": 0.48, "mcq_accuracy": 0.39}
    assert screen.evaluate_gate(STEP0, slightly_worse)["stop_reasons"] == same["stop_reasons"]
    missing = screen.evaluate_gate({**STEP0, "held_out_loss": None}, BETTER)
    assert missing["decision"] == "stop" and "held_out_loss at step0" in missing["stop_reasons"][0]
    several = screen.evaluate_gate(STEP0, {**STEP0, "math_accuracy": 0.1, "truncation_rate": 0.9})
    assert len(several["stop_reasons"]) == 3


def test_a_step0_screen_with_no_room_to_show_a_fall_cannot_gate():
    assert screen.baseline_problems(STEP0) == []
    assert "math accuracy is 0.100" in screen.baseline_problems({**STEP0, "math_accuracy": 0.1})[0]
    assert "question accuracy is 0.250" in screen.baseline_problems({**STEP0, "mcq_accuracy": 0.25})[0]
    assert screen.baseline_problems({"mcq_accuracy": 0.4}) == ["step 0 has no finite ['math_accuracy']"]


# ---------------------------------------------------------------------------
# The screen: selection and disjointness
# ---------------------------------------------------------------------------

CATEGORIES = ("biology", "law", "physics", "math")


def pools() -> tuple[list[dict], list[dict]]:
    math = [{"source_index": 1000 + i, "prompt": f"Compute the value of problem number {i}.", "answer": str(i)}
            for i in range(40)]  # fmt: skip
    questions = [
        {"question_id": 500 + i, "question": f"Which statement about topic number {i} holds?",
         "options": ["first", "second", "third"], "answer": "B", "category": CATEGORIES[i % 4]}
        for i in range(80)
    ]  # fmt: skip
    return math, questions


FROZEN = [
    {"id": "dev_math::dev_math-1003", "prompt": "<bos><|turn>user\nAn unrelated frozen problem.<turn|>"},
    {"id": "mmlu_pro_non_math::mmlu-505", "prompt": "<bos><|turn>user\nAn unrelated frozen question.<turn|>"},
    {"id": "ifeval::ifeval-1001", "prompt": "<bos><|turn>user\nWrite a poem.<turn|>"},
]
TRAINING = [
    {"id": "sft20a/train_math_v4/1007/g3", "text": "An unrelated training problem."},
    {"id": "train_math/1011/s0", "text": "An unrelated held-out problem."},
    {"id": "sft20a/train_math/1012/g0", "text": "Compute   the value of PROBLEM number 20.\n\nPut it in a box."},
]
COUNTS = {"math": 10, "mcq": 12}


def test_source_rows_are_read_from_frozen_training_and_held_out_ids():
    assert screen.source_key("dev_math::dev_math-18033") == ("deepscaler", 18033)
    assert screen.source_key("mmlu_pro_non_math::mmlu-87") == ("mmlu_pro", 87)
    assert screen.source_key("sft20a/train_math_v4/1708/g7") == ("deepscaler", 1708)
    assert screen.source_key("sft20a/train_math/7967/g6") == ("deepscaler", 7967)
    assert screen.source_key("train_math/13054/s0") == ("deepscaler", 13054)
    assert screen.source_key("ifeval::ifeval-1001") is None and screen.source_key("bfcl_tool_use::simple-3") is None


def test_selection_is_seeded_stratified_and_shares_nothing_with_frozen_or_training_rows():
    math, questions = pools()
    items, selection = screen.select_screen(math, questions, FROZEN, TRAINING, counts=COUNTS)
    again, _ = screen.select_screen(math, questions, FROZEN, TRAINING, counts=COUNTS)
    other, _ = screen.select_screen(math, questions, FROZEN, TRAINING, counts=COUNTS, seed=1)
    assert items == again and items != other
    assert [item["suite"] for item in items] == ["math"] * 10 + ["mcq"] * 12
    assert len({item["id"] for item in items}) == 22
    # 1003, 1007, 1011 and 1012 are taken by id, 1020 by its text in a training row; 505 by id, math by category.
    assert selection["eligible"] == {"math": 35, "mcq": 59}
    keys = {tuple(item["key"]) for item in items}
    assert not keys & {("deepscaler", n) for n in (1003, 1007, 1011, 1012, 1020)} and ("mmlu_pro", 505) not in keys
    assert selection["mcq_quota_by_category"] == {"biology": 4, "law": 4, "physics": 4}
    assert {item["category"] for item in items if item["suite"] == "mcq"} == {"biology", "law", "physics"}
    assert selection["compared"]["source_rows_taken"] == 5
    with pytest.raises(ValueError, match="short of"):
        screen.select_screen(math, questions, FROZEN, TRAINING, counts={"math": 36, "mcq": 12})


def test_a_frozen_or_training_row_that_names_or_contains_a_screen_item_is_refused():
    math, questions = pools()
    items, _ = screen.select_screen(math, questions, FROZEN, TRAINING, counts=COUNTS)
    assert screen.require_disjoint(items, FROZEN, TRAINING)["items"] == 22
    question = next(item for item in items if item["suite"] == "mcq")
    problem = next(item for item in items if item["suite"] == "math")
    by_id = {"id": f"mmlu_pro_non_math::mmlu-{question['key'][1]}", "prompt": "another text"}
    with pytest.raises(ValueError, match="1 screen items share a source row and 0 a prompt text"):
        screen.require_disjoint(items, [*FROZEN, by_id], TRAINING)
    with pytest.raises(ValueError, match="share a source row"):
        row = {"id": f"dev_math::dev_math-{problem['key'][1]}", "prompt": ""}
        screen.require_disjoint(items, [*FROZEN, row], TRAINING)
    with pytest.raises(ValueError, match="share a source row"):
        row = {"id": f"sft20a/train_math_v4/{problem['key'][1]}/g1", "text": "another text"}
        screen.require_disjoint(items, FROZEN, [*TRAINING, row])
    by_text = {"id": "ifeval::ifeval-7", "prompt": f"<|turn>user\n{question['question'].upper()}\n\nA. first<turn|>"}
    with pytest.raises(ValueError, match="0 screen items share a source row and 1 a prompt text"):
        screen.require_disjoint(items, [*FROZEN, by_text], TRAINING)
    # A row injected before the selection takes the item out instead.
    reselected, _ = screen.select_screen(math, questions, [*FROZEN, by_id], TRAINING, counts=COUNTS)
    assert question["id"] not in {item["id"] for item in reselected}


def test_tracked_manifest_records_a_screen_of_the_stated_size_outside_the_frozen_suites():
    manifest = json.loads(screen.SCREEN_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["counts"] == screen.SCREEN_COUNTS == {"math": 48, "mcq": 96}
    assert manifest["selection"]["seed"] == screen.SCREEN_SEED and len(set(manifest["ids"])) == 144
    assert sum(manifest["selection"]["mcq_quota_by_category"].values()) == 96
    assert "math" not in manifest["selection"]["mcq_quota_by_category"]
    compared = manifest["disjoint_from"]
    assert {compared[f"seed{seed}"]["rows"] for seed in (0, 1, 2)} == {710}
    assert compared["shortest_natural_sft"]["rows"] == {"test": 137, "train": 4612}
    assert all(not pool["path"].startswith("reference/") for pool in manifest["pools"].values())
    assert 40 <= manifest["counts"]["math"] <= 60 and 80 <= manifest["counts"]["mcq"] <= 120


def test_local_screen_file_is_the_one_the_manifest_records_and_rebuilds_to_it(tmp_path):
    if not screen.SCREEN_FILE.exists():
        pytest.skip("the screen file is local, not tracked")
    items = screen.load_screen()
    assert [item["suite"] for item in items] == ["math"] * 48 + ["mcq"] * 96
    changed = tmp_path / "screen.jsonl"
    changed.write_bytes(screen.SCREEN_FILE.read_bytes() + b"{}\n")
    with pytest.raises(ValueError, match="is not the screen"):
        screen.load_screen(changed)
    if (REPO_ROOT / screen.FROZEN_MANIFEST).exists() and (REPO_ROOT / screen.MATH_POOL).exists():
        body, manifest = screen.build_screen(REPO_ROOT)
        assert manifest == json.loads(screen.SCREEN_MANIFEST.read_text(encoding="utf-8"))
        assert body == screen.SCREEN_FILE.read_bytes()


def test_a_smoke_takes_an_even_spread_of_each_suite():
    items = [{"id": f"m{i}", "suite": "math"} for i in range(48)]
    items += [{"id": f"q{i}", "suite": "mcq"} for i in range(96)]
    kept = screen.evenly_spaced(items, qat.SMOKE_SCREEN)
    assert [item["id"] for item in kept] == [f"m{i}" for i in range(0, 48, 6)] + [f"q{i}" for i in range(0, 96, 6)]
    assert screen.evenly_spaced(items, {"math": None, "mcq": None}) == items
    with pytest.raises(ValueError, match="asked for 49"):
        screen.evenly_spaced(items, {"math": 49})


# ---------------------------------------------------------------------------
# The screen: prompts and scoring
# ---------------------------------------------------------------------------

ITEMS = [
    {"id": "m1", "suite": "math", "key": ["deepscaler", 1], "problem": "What is 1 + 1?", "answer": "2"},
    {"id": "m2", "suite": "math", "key": ["deepscaler", 2], "problem": "What is 1/4 + 1/4?", "answer": "\\frac{1}{2}"},
    {"id": "m3", "suite": "math", "key": ["deepscaler", 3], "problem": "What is 2 * 3?", "answer": "6"},
    {"id": "m4", "suite": "math", "key": ["deepscaler", 4], "problem": "What is 9 - 2?", "answer": "7"},
    {"id": "q1", "suite": "mcq", "key": ["mmlu_pro", 1], "category": "law", "question": "Which?",
     "options": ["a", "b", "c"], "answer": "B"},
    {"id": "q2", "suite": "mcq", "key": ["mmlu_pro", 2], "category": "law", "question": "Which one?",
     "options": ["a", "b", "c"], "answer": "C"},
]  # fmt: skip


def completion(text: str, tokens: int = 10, truncated: bool = False) -> dict:
    return {"text": text, "num_tokens": tokens, "truncated": truncated}


def test_screen_prompts_are_the_evaluation_prompts_with_thinking_on():
    math, question = screen.screen_request(ITEMS[0]), screen.screen_request(ITEMS[4])
    assert math.thinking is True and question.thinking is True and screen.SCREEN_THINKING is True
    assert math.messages == [{"role": "user", "content": "What is 1 + 1?\n\nPut your final answer in \\boxed{}."}]
    assert question.messages[0]["content"].startswith("Which?\n\nA. a\nB. b\nC. c\n\nFinish your response with")
    assert screen.SCREEN_MAX_NEW_TOKENS == {"math": 3072, "mcq": 1536} and screen.STOP_TOKEN_IDS == (1, 106, 50)


def test_scoring_is_strict_on_the_boxed_answer_and_the_letter():
    thought = f"{parsing.THOUGHT_START}thought\nworking{parsing.THOUGHT_END}"
    scored = screen.score_screen(ITEMS, [
        completion(thought + "So the sum is \\boxed{2}.<turn|>"),
        completion(thought + "It is \\boxed{0.5}<turn|>"),
        completion(thought + "The product is 6.<turn|>"),
        completion(parsing.THOUGHT_START + "We keep subtracting and", tokens=3072, truncated=True),
        completion(thought + "The answer is (B)<turn|>"),
        completion(thought + "The answer is (A)<turn|>"),
    ])  # fmt: skip
    assert (scored["math_accuracy"], scored["math_correct"]) == (0.5, 2)
    assert scored["boxed_valid_rate"] == 0.5 and scored["mcq_accuracy"] == 0.5
    assert scored["truncation_rate"] == pytest.approx(1 / 6)
    assert scored["truncation_rate_by_suite"] == {"math": 0.25, "mcq": 0.0}
    assert scored["counts"] == {"math": 4, "mcq": 2} and scored["mcq_valid_format_rate"] == 1.0
    assert [row["correct"] for row in scored["items"]["math"]] == [True, True, False, False]
    assert [row["predicted"] for row in scored["items"]["mcq"]] == ["B", "A"]
    assert set(screen.GATE_INPUTS) - {"held_out_loss"} <= set(scored)
    assert qat.gate_inputs(scored, 0.7) == {
        "math_accuracy": 0.5, "mcq_accuracy": 0.5, "boxed_valid_rate": 0.5,
        "truncation_rate": pytest.approx(1 / 6), "held_out_loss": 0.7,
    }  # fmt: skip
    with pytest.raises(ValueError, match="both suites"):
        screen.score_screen(ITEMS[:4], [completion("x")] * 4)
    with pytest.raises(ValueError, match="6 items, 5 completions"):
        screen.score_screen(ITEMS, [completion("x")] * 5)


def test_greedy_generation_keeps_the_order_cuts_at_a_stop_token_and_flags_the_cap():
    class Tokenizer:
        pad_token_id, padding_side = None, "right"

        def __call__(self, prompts, return_tensors=None, padding=False, add_special_tokens=True):
            assert add_special_tokens is False
            if isinstance(prompts, str):
                return {"input_ids": [7] * len(prompts)}
            assert self.padding_side == "left" and padding is True
            width = max(len(prompt) for prompt in prompts)
            rows = [[0] * (width - len(prompt)) + [7] * (len(prompt) - 1) + [len(prompt)] for prompt in prompts]
            return types.SimpleNamespace(to=lambda device: {"input_ids": torch.tensor(rows)})

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(token) for token in ids)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1))
            self.batches = []

        def generate(self, input_ids, max_new_tokens, do_sample, eos_token_id, pad_token_id, use_cache):
            assert do_sample is False and eos_token_id == [1, 106, 50] and pad_token_id == 0 and use_cache is True
            self.batches.append(input_ids.shape[0])
            # A prompt of even length stops after two tokens, an odd one runs to the cap.
            tails = [
                [20 + int(row[-1]), 106] + [0] * (max_new_tokens - 2) if int(row[-1]) % 2 == 0
                else [20 + int(row[-1])] * max_new_tokens
                for row in input_ids
            ]  # fmt: skip
            return torch.cat([input_ids, torch.tensor(tails)], dim=1)

    model = Model()
    answered = screen.generate_greedy(model, Tokenizer(), ["aaaa", "bbb", "cc", "ddddd", "e"], 4, batch_size=2)
    assert model.batches == [2, 2, 1]
    assert [a["text"] for a in answered] == ["24 106", "23 23 23 23", "22 106", "25 25 25 25", "21 21 21 21"]
    assert [a["truncated"] for a in answered] == [False, True, False, True, True]
    assert [a["num_tokens"] for a in answered] == [2, 4, 2, 4, 4]


# ---------------------------------------------------------------------------
# The staged master
# ---------------------------------------------------------------------------


def detached(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def trained_checkpoint(tmp_path: Path, monkeypatch):
    """A checkpoint of the tiny hybrid after one step, its stock model and its start, with ``control`` reading the
    tiny decoder's keys."""
    master, params, pins, _ = start_files(tmp_path)
    start = qat.load_start(master, params, shapes=tiny_shapes(), **pins)
    stock = Tiny(seed=9)
    stock_dir, checkpoint = tmp_path / "stock", tmp_path / "run" / "checkpoint-5"
    stock_dir.mkdir()
    checkpoint.mkdir(parents=True)
    save_file(detached(stock), str(stock_dir / "model.safetensors"))
    model = wrap_w4(stock)
    qat.start_hybrid(model, start, reference_sha256=pins["reference_sha256"])
    train_one_step(model)
    save_file(detached(model), str(checkpoint / "model.safetensors"))
    monkeypatch.setattr(control, "decoder_weight_keys", lambda: [f"{path}.weight" for path in PATHS])
    stage = {"fake_quant_sha256": hybrid_affine.hybrid_snap_sha256(model), "final_step": 5}
    return checkpoint, stage, start, stock_dir, model


def rewrite(checkpoint: Path, change) -> None:
    from safetensors.torch import load_file

    tensors = load_file(str(checkpoint / "model.safetensors"))
    change(tensors)
    save_file(tensors, str(checkpoint / "model.safetensors"))


def test_staged_master_is_the_258_masters_alone_and_fake_quantizes_to_the_runs_digest(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    checkpoint, stage, start, stock_dir, model = trained_checkpoint(tmp_path, monkeypatch)
    work, publish = tmp_path / "work", tmp_path / "publish"
    work.mkdir()
    publish.mkdir()
    facts = qat.stage_master(checkpoint, stage, start, stock_dir, work, publish)
    staged = load_file(str(publish / control.DECODER_MASTER))
    assert sorted(staged) == sorted(f"{path}.weight" for path in PATHS)
    assert all(torch.equal(staged[f"{path}.weight"], model.get_submodule(path).weight) for path in PATHS)
    assert facts["final_snap_sha256"] == stage["fake_quant_sha256"]
    assert facts["decoder_master"]["sha256"] == control._file_sha256(publish / control.DECODER_MASTER)
    assert facts["decoder_master"]["tensors"] == 7 and facts["frozen_tensors_equal_to_stock"] == 1
    assert facts["affine_buffers"] == {"layers_verified": 2, "scales_identical": True, "zero_points_identical": True}
    groups = facts["w4_scale_groups"]
    assert (groups["layers"], groups["groups"]) == (5, 5 * SHAPE[0] * SHAPE[1] // 64)
    assert 0 < groups["groups_changed"] <= groups["groups"] and groups["layers_with_a_changed_group"] == 5
    # What the deployment reads back: the overlay of the staged file is the trained model outside the buffers.
    merged = control.overlay_tensors(load_file(str(stock_dir / "model.safetensors")), staged, sorted(staged))
    assert torch.equal(merged["embed"], model.embed) and len(merged) == 8


GATE_SCALES = f"{AFFINE_PATHS[0]}.affine_scales"


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda t: t.__setitem__(GATE_SCALES, t[GATE_SCALES] * 2), "drift"),
        (lambda t: t.__setitem__(f"{PATHS[0]}.weight", t[f"{PATHS[0]}.weight"] * 2), "the run ended on"),
        (lambda t: t.__setitem__("embed", t["embed"] + 1), "are not the stock ones"),
        (lambda t: t.pop(f"{PATHS[3]}.weight"), "are not in the checkpoint"),
    ],
)
def test_a_checkpoint_that_is_not_the_trained_hybrid_is_not_passed(tmp_path, monkeypatch, change, error):
    checkpoint, stage, start, stock_dir, _ = trained_checkpoint(tmp_path, monkeypatch)
    rewrite(checkpoint, change)
    (tmp_path / "work").mkdir()
    (tmp_path / "publish").mkdir()
    with pytest.raises((ValueError, RuntimeError), match=error):
        qat.stage_master(checkpoint, stage, start, stock_dir, tmp_path / "work", tmp_path / "publish")


def test_screened_checkpoint_is_loaded_over_the_step0_model_and_must_be_frozen_elsewhere(tmp_path, monkeypatch):
    checkpoint, stage, start, _, trained = trained_checkpoint(tmp_path, monkeypatch)
    fresh = wrap_w4(Tiny(seed=9))
    reference = start.binding["affine_params"]["reference_snapped_decoder_linear_sha256"]
    qat.start_hybrid(fresh, start, reference_sha256=reference)
    facts = qat.load_checkpoint_masters(fresh, checkpoint, start)
    assert facts["decoder_masters"] == 7 and facts["frozen_tensors_equal_to_stock"] == 1
    assert hybrid_affine.hybrid_snap_sha256(fresh) == stage["fake_quant_sha256"]
    rewrite(checkpoint, lambda t: t.__setitem__("embed", t["embed"] + 1))
    with pytest.raises(ValueError, match="outside the decoder are not stock's"):
        qat.load_checkpoint_masters(fresh, checkpoint, start)


# ---------------------------------------------------------------------------
# The training job
# ---------------------------------------------------------------------------

SCREENED = {"math_accuracy": 0.5, "mcq_accuracy": 0.4, "boxed_valid_rate": 0.9, "truncation_rate": 0.1,
            "fake_quant_sha256": "a" * 64, "passed": True}  # fmt: skip


def job(tmp_path, monkeypatch, *, stop_at_step=None, paused=None, baseline=None, pause_loss=0.78):
    """``train_job`` with its child processes, the downloads and the staging replaced; returns the report and the
    child commands in order."""
    import huggingface_hub

    pause = stop_at_step or qat.PAUSE_STEP
    calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(qat, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(bundles, "IO_DIR", str(tmp_path / "io"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, local_dir, **k: local_dir)
    monkeypatch.setattr(qat, "load_start", lambda master, params: qat.HybridStart({}, {}, {}, {"master_sha256": "m"}))
    for name in ("master.safetensors", "params.safetensors"):
        (tmp_path / name).write_bytes(b"x")

    def child(command, arguments, out):
        calls.append((command, list(arguments)))
        if command == "screen-job":
            at_pause = paused or {**SCREENED, "math_accuracy": 0.52}
            body = dict(at_pause if "--checkpoint" in arguments else baseline or SCREENED)
        elif "--resume" in arguments:
            end = pause + qat.SMOKE_RESUMED_STEPS if stop_at_step else qat.TOTAL_STEPS
            body = {"final_step": end, "final_checkpoint": str(tmp_path / "work" / "run" / f"checkpoint-{end}"),
                    "eval_losses": [{"step": pause, "eval_loss": pause_loss}, {"step": end, "eval_loss": 0.7}],
                    "gradients": [{"step": pause + 1}], "peak_reserved_bytes": 9, "fake_quant_sha256": "c" * 64,
                    "resumed": {"step": pause, "fake_quant_sha256": "b" * 64}}  # fmt: skip
        else:
            checkpoint = tmp_path / "work" / "run" / f"checkpoint-{pause}"
            checkpoint.mkdir(parents=True)
            body = {"final_step": pause, "final_checkpoint": str(checkpoint),
                    "eval_losses": [{"step": 0, "eval_loss": 0.8}, {"step": pause, "eval_loss": pause_loss}],
                    "gradients": [{"step": 1}], "peak_reserved_bytes": 7, "fake_quant_sha256": "b" * 64}  # fmt: skip
        out.write_text(json.dumps(body), encoding="utf-8")
        return body

    def stage(checkpoint, last, start, stock, work, publish):
        calls.append(("stage_master", [str(checkpoint), last["fake_quant_sha256"]]))
        return {"final_snap_sha256": last["fake_quant_sha256"], "decoder_master": {"sha256": "s" * 64}}

    monkeypatch.setattr(qat, "run_child", child)
    monkeypatch.setattr(qat, "stage_master", stage)
    args = argparse.Namespace(
        dataset="/io/dataset", master=str(tmp_path / "master.safetensors"), set=[], stop_at_step=stop_at_step,
        affine_params=str(tmp_path / "params.safetensors"), publish_dir=str(tmp_path / "published"),
        bucket=None, remote=None,
    )  # fmt: skip
    code = qat.train_job(args)
    report = json.loads((tmp_path / "published" / "train_report.json").read_text(encoding="utf-8"))
    return code, report, calls


def test_job_screens_trains_to_the_pause_gates_and_resumes_from_that_checkpoint(tmp_path, monkeypatch, capsys):
    code, report, calls = job(tmp_path, monkeypatch)
    assert code == 0 and report["passed"] is True and report["smoke"] is False
    assert [command for command, _ in calls] == ["screen-job", "stage-job", "screen-job", "stage-job", "stage_master"]
    checkpoint = str(tmp_path / "work" / "run" / "checkpoint-125")
    first, screened, second = calls[1][1], calls[2][1], calls[3][1]
    assert first[first.index("--stop-at-step") + 1] == "125" and "--resume" not in first
    assert screened[screened.index("--checkpoint") + 1] == checkpoint and "--limit-math" not in screened
    assert second[second.index("--resume") + 1] == checkpoint and "--stop-at-step" not in second
    assert calls[4][1] == [str(tmp_path / "work" / "run" / "checkpoint-250"), "c" * 64]
    assert report["gate"]["decision"] == "continue" and report["gate_applied"] and not report["stopped_by_gate"]
    assert report["gate"]["inputs"]["held_out_loss"] == {"step0": 0.8, "pause": 0.78}
    assert report["gate_constants"]["stop_at_math_accuracy_drop"] == 0.08
    assert report["schedule"] == {"total_steps": 250, "pause_step": 125, "resumed_steps_of_a_smoke": None,
                                  "held_out_loss_steps": [0, 50, 100, 125, 150, 200, 250]}  # fmt: skip
    assert report["final_step"] == 250 and report["final_snap_sha256"] == "c" * 64
    assert report["held_out_loss_by_step"] == {"0": 0.8, "125": 0.78, "250": 0.7}
    assert report["resume"]["step"] == 125 and report["resume"]["held_out_loss_at_pause_after_resume"] == 0.78
    assert report["peak_reserved_bytes"] == 9 and report["step0_fake_quant_sha256"] == "a" * 64
    assert not Path(checkpoint).exists()
    assert {"screen_step0.json", "screen_step125.json", "stage1.json", "stage2.json"} <= {
        path.name for path in (tmp_path / "published").iterdir()
    }
    capsys.readouterr()


def test_job_stopped_by_the_gate_stages_the_pause_checkpoint_and_says_so(tmp_path, monkeypatch, capsys):
    code, report, calls = job(tmp_path, monkeypatch, paused={**SCREENED, "math_accuracy": 0.40})
    assert code == 0 and report["passed"] is True and report["stopped_by_gate"] is True
    assert [command for command, _ in calls] == ["screen-job", "stage-job", "screen-job", "stage_master"]
    assert calls[3][1] == [str(tmp_path / "work" / "run" / "checkpoint-125"), "b" * 64]
    assert report["final_step"] == 125 and report["final_snap_sha256"] == "b" * 64 and "resume" not in report
    assert "math_accuracy fell by 0.1000" in report["gate"]["stop_reasons"][0]
    capsys.readouterr()


def test_job_stops_on_a_held_out_loss_above_step0(tmp_path, monkeypatch, capsys):
    _, report, calls = job(tmp_path, monkeypatch, pause_loss=0.81)
    assert report["stopped_by_gate"] is True and len(calls) == 4
    assert "held_out_loss 0.81 is above step 0's 0.8" in report["gate"]["stop_reasons"][0]
    capsys.readouterr()


def test_job_does_not_train_under_a_screen_that_cannot_gate(tmp_path, monkeypatch, capsys):
    code, report, calls = job(tmp_path, monkeypatch, baseline={**SCREENED, "math_accuracy": 0.1})
    assert code == 1 and report["passed"] is False and [command for command, _ in calls] == ["screen-job"]
    assert "cannot gate the run" in report["error"] and "math accuracy is 0.100" in report["error"]
    capsys.readouterr()


def test_smoke_pauses_early_resumes_two_steps_and_reads_the_gate_without_applying_it(tmp_path, monkeypatch, capsys):
    weak = {**SCREENED, "math_accuracy": 0.1}
    code, report, calls = job(
        tmp_path, monkeypatch, stop_at_step=5, paused={**weak, "math_accuracy": 0.0}, baseline=weak
    )
    assert code == 0 and report["smoke"] is True and report["gate_applied"] is False
    assert report["gate"]["decision"] == "stop" and report["stopped_by_gate"] is False
    assert [command for command, _ in calls] == ["screen-job", "stage-job", "screen-job", "stage-job", "stage_master"]
    limits = ["--max-new-tokens-math", "384", "--max-new-tokens-mcq", "192", "--limit-math", "8", "--limit-mcq", "16"]
    assert calls[0][1][-8:] == limits and calls[2][1][-10:-2] == limits
    first, second = calls[1][1], calls[3][1]
    assert first[first.index("--stop-at-step") + 1] == "5"
    assert second[second.index("--stop-at-step") + 1] == "7" and "--resume" in second
    assert report["final_step"] == 7 and report["schedule"]["pause_step"] == 5
    assert report["screen"]["counts"] == {"math": 8, "mcq": 16} and report["screen"]["step0_problems"]
    capsys.readouterr()


def hub(listings: list[dict[str, int]], calls: list[list[str]]):
    """A stand-in for ``subprocess.run`` on the ``hf`` CLI: each ``ls`` prints the next listing, the last one again
    once they run out."""

    def run(command, **options):
        calls.append(list(command))
        if command[2] != "ls":
            return types.SimpleNamespace(returncode=0, stdout="")
        listing = listings.pop(0) if len(listings) > 1 else listings[0]
        text = "Hint: Use -R\n              2026-12-07 12:57:02  h3_qat_23/train/_inputs/\n" + "".join(
            f"{size:12d}  2026-12-07 13:04:37  h3_qat_23/train/{name}\n" for name, size in listing.items()
        )
        return types.SimpleNamespace(returncode=0, stdout=text)

    return run


def test_published_files_are_confirmed_on_the_hub_and_a_missing_one_is_uploaded_directly(tmp_path):
    files = {"a.json": tmp_path / "a.json", "master.safetensors": tmp_path / "master.safetensors"}
    files["a.json"].write_bytes(b"12345")
    files["master.safetensors"].write_bytes(b"x" * 40)
    calls: list[list[str]] = []
    there = {"a.json": 5, "master.safetensors": 40}
    assert qat.bucket_listing("u/b", "h3_qat_23/train", hub([there], calls)) == there
    assert calls[-1] == ["hf", "buckets", "ls", "u/b/h3_qat_23/train/"]
    facts = qat.confirm_published(files, "u/b", "h3_qat_23/train", run=hub([there], calls), sleep=lambda s: None)
    assert facts == {"files": there, "waited_seconds": 0.0, "uploaded_directly": []}
    # The mount delivers the master late: the job waits for it and uploads nothing itself.
    calls.clear()
    late = hub([{"a.json": 5}, {"a.json": 5, "master.safetensors": 39}, there], calls)
    facts = qat.confirm_published(files, "u/b", "h3_qat_23/train", run=late, sleep=lambda s: None)
    assert facts["waited_seconds"] == 2 * qat.PUBLISH_POLL_SECONDS and facts["uploaded_directly"] == []
    assert all(command[2] == "ls" for command in calls)
    # The mount never delivers it: it is uploaded directly, and a size the Hub still does not list is an error.
    calls.clear()
    polls = int(qat.PUBLISH_WAIT_SECONDS // qat.PUBLISH_POLL_SECONDS) + 2
    lost = hub([{"a.json": 5}] * polls + [there], calls)
    facts = qat.confirm_published(files, "u/b", "h3_qat_23/train", run=lost, sleep=lambda s: None)
    assert facts["uploaded_directly"] == ["master.safetensors"]
    assert ["hf", "buckets", "cp", str(files["master.safetensors"]),
            "hf://buckets/u/b/h3_qat_23/train/master.safetensors"] in calls  # fmt: skip
    with pytest.raises(RuntimeError, match="does not list \\['master.safetensors'\\]"):
        qat.confirm_published(files, "u/b", "h3_qat_23/train", run=hub([{"a.json": 5}], []), sleep=lambda s: None)


def test_the_submitted_job_is_told_its_bucket_so_it_can_confirm_what_it_published():
    plain, named = qat.train_bundle(), qat.train_bundle(bucket="u/b")
    assert "--bucket" not in plain.shell
    assert named.shell == plain.shell + " --bucket u/b --remote h3_qat_23/train"
    assert qat.train_bundle(stop_at_step=5, bucket="u/b").shell.endswith(" --bucket u/b --remote h3_qat_23/smoke")


def test_a_child_that_fails_or_does_not_pass_stops_the_job(tmp_path, monkeypatch):
    def run(command, check):
        Path(command[command.index("--out") + 1]).write_text(json.dumps(outcome), encoding="utf-8")
        return types.SimpleNamespace(returncode=code)

    monkeypatch.setattr(qat.subprocess, "run", run)
    outcome, code = {"passed": True, "final_step": 5}, 0
    assert qat.run_child("stage-job", ["--stock", "s"], tmp_path / "ok.json")["final_step"] == 5
    outcome, code = {"passed": False, "error": "RuntimeError: an affine buffer changed"}, 1
    with pytest.raises(RuntimeError, match="stage-job exited with 1: RuntimeError: an affine buffer changed"):
        qat.run_child("stage-job", [], tmp_path / "failed.json")
    outcome, code = {"passed": False}, 0
    with pytest.raises(RuntimeError, match="exited with 0"):
        qat.run_child("screen-job", [], tmp_path / "unpassed.json")


# ---------------------------------------------------------------------------
# Bundles
# ---------------------------------------------------------------------------


def test_train_bundle_is_one_capped_h200_job_that_stages_one_master():
    bundle = qat.train_bundle()
    assert (bundle.flavor, bundle.image, bundle.cap_dollars) == ("h200", qat.jobs.TRAINER_IMAGE, 5.00)
    assert qat.HF_CAP_DOLLARS == 5.00 and bundle.remote == "h3_qat_23/train" != control.REMOTE_ROOT
    assert bundle.staged_bytes == control.DECODER_MASTER_BYTES == int(7.9e9)
    assert bundles.worst_case_dollars(bundle) == pytest.approx(qat.TRAIN_TIMEOUT_MINUTES * 5.0 / 60)
    assert bundles.worst_case_dollars(bundle) + bundles.worst_case_dollars(qat.train_bundle(stop_at_step=5)) > 5.0
    assert "--master /outputs/conv_w4_23/train/decoder_master.safetensors" in bundle.shell
    assert (
        "--affine-params /outputs/conv_w4_23/wave_c/calibration/affine_params_conv_w4_h3_affine.safetensors"
        in bundle.shell
    )
    assert "--publish-dir /outputs/h3_qat_23/train" in bundle.shell and "--stop-at-step" not in bundle.shell
    assert "scripts/edgethink/h3_qat_23.py train-job" in bundle.shell
    command = bundles.job_command(bundle, "user/bucket")
    assert "--dry-run" in command and "--detach" not in command
    bundles.require_within_cap(bundle, spent_dollars=0.10)
    with pytest.raises(ValueError, match="over the \\$5.00 cap"):
        bundles.require_within_cap(bundle, spent_dollars=1.40)


def test_smoke_bundle_runs_the_same_path_into_its_own_folder():
    smoke = qat.train_bundle(stop_at_step=5)
    assert smoke.remote == "h3_qat_23/smoke"
    assert "--publish-dir /outputs/h3_qat_23/smoke --stop-at-step 5" in smoke.shell
    assert smoke.timeout_minutes == qat.SMOKE_TIMEOUT_MINUTES < qat.TRAIN_TIMEOUT_MINUTES
    assert smoke.staged_bytes == control.DECODER_MASTER_BYTES and smoke.cap_dollars == 5.00
    assert qat.train_bundle(["logging_steps=5"], 5).shell.endswith('--set "logging_steps=5" --stop-at-step 5')
    for step in (0, 249):
        with pytest.raises(ValueError, match="steps to resume"):
            qat.train_bundle(stop_at_step=step)


def local_inputs(tmp_path, monkeypatch) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (tmp_path / "screen.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(control, "DATASET", dataset)
    monkeypatch.setattr(screen, "SCREEN_FILE", tmp_path / "screen.jsonl")
    monkeypatch.setattr(screen, "load_screen", lambda: [])
    monkeypatch.setattr(bundles.jobs, "run_cli", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran a CLI")))
    monkeypatch.setattr(bundles.jobs, "submit_job", lambda *a, **k: (_ for _ in ()).throw(AssertionError("submitted")))


def test_submit_defaults_to_a_dry_run_and_counts_what_was_spent(tmp_path, monkeypatch, capsys):
    local_inputs(tmp_path, monkeypatch)
    assert qat.main(["submit", "--stage", "train", "--bucket", "user/bucket", "--stop-at-step", "5"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["submitted"] is False and "--dry-run" in printed["command"]
    assert printed["worst_case_dollars"] == round(qat.SMOKE_TIMEOUT_MINUTES * 5 / 60, 2)
    assert printed["cap_dollars"] == 5.0
    assert qat.main(["submit", "--stage", "train", "--bucket", "user/bucket", "--spent-dollars", "0.1"]) == 0
    assert json.loads(capsys.readouterr().out)["submitted"] is False
    train = ["submit", "--stage", "train", "--bucket", "user/bucket"]
    assert qat.main([*train, "--spent-dollars", "1.5", "--submit"]) == 2
    assert "over the $5.00 cap" in capsys.readouterr().out


def test_submit_refuses_a_screen_file_that_is_not_the_recorded_one(tmp_path, monkeypatch, capsys):
    local_inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(screen, "load_screen", lambda: (_ for _ in ()).throw(ValueError("is not the screen")))
    assert qat.main(["submit", "--stage", "train", "--bucket", "user/bucket"]) == 2
    assert "is not the screen" in capsys.readouterr().out


def test_deploy_bundle_is_wave_cs_eval_job_on_this_runs_master(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(wave, "job_uploads", lambda *, collect: {"requests_seed0.jsonl": tmp_path / "r.jsonl"})
    bundle, uploads, results = qat.deploy_bundle()
    assert (bundle.flavor, bundle.image, bundle.cap_dollars) == ("rtx-pro-6000", qat.jobs.VLLM_IMAGE, 5.00)
    assert bundle.timeout_minutes == 6 + (3 + 3 + 5 + 8 + 10) and bundle.staged_bytes == 0
    assert bundle.remote == "h3_qat_23/deploy/eval__h3_qat_ple_int8"
    assert "--train-dir /outputs/h3_qat_23/train " in bundle.shell and f"--target {INT8} " in bundle.shell
    assert "--moments-sha256" not in bundle.shell
    assert "--calibration-dir /outputs/conv_w4_23/wave_c/calibration" in bundle.shell
    assert results == ("report.json", f"{INT8}_pack.json", f"{INT8}_reference.json")
    assert list(uploads) == ["requests_seed0.jsonl"]
    assert qat.deploy_bundle(bench_trials=False)[0].timeout_minutes == 25
    with pytest.raises(ValueError, match="not a target of this run's master"):
        qat.deploy_bundle("conv_w4_h3_affine_ple_int8")
    (tmp_path / "r.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(bundles.jobs, "run_cli", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran a CLI")))
    assert qat.main(["submit", "--stage", "deploy", "--bucket", "user/bucket", "--spent-dollars", "3.3"]) == 0
    assert json.loads(capsys.readouterr().out)["worst_case_dollars"] == 1.6
    assert qat.main(["submit", "--stage", "deploy", "--bucket", "user/bucket", "--spent-dollars", "3.5"]) == 2
    assert "over the $5.00 cap" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Deployment of the trained grids
# ---------------------------------------------------------------------------


def test_the_trained_decoder_is_served_exactly_as_the_wave_c_hybrid_is():
    assert wave.QAT_TARGETS == (INT4, INT8) and not set(wave.QAT_TARGETS) & set(wave.TARGETS)
    for ple_mode in ("int8", "int4"):
        ours, theirs = f"h3_qat_ple_{ple_mode}", f"conv_w4_h3_affine_ple_{ple_mode}"
        assert bench.build_quantization_config(ours, bench.load_modules()) == bench.build_quantization_config(
            theirs, bench.load_modules()
        )
        assert bench.theoretical_accounting(ours, bench.load_modules()) == bench.theoretical_accounting(
            theirs, bench.load_modules()
        )
    assert bench.expected_kernel_histogram("h3_qat") == bench.expected_kernel_histogram("conv_w4_h3_affine")
    decoder = bench.DECODERS["h3_qat"]
    assert (decoder.source, decoder.group_size, decoder.affine) == (bench.H3_QAT_MASTER, 32, True)
    assert set(decoder.kind_decoders.values()) == {"h3_qat_w4"} and "gate_proj" not in decoder.kind_decoders
    assert bench.DECODERS["h3_qat_w4"].source == bench.H3_QAT_MASTER
    earlier = [name for name in bench.DECODERS if not name.startswith("h3_qat")]
    assert len(earlier) == 7 and all(bench.DECODERS[name].fixed_affine_sha256 is None for name in earlier)
    assert not wave.needs_moments([INT8]) and wave.needs_moments(["conv_w4_h3_affine_ple_int8"])
    with pytest.raises(ValueError, match="one run serves one master"):
        wave.require_targets("eval", [INT8, "conv_w4_marlin_ple_int4"])


def tiny_modules() -> list[dict[str, object]]:
    return [{"path": path, "quantized": True, "weight_shape": list(SHAPE)} for path in PATHS]


def test_published_parameters_cover_gate_and_up_alone_and_are_pinned_for_the_trained_decoder(tmp_path, monkeypatch):
    _, params, pins, _ = start_files(tmp_path)
    decoder = dataclasses.replace(bench.DECODERS["h3_qat"], fixed_affine_sha256=pins["params_sha256"])
    monkeypatch.setattr(bench, "CONV_W4_H3_AFFINE_DECODER_SHA256", pins["reference_sha256"])
    fixed, binding = bench.load_fixed_affine(params, decoder, tiny_modules())
    assert sorted(fixed) == AFFINE_PATHS and binding["layers"] == 2
    assert bench._verify_pack_inputs(decoder, tmp_path, None, params) == {
        "stock_revision": bench.jobs.MODEL_REVISION, "decoder": bench.H3_QAT_MASTER,
        "affine_params_sha256": pins["params_sha256"],
    }  # fmt: skip
    with pytest.raises(ValueError, match="--affine-params alone"):
        bench._verify_pack_inputs(decoder, tmp_path, None, None)
    with pytest.raises(ValueError, match="--affine-params alone"):
        bench._verify_pack_inputs(decoder, tmp_path, tmp_path / "moments", params)
    with pytest.raises(Exception, match="published affine parameters"):
        bench._verify_pack_inputs(bench.DECODERS["h3_qat"], tmp_path, None, params)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bench.load_fixed_affine(params, bench.DECODERS["h3_qat"], tiny_modules())
    monkeypatch.setattr(bench, "CONV_W4_H3_AFFINE_DECODER_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="calibrated with another snap"):
        bench.load_fixed_affine(params, decoder, tiny_modules())


def unpack_int32(words: torch.Tensor, bits: int, shape: torch.Size) -> torch.Tensor:
    per_word = 32 // bits
    shifts = torch.arange(per_word, dtype=torch.int64) * bits
    unsigned = ((words.to(torch.int64) & 0xFFFFFFFF).unsqueeze(-1) >> shifts) & ((1 << bits) - 1)
    return (unsigned.flatten(1)[:, : shape[1]] - (1 << (bits - 1))).to(torch.int8)


def packed_trained_decoder(tmp_path: Path, monkeypatch) -> tuple[argparse.Namespace, str]:
    """The tiny trained hybrid packed as ``h3_qat``, with ``bench`` pointed at it, and its training digest."""
    master, params, pins, _ = start_files(tmp_path)
    start = qat.load_start(master, params, shapes=tiny_shapes(), **pins)
    model = wrap_w4(Tiny(seed=9))
    qat.start_hybrid(model, start, reference_sha256=pins["reference_sha256"])
    train_one_step(model)
    tensors: dict[str, torch.Tensor] = {}
    for path in PATHS:
        fixed = (start.scales[path], start.zero_points[path]) if path in AFFINE_PATHS else None
        grid = bench.snap_layer("h3_qat", path, model.get_submodule(path).weight.detach(), B1_SPEC, None, fixed)
        rule = bench.DECODERS[bench.layer_decoder("h3_qat", path)]
        packed, exact, _ = bench.pack_layer(
            grid, bench.word_bits("h3_qat", path, B1_SPEC), rule.group_size, ple._pack_int32_fallback, unpack_int32
        )
        assert exact
        tensors.update({f"{path}.{suffix}": tensor for suffix, tensor in packed.items()})
    directory = tmp_path / "packed"
    directory.mkdir()
    save_file(tensors, str(directory / "model.safetensors"))
    groups = {"group_0": {"targets": ["Linear"], "weights": {"num_bits": 3}}}
    (directory / "config.json").write_text(json.dumps({"quantization_config": {"config_groups": groups}}), "utf-8")
    monkeypatch.setattr(bench, "load_modules", tiny_modules)
    monkeypatch.setattr(packed_probe, "_packer", lambda: (ple._pack_int32_fallback, unpack_int32, "test"))
    monkeypatch.setattr(bench, "CONV_W4_H3_AFFINE_DECODER_SHA256", pins["reference_sha256"])
    pinned = dataclasses.replace(bench.DECODERS["h3_qat"], fixed_affine_sha256=pins["params_sha256"])
    monkeypatch.setitem(bench.DECODERS, "h3_qat", pinned)
    args = argparse.Namespace(
        config=INT8, model=str(directory), out=str(tmp_path / "verify.json"), affine_params=params, anchor=None,
        expected_decoder_sha256=hybrid_affine.hybrid_snap_sha256(model),
    )  # fmt: skip
    return args, pins["reference_sha256"]


def test_packed_decoder_must_dequantize_to_the_training_jobs_final_digest(tmp_path, monkeypatch, capsys):
    args, step0 = packed_trained_decoder(tmp_path, monkeypatch)
    assert bench.verify_packed(args) == 0
    report = json.loads(Path(args.out).read_text(encoding="utf-8"))
    assert report["passed"] and report["served_decoder_linear_sha256"] == args.expected_decoder_sha256 != step0
    assert report["layers_on_calibrated_scales_and_zero_points"] == 2 and report["decoder_layers"] == 7
    # The untrained hybrid's digest, or any other, is not this pack.
    args.expected_decoder_sha256 = step0
    with pytest.raises(RuntimeError, match="decoder digest"):
        bench.verify_packed(args)
    assert json.loads(Path(args.out).read_text(encoding="utf-8"))["passed"] is False
    capsys.readouterr()


def test_a_packed_gate_or_up_off_the_published_scales_is_refused(tmp_path, monkeypatch, capsys):
    from safetensors.torch import load_file

    args, _ = packed_trained_decoder(tmp_path, monkeypatch)
    weights = Path(args.model) / "model.safetensors"
    tensors = load_file(str(weights))
    key = f"{AFFINE_PATHS[0]}.weight_zero_point"
    tensors[key] = tensors[key].clone()
    tensors[key].view(-1)[0] ^= 1
    save_file(tensors, str(weights))
    with pytest.raises(RuntimeError, match="1 of 2 layers on the calibrated scales and zero points"):
        bench.verify_packed(args)
    capsys.readouterr()


def test_step_packs_the_trained_decoder_with_the_published_parameters_not_with_moments(tmp_path, monkeypatch):
    commands: list[list[str]] = []

    def child(command, log, timeout):
        commands.append(list(command))
        return {"returncode": 1, "seconds": 0.1, "tail": []}

    monkeypatch.setattr(c3, "_child", child)
    plan = {"moments": None, "affine_params": "/work/params.safetensors"}
    step = dataclasses.asdict(bench.Step(INT8))
    verdict = bench._run_step(
        step, plan, {}, work=tmp_path, out=tmp_path, sources={bench.H3_QAT_MASTER: tmp_path / "source"},
        prompts_file=tmp_path / "p.json", remaining=lambda: 900.0, publish=lambda: None,
    )  # fmt: skip
    assert verdict == "FAILED_AT_PACKING"
    assert commands[0][-2:] == ["--affine-params", "/work/params.safetensors"] and "--moments" not in commands[0]
    assert commands[0][commands[0].index("--source") + 1] == str(tmp_path / "source")


def gate(tmp_path, monkeypatch, body, returncode=0, remaining=900.0):
    commands: list[list[str]] = []

    def child(command, log, timeout):
        commands.append(list(command))
        if body is not None:
            Path(command[command.index("--out") + 1]).write_text(json.dumps(body), encoding="utf-8")
        return {"returncode": returncode, "seconds": 1.0, "tail": []}

    monkeypatch.setattr(c3, "_child", child)
    record: dict = {}
    verdict = wave.check_trained_digest(
        tmp_path / "model", name=INT8, affine_params=tmp_path / "params.safetensors", trained_snap_sha256="f" * 64,
        out=tmp_path, record=record, remaining=lambda: remaining, publish=lambda: None,
    )  # fmt: skip
    return verdict, record, commands


def test_deploy_gate_binds_the_pack_to_the_trained_digest_and_the_published_parameters(tmp_path, monkeypatch):
    verdict, record, commands = gate(tmp_path, monkeypatch, {"passed": True, "model_safetensors_sha256": "c" * 64})
    assert verdict is None and record["reference"]["passed"] is True
    command = commands[0]
    assert command[3:6] == ["verify-packed", "--config", INT8]
    assert command[command.index("--expected-decoder-sha256") + 1] == "f" * 64
    assert command[command.index("--affine-params") + 1] == str(tmp_path / "params.safetensors")
    assert gate(tmp_path, monkeypatch, {"passed": False}, returncode=1)[0] == "FAILED_AT_REFERENCE"
    assert gate(tmp_path, monkeypatch, {"passed": True}, returncode=1)[0] == "FAILED_AT_REFERENCE"
    verdict, _, commands = gate(tmp_path, monkeypatch, {"passed": True}, remaining=10.0)
    assert verdict == "SKIPPED_BUDGET" and commands == []


def test_deploy_job_reads_this_runs_master_and_gates_on_its_digest_without_moments(tmp_path, monkeypatch):
    train = tmp_path / "train"
    train.mkdir()
    trained = {"passed": True, "final_snap_sha256": "f" * 64, "final_step": 250, "stopped_by_gate": False,
               "decoder_master": {"sha256": "5" * 64, "bytes": 6}}  # fmt: skip
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    (calibration / wave.AFFINE_PARAMS_FILE).write_bytes(b"params")
    monkeypatch.setattr(wave, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(bundles, "IO_DIR", str(tmp_path / "io"))
    (tmp_path / "io").mkdir()
    (tmp_path / "io" / "sanity.json").write_text("[]", encoding="utf-8")
    (tmp_path / "work").mkdir()
    source = tmp_path / "work" / "source"
    monkeypatch.setattr(control, "overlay_source", lambda train_dir, work: (source, trained))
    monkeypatch.setattr(c3, "_prepare_prompts_bundle", lambda requests, out: out / "prompts_probe.json")
    monkeypatch.setattr(wave, "collect_moments", lambda *a, **k: (_ for _ in ()).throw(AssertionError("moments")))
    seen: list[dict] = []

    def run_step(step, plan, record, *, sources, after_pack, publish, **kwargs):
        seen.append({"plan": plan, "sources": dict(sources), "gate": after_pack})
        assert Path(plan["affine_params"]).read_bytes() == b"params"
        record["reference"] = {"model_safetensors_sha256": "c" * 64, "expected_decoder_linear_sha256": "f" * 64,
                               "affine_params": {"sha256": "e" * 64, "bytes": 6}}  # fmt: skip
        return "COMPLETED"

    monkeypatch.setattr(bench, "_run_step", run_step)
    args = argparse.Namespace(
        stage="eval", target=[INT8], train_dir=str(train), no_bench=False, calibration_dir=str(calibration),
        publish_dir=str(tmp_path / "published"), budget_seconds=1980.0, moments_sha256=None, eval_seed=[],
    )  # fmt: skip
    assert wave.run_job(args) == 0
    report = json.loads((tmp_path / "published" / "report.json").read_text(encoding="utf-8"))
    assert report["passed"] and "moments" not in report
    assert report["master"]["trained_snap_sha256"] == "f" * 64 and report["master"]["final_step"] == 250
    assert report["master"]["stopped_by_gate"] is False
    assert seen[0]["sources"] == {bench.H3_QAT_MASTER: source} and seen[0]["plan"]["moments"] is None
    import inspect

    raw_gate = seen[0]["gate"]
    gate_fn = (
        inspect.signature(raw_gate).parameters["_gate"].default
        if getattr(raw_gate, "__name__", "") == "after_pack_hook"
        else raw_gate
    )
    assert gate_fn.func is wave.check_trained_digest
    assert gate_fn.keywords["trained_snap_sha256"] == "f" * 64
    evidence = report["evidence"][INT8]
    assert evidence["reference_decoder_linear_sha256"] == "f" * 64 and evidence["affine_params_sha256"] == "e" * 64
    assert evidence["moments_sha256"] is None
    assert not (tmp_path / "work" / wave.AFFINE_PARAMS_FILE).exists()


def test_fresh_retraining_hash_overrides_are_optional_and_forwarded(monkeypatch, tmp_path):
    """Default calls stay backward-compatible; explicit SHA-256 overrides forward cleanly to train_bundle and load_start."""
    default_bundle = qat.train_bundle(stop_at_step=5, bucket="u/b")
    assert "--master-sha256" not in default_bundle.shell
    assert "--affine-params-sha256" not in default_bundle.shell
    assert "--step0-sha256" not in default_bundle.shell

    custom = qat.train_bundle(
        bucket="u/b",
        master_sha256="1" * 64,
        affine_params_sha256="2" * 64,
        step0_sha256="3" * 64,
    )
    assert f"--master-sha256 {'1' * 64}" in custom.shell
    assert f"--affine-params-sha256 {'2' * 64}" in custom.shell
    assert f"--step0-sha256 {'3' * 64}" in custom.shell

    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def spy_load_start(*a, **kw):
        calls.append((a, kw))
        return qat.HybridStart({}, {}, {}, {})

    monkeypatch.setattr(qat, "load_start", spy_load_start)
    qat._load_start_from_args(
        tmp_path / "m.safetensors",
        tmp_path / "p.safetensors",
        argparse.Namespace(master_sha256=None, affine_params_sha256=None, step0_sha256=None),
    )
    assert calls[-1][1] == {}

    qat._load_start_from_args(
        tmp_path / "m.safetensors",
        tmp_path / "p.safetensors",
        argparse.Namespace(master_sha256="1" * 64, affine_params_sha256="2" * 64, step0_sha256="3" * 64),
    )
    assert calls[-1][1] == {
        "master_sha256": "1" * 64,
        "params_sha256": "2" * 64,
        "reference_sha256": "3" * 64,
    }

    # Malformed or empty overrides must fail closed so integrity checks can never be bypassed
    for bad in ("", "skip", "1234", "g" * 64):
        with pytest.raises(ValueError, match="64-character"):
            qat.train_bundle(bucket="u/b", master_sha256=bad)
        with pytest.raises(ValueError, match="64-character"):
            qat._load_start_from_args(
                tmp_path / "m.safetensors",
                tmp_path / "p.safetensors",
                argparse.Namespace(master_sha256=bad, affine_params_sha256=None, step0_sha256=None),
            )


def test_reconstruct_screen_from_manifest_verifies_digests_without_logs_22f(tmp_path, monkeypatch):
    import hashlib
    import pyarrow as pa
    import pyarrow.parquet as pq

    deep_path = tmp_path / "deepscaler.json"
    deep_path.write_text(json.dumps([{"problem": "Compute 2+2.", "answer": "4"}]), encoding="utf-8")
    mmlu_path = tmp_path / "mmlu.parquet"
    pq.write_table(
        pa.Table.from_pylist([{"question_id": 7, "category": "Physics", "question": "Unit of force?", "options": ["N", "J"], "answer": "A"}]),
        mmlu_path,
    )
    expected_items = [
        {"id": "h3qat_screen/math/0", "suite": "math", "key": ["deepscaler", 0], "problem": "Compute 2+2.", "answer": "4"},
        {
            "id": "h3qat_screen/mcq/7",
            "suite": "mcq",
            "key": ["mmlu_pro", 7],
            "category": "physics",
            "question": "Unit of force?",
            "options": ["N", "J"],
            "answer": "A",
        },
    ]
    body = screen.serialize(expected_items)
    manifest_path = tmp_path / "screen_manifest.json"
    manifest_path.write_text(
        json.dumps({"ids": [it["id"] for it in expected_items], "sha256": hashlib.sha256(body).hexdigest()}),
        encoding="utf-8",
    )
    monkeypatch.setattr(screen, "DEEPSCALER_FILE_SHA256", screen._file_sha256(deep_path))
    monkeypatch.setattr(screen, "MMLU_PRO_FILE_SHA256", screen._file_sha256(mmlu_path))

    def fake_download(repo_id, filename, **kwargs):
        assert kwargs.get("token") is False
        return str(deep_path if "DeepScaleR" in repo_id else mmlu_path)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    out_file = tmp_path / "rebuilt_screen.jsonl"
    rep = screen.reconstruct_screen_from_manifest(out_file, manifest_path=manifest_path, anonymous=True)
    assert rep["verified_against_manifest"] is True
    assert rep["rows"] == 2 and out_file.read_bytes() == body
