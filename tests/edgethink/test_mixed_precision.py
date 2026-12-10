"""CPU tests of mixed precision by module kind: sizes from the module manifest, bit widths on a toy model, and
the snapped diagnostic checkpoint of a toy set of master weights."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from quantization import compute_effective_bpw, decoder_linear_bpw, mixed_precision, ste_quantize
from quantization.mixed_precision import (
    CALIBRATIONS,
    DIAGNOSTIC_GROUP_SIZES,
    KIND_GROUPS,
    MOMENT_SUFFIX,
    MSE_CLIP_FACTORS,
    apply_bits_by_kind,
    clip_factor_indices,
    load_channel_weights,
    load_clip_factors,
    measure_snap_error,
    module_kind,
    packed_bpw,
    plan_mixed_precision,
    resolve_bits_by_kind,
    resolve_calibration_by_kind,
    snap_checkpoint_by_kind,
    snap_on_grid,
    snap_weight_at_factors,
    snap_weight_clipped,
    summarize_calibration,
    summarize_snap_error,
    validate_diagnostic_grid,
)
from quantization.ste import (
    SCALE_CLAMP_MIN,
    SUPPORTED_GROUP_SIZES,
    TARGET_MODULES,
    SnappedLinear,
    SnappedWeight,
    STEQuantizedLinear,
    quantization_levels,
    snap_weight,
)
from quantization.wrap import wrap_decoder_linears

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import launcher_common as common  # noqa: E402
import snap_by_kind  # noqa: E402

MANIFEST = json.loads((REPO_ROOT / "manifests" / "gemma4_module_manifest.json").read_text(encoding="utf-8"))
SUMMARY = MANIFEST["summary"]
FROZEN = {
    "text_frozen_params": SUMMARY["text_frozen_params"],
    "multimodal_frozen_params": SUMMARY["multimodal_frozen_params"],
}
ACTIVE = {"default_bits": common.QUANTIZER["bits"], "group_size": common.QUANTIZER["group_size"]}
# The only scripts that may reach the helper: the diagnostic snap, its sweep, the sweep's report, the size audit
# and the jobs of the precision diagnostics, which snap to the active grid through the diagnostic snap.
DIAGNOSTIC_SCRIPTS = (
    "snap_by_kind.py", "hf_jobs_snap_sweep.py", "snap_sweep_report.py", "precision_audit.py",
    "hf_jobs_pcd_diagnostics.py", "activation_moments.py", "hf_jobs_act_calibration.py",
    "fixed_clip_health.py", "resume_parity.py", "packed_probe.py", "w3_rep_screen.py",
    "humming_int3_probe_21c1.py", "pregate_21b2.py", "train_qad_21b2.py", "qep_21q.py",
    "affine_sft.py", "cpdi_feasibility.py",
)  # fmt: skip
TARGET_PATHS = [module["path"] for module in MANIFEST["modules"] if module["quantized"]]


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.mlp = nn.Module()
        for kind in KIND_GROUPS["attention"]:
            setattr(self.self_attn, kind, nn.Linear(64, 64, bias=False))
        self.mlp.gate_proj = nn.Linear(64, 128, bias=False)
        self.mlp.up_proj = nn.Linear(64, 128, bias=False)
        self.mlp.down_proj = nn.Linear(128, 64, bias=False)


class _Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Block(), _Block()])
        self.head = nn.Linear(64, 8)


def test_the_groups_cover_every_target_kind_once():
    grouped = [kind for kinds in KIND_GROUPS.values() for kind in kinds]
    assert sorted(grouped) == sorted(TARGET_MODULES)
    assert module_kind("model.language_model.layers.3.mlp.down_proj") == "down_proj"


def test_an_assignment_names_kinds_or_groups_and_everything_else_keeps_the_default():
    assert resolve_bits_by_kind({}, 3) == {kind: 3 for kind in TARGET_MODULES}
    bits = resolve_bits_by_kind({"o_proj": 4, "down_proj": 4}, 3)
    assert [kind for kind, width in bits.items() if width == 4] == ["o_proj", "down_proj"]
    attention = resolve_bits_by_kind({"attention": 4}, 3)
    assert {kind for kind, width in attention.items() if width == 4} == set(KIND_GROUPS["attention"])
    assert resolve_bits_by_kind({"attention": 4, "q_proj": 4}, 3) == attention  # said twice, the same width
    with pytest.raises(ValueError, match="q_proj is given 4 bits and 3 bits"):
        resolve_bits_by_kind({"attention": 4, "q_proj": 3}, 3)
    with pytest.raises(ValueError, match="not a module kind or a group"):
        resolve_bits_by_kind({"lm_head": 4}, 3)
    for bad in ({"o_proj": 2}, {"o_proj": 8}):
        with pytest.raises(ValueError, match="bits must be one of"):
            resolve_bits_by_kind(bad, 3)
    with pytest.raises(ValueError, match="bits must be one of"):
        resolve_bits_by_kind({}, 5)


def test_a_calibration_assignment_names_kinds_or_groups_and_everything_else_keeps_the_default():
    assert resolve_calibration_by_kind({}) == {kind: "rtn" for kind in TARGET_MODULES}
    assert resolve_calibration_by_kind({}, "mse") == {kind: "mse" for kind in TARGET_MODULES}
    clipped = resolve_calibration_by_kind({"gate_proj": "mse", "up_proj": "mse"})
    assert list(clipped) == list(TARGET_MODULES)
    assert [kind for kind, calibration in clipped.items() if calibration == "mse"] == ["gate_proj", "up_proj"]
    # The same split said the other way round: the default is what the unnamed kinds get.
    assert resolve_calibration_by_kind({"attention": "rtn", "down_proj": "rtn"}, "mse") == clipped
    mlp = resolve_calibration_by_kind({"mlp": "mse"})
    assert {kind for kind, calibration in mlp.items() if calibration == "mse"} == set(KIND_GROUPS["mlp"])
    assert resolve_calibration_by_kind({"mlp": "mse", "up_proj": "mse"}) == mlp   # said twice, the same calibration
    with pytest.raises(ValueError, match="up_proj is given mse and rtn"):
        resolve_calibration_by_kind({"mlp": "mse", "up_proj": "rtn"})
    with pytest.raises(ValueError, match="not a module kind or a group"):
        resolve_calibration_by_kind({"lm_head": "mse"})
    with pytest.raises(ValueError, match="calibration must be one of .* got 'gptq'"):
        resolve_calibration_by_kind({"gate_proj": "gptq"})
    with pytest.raises(ValueError, match="calibration must be one of .* got 'gptq'"):
        resolve_calibration_by_kind({}, "gptq")


def test_an_empty_assignment_is_the_active_grid_to_the_byte():
    plan = plan_mixed_precision(MANIFEST["modules"], {}, **ACTIVE, **FROZEN)
    counts = (SUMMARY["decoder_linear_params"], SUMMARY["text_frozen_params"], SUMMARY["multimodal_frozen_params"])
    uniform = compute_effective_bpw(*counts, bits=ACTIVE["default_bits"], group_size=ACTIVE["group_size"])
    for scope in ("decoder_linear", "text_only", "multimodal"):
        assert plan[scope]["params"] == uniform[scope]["params"]
        assert plan[scope]["bytes"] == uniform[scope]["bytes"]
        assert plan[scope]["bpw"] == pytest.approx(uniform[scope]["bpw"])
        assert plan[scope] == plan["uniform"][scope]
    assert plan["added_bytes"] == 0 and plan["decoder_linear"]["bpw"] == 3.25
    assert sum(kind["layers"] for kind in plan["kinds"].values()) == SUMMARY["num_quantized_modules"] == 258
    assert sum(kind["params"] for kind in plan["kinds"].values()) == SUMMARY["decoder_linear_params"]
    assert sum(kind["share_of_decoder_linear_params"] for kind in plan["kinds"].values()) == pytest.approx(1.0)


def test_one_more_bit_on_some_kinds_costs_one_bit_per_weight_of_those_kinds():
    plan = plan_mixed_precision(MANIFEST["modules"], {"o_proj": 4, "down_proj": 4}, **ACTIVE, **FROZEN)
    raised = plan["kinds"]["o_proj"]["params"] + plan["kinds"]["down_proj"]["params"]
    assert plan["added_bytes"] == raised // 8
    assert plan["kinds"]["o_proj"]["bpw"] == 4.25 and plan["kinds"]["q_proj"]["bpw"] == 3.25
    total = SUMMARY["decoder_linear_params"]
    assert plan["decoder_linear"]["bpw"] == pytest.approx(3.25 + raised / total)
    assert plan["uniform"]["decoder_linear"]["bpw"] == 3.25
    assert plan["multimodal"]["bytes"] - plan["uniform"]["multimodal"]["bytes"] == plan["added_bytes"]

    everything = plan_mixed_precision(MANIFEST["modules"], {"attention": 4, "mlp": 4}, **ACTIVE, **FROZEN)
    four_bit = compute_effective_bpw(total, bits=4, group_size=ACTIVE["group_size"])
    assert everything["decoder_linear"]["bytes"] == four_bit["decoder_linear"]["bytes"]
    assert everything["decoder_linear"]["bpw"] == 4.25

    with pytest.raises(ValueError, match="lists no quantized module"):
        plan_mixed_precision([{"path": "a.q_proj", "param_count": 64, "quantized": False}], {}, **ACTIVE)
    with pytest.raises(ValueError, match="not a known module kind"):
        plan_mixed_precision([{"path": "a.fc", "param_count": 64, "quantized": True}], {}, **ACTIVE)
    with pytest.raises(ValueError, match="do not tile"):
        plan_mixed_precision([{"path": "a.q_proj", "param_count": 65, "quantized": True}], {}, **ACTIVE)


def test_bits_are_set_on_the_named_kinds_of_a_wrapped_model_and_nothing_else_changes():
    torch.manual_seed(0)
    model = _Toy()
    with pytest.raises(ValueError, match="wrap it first"):
        apply_bits_by_kind(model, {"o_proj": 4})
    wrap_decoder_linears(model, bits=3, group_size=64)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    sample = torch.randn(2, 64)
    plain = model.layers[0].self_attn.o_proj(sample)

    counts = apply_bits_by_kind(model, {"o_proj": 4, "down_proj": 4})
    assert counts == {"3": 10, "4": 4}
    wrapped = {name: module for name, module in model.named_modules() if isinstance(module, STEQuantizedLinear)}
    assert len(wrapped) == 14 and not isinstance(model.head, STEQuantizedLinear)
    for name, module in wrapped.items():
        assert module.bits == (4 if module_kind(name) in ("o_proj", "down_proj") else 3) and module.group_size == 64
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter, before[name])                           # no master weight moved

    # The raised layers run on the 15-level grid, the others still on the 7-level one.
    o_proj, q_proj = model.layers[0].self_attn.o_proj, model.layers[0].self_attn.q_proj
    assert int(o_proj.snap_to_grid().codes.abs().max()) == quantization_levels(4)[1] == 7
    assert int(q_proj.snap_to_grid().codes.abs().max()) == quantization_levels(3)[1] == 3
    finer = (o_proj(sample) - sample @ o_proj.weight.T).abs().mean()
    coarser = (plain - sample @ o_proj.weight.T).abs().mean()
    assert finer < coarser                                                    # more bits, closer to the master weight

    # Unnamed kinds keep their width unless a default is given.
    assert apply_bits_by_kind(model, {"attention": 4}) == {"3": 4, "4": 10}
    assert apply_bits_by_kind(model, {}, default_bits=3) == {"3": 14}
    model.layers[0].odd = STEQuantizedLinear(torch.zeros(64, 64), group_size=64)
    with pytest.raises(ValueError, match="unknown kinds: .'odd'."):
        apply_bits_by_kind(model, {"o_proj": 4})


def test_the_locked_grid_is_not_what_this_helper_changes():
    assert common.QUANTIZER == {
        "bits": 3, "group_size": 64, "allowed_target_prefixes": ["model.language_model"],
        "expected_wrapped_linears": 258,
    }  # fmt: skip
    for script in sorted(SCRIPTS.glob("*.py")):
        text = script.read_text(encoding="utf-8")
        if script.name not in DIAGNOSTIC_SCRIPTS:
            assert "mixed_precision" not in text and "snap_by_kind" not in text, script.name
    for recipe in sorted((REPO_ROOT / "configs" / "edgethink" / "recipes").glob("*.yaml")):
        assert "mixed_precision" not in recipe.read_text(encoding="utf-8"), recipe.name


def _bits(tensor: torch.Tensor) -> bytes:
    return tensor.reshape(-1).view(torch.uint8).numpy().tobytes()


def _toy_master(directory: Path, paths=None) -> dict[str, torch.Tensor]:
    """Two weight files of BF16 master weights for the decoder linears at toy sizes, with tensors that are no
    target beside them, and the files a checkpoint directory carries."""
    torch.manual_seed(7)
    paths = TARGET_PATHS if paths is None else paths
    tensors = {f"{path}.weight": torch.randn(4, 128).to(torch.bfloat16) for path in paths}
    tensors["model.vision_tower.encoder.layers.0.self_attn.q_proj.weight"] = torch.randn(4, 128).to(torch.bfloat16)
    tensors["model.language_model.embed_tokens.weight"] = torch.randn(9, 5).to(torch.bfloat16)
    tensors["model.language_model.norm.weight"] = torch.randn(64, dtype=torch.float32)
    tensors["position_ids"] = torch.arange(6)
    names = sorted(tensors)
    directory.mkdir(parents=True)
    save_file({name: tensors[name] for name in names[::2]}, str(directory / "model-00001-of-00002.safetensors"),
              metadata={"format": "pt"})
    save_file({name: tensors[name] for name in names[1::2]}, str(directory / "model-00002-of-00002.safetensors"),
              metadata={"format": "pt"})
    (directory / "config.json").write_text('{"model_type": "toy"}', encoding="utf-8")
    (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
    (directory / "optimizer.pt").write_bytes(b"training state")
    (directory / "rng_state.pth").write_bytes(b"training state")
    return tensors


def _read(directory: Path) -> dict[str, torch.Tensor]:
    return {key: value for file in sorted(directory.glob("*.safetensors")) for key, value in load_file(file).items()}


def test_a_checkpoint_is_snapped_kind_by_kind_and_every_other_tensor_is_written_as_read(tmp_path):
    master = _toy_master(tmp_path / "master")
    report = snap_checkpoint_by_kind(
        tmp_path / "master", tmp_path / "out", TARGET_PATHS, {"attention": 4}, default_bits=3, group_size=64
    )
    written = _read(tmp_path / "out")
    assert sorted(written) == sorted(master)
    for key, weight in master.items():
        path = key.removesuffix(".weight")
        if path not in TARGET_PATHS:
            assert _bits(written[key]) == _bits(weight) and written[key].dtype == weight.dtype, key
            continue
        bits = 4 if module_kind(path) in KIND_GROUPS["attention"] else 3
        expected = snap_weight(weight, bits, 64)
        assert _bits(written[key]) == _bits(expected.snapped_weight), key   # the quantizer's own snapped weight
        layer = STEQuantizedLinear(weight.clone(), bits=bits, group_size=64)
        assert torch.equal(written[key], layer.snap_to_grid().snapped_weight)   # what the wrapped model exports
        groups = written[key].float().unflatten(1, (-1, 64))
        assert max(len(group.unique()) for row in groups for group in row) <= 2 ** bits - 1
        assert int(expected.codes.abs().max()) == quantization_levels(bits)[1]
        assert not torch.equal(written[key], weight)

    attention = sum(module_kind(path) in KIND_GROUPS["attention"] for path in TARGET_PATHS)
    assert report["snapped_layers"] == report["changed_by_snapping"] == 258
    assert report["layers_by_bits"] == {"4": attention, "3": 258 - attention} and attention == 132
    assert report["tensors"] == 262 and report["tensors_written_as_read"] == 4
    assert report["bits_by_kind"]["o_proj"] == 4 and report["bits_by_kind"]["down_proj"] == 3
    assert json.loads((tmp_path / "out" / "snap_report.json").read_text(encoding="utf-8")) == report
    # The files beside the weights come along; training state does not. Shard names and metadata are kept.
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [
        "config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "snap_report.json",
        "tokenizer.json",
    ]  # fmt: skip
    with safe_open(str(tmp_path / "out" / "model-00001-of-00002.safetensors"), framework="pt") as handle:
        assert handle.metadata() == {"format": "pt"}
    # The source is not written to.
    assert all(_bits(value) == _bits(master[key]) for key, value in _read(tmp_path / "master").items())

    # More bits, closer to the master weights.
    snap_checkpoint_by_kind(tmp_path / "master", tmp_path / "w4", TARGET_PATHS, {"attention": 4, "mlp": 4},
                            default_bits=3, group_size=64)
    snap_checkpoint_by_kind(tmp_path / "master", tmp_path / "w3", TARGET_PATHS, {}, default_bits=3, group_size=64)
    w3, w4 = _read(tmp_path / "w3"), _read(tmp_path / "w4")

    def error(snapped):
        return sum(float((snapped[f"{p}.weight"].float() - master[f"{p}.weight"].float()).abs().sum())
                   for p in TARGET_PATHS)

    assert error(w4) < 0.6 * error(w3)


def test_the_snap_refuses_a_checkpoint_that_is_not_what_it_expects(tmp_path, monkeypatch):
    master = _toy_master(tmp_path / "master")
    arguments = {"default_bits": 3, "group_size": 64}
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "model.safetensors").write_bytes(b"")
    with pytest.raises(ValueError, match="is not empty"):
        snap_checkpoint_by_kind(tmp_path / "master", tmp_path / "taken", TARGET_PATHS, {}, **arguments)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="holds no .safetensors file"):
        snap_checkpoint_by_kind(tmp_path / "empty", tmp_path / "a", TARGET_PATHS, {}, **arguments)
    with pytest.raises(ValueError, match="1 decoder linears are in no weight file"):
        snap_checkpoint_by_kind(
            tmp_path / "master", tmp_path / "b", [*TARGET_PATHS, "model.language_model.layers.99.mlp.up_proj"], {},
            **arguments,
        )
    assert not (tmp_path / "b").exists()                                    # refused before anything is written
    with pytest.raises(ValueError, match="unknown module kinds: .'embed_tokens'."):
        snap_checkpoint_by_kind(
            tmp_path / "master", tmp_path / "c", ["model.language_model.embed_tokens"], {}, **arguments
        )
    with pytest.raises(ValueError, match="not a module kind or a group"):
        snap_checkpoint_by_kind(tmp_path / "master", tmp_path / "d", TARGET_PATHS, {"lm_head": 4}, **arguments)

    first = f"{TARGET_PATHS[0]}.weight"
    for name, tensor, message in (
        ("float32", master[first].float(), "expected a 2-D bfloat16 master weight, got torch.float32"),
        ("ragged", torch.zeros(4, 100, dtype=torch.bfloat16), "not divisible"),
    ):
        source = tmp_path / name
        source.mkdir()
        save_file({first: tensor}, str(source / "model.safetensors"))
        with pytest.raises((ValueError, AssertionError), match=message):
            snap_checkpoint_by_kind(source, tmp_path / f"{name}_out", TARGET_PATHS[:1], {}, **arguments)
    twice = tmp_path / "twice"
    twice.mkdir()
    for file in ("a.safetensors", "b.safetensors"):
        save_file({first: master[first]}, str(twice / file))
    with pytest.raises(ValueError, match="is in two weight files"):
        snap_checkpoint_by_kind(twice, tmp_path / "twice_out", TARGET_PATHS[:1], {}, **arguments)

    # A result that is off its grid is not written: here a quantizer that returns a code of 4 on the W3 grid.
    def off_grid(weight, bits, group_size):
        good = snap_weight(weight, bits, group_size)
        codes = good.codes.clone()
        codes[0, 0] = 4
        return SnappedWeight(codes, good.scales, good.snapped_weight, bits, group_size)

    monkeypatch.setattr(mixed_precision, "snap_weight", off_grid)
    with pytest.raises(ValueError, match="off the W3 grid: largest code 4"):
        snap_on_grid(master[first], 3, 64)
    with pytest.raises(ValueError, match="_proj.weight: off the W3 grid"):   # the error names the tensor
        snap_checkpoint_by_kind(tmp_path / "master", tmp_path / "e", TARGET_PATHS, {}, **arguments)

    # More distinct values in a group than the grid has levels is refused too.
    def too_many_values(weight, bits, group_size):
        good = snap_weight(weight, bits, group_size)
        return SnappedWeight(good.codes, good.scales, weight, bits, group_size)   # the unsnapped weight

    monkeypatch.setattr(mixed_precision, "snap_weight", too_many_values)
    with pytest.raises(ValueError, match="distinct values in a group"):
        snap_on_grid(master[first], 3, 64)


def test_the_command_line_snaps_the_258_layers_of_the_manifest_and_reports_the_packed_size(tmp_path, capsys):
    _toy_master(tmp_path / "master")
    assert snap_by_kind.parse_bits(["attention=4", "down_proj=4"]) == {"attention": 4, "down_proj": 4}
    for bad in (["o_proj"], ["o_proj=four"], ["=4"], ["o_proj=4", "o_proj=3"]):
        with pytest.raises(ValueError):
            snap_by_kind.parse_bits(bad)

    out = tmp_path / "snapped"
    code = snap_by_kind.main(
        ["--source", str(tmp_path / "master"), "--out", str(out), "--bits", "o_proj=4", "down_proj=4",
         "--device", "cpu"]
    )  # fmt: skip
    assert code == 0 and "snapped to" in capsys.readouterr().out
    report = json.loads((out / "snap_report.json").read_text(encoding="utf-8"))
    assert report["snapped_layers"] == 258 and report["layers_by_bits"] == {"3": 174, "4": 84}
    assert report["default_bits"] == 3 and report["group_size"] == 64 and report["device"] == "cpu"
    # The sizes are the full model's, from the module manifest: the assignment the manifest records.
    assert report["effective_bpw_decoder_linear"] == pytest.approx(3.599056603773585)
    assert report["added_packed_bytes"] == 169_738_240

    # A manifest that does not list the quantizer's 258 layers, and a failed snap, write nothing and exit 1.
    short = tmp_path / "short.json"
    modules = [module for module in MANIFEST["modules"] if module["path"] != TARGET_PATHS[0]]
    short.write_text(json.dumps({"modules": modules}), encoding="utf-8")
    arguments = ["--source", str(tmp_path / "master"), "--device", "cpu"]
    assert snap_by_kind.main([*arguments, "--out", str(tmp_path / "x"), "--module-manifest", str(short)]) == 1
    assert "lists 257 decoder linears" in capsys.readouterr().out and not (tmp_path / "x").exists()
    assert snap_by_kind.main([*arguments, "--out", str(tmp_path / "y"), "--bits", "lm_head=4"]) == 1
    assert "NOT snapped" in capsys.readouterr().out


def _weights(seed: int, shape=(12, 256)) -> dict[str, torch.Tensor]:
    """BF16 master weights at the scale of a decoder linear: Gaussian, and heavy-tailed with an outlier per row."""
    generator = torch.Generator().manual_seed(seed)
    normal = 0.02 * torch.randn(shape, generator=generator)
    heavy = 0.02 * torch.randn(shape, generator=generator) / torch.rand(shape, generator=generator).clamp_min(0.05)
    heavy[:, 0] *= 20.0
    return {"normal": normal.to(torch.bfloat16), "heavy_tailed": heavy.to(torch.bfloat16)}


def _reference_search(weight: torch.Tensor, bits: int, group_size: int, factors=MSE_CLIP_FACTORS):
    """The clipping search written group by group: codes, scales, snapped weight and the factor each group took."""
    q_max = quantization_levels(bits)[1]
    codes = torch.zeros(weight.shape, dtype=torch.int8)
    snapped = torch.zeros(weight.shape, dtype=torch.bfloat16)
    scales = torch.zeros((weight.shape[0], weight.shape[1] // group_size), dtype=torch.bfloat16)
    taken = {}
    for row in range(weight.shape[0]):
        for group in range(weight.shape[1] // group_size):
            columns = slice(group * group_size, (group + 1) * group_size)
            block = weight[row, columns].to(torch.float32)
            best = None
            for factor in sorted(factors):                      # ascending, `<=` keeps the larger factor on a tie
                scale = (factor * block.abs().max() / q_max).clamp_min(SCALE_CLAMP_MIN).to(torch.bfloat16)
                code = torch.round(block / scale.to(torch.float32)).clamp(-q_max, q_max).to(torch.int8)
                value = code.to(torch.bfloat16) * scale
                error = float((value.to(torch.float32) - block).square().sum())
                if best is None or error <= best[0]:
                    best = (error, factor, scale, code, value)
            _, factor, scales[row, group], codes[row, columns], snapped[row, columns] = best
            taken[(row, group)] = factor
    return codes, scales, snapped, taken


def _group_errors(snapped: torch.Tensor, weight: torch.Tensor, group_size: int) -> torch.Tensor:
    return (snapped.float() - weight.float()).square().unflatten(1, (-1, group_size)).sum(dim=-1)


def test_the_diagnostic_grid_adds_group_size_32_and_the_quantizer_still_refuses_it():
    assert SUPPORTED_GROUP_SIZES == (128, 64) and DIAGNOSTIC_GROUP_SIZES == (128, 64, 32)
    assert CALIBRATIONS == ("rtn", "mse", "act")
    assert MSE_CLIP_FACTORS == (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
    with pytest.raises(ValueError, match="group_size must be one of"):
        ste_quantize(torch.zeros(2, 64), 3, 32)                              # the locked quantizer is as it was
    with pytest.raises(ValueError, match="group_size must be one of"):
        snap_weight(torch.zeros(2, 64, dtype=torch.bfloat16), 3, 32)
    validate_diagnostic_grid(32, "mse")
    for bad in ((16, "rtn"), (256, "rtn"), (64, "gptq")):
        with pytest.raises(ValueError, match="must be one of"):
            validate_diagnostic_grid(*bad)
    for bits in (3, 4):
        for group_size in SUPPORTED_GROUP_SIZES:
            assert packed_bpw(bits, group_size) == decoder_linear_bpw(bits, group_size)
    assert packed_bpw(3, 32) == 3.5 and packed_bpw(4, 32) == 4.5
    plan = plan_mixed_precision(MANIFEST["modules"], {}, default_bits=3, group_size=32, **FROZEN)
    assert plan["decoder_linear"]["bpw"] == 3.5 and plan["added_bytes"] == 0
    assert plan["decoder_linear"]["bytes"] == SUMMARY["decoder_linear_params"] * 3.5 / 8
    with pytest.raises(ValueError, match="group_size must be one of"):
        plan_mixed_precision(MANIFEST["modules"], {}, default_bits=3, group_size=16)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("group_size", [64, 128])
def test_factor_one_alone_is_the_quantizer_s_snap_byte_for_byte(bits, group_size):
    for name, weight in _weights(3).items():
        expected = snap_weight(weight, bits, group_size)
        snap, statistics = snap_weight_clipped(weight, bits, group_size, (1.0,), chunk_rows=5)
        assert torch.equal(snap.codes, expected.codes) and snap.codes.dtype == torch.int8, name
        assert _bits(snap.scales) == _bits(expected.scales) and snap.scales.dtype == torch.bfloat16, name
        assert _bits(snap.snapped_weight) == _bits(expected.snapped_weight), name
        assert statistics["squared_error"] == statistics["rtn_squared_error"] > 0
        assert statistics["groups_by_factor"] == {"1.00": weight.numel() // group_size}
        on_grid, none = snap_on_grid(weight, bits, group_size)            # rtn on a quantizer group size: snap_weight
        assert _bits(on_grid.snapped_weight) == _bits(expected.snapped_weight) and none is None
        assert torch.equal(on_grid.codes, expected.codes) and _bits(on_grid.scales) == _bits(expected.scales)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("group_size", [32, 64])
def test_the_clipping_search_takes_per_group_the_factor_with_the_smallest_error(bits, group_size):
    q_max = quantization_levels(bits)[1]
    for name, weight in _weights(11).items():
        snap, statistics = snap_weight_clipped(weight, bits, group_size, chunk_rows=5)   # chunks of 5, 5 and 2 rows
        codes, scales, snapped, taken = _reference_search(weight, bits, group_size)
        assert torch.equal(snap.codes, codes) and _bits(snap.scales) == _bits(scales), name
        assert _bits(snap.snapped_weight) == _bits(snapped), name
        counted = {f"{factor:.2f}": list(taken.values()).count(factor) for factor in MSE_CLIP_FACTORS}
        assert statistics["groups_by_factor"] == counted and statistics["groups"] == len(taken)
        assert len(set(taken.values())) > 2, name                           # the search is not one factor everywhere
        whole, _ = snap_weight_clipped(weight, bits, group_size)             # chunking changes nothing
        assert _bits(whole.snapped_weight) == _bits(snap.snapped_weight)

        # On the grid: codes in range, the product of codes and stored BF16 scales, at most 2 * q_max + 1 values.
        assert int(snap.codes.abs().max()) <= q_max
        product = snap.codes.to(torch.bfloat16) * snap.scales.repeat_interleave(group_size, dim=1)
        assert _bits(product) == _bits(snap.snapped_weight)
        groups = snap.snapped_weight.float().unflatten(1, (-1, group_size))
        assert max(len(group.unique()) for row in groups for group in row) <= 2 * q_max + 1
        if group_size in SUPPORTED_GROUP_SIZES:
            SnappedLinear(snap)                                              # the quantizer's own consistency check

        # Never worse than the absmax scale in any group, and better over the weight.
        rtn, _ = snap_weight_clipped(weight, bits, group_size, (1.0,))
        clipped_errors = _group_errors(snap.snapped_weight, weight, group_size)
        rtn_errors = _group_errors(rtn.snapped_weight, weight, group_size)
        assert bool((clipped_errors <= rtn_errors).all()), name
        assert statistics["squared_error"] == pytest.approx(float(clipped_errors.double().sum()), rel=1e-6)
        assert statistics["rtn_squared_error"] == pytest.approx(float(rtn_errors.double().sum()), rel=1e-6)
        summary = summarize_calibration(statistics)
        assert summary["mse_reduction_percent_against_rtn"] > 2.0, name
        assert summary["relative_squared_error"] < summary["rtn_relative_squared_error"] < 1.0
        assert 0.6 <= summary["mean_factor"] < 1.0 and summary["share_of_groups_clipped"] > 0.5
        assert sum(summary["share_of_groups_by_factor"].values()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="does not tile into groups of 32"):
        snap_weight_clipped(torch.zeros(4, 100, dtype=torch.bfloat16), 3, 32)
    for bad in ((0.9, 0.8), (1.0, 1.1), (1.0, 0.0), (), (1.0, 0.999, 0.8)):
        with pytest.raises(ValueError, match="clipping factors"):
            snap_weight_clipped(torch.zeros(4, 64, dtype=torch.bfloat16), 3, 32, bad)


def test_a_group_of_zeros_keeps_factor_one_zero_codes_and_the_clamped_scale():
    weight = _weights(5, (4, 128))["normal"].clone()
    weight[0] = 0.0                                                          # a whole row
    weight[2, 32:64] = 0.0                                                   # one group of 32
    floor = torch.tensor(SCALE_CLAMP_MIN).to(torch.bfloat16)
    for group_size in (32, 64):
        snap, statistics = snap_weight_clipped(weight, 3, group_size)
        zero_groups = weight.float().unflatten(1, (-1, group_size)).abs().amax(dim=-1) == 0
        assert int(zero_groups.sum()) == (5 if group_size == 32 else 2)
        assert bool((snap.scales[zero_groups] == floor).all()) and bool((snap.scales[~zero_groups] > floor).all())
        zero_elements = zero_groups.repeat_interleave(group_size, dim=1)
        assert not snap.codes[zero_elements].any()
        assert _bits(snap.snapped_weight[zero_elements]) == bytes(2 * int(zero_elements.sum()))   # +0.0, not -0.0
        assert statistics["groups_by_factor"]["1.00"] >= int(zero_groups.sum())
        assert torch.isfinite(snap.snapped_weight.float()).all()
    everything, statistics = snap_weight_clipped(torch.zeros(2, 64, dtype=torch.bfloat16), 3, 32)
    assert statistics["groups_by_factor"]["1.00"] == 4 and statistics["squared_error"] == 0.0
    assert summarize_calibration(statistics)["mse_reduction_percent_against_rtn"] == 0.0
    assert not everything.snapped_weight.any()


@pytest.mark.parametrize("bits", [3, 4])
def test_a_master_weight_clamped_to_the_clipped_scale_gives_most_scales_back_and_not_all(bits):
    # Would training on a clipped grid need new code? The quantizer takes each scale from the absmax of the master
    # weight, so the clipped scale would have to come back from a master weight clamped to +-q_max * scale. It does
    # for most groups only: q_max * scale has more significant bits than BF16 holds, the clamped maximum is rounded,
    # and the scale read back from it is one BF16 step away in the others.
    q_max = quantization_levels(bits)[1]
    weight = _weights(7, (64, 256))["normal"]
    snap, statistics = snap_weight_clipped(weight, bits, 64)
    bound = (q_max * snap.scales.float()).repeat_interleave(64, dim=1)
    clamped = torch.minimum(torch.maximum(weight.float(), -bound), bound).to(torch.bfloat16)
    again = snap_weight(clamped, bits, 64)                                   # the quantizer, dynamic absmax
    same_scale = again.scales == snap.scales
    same_snap = (again.snapped_weight == snap.snapped_weight).unflatten(1, (-1, 64)).all(dim=-1)
    groups = snap.scales.numel()
    assert statistics["clamped_init_groups_with_the_same_scale"] == int(same_scale.sum())
    assert statistics["clamped_init_groups_with_the_same_snap"] == int(same_snap.sum())
    assert 0.7 * groups < int(same_scale.sum()) < groups                     # most, not all
    steps = (again.scales.view(torch.int16).int() - snap.scales.view(torch.int16).int()).abs()
    assert int(steps.max()) == 1                                             # one BF16 step where it differs
    assert bool((same_snap == same_scale).all())                             # the same scale, the same snapped group
    summary = summarize_calibration(statistics)
    assert summary["clamped_init_same_scale_share"] == pytest.approx(int(same_scale.sum()) / groups)


def test_a_checkpoint_is_snapped_at_group_size_32_and_with_clipped_scales(tmp_path):
    master = _toy_master(tmp_path / "master")
    arguments = {"default_bits": 3, "group_size": 32}
    rtn = snap_checkpoint_by_kind(tmp_path / "master", tmp_path / "rtn", TARGET_PATHS, {}, **arguments)
    mse = snap_checkpoint_by_kind(
        tmp_path / "master", tmp_path / "mse", TARGET_PATHS, {"down_proj": 4}, calibration="mse", **arguments
    )
    assert rtn["calibration"] == "rtn" and "calibration_search" not in rtn and rtn["group_size"] == 32
    assert mse["calibration"] == "mse" and mse["snapped_layers"] == rtn["snapped_layers"] == 258
    search = mse["calibration_search"]
    assert search["factors"] == list(MSE_CLIP_FACTORS) and list(search["by_kind"]) == list(TARGET_MODULES)
    assert sum(kind["groups"] for kind in search["by_kind"].values()) == search["all"]["groups"] == 258 * 4 * 4
    for kind, entry in search["by_kind"].items():
        assert entry["mse_reduction_percent_against_rtn"] > 5.0, kind
    assert search["by_kind"]["down_proj"]["mean_factor"] > search["by_kind"]["q_proj"]["mean_factor"]   # W4 clips less
    assert json.loads((tmp_path / "mse" / "snap_report.json").read_text(encoding="utf-8")) == mse

    written_rtn, written_mse = _read(tmp_path / "rtn"), _read(tmp_path / "mse")
    for path in TARGET_PATHS:
        key, bits = f"{path}.weight", 4 if module_kind(path) == "down_proj" else 3
        weight = master[key]
        assert _bits(written_rtn[key]) == _bits(snap_weight_clipped(weight, 3, 32, (1.0,))[0].snapped_weight), key
        assert _bits(written_mse[key]) == _bits(snap_weight_clipped(weight, bits, 32)[0].snapped_weight), key
        groups = written_mse[key].float().unflatten(1, (-1, 32))
        assert max(len(group.unique()) for row in groups for group in row) <= 2 ** bits - 1
    for key in set(master) - {f"{path}.weight" for path in TARGET_PATHS}:
        assert _bits(written_mse[key]) == _bits(master[key]), key

    for bad in ({"group_size": 16}, {"group_size": 64, "calibration": "gptq"}):
        with pytest.raises(ValueError, match="must be one of"):
            snap_checkpoint_by_kind(tmp_path / "master", tmp_path / "bad", TARGET_PATHS, {}, default_bits=3, **bad)
    assert not (tmp_path / "bad").exists()

    # The command line: a uniform W3 snap with clipped scales at group size 32 is 3.5 bits per weight packed.
    out = tmp_path / "cli"
    code = snap_by_kind.main(
        ["--source", str(tmp_path / "master"), "--out", str(out), "--group-size", "32", "--calibration", "mse",
         "--device", "cpu", "--bits"]
    )  # fmt: skip
    report = json.loads((out / "snap_report.json").read_text(encoding="utf-8"))
    assert code == 0 and report["layers_by_bits"] == {"3": 258} and report["calibration"] == "mse"
    assert report["added_packed_bytes"] == SUMMARY["decoder_linear_params"] * 0.25 / 8   # against the active grid
    assert report["effective_bpw_decoder_linear"] == 3.5 and report["calibration_search"]["all"]["groups"] == 258 * 16
    with pytest.raises(SystemExit):
        snap_by_kind.main(["--source", str(tmp_path / "master"), "--out", str(tmp_path / "x"), "--group-size", "16"])


def test_a_checkpoint_is_snapped_with_each_kind_s_own_calibration(tmp_path, capsys):
    master = _toy_master(tmp_path / "master")
    bits, clipped_kinds = {"attention": 4, "down_proj": 4}, ("gate_proj", "up_proj")
    by_kind = {kind: "mse" for kind in clipped_kinds}
    split = {kind: "mse" if kind in clipped_kinds else "rtn" for kind in TARGET_MODULES}

    def snapped(name, **calibrations):
        return snap_checkpoint_by_kind(
            tmp_path / "master", tmp_path / name, TARGET_PATHS, bits, default_bits=3, group_size=64, **calibrations
        )

    rtn, mse = snapped("rtn"), snapped("mse", calibration="mse")
    mixed = snapped("mixed", calibration_by_kind=by_kind)
    # The same split from the other side: clipped scales by default, absmax on the kinds named.
    inverse = snapped("inverse", calibration="mse", calibration_by_kind={"attention": "rtn", "down_proj": "rtn"})
    written = {name: _read(tmp_path / name) for name in ("rtn", "mse", "mixed", "inverse")}
    for path in TARGET_PATHS:
        key = f"{path}.weight"
        own, other = ("mse", "rtn") if module_kind(path) in clipped_kinds else ("rtn", "mse")
        assert _bits(written["mixed"][key]) == _bits(written[own][key]), key
        assert _bits(written["mixed"][key]) != _bits(written[other][key]), key   # the search moves every toy weight
        assert _bits(written["inverse"][key]) == _bits(written["mixed"][key]), key
    for key in set(master) - {f"{path}.weight" for path in TARGET_PATHS}:
        assert _bits(written["mixed"][key]) == _bits(master[key]), key

    assert mixed["calibration"] == "rtn" and inverse["calibration"] == "mse"
    assert mixed["calibration_by_kind"] == inverse["calibration_by_kind"] == split
    assert rtn["calibration_by_kind"] == {kind: "rtn" for kind in TARGET_MODULES} and "calibration_search" not in rtn
    assert mse["calibration_by_kind"] == {kind: "mse" for kind in TARGET_MODULES}
    # The search is reported for the kinds it ran on, and over those kinds together.
    search = mixed["calibration_search"]
    assert list(search["by_kind"]) == list(clipped_kinds) and search == inverse["calibration_search"]
    assert search["by_kind"] == {kind: mse["calibration_search"]["by_kind"][kind] for kind in clipped_kinds}
    layers = sum(module_kind(path) in clipped_kinds for path in TARGET_PATHS)
    assert search["all"]["groups"] == layers * 4 * 2 == 672
    assert mse["calibration_search"]["all"]["groups"] == 258 * 4 * 2
    assert search["all"]["mse_reduction_percent_against_rtn"] > 5.0
    calibration_keys = (
        "calibration", "calibration_by_kind", "calibration_search", "snap_error", "snapped_decoder_linear_sha256",
    )  # fmt: skip
    assert {key: value for key, value in mixed.items() if key not in calibration_keys} == {
        key: value for key, value in rtn.items() if key not in calibration_keys
    }
    assert json.loads((tmp_path / "mixed" / "snap_report.json").read_text(encoding="utf-8")) == mixed

    for bad, message in (
        ({"lm_head": "mse"}, "not a module kind or a group"),
        ({"gate_proj": "gptq"}, "calibration must be one of"),
        ({"mlp": "mse", "up_proj": "rtn"}, "up_proj is given mse and rtn"),
    ):
        with pytest.raises(ValueError, match=message):
            snapped("bad", calibration_by_kind=bad)
    assert not (tmp_path / "bad").exists()                                  # refused before anything is written

    # The command line: the kinds named after --calibration-by-kind, then the bits, as the sweep's job passes them.
    assert snap_by_kind.parse_calibrations(["gate_proj=mse", "up_proj=mse"]) == by_kind
    assert snap_by_kind.parse_calibrations([]) == {}
    for bad in (["gate_proj"], ["gate_proj="], ["gate_proj=gptq"], ["=mse"]):
        with pytest.raises(ValueError, match=r"--calibration-by-kind takes <kind or group>=<rtn\|mse\|act>, got"):
            snap_by_kind.parse_calibrations(bad)
    with pytest.raises(ValueError, match="gate_proj is given mse and rtn"):
        snap_by_kind.parse_calibrations(["gate_proj=mse", "gate_proj=rtn"])
    arguments = ["--source", str(tmp_path / "master"), "--device", "cpu"]
    code = snap_by_kind.main(
        [*arguments, "--out", str(tmp_path / "cli"), "--calibration-by-kind", "gate_proj=mse", "up_proj=mse",
         "--bits", "attention=4", "down_proj=4"]
    )  # fmt: skip
    report = json.loads((tmp_path / "cli" / "snap_report.json").read_text(encoding="utf-8"))
    assert code == 0 and report["calibration"] == "rtn" and report["calibration_by_kind"] == split
    assert report["bits_by_kind"] == mixed["bits_by_kind"] and report["calibration_search"] == search
    from_cli = _read(tmp_path / "cli")
    assert sorted(from_cli) == sorted(written["mixed"])
    assert all(_bits(value) == _bits(written["mixed"][key]) for key, value in from_cli.items())
    # A clipped scale is still one BF16 scale per group: the packed size is that of the same bits on absmax scales.
    plain = plan_mixed_precision(MANIFEST["modules"], bits, **ACTIVE)["decoder_linear"]
    assert report["decoder_linear_packed_bytes"] == plain["bytes"]
    assert report["effective_bpw_decoder_linear"] == plain["bpw"] == pytest.approx(3.684, abs=5e-4)
    capsys.readouterr()
    assert snap_by_kind.main([*arguments, "--out", str(tmp_path / "x"), "--calibration-by-kind", "lm_head=mse"]) == 1
    assert "NOT snapped: 'lm_head' is not a module kind or a group of kinds" in capsys.readouterr().out
    assert snap_by_kind.main([*arguments, "--out", str(tmp_path / "x"), "--calibration-by-kind", "up_proj=gptq"]) == 1
    assert "NOT snapped: --calibration-by-kind takes" in capsys.readouterr().out and not (tmp_path / "x").exists()


# ---------------------------------------------------------------------------
# Activation-weighted clipping (``act``), clipping factors on disk, and the errors of a snap
# ---------------------------------------------------------------------------


def _channel_weights(seed: int, in_features: int = 256) -> torch.Tensor:
    """Mean squared activations as a layer sees them: positive and spread over four orders of magnitude."""
    generator = torch.Generator().manual_seed(seed)
    return torch.exp(4.0 * torch.randn(in_features, generator=generator)).to(torch.float32)


def _weighted_reference_search(weight, bits, group_size, channel_weights, factors=MSE_CLIP_FACTORS):
    """The weighted search written group by group in float64; ``None`` where two factors are too close to call."""
    q_max = quantization_levels(bits)[1]
    taken = {}
    for row in range(weight.shape[0]):
        for group in range(weight.shape[1] // group_size):
            columns = slice(group * group_size, (group + 1) * group_size)
            block, moments = weight[row, columns].to(torch.float32), channel_weights[columns].double()
            if float(moments.sum()) == 0.0:
                moments = torch.ones_like(moments)
            errors = {}
            for factor in factors:
                scale = (factor * block.abs().max() / q_max).clamp_min(SCALE_CLAMP_MIN).to(torch.bfloat16)
                code = torch.round(block / scale.to(torch.float32)).clamp(-q_max, q_max).to(torch.int8)
                value = (code.to(torch.bfloat16) * scale).double()
                errors[factor] = float((moments * (value - block.double()).square()).sum())
            best, second = sorted(errors.values())[:2]
            clear = second - best > 1e-4 * max(second, 1e-30)
            taken[(row, group)] = min(errors, key=errors.get) if clear else None
    return taken


def _factors_taken(weight, snap, bits, group_size):
    indices = clip_factor_indices(weight, snap.scales, bits, group_size)
    return {
        (row, group): MSE_CLIP_FACTORS[int(indices[row, group])]
        for row in range(indices.shape[0]) for group in range(indices.shape[1])
    }  # fmt: skip


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("group_size", [32, 64])
def test_equal_channel_weights_are_the_unweighted_search_byte_for_byte(bits, group_size):
    for name, weight in _weights(21).items():
        plain, plain_statistics = snap_weight_clipped(weight, bits, group_size, chunk_rows=5)
        # a_i = 1 everywhere; another constant; and a constant per group that differs from group to group.
        per_group = _channel_weights(2, weight.shape[1] // group_size).repeat_interleave(group_size)
        for label, moments in (
            ("ones", torch.ones(weight.shape[1])),
            ("constant", torch.full((weight.shape[1],), 0.37)),
            ("constant per group", per_group),
        ):
            snap, statistics = snap_weight_clipped(weight, bits, group_size, channel_weights=moments, chunk_rows=5)
            assert torch.equal(snap.codes, plain.codes), (name, label)
            assert _bits(snap.scales) == _bits(plain.scales), (name, label)
            assert _bits(snap.snapped_weight) == _bits(plain.snapped_weight), (name, label)
            assert statistics.pop("groups_without_activation") == 0
            assert statistics == plain_statistics, (name, label)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("group_size", [32, 64])
def test_the_weighted_search_takes_per_group_the_factor_with_the_smallest_weighted_error(bits, group_size):
    q_max = quantization_levels(bits)[1]
    moments = _channel_weights(5)
    for name, weight in _weights(13).items():
        snap, statistics = snap_weight_clipped(weight, bits, group_size, channel_weights=moments, chunk_rows=5)
        expected = _weighted_reference_search(weight, bits, group_size, moments)
        taken = _factors_taken(weight, snap, bits, group_size)
        decided = [key for key, factor in expected.items() if factor is not None]
        assert len(decided) > 0.9 * len(expected), name
        assert all(taken[key] == expected[key] for key in decided), name
        plain, _ = snap_weight_clipped(weight, bits, group_size)
        assert _bits(snap.scales) != _bits(plain.scales), name               # the weights change what is chosen

        # (d) On the grid, with scales as the quantizer stores them: BF16, each one of the nine candidates.
        assert snap.scales.dtype == torch.bfloat16 and snap.codes.dtype == torch.int8
        assert snap.snapped_weight.dtype == torch.bfloat16 and int(snap.codes.abs().max()) <= q_max
        product = snap.codes.to(torch.bfloat16) * snap.scales.repeat_interleave(group_size, dim=1)
        assert _bits(product) == _bits(snap.snapped_weight), name
        groups = snap.snapped_weight.float().unflatten(1, (-1, group_size))
        assert max(len(group.unique()) for row in groups for group in row) <= 2 * q_max + 1
        absmax = weight.float().unflatten(1, (-1, group_size)).abs().amax(dim=-1)
        candidates = torch.stack(
            [((absmax * factor) / q_max).clamp_min(SCALE_CLAMP_MIN).to(torch.bfloat16) for factor in MSE_CLIP_FACTORS]
        )
        assert bool((candidates == snap.scales).any(dim=0).all()), name
        if group_size in SUPPORTED_GROUP_SIZES:
            SnappedLinear(snap)                                              # the quantizer's own consistency check

        # The weighted error is never above the unweighted search's or the absmax scale's; the plain one may be.
        def weighted(result):
            return measure_snap_error(weight, result.snapped_weight, moments)["weighted_squared_error"]

        rtn, _ = snap_weight_clipped(weight, bits, group_size, (1.0,))
        assert weighted(snap) < min(weighted(plain), weighted(rtn)), name
        own = measure_snap_error(weight, snap.snapped_weight)["squared_error"]
        assert statistics["squared_error"] == pytest.approx(own, rel=1e-6)   # reported unweighted
        assert own >= measure_snap_error(weight, plain.snapped_weight)["squared_error"]
        whole, _ = snap_weight_clipped(weight, bits, group_size, channel_weights=moments)   # chunking changes nothing
        assert _bits(whole.snapped_weight) == _bits(snap.snapped_weight)


def test_a_heavily_weighted_channel_decides_the_factor_of_its_group():
    # One group of 64: a large weight in channel 0, small ones elsewhere. Unweighted, clipping the large weight pays
    # for a finer step on the other 63. With the activation on channel 0 the large weight is kept whole; with the
    # activation on the others it is clipped at least as hard as without weights.
    generator = torch.Generator().manual_seed(4)
    weight = (0.01 * torch.randn(1, 64, generator=generator)).to(torch.bfloat16)
    weight[0, 0] = 0.09

    def factor(moments=None):
        snap, _ = snap_weight_clipped(weight, 3, 64, channel_weights=moments)
        return MSE_CLIP_FACTORS[int(clip_factor_indices(weight, snap.scales, 3, 64)[0, 0])]

    on_the_outlier, on_the_rest = torch.full((64,), 1e-4), torch.ones(64)
    on_the_outlier[0], on_the_rest[0] = 1e4, 1e-6
    assert factor() < 1.0
    assert factor(on_the_outlier) == 1.0
    assert factor(on_the_rest) <= factor() and factor(on_the_rest) == 0.60
    # Deterministic: the same inputs, the same bytes; and a tie keeps the larger factor, as without weights.
    first, _ = snap_weight_clipped(weight, 3, 64, channel_weights=on_the_rest)
    second, _ = snap_weight_clipped(weight, 3, 64, channel_weights=on_the_rest.clone())
    assert _bits(first.snapped_weight) == _bits(second.snapped_weight)


def test_groups_without_activation_are_searched_unweighted_and_dead_channels_are_ignored():
    weight = _weights(9, (6, 256))["normal"].clone()
    weight[:, 128] = 0.5                                                    # the absmax of the group starting there
    moments = _channel_weights(3)
    moments[64:128] = 0.0                                                   # a whole group of 64, two groups of 32
    moments[130:140] = 0.0                                                  # some channels of a live group
    for group_size in (32, 64):
        plain, _ = snap_weight_clipped(weight, 3, group_size)
        snap, statistics = snap_weight_clipped(weight, 3, group_size, channel_weights=moments)
        dead = slice(64 // group_size, 128 // group_size)
        assert torch.equal(snap.scales[:, dead], plain.scales[:, dead])
        assert torch.equal(snap.snapped_weight[:, 64:128], plain.snapped_weight[:, 64:128])
        assert not torch.equal(snap.scales, plain.scales)                   # the live groups are searched weighted
        assert statistics["groups_without_activation"] == 6 * (64 // group_size)
        summary = summarize_calibration(statistics)
        assert summary["share_of_groups_without_activation"] == pytest.approx(0.25)
        assert torch.isfinite(snap.snapped_weight.float()).all()
        # Weights of the dead channels of a live group do not enter its choice: changing them changes nothing.
        moved = weight.clone()
        moved[:, 130:140] = (moved[:, 130:140].float() * 0.5).to(torch.bfloat16)
        again, _ = snap_weight_clipped(moved, 3, group_size, channel_weights=moments)
        live = 128 // group_size
        assert torch.equal(again.scales[:, live], snap.scales[:, live])
    everything_dead, statistics = snap_weight_clipped(weight, 3, 64, channel_weights=torch.zeros(256))
    assert _bits(everything_dead.snapped_weight) == _bits(snap_weight_clipped(weight, 3, 64)[0].snapped_weight)
    assert statistics["groups_without_activation"] == 6 * 4

    for bad, message in (
        (torch.ones(255), "must have shape .256,."),
        (torch.ones(1, 256), "must have shape .256,."),
        (-torch.ones(256), "finite and not negative"),
        (torch.full((256,), float("nan")), "finite and not negative"),
        (torch.full((256,), float("inf")), "finite and not negative"),
    ):
        with pytest.raises(ValueError, match=message):
            snap_weight_clipped(weight, 3, 64, channel_weights=bad)
    with pytest.raises(ValueError, match="the act calibration needs the mean squared input"):
        snap_on_grid(weight, 3, 64, "act")
    on_grid, statistics = snap_on_grid(weight, 3, 64, "act", moments)
    assert _bits(on_grid.snapped_weight) == _bits(snap_weight_clipped(weight, 3, 64, channel_weights=moments)[0]
                                                  .snapped_weight)
    assert "groups_without_activation" in statistics
    ignored, _ = snap_on_grid(weight, 3, 64, "mse", moments)                # mse does not read the weights
    assert _bits(ignored.snapped_weight) == _bits(snap_weight_clipped(weight, 3, 64)[0].snapped_weight)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("group_size", [32, 64])
def test_a_snap_comes_back_byte_for_byte_from_its_clipping_factors(bits, group_size):
    moments = _channel_weights(8)
    for name, weight in _weights(17, (40, 256)).items():
        weight = weight.clone()
        weight[3] = 0.0  # zero groups: every factor gives the floor
        for label, weights in (("mse", None), ("act", moments)):
            snap, statistics = snap_weight_clipped(weight, bits, group_size, channel_weights=weights)
            indices = clip_factor_indices(weight, snap.scales, bits, group_size)
            assert indices.dtype == torch.uint8 and indices.shape == snap.scales.shape
            counted = {
                f"{factor:.2f}": int((indices == index).sum()) for index, factor in enumerate(MSE_CLIP_FACTORS)
            }
            assert counted == statistics["groups_by_factor"], (name, label)   # the factors the search counted
            assert bool((indices[3] == len(MSE_CLIP_FACTORS) - 1).all())      # a zero group: the largest factor
            again = snap_weight_at_factors(weight, bits, group_size, indices)
            assert torch.equal(again.codes, snap.codes), (name, label)
            assert _bits(again.scales) == _bits(snap.scales), (name, label)
            assert _bits(again.snapped_weight) == _bits(snap.snapped_weight), (name, label)
            assert (again.bits, again.group_size) == (bits, group_size)
    everywhere_one = torch.full(snap.scales.shape, len(MSE_CLIP_FACTORS) - 1, dtype=torch.uint8)
    rtn, _ = snap_weight_clipped(weight, bits, group_size, (1.0,))
    assert _bits(snap_weight_at_factors(weight, bits, group_size, everywhere_one).snapped_weight) == _bits(
        rtn.snapped_weight
    )
    with pytest.raises(ValueError, match="expected one index below 9 per group"):
        snap_weight_at_factors(weight, bits, group_size, indices[:, :-1])
    with pytest.raises(ValueError, match="largest index 9"):
        snap_weight_at_factors(weight, bits, group_size, torch.full_like(indices, 9))
    with pytest.raises(ValueError, match="expected one scale per group"):
        clip_factor_indices(weight, snap.scales[:, :-1], bits, group_size)
    foreign = snap.scales.clone()
    foreign[0, 0] = (foreign[0, 0].float() * 1.3).to(torch.bfloat16)        # a scale no factor gives
    with pytest.raises(ValueError, match="1 groups hold a scale that none of the factors"):
        clip_factor_indices(weight, foreign, bits, group_size)


def test_the_error_of_a_snap_is_summed_per_layer_plain_and_weighted_by_input_channel():
    weight = torch.tensor([[1.0, 2.0, -2.0, 0.5], [0.0, 1.0, 1.0, -1.0]], dtype=torch.bfloat16)
    snapped = torch.tensor([[1.0, 1.5, -2.0, 1.0], [0.5, 1.0, 0.0, -1.0]], dtype=torch.bfloat16)
    moments = torch.tensor([4.0, 0.0, 2.0, 1.0])
    plain = measure_snap_error(weight, snapped)
    assert plain == {"squared_error": 0.25 + 0.25 + 0.25 + 1.0, "weight_squared_norm": 9.25 + 3.0}
    weighted = measure_snap_error(weight, snapped, moments)
    # Per channel: errors 0.25, 0.25, 1.0, 0.25 and norms 1, 5, 5, 1.25, each times its a_i.
    assert weighted["weighted_squared_error"] == 4.0 * 0.25 + 0.0 + 2.0 * 1.0 + 1.0 * 0.25
    assert weighted["weighted_squared_norm"] == 4.0 * 1.0 + 0.0 + 2.0 * 5.0 + 1.0 * 1.25
    assert {key: weighted[key] for key in plain} == plain
    # The weighted error is E|(W - Q) x|^2 for inputs with uncorrelated channels of those second moments.
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn(200_000, 4, generator=generator, dtype=torch.float64) * moments.double().sqrt()
    changed = (inputs @ (snapped.double() - weight.double()).T).square().sum(dim=1).mean()
    assert float(changed) == pytest.approx(weighted["weighted_squared_error"], rel=0.02)
    with pytest.raises(ValueError, match="must have shape .4,."):
        measure_snap_error(weight, snapped, torch.ones(3))

    other = {"squared_error": 1.0, "weight_squared_norm": 100.0, "weighted_squared_error": 9.0,
             "weighted_squared_norm": 10.0}
    summary = summarize_snap_error([weighted, other])
    assert summary["layers"] == 2
    assert summary["relative_squared_error"] == {
        "of_sums": pytest.approx(2.75 / 112.25), "mean_over_layers": pytest.approx((1.75 / 12.25 + 0.01) / 2),
    }  # fmt: skip
    assert summary["relative_weighted_squared_error"] == {
        "of_sums": pytest.approx(12.25 / 25.25), "mean_over_layers": pytest.approx((3.25 / 15.25 + 0.9) / 2),
    }  # fmt: skip
    assert "relative_weighted_squared_error" not in summarize_snap_error([plain, other])   # not every layer has it
    assert summarize_snap_error([{"squared_error": 0.0, "weight_squared_norm": 0.0}])["relative_squared_error"] == {
        "of_sums": 0.0, "mean_over_layers": 0.0,
    }  # fmt: skip


def _toy_moments(directory: Path, paths=None, seed: int = 31) -> dict[str, torch.Tensor]:
    """A moments file for the toy master weights: 128 input channels per layer, each layer its own values."""
    paths = TARGET_PATHS if paths is None else paths
    generator = torch.Generator().manual_seed(seed)
    moments = {path: torch.exp(3.0 * torch.randn(128, generator=generator)).to(torch.float32) for path in paths}
    directory.mkdir(parents=True, exist_ok=True)
    save_file({f"{path}{MOMENT_SUFFIX}": value for path, value in moments.items()}, str(directory / "moments.st"))
    return moments


def test_a_checkpoint_is_snapped_with_activation_weighted_scales_and_its_clipping_factors_are_saved(tmp_path, capsys):
    master = _toy_master(tmp_path / "master")
    moments = _toy_moments(tmp_path)
    assert load_channel_weights(tmp_path / "moments.st", TARGET_PATHS).keys() == moments.keys()
    assert all(torch.equal(value, moments[path]) for path, value in
               load_channel_weights(tmp_path / "moments.st", TARGET_PATHS).items())
    with pytest.raises(ValueError, match="holds no input moments of 1 decoder linears, e.g. model.odd"):
        load_channel_weights(tmp_path / "moments.st", [*TARGET_PATHS, "model.odd"])
    bits, weighted_kinds = {"attention": 4, "down_proj": 4}, ("gate_proj", "up_proj")

    def snapped(name, **arguments):
        return snap_checkpoint_by_kind(
            tmp_path / "master", tmp_path / name, TARGET_PATHS, bits, default_bits=3, group_size=64, **arguments
        )

    by_kind = {kind: "act" for kind in weighted_kinds}
    act = snapped("act", calibration_by_kind=by_kind, channel_weights=moments,
                  clip_factors_out=tmp_path / "factors" / "act.safetensors")
    mse = snapped("mse", calibration_by_kind={kind: "mse" for kind in weighted_kinds}, channel_weights=moments,
                  clip_factors_out=tmp_path / "factors" / "mse.safetensors")
    rtn = snapped("rtn", channel_weights=moments)
    unweighted = snapped("unweighted")
    written = {name: _read(tmp_path / name) for name in ("act", "mse", "rtn", "unweighted")}
    for path in TARGET_PATHS:
        key, kind = f"{path}.weight", module_kind(path)
        if kind in weighted_kinds:
            expected, _ = snap_weight_clipped(master[key], 3, 64, channel_weights=moments[path])
            assert _bits(written["act"][key]) == _bits(expected.snapped_weight), key
            assert _bits(written["act"][key]) != _bits(written["mse"][key]), key   # each layer by its own moments
        else:
            assert _bits(written["act"][key]) == _bits(written["rtn"][key]) == _bits(written["mse"][key]), key
        assert _bits(written["rtn"][key]) == _bits(written["unweighted"][key]), key   # moments only add a measure
    for key in set(master) - {f"{path}.weight" for path in TARGET_PATHS}:
        assert _bits(written["act"][key]) == _bits(master[key]), key

    # The report: which kinds were searched how, and the errors of every layer, plain and weighted.
    assert act["calibration_by_kind"] == {
        kind: "act" if kind in weighted_kinds else "rtn" for kind in TARGET_MODULES
    }
    assert list(act["calibration_search"]["by_kind"]) == list(weighted_kinds)
    assert act["calibration_search"]["all"]["share_of_groups_without_activation"] == 0.0
    assert "share_of_groups_without_activation" not in mse["calibration_search"]["all"]
    assert act["snap_error"]["weighted_by"] == "the mean squared input of each channel"
    assert unweighted["snap_error"]["weighted_by"] is None
    assert "relative_weighted_squared_error" not in unweighted["snap_error"]["all"]
    assert unweighted["snap_error"]["all"]["relative_squared_error"] == rtn["snap_error"]["all"][
        "relative_squared_error"
    ]
    assert list(act["snap_error"]["by_kind"]) == list(TARGET_MODULES) and act["snap_error"]["all"]["layers"] == 258
    for kind in TARGET_MODULES:
        errors = {name: report["snap_error"]["by_kind"][kind] for name, report in
                  (("act", act), ("mse", mse), ("rtn", rtn))}
        layers = [path for path in TARGET_PATHS if module_kind(path) == kind]
        assert errors["act"]["layers"] == len(layers)
        own = [measure_snap_error(master[f"{path}.weight"], written["act"][f"{path}.weight"], moments[path])
               for path in layers]
        assert errors["act"] == summarize_snap_error(own), kind
        for order in ("of_sums", "mean_over_layers"):
            plain = {name: errors[name]["relative_squared_error"][order] for name in errors}
            weighted = {name: errors[name]["relative_weighted_squared_error"][order] for name in errors}
            if kind in weighted_kinds:
                assert weighted["act"] < min(weighted["mse"], weighted["rtn"]), (kind, order)
                assert plain["mse"] < min(plain["act"], plain["rtn"]), (kind, order)
            else:
                assert weighted["act"] == weighted["mse"] == weighted["rtn"], (kind, order)

    # The digest is the scorer's: names and bytes of the snapped tensors, so two snaps can be told equal.
    digest = hashlib.sha256()
    for key in sorted(f"{path}.weight" for path in TARGET_PATHS):
        digest.update(key.encode("utf-8") + hashlib.sha256(_bits(written["act"][key])).digest())
    assert act["snapped_decoder_linear_sha256"] == digest.hexdigest()
    assert rtn["snapped_decoder_linear_sha256"] == unweighted["snapped_decoder_linear_sha256"]
    assert len({act["snapped_decoder_linear_sha256"], mse["snapped_decoder_linear_sha256"],
                rtn["snapped_decoder_linear_sha256"]}) == 3

    # The clipping factors: one uint8 index per group of every searched layer, described, checksummed, and enough
    # to snap the same bytes from the source weights with no search and no moments.
    saved = act["clip_factors"]
    file = tmp_path / "factors" / "act.safetensors"
    layers = [path for path in TARGET_PATHS if module_kind(path) in weighted_kinds]
    assert saved["file"] == "act.safetensors" and saved["layers"] == len(layers) == 84
    assert saved["groups"] == len(layers) * 4 * 2 and saved["bytes"] == file.stat().st_size
    assert saved["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    assert saved["each_layer_snapped_from_its_indices_is_the_searched_snap"] is True
    indices, description = load_clip_factors(file)
    assert sorted(indices) == sorted(layers)
    assert description == {
        "factors": list(MSE_CLIP_FACTORS), "group_size": 64, "bits_by_kind": act["bits_by_kind"],
        "calibration_by_kind": act["calibration_by_kind"], "source": str(tmp_path / "master"),
        "snapped_decoder_linear_sha256": act["snapped_decoder_linear_sha256"],
    }  # fmt: skip
    for path in layers:
        assert indices[path].dtype == torch.uint8 and indices[path].shape == (4, 2)
        again = snap_weight_at_factors(master[f"{path}.weight"], 3, description["group_size"], indices[path],
                                       description["factors"])
        assert _bits(again.snapped_weight) == _bits(written["act"][f"{path}.weight"]), path
    other, _ = load_clip_factors(tmp_path / "factors" / "mse.safetensors")
    assert any(not torch.equal(other[path], indices[path]) for path in layers)
    assert "clip_factors" not in rtn and json.loads(
        (tmp_path / "act" / "snap_report.json").read_text(encoding="utf-8")
    ) == act

    for arguments, message in (
        ({"calibration": "act"}, "the act calibration needs channel_weights"),
        ({"calibration_by_kind": by_kind}, "the act calibration needs channel_weights"),
        ({"calibration": "act", "channel_weights": {path: moments[path] for path in TARGET_PATHS[1:]}},
         "channel_weights lacks 1 decoder linears"),
        ({"channel_weights": moments, "clip_factors_out": tmp_path / "factors" / "none.safetensors"},
         "no kind is searched for a clipped scale"),
        ({"calibration": "act", "channel_weights": {**moments, TARGET_PATHS[0]: torch.ones(64)}},
         "_proj.weight: channel weights must have shape .128,."),
    ):
        with pytest.raises(ValueError, match=message):
            snapped("bad", **arguments)
    assert not (tmp_path / "factors" / "none.safetensors").exists()

    # The command line, as the calibration job passes it.
    capsys.readouterr()
    arguments = ["--source", str(tmp_path / "master"), "--device", "cpu", "--activation-moments",
                 str(tmp_path / "moments.st")]
    code = snap_by_kind.main(
        [*arguments, "--out", str(tmp_path / "cli"), "--clip-factors-out", str(tmp_path / "cli.safetensors"),
         "--calibration-by-kind", "gate_proj=act", "up_proj=act", "--bits", "attention=4", "down_proj=4"]
    )  # fmt: skip
    report = json.loads((tmp_path / "cli" / "snap_report.json").read_text(encoding="utf-8"))
    assert code == 0 and '"snap_error"' in capsys.readouterr().out
    assert report["snapped_decoder_linear_sha256"] == act["snapped_decoder_linear_sha256"]
    assert report["clip_factors"]["sha256"] == saved["sha256"]               # the same indices and description
    assert report["activation_moments"] == str(tmp_path / "moments.st")
    assert all(torch.equal(value, indices[path]) for path, value in
               load_clip_factors(tmp_path / "cli.safetensors")[0].items())
    uniform = tmp_path / "uniform"
    assert snap_by_kind.main([*arguments, "--out", str(uniform), "--group-size", "32", "--calibration", "act"]) == 0
    report = json.loads((uniform / "snap_report.json").read_text(encoding="utf-8"))
    assert report["effective_bpw_decoder_linear"] == 3.5 and report["calibration_search"]["all"]["groups"] == 258 * 16
    assert snap_by_kind.main(["--source", str(tmp_path / "master"), "--device", "cpu", "--out", str(tmp_path / "y"),
                              "--calibration", "act"]) == 1
    assert "NOT snapped: the act calibration needs channel_weights" in capsys.readouterr().out
    short = _toy_moments(tmp_path / "short", TARGET_PATHS[1:])
    assert len(short) == 257
    assert snap_by_kind.main(["--source", str(tmp_path / "master"), "--device", "cpu", "--out", str(tmp_path / "z"),
                              "--calibration", "act", "--activation-moments",
                              str(tmp_path / "short" / "moments.st")]) == 1
    assert "holds no input moments of 1 decoder linears" in capsys.readouterr().out
    assert not (tmp_path / "y").exists() and not (tmp_path / "z").exists()
