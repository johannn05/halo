"""CPU tests of the Prompt 20b screen on a one-layer toy checkpoint. No job is submitted and no real model is loaded.

Everything is written under pytest's ``tmp_path``; the model, its trace and the KL scorer are toy stand-ins where a
test runs a whole stage.
"""

from __future__ import annotations

import functools
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import hf_jobs_vllm as vllm_jobs  # noqa: E402
import three_way_scorer as scorer  # noqa: E402
import w3_rep_screen as screen  # noqa: E402
from quantization.fixed_clip import (  # noqa: E402
    apply_exploratory_quantizer,
    load_exploratory_quantizer,
    wrapped_snap_sha256,
)
from quantization.mixed_precision import (  # noqa: E402
    MOMENT_SUFFIX,
    MSE_CLIP_FACTORS,
    resolve_bits_by_kind,
    save_clip_factors,
    snap_checkpoint_by_kind,
)
from quantization.ste import STEQuantizedLinear  # noqa: E402

LAYER = "model.language_model.layers.0"
PATHS = [f"{LAYER}.self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj", "o_proj")] + [
    f"{LAYER}.mlp.{name}" for name in ("gate_proj", "up_proj", "down_proj")
]
HIDDEN, INTERMEDIATE, VOCAB = 64, 128, 50
SHAPES = {
    **{path: (HIDDEN, HIDDEN) for path in PATHS[:4]},
    PATHS[4]: (INTERMEDIATE, HIDDEN), PATHS[5]: (INTERMEDIATE, HIDDEN), PATHS[6]: (HIDDEN, INTERMEDIATE),
}  # fmt: skip
EMBED = "model.language_model.embed_tokens.weight"
REFERENCE = "ab" * 32


def _tensors(seed, scale=1.0):
    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for path, shape in SHAPES.items():
        spread = torch.logspace(-1, 1, shape[1]) if path.endswith("down_proj") else torch.ones(shape[1])
        tensors[f"{path}.weight"] = (torch.randn(shape, generator=generator) * 0.05 * scale * spread).to(torch.bfloat16)
    tensors[EMBED] = (torch.randn(VOCAB, HIDDEN, generator=torch.Generator().manual_seed(99)) * 0.1).to(torch.bfloat16)
    return tensors


def _checkpoint(directory: Path, tensors, extra=()):
    directory.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(directory / "model.safetensors"), metadata={"format": "pt"})
    (directory / "config.json").write_text(json.dumps({"from": directory.name}), encoding="utf-8")
    for name in extra:
        (directory / name).write_text(name, encoding="utf-8")
    return directory


@pytest.fixture
def toy(tmp_path):
    """Three toy checkpoints (stock, B1 steps 300 and 600), stock moments, a B1-like quantizer and its clip file."""
    stock = _checkpoint(tmp_path / "stock", _tensors(0), extra=("tokenizer.json",))
    b1_300 = _tensors(0)
    b1_600 = _tensors(0)
    for key in list(b1_300):
        if key != EMBED:
            b1_300[key] = (b1_300[key].float() * 1.01 + 0.002).to(torch.bfloat16)
            b1_600[key] = (b1_600[key].float() * 0.99 - 0.002).to(torch.bfloat16)
    dirs = {
        "stock": stock,
        "b1_300": _checkpoint(tmp_path / "b1_300", b1_300, extra=("optimizer.pt",)),
        "b1_600": _checkpoint(tmp_path / "b1_600", b1_600),
    }
    generator = torch.Generator().manual_seed(5)
    moments = {
        f"{path}{MOMENT_SUFFIX}": torch.rand(shape[1], generator=generator) * torch.logspace(-1, 1, shape[1]) + 1e-3
        for path, shape in SHAPES.items()
    }
    moments_file = tmp_path / "inputs" / "activation_moments.safetensors"
    moments_file.parent.mkdir(parents=True)
    save_file(moments, str(moments_file))
    kinds = {"gate_proj": "act", "up_proj": "act"}
    bits = resolve_bits_by_kind({"attention": 4, "down_proj": 4}, 3)
    indices = {
        path: torch.randint(0, len(MSE_CLIP_FACTORS), (SHAPES[path][0], SHAPES[path][1] // 64), generator=generator)
        .to(torch.uint8)
        for path in PATHS[4:6]
    }  # fmt: skip
    clip_file = tmp_path / "inputs" / "stock_w4_attn_down_act.clip_factors.safetensors"
    written = save_clip_factors(clip_file, indices, {
        "factors": list(MSE_CLIP_FACTORS), "group_size": 64, "bits_by_kind": bits,
        "calibration_by_kind": {kind: kinds.get(kind, "rtn") for kind in bits}, "source": "toy",
        "snapped_decoder_linear_sha256": REFERENCE,
    })  # fmt: skip
    config = tmp_path / "inputs" / "b1.json"
    config.write_text(json.dumps({
        "name": "toy_b1", "status": "exploratory_diagnostic_not_a_candidate", "stock_model": "toy",
        "stock_revision": "0", "group_size": 64, "default_bits": 3, "bits_by_kind": {"attention": 4, "down_proj": 4},
        "fixed_clip_kinds": ["gate_proj", "up_proj"],
        "clip_factors": {"file": str(clip_file), "sha256": written["sha256"], "bytes": written["bytes"],
                         "calibration": "act"},
        "reference_snapped_decoder_linear_sha256": REFERENCE,
    }), encoding="utf-8")  # fmt: skip
    return types.SimpleNamespace(
        dirs=dirs, moments_file=moments_file, clip_file=clip_file, config=config, indices=indices, tmp=tmp_path
    )


def _context(toy, with_b1_moments=True):
    sources = {name: screen.TensorSource(directory) for name, directory in toy.dirs.items()}
    moments = {"stock": {path: load_file(str(toy.moments_file))[f"{path}{MOMENT_SUFFIX}"] for path in PATHS}}
    if with_b1_moments:
        moments["b1"] = {path: value * 2 for path, value in moments["stock"].items()}
    shapes = {path: sources["stock"].shape(f"{path}.weight") for path in PATHS}
    grid = screen.load_b1_grid(toy.clip_file, shapes, config=toy.config)
    return screen.ScreenContext(list(PATHS), sources, moments, grid, "cpu")


def _specs():
    return {spec["name"]: spec for spec in screen.stage1_candidates()}


class ToyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.up_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE, HIDDEN, bias=False)

    def forward(self, x):
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class BrokenMLP(ToyMLP):
    """Not a gated linear unit in ``up``: smoothing changes its function, and the gate must say so."""

    def forward(self, x):
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * torch.tanh(self.up_proj(x)))


class ToyModel(nn.Module):
    def __init__(self, mlp=ToyMLP):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        layer = nn.Module()
        layer.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, name, nn.Linear(HIDDEN, HIDDEN, bias=False))
        layer.mlp = mlp()
        self.model.language_model.layers = nn.ModuleList([layer])

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        language = self.model.language_model
        layer = language.layers[0]
        x = language.embed_tokens(input_ids)
        x = x + layer.self_attn.o_proj(layer.self_attn.v_proj(x))
        x = x + layer.mlp(x)
        return types.SimpleNamespace(logits=x @ language.embed_tokens.weight.T)


def _toy_model(directory: Path, mlp=ToyMLP) -> ToyModel:
    model = ToyModel(mlp)
    tensors = load_file(str(Path(directory) / "model.safetensors"))
    with torch.no_grad():
        for key, value in tensors.items():
            model.get_parameter(key).copy_(value.float())
    return model


def test_stage1_candidates_cover_the_screen_with_valid_names():
    specs = _specs()
    for name in ("0", "1a", "1b", "2a", "2b", "2c", "3", "5a", "5b", "6_a03", "6_a05", "6_a07", "b1_600_ref",
                 "b1_300_ref"):  # fmt: skip
        assert name in specs
    for name in specs:
        vllm_jobs.check_run_name(name)
    for alpha, name in zip(screen.INTERPOLATION_ALPHAS, ("6_a03", "6_a05", "6_a07")):
        spec = specs[name]
        assert spec["masters"] == {"b1_300": pytest.approx(1 - alpha), "b1_600": alpha}
        assert spec["grid"] == "b1" and spec["base"] == "b1_600" and spec["family"] == "interpolation"
        assert screen.INTERPOLATION_LABEL in spec["label"]
    assert specs["1c"]["tier1a_only"] and specs["b1_grid_stock"]["tier1a_only"]
    assert specs["5b"]["moments"] == "b1" and specs["5a"]["moments"] == "stock"


def _records(errors, kl=None, failed=()):
    specs = _specs()
    records = {}
    for name, error in errors.items():
        family = "b1_uniform_w3" if name.startswith("5") else "stock_representation"
        spec = specs.get(name) or screen._candidate(name, name, family)
        record = {"spec": spec, "tier1a": {"layers": 258, "layers_on_grid": 258, "error": {
            "stock": {"all": {"relative_weighted_squared_error": {"of_sums": error}}}}}}  # fmt: skip
        if name in failed:
            record = {"spec": spec, "error": "boom"}
        if kl and name in kl:
            record["tier1b"] = {"kl_teacher": {"all": {"mean_kl": kl[name]}}}
        records[name] = record
    return records


def test_resolve_combined_candidates_follow_tier1a():
    records = _records({"0": 0.10, "1a": 0.08, "1b": 0.09, "2a": 0.07, "2b": 0.06, "2c": 0.05, "3": 0.095})
    four = screen.resolve_smoothed_best(records)
    assert four["representation"] == "affine8_int3_iter" and four["smoothing"] and "redundant_with" not in four
    records["4"] = _records({"4": 0.04})["4"]
    records["4"]["spec"] = four
    five_c = screen.resolve_b1_combined(records)
    assert five_c["representation"] == "affine8_int3_iter" and five_c["smoothing"] and five_c["moments"] == "b1"
    records["4"]["tier1a"]["error"]["stock"]["all"]["relative_weighted_squared_error"]["of_sums"] = 0.06
    assert not screen.resolve_b1_combined(records)["smoothing"]
    plain = _records({"0": 0.05, "1a": 0.08, "3": 0.09})
    assert screen.resolve_smoothed_best(plain)["redundant_with"] == "3"
    assert screen.resolve_b1_combined(plain)["redundant_with"] == "5b"
    assert screen.resolve_smoothed_best({}) is None


def test_tier1b_order_keeps_the_required_rows_and_drops_failures():
    errors = {name: 0.1 for name in ("0", "1a", "1b", "1c", "2a", "2b", "2c", "3", "5a", "5b", "5c", "6_a03", "6_a05",
                                      "6_a07", "b1_600_ref", "b1_300_ref", "b1_grid_stock")}  # fmt: skip
    errors.update({"2b": 0.01, "1b": 0.02, "1c": 0.001})
    records = _records(errors, failed=("6_a07",))
    order = screen.tier1b_order(records)
    assert order[:3] == ["0", "b1_600_ref", "2b"] and "1b" in order
    assert "1c" not in order and "b1_grid_stock" not in order and "6_a07" not in order
    for name in ("5a", "5b", "5c", "6_a03", "6_a05", "b1_300_ref"):
        assert name in order
    assert len(order) == 10  # eleven, less the failed interpolation


def test_should_prune_uses_the_observed_mean():
    assert not screen.should_prune(0.0, [])
    assert screen.should_prune(screen.TIER1B_BUDGET_SECONDS - 10, [])
    assert screen.should_prune(100.0, [60.0, 80.0], budget=160.0)
    assert not screen.should_prune(100.0, [50.0, 30.0], budget=160.0)


def test_select_stage2_keeps_one_per_family_that_beats_its_reference():
    records = _records(
        {"0": 0.1, "1a": 0.1, "2b": 0.1, "3": 0.1, "5b": 0.1, "5c": 0.1, "6_a03": 0.1, "6_a05": 0.1, "b1_600_ref": 0.1},
        kl={"0": 0.20, "1a": 0.18, "2b": 0.15, "3": 0.25, "5b": 0.19, "5c": 0.17, "6_a03": 0.07, "6_a05": 0.05,
            "b1_600_ref": 0.06},
    )  # fmt: skip
    chosen = screen.select_stage2({"candidates": records})
    assert [entry["name"] for entry in chosen] == ["6_a05", "2b", "5c"]
    assert screen.select_stage2({"candidates": records}, max_candidates=2)[1]["name"] == "2b"
    records["6_a05"]["tier1a"]["layers_on_grid"] = 257
    records["2b"]["tier1b"] = {"error": "boom"}
    assert [entry["name"] for entry in screen.select_stage2({"candidates": records})] == ["5c", "1a"]
    records["5c"]["tier1b"]["kl_teacher"]["all"]["mean_kl"] = 0.21
    records["5b"]["tier1b"]["kl_teacher"]["all"]["mean_kl"] = 0.21
    assert [entry["name"] for entry in screen.select_stage2({"candidates": records})] == ["1a"]


def test_candidate_0_is_the_stock_w3_act_g32_snap(toy):
    context = _context(toy)
    built = screen.build_candidate(_specs()["0"], context)
    report = snap_checkpoint_by_kind(
        toy.dirs["stock"], toy.tmp / "snapped", PATHS, {}, default_bits=3, group_size=32, calibration="act",
        channel_weights=context.moments["stock"],
    )  # fmt: skip
    assert built["served_decoder_linear_sha256"] == report["snapped_decoder_linear_sha256"]
    assert built["layers_on_grid"] == len(PATHS)
    stock_error = built["error"]["stock"]["all"]["relative_weighted_squared_error"]["of_sums"]
    assert stock_error == pytest.approx(report["snap_error"]["all"]["relative_weighted_squared_error"]["of_sums"])
    assert set(built["error"]) == {"stock", "b1"}
    assert built["codebook"]["by_levels"]["7"]["levels"] == list(range(-3, 4))
    assert 0.0 <= built["saturation"]["all"]["group_rate"] <= 1.0


def _wrapped(directory: Path) -> ToyModel:
    model = _toy_model(directory)
    with torch.no_grad():
        for path in PATHS:
            parent, name = path.rsplit(".", 1)
            linear = model.get_submodule(path)
            linear.weight.data = linear.weight.data.to(torch.bfloat16)
            setattr(model.get_submodule(parent), name, STEQuantizedLinear.from_linear(linear, bits=3, group_size=64))
    return model


def test_b1_grid_snap_is_the_exploratory_quantizers(toy):
    context = _context(toy)
    spec = load_exploratory_quantizer(toy.config)
    for name, directory in (("b1_600_ref", "b1_600"), ("b1_300_ref", "b1_300"), ("b1_grid_stock", "stock")):
        built = screen.build_candidate(_specs()[name], context)
        model = _wrapped(toy.dirs[directory])
        apply_exploratory_quantizer(model, spec)
        assert built["served_decoder_linear_sha256"] == wrapped_snap_sha256(model)
        assert built["layers_on_grid"] == len(PATHS)
    assert set(context.b1_grid["indices"]) == set(PATHS[4:6])
    other = toy.tmp / "other.safetensors"
    other.write_bytes(toy.clip_file.read_bytes() + b"\0")
    with pytest.raises(ValueError):
        screen.load_b1_grid(other, {path: SHAPES[path] for path in PATHS}, config=toy.config)


def test_projection_only_interpolation_mixes_only_the_decoder_linears(toy):
    context = _context(toy)
    specs = _specs()
    key = f"{PATHS[0]}.weight"
    mixed = screen.master_weight(specs["6_a05"], context.sources, key, "cpu")
    expected = (0.5 * context.sources["b1_300"].get(key).float() + 0.5 * context.sources["b1_600"].get(key).float())
    assert torch.equal(mixed, expected.to(torch.bfloat16))
    one = dict(specs["6_a05"], masters={"b1_300": 0.0, "b1_600": 1.0})
    reference = screen.build_candidate(specs["b1_600_ref"], context)["served_decoder_linear_sha256"]
    assert screen.build_candidate(one, context)["served_decoder_linear_sha256"] == reference
    built = screen.build_candidate(specs["6_a05"], context)
    assert built["served_decoder_linear_sha256"] != reference and built["layers_on_grid"] == len(PATHS)
    served = {}
    screen.build_candidate(specs["6_a05"], context, sink=served.__setitem__)
    assert sorted(served) == sorted(f"{path}.weight" for path in PATHS) and EMBED not in served


def test_smoothing_candidate_is_measured_in_the_original_space(toy):
    context = _context(toy)
    spec = _specs()["3"]
    factors, info = screen.choose_candidate_smoothing(spec, context)
    assert list(factors) == [f"{LAYER}.mlp"] and info["mlps"] == 1
    smoothed = screen.build_candidate(spec, context, smoothing=factors)
    plain = screen.build_candidate(_specs()["0"], context)
    down = f"{LAYER}.mlp.down_proj"
    for name in ("up_proj", "gate_proj", "q_proj"):
        assert smoothed["error"]["stock"]["by_kind"][name] == plain["error"]["stock"]["by_kind"][name]
    smoothed_down = smoothed["error"]["stock"]["by_kind"]["down_proj"]["relative_weighted_squared_error"]["of_sums"]
    plain_down = plain["error"]["stock"]["by_kind"]["down_proj"]["relative_weighted_squared_error"]["of_sums"]
    assert smoothed_down <= plain_down
    assert info["chosen"].get("none", 0) == 0 and smoothed_down < plain_down  # the toy down columns are uneven
    served = {}
    screen.build_candidate(screen._master_spec(spec), context, smoothing=factors, sink=served.__setitem__)
    restored = served[f"{down}.weight"].float() * factors[f"{LAYER}.mlp"].unsqueeze(0)
    assert torch.equal(restored, context.sources["stock"].get(f"{down}.weight").float())  # powers of two: exact


def test_smoothing_gate_passes_a_gated_mlp_and_fails_a_broken_one(toy):
    context = _context(toy)
    factors, _ = screen.choose_candidate_smoothing(_specs()["3"], context)
    ids = torch.randint(0, VOCAB, (1, 24), generator=torch.Generator().manual_seed(1))
    model = _toy_model(toy.dirs["stock"])
    before = {name: value.clone() for name, value in model.state_dict().items()}
    gate = screen.smoothing_gate(model, factors, ids)
    assert gate["passed"] and gate["fp32_mlp_max_relative_diff"] < screen.FP32_RELATIVE_TOLERANCE
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in before.items())
    broken = screen.smoothing_gate(_toy_model(toy.dirs["stock"], BrokenMLP), factors, ids)
    assert not broken["passed"]


def test_write_candidate_dir_replaces_targets_and_carries_the_stock_files(toy):
    weights = {f"{PATHS[0]}.weight": torch.zeros(SHAPES[PATHS[0]], dtype=torch.bfloat16)}
    out = toy.tmp / "candidate"
    written = screen.write_candidate_dir(toy.dirs["b1_300"], out, weights, toy.dirs["stock"])
    tensors = load_file(str(out / "model.safetensors"))
    assert written["replaced"] == 1 and torch.equal(tensors[f"{PATHS[0]}.weight"], weights[f"{PATHS[0]}.weight"])
    assert torch.equal(tensors[f"{PATHS[1]}.weight"], load_file(str(toy.dirs["b1_300"] / "model.safetensors"))[
        f"{PATHS[1]}.weight"])  # fmt: skip
    assert not (out / "optimizer.pt").exists() and (out / "tokenizer.json").exists()
    assert json.loads((out / "config.json").read_text(encoding="utf-8")) == {"from": "stock"}
    with pytest.raises(ValueError, match="not empty"):
        screen.write_candidate_dir(toy.dirs["b1_300"], out, weights, toy.dirs["stock"])
    with pytest.raises(ValueError, match="no weight file"):
        screen.write_candidate_dir(toy.dirs["b1_300"], toy.tmp / "c2", {"absent.weight": torch.zeros(1)},
                                   toy.dirs["stock"])  # fmt: skip


def _requests(path: Path, counts=None):
    counts = counts or screen.STAGE2_SUITES
    rows = [{"id": f"{suite}::{index}", "prompt": "x", "max_tokens": 4} for suite, n in counts.items() for index in
            range(n)]  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_read_requests_holds_exactly_the_stage2_suites(tmp_path):
    assert len(screen.read_requests(_requests(tmp_path / "ok.jsonl"))) == 390
    with pytest.raises(ValueError):
        screen.read_requests(_requests(tmp_path / "bad.jsonl", {"dev_math": 150, "ifeval": 240}))


def test_prep_hashes_tensors_and_describes_the_optimizer(toy):
    handle = __import__("safetensors").safe_open(str(toy.dirs["stock"] / "model.safetensors"), framework="pt")
    assert screen.tensor_sha256(handle, EMBED, chunk_elements=7) == screen.tensor_sha256(handle, EMBED)
    changed = load_file(str(toy.dirs["b1_600"] / "model.safetensors"))
    changed[EMBED] = changed[EMBED].clone()
    changed[EMBED][0, 0] += 1
    changed["model.language_model.norm.weight"] = torch.ones(HIDDEN)
    save_file(changed, str(toy.dirs["b1_600"] / "model.safetensors"))
    targets = {f"{path}.weight" for path in PATHS}
    compared = screen.compare_non_targets({"a": toy.dirs["stock"], "b": toy.dirs["b1_600"]}, targets)
    assert compared["non_target_tensors"] == 2 and compared["identical_in_all"] == 0
    assert compared["differing_count"] == 2 and compared["missing_count"] == {"a": 1, "b": 0}
    assert compared["target_tensors_present"] == {"a": len(PATHS), "b": len(PATHS)}

    params = [nn.Parameter(torch.randn(SHAPES[path])) for path in PATHS]
    optimizer = torch.optim.AdamW(params)
    sum(param.square().sum() for param in params).backward()
    optimizer.step()
    torch.save(optimizer.state_dict(), toy.tmp / "optimizer.pt")
    described = screen.inspect_optimizer(toy.tmp / "optimizer.pt", [SHAPES[path] for path in PATHS])
    assert described["parameters_with_exp_avg_sq"] == len(PATHS) and described["step_counts"] == [1.0]
    assert described["exp_avg_sq_shapes_follow_the_manifest_order"] and "exp_avg_sq" in described["state_keys"]
    assert "not a Fisher" in described["semantics"]
    assert not screen.inspect_optimizer(toy.tmp / "absent.pt", [])["present"]


def test_run_prep_writes_its_json(toy, monkeypatch):
    monkeypatch.setattr(screen, "target_paths", lambda: list(PATHS))
    out = toy.tmp / "prep" / "prep.json"
    report = screen.run_prep(toy.dirs["b1_300"], toy.dirs["b1_600"], toy.dirs["stock"], toy.tmp / "rotation", out)
    assert json.loads(out.read_text(encoding="utf-8"))["comparison"]["identical_in_all"] == 1
    assert report["optimizer"]["present"] is False and report["pinned_sha256_lists"] is None


def test_job_commands_and_plans():
    for stage, timeout, name in (("stage1", "40m", "edgethink-20b-rep-screen"),
                                 ("stage2", "45m", "edgethink-20b-behav-screen")):  # fmt: skip
        command = screen.job_command(stage, bucket="someone/edgethink-runs")
        assert command[:4] == ["hf", "jobs", "run", "--dry-run"]
        assert command[command.index("--timeout") + 1] == timeout and command[command.index("--name") + 1] == name
        assert command[command.index("--flavor") + 1] == "rtx-pro-6000" and "--namespace" not in command
        assert "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0" in command
        assert f"w3_rep_screen.py {stage} --plan" in command[-1]
        assert screen.job_command(stage, bucket="someone/edgethink-runs", submit=True)[3] == "--detach"
    plan = screen.build_plan("stage2", sanity=[{"id": "s"}], max_candidates=2)
    assert plan["requests"] == "rep_screen_20b/stage2/requests.jsonl" and plan["max_candidates"] == 2
    assert plan["stage1_json"] == "rep_screen_20b/stage1/stage1.json"
    assert screen.build_plan("stage1")["masters"] == {
        "b1_600": "tmp_20b/b1_step600_master", "b1_300": "tmp_20b/b1_step300_master"}  # fmt: skip
    with pytest.raises(ValueError):
        screen.build_plan("stage3")


def test_dry_run_submits_nothing(tmp_path, capsys, monkeypatch):
    rows = tmp_path / "rows"
    rows.mkdir()
    for name in screen.STAGES["stage1"]["inputs"]:
        (rows / name).write_text("{}\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(screen.jobs, "run_cli", lambda command: calls.append(command))
    stage = tmp_path / "stage"
    assert screen.main(["submit-stage1", "--bucket", "someone/edgethink-runs", "--rows-dir", str(rows),
                        "--stage-dir", str(stage)]) == 0  # fmt: skip
    printed = capsys.readouterr().out
    assert "hf jobs run --dry-run --name edgethink-20b-rep-screen" in printed and "--timeout 40m" in printed
    assert not calls and not stage.exists()


def _patch_stage(monkeypatch, toy, *, moments_fail=False):
    work = toy.tmp / "work"
    work.mkdir(exist_ok=True)

    def fetch(plan, output_mount, work_dir, needed):
        for source in (toy.moments_file, toy.clip_file):
            (work_dir / source.name).write_bytes(source.read_bytes())
        return {name: toy.dirs[name] for name in {"stock", *needed}}

    def collect(model, rows, out, manifest, device):
        if moments_fail:
            raise RuntimeError("no GPU here")
        out.mkdir(parents=True, exist_ok=True)
        tensors = {key: value * 3 for key, value in load_file(str(toy.moments_file)).items()}
        save_file(tensors, str(out / "activation_moments.safetensors"))
        return {"positions": 10, "by_kind": {}}

    def trace(model, name, rows, positions, device):
        with torch.no_grad():
            hidden = [model(torch.tensor([row["input_ids"]])).logits[0, spans - 1] for row, spans in
                      zip(rows, positions)]  # fmt: skip
        return scorer.ModelTrace(name, hidden, None, None, {"forward_check": {}})

    def kl(reference, student, tokens, groups):
        values = [
            (F.softmax(r, -1) * (F.log_softmax(r, -1) - F.log_softmax(s, -1))).sum(-1)
            for r, s in zip(reference.hidden, student.hidden)
        ]
        return {"all": {"mean_kl": float(torch.cat(values).mean())}}

    monkeypatch.setattr(screen, "fetch_inputs", fetch)
    monkeypatch.setattr(screen.activation_moments, "collect", collect)
    monkeypatch.setattr(screen, "target_paths", lambda: list(PATHS))
    monkeypatch.setattr(screen, "load_b1_grid", functools.partial(screen.load_b1_grid, config=toy.config))
    monkeypatch.setattr(screen, "load_model", lambda path, device: _toy_model(path))
    monkeypatch.setattr(screen, "trace_loaded", trace)
    monkeypatch.setattr(screen, "kl_summary", kl)
    rows = toy.tmp / "probe_rows.jsonl"
    generator = torch.Generator().manual_seed(3)
    lines = [{"id": f"r{index}", "group": group, "input_ids": torch.randint(0, VOCAB, (20,), generator=generator)
              .tolist(), "spans": [[2, 20]]} for index, group in enumerate(("math", "qa", "math"))]  # fmt: skip
    rows.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    plan = screen.build_plan("stage1")
    plan.update(calibration_rows=str(rows), probe_rows=str(rows))
    return plan, work


def test_stage1_records_every_candidate_and_writes_its_json(toy, monkeypatch):
    plan, work = _patch_stage(monkeypatch, toy)
    mount = toy.tmp / "bucket"
    report = screen.run_stage1(plan, output_mount=mount, work=work)
    written = json.loads((mount / "rep_screen_20b" / "stage1" / "stage1.json").read_text(encoding="utf-8"))
    assert written["candidates"].keys() == report["candidates"].keys()
    assert (mount / "rep_screen_20b" / "stage1" / screen.B1_MOMENTS_NAME).exists()
    records = report["candidates"]
    for name in ("0", "1a", "1b", "1c", "2a", "2b", "2c", "3", "5a", "5b", "6_a03", "6_a05", "6_a07", "b1_600_ref"):
        assert "error" not in records[name], (name, records[name].get("error"))
        assert records[name]["tier1a"]["layers_on_grid"] == len(PATHS)
    assert records["3"]["gate"]["passed"] and records["0"]["tier1a"]["matches_recorded_digest"] is False
    assert records["6_a05"]["tier1a"]["label"] == screen.INTERPOLATION_LABEL
    assert records["1b"]["tier1a"]["bpw"]["packed_bpw"] == pytest.approx(3.59375)
    assert records["0"]["tier1b"]["kl_teacher"]["all"]["mean_kl"] > 0
    assert records["b1_600_ref"]["tier1b"]["kl_master"]["all"]["mean_kl"] > 0
    assert records["6_a05"]["tier1b"]["master"] == "b1_600:b1_300*0.5+b1_600*0.5"
    assert report["tier1b_order"] and all("kl_teacher" in records[name]["tier1b"] for name in report["tier1b_order"])
    assert report["passed"]


def test_stage1_goes_on_when_a_step_fails(toy, monkeypatch):
    plan, work = _patch_stage(monkeypatch, toy, moments_fail=True)
    report = screen.run_stage1(plan, output_mount=toy.tmp / "bucket", work=work)
    records = report["candidates"]
    assert "error" in report["steps"]["b1_moments"]
    for name in ("5b", "6_a05", "b1_600_ref"):
        assert "missing" in records[name]["error"]
    for name in ("0", "1a", "2c", "5a"):
        assert "error" not in records[name]
    for name in ("0", "5a"):
        assert "kl_teacher" in records[name]["tier1b"]
    assert "b1_600_ref" not in report["tier1b_order"]


def test_stage2_serves_the_selection_and_deletes_each_checkpoint(toy, monkeypatch):
    plan, work = _patch_stage(monkeypatch, toy)
    mount = toy.tmp / "bucket"
    stage1 = screen.run_stage1(plan, output_mount=mount, work=work)
    winner = next(name for name in stage1["tier1b_order"][1:]
                  if stage1["candidates"][name]["spec"]["family"] == "stock_representation")  # fmt: skip
    for name, record in stage1["candidates"].items():
        if "tier1b" in record and "kl_teacher" in record["tier1b"]:
            kl = {"0": 0.5, winner: 0.1, "b1_600_ref": 0.05, "6_a05": 0.01}.get(name, 0.9)
            record["tier1b"]["kl_teacher"]["all"]["mean_kl"] = kl
    screen.write_json(mount / "rep_screen_20b" / "stage1" / "stage1.json", stage1)
    _requests(mount / "rep_screen_20b" / "stage2" / "requests.jsonl")
    commands = []

    def serve(command):
        description = json.loads(command[-1])
        assert Path(description["model"]).is_dir() and (Path(description["model"]) / "tokenizer.json").exists()
        commands.append(description)
        Path(description["out"]).write_text('{"id": "x"}\n', encoding="utf-8")
        return 0

    plan2 = screen.build_plan("stage2", sanity=[{"id": "sanity"}])
    summary = screen.run_stage2(plan2, output_mount=mount, work=toy.tmp / "work2", candidate_root=toy.tmp / "cands",
                                run=serve)  # fmt: skip
    assert [entry["name"] for entry in summary["selected"]] == ["6_a05", winner]
    assert summary.get("passed"), summary.get("traceback")
    assert len(commands) == len(summary["selected"])
    for entry in summary["selected"]:
        remote = mount / "rep_screen_20b" / "stage2" / entry["name"]
        assert (remote / "completions.jsonl").exists()
        assert json.loads((remote / "candidate.json").read_text(encoding="utf-8"))["label"] == screen.STAGE2_LABEL
        assert not (toy.tmp / "cands" / entry["name"]).exists()
    assert summary["requests"] == 390
    digest = hashlib.sha256((mount / "rep_screen_20b" / "stage2" / "summary.json").read_bytes()).hexdigest()
    assert len(digest) == 64
