"""Prompt 23: the fixed-affine SFT arms (``orig``, ``centered``, ``cpdi``) behind ``train_sft.py``.

Halo does not import here. A tiny Gemma-named model stands for the student, a stand-in script calls the names
``train_sft`` patches in Halo's order, and a small trainer fires the callbacks a Halo trainer fires.
"""

from __future__ import annotations

import collections
import copy
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import transformers
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

REPO = Path(__file__).resolve().parents[2]
RECIPES = REPO / "configs" / "edgethink" / "recipes"
SCRIPTS = REPO / "scripts" / "edgethink"
for _entry in (str(REPO), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import affine_sft  # noqa: E402
import deploy_bench_22f as bench  # noqa: E402
import gate12_probe as probe  # noqa: E402
import launcher_common as common  # noqa: E402
import qep_21q as qep  # noqa: E402
import train_qad_21b2 as qad21b2  # noqa: E402
import train_sft  # noqa: E402
from quantization.affine_ste import (  # noqa: E402
    AFFINE_GROUP_SIZE,
    AffineSTEQuantizedLinear,
    affine_dequantize,
    affine_quantize_to_codes,
    build_affine_module_manifest,
    save_affine_params,
)
from quantization.fixed_clip import bf16_bytes_sha256  # noqa: E402
from quantization.mixed_precision import file_sha256, named_digest_sha256  # noqa: E402
from quantization.w3_representations import refine_scales, snap_affine8  # noqa: E402

ARM_RECIPES = {arm: RECIPES / f"affine_sft_23_{arm}.yaml" for arm in affine_sft.ARMS}
SOME_SHA = "ab" * 32
HEADER = list(qad21b2.GEMMA4_MODEL_HEADER_IDS)
IGNORE, PAD, VOCAB, HIDDEN, INTER = -100, 0, 4400, 64, 128
WRAPPED = 7


def _row(*turns: tuple[list[int], list[int]]) -> list[int]:
    ids = [2]
    for user, completion in turns:
        ids += [105, 2364, 107, *user, 106, 107, *HEADER, *completion, 106, 107]
    return ids


ROWS = [_row(([11, 12, 13], [21, 22, 23, 24])), _row(([14], [25, 26]), ([15, 16], [27, 28, 29]))]
SPANS = 3


class _Tiny(nn.Module):
    """One Gemma-named decoder layer in BF16 with an embedding, a norm, a vision linear and a head around it."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(VOCAB, HIDDEN, dtype=torch.bfloat16)
        layer = nn.Module()
        layer.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, name, nn.Linear(HIDDEN, HIDDEN, bias=False, dtype=torch.bfloat16))
        layer.mlp = nn.Module()
        layer.mlp.gate_proj = nn.Linear(HIDDEN, INTER, bias=False, dtype=torch.bfloat16)
        layer.mlp.up_proj = nn.Linear(HIDDEN, INTER, bias=False, dtype=torch.bfloat16)
        layer.mlp.down_proj = nn.Linear(INTER, HIDDEN, bias=False, dtype=torch.bfloat16)
        layer.input_layernorm = nn.LayerNorm(HIDDEN, dtype=torch.bfloat16)
        self.model.language_model.layers = nn.ModuleList([layer])
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False, dtype=torch.bfloat16)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False, dtype=torch.bfloat16)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        layer = self.model.language_model.layers[0]
        hidden = layer.input_layernorm(self.model.language_model.embed_tokens(input_ids))
        attn = layer.self_attn
        hidden = attn.o_proj(attn.q_proj(hidden) + attn.k_proj(hidden) + attn.v_proj(hidden))
        mlp = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(hidden)) * layer.mlp.up_proj(hidden))
        return self.lm_head(hidden + mlp)


def _loss(model: nn.Module, batch) -> torch.Tensor:
    logits = model(batch["input_ids"][:, :-1]).float()
    return F.cross_entropy(logits.reshape(-1, VOCAB), batch["labels"][:, 1:].reshape(-1), ignore_index=IGNORE)


def _decoder_paths(model: nn.Module) -> list[str]:
    manifest = build_affine_module_manifest(model, group_size=AFFINE_GROUP_SIZE)
    return [entry["path"] for entry in manifest["modules"] if entry["quantized"]]


class _World:
    """What the arms read, at toy size: a stock model, a master that differs from it in every decoder linear and
    in its head, the master's calibrated affine parameters, and the packed decoder of the master's snap."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.stock = root / "hub" / qad21b2.STOCK_REVISION
        self.paths = _decoder_paths(_Tiny())
        noise = torch.Generator().manual_seed(1)
        channel = torch.Generator().manual_seed(2)
        state = _Tiny().state_dict()
        self.master_weights, self.scales, self.zero_points, self.codes = {}, {}, {}, {}
        digests = {}
        for path in self.paths:
            weight = state[f"{path}.weight"]
            weight = (weight.float() + 0.02 * torch.randn(weight.shape, generator=noise)).to(torch.bfloat16)
            importance = torch.rand(weight.shape[1], generator=channel) + 0.1
            grid = refine_scales(weight, snap_affine8(weight, AFFINE_GROUP_SIZE, importance, zero_point="int3"), importance)
            self.master_weights[path] = weight
            self.scales[path], self.zero_points[path] = grid.scales.clone(), grid.offsets.clone()
            self.codes[path] = affine_quantize_to_codes(weight, self.scales[path], self.zero_points[path])
            snapped = affine_dequantize(self.codes[path], self.scales[path], self.zero_points[path])
            digests[f"{path}.weight"] = bf16_bytes_sha256(snapped)
        self.snap_sha = named_digest_sha256(digests)

        self.master = root / "runs" / "master" / "checkpoint-350"
        self.master.mkdir(parents=True)
        tensors = {**state, **{f"{path}.weight": weight for path, weight in self.master_weights.items()}}
        tensors["lm_head.weight"] = state["lm_head.weight"] + 1
        save_file(tensors, str(self.master / "model.safetensors"))
        self.master_sha = file_sha256(self.master / "model.safetensors")
        self.params = root / "calibration" / "affine_params.safetensors"
        self.params_sha = save_affine_params(self.params, self.scales, self.zero_points, metadata={})["sha256"]
        self.packed = root / "packed"
        layers = {path: (self.codes[path], self.scales[path], self.zero_points[path]) for path in self.paths}
        self.packed_sha = file_sha256(affine_sft.write_packed_decoder(self.packed, layers))

    def block(self, arm: str, **changes) -> dict:
        block = {
            "arm": arm,
            "non_decoder_source": str(self.stock),
            "start_snap_sha256": self.snap_sha,
            "intermediate_checkpoint_step": None,
            "dither_seed": 20261206 if arm == "cpdi" else None,
            "isolated_from": [],
            "halo_config_sha256": SOME_SHA,
        }
        if arm == "orig":
            block |= {
                "master_checkpoint": str(self.master), "master_sha256": self.master_sha,
                "affine_params_file": str(self.params), "affine_params_sha256": self.params_sha,
            }  # fmt: skip
        else:
            block |= {"packed_checkpoint": str(self.packed), "packed_sha256": self.packed_sha}
        return block | changes

    def plan(self, arm: str, output_dir: Path | None = None, mask: bool = True, **changes) -> dict:
        return {
            "stage": "sft",
            "halo_script": train_sft.SFT_SCRIPT,
            "quantizer": {"allowed_target_prefixes": ["model.language_model"], "expected_wrapped_linears": WRAPPED},
            "output_dir": str(output_dir or self.root / "runs" / f"arm_{arm}"),
            train_sft.MASK_HEADER_KEY: mask,
            affine_sft.AFFINE_SFT_KEY: self.block(arm, **changes),
        }

    def arm(self, arm: str, **changes) -> tuple[_Tiny, dict]:
        model = _Tiny()
        return model, affine_sft.initialize_arm(model, self.plan(arm, **changes), "cpu")


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> _World:
    return _World(tmp_path_factory.mktemp("prompt23"))


def _masters(model: nn.Module) -> dict[str, torch.Tensor]:
    return {path: layer.weight.detach().clone() for path, layer in affine_sft.wrapped_layers(model).items()}


# ---------------------------------------------------------------------------
# Recipes
# ---------------------------------------------------------------------------


def _shipped(arm: str) -> tuple[dict, dict]:
    halo, edge = common.load_recipe(ARM_RECIPES[arm])
    if arm in affine_sft.PUBLIC_ONLY_ARMS and edge[affine_sft.AFFINE_SFT_KEY]["packed_sha256"] is None:
        edge[affine_sft.AFFINE_SFT_KEY]["packed_sha256"] = SOME_SHA
    return halo, edge


def test_the_three_recipes_are_one_recipe_apart_from_the_arm_block_and_the_output_directory():
    recipes = {arm: _shipped(arm) for arm in affine_sft.ARMS}
    plans = {arm: train_sft.validate_sft_recipe(*recipe) for arm, recipe in recipes.items()}
    shared = [{key: value for key, value in halo.items() if key != "output_dir"} for halo, _ in recipes.values()]
    assert shared[0] == shared[1] == shared[2]
    assert len({halo["output_dir"] for halo, _ in recipes.values()}) == 3
    rest = [{key: value for key, value in edge.items() if key != affine_sft.AFFINE_SFT_KEY}
            for _, edge in recipes.values()]  # fmt: skip
    assert rest[0] == rest[1] == rest[2]
    assert len({plan[affine_sft.AFFINE_SFT_KEY]["halo_config_sha256"] for plan in plans.values()}) == 1
    for arm, plan in plans.items():
        block = plan[affine_sft.AFFINE_SFT_KEY]
        assert block["arm"] == arm and plan["mask_assistant_header"] is True
        assert block["start_snap_sha256"] == "785d7c7eb72aea6afc5a8b56edde71062e504c94dc282f8aaa4ceeb9b881bbf6"
        assert Path(block["non_decoder_source"]).name == qad21b2.STOCK_REVISION == Path(plan["student"]).name
        assert 100 <= block["intermediate_checkpoint_step"] <= 150
        assert plan["quantizer"]["grid"] == "5c_nosmooth" and plan["quantizer"]["expected_wrapped_linears"] == 258
        assert plan["runtime_patches"][-1] == train_sft.MASK_HEADER_PATCH and affine_sft.ARM_PATCH in plan["runtime_patches"]
    halo = recipes["orig"][0]
    assert halo["max_steps"] == 350 and halo["lr_scheduler_type"] == "cosine" and halo["weight_decay"] == 0.0
    assert halo["save_steps"] == halo["max_steps"] and halo["save_total_limit"] >= 2
    assert plans["cpdi"][affine_sft.AFFINE_SFT_KEY]["dither_seed"] == qep.BASE_DITHER_SEED
    assert plans["orig"][affine_sft.AFFINE_SFT_KEY]["isolated_from"] == []


def test_a_public_only_recipe_names_no_continuous_master_and_says_where_one_is_kept():
    orig = _shipped("orig")[1][affine_sft.AFFINE_SFT_KEY]
    for arm in affine_sft.PUBLIC_ONLY_ARMS:
        halo, edge = _shipped(arm)
        block = edge[affine_sft.AFFINE_SFT_KEY]
        assert affine_sft.reject_reachable_master(halo, edge) == []
        assert not set(block) & set(affine_sft.MASTER_KEYS)
        # Everything the orig arm reads is under a directory this arm must not see.
        for key in ("master_checkpoint", "affine_params_file"):
            assert any(Path(kept) in Path(orig[key]).parents for kept in block["isolated_from"]), key
        text = ARM_RECIPES[arm].read_text(encoding="utf-8")
        assert orig["master_sha256"] not in text and orig["affine_params_sha256"] not in text
        for key in affine_sft.MASTER_KEYS:
            with pytest.raises(common.RecipeError, match=f"{key} is set"):
                train_sft.validate_sft_recipe(halo, {**edge, affine_sft.AFFINE_SFT_KEY: {**block, key: orig[key]}})
        with pytest.raises(common.RecipeError, match="start_checkpoint is set"):
            train_sft.validate_sft_recipe(halo, {**edge, "start_checkpoint": "runs/x"})
        with pytest.raises(common.RecipeError, match="teacher_model names the path"):
            train_sft.validate_sft_recipe({**halo, "teacher_model": orig["master_checkpoint"]}, edge)
        with pytest.raises(common.RecipeError, match="edgethink.notes.from names the path"):
            train_sft.validate_sft_recipe(halo, {**edge, "notes": {"from": "C:\\masters\\b350"}})
        with pytest.raises(common.RecipeError, match="packed_sha256 is not set"):
            train_sft.validate_sft_recipe(halo, {**edge, affine_sft.AFFINE_SFT_KEY: {**block, "packed_sha256": None}})


@pytest.mark.parametrize(
    ("arm", "halo_change", "block_change", "edge_change", "problem"),
    [
        ("orig", {"weight_decay": 0.01}, {}, {}, "weight_decay is 0.01"),
        ("orig", {}, {"packed_sha256": SOME_SHA}, {}, "packed_sha256 is set"),
        ("orig", {}, {"master_sha256": "6D28"}, {}, "master_sha256 must be a SHA-256"),
        ("orig", {}, {"dither_seed": 3}, {}, "draws no dither"),
        ("cpdi", {}, {"dither_seed": None}, {}, "needs an integer seed"),
        ("cpdi", {}, {"dither_seed": True}, {}, "needs an integer seed"),
        ("centered", {}, {"intermediate_checkpoint_step": 350}, {}, "outside 1..349"),
        ("centered", {"save_total_limit": 1}, {}, {}, "save_total_limit is below 2"),
        ("centered", {}, {"arm": "dither"}, {}, "arm is 'dither'"),
        ("centered", {}, {"surprise": 1}, {}, "unknown keys"),
        ("centered", {"model_name_or_path": "/mnt/halo/runs/x/checkpoint-350"}, {}, {}, "is not edgethink.affine_sft"),
        ("orig", {}, {"non_decoder_source": "/mnt/halo/runs/x/checkpoint-350"}, {}, "from the stock snapshot"),
        ("orig", {}, {}, {"mask_assistant_header": None}, "must be true or false"),
        ("orig", {}, {}, {"quantizer": {"grid": "5c_nosmooth", "bits": 3, "group_size": 64}}, "quantizer.group_size"),
        ("orig", {"use_peft": True}, {}, {}, "use_peft is set"),
        ("orig", {"packing": True}, {}, {}, "packing"),
    ],
)  # fmt: skip
def test_the_validator_names_what_is_wrong(arm, halo_change, block_change, edge_change, problem):
    halo, edge = _shipped(arm)
    edge = {**edge, **edge_change, affine_sft.AFFINE_SFT_KEY: {**edge[affine_sft.AFFINE_SFT_KEY], **block_change}}
    with pytest.raises(common.RecipeError, match=problem):
        train_sft.validate_sft_recipe({**halo, **halo_change}, edge)


def test_affine_sets_change_the_block_and_only_a_recipe_that_has_one(capsys):
    recipe = str(ARM_RECIPES["cpdi"])
    assert train_sft.main([recipe, "--dry-run-config", "--affine-set", "packed_sha256=null"]) == 2
    assert "packed_sha256 is not set" in capsys.readouterr().out
    sets = ["--affine-set", f"packed_sha256={SOME_SHA}", "--affine-set", "intermediate_checkpoint_step=140",
            "--affine-set", "isolated_from=[]"]  # fmt: skip
    assert train_sft.main([recipe, "--dry-run-config", *sets]) == 0
    plan = json.loads(capsys.readouterr().out.split("dry run:")[0])[affine_sft.AFFINE_SFT_KEY]
    assert (plan["packed_sha256"], plan["intermediate_checkpoint_step"], plan["isolated_from"]) == (SOME_SHA, 140, [])
    assert train_sft.main([str(RECIPES / "sft_b1_21a_shortest_natural.yaml"), "--dry-run-config", *sets[:2]]) == 2
    assert "--affine-set needs a recipe with an edgethink.affine_sft block" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# The packed-decoder contract
# ---------------------------------------------------------------------------


def test_the_packed_decoder_is_the_layout_the_deployment_pack_writes_and_reads_back_exactly(world):
    stored = load_file(str(world.packed / affine_sft.PACKED_WEIGHTS_FILE))
    assert sorted(stored) == sorted(path + suffix for path in world.paths for suffix in affine_sft.PACKED_SUFFIXES)
    for path in world.paths:
        codes, scales, zero_points = world.codes[path], world.scales[path], world.zero_points[path]
        snapped = affine_dequantize(codes, scales, zero_points)
        served, exact, _ = bench.pack_layer(bench.LayerGrid(codes, scales, zero_points, snapped, 3), 3, 32, None, None)
        assert exact
        for suffix, tensor in served.items():
            mine = stored[f"{path}.{suffix}"]
            assert mine.dtype == tensor.dtype and torch.equal(mine, tensor), (path, suffix)
        out_features, in_features = codes.shape
        assert stored[path + ".weight_packed"].shape == (out_features, in_features * 3 // 32)
        assert stored[path + ".weight_zero_point"].shape == (out_features * 3 // 32, in_features // 32)
        assert stored[path + ".weight_scale"].dtype == torch.bfloat16
    with safe_open(str(world.packed / affine_sft.PACKED_WEIGHTS_FILE), framework="pt") as handle:
        for path in world.paths:
            codes, scales, zero_points = affine_sft.read_packed_layer(handle, path)
            assert codes.dtype == zero_points.dtype == torch.int8
            assert torch.equal(codes, world.codes[path]) and torch.equal(zero_points, world.zero_points[path])
            assert torch.equal(scales, world.scales[path])
            centered = qep.build_centered_weight(codes, scales, zero_points)
            assert torch.equal(centered, affine_dequantize(world.codes[path], world.scales[path], world.zero_points[path]))
    checked = affine_sft.verify_packed_checkpoint(world.packed, world.packed_sha, world.paths)
    assert checked["sha256"] == world.packed_sha and checked["layers"] == WRAPPED


def test_a_packed_checkpoint_that_is_not_one_is_refused(world, tmp_path):
    layers = {path: (world.codes[path], world.scales[path], world.zero_points[path]) for path in world.paths}
    with pytest.raises(ValueError, match="is not the pinned packed_sha256"):
        affine_sft.verify_packed_checkpoint(world.packed, SOME_SHA, world.paths)
    with pytest.raises(FileNotFoundError, match="holds no model.safetensors"):
        affine_sft.verify_packed_checkpoint(tmp_path / "nothing", SOME_SHA, world.paths)
    short = dict(layers)
    del short[world.paths[-1]]
    file = affine_sft.write_packed_decoder(tmp_path / "short", short)
    with pytest.raises(ValueError, match="lacks 4 packed decoder tensors"):
        affine_sft.verify_packed_checkpoint(tmp_path / "short", file_sha256(file), world.paths)
    # A continuous decoder weight anywhere in the directory, even in a file the arm would not open, is refused.
    continuous = {f"{world.paths[0]}.weight": world.master_weights[world.paths[0]]}
    inside = affine_sft.write_packed_decoder(tmp_path / "inside", layers, extra=continuous)
    with pytest.raises(ValueError, match="holds 1 continuous decoder weights"):
        affine_sft.verify_packed_checkpoint(tmp_path / "inside", file_sha256(inside), world.paths)
    beside = affine_sft.write_packed_decoder(tmp_path / "beside", layers)
    (tmp_path / "beside" / "extra").mkdir()
    save_file(continuous, str(tmp_path / "beside" / "extra" / "master.safetensors"))
    with pytest.raises(ValueError, match="holds 1 continuous decoder weights"):
        affine_sft.verify_packed_checkpoint(tmp_path / "beside", file_sha256(beside), world.paths)
    # Tensors that are no decoder weight (a served checkpoint's embeddings) are not the arm's business.
    served = affine_sft.write_packed_decoder(tmp_path / "served", layers, extra={"lm_head.weight_packed": torch.zeros(2)})
    assert affine_sft.verify_packed_checkpoint(tmp_path / "served", file_sha256(served), world.paths)["layers"] == WRAPPED


def test_snap_and_pack_writes_the_same_pack_from_the_master_and_never_overwrites(world, tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(build_affine_module_manifest(_Tiny(), group_size=AFFINE_GROUP_SIZE)), encoding="utf-8")
    report = affine_sft.snap_and_pack(
        world.master, world.params, world.params_sha, world.snap_sha, tmp_path / "pack", module_manifest=manifest
    )
    assert report["served_decoder_linear_sha256"] == world.snap_sha and report["layers"] == WRAPPED
    assert report["packed_sha256"] == world.packed_sha == file_sha256(tmp_path / "pack" / "model.safetensors")
    with pytest.raises(FileExistsError, match="pack into a new directory"):
        affine_sft.snap_and_pack(
            world.master, world.params, world.params_sha, world.snap_sha, tmp_path / "pack", module_manifest=manifest
        )
    with pytest.raises(ValueError, match="not the expected"):
        affine_sft.snap_and_pack(
            world.master, world.params, world.params_sha, SOME_SHA, tmp_path / "wrong", module_manifest=manifest
        )
    assert not (tmp_path / "wrong").exists()


# ---------------------------------------------------------------------------
# Step 0
# ---------------------------------------------------------------------------


def test_the_three_arms_deploy_the_same_codes_at_step_0_from_different_masters(world):
    arms = {arm: world.arm(arm) for arm in affine_sft.ARMS}
    stock = _Tiny().state_dict()
    for arm, (model, audit) in arms.items():
        assert audit["step0_snap_sha256"] == world.snap_sha and audit["init"]["total_code_mismatches"] == 0
        assert len(audit["codes_0"]) == WRAPPED
        for path in world.paths:
            assert torch.equal(audit["codes_0"][path], world.codes[path]), (arm, path)
        state = model.state_dict()
        outside = [key for key in stock if key.rsplit(".", 1)[0] not in world.paths]
        assert outside and all(torch.equal(state[key], stock[key]) for key in outside)      # the stock bytes, not the master's
        trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        assert trainable == {f"{path}.weight" for path in world.paths}
    for field in ("step0_snap_sha256", "affine_buffers_sha256", "non_decoder_sha256"):
        assert len({audit[field] for _, audit in arms.values()}) == 1, field
    masters = {arm: _masters(model) for arm, (model, _) in arms.items()}
    for path in world.paths:
        snapped = affine_dequantize(world.codes[path], world.scales[path], world.zero_points[path])
        assert torch.equal(masters["orig"][path], world.master_weights[path])
        assert torch.equal(masters["centered"][path], snapped)
        assert not torch.equal(masters["cpdi"][path], snapped) and not torch.equal(masters["cpdi"][path], masters["orig"][path])
    assert arms["cpdi"][1]["init"]["arm_c_dither_stats"] is not None
    assert arms["centered"][1]["init"]["max_master_abs_diff_from_w_hat"] == 0.0
    # What the orig arm did not take from its master: the head the master holds differs from the stock one.
    audit = arms["orig"][1]["inputs"]["master_non_decoder_vs_loaded_model"]
    assert audit["differing"] == 1 and audit["first_differing"] == ["lm_head.weight"]
    assert set(arms["orig"][1]["inputs"]) >= {"master_sha256", "affine_params"}
    assert arms["cpdi"][1]["inputs"]["packed_checkpoint"]["sha256"] == world.packed_sha


def test_an_arm_that_would_deploy_other_codes_or_read_other_inputs_does_not_start(world, tmp_path):
    with pytest.raises(RuntimeError, match="step-0 snapped SHA"):
        world.arm("centered", start_snap_sha256=SOME_SHA)
    with pytest.raises(ValueError, match="not the pinned master_sha256"):
        world.arm("orig", master_sha256=SOME_SHA)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        world.arm("orig", affine_params_sha256=SOME_SHA)
    with pytest.raises(ValueError, match="is not the pinned packed_sha256"):
        world.arm("cpdi", packed_sha256=SOME_SHA)
    model = _Tiny()
    plan = world.plan("centered")
    plan["quantizer"]["expected_wrapped_linears"] = 258
    with pytest.raises(RuntimeError, match="wrapped 7 affine linears, expected 258"):
        affine_sft.initialize_arm(model, plan, "cpu")


def test_a_public_only_arm_reads_the_packed_checkpoint_alone_and_stops_where_a_master_is_mounted(world, monkeypatch):
    # With the master and its affine parameters gone the public arms start; the orig arm cannot.
    opened = []
    real_open = affine_sft.safe_open
    monkeypatch.setattr(affine_sft, "safe_open", lambda path, **kw: opened.append(Path(path)) or real_open(path, **kw))
    monkeypatch.setattr(affine_sft, "verify_affine_params", lambda *a, **k: pytest.fail("read the affine parameters"))
    monkeypatch.setattr(
        affine_sft.fixed_clip_health, "open_weights", lambda *a, **k: pytest.fail("opened a master's weights")
    )
    for arm in affine_sft.PUBLIC_ONLY_ARMS:
        _, audit = world.arm(arm)
        assert audit["step0_snap_sha256"] == world.snap_sha
    assert opened and all(world.packed in path.parents for path in opened)
    for kept in (world.master, world.params, world.master.parent):
        with pytest.raises(RuntimeError, match="a public-only arm runs where the historical master is not"):
            world.arm("cpdi", isolated_from=[str(world.root / "absent"), str(kept)])
    _, audit = world.arm("cpdi", isolated_from=[str(world.root / "absent")])
    assert audit["step0_snap_sha256"] == world.snap_sha


def test_the_dither_is_a_function_of_its_seed_alone_and_leaves_the_training_generator_alone(world):
    torch.manual_seed(123)
    before = torch.random.get_rng_state()
    first = _masters(world.arm("cpdi")[0])
    # _Tiny() reseeds the global generator; what matters is that the dither draws nothing from it.
    model = _Tiny()
    torch.manual_seed(123)
    affine_sft.initialize_arm(model, world.plan("cpdi"), "cpu")
    assert torch.equal(torch.random.get_rng_state(), before)
    torch.manual_seed(999)
    torch.rand(17)
    second = _masters(world.arm("cpdi")[0])
    other_model, other_audit = world.arm("cpdi", dither_seed=7)
    other = _masters(other_model)
    for path in world.paths:
        assert torch.equal(first[path], second[path]) and torch.equal(first[path], model.get_submodule(path).weight)
        assert not torch.equal(first[path], other[path])
        assert torch.equal(other_audit["codes_0"][path], world.codes[path])


def test_the_step_1_loss_and_gradient_are_the_same_bits_in_every_arm(world):
    batch = _Collator()([{"input_ids": ids} for ids in ROWS])
    losses, digests = {}, {}
    for arm in affine_sft.ARMS:
        model, _ = world.arm(arm)
        loss = _loss(model, batch)
        loss.backward()
        losses[arm], digests[arm] = float(loss), qep.compute_wrapped_grad_digest(model)
        assert digests[arm]["grad_l2_norm"] > 0
    assert losses["orig"] == losses["centered"] == losses["cpdi"]
    assert digests["orig"]["grad_sha256"] == digests["centered"]["grad_sha256"] == digests["cpdi"]["grad_sha256"]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class DataCollatorForCompletionOnlyLM:
    """Pads to the longest row and supervises each assistant turn from its header on, header included, as Halo's
    collator of this name does under its padded span policy."""

    def torch_call(self, examples):
        width = max(len(example["input_ids"]) for example in examples)
        input_ids = torch.full((len(examples), width), PAD, dtype=torch.long)
        labels = torch.full((len(examples), width), IGNORE, dtype=torch.long)
        for row, example in enumerate(examples):
            ids = example["input_ids"]
            input_ids[row, : len(ids)] = torch.tensor(ids)
            for position in range(2, len(ids) - 3):
                if ids[position : position + 3] == HEADER and ids[position - 2 : position] == [106, 107]:
                    end = ids.index(106, position + 3)
                    labels[row, position : end + 2] = torch.tensor(ids[position : end + 2])
        return {"input_ids": input_ids, "labels": labels, "attention_mask": (input_ids != PAD).long()}

    def __call__(self, examples, return_tensors=None):
        return self.torch_call(examples)


_Collator = DataCollatorForCompletionOnlyLM


class _Tokenizer:
    def encode(self, text, add_special_tokens=False):
        assert text == train_sft.GEMMA4_MODEL_TURN and add_special_tokens is False
        return list(HEADER)


class _Trainer:
    """Steps a model over ``ROWS`` and fires the callbacks a Halo trainer fires, saving when one asks it to."""

    def __init__(self, model, collator, output_dir: Path, max_steps: int, learning_rate: float, decay: float = 0.0):
        self.model, self.data_collator, self.callbacks = model, collator, []
        self.args = types.SimpleNamespace(output_dir=str(output_dir), save_strategy="steps", save_steps=max_steps)
        self.state = types.SimpleNamespace(global_step=0, max_steps=max_steps, log_history=[])
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        self.optimizer = torch.optim.SGD(trainable, lr=learning_rate, weight_decay=decay)
        self.before_save = None

    def add_callback(self, callback) -> None:
        self.callbacks.append(callback)

    def _fire(self, event: str, control, **kwargs) -> None:
        for callback in self.callbacks:
            getattr(callback, event)(self.args, self.state, control, **kwargs)

    def train(self) -> None:
        control = transformers.TrainerControl()
        self._fire("on_train_begin", control)
        seen = 0
        while self.state.global_step < self.state.max_steps and not control.should_training_stop:
            self._fire("on_step_begin", control)
            batch = self.data_collator([{"input_ids": ids} for ids in ROWS])
            loss = _loss(self.model, batch)
            loss.backward()
            self._fire("on_pre_optimizer_step", control, model=self.model)
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.state.global_step += 1
            seen += int((batch["labels"] != IGNORE).sum())
            self._fire("on_step_end", control)
            logs = {"loss": float(loss), "grad_norm": 1.0, "learning_rate": 0.0, "num_unmasked_output_tokens_seen": seen}
            self._fire("on_log", control, logs=logs)
            if control.should_save or self.state.global_step % self.args.save_steps == 0:
                checkpoint = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
                checkpoint.mkdir(parents=True, exist_ok=True)
                state = {key: value.clone() for key, value in self.model.state_dict().items()}
                if self.before_save is not None:
                    self.before_save(state)
                save_file(state, str(checkpoint / "model.safetensors"))
                control.should_save = False
                self._fire("on_save", control)


def _script(world: _World, log: dict, output_dir: Path, *, max_steps: int = 6, learning_rate: float = 0.5, **trainer):
    """A script with the names ``train_sft`` patches, calling them the way Halo's ``sft.py`` does."""
    module = types.ModuleType("fake_sft_script")
    loaded = collections.namedtuple("PolicyLoad", ["model", "processing_class", "tokenizer", "is_vlm"])
    module.load_policy_model = lambda *a, **k: loaded(_Tiny(), "proc", _Tokenizer(), False)
    module.with_distributed_teardown = lambda main: main
    module._flat_text_collator = lambda *a, **k: DataCollatorForCompletionOnlyLM()
    module.run_trainer = lambda trainer, context, **kwargs: trainer.train()

    def main():
        policy = module.load_policy_model("context", "config")
        collator = module._flat_text_collator(
            "args", types.SimpleNamespace(dataloader_num_workers=0), policy.tokenizer, "parallelism", "hf_config",
            "generation_config", packs_rows=False, masks_completions=True,
        )  # fmt: skip
        log["trainer"] = _Trainer(policy.model, collator, output_dir, max_steps, learning_rate, **trainer)
        log["trainer"].before_save = log.get("before_save")
        module.run_trainer(log["trainer"], "context", method_name="SFT")

    module.main = main
    return module


def _run(world: _World, arm: str, output_dir: Path, log: dict | None = None, *, halo=None, mask=True, stop=None,
         script=None, metrics=None, **changes) -> dict:  # fmt: skip
    log = {} if log is None else log
    plan = world.plan(arm, output_dir, mask, **changes)
    shipped, _ = common.load_recipe(ARM_RECIPES[arm])
    return train_sft.run_halo_script(
        {**shipped, "output_dir": str(output_dir), **(halo or {})}, plan, [],
        module=_script(world, log, output_dir, **(script or {})), enable_attn=lambda: {"changed": True},
        stop_at_step=stop, smoke_metrics=metrics,
    )  # fmt: skip


def test_an_arm_trains_through_the_launcher_with_its_buffers_fixed_and_leaves_its_parity_record(world, tmp_path, capsys):
    out = tmp_path / "cpdi"
    log: dict = {}
    state = _run(world, "cpdi", out, log, intermediate_checkpoint_step=2)
    report = state["arm_report"]
    assert report == json.loads((out / affine_sft.ARM_REPORT_FILE).read_text(encoding="utf-8"))
    assert report["passed"] and report["arm"] == "cpdi" and report["dither_seed"] == 20261206
    assert report["step0_snap_sha256"] == world.snap_sha and report["wrapped_linears"] == WRAPPED
    assert report["inputs"]["packed_checkpoint"]["sha256"] == world.packed_sha
    # The intermediate checkpoint is the arm's own: save_steps alone would save at the last step only.
    assert sorted(report["checkpoints"], key=int) == ["2", "6"] and (out / "checkpoint-2").is_dir()
    assert state["final_checkpoint"] == str(out / "checkpoint-6") and report["global_step"] == 6
    for step, audit in report["checkpoints"].items():
        assert audit["live_buffers"]["scales_identical"] and audit["live_buffers"]["zero_points_identical"]
        assert audit["saved"]["layers_verified"] == WRAPPED and audit["saved_deploys_what_was_live"]
        assert audit["live_codes"]["codes"] == sum(codes.numel() for codes in world.codes.values())
    last = report["checkpoints"]["6"]
    assert last["live_codes"]["flips"] > 0 and last["live_codes"]["snapped_decoder_linear_sha256"] != world.snap_sha
    assert last["saved"]["master_weights_not_equal_to_live"] == 0
    assert report["checkpoints"]["2"]["saved"]["master_weights_not_equal_to_live"] is None
    model = log["trainer"].model
    assert affine_sft.affine_buffers_sha256(model) == report["affine_buffers_sha256"]
    assert affine_sft.non_decoder_sha256(model) == report["non_decoder_sha256"]     # frozen through training
    for path, layer in affine_sft.wrapped_layers(model).items():
        assert torch.equal(layer.affine_scales, world.scales[path])
        assert torch.equal(layer.affine_zero_points, world.zero_points[path])
        assert not layer.affine_scales.requires_grad
    # Step-1 telemetry, the supervised-token curve and the optimizer audit.
    assert report["step1_grad_parity"]["grad_l2_norm"] > 0 and report["step1_log"]["step"] == 1
    assert [row["step"] for row in report["train_curve"]] == [1, 2, 3, 4, 5, 6]
    assert report["optimizer_groups_first_step"]["groups"][0]["weight_decay"] == 0.0
    assert report["non_finite_events"] == 0 and report["trainer_class"] == "_Trainer"
    # The header mask ran: every supervised span lost its three header tokens.
    assert state["header_masking_stats"] == report["header_masking_stats"]
    assert report["header_masking_stats"]["headers_masked"] == report["header_masking_stats"]["spans_checked"] == 6 * SPANS
    assert report["train_curve"][0]["num_unmasked_output_tokens_seen"] == sum(
        len(completion) + 2 for row in ((4,), (2, 3)) for completion in ([0] * n for n in row)
    )
    sidecar = json.loads((out / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8"))
    assert sidecar["quantizer"]["start_snap_sha256"] == world.snap_sha
    assert sidecar["quantizer"]["affine_params"]["sha256"] == world.packed_sha and sidecar["arm"] == "cpdi"
    assert train_sft.report_run(state) == 0
    assert "arm cpdi: step-0 deployed decoder" in capsys.readouterr().out
    measured = _run(world, "centered", tmp_path / "measured", stop=1, metrics=tmp_path / "volume" / "smoke_x.json")
    assert json.loads((tmp_path / "volume" / "smoke_x_arm.json").read_text(encoding="utf-8")) == measured["arm_report"]
    assert json.loads((tmp_path / "volume" / "smoke_x.json").read_text(encoding="utf-8"))["global_step"] == 1
    assert not (out / "edgethink_affine_sft_run_arm.json").exists()
    assert train_sft.report_run({**state, "arm_report": {**report, "passed": False}}) == 1


def test_matched_arms_agree_on_what_they_are_compared_on_and_differ_after_training(world, tmp_path):
    reports = [_run(world, arm, tmp_path / arm, stop=3)["arm_report"] for arm in affine_sft.ARMS]
    assert all(report["passed"] and report["stopped_at_step"] == 3 for report in reports)
    for report in reports:
        report["halo_config_sha256"] = SOME_SHA                     # the toy runs differ in output_dir only
    parity = affine_sft.compare_arm_reports(reports)
    assert parity["passed"] and parity["every_arm_passed"] and parity["steps_compared_for_exposure"] == 3
    assert all(parity["equal"].values()) and parity["arms"] == list(affine_sft.ARMS)
    assert parity["scalars"]["step1_loss"]["identical"] and parity["scalars"]["step1_grad_sha256"]["identical"]
    assert parity["scalars"]["step1_loss"]["spread"] == 0.0

    def changed(index: int, **fields) -> list[dict]:
        return [{**report, **fields} if position == index else report for position, report in enumerate(reports)]

    for field in affine_sft.INVARIANT_FIELDS:
        broken = affine_sft.compare_arm_reports(changed(1, **{field: "other"}))
        assert not broken["passed"] and not broken["equal"][field]
    curve = copy.deepcopy(reports[2]["train_curve"])
    curve[1]["num_unmasked_output_tokens_seen"] += 1
    assert not affine_sft.compare_arm_reports(changed(2, train_curve=curve))["equal"]["supervised_token_exposure"]
    assert not affine_sft.compare_arm_reports(reports[:1])["passed"]
    assert not affine_sft.compare_arm_reports([reports[0], reports[0]])["passed"]
    out = tmp_path / "parity.json"
    paths = []
    for report in reports:
        paths.append(tmp_path / f"{report['arm']}.json")
        paths[-1].write_text(json.dumps(report, default=str), encoding="utf-8")
    assert affine_sft.main(["compare-arms", *map(str, paths), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["passed"]


def test_without_the_mask_the_header_carries_loss_and_the_arms_no_longer_match(world, tmp_path):
    masked = _run(world, "centered", tmp_path / "masked", stop=2)["arm_report"]
    plain = _run(world, "centered", tmp_path / "plain", stop=2, mask=False)["arm_report"]
    assert plain["header_masking_stats"] is None and plain["mask_assistant_header"] is False
    assert masked["header_masking_stats"]["tokens_masked"] == 2 * SPANS * len(HEADER)
    difference = plain["train_curve"][0]["num_unmasked_output_tokens_seen"] - masked["train_curve"][0]["num_unmasked_output_tokens_seen"]
    assert difference == SPANS * len(HEADER)
    assert plain["step1_log"]["loss"] != masked["step1_log"]["loss"]
    parity = affine_sft.compare_arm_reports([{**masked, "arm": "orig"}, plain])
    assert not parity["passed"] and not parity["equal"]["mask_assistant_header"]


def test_a_drifted_buffer_a_decaying_optimizer_and_a_foreign_resume_stop_the_run(world, tmp_path):
    def drift(state: dict) -> None:
        state[f"{world.paths[0]}.affine_scales"] = state[f"{world.paths[0]}.affine_scales"] * 2

    with pytest.raises(ValueError, match="affine buffer drift detected"):
        _run(world, "centered", tmp_path / "drift", {"before_save": drift}, stop=2)

    def other_weights(state: dict) -> None:
        state[f"{world.paths[0]}.weight"] = world.master_weights[world.paths[0]] * 3

    report = _run(world, "centered", tmp_path / "other", {"before_save": other_weights}, stop=2)["arm_report"]
    assert not report["passed"] and not report["checkpoints"]["2"]["saved_deploys_what_was_live"]
    assert report["checkpoints"]["2"]["saved"]["master_weights_not_equal_to_live"] == 1
    with pytest.raises(RuntimeError, match="weight_decay must be exactly 0.0"):
        _run(world, "orig", tmp_path / "decay", stop=2, script={"decay": 0.1})
    with pytest.raises(ValueError, match="a run resumes only from its own"):
        _run(world, "orig", tmp_path / "resume", halo={"resume_from_checkpoint": str(tmp_path / "other" / "checkpoint-2")})
    # A run's own checkpoint resumes when its sidecar records the same binding, and not under another arm's inputs.
    own = tmp_path / "other" / "checkpoint-2"
    with pytest.raises(ValueError):
        _run(world, "orig", tmp_path / "other", halo={"resume_from_checkpoint": str(own)}, stop=2)
    resumed = _run(world, "centered", tmp_path / "other", halo={"resume_from_checkpoint": str(own)}, stop=2)
    assert resumed["arm_report"]["resumed"] is True


# ---------------------------------------------------------------------------
# Default off
# ---------------------------------------------------------------------------


def test_a_recipe_without_the_block_takes_the_launcher_it_always_took(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "affine_sft", None)                # importing it now raises
    halo, edge = common.load_recipe(RECIPES / "sft_b1_21a_shortest_natural.yaml")
    plan = train_sft.validate_sft_recipe(halo, edge)
    assert affine_sft.AFFINE_SFT_KEY not in plan and train_sft.MASK_HEADER_KEY not in plan
    assert plan["runtime_patches"] == [
        common.PER_TOWER_ATTENTION_PATCH,
        "load_policy_model -> wrap_decoder_linears, the exploratory quantizer and the start snap check",
        "run_trainer -> the staged runner (stop step, non-finite guard)",
    ]
    seen: dict = {}
    module = types.ModuleType("fake_sft_script")
    loaded = collections.namedtuple("PolicyLoad", ["model", "processing_class", "tokenizer", "is_vlm"])
    module.load_policy_model = lambda *a, **k: loaded(probe.build_toy_probe_model(0).model, "proc", None, False)
    module.with_distributed_teardown = lambda main: main
    module._flat_text_collator = lambda *a, **k: pytest.fail("the collator was patched")

    def run_trainer(trainer, context, **kwargs):
        seen["callbacks"] = [type(callback).__name__ for callback in trainer.callbacks]

    def main():
        policy = module.load_policy_model("context", "config")
        trainer = types.SimpleNamespace(
            callbacks=[], state=types.SimpleNamespace(global_step=0),
            args=types.SimpleNamespace(output_dir=str(tmp_path / "sft"), save_strategy="steps", save_steps=2),
        )  # fmt: skip
        trainer.add_callback = trainer.callbacks.append
        seen["wrapped"] = sum(isinstance(m, AffineSTEQuantizedLinear) for m in policy.model.modules())
        module.run_trainer(trainer, "context", method_name="SFT")

    module.run_trainer, module.main = run_trainer, main
    toy_plan = {"stage": "sft", "halo_script": train_sft.SFT_SCRIPT, "output_dir": str(tmp_path / "sft"),
                "quantizer": {**common.QUANTIZER, "expected_wrapped_linears": 24}}  # fmt: skip
    state = train_sft.run_halo_script(
        {**halo, "model_name_or_path": str(tmp_path / "base")}, toy_plan, [], module=module,
        enable_attn=lambda: {"changed": True},
    )
    assert state["manifest"]["wrap"]["num_wrapped_modules"] == 24 and seen["wrapped"] == 0
    assert seen["callbacks"] == ["Guard"]                               # no parity callback, no recorder
    assert "arm_report" not in state and "smoke" not in state and "header_masking_stats" not in state
    assert not (tmp_path / "sft" / train_sft.AFFINE_SMOKE_FILE).exists()
    assert train_sft.report_run({**state, "final_step": 0}) == 0


# ---------------------------------------------------------------------------
# The Modal runner
# ---------------------------------------------------------------------------


def _runner(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)
    spec = importlib.util.spec_from_file_location("modal_affine_sft_23_under_test", SCRIPTS / "modal_affine_sft_23.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _value(command: list[str], flag: str, key: str) -> object:
    found = [item.split("=", 1)[1] for at, item in enumerate(command) if command[at - 1] == flag and item.startswith(key + "=")]
    assert len(found) == 1, (flag, key, command)
    return json.loads(found[0])


def test_the_runner_bounds_every_job_and_launches_what_the_recipes_validate(monkeypatch):
    runner = _runner(monkeypatch)
    assert runner.APP_NAME == "edgethink-23-cpdi" and runner.ARMS == affine_sft.ARMS
    assert runner.PUBLIC_ONLY_ARMS == affine_sft.PUBLIC_ONLY_ARMS
    assert runner.SMOKE_TIMEOUT_S <= 6 * 60 and runner.TRAIN_ARM_TIMEOUT_S <= 45 * 60 and runner.SMOKE_STEPS == 5
    for arm in affine_sft.ARMS:
        halo, edge = common.load_recipe(REPO / runner.RECIPES[arm])
        assert halo["output_dir"] == f"/mnt/halo/{runner.RUN_DIRS[arm]}"
        block = edge[affine_sft.AFFINE_SFT_KEY]
        if arm == "orig":
            assert block["affine_params_file"] == f"/mnt/halo/{runner.AFFINE_PARAMS}"
            assert block["affine_params_sha256"] == runner.AFFINE_PARAMS_SHA256
        else:
            assert block["packed_checkpoint"] == f"/mnt/halo/{runner.PACKED_DIR}"
            assert f"/mnt/halo/{runner.SNAPPED_EXPORT}" in block["isolated_from"]
        assert block["start_snap_sha256"] == runner.START_SNAP_SHA256

    (pack,) = runner.pack_commands("r")
    assert pack[1].endswith("affine_sft.py") and pack[2] == "snap-and-pack"
    assert pack[pack.index("--out-dir") + 1] == f"/mnt/halo/{runner.OWN_PACK_DIR}" != f"/mnt/halo/{runner.PACKED_DIR}"

    (train,) = runner.smoke_commands("r", "cpdi")
    assert train[1].endswith("train_sft.py") and train[2].endswith("affine_sft_23_cpdi.yaml")
    assert train[train.index("--stop-at-step") + 1] == "5"
    assert str(_value(train, "--set", "output_dir")).startswith("/tmp/") and _value(train, "--set", "eval_strategy") == "no"
    assert _value(train, "--affine-set", "isolated_from") == [] and not any("packed_" in item for item in train)
    assert train[train.index("--smoke-metrics") + 1] == "/mnt/halo/train_eval/r/smoke_cpdi.json"
    (other,) = runner.smoke_commands("r", "centered", SOME_SHA, runner.OWN_PACK_DIR)
    assert _value(other, "--affine-set", "packed_sha256") == SOME_SHA
    assert _value(other, "--affine-set", "packed_checkpoint") == f"/mnt/halo/{runner.OWN_PACK_DIR}"
    with pytest.raises(ValueError, match="needs --packed-sha256"):
        runner.smoke_commands("r", "cpdi", "", runner.OWN_PACK_DIR)
    with pytest.raises(ValueError, match="reads no packed checkpoint"):
        runner.smoke_commands("r", "orig", SOME_SHA)
    # The command the smoke runs is one the launcher accepts.
    assert train_sft.main([str(REPO / runner.RECIPES["cpdi"]), "--dry-run-config", *train[5:]]) == 0
    assert common.load_recipe(REPO / runner.RECIPES["cpdi"])[1][affine_sft.AFFINE_SFT_KEY]["packed_sha256"] is not None

    (orig,) = runner.train_arm_commands("r", "orig")
    assert "--stop-at-step" not in orig and "--affine-set" not in orig and "--set" not in orig
    assert orig[orig.index("--abort-if-eval-loss-jump-above") + 1] == "0.25"
    (cpdi,) = runner.train_arm_commands("r", "cpdi", intermediate_step=140)
    assert _value(cpdi, "--affine-set", "intermediate_checkpoint_step") == 140
    assert not any(item.startswith("isolated_from=") for item in cpdi)        # the isolation check stays on
    assert cpdi[cpdi.index("--smoke-metrics") + 1] == "/mnt/halo/train_eval/r/affine_sft_cpdi_toend.json"
    (shared,) = runner.train_arm_commands("r", "centered", shared_volume=True)
    assert _value(shared, "--affine-set", "isolated_from") == []
    for command in (orig, cpdi, shared):                                # each is a launch the launcher accepts
        assert train_sft.main([command[2].replace("/opt/edgethink", str(REPO)), "--dry-run-config", *command[5:]]) == 0
    with pytest.raises(ValueError, match="always runs beside its master"):
        runner.train_arm_commands("r", "orig", shared_volume=True)
    with pytest.raises(ValueError, match="arm must be one of"):
        runner.train_arm_commands("r", "dither")

    assert runner.volume_for_arm("orig", "", False) == "main"
    assert runner.volume_for_arm("cpdi", "edgethink-public", False) == "public"
    assert runner.volume_for_arm("cpdi", "", True) == "main"
    with pytest.raises(ValueError, match="may not see the continuous decoder"):
        runner.volume_for_arm("centered", "", False)
    staged = runner.stage_public_commands("r")
    copied_paths = [command[-2] for command in staged if command[0] == "cp"]
    assert copied_paths == [f"/mnt/halo/{relative}" for relative in runner.PUBLIC_INPUTS]
    assert all(command[1] == "-rL" for command in staged if command[0] == "cp")
    assert any(command[0] == "bash" and "-xtype l" in command[-1] for command in staged)
    assert not any("sft_21a" in " ".join(command) or "pregate_21b2" in " ".join(command) for command in staged)
