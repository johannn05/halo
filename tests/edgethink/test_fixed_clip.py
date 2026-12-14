"""CPU tests of the opt-in exploratory quantizer: fixed clipping factors, bits by kind and group size 32.

The locked path is pinned first: a layer that is not exploratory must give the bytes of an arithmetic written out
here, independent of ``quantization/ste.py``. The toy model has the seven module kinds, so both pilot layouts run
the real pipeline: a clipped snap of a checkpoint, its clipping-factor file, and the trainer's quantizer on top.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from quantization import STEQuantizedLinear, fixed_clip, mixed_precision, ste, wrap_decoder_linears
from quantization.ste import GroupSymmetricQuantizeSTE, snap_weight, ste_quantize

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
EXPLORATORY = REPO_ROOT / "configs" / "edgethink" / "exploratory"
sys.path.insert(0, str(SCRIPTS))

import launcher_common as common  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_fixed_clip_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


qad = _load("train_qad")
HIDDEN, LAYERS = 128, 2
PILOTS = {
    "uniform_w3_g32_act": {"group_size": 32, "bits_by_kind": {}, "fixed_clip_kinds": ["attention", "mlp"]},
    "w4_attn_down_act": {
        "group_size": 64, "bits_by_kind": {"attention": 4, "down_proj": 4},
        "fixed_clip_kinds": ["gate_proj", "up_proj"],
    },
}  # fmt: skip


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, name, nn.Linear(HIDDEN, HIDDEN, bias=False))


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, 2 * HIDDEN, bias=False)
        self.up_proj = nn.Linear(HIDDEN, 2 * HIDDEN, bias=False)
        self.down_proj = nn.Linear(2 * HIDDEN, HIDDEN, bias=False)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn, self.mlp = _Attention(), _Mlp()

    def forward(self, x):
        attention = self.self_attn
        x = x + attention.o_proj(attention.q_proj(x) + attention.k_proj(x) + attention.v_proj(x))
        return x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(x)) * self.mlp.up_proj(x))


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(_Block() for _ in range(LAYERS))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def _stock(seed: int = 0) -> _Toy:
    torch.manual_seed(seed)
    model = _Toy().to(torch.bfloat16)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(1.0 + 4.0 * torch.rand_like(parameter.float()).pow(8).to(parameter.dtype))  # heavy tails
    return model


def _calibrate(tmp_path: Path, pilot: str, seed: int = 0) -> dict:
    """The reference: the diagnostic snap of the toy stock checkpoint under ``act``, and its clipping factors."""
    layout = PILOTS[pilot]
    model = _stock(seed)
    source, out = tmp_path / f"{pilot}_stock", tmp_path / f"{pilot}_snapped"
    source.mkdir()
    stock = {key: value.detach().clone() for key, value in model.state_dict().items()}
    save_file(stock, str(source / "m.safetensors"))
    paths = [name for name, module in model.named_modules() if isinstance(module, nn.Linear)]
    generator = torch.Generator().manual_seed(seed + 1)
    moments = {path: torch.rand(model.get_submodule(path).in_features, generator=generator) for path in paths}
    fixed = {kind for name in layout["fixed_clip_kinds"] for kind in mixed_precision.KIND_GROUPS.get(name, (name,))}
    clip_file = tmp_path / f"{pilot}.clip_factors.safetensors"
    report = mixed_precision.snap_checkpoint_by_kind(
        source, out, paths, layout["bits_by_kind"], default_bits=3, group_size=layout["group_size"],
        calibration_by_kind={kind: "act" for kind in fixed}, channel_weights=moments, clip_factors_out=clip_file,
    )
    config = {
        "name": pilot, "status": "exploratory_diagnostic_not_a_candidate",
        "stock_model": "toy", "stock_revision": "r0",
        "group_size": layout["group_size"], "default_bits": 3, "bits_by_kind": layout["bits_by_kind"],
        "fixed_clip_kinds": layout["fixed_clip_kinds"],
        "clip_factors": {
            "file": str(clip_file), "sha256": report["clip_factors"]["sha256"],
            "bytes": report["clip_factors"]["bytes"], "calibration": "act",
        },
        "reference_snapped_decoder_linear_sha256": report["snapped_decoder_linear_sha256"],
    }  # fmt: skip
    config_path = tmp_path / f"{pilot}.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return {"config": config, "config_path": config_path, "report": report, "snapped": out, "paths": paths}


def _wrapped(seed: int = 0) -> _Toy:
    model = _stock(seed)
    wrap_decoder_linears(model, bits=3, group_size=64)
    return model


def _apply(tmp_path: Path, pilot: str) -> tuple[_Toy, dict, dict, dict]:
    reference = _calibrate(tmp_path, pilot)
    spec = fixed_clip.load_exploratory_quantizer(reference["config_path"])
    model = _wrapped()
    return model, spec, fixed_clip.apply_exploratory_quantizer(model, spec), reference


def _locked_snap(weight: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    """The locked arithmetic, written out: a dynamic absmax scale in BF16, round to nearest even, a BF16 product."""
    q_max = 2 ** (bits - 1) - 1
    w = weight.detach().to(torch.float32)
    scales = (w.abs().unflatten(1, (-1, group_size)).amax(dim=-1) / q_max).clamp_min(1e-8).to(torch.bfloat16)
    expanded = scales.repeat_interleave(group_size, dim=1)
    codes = torch.round(w / expanded.to(torch.float32)).clamp_(-q_max, q_max).to(torch.int8)
    return codes.to(weight.dtype) * expanded.to(weight.dtype)


def _bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()


# ---------------------------------------------------------------------------
# 1. The locked path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits,group_size", [(3, 64), (3, 128), (4, 64)])
def test_a_layer_without_clip_factors_gives_the_locked_bytes(bits, group_size):
    torch.manual_seed(bits * group_size)
    weight = (torch.randn(24, 256) * torch.rand(24, 256).pow(6) * 3).to(torch.bfloat16)
    layer = STEQuantizedLinear(weight.clone(), bits=bits, group_size=group_size)
    expected = _locked_snap(weight, bits, group_size)
    assert not layer.exploratory and layer.clip_factor_index is None and layer.group_clip_factors() is None
    assert _bytes(layer.quantized_weight()) == _bytes(expected)
    assert _bytes(layer.snap_to_grid().snapped_weight) == _bytes(expected)
    assert _bytes(ste_quantize(weight, bits, group_size, clip_factors=None, exploratory=False)) == _bytes(expected)
    x = torch.randn(5, 256).to(torch.bfloat16)
    assert _bytes(layer(x)) == _bytes(F.linear(x, expected))
    assert sorted(layer.state_dict()) == ["weight"] and not list(layer.named_buffers())
    assert "exploratory" not in layer.extra_repr()


def test_the_locked_path_still_refuses_group_size_32_and_clip_factors_without_the_opt_in():
    weight = torch.randn(4, 64).to(torch.bfloat16)
    for call in (
        lambda: snap_weight(weight, 3, 32),
        lambda: ste_quantize(weight, 3, 32),
        lambda: STEQuantizedLinear(weight.clone(), bits=3, group_size=32),
        lambda: ste.compute_group_scales(weight, 3, 32),
    ):
        with pytest.raises(ValueError, match=r"group_size must be one of \(128, 64\)"):
            call()
    layer = STEQuantizedLinear(weight.clone(), bits=3, group_size=64)
    with pytest.raises(ValueError, match="use_exploratory_grid first"):
        layer.attach_clip_factors(torch.zeros(4, 1, dtype=torch.uint8), (1.0,))
    assert ste.SUPPORTED_GROUP_SIZES == (128, 64) and ste.EXPLORATORY_GROUP_SIZES == (32,)


def test_factor_one_on_the_exploratory_path_is_the_dynamic_absmax_snap():
    torch.manual_seed(3)
    weight = torch.randn(8, 128).to(torch.bfloat16)
    layer = STEQuantizedLinear(weight.clone(), bits=3, group_size=64)
    layer.use_exploratory_grid(bits=3, group_size=64)
    layer.attach_clip_factors(torch.zeros(8, 2, dtype=torch.uint8), (1.0, 0.7))
    assert _bytes(layer.quantized_weight()) == _bytes(_locked_snap(weight, 3, 64))


# ---------------------------------------------------------------------------
# 2. The gradient
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_gradient_is_the_identity_and_nothing_flows_through_the_scale(dtype):
    torch.manual_seed(11)
    weight = (torch.randn(6, 64) * (1 + 5 * torch.rand(6, 64).pow(10))).to(dtype)
    layer = STEQuantizedLinear(weight.clone(), bits=3, group_size=64)
    layer.use_exploratory_grid(bits=3, group_size=32)
    index = torch.randint(0, 9, (6, 2), dtype=torch.uint8)
    layer.attach_clip_factors(index, mixed_precision.MSE_CLIP_FACTORS)
    x, target = torch.randn(7, 64).to(dtype), torch.randn(7, 6).to(dtype)

    (layer(x) * target).sum().backward()

    snapped = layer.quantized_weight().detach().clone().requires_grad_(True)
    (F.linear(x, snapped) * target).sum().backward()
    assert torch.equal(layer.weight.grad, snapped.grad)   # dL/dw is dL/dw_hat, element for element

    scales = layer.snap_to_grid().scales.float().repeat_interleave(32, dim=1)
    beyond = layer.weight.detach().float().abs() > 3 * scales
    is_absmax = layer.weight.detach().float().abs() == (
        layer.weight.detach().float().abs().unflatten(1, (-1, 32)).amax(dim=-1).repeat_interleave(32, dim=1)
    )
    assert beyond.any() and not beyond.all()               # some weights are clipped, and they pass the gradient too
    assert torch.equal(layer.weight.grad[beyond], snapped.grad[beyond])
    assert torch.equal(layer.weight.grad[is_absmax], snapped.grad[is_absmax])   # no extra term at the group's absmax

    factors = layer.group_clip_factors().clone().requires_grad_(True)
    leaf = weight.clone().requires_grad_(True)
    out = GroupSymmetricQuantizeSTE.apply(leaf, 3, 32, ste.SCALE_CLAMP_MIN, factors, True)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    assert torch.equal(leaf.grad, grad_out) and factors.grad is None
    assert not layer.clip_factor_index.is_floating_point() and not layer.group_clip_factors().requires_grad


def test_the_locked_function_call_keeps_its_four_gradients():
    weight = torch.randn(4, 64, dtype=torch.float32, requires_grad=True)
    out = GroupSymmetricQuantizeSTE.apply(weight, 3, 64, ste.SCALE_CLAMP_MIN)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    assert torch.equal(weight.grad, grad_out)


# ---------------------------------------------------------------------------
# 3. Step 0: the trainer's quantizer on the stock weights is the reference snap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pilot", sorted(PILOTS))
def test_step_0_snaps_are_the_reference_snap_bit_for_bit_on_every_layer(tmp_path, pilot):
    model, spec, binding, reference = _apply(tmp_path, pilot)
    snapped_files = load_file(str(reference["snapped"] / "m.safetensors"))
    layers = {name: module for name, module in model.named_modules() if isinstance(module, STEQuantizedLinear)}
    assert sorted(layers) == sorted(reference["paths"]) and len(layers) == 7 * LAYERS
    for name, layer in layers.items():
        expected = snapped_files[f"{name}.weight"]
        assert _bytes(layer.snap_to_grid().snapped_weight) == _bytes(expected), name
        assert _bytes(layer.quantized_weight()) == _bytes(expected), name      # the training forward is that snap
    digest = reference["report"]["snapped_decoder_linear_sha256"]
    assert fixed_clip.wrapped_snap_sha256(model) == digest == fixed_clip.verify_reference_snap(model, spec)
    fixed = [name for name, layer in layers.items() if layer.clip_factor_index is not None]
    assert binding["layers_under_fixed_clip_factor"] == len(fixed) == reference["report"]["clip_factors"]["layers"]
    assert binding["clip_factors"]["sha256"] == reference["config"]["clip_factors"]["sha256"]
    assert {layer.group_size for layer in layers.values()} == {PILOTS[pilot]["group_size"]}
    one = mixed_precision.MSE_CLIP_FACTORS.index(1.0)
    assert sum(int((layers[name].clip_factor_index != one).sum()) for name in fixed) > 0   # groups really are clipped


def test_the_mixed_pilot_puts_w4_absmax_on_attention_and_down_proj_only(tmp_path):
    model, _, binding, _ = _apply(tmp_path, "w4_attn_down_act")
    for name, layer in model.named_modules():
        if isinstance(layer, STEQuantizedLinear):
            kind = name.rsplit(".", 1)[-1]
            clipped = kind in ("gate_proj", "up_proj")
            assert layer.bits == (3 if clipped else 4) and (layer.clip_factor_index is not None) == clipped
            assert int(layer.snap_to_grid().codes.abs().max()) <= (3 if clipped else 7)
    assert binding["scale_policy_by_kind"]["down_proj"] == "dynamic_absmax"
    assert binding["scale_policy_by_kind"]["up_proj"] == "fixed_clip_factor"


def test_a_wrong_weight_fails_the_reference_check(tmp_path):
    model, spec, _, _ = _apply(tmp_path, "uniform_w3_g32_act")
    with torch.no_grad():
        model.layers[0].mlp.up_proj.weight[3, 5] += 1.0
    with pytest.raises(ValueError, match="does not reproduce its calibration"):
        fixed_clip.verify_reference_snap(model, spec)


# ---------------------------------------------------------------------------
# 4. Fail closed
# ---------------------------------------------------------------------------


def _respec(tmp_path, reference, **changes):
    config = {**reference["config"], **changes}
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return fixed_clip.load_exploratory_quantizer(path)


def test_a_wrong_hash_a_missing_file_and_a_changed_file_are_refused_before_anything_changes(tmp_path):
    reference = _calibrate(tmp_path, "uniform_w3_g32_act")
    clip = reference["config"]["clip_factors"]
    model = _wrapped()

    wrong_hash = _respec(tmp_path, reference, clip_factors={**clip, "sha256": "0" * 64})
    with pytest.raises(ValueError, match="the configuration binds"):
        fixed_clip.apply_exploratory_quantizer(model, wrong_hash)
    missing = _respec(tmp_path, reference, clip_factors={**clip, "file": str(tmp_path / "absent.safetensors")})
    with pytest.raises(FileNotFoundError, match="nothing is quantized without them"):
        fixed_clip.apply_exploratory_quantizer(model, missing)

    raw = bytearray(Path(clip["file"]).read_bytes())
    raw[-1] ^= 1                                               # one clipping-factor index flipped, same size
    tampered = tmp_path / "tampered.safetensors"
    tampered.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="the configuration binds"):
        changed = _respec(tmp_path, reference, clip_factors={**clip, "file": str(tampered)})
        fixed_clip.apply_exploratory_quantizer(model, changed)
    for layer in model.modules():                              # nothing was moved off the locked grid
        if isinstance(layer, STEQuantizedLinear):
            assert not layer.exploratory and layer.group_size == 64 and layer.clip_factor_index is None


def test_another_group_size_shape_layer_set_or_description_is_refused(tmp_path):
    reference = _calibrate(tmp_path, "uniform_w3_g32_act")
    clip = reference["config"]["clip_factors"]
    with pytest.raises(ValueError, match="describes another quantizer"):          # the file is of group size 32
        fixed_clip.apply_exploratory_quantizer(_wrapped(), _respec(tmp_path, reference, group_size=64))
    with pytest.raises(ValueError, match="describes another quantizer"):          # and of three bits everywhere
        fixed_clip.apply_exploratory_quantizer(_wrapped(), _respec(tmp_path, reference, bits_by_kind={"q_proj": 4}))
    with pytest.raises(ValueError, match="describes another quantizer"):          # and searched for every kind
        fixed_clip.apply_exploratory_quantizer(_wrapped(), _respec(tmp_path, reference, fixed_clip_kinds=["mlp"]))
    with pytest.raises(ValueError, match="describes another quantizer"):
        fixed_clip.apply_exploratory_quantizer(
            _wrapped(), _respec(tmp_path, reference, reference_snapped_decoder_linear_sha256="1" * 64)
        )

    indices, description = mixed_precision.load_clip_factors(clip["file"])

    def rewritten(changed):
        path = tmp_path / "rewritten.safetensors"
        written = mixed_precision.save_clip_factors(path, changed, description)
        return _respec(
            tmp_path, reference,
            clip_factors={**clip, "file": str(path), "sha256": written["sha256"], "bytes": written["bytes"]},
        )

    first = sorted(indices)[0]
    with pytest.raises(ValueError, match="expected uint8"):                       # a tensor of another shape
        fixed_clip.apply_exploratory_quantizer(
            _wrapped(), rewritten({**indices, first: indices[first][:, :-1].contiguous()})
        )
    with pytest.raises(ValueError, match="1 absent, 0 unknown"):                  # a layer without factors
        fixed_clip.apply_exploratory_quantizer(
            _wrapped(), rewritten({name: index for name, index in indices.items() if name != first})
        )
    with pytest.raises(ValueError, match="names factor 9 of 9"):                  # an index that names no factor
        fixed_clip.apply_exploratory_quantizer(
            _wrapped(), rewritten({**indices, first: torch.full_like(indices[first], 9)})
        )


def test_a_configuration_with_a_missing_or_unknown_key_or_a_bad_value_is_refused(tmp_path):
    good = json.loads((EXPLORATORY / "pilot_a_w3_g32_act.json").read_text(encoding="utf-8"))

    def load(config):
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return fixed_clip.load_exploratory_quantizer(path)

    assert load(good)["scale_policy_by_kind"]["q_proj"] == "fixed_clip_factor"
    for broken, message in (
        ({key: value for key, value in good.items() if key != "stock_revision"}, "exactly the keys"),
        ({**good, "learning_rate": 1e-5}, "exactly the keys"),
        ({**good, "group_size": 16}, "neither a supported nor an exploratory size"),
        ({**good, "default_bits": 2}, "bits must be one of"),
        ({**good, "fixed_clip_kinds": ["lm_head"]}, "not a module kind"),
        ({**good, "fixed_clip_kinds": []}, "together or not at all"),
        ({**good, "clip_factors": {**good["clip_factors"], "sha256": "ABC"}}, "not a SHA-256"),
        ({**good, "clip_factors": {"file": "x"}}, "exactly the keys"),
        ({**good, "stock_revision": ""}, "non-empty string"),
    ):
        with pytest.raises(ValueError, match=message):
            load(broken)


def test_the_committed_pilot_configurations_are_the_two_pilots():
    pilot_a = fixed_clip.load_exploratory_quantizer(EXPLORATORY / "pilot_a_w3_g32_act.json")
    pilot_b = fixed_clip.load_exploratory_quantizer(EXPLORATORY / "pilot_b1_w4_attn_down_act.json")
    assert pilot_a["group_size"] == 32 and set(pilot_a["bits_by_kind"].values()) == {3}
    assert set(pilot_a["scale_policy_by_kind"].values()) == {"fixed_clip_factor"}
    assert pilot_a["clip_factors"]["sha256"].startswith("3dba1512") and pilot_a["clip_factors"]["bytes"] == 121604560
    assert pilot_a["reference_snapped_decoder_linear_sha256"].startswith("846965ed")
    assert pilot_b["group_size"] == 64
    assert pilot_b["bits_by_kind"] == {
        "q_proj": 4, "k_proj": 4, "v_proj": 4, "o_proj": 4, "gate_proj": 3, "up_proj": 3, "down_proj": 4,
    }  # fmt: skip
    fixed = sorted(kind for kind, policy in pilot_b["scale_policy_by_kind"].items() if policy == "fixed_clip_factor")
    assert fixed == ["gate_proj", "up_proj"]
    assert pilot_b["clip_factors"]["sha256"].startswith("07efb08d") and pilot_b["clip_factors"]["bytes"] == 34418080
    assert pilot_b["reference_snapped_decoder_linear_sha256"].startswith("c8a33105")
    for spec in (pilot_a, pilot_b):
        assert spec["stock_model"] == common.MODEL_ID and spec["stock_revision"].startswith("4ecc2ba6")
        assert spec["clip_factors"]["file"].startswith("/mnt/halo/calibration/act_full/")


def test_attach_refuses_a_wrong_dtype_shape_factor_or_group_size(tmp_path):
    layer = STEQuantizedLinear(torch.randn(4, 64).to(torch.bfloat16), bits=3, group_size=64)
    layer.use_exploratory_grid(bits=3, group_size=32)
    good = torch.zeros(4, 2, dtype=torch.uint8)
    for index, values, message in (
        (good.to(torch.int64), (1.0,), "must be uint8"),
        (torch.zeros(4, 1, dtype=torch.uint8), (1.0,), "must be uint8 of shape"),
        (good, (1.0, 1.2), r"lie in \(0, 1\]"),
        (good, (), r"lie in \(0, 1\]"),
        (good + 1, (1.0,), "names factor 1 of 1"),
    ):
        with pytest.raises(ValueError, match=message):
            layer.attach_clip_factors(index, values)
    layer.attach_clip_factors(good, (1.0,))
    with pytest.raises(ValueError, match="another group size"):
        layer.use_exploratory_grid(bits=3, group_size=64)
    with pytest.raises(ValueError, match="float32 of shape"):
        wrong = torch.ones(4, 2, dtype=torch.bfloat16)
        ste.compute_group_scales(layer.weight, 3, 32, clip_factors=wrong, exploratory=True)


# ---------------------------------------------------------------------------
# 5. Checkpoints, resume and the sidecar
# ---------------------------------------------------------------------------


def _train(model: nn.Module, steps: int, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.5)
    for _ in range(steps):
        x = (0.05 * torch.randn(4, HIDDEN, generator=generator)).to(torch.bfloat16)
        loss = model(x).float().tanh().square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()


@pytest.mark.parametrize("pilot", sorted(PILOTS))
def test_a_checkpoint_is_the_stock_schema_and_a_reload_reproduces_forward_and_export(tmp_path, pilot):
    model, spec, _, _ = _apply(tmp_path, pilot)
    stock_keys = sorted(_stock().state_dict())
    _train(model, 3, seed=5)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    assert sorted(state) == stock_keys                         # master weights only: no scale policy in the file
    assert all(value.dtype == torch.bfloat16 for value in state.values())
    assert fixed_clip.wrapped_snap_sha256(model) != spec["reference_snapped_decoder_linear_sha256"]  # it trained
    save_file(state, str(tmp_path / "checkpoint.safetensors"))

    resumed = _wrapped()                                       # a fresh process: stock weights, wrapped
    fixed_clip.apply_exploratory_quantizer(resumed, spec)
    fixed_clip.verify_reference_snap(resumed, spec)
    resumed.load_state_dict(load_file(str(tmp_path / "checkpoint.safetensors")), strict=True)
    x = torch.randn(3, HIDDEN).to(torch.bfloat16)
    assert _bytes(resumed(x)) == _bytes(model(x))
    for (name, left), (_, right) in zip(model.named_modules(), resumed.named_modules()):
        if isinstance(left, STEQuantizedLinear):
            a, b = left.snap_to_grid(), right.snap_to_grid()
            assert _bytes(a.snapped_weight) == _bytes(b.snapped_weight) and torch.equal(a.codes, b.codes), name
            assert torch.equal(a.scales, b.scales), name
    assert fixed_clip.wrapped_snap_sha256(resumed) == fixed_clip.wrapped_snap_sha256(model)

    _train(model, 2, seed=9)                                   # and both go on to the same weights
    _train(resumed, 2, seed=9)
    assert all(_bytes(a) == _bytes(b) for a, b in zip(model.state_dict().values(), resumed.state_dict().values()))


def test_the_loader_binds_the_run_and_a_resume_under_another_quantizer_is_refused(tmp_path):
    reference = _calibrate(tmp_path, "w4_attn_down_act")
    spec = fixed_clip.load_exploratory_quantizer(reference["config_path"])
    toy_quantizer = {**common.QUANTIZER, "expected_wrapped_linears": 7 * LAYERS, "allowed_target_prefixes": ["layers"]}
    run = tmp_path / "run"

    def trained():                                    # what Halo loads as the policy on a resume
        model = _stock()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(0.05 * torch.randn_like(parameter.float()).to(parameter.dtype))
        return model

    def launch(output_dir, quantizer_spec, resume_from=None, weights=None):
        state: dict = {}
        weights = weights or (trained if resume_from else _stock)
        base = common.wrapping_loader(lambda: (weights(), None), toy_quantizer, state)
        loader = common.exploratory_loader(base, quantizer_spec, state, (output_dir, {"stage": "qad"}), resume_from)
        loader()
        return state

    state = launch(run, spec)
    sidecar = json.loads((run / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8"))
    recorded = sidecar["quantizer"]
    assert sidecar["step0_snapped_decoder_linear_sha256"] == spec["reference_snapped_decoder_linear_sha256"]
    assert state["step0_snap_sha256"] == spec["reference_snapped_decoder_linear_sha256"]
    assert recorded["clip_factors"]["sha256"] == reference["config"]["clip_factors"]["sha256"]
    assert recorded["clip_factors"]["file"] == reference["config"]["clip_factors"]["file"]
    assert recorded["stock_revision"] == "r0" and recorded["grouping_axis"] == 1 and recorded["group_size"] == 64
    assert recorded["scale_dtype"] == "bfloat16" and recorded["scale_policy_by_kind"]["up_proj"] == "fixed_clip_factor"
    assert recorded["clip_factors"]["tensors"] == 2 * LAYERS and len(recorded["clip_factors"]["factors"]) == 9
    assert len(recorded["clip_factors"]["tensor_names_and_shapes_sha256"]) == 64
    assert recorded["expected_wrapped_linears"] == 258 and recorded["exploratory"] == "w4_attn_down_act"

    with pytest.raises(ValueError, match="does not reproduce its calibration"):
        launch(tmp_path / "not_stock", spec, weights=trained)                 # a fresh run starts on the stock snap
    assert not (tmp_path / "not_stock" / common.QUANTIZER_SIDECAR).exists()

    (run / "checkpoint-25").mkdir()
    resumed = launch(run, spec, resume_from=str(run / "checkpoint-25"))       # trained weights resume on the record
    assert resumed["step0_snap_sha256"] == spec["reference_snapped_decoder_linear_sha256"]
    assert fixed_clip.wrapped_snap_sha256(resumed["model"]) != spec["reference_snapped_decoder_linear_sha256"]
    assert json.loads((run / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8")) == sidecar
    launch(run, spec, resume_from=str(run / "checkpoint-25"), weights=_stock)  # as does a base the trainer reloads
    pinned = run / "pinned" / "checkpoint-25"                                 # and so does a pinned copy,
    pinned.mkdir(parents=True)                                                # which carries the sidecar inside
    (pinned / common.QUANTIZER_SIDECAR).write_bytes((run / common.QUANTIZER_SIDECAR).read_bytes())
    launch(tmp_path / "from_pinned", spec, resume_from=str(pinned))
    for checkpoint in (run / "checkpoint-25", pinned):                        # the locked path reads neither
        with pytest.raises(ValueError, match="records the exploratory quantizer 'w4_attn_down_act'"):
            common.reject_exploratory_checkpoint(checkpoint)
    locked = tmp_path / "locked_run"
    common.write_quantizer_sidecar(locked, common.QUANTIZER, {"stage": "qad"})
    common.reject_exploratory_checkpoint(locked / "checkpoint-500")           # a locked run's checkpoint passes
    common.reject_exploratory_checkpoint(tmp_path / "no_sidecar" / "checkpoint-1")
    launch(tmp_path / "elsewhere", spec, resume_from=str(run / "checkpoint-25"))
    launch(run, spec, resume_from=True)

    other = fixed_clip.load_exploratory_quantizer(_calibrate(tmp_path, "uniform_w3_g32_act")["config_path"])
    with pytest.raises(ValueError, match="records another quantizer"):
        launch(tmp_path / "other_run", other, resume_from=str(run / "checkpoint-25"))
    with pytest.raises(ValueError, match="records another quantizer"):
        launch(run, other)                                                     # nor into the run's directory
    bare = tmp_path / "bare" / "checkpoint-25"
    bare.mkdir(parents=True)
    with pytest.raises(ValueError, match="do not say how they are snapped"):
        launch(tmp_path / "from_bare", spec, resume_from=str(bare))

    for start in ("0" * 64, None):                                            # a run that began on another snap
        elsewhere = tmp_path / f"started_{start}"
        common.write_quantizer_sidecar(
            elsewhere, recorded, {"stage": "qad"} if start is None else {common.STEP0_SNAP_KEY: start}
        )
        with pytest.raises(ValueError, match=f"records a start on the snap {start}"):
            launch(tmp_path / "from_elsewhere", spec, resume_from=str(elsewhere / "checkpoint-25"))
        assert not (tmp_path / "from_elsewhere").exists()

    payload = json.loads((run / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8"))
    payload["quantizer"]["clip_factors"]["sha256"] = "f" * 64
    (run / common.QUANTIZER_SIDECAR).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=r"differing: \['clip_factors'\]"):
        launch(run, spec, resume_from=True)


def test_the_launcher_takes_an_exploratory_quantizer_only_from_the_stock_model(tmp_path, capsys):
    recipe = REPO_ROOT / "configs" / "edgethink" / "recipes" / "qad_w3_g64.yaml"
    config = str(EXPLORATORY / "pilot_a_w3_g32_act.json")
    stock = ["--set", "model_name_or_path=google/gemma-4-E4B-it",
             "--set", "model_revision=4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"]
    assert qad.main([str(recipe), "--dry-run-config", "--exploratory-quantizer", config]) == 2
    assert "the exploratory quantizer binds 'google/gemma-4-E4B-it'" in capsys.readouterr().out
    assert qad.main([str(recipe), "--dry-run-config", "--exploratory-quantizer", config, *stock]) == 0
    printed = capsys.readouterr().out
    assert "pilot_a_w3_g32_act: exploratory_diagnostic_not_a_candidate, not the active grid" in printed
    assert '"group_size": 64' in printed                                       # the recipe's quantizer is untouched
    assert qad.main([str(recipe), "--dry-run-config", "--exploratory-quantizer", config, *stock,
                     "--exploratory-group-size", "32"]) == 2
    assert qad.main([str(recipe), "--dry-run-config", "--exploratory-quantizer", str(tmp_path / "absent.json"),
                     *stock]) == 2
    capsys.readouterr()
    assert qad.main([str(recipe), "--dry-run-config"]) == 0                    # and without the flag nothing changed
    assert "exploratory" not in capsys.readouterr().out


def test_export_snaps_an_exploratory_model_and_reports_the_reference_digest(tmp_path):
    export = _load("export_w3_ptq")
    model, spec, _, reference = _apply(tmp_path, "uniform_w3_g32_act")
    result = export.snap_wrapped_layers(model, digest=True)
    assert result["snapped_decoder_linear_sha256"] == reference["report"]["snapped_decoder_linear_sha256"]
    assert result["wrapped"] == result["exactly_on_grid"] == result["changed_by_snapping"] == 7 * LAYERS
    assert 0.0 < result["share_of_weights_beyond_their_scale"] < 0.2
    snapped_files = load_file(str(reference["snapped"] / "m.safetensors"))
    for name, layer in model.named_modules():
        if isinstance(layer, STEQuantizedLinear):
            assert _bytes(layer.weight) == _bytes(snapped_files[f"{name}.weight"]), name
    plain = _wrapped()
    assert sorted(export.snap_wrapped_layers(plain)) == [
        "changed_by_snapping", "exactly_on_grid", "snaps_to_itself_again", "wrapped",
    ]  # fmt: skip
