"""CPU verification tests for the group-wise symmetric STE quantizer.

Covers verification-gate items 1 (zero-block finiteness), 2 (exact grid
membership), 3 (analytical identity STE) and 10 (export idempotence) from
``docs/preregistration.md`` section 5.3, plus dynamic-grid telemetry,
effective-BPW accounting and the module manifest.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from quantization import ste
from quantization.ste import (
    CHECKPOINT_FORMATS,
    GroupSymmetricQuantizeSTE,
    SnappedLinear,
    STEQuantizedLinear,
    build_module_manifest,
    compute_dynamic_grid_telemetry,
    compute_effective_bpw,
    decoder_linear_bpw,
    expand_group_scales,
    export_snapped_checkpoint,
    load_snapped_checkpoint,
    quantization_levels,
    quantize_to_codes,
    snap_weight,
    ste_quantize,
    write_module_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DTYPES = [torch.bfloat16, torch.float32]
GRID_CASES = [(3, 128), (3, 64), (4, 128), (4, 64)]


def _randn(shape, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=gen).to(dtype)


def _randint(shape, low, high, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(low, high + 1, shape, generator=gen).to(torch.float32)


def reference_quantize(weight, bits, group_size):
    """Independent block-by-block quantizer used only as a test oracle."""
    q_max = 2 ** (bits - 1) - 1
    rows, cols = weight.shape
    out = torch.empty_like(weight)
    for r in range(rows):
        for start in range(0, cols, group_size):
            block = weight[r, start : start + group_size].to(torch.float32)
            scale = torch.maximum(block.abs().max() / q_max, torch.tensor(1e-8))
            scale = scale.to(torch.bfloat16)
            codes = torch.round(block / scale.to(torch.float32)).clamp(-q_max, q_max)
            out[r, start : start + group_size] = codes.to(weight.dtype) * scale.to(weight.dtype)
    return out


# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------


def test_defaults_match_frozen_protocol():
    with open(REPO_ROOT / "configs" / "edgethink" / "protocol.yaml", encoding="utf-8") as handle:
        quant = yaml.safe_load(handle)["quantization"]
    assert ste.DEFAULT_BITS == quant["bits"]
    assert quantization_levels(quant["bits"]) == (quant["q_min"], quant["q_max"])
    assert quantization_levels(4) == (-7, 7)
    assert ste.DEFAULT_GROUP_SIZE == quant["group_size"]
    assert quant["group_dim"] == 1
    assert ste.SCALE_DTYPE == getattr(torch, quant["scale_dtype"])
    assert ste.SCALE_CLAMP_MIN == quant["scale_clamp_min"]
    assert list(ste.TARGET_MODULES) == quant["target_modules"]
    assert list(ste.FROZEN_COMPONENTS) == quant["frozen_components"]


# ---------------------------------------------------------------------------
# Gate test 1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bits,group_size", GRID_CASES)
def test_zero_block_finiteness(dtype, bits, group_size):
    clamp = torch.tensor(1e-8, dtype=torch.float32).to(torch.bfloat16)

    # Fully zero tensor.
    w = torch.zeros(4, 2 * group_size, dtype=dtype, requires_grad=True)
    codes, scales = quantize_to_codes(w, bits, group_size)
    assert torch.isfinite(scales.float()).all()
    assert torch.equal(scales, clamp.expand_as(scales))
    assert not codes.any()

    upstream = _randn(w.shape, dtype, seed=1)
    w_hat = ste_quantize(w, bits, group_size)
    assert torch.isfinite(w_hat.float()).all()
    assert not w_hat.any()
    (w_hat * upstream).sum().backward()
    assert torch.isfinite(w.grad.float()).all()
    assert torch.equal(w.grad, upstream)

    # Mixed tensor: zero groups next to ordinary groups.
    data = _randn((4, 4 * group_size), dtype, seed=2)
    data[0, :group_size] = 0
    data[2, group_size : 3 * group_size] = 0
    data[3] = 0
    w = data.clone().requires_grad_(True)
    codes, scales = quantize_to_codes(w, bits, group_size)
    grouped_codes = codes.unflatten(1, (-1, group_size))
    zero_groups = (data.unflatten(1, (-1, group_size)) == 0).all(dim=-1)
    assert zero_groups.sum() == 1 + 2 + 4
    assert torch.isfinite(scales.float()).all()
    assert (scales[zero_groups] == clamp).all()
    assert not grouped_codes[zero_groups].any()

    w_hat = ste_quantize(w, bits, group_size)
    assert torch.isfinite(w_hat.float()).all()
    assert not w_hat.unflatten(1, (-1, group_size))[zero_groups].any()
    upstream = _randn(w.shape, dtype, seed=3)
    (w_hat * upstream).sum().backward()
    assert torch.isfinite(w.grad.float()).all()
    assert torch.equal(w.grad, upstream)

    # Through the module wrapper.
    layer = STEQuantizedLinear(torch.zeros(3, group_size, dtype=dtype), bits=bits, group_size=group_size)
    out = layer(_randn((5, group_size), dtype, seed=4))
    assert torch.isfinite(out.float()).all()
    assert not out.any()
    out.sum().backward()
    assert torch.isfinite(layer.weight.grad.float()).all()


# ---------------------------------------------------------------------------
# Gate test 2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bits,group_size", GRID_CASES)
def test_exact_grid_membership_and_row_sharding(dtype, bits, group_size):
    q_min, q_max = quantization_levels(bits)
    assert (q_min, q_max) == {3: (-3, 3), 4: (-7, 7)}[bits]

    w = _randn((6, 4 * group_size), dtype, seed=10)
    w[1, 5] = 0
    w[4, group_size + 7] = 0
    w[5, :group_size] = 0

    codes, scales = quantize_to_codes(w, bits, group_size)
    w_hat = ste_quantize(w, bits, group_size)

    # Exact grid membership: every output is literally code * scale.
    expanded = expand_group_scales(scales, group_size)
    assert torch.equal(w_hat, codes.to(dtype) * expanded.to(dtype))
    assert w_hat.dtype == dtype

    # Integer codes within bounds; the absmax element of a live group hits +-q_max.
    assert codes.dtype == torch.int8
    assert int(codes.min()) >= q_min and int(codes.max()) <= q_max
    live = w.unflatten(1, (-1, group_size)).abs().amax(dim=-1) > 0
    assert (codes.unflatten(1, (-1, group_size)).abs().amax(dim=-1)[live] == q_max).all()

    # Exact zero preservation.
    assert (codes[w == 0] == 0).all()
    assert (w_hat[w == 0] == 0).all()

    # Scales: one bf16 value per (row, group), strictly positive and finite.
    assert scales.dtype == torch.bfloat16
    assert scales.shape == (6, 4)
    assert (scales > 0).all() and torch.isfinite(scales.float()).all()

    # Deterministic.
    assert torch.equal(w_hat, ste_quantize(w, bits, group_size))

    # Row-sharding parity: quantizing dim=0 shards separately changes nothing.
    for split in (1, 2, 3):
        shards = torch.split(w, split, dim=0)
        assert torch.equal(torch.cat([ste_quantize(s, bits, group_size) for s in shards]), w_hat)
        shard_codes, shard_scales = zip(*(quantize_to_codes(s, bits, group_size) for s in shards))
        assert torch.equal(torch.cat(shard_codes), codes)
        assert torch.equal(torch.cat(shard_scales), scales)

    # Shape contract.
    with pytest.raises(AssertionError):
        ste_quantize(torch.zeros(4, group_size + 8, dtype=dtype), bits, group_size)
    with pytest.raises(AssertionError):
        ste_quantize(torch.zeros(group_size, dtype=dtype), bits, group_size)
    with pytest.raises(AssertionError):
        ste_quantize(torch.zeros(2, 2, group_size, dtype=dtype), bits, group_size)
    with pytest.raises(AssertionError):
        STEQuantizedLinear.from_linear(nn.Linear(group_size + 8, 4), bits=bits, group_size=group_size)


def test_unsupported_grids_are_rejected():
    w = torch.zeros(2, 128)
    for bits in (2, 5, 8):
        with pytest.raises(ValueError):
            ste_quantize(w, bits, 128)
    for group_size in (32, 100, 256):
        with pytest.raises(ValueError):
            ste_quantize(w, 3, group_size)
    with pytest.raises(ValueError):
        STEQuantizedLinear(w, mode="frozen")


@pytest.mark.parametrize("dtype", DTYPES)
def test_round_half_to_even(dtype):
    # absmax 3.0 with q_max 3 gives scale exactly 1.0, so w / s hits exact ties.
    w = torch.zeros(1, 128, dtype=dtype)
    w[0, :8] = torch.tensor([3.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 1.0], dtype=dtype)
    codes, scales = quantize_to_codes(w, bits=3, group_size=128)
    assert scales.item() == 1.0
    assert codes[0, :8].tolist() == [3, 0, 2, 2, 0, -2, -2, 1]


# ---------------------------------------------------------------------------
# Gate test 3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bits,group_size", GRID_CASES)
def test_analytical_identity_ste_backward(dtype, bits, group_size):
    data = _randn((5, 2 * group_size), dtype, seed=20)
    data[2, :group_size] = 0

    # Forward agrees bit-for-bit with the independent reference quantizer.
    w = data.clone().requires_grad_(True)
    w_hat = GroupSymmetricQuantizeSTE.apply(w, bits, group_size, 1e-8)
    assert torch.equal(w_hat, reference_quantize(data, bits, group_size))

    # Raw function: d(sum(w_hat * G))/dw must be exactly G.
    upstream = _randn(w.shape, dtype, seed=21)
    (w_hat * upstream).sum().backward()
    assert w.grad.dtype == dtype
    assert torch.equal(w.grad, upstream)

    # Scale detachment: a loss touching one non-max element sends gradient to
    # that element only. A live scale would also reach the group's absmax element.
    w = data.clone().requires_grad_(True)
    row, col = 0, 3
    argmax_col = int(data[row, :group_size].float().abs().argmax())
    assert argmax_col != col
    ste_quantize(w, bits, group_size)[row, col].backward()
    expected = torch.zeros_like(data)
    expected[row, col] = 1
    assert torch.equal(w.grad, expected)
    assert w.grad[row, argmax_col] == 0

    # The gradient is independent of the weight values (identity, never clipped to zero).
    w = (data * 37).clone().requires_grad_(True)
    (ste_quantize(w, bits, group_size) * upstream).sum().backward()
    assert torch.equal(w.grad, upstream)


@pytest.mark.parametrize("bits,group_size", GRID_CASES)
def test_analytical_identity_ste_backward_through_linear(bits, group_size):
    # Integer-valued float32 inputs and upstream gradients keep every sum exact,
    # so the analytical gradient can be compared with torch.equal.
    linear = nn.Linear(group_size, 3, bias=True)
    with torch.no_grad():
        linear.weight.copy_(_randn((3, group_size), torch.float32, seed=30))
        linear.bias.copy_(_randn((3,), torch.float32, seed=31))
    layer = STEQuantizedLinear.from_linear(linear, bits=bits, group_size=group_size)
    assert layer.weight is linear.weight and layer.weight.requires_grad

    x = _randint((5, group_size), -3, 3, seed=32)
    upstream = _randint((5, 3), -2, 2, seed=33)

    out = layer(x)
    w_ref = reference_quantize(linear.weight.detach(), bits, group_size)
    assert torch.equal(out, F.linear(x, w_ref, linear.bias))

    out.backward(upstream)
    assert torch.equal(layer.weight.grad, upstream.t() @ x)
    assert torch.equal(layer.bias.grad, upstream.sum(dim=0))


# ---------------------------------------------------------------------------
# Gate test 10
# ---------------------------------------------------------------------------


def test_export_idempotence(tmp_path, monkeypatch):
    torch.manual_seed(40)
    trainer = nn.ModuleDict(
        {
            "q_proj": STEQuantizedLinear.from_linear(nn.Linear(256, 16, bias=False).to(torch.bfloat16)),
            "down_proj": STEQuantizedLinear.from_linear(
                nn.Linear(128, 24, bias=True).to(torch.bfloat16), group_size=64
            ),
        }
    )
    masters = {name: layer.weight.detach().clone() for name, layer in trainer.items()}
    snaps = {name: layer.snap_to_grid() for name, layer in trainer.items()}
    inputs = {
        "q_proj": _randn((7, 256), torch.bfloat16, seed=41),
        "down_proj": _randn((7, 128), torch.bfloat16, seed=42),
    }
    trainer_logits = {name: layer(inputs[name]).detach() for name, layer in trainer.items()}

    for snap in snaps.values():
        assert snap.codes.dtype == torch.int8
        assert snap.scales.dtype == torch.bfloat16
        assert snap.snapped_weight.dtype == torch.bfloat16
        assert snap.bits == 3

    path = tmp_path / "snapped_w3.ckpt"
    payload = export_snapped_checkpoint(trainer, path)
    assert payload["format"] == "snapped_w3_grid_bf16"
    assert payload["format"] in CHECKPOINT_FORMATS
    assert payload["contains_master_shadow_weights"] is False

    # Reloading and running must never invoke the quantizer.
    def _forbidden(*args, **kwargs):
        raise AssertionError("snapped checkpoint was requantized")

    with monkeypatch.context() as patch:
        patch.setattr(ste, "quantize_to_codes", _forbidden)
        loaded = load_snapped_checkpoint(path)
        assert set(loaded) == set(trainer.keys())
        for name, layer in loaded.items():
            assert isinstance(layer, SnappedLinear)
            assert not list(layer.parameters())
            # (a) exact codes, (b) exact bf16 scales.
            assert torch.equal(layer.codes, snaps[name].codes)
            assert layer.scales.dtype == torch.bfloat16
            assert torch.equal(layer.scales, snaps[name].scales)
            assert torch.equal(layer.snapped_weight, snaps[name].snapped_weight)
            assert (layer.bits, layer.group_size) == (snaps[name].bits, snaps[name].group_size)
            # (c) bit-exact forward logits on identical inputs.
            assert torch.equal(layer(inputs[name]), trainer_logits[name])

        # Export of the reloaded state reproduces the same file contents.
        second = tmp_path / "snapped_w3_again.ckpt"
        export_snapped_checkpoint(nn.ModuleDict(loaded), second)
        reloaded = load_snapped_checkpoint(second)
        for name in loaded:
            assert torch.equal(reloaded[name].codes, loaded[name].codes)
            assert torch.equal(reloaded[name].scales, loaded[name].scales)
            assert torch.equal(reloaded[name].snapped_weight, loaded[name].snapped_weight)

    # (d) master shadow weights are untouched and still trainable.
    for name, layer in trainer.items():
        assert torch.equal(layer.weight, masters[name])
        assert layer.weight.requires_grad
        assert layer.weight.dtype == torch.bfloat16
        assert torch.equal(layer(inputs[name]), trainer_logits[name])

    # A single layer exports under the empty path; inconsistent state is refused.
    single = tmp_path / "single.ckpt"
    export_snapped_checkpoint(trainer["q_proj"], single)
    assert list(load_snapped_checkpoint(single)) == [""]
    bad = snaps["q_proj"]
    tampered = ste.SnappedWeight(bad.codes, bad.scales, bad.snapped_weight * 2, bad.bits, bad.group_size)
    with pytest.raises(ValueError):
        SnappedLinear(tampered)


# ---------------------------------------------------------------------------
# Dynamic-grid telemetry
# ---------------------------------------------------------------------------


def _manual_rel_change(prev, curr):
    q_prev = prev.snapped_weight.float()
    q_curr = curr.snapped_weight.float()
    return (torch.linalg.norm(q_curr - q_prev) / torch.linalg.norm(q_prev)).item()


@pytest.mark.parametrize("bits,group_size", GRID_CASES)
def test_dynamic_grid_telemetry_pure_scale_shift(bits, group_size):
    w_prev = _randn((8, 4 * group_size), torch.bfloat16, seed=50)

    # No update: nothing moves.
    same = compute_dynamic_grid_telemetry(w_prev, w_prev.clone(), bits, group_size)
    assert same == {
        "code_flip_rate": 0.0,
        "scale_change_rate": 0.0,
        "rel_dequant_frobenius_change": 0.0,
    }

    # Ordinary noisy update: codes flip, scales move, weights move.
    w_curr = (w_prev.float() + 0.05 * _randn(w_prev.shape, torch.float32, seed=51)).to(torch.bfloat16)
    prev_snap = snap_weight(w_prev, bits, group_size)
    curr_snap = snap_weight(w_curr, bits, group_size)
    normal = compute_dynamic_grid_telemetry(w_prev, w_curr, bits, group_size)
    assert 0.0 < normal["code_flip_rate"] < 1.0
    assert normal["code_flip_rate"] == (prev_snap.codes != curr_snap.codes).float().mean().item()
    assert 0.0 < normal["scale_change_rate"] <= 1.0
    assert normal["rel_dequant_frobenius_change"] == pytest.approx(_manual_rel_change(prev_snap, curr_snap))
    assert normal["rel_dequant_frobenius_change"] > 0.0
    # Snapshots and raw master tensors are interchangeable inputs.
    assert compute_dynamic_grid_telemetry(prev_snap, curr_snap) == normal

    # Pure uniform scale shift W -> c * W with c a power of two: every scale is
    # multiplied by c exactly, no code moves, and Q(cW) = c * Q(W), so the
    # relative Frobenius change is exactly |c - 1|.
    for factor in (2.0, 0.5):
        shifted = compute_dynamic_grid_telemetry(w_prev, w_prev * factor, bits, group_size)
        assert shifted["code_flip_rate"] == 0.0
        assert shifted["scale_change_rate"] == 1.0
        assert shifted["scale_change_rate"] > 0.0
        assert shifted["rel_dequant_frobenius_change"] > 0.0
        assert shifted["rel_dequant_frobenius_change"] == pytest.approx(abs(factor - 1.0), rel=1e-6)

    # Scale shift on half the rows: half the groups change, and the relative
    # change is ||Q(W)[rows]||_F / ||Q(W)||_F.
    w_half = w_prev.clone()
    w_half[:4] *= 2.0
    half = compute_dynamic_grid_telemetry(w_prev, w_half, bits, group_size)
    q_prev = prev_snap.snapped_weight.float()
    assert half["code_flip_rate"] == 0.0
    assert half["scale_change_rate"] == 0.5
    expected = (torch.linalg.norm(q_prev[:4]) / torch.linalg.norm(q_prev)).item()
    assert half["rel_dequant_frobenius_change"] == pytest.approx(expected, rel=1e-6)

    # Zero previous norm is handled without NaN.
    zeros = torch.zeros_like(w_prev)
    assert compute_dynamic_grid_telemetry(zeros, zeros, bits, group_size)["rel_dequant_frobenius_change"] == 0.0
    from_zero = compute_dynamic_grid_telemetry(zeros, w_prev, bits, group_size)
    assert from_zero["rel_dequant_frobenius_change"] == float("inf")
    assert from_zero["scale_change_rate"] == 1.0

    # Mismatched grids are refused.
    with pytest.raises(ValueError):
        compute_dynamic_grid_telemetry(prev_snap, snap_weight(w_prev, 7 - bits, group_size))


# ---------------------------------------------------------------------------
# Effective BPW and module manifest
# ---------------------------------------------------------------------------

HIDDEN = 128
VOCAB = 50


class _Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)


class _MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.up_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.down_proj = nn.Linear(2 * dim, dim, bias=False)


class _Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.self_attn = _Attention(dim)
        self.mlp = _MLP(dim)
        self.input_layernorm = nn.LayerNorm(dim)
        self.post_attention_norm = nn.LayerNorm(dim)


class _Encoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.patch_embedding = nn.Linear(dim, dim)
        self.layers = nn.ModuleList([_Block(dim)])


class _LanguageModel(nn.Module):
    def __init__(self, dim, vocab):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.per_layer_embeddings = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([_Block(dim), _Block(dim)])
        self.norm = nn.LayerNorm(dim)


class _ToyMultimodal(nn.Module):
    def __init__(self, dim=HIDDEN, vocab=VOCAB):
        super().__init__()
        self.vision_tower = _Encoder(dim)
        self.audio_tower = _Encoder(dim)
        self.multi_modal_projector = nn.Linear(dim, dim, bias=False)
        self.language_model = _LanguageModel(dim, vocab)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.lm_head.weight = self.language_model.embed_tokens.weight


def test_effective_bpw_and_module_manifest(tmp_path):
    # --- decoder-linear BPW ---
    assert decoder_linear_bpw(3, 128) == 3.125
    assert decoder_linear_bpw(4, 128) == 4.125
    assert decoder_linear_bpw(3, 64) == 3.25
    assert decoder_linear_bpw(4, 64) == 4.25

    # --- manifest on a toy multimodal + decoder model ---
    model = _ToyMultimodal()
    manifest = build_module_manifest(model, group_size=128)
    by_path = {entry["path"]: entry for entry in manifest["modules"]}
    summary = manifest["summary"]

    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    quantized = {path for path, entry in by_path.items() if entry["quantized"]}
    assert len(quantized) == 2 * 7 == summary["num_quantized_modules"]
    for path in quantized:
        entry = by_path[path]
        assert path.startswith("language_model.layers.")
        assert path.rsplit(".", 1)[-1] in targets
        assert entry["class_name"] == "Linear"
        assert entry["trainable"] and entry["group_divisible"]
        assert entry["component"] == "decoder_linear"
        assert entry["frozen_reason"] is None
        assert entry["tied_with"] == [] and not entry["fused_projection"]
    assert {path.rsplit(".", 1)[-1] for path in quantized} == targets

    # Everything else is frozen, including same-named projections in the towers.
    for path, entry in by_path.items():
        assert entry["trainable"] == entry["quantized"]
        if path.startswith(("vision_tower", "audio_tower")):
            assert not entry["quantized"]
            assert entry["component"] == "multimodal_frozen"
    assert by_path["vision_tower.layers.0.self_attn.q_proj"]["frozen_reason"] == "frozen_component:vision_tower"
    assert by_path["audio_tower.layers.0.mlp.down_proj"]["frozen_reason"] == "frozen_component:audio_tower"
    assert by_path["language_model.embed_tokens"]["frozen_reason"] == "frozen_component:embed_tokens"
    assert (
        by_path["language_model.per_layer_embeddings"]["frozen_reason"]
        == "frozen_component:per_layer_embeddings"
    )
    assert by_path["language_model.layers.0.input_layernorm"]["frozen_reason"] == "frozen_component:norms"
    assert by_path["language_model.layers.1.post_attention_norm"]["frozen_reason"] == "frozen_component:norms"
    assert by_path["language_model.norm"]["frozen_reason"] == "frozen_component:norms"
    assert by_path["lm_head"]["frozen_reason"] == "frozen_component:lm_head"
    assert by_path["multi_modal_projector"]["frozen_reason"] == "not_a_target"

    # Logged shape and counts.
    q_proj = by_path["language_model.layers.0.self_attn.q_proj"]
    assert q_proj["weight_shape"] == [HIDDEN, HIDDEN]
    assert q_proj["param_count"] == HIDDEN * HIDDEN
    assert by_path["language_model.layers.0.mlp.down_proj"]["weight_shape"] == [HIDDEN, 2 * HIDDEN]

    # Tied embedding / LM head detected through shared storage.
    assert by_path["lm_head"]["tied_with"] == ["language_model.embed_tokens.weight"]
    assert by_path["language_model.embed_tokens"]["tied_with"] == ["lm_head.weight"]
    assert summary["tied_groups"] == [["language_model.embed_tokens.weight", "lm_head.weight"]]
    assert summary["fused_projections"] == [] and summary["violations"] == []

    # Deduplicated totals: the tied head is counted once.
    block_linear = 4 * HIDDEN * HIDDEN + 3 * 2 * HIDDEN * HIDDEN
    norm = 2 * HIDDEN
    decoder_params = 2 * block_linear
    text_frozen = 2 * VOCAB * HIDDEN + 2 * 2 * norm + norm + HIDDEN * HIDDEN
    tower = (HIDDEN * HIDDEN + HIDDEN) + block_linear + 2 * norm
    assert summary["decoder_linear_params"] == decoder_params
    assert summary["text_frozen_params"] == text_frozen
    assert summary["multimodal_frozen_params"] == 2 * tower
    assert summary["total_params"] == sum(p.numel() for p in model.parameters())

    # JSON round trip.
    out = write_module_manifest(manifest, tmp_path / "manifests" / "module_manifest.json")
    assert json.loads(out.read_text(encoding="utf-8")) == manifest

    # Fused projections and non-divisible targets are flagged, never silently wrapped.
    class _Fused(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = nn.Linear(128, 384, bias=False)
            self.gate_up_proj = nn.Linear(128, 512, bias=False)
            self.q_proj = nn.Linear(100, 128, bias=False)

    fused = build_module_manifest(_Fused(), group_size=128)
    fused_by_path = {entry["path"]: entry for entry in fused["modules"]}
    assert fused["summary"]["fused_projections"] == ["qkv_proj", "gate_up_proj"]
    assert fused_by_path["qkv_proj"]["fused_projection"] and not fused_by_path["qkv_proj"]["quantized"]
    assert fused_by_path["q_proj"]["quantized"] and fused_by_path["q_proj"]["group_divisible"] is False
    assert len(fused["summary"]["violations"]) == 3

    # --- whole-checkpoint BPW from the manifest totals ---
    report = compute_effective_bpw(
        summary["decoder_linear_params"],
        summary["text_frozen_params"],
        summary["multimodal_frozen_params"],
        bits=3,
        group_size=128,
    )
    assert report["decoder_linear"]["bpw"] == 3.125
    text_params = decoder_params + text_frozen
    text_bits = decoder_params * 3.125 + text_frozen * 16
    full_bits = text_bits + 2 * tower * 16
    assert report["text_only"]["params"] == text_params
    assert report["text_only"]["bpw"] == pytest.approx(text_bits / text_params)
    assert report["multimodal"]["bpw"] == pytest.approx(full_bits / (text_params + 2 * tower))
    assert report["decoder_linear"]["bpw"] < report["text_only"]["bpw"] < report["multimodal"]["bpw"] < 16
    assert report["decoder_linear"]["bytes"] == decoder_params * 3.125 / 8
    assert report["text_only"]["bytes"] == text_bits / 8
    assert report["multimodal"]["bytes"] == full_bits / 8
    assert report["multimodal"]["bytes"] - report["text_only"]["bytes"] == 2 * tower * 2
    assert report["multimodal"]["gb"] == report["multimodal"]["bytes"] / 1e9

    w4 = compute_effective_bpw(decoder_params, text_frozen, 2 * tower, bits=4, group_size=128)
    assert w4["decoder_linear"]["bpw"] == 4.125
    assert w4["text_only"]["bpw"] > report["text_only"]["bpw"]

    # The four checkpoint formats are reported separately.
    formats = report["checkpoint_formats"]
    assert tuple(formats) == CHECKPOINT_FORMATS == (
        "master_shadow_bf16",
        "snapped_w3_grid_bf16",
        "packed_w3",
        "w4_container_w3_codes",
    )
    assert formats["master_shadow_bf16"]["decoder_linear"]["bpw"] == 16.0
    assert formats["snapped_w3_grid_bf16"]["decoder_linear"]["bpw"] == 16.0
    assert formats["packed_w3"]["decoder_linear"]["bpw"] == 3.125
    assert formats["w4_container_w3_codes"]["decoder_linear"]["bpw"] == 4.125
    assert formats["packed_w3"]["text_only"] == report["text_only"]
    assert formats["packed_w3"]["multimodal"] == report["multimodal"]
    assert formats["master_shadow_bf16"]["multimodal"]["bpw"] == 16.0
    assert formats["master_shadow_bf16"]["multimodal"]["bytes"] == 2 * (text_params + 2 * tower)
    json.dumps(report)

    with pytest.raises(ValueError):
        compute_effective_bpw(0)
    with pytest.raises(ValueError):
        compute_effective_bpw(100, group_size=128)
