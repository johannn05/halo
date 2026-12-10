"""Prompt #21B2 mandatory 15-item unit test suite for isolated asymmetric W3 quantizer & QAD header masking.

Tests all 15 locked numerical, STE backward, step-0 parity, save/reload, optimizer resume continuity,
export idempotence, Humming dense 3-bit round-trip, regression protection, QAD header masking (real Gemma 4
tokens + mid-completion + multi-turn tool call + NO_THINK_SENTINEL), and sidecar SHA mismatch gates.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import humming_int3_probe_21c1 as h_int3  # noqa: E402
import launcher_common as common  # noqa: E402
import modal_qad_21b2  # noqa: E402
import pregate_21b2  # noqa: E402
import train_qad_21b2 as qad21b2  # noqa: E402
from evaluation.gemma4_tokenizer import (  # noqa: E402
    EDGETHINK_TRAIN_TEMPLATE,
    GEMMA4_MODEL_ID,
    GEMMA4_MODEL_REVISION,
    NO_THINK_SENTINEL,
    LocalGemma4Tokenizer,
    compile_chat_template,
    training_messages,
)
from quantization.affine_ste import (  # noqa: E402
    AFFINE_GROUP_SIZE,
    AFFINE_PHYSICAL_BPW,
    AFFINE_Q_MAX,
    AFFINE_Q_MIN,
    AffineSnappedLinear,
    AffineSTEQuantizedLinear,
    affine_dequantize,
    affine_quantize_to_codes,
    affine_ste_quantize,
    build_affine_module_manifest,
    build_affine_quantizer_binding,
    load_affine_params,
    save_affine_params,
    snap_affine_weight,
    verify_affine_on_grid,
    verify_affine_params,
    verify_affine_sidecar_binding,
    verify_checkpoint_buffers_unchanged,
    wrap_decoder_linears_affine,
    wrapped_affine_snap_sha256,
)
from quantization.fixed_clip import bf16_bytes_sha256, load_exploratory_quantizer  # noqa: E402
from quantization.mixed_precision import named_digest_sha256  # noqa: E402
from quantization.optim import AdamWBF16, build_cosine_warmup_scheduler  # noqa: E402
from quantization.ste import SCALE_CLAMP_MIN, STEQuantizedLinear, snap_weight  # noqa: E402
from quantization.w3_representations import refine_scales, snap_affine8, verify_on_grid  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _scalar_reference_affine(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zps: torch.Tensor,
    group_size: int = AFFINE_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure scalar-loop reference for round-to-nearest-even asymmetric W3 quantize & BF16 dequantize."""
    out_f, in_f = weight.shape
    codes = torch.empty((out_f, in_f), dtype=torch.int8)
    w_hat = torch.empty((out_f, in_f), dtype=torch.bfloat16)
    w_f = weight.detach().to("cpu", dtype=torch.float32)
    s_bf16 = scales.detach().to("cpu", dtype=torch.bfloat16)
    z_i8 = zps.detach().to("cpu", dtype=torch.int8)
    for r in range(out_f):
        for g in range(in_f // group_size):
            s_val_bf16 = s_bf16[r, g]
            s_val_f = float(s_val_bf16.to(torch.float32).item())
            z_val = int(z_i8[r, g].item())
            for k in range(group_size):
                c_idx = g * group_size + k
                ratio = float(w_f[r, c_idx].item()) / s_val_f
                # Python round() implements round-half-to-even, matching torch.round on finite floats.
                raw = round(ratio) + z_val
                code = max(AFFINE_Q_MIN, min(AFFINE_Q_MAX, int(raw)))
                codes[r, c_idx] = code
                diff_bf16 = torch.tensor(code - z_val, dtype=torch.bfloat16)
                w_hat[r, c_idx] = diff_bf16 * s_val_bf16
    return codes, w_hat


class _TinyGemmaLikeModel(nn.Module):
    """Minimal model matching Gemma 4 decoder naming, frozen norms/embeddings/lm_head, and vision tower."""

    def __init__(self, hidden: int = 64, inter: int = 128, vocab: int = 32, bias: bool = False) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
        layer0 = nn.Module()
        layer0.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer0.self_attn, name, nn.Linear(hidden, hidden, bias=bias, dtype=torch.bfloat16))
        layer0.mlp = nn.Module()
        layer0.mlp.gate_proj = nn.Linear(hidden, inter, bias=bias, dtype=torch.bfloat16)
        layer0.mlp.up_proj = nn.Linear(hidden, inter, bias=bias, dtype=torch.bfloat16)
        layer0.mlp.down_proj = nn.Linear(inter, hidden, bias=bias, dtype=torch.bfloat16)
        layer0.input_layernorm = nn.LayerNorm(hidden, dtype=torch.bfloat16)
        self.model.language_model.layers = nn.ModuleList([layer0])
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.q_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layer = self.model.language_model.layers[0]
        h = layer.input_layernorm(x)
        h = layer.self_attn.o_proj(
            layer.self_attn.q_proj(h) + layer.self_attn.k_proj(h) + layer.self_attn.v_proj(h)
        )
        m = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(h)) * layer.mlp.up_proj(h))
        return self.lm_head(h + m)


def _calibrate_tiny_model(model: nn.Module, seed: int = 123) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    manifest = build_affine_module_manifest(model, group_size=AFFINE_GROUP_SIZE)
    scales, zps, snapped = {}, {}, {}
    for entry in manifest["modules"]:
        if not entry["quantized"]:
            continue
        path = entry["path"]
        w = model.get_submodule(path).weight.detach()
        ch = torch.rand(w.shape[1], generator=gen, dtype=torch.float32) + 0.1
        gs = refine_scales(w, snap_affine8(w, AFFINE_GROUP_SIZE, ch, zero_point="int3"), ch)
        verify_on_grid(gs)
        scales[path] = gs.scales.clone()
        zps[path] = gs.offsets.clone()
        snapped[f"{path}.weight"] = gs.snapped_weight.clone()
    return scales, zps, snapped


# ---------------------------------------------------------------------------
# Test 1: Scalar-reference loop vs vectorized exact bit parity
# ---------------------------------------------------------------------------


def test_01_scalar_reference_vs_vectorized_exact_bit_parity():
    torch.manual_seed(7)
    w = (torch.randn(12, 96, dtype=torch.bfloat16) * 0.35).contiguous()
    ch = torch.rand(96, dtype=torch.float32) + 0.2
    gs = refine_scales(w, snap_affine8(w, AFFINE_GROUP_SIZE, ch, zero_point="int3"), ch)

    ref_codes, ref_what = _scalar_reference_affine(w, gs.scales, gs.offsets, AFFINE_GROUP_SIZE)
    vec_codes = affine_quantize_to_codes(w, gs.scales, gs.offsets, AFFINE_GROUP_SIZE)
    vec_what = affine_dequantize(vec_codes, gs.scales, gs.offsets, AFFINE_GROUP_SIZE)

    assert vec_codes.dtype == torch.int8
    assert vec_what.dtype == torch.bfloat16
    assert torch.equal(vec_codes, ref_codes)
    assert torch.equal(vec_what, ref_what)
    assert torch.equal(vec_what, gs.snapped_weight)
    assert bf16_bytes_sha256(vec_what) == bf16_bytes_sha256(ref_what)


# ---------------------------------------------------------------------------
# Test 2: Codes/ZPs strictly in {0..7}; invalid ZP or non-positive/NaN/Inf scale raises ValueError
# ---------------------------------------------------------------------------


def test_02_code_and_zp_bounds_and_invalid_inputs_rejected():
    scales = torch.full((4, 2), 0.125, dtype=torch.bfloat16)
    zps = torch.tensor([[0, 7], [3, 4], [1, 6], [2, 5]], dtype=torch.int8)
    extreme = torch.tensor(
        [[-1e6, 1e6, 0.0, -1e-20, 1e-20, -3.5, 3.5, 0.0] * 8 for _ in range(4)],
        dtype=torch.bfloat16,
    )
    codes = affine_quantize_to_codes(extreme, scales, zps, AFFINE_GROUP_SIZE)
    assert codes.dtype == torch.int8
    assert int(codes.min()) >= 0 and int(codes.max()) <= 7
    assert int(zps.min()) >= 0 and int(zps.max()) <= 7

    for bad_zp_val in (-1, 8, -128, 127):
        bad_zps = zps.clone()
        bad_zps[0, 0] = bad_zp_val
        with pytest.raises(ValueError, match="affine_zero_points"):
            affine_quantize_to_codes(extreme, scales, bad_zps, AFFINE_GROUP_SIZE)
        with pytest.raises(ValueError, match="affine_zero_points"):
            AffineSTEQuantizedLinear(extreme, scales, bad_zps, group_size=AFFINE_GROUP_SIZE)

    for bad_scale_val in (0.0, -0.05, float("nan"), float("inf"), float("-inf")):
        bad_scales = scales.clone()
        bad_scales[1, 1] = torch.tensor(bad_scale_val, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="affine_scales"):
            affine_quantize_to_codes(extreme, bad_scales, zps, AFFINE_GROUP_SIZE)

    with pytest.raises(ValueError, match="affine_scales"):
        affine_quantize_to_codes(extreme, scales.float(), zps, AFFINE_GROUP_SIZE)
    with pytest.raises(ValueError, match="affine_zero_points"):
        affine_quantize_to_codes(extreme, scales, zps.to(torch.int32), AFFINE_GROUP_SIZE)


# ---------------------------------------------------------------------------
# Test 3: Positive finite BF16 scale clamp enforcement (SCALE_CLAMP_MIN = 1e-8)
# ---------------------------------------------------------------------------


def test_03_scale_clamp_min_enforcement():
    w = torch.zeros((2, 32), dtype=torch.bfloat16)
    zps = torch.zeros((2, 1), dtype=torch.int8)
    at_clamp = torch.full((2, 1), SCALE_CLAMP_MIN, dtype=torch.float32).to(torch.bfloat16)
    assert float(at_clamp[0, 0].float()) >= SCALE_CLAMP_MIN
    codes = affine_quantize_to_codes(w, at_clamp, zps, AFFINE_GROUP_SIZE)
    assert torch.equal(codes, torch.zeros_like(codes))

    below_clamp = torch.nextafter(at_clamp, torch.zeros_like(at_clamp))
    assert float(below_clamp[0, 0].float()) < SCALE_CLAMP_MIN
    with pytest.raises(ValueError, match="SCALE_CLAMP_MIN"):
        affine_quantize_to_codes(w, below_clamp, zps, AFFINE_GROUP_SIZE)


# ---------------------------------------------------------------------------
# Test 4: Constant groups & near-zero subnormal groups produce finite exact grid values
# ---------------------------------------------------------------------------


def test_04_constant_and_subnormal_groups():
    w = torch.stack(
        [
            torch.zeros(64, dtype=torch.bfloat16),
            torch.full((64,), 3.25, dtype=torch.bfloat16),
            torch.full((64,), -2.5, dtype=torch.bfloat16),
            torch.full((64,), 1e-12, dtype=torch.bfloat16),
            torch.cat([torch.zeros(32, dtype=torch.bfloat16), torch.full((32,), -1e-12, dtype=torch.bfloat16)]),
        ],
        dim=0,
    )
    gs = refine_scales(w, snap_affine8(w, AFFINE_GROUP_SIZE, None, zero_point="int3"), None)
    verify_on_grid(gs)
    layer = AffineSTEQuantizedLinear(w.clone(), gs.scales, gs.offsets, group_size=AFFINE_GROUP_SIZE)
    snap = layer.snap_to_grid()
    verify_affine_on_grid(snap)
    assert bool(torch.isfinite(snap.snapped_weight).all())
    assert torch.equal(snap.snapped_weight, gs.snapped_weight)
    x = torch.ones((2, 64), dtype=torch.bfloat16)
    y = layer(x)
    assert bool(torch.isfinite(y).all())


# ---------------------------------------------------------------------------
# Test 5: Edge dimensions (indivisible by 32 rejected; 2560, 10240, 20480 exact tiling)
# ---------------------------------------------------------------------------


def test_05_edge_dimensions_and_gemma4_tiling():
    for bad_in in (0, 1, 31, 33, 48, 63):
        w = torch.zeros((4, bad_in), dtype=torch.bfloat16)
        s = torch.full((4, max(1, bad_in // 32)), 0.1, dtype=torch.bfloat16)
        z = torch.zeros((4, max(1, bad_in // 32)), dtype=torch.int8)
        with pytest.raises(ValueError, match="not divisible"):
            affine_quantize_to_codes(w, s, z, AFFINE_GROUP_SIZE)

    for out_f, in_f in ((8, 2560), (4, 10240), (2, 20480)):
        w = torch.randn((out_f, in_f), dtype=torch.bfloat16) * 0.1
        s = torch.full((out_f, in_f // AFFINE_GROUP_SIZE), 0.05, dtype=torch.bfloat16)
        z = torch.full((out_f, in_f // AFFINE_GROUP_SIZE), 3, dtype=torch.int8)
        snap = snap_affine_weight(w, s, z, AFFINE_GROUP_SIZE)
        verify_affine_on_grid(snap)
        assert snap.codes.shape == (out_f, in_f)
        assert snap.affine_scales.shape == (out_f, in_f // AFFINE_GROUP_SIZE)
        assert AFFINE_PHYSICAL_BPW == pytest.approx(3.59375)


# ---------------------------------------------------------------------------
# Test 6: Rounding-tie (round-to-nearest-even) & lower/upper saturation boundaries
# ---------------------------------------------------------------------------


def test_06_rounding_ties_and_saturation_clipping():
    # Use scale = 1.0 (exact in BF16) and zp = 3 so raw = round(w) + 3.
    scales = torch.ones((1, 1), dtype=torch.bfloat16)
    zps = torch.tensor([[3]], dtype=torch.int8)
    values = [
        -10.0,  # raw=-7 -> clamp 0
        -3.5,   # round(-3.5)=-4 -> raw=-1 -> clamp 0
        -2.5,   # round(-2.5)=-2 -> raw=1
        -1.5,   # round(-1.5)=-2 -> raw=1
        -0.5,   # round(-0.5)=0  -> raw=3
        0.5,    # round(0.5)=0   -> raw=3
        1.5,    # round(1.5)=2   -> raw=5
        2.5,    # round(2.5)=2   -> raw=5
        3.5,    # round(3.5)=4   -> raw=7
        4.5,    # round(4.5)=4   -> raw=7
        10.0,   # raw=13 -> clamp 7
    ]
    expected_prefix = [0, 0, 1, 1, 3, 3, 5, 5, 7, 7, 7]
    row = values + [0.0] * (AFFINE_GROUP_SIZE - len(values))
    expected = expected_prefix + [3] * (AFFINE_GROUP_SIZE - len(values))
    w = torch.tensor([row], dtype=torch.bfloat16)
    codes = affine_quantize_to_codes(w, scales, zps, AFFINE_GROUP_SIZE)
    assert codes[0].tolist() == expected
    w_hat = affine_dequantize(codes, scales, zps, AFFINE_GROUP_SIZE)
    expected_w = [float(c - 3) for c in expected]
    assert w_hat[0].float().tolist() == expected_w


# ---------------------------------------------------------------------------
# Test 7: Exact identity STE backward (interior + clipped) & zero grad on buffers/frozen params
# ---------------------------------------------------------------------------


def test_07_identity_ste_backward_and_frozen_buffers_and_non_targets():
    torch.manual_seed(11)
    w = torch.randn((4, 64), dtype=torch.bfloat16) * 0.2
    w[0, 0] = 50.0   # strongly upper-clipped
    w[0, 1] = -50.0  # strongly lower-clipped
    w_param = nn.Parameter(w.clone())
    scales = torch.full((4, 2), 0.125, dtype=torch.bfloat16)
    zps = torch.full((4, 2), 3, dtype=torch.int8)

    w_q = affine_ste_quantize(w_param, scales, zps, AFFINE_GROUP_SIZE)
    grad_out = torch.randn_like(w_q)
    w_q.backward(grad_out)
    assert w_param.grad is not None
    # Bit-exact identity STE on interior AND clipped weights
    assert torch.equal(w_param.grad, grad_out)
    assert w_param.grad[0, 0].item() == grad_out[0, 0].item()
    assert w_param.grad[0, 1].item() == grad_out[0, 1].item()

    # Model-level check: fixed buffers, biases, vision_tower, embeddings, norms, lm_head get zero grad
    model = _TinyGemmaLikeModel(hidden=64, inter=128, vocab=32, bias=True)
    sc_map, zp_map, _ = _calibrate_tiny_model(model)
    wrap_decoder_linears_affine(model, sc_map, zp_map, group_size=AFFINE_GROUP_SIZE, freeze_non_targets=True)
    x = torch.randn((2, 64), dtype=torch.bfloat16)
    loss = model(x).float().square().mean()
    loss.backward()

    wrapped_layers = [m for m in model.modules() if isinstance(m, AffineSTEQuantizedLinear)]
    assert len(wrapped_layers) == 7
    wrapped_weight_ids = {id(layer.weight) for layer in wrapped_layers}
    for layer in wrapped_layers:
        assert layer.weight.requires_grad
        assert layer.weight.grad is not None and bool(torch.isfinite(layer.weight.grad).all())
        assert not layer.affine_scales.requires_grad and layer.affine_scales.grad is None
        assert not layer.affine_zero_points.requires_grad and layer.affine_zero_points.grad is None
        assert layer.bias is not None and not layer.bias.requires_grad and layer.bias.grad is None
    for name, param in model.named_parameters():
        if id(param) not in wrapped_weight_ids:
            assert not param.requires_grad, f"{name} must be frozen"
            assert param.grad is None, f"{name} received gradient"


# ---------------------------------------------------------------------------
# Test 8: Step-0 byte/digest parity against w3_representations.snap_affine8 + refine_scales
# ---------------------------------------------------------------------------


def test_08_step0_byte_and_digest_parity():
    torch.manual_seed(19)
    model = _TinyGemmaLikeModel(hidden=64, inter=128, vocab=32)
    sc_map, zp_map, expected_snapped = _calibrate_tiny_model(model, seed=99)
    expected_digest = named_digest_sha256({k: bf16_bytes_sha256(v) for k, v in expected_snapped.items()})

    wrap_decoder_linears_affine(model, sc_map, zp_map, group_size=AFFINE_GROUP_SIZE)
    live_digest = wrapped_affine_snap_sha256(model)
    assert live_digest == expected_digest

    for name, mod in model.named_modules():
        if isinstance(mod, AffineSTEQuantizedLinear):
            q_w = mod.quantized_weight()
            ref_w = expected_snapped[f"{name}.weight"]
            assert float((q_w.float() - ref_w.float()).abs().max().item()) == 0.0
            assert bf16_bytes_sha256(q_w) == bf16_bytes_sha256(ref_w)


# ---------------------------------------------------------------------------
# Test 9: Save/reload idempotence
# ---------------------------------------------------------------------------


def test_09_save_reload_idempotence(tmp_path: Path):
    torch.manual_seed(23)
    model_a = _TinyGemmaLikeModel(hidden=64, inter=128, vocab=32)
    sc_map, zp_map, _ = _calibrate_tiny_model(model_a, seed=23)
    wrap_decoder_linears_affine(model_a, sc_map, zp_map, group_size=AFFINE_GROUP_SIZE)

    ckpt_file = tmp_path / "model.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in model_a.state_dict().items()}, str(ckpt_file))

    model_b = _TinyGemmaLikeModel(hidden=64, inter=128, vocab=32)
    # Initialize with dummy valid buffers first, then load_state_dict must overwrite buffers & masters identically.
    dummy_sc = {k: torch.ones_like(v) for k, v in sc_map.items()}
    dummy_zp = {k: torch.zeros_like(v) for k, v in zp_map.items()}
    wrap_decoder_linears_affine(model_b, dummy_sc, dummy_zp, group_size=AFFINE_GROUP_SIZE)
    missing, unexpected = model_b.load_state_dict(load_file(str(ckpt_file)), strict=True)
    assert not missing and not unexpected

    x = torch.randn((3, 64), dtype=torch.bfloat16)
    assert torch.equal(model_a(x), model_b(x))
    assert wrapped_affine_snap_sha256(model_a) == wrapped_affine_snap_sha256(model_b)
    buf_check = verify_checkpoint_buffers_unchanged(tmp_path, sc_map, zp_map)
    assert buf_check["scales_identical"] and buf_check["zero_points_identical"]


# ---------------------------------------------------------------------------
# Test 10: Optimizer (AdamWBF16 & AdamW) step & exact checkpoint resume continuity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("opt_kind", ("adamw_bf16", "adamw"))
def test_10_optimizer_step_and_exact_resume_continuity(tmp_path: Path, opt_kind: str):
    torch.manual_seed(31)
    base_model = _TinyGemmaLikeModel(hidden=64, inter=128, vocab=32)
    sc_map, zp_map, _ = _calibrate_tiny_model(base_model, seed=31)
    wrap_decoder_linears_affine(base_model, sc_map, zp_map, group_size=AFFINE_GROUP_SIZE)
    init_state = copy.deepcopy(base_model.state_dict())

    batches = [torch.randn((2, 64), dtype=torch.bfloat16) for _ in range(3)]
    targets = [torch.randn((2, 32), dtype=torch.bfloat16) for _ in range(3)]

    def make_opt(model: nn.Module):
        params = [p for p in model.parameters() if p.requires_grad]
        if opt_kind == "adamw_bf16":
            return AdamWBF16(params, lr=1e-3, seed=77)
        return torch.optim.AdamW(params, lr=1e-3)

    # Uninterrupted 3 steps (0 -> 1 -> 2 -> 3)
    m_unint = copy.deepcopy(base_model)
    m_unint.load_state_dict(init_state)
    opt_u = make_opt(m_unint)
    sched_u = build_cosine_warmup_scheduler(opt_u, total_steps=3, warmup_steps=1)
    losses_u = []
    for step in range(3):
        opt_u.zero_grad(set_to_none=True)
        loss = F.mse_loss(m_unint(batches[step]).float(), targets[step].float())
        loss.backward()
        opt_u.step()
        sched_u.step()
        losses_u.append(float(loss.item()))

    # Staged: 0 -> 2, save, reload fresh model/optimizer/scheduler, run step 2 -> 3
    m_stage = copy.deepcopy(base_model)
    m_stage.load_state_dict(init_state)
    opt_s = make_opt(m_stage)
    sched_s = build_cosine_warmup_scheduler(opt_s, total_steps=3, warmup_steps=1)
    for step in range(2):
        opt_s.zero_grad(set_to_none=True)
        loss = F.mse_loss(m_stage(batches[step]).float(), targets[step].float())
        loss.backward()
        opt_s.step()
        sched_s.step()

    ckpt_path = tmp_path / f"ckpt_{opt_kind}.pt"
    torch.save(
        {
            "model": m_stage.state_dict(),
            "optimizer": opt_s.state_dict(),
            "scheduler": sched_s.state_dict(),
        },
        ckpt_path,
    )

    m_res = copy.deepcopy(base_model)
    opt_r = make_opt(m_res)
    sched_r = build_cosine_warmup_scheduler(opt_r, total_steps=3, warmup_steps=1)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_res.load_state_dict(payload["model"])
    opt_r.load_state_dict(payload["optimizer"])
    sched_r.load_state_dict(payload["scheduler"])

    opt_r.zero_grad(set_to_none=True)
    loss_step3 = F.mse_loss(m_res(batches[2]).float(), targets[2].float())
    loss_step3.backward()
    opt_r.step()
    sched_r.step()

    assert float(loss_step3.item()) == losses_u[2]
    assert wrapped_affine_snap_sha256(m_res) == wrapped_affine_snap_sha256(m_unint)
    for k in m_unint.state_dict():
        assert torch.equal(m_res.state_dict()[k], m_unint.state_dict()[k]), f"mismatch on {k}"
    # Buffers stayed 100% invariant after optimizer steps
    for name, mod in m_res.named_modules():
        if isinstance(mod, AffineSTEQuantizedLinear):
            assert torch.equal(mod.affine_scales, sc_map[name])
            assert torch.equal(mod.affine_zero_points, zp_map[name])


# ---------------------------------------------------------------------------
# Test 11: Snapped BF16 export idempotence (snap(export) == export, max_abs_diff == 0.0)
# ---------------------------------------------------------------------------


def test_11_snapped_bf16_export_idempotence():
    torch.manual_seed(41)
    w = torch.randn((32, 128), dtype=torch.bfloat16) * 0.25
    gs = refine_scales(w, snap_affine8(w, AFFINE_GROUP_SIZE, None, zero_point="int3"), None)
    layer = AffineSTEQuantizedLinear(w.clone(), gs.scales, gs.offsets, group_size=AFFINE_GROUP_SIZE)
    snap1 = layer.snap_to_grid()
    export_w = snap1.snapped_weight
    snap2 = snap_affine_weight(export_w, gs.scales, gs.offsets, AFFINE_GROUP_SIZE)
    assert torch.equal(snap2.snapped_weight, export_w)
    assert torch.equal(snap2.codes, snap1.codes)
    assert float((snap2.snapped_weight.float() - export_w.float()).abs().max().item()) == 0.0

    frozen = AffineSnappedLinear.from_affine_ste_linear(layer)
    x = torch.randn((4, 128), dtype=torch.bfloat16)
    assert torch.equal(frozen(x), layer(x))


# ---------------------------------------------------------------------------
# Test 12: Native Humming dense 3-bit packing parity (codes dim=1 + zp dim=0 -> exact w_hat)
# ---------------------------------------------------------------------------


def test_12_humming_dense_int3_packing_roundtrip_parity():
    torch.manual_seed(53)
    for shape in ((32, 2560), (64, 512), (32, 1024)):
        w = torch.randn(shape, dtype=torch.bfloat16) * 0.3
        gs = refine_scales(w, snap_affine8(w, AFFINE_GROUP_SIZE, None, zero_point="int3"), None)
        layer = AffineSTEQuantizedLinear(w, gs.scales, gs.offsets, group_size=AFFINE_GROUP_SIZE)
        snap = layer.snap_to_grid()

        wp = h_int3.pack_dense_int3(snap.codes.to(torch.uint8), packed_dim=1)
        zpp = h_int3.pack_dense_int3(snap.affine_zero_points.to(torch.uint8), packed_dim=0)
        assert wp.shape == (shape[0], (shape[1] * 3) // 32)
        assert zpp.shape == ((shape[0] * 3) // 32, shape[1] // AFFINE_GROUP_SIZE)

        u_codes = h_int3.unpack_dense_int3(wp, packed_dim=1).to(torch.int8)
        u_zp = h_int3.unpack_dense_int3(zpp, packed_dim=0).to(torch.int8)
        rebuilt = affine_dequantize(u_codes, snap.affine_scales, u_zp, AFFINE_GROUP_SIZE)
        assert torch.equal(u_codes, snap.codes)
        assert torch.equal(u_zp, snap.affine_zero_points)
        assert torch.equal(rebuilt, snap.snapped_weight)
        assert float((rebuilt.float() - snap.snapped_weight.float()).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# Test 13: Regression protection on locked quantization/ste.py & fixed_clip.py
# ---------------------------------------------------------------------------


def test_13_regression_protection_ste_and_fixed_clip_unchanged():
    # Locked STEQuantizedLinear works identically on W3 g=64 dynamic absmax
    torch.manual_seed(61)
    lin = nn.Linear(128, 16, bias=False, dtype=torch.bfloat16)
    ste = STEQuantizedLinear.from_linear(lin, bits=3, group_size=64)
    assert not ste.exploratory and ste.bits == 3 and ste.group_size == 64
    snap = ste.snap_to_grid()
    ref = snap_weight(lin.weight, bits=3, group_size=64)
    assert torch.equal(snap.codes, ref.codes)
    assert torch.equal(snap.scales, ref.scales)
    assert torch.equal(snap.snapped_weight, ref.snapped_weight)

    # B1 exploratory JSON contract & SHA bindings remain intact
    b1_spec = load_exploratory_quantizer(REPO_ROOT / "configs/edgethink/exploratory/pilot_b1_w4_attn_down_act.json")
    assert b1_spec["name"] == "pilot_b1_w4_attn_down_act"
    assert b1_spec["group_size"] == 64
    assert b1_spec["bits_by_kind"]["q_proj"] == 4
    assert b1_spec["bits_by_kind"]["gate_proj"] == 3
    assert b1_spec["clip_factors"]["sha256"] == "07efb08dd06862b2588c3b34248f06f68b82ac12f251261ffa95e489c10e12e5"


# ---------------------------------------------------------------------------
# Test 14: QAD-specific assistant-header masking (real Gemma 4 tokens + autograd + mid-completion + tools + NO_THINK)
# ---------------------------------------------------------------------------


def _simulate_halo_completion_only_labels(
    ids: list[int],
    header_ids: list[int],
    turn_end_id: int = 106,
    injected_open: int = 50,
    injected_close: int = 51,
) -> list[int]:
    """Reproduce Halo's PADDED_SPAN_POLICY (include_marker=True) completion-only labels for CPU testing."""
    labels = [qad21b2.LABEL_IGNORE_INDEX] * len(ids)
    i = 0
    hlen = len(header_ids)
    while i < len(ids):
        if ids[i : i + hlen] == header_ids:
            j = i
            while j < len(ids):
                if ids[j] == injected_open:
                    while j < len(ids) and ids[j] != injected_close:
                        j += 1
                    j += 1
                    continue
                labels[j] = ids[j]
                if ids[j] == turn_end_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return labels


def test_14_qad_assistant_header_masking_real_gemma4_and_autograd():
    try:
        tokenizer = LocalGemma4Tokenizer.from_pretrained(GEMMA4_MODEL_ID, GEMMA4_MODEL_REVISION, local_files_only=True)
    except Exception:
        pytest.skip("google/gemma-4-E4B-it tokenizer not in local HF cache")

    train_tpl = compile_chat_template(EDGETHINK_TRAIN_TEMPLATE.read_text(encoding="utf-8"))
    header = tokenizer.encode(qad21b2.GEMMA4_MODEL_HEADER_TEXT)
    assert header == list(qad21b2.GEMMA4_MODEL_HEADER_IDS) == [105, 4368, 107]

    def render_ids(messages, tools=None) -> list[int]:
        text = train_tpl.render(
            messages=[dict(m) for m in messages],
            tools=tools,
            add_generation_prompt=False,
            bos_token="<bos>",
            eos_token="<eos>",
        )
        return tokenizer.encode(text)

    # (a) Thinking-on math row + synthetic mid-completion [105, 4368, 107]
    math_msgs = [
        {"role": "user", "content": "Compute 2+2. Put your final answer in \\boxed{}."},
        {"role": "assistant", "reasoning_content": "2 plus 2 is 4.", "content": "\\boxed{4}"},
    ]
    math_ids = render_ids(math_msgs)
    # Inject a synthetic mid-completion [105, 4368, 107] right inside the answer text before <turn|> (106)
    turn_end_pos = len(math_ids) - 1
    while math_ids[turn_end_pos] != 106:
        turn_end_pos -= 1
    injected_mid_pos = turn_end_pos
    math_ids_with_mid = math_ids[:injected_mid_pos] + header + math_ids[injected_mid_pos:]

    base_labels = _simulate_halo_completion_only_labels(math_ids_with_mid, header)
    hdr_start = next(i for i in range(len(math_ids_with_mid)) if math_ids_with_mid[i : i + 3] == header)
    # Confirm base collator DOES supervise leading header (PADDED_SPAN_POLICY include_marker=True)
    assert base_labels[hdr_start : hdr_start + 3] == header

    class _DummyCollator:
        def torch_call(self, examples):
            return {
                "input_ids": torch.tensor([ex["input_ids"] for ex in examples], dtype=torch.long),
                "labels": torch.tensor([ex["labels"] for ex in examples], dtype=torch.long),
            }

        def __call__(self, examples, return_tensors=None):
            return self.torch_call(examples)

    wrapped = qad21b2.HeaderMaskingCollator(_DummyCollator(), header_ids=header)
    batch = wrapped.torch_call([{"input_ids": math_ids_with_mid, "labels": base_labels}])
    masked_lbl = batch["labels"][0].tolist()

    # (1) Leading structural header [105, 4368, 107] is masked to -100
    assert masked_lbl[hdr_start : hdr_start + 3] == [-100, -100, -100]
    # (2) First completion token (<|channel> = 100) right after header stays supervised
    assert masked_lbl[hdr_start + 3] == 100
    # (3) Thought, <channel|> (101), answer, and <turn|> (106) stay supervised
    assert 101 in masked_lbl[hdr_start + 3 :]
    assert 106 in masked_lbl[hdr_start + 3 :]
    # (4) Synthetic mid-completion [105, 4368, 107] stays UNMASKED because labels[k-1] != -100!
    assert masked_lbl[injected_mid_pos : injected_mid_pos + 3] == header

    # (5) Exact causal-shift autograd proof on BOTH top-64 forward KL (distillation_loss) AND sft_loss!
    seq_len = len(math_ids_with_mid)
    vocab_small = 128
    # Map token IDs modulo vocab_small for compact CPU autograd check (preserving exact positions & mask)
    hard_labels_full = batch["labels"][:, 1:]
    supervised = hard_labels_full != -100
    # Shifted indices predicting header tokens are hdr_start-1, hdr_start, hdr_start+1
    assert not bool(supervised[0, hdr_start - 1 : hdr_start + 2].any().item())
    # Shifted index predicting first completion token (<|channel>) is hdr_start+2
    assert bool(supervised[0, hdr_start + 2].item())
    # Shifted indices predicting synthetic mid-completion [105, 4368, 107] ARE supervised
    assert bool(supervised[0, injected_mid_pos - 1 : injected_mid_pos + 2].all().item())

    torch.manual_seed(7)
    s_logits = torch.randn((1, seq_len - 1, vocab_small), dtype=torch.float32, requires_grad=True)
    t_logits = torch.randn((1, seq_len - 1, vocab_small), dtype=torch.float32)

    # Top-64 forward KL over supervised positions (matching DistributedTeacherDistillationTrainer.compute_loss)
    sup_idx = supervised[0].nonzero(as_tuple=False).flatten()
    t_vals, t_idx = torch.topk(t_logits[0, sup_idx], k=64, dim=-1)
    t_probs = F.softmax(t_vals, dim=-1)
    s_logp = F.log_softmax(s_logits[0, sup_idx], dim=-1).gather(-1, t_idx)
    kl_loss = (t_probs * (t_probs.clamp_min(1e-12).log() - s_logp)).sum(dim=-1).mean()
    kl_loss.backward()
    grad_kl = s_logits.grad.clone()
    assert float(grad_kl[0, hdr_start - 1 : hdr_start + 2].abs().max().item()) == 0.0
    assert float(grad_kl[0, hdr_start + 2].abs().max().item()) > 0.0
    assert float(grad_kl[0, injected_mid_pos - 1 : injected_mid_pos + 2].abs().min().item()) > 0.0

    # Cross-entropy sft_loss over the exact same supervised mask
    s_logits.grad = None
    safe_targets = torch.where(supervised, hard_labels_full % vocab_small, torch.full_like(hard_labels_full, -100))
    sft_loss = F.cross_entropy(s_logits.view(-1, vocab_small), safe_targets.view(-1), ignore_index=-100)
    sft_loss.backward()
    grad_sft = s_logits.grad.clone()
    assert float(grad_sft[0, hdr_start - 1 : hdr_start + 2].abs().max().item()) == 0.0
    assert float(grad_sft[0, hdr_start + 2].abs().max().item()) > 0.0
    assert float(grad_sft[0, injected_mid_pos - 1 : injected_mid_pos + 2].abs().min().item()) > 0.0

    # (b) Multi-turn + tool-call row
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }
    ]
    tool_msgs = [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
        },
        {"role": "tool", "name": "get_weather", "content": json.dumps({"temp": 18})},
        {"role": "assistant", "content": "It is 18C."},
        {"role": "user", "content": "Thanks!"},
        {"role": "assistant", "content": "You are welcome."},
    ]
    tool_ids = render_ids(tool_msgs, tools=tools)
    tool_base_lbl = _simulate_halo_completion_only_labels(tool_ids, header)
    tool_batch = wrapped({"input_ids": tool_ids, "labels": tool_base_lbl}) if False else wrapped(
        [{"input_ids": tool_ids, "labels": tool_base_lbl}]
    )
    tool_masked = tool_batch["labels"][0].tolist()
    tool_starts = [i for i in range(len(tool_ids) - 2) if tool_ids[i : i + 3] == header]
    assert len(tool_starts) == 2
    for st in tool_starts:
        assert tool_masked[st : st + 3] == [-100, -100, -100]
        assert tool_masked[st + 3] != -100
    # After <tool_response|> (51), the resumed answer span stays supervised!
    tr_close = tool_ids.index(51)
    assert tool_masked[tr_close] == -100
    assert any(v != -100 for v in tool_masked[tr_close + 1 : tool_starts[1]])

    # (c) NO_THINK_SENTINEL thinking-off row renders without <|think|> (98) / <|channel> (100) and masks header cleanly
    no_think_conv = [
        {"role": "user", "content": "Name a prime number."},
        {"role": "assistant", "content": "7"},
    ]
    no_think_ids = render_ids(training_messages(no_think_conv, thinking=False))
    assert 98 not in no_think_ids and 100 not in no_think_ids
    assert NO_THINK_SENTINEL not in tokenizer.decode(no_think_ids)
    nt_base_lbl = _simulate_halo_completion_only_labels(no_think_ids, header)
    nt_batch = wrapped([{"input_ids": no_think_ids, "labels": nt_base_lbl}])
    nt_masked = nt_batch["labels"][0].tolist()
    nt_start = next(i for i in range(len(no_think_ids) - 2) if no_think_ids[i : i + 3] == header)
    assert nt_masked[nt_start : nt_start + 3] == [-100, -100, -100]
    assert nt_masked[nt_start + 3] == no_think_ids[nt_start + 3]
    assert nt_masked[-1] == 106 or 106 in nt_masked[nt_start + 3 :]


# ---------------------------------------------------------------------------
# Test 15: Sidecar binding mismatch raises ValueError on resume under different affine_params SHA-256
# ---------------------------------------------------------------------------


def test_15_sidecar_binding_mismatch_raises_value_error(tmp_path: Path):
    torch.manual_seed(71)
    model = _TinyGemmaLikeModel(hidden=64, inter=128, vocab=32)
    sc_map, zp_map, expected_snapped = _calibrate_tiny_model(model, seed=71)
    snap_digest = named_digest_sha256({k: bf16_bytes_sha256(v) for k, v in expected_snapped.items()})

    params_a_path = tmp_path / "affine_params_a.safetensors"
    saved_a = save_affine_params(
        params_a_path,
        sc_map,
        zp_map,
        metadata={"reference_snapped_decoder_linear_sha256": snap_digest},
    )

    # Create a second calibrated params file with slightly perturbed scale -> different SHA-256
    sc_map_b = {k: v.clone() for k, v in sc_map.items()}
    first_key = sorted(sc_map_b)[0]
    sc_map_b[first_key][0, 0] = (sc_map_b[first_key][0, 0].float() * 1.1).to(torch.bfloat16)
    params_b_path = tmp_path / "affine_params_b.safetensors"
    saved_b = save_affine_params(
        params_b_path,
        sc_map_b,
        zp_map,
        metadata={"reference_snapped_decoder_linear_sha256": snap_digest},
    )
    assert saved_a["sha256"] != saved_b["sha256"]

    # Direct sidecar binding check rejects mismatched SHA
    binding_a = build_affine_quantizer_binding(
        params_binding=saved_a,
        start_checkpoint="/fake/start",
        start_snap_sha256=snap_digest,
        wrapped_layers=7,
    )
    binding_b = build_affine_quantizer_binding(
        params_binding=saved_b,
        start_checkpoint="/fake/start",
        start_snap_sha256=snap_digest,
        wrapped_layers=7,
    )
    with pytest.raises(ValueError, match="different affine quantizer binding"):
        verify_affine_sidecar_binding(binding_a, binding_b, "edgethink_quantizer.json")

    # End-to-end affine_policy_loader check on resume refuses mismatched affine_params SHA-256
    out_dir = tmp_path / "run_out"
    ckpt_dir = out_dir / "checkpoint-1"
    ckpt_dir.mkdir(parents=True)
    m_fresh = copy.deepcopy(model)
    plan_a = {
        "quantizer": {"allowed_target_prefixes": ["model.language_model"], "expected_wrapped_linears": 7},
        "affine_params_file": str(params_a_path),
        "affine_params_sha256": saved_a["sha256"],
        "start_checkpoint": "/fake/start",
        "start_snap_sha256": snap_digest,
        "init_tag": "test",
        "mask_assistant_header": True,
    }
    state_a: dict = {}
    loader_a = qad21b2.affine_policy_loader(
        lambda *a, **kw: SimpleNamespace(model=m_fresh, tokenizer=None),
        plan_a,
        state_a,
        out_dir,
        resume_from=None,
    )
    loader_a()
    save_file({k: v.detach().cpu().contiguous() for k, v in m_fresh.state_dict().items()}, str(ckpt_dir / "model.safetensors"))

    # Resuming ckpt_dir (bound to params_a) under plan_b (params_b) MUST raise ValueError!
    plan_b = {**plan_a, "affine_params_file": str(params_b_path), "affine_params_sha256": saved_b["sha256"]}
    loader_b = qad21b2.affine_policy_loader(
        lambda *a, **kw: SimpleNamespace(model=copy.deepcopy(model), tokenizer=None),
        plan_b,
        {},
        out_dir,
        resume_from=str(ckpt_dir),
    )
    with pytest.raises(ValueError, match="different affine quantizer binding"):
        loader_b()

    # Loading affine_params with wrong expected SHA also raises ValueError
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_affine_params(
            params_a_path,
            saved_b["sha256"],
            {k: tuple(v.shape) for k, v in sc_map.items()},
        )


# ---------------------------------------------------------------------------
# Bonus integration checks: recipe validation & Modal command builders
# ---------------------------------------------------------------------------


def test_16_recipe_validation_and_modal_command_builders():
    halo, edge = common.load_recipe(REPO_ROOT / "configs/edgethink/recipes/qad_w3_affine_21b2.yaml")
    plan = qad21b2.validate_affine_qad_recipe(halo, edge)
    assert plan["quantizer"]["grid"] == "5c_nosmooth"
    assert plan["quantizer"]["group_size"] == 32
    assert plan["quantizer"]["physical_bpw"] == pytest.approx(3.59375)
    assert plan["mask_assistant_header"] is True
    assert modal_qad_21b2.APP_NAME == "edgethink-21b2-qad"
    assert modal_qad_21b2.TRAIN_LEG_TIMEOUT_S <= 30 * 60
    assert modal_qad_21b2.PREGATE_B_TIMEOUT_S <= 15 * 60
    assert modal_qad_21b2.SMOKE_TIMEOUT_S <= 15 * 60
    cmds = modal_qad_21b2.qad_train_commands("testrun", stop_at_step=125, run_gate=True)
    assert len(cmds) == 2 and "train_qad_21b2.py" in cmds[0][1] and "gate-step" in cmds[1]
    assert pregate_21b2.BUCKET_HIGH_WATER_BYTES == 80 * 10**9
