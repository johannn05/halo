"""EdgeThink #21Q mandatory CPU unit tests for Bounded Quantization-Boundary Plasticity (QEP).

Verifies BEFORE any Stage 1 GPU launch:
1. Arm B (Centered) and Arm C (BF16-exact uniform dither) reproduce codes_0 and snapped_weight bit-for-bit
   (0 mismatches, including extreme BF16 mantissa boundaries at c - z = +/-7 and nextafter guard firing).
2. Exact step-1 forward loss & backward gradient bit-equality across Arms A, B, and C before step-1
   optimizer update (max_abs_grad_diff == 0.0, identical step1_grad_sha256, zero frozen/buffer grads).
3. Stochastic-rounding analytic sanity test on synthetic interior & outermost weights verifying empirical
   P(flip) ~= |delta|, E[Delta w_hat] ~= Delta w, and Var(Delta w_hat) ~= s^2 |delta|(1 - |delta|).
4. Counterfactual flip & mobility-matched LR multiplier estimator correctness (exact parity between sparse
   candidate evaluator and brute-force dense evaluator across the full multiplier grid).
5. Runtime Stage 1 config builder (zero repo YAML files added), Modal runner timeouts & Arm D hold guard,
   and paired row-level bootstrap CI + Restoration Ratio R math.

And BEFORE any Arm D (centered_highlr) launch:
6. Arm D needs the explicit opt-in, differs from Arm B in learning_rate alone, refuses a nonzero weight_decay,
   and its Modal legs pass the #21Q budget gate only inside the hard cap and the operational abort threshold.
7. Arm D starts bit-exact on Arm B's centered master and shares the A/B/C step-1 loss and gradient digest.
8. The live optimizer weight-decay audit, the per-step training curve and every preflight gate threshold.
9. Mobility read from a live model equals mobility read from its saved checkpoint; buffer drift is caught.
10. Two-sided bootstrap p-values, and the merge of the archived Stage-1 probe with the Arm D probe.
"""

from __future__ import annotations

import copy
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import qep_21q as qep  # noqa: E402
from quantization.affine_ste import (  # noqa: E402
    AFFINE_GROUP_SIZE,
    AFFINE_Q_MAX,
    AFFINE_Q_MIN,
    AFFINE_SCALES_SUFFIX,
    AFFINE_ZP_SUFFIX,
    AffineSTEQuantizedLinear,
    affine_dequantize,
    affine_quantize_to_codes,
    build_affine_module_manifest,
    save_affine_params,
    snap_affine_weight,
    wrap_decoder_linears_affine,
    wrapped_affine_snap_sha256,
)
from quantization.fixed_clip import bf16_bytes_sha256  # noqa: E402
from quantization.mixed_precision import named_digest_sha256  # noqa: E402
from quantization.ste import SCALE_CLAMP_MIN  # noqa: E402
from quantization.w3_representations import refine_scales, snap_affine8  # noqa: E402


class _TinyGemmaLikeModel(nn.Module):
    """Minimal Gemma-4-named decoder + frozen norm/embedding/vision/lm_head for CPU parity tests."""

    def __init__(self, hidden: int = 64, inter: int = 128, vocab: int = 32) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
        layer0 = nn.Module()
        layer0.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer0.self_attn, name, nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16))
        layer0.mlp = nn.Module()
        layer0.mlp.gate_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        layer0.mlp.up_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        layer0.mlp.down_proj = nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16)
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


def _calibrate_tiny(model: nn.Module, seed: int = 101):
    gen = torch.Generator().manual_seed(seed)
    manifest = build_affine_module_manifest(model, group_size=AFFINE_GROUP_SIZE)
    scales, zps = {}, {}
    for entry in manifest["modules"]:
        if not entry["quantized"]:
            continue
        path = entry["path"]
        w = model.get_submodule(path).weight.detach()
        ch = torch.rand(w.shape[1], generator=gen, dtype=torch.float32) + 0.1
        gs = refine_scales(w, snap_affine8(w, AFFINE_GROUP_SIZE, ch, zero_point="int3"), ch)
        scales[path] = gs.scales.clone()
        zps[path] = gs.offsets.clone()
    return scales, zps


def _load_modal_runner_without_modal(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)
    spec = importlib.util.spec_from_file_location("modal_qep_21q_under_test", SCRIPTS / "modal_qep_21q.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Test 1: Exact step-0 bit parity for Arm B & Arm C including extreme BF16 c - z = +/-7 boundaries
# ---------------------------------------------------------------------------


def test_01_step0_bit_parity_and_bf16_nextafter_guard_extremes():
    # Stress extreme BF16 mantissa boundaries: c - z in {-7, -5, -3, -1, 0, +1, +3, +5, +7}
    # and tricky scales where BF16 ULP at 7*s is ~0.056*s, plus SCALE_CLAMP_MIN.
    n_rows, n_groups = 64, 4
    in_f = n_groups * AFFINE_GROUP_SIZE
    scale_vals = [1.0, 1.125, 1.9921875, 0.00390625, 0.017578125, 1e-4, SCALE_CLAMP_MIN * 2.0, 3.375]
    scales = torch.tensor(
        [[scale_vals[(r + g) % len(scale_vals)] for g in range(n_groups)] for r in range(n_rows)],
        dtype=torch.bfloat16,
    )
    # Include z = 0 (c - z up to +7) and z = 7 (c - z down to -7) explicitly!
    zps = torch.tensor([[(r + g) % 8 for g in range(n_groups)] for r in range(n_rows)], dtype=torch.int8)
    codes_0 = torch.randint(AFFINE_Q_MIN, AFFINE_Q_MAX + 1, (n_rows, in_f), generator=torch.Generator().manual_seed(7), dtype=torch.int8)
    # Force explicit c - z = +7 and -7 rows
    zps[0, :] = 0
    codes_0[0, :] = 7
    zps[1, :] = 7
    codes_0[1, :] = 0
    zps[2, :] = 0
    codes_0[2, :] = 6  # interior high-magnitude c - z = +6 (both +0.5 and -0.5 boundaries active!)
    zps[3, :] = 7
    codes_0[3, :] = 1  # interior high-magnitude c - z = -6

    w_hat = affine_dequantize(codes_0, scales, zps, AFFINE_GROUP_SIZE)
    w_b = qep.build_centered_weight(codes_0, scales, zps, AFFINE_GROUP_SIZE)
    assert torch.equal(w_b, w_hat)
    assert torch.equal(affine_quantize_to_codes(w_b, scales, zps, AFFINE_GROUP_SIZE), codes_0)

    # Verify global PyTorch RNG state is completely untouched by Arm C dither!
    torch.manual_seed(999)
    rng_before = torch.get_rng_state().clone()
    w_c, stats = qep.code_preserving_uniform_dither(w_hat, codes_0, scales, zps, seed=qep.BASE_DITHER_SEED)
    rng_after = torch.get_rng_state()
    assert torch.equal(rng_before, rng_after), "Arm C dither must NOT mutate global PyTorch RNG state"

    # Bit-exact code and snapped_weight parity
    c_c = affine_quantize_to_codes(w_c, scales, zps, AFFINE_GROUP_SIZE)
    w_hat_c = affine_dequantize(c_c, scales, zps, AFFINE_GROUP_SIZE)
    assert torch.equal(c_c, codes_0)
    assert torch.equal(w_hat_c, w_hat)
    assert bf16_bytes_sha256(w_hat_c) == bf16_bytes_sha256(w_hat)
    assert stats["final_mismatches"] == 0
    # Must have actually triggered the BF16 nextafter parity guard on extreme interior rows and resolved in <= 2 ULPs!
    assert stats["initial_bf16_mismatches"] > 0
    assert stats["max_ulp_steps_used"] <= 2
    assert not torch.equal(w_c, w_hat)

    # Deterministic reproducibility
    w_c2, stats2 = qep.code_preserving_uniform_dither(w_hat, codes_0, scales, zps, seed=qep.BASE_DITHER_SEED)
    assert torch.equal(w_c, w_c2)
    assert stats["initial_bf16_mismatches"] == stats2["initial_bf16_mismatches"]


# ---------------------------------------------------------------------------
# Test 2: Exact step-1 forward loss & backward gradient bit-equality across Arms A, B, C
# ---------------------------------------------------------------------------


def test_02_step1_forward_loss_and_backward_gradient_bit_parity_across_arms():
    torch.manual_seed(42)
    base_model = _TinyGemmaLikeModel(hidden=64, inter=128, vocab=32)
    # Inject deeply clipped weights into Arm A source master so Arm A has |r_A| >> 0.5 at c in {0, 7}
    with torch.no_grad():
        base_model.model.language_model.layers[0].mlp.gate_proj.weight[0, 0] = 25.0
        base_model.model.language_model.layers[0].mlp.gate_proj.weight[0, 1] = -25.0

    scales, zps = _calibrate_tiny(base_model, seed=42)
    # Re-inject extreme clipped values AFTER calibration so they are guaranteed deeply clipped (raw < -0.5 or > 7.5)
    with torch.no_grad():
        base_model.model.language_model.layers[0].mlp.gate_proj.weight[0, 0] = 25.0
        base_model.model.language_model.layers[0].mlp.gate_proj.weight[0, 1] = -25.0

    models = {}
    init_audits = {}
    for arm in qep.STAGE1_ARMS:
        m = copy.deepcopy(base_model)
        wrap_decoder_linears_affine(m, scales, zps, group_size=AFFINE_GROUP_SIZE, freeze_non_targets=True)
        init_audits[arm] = qep.apply_qep_arm_init_to_model(m, arm, base_seed=qep.BASE_DITHER_SEED)
        models[arm] = m

    # Step-0 parity: all 3 arms produce identical snapped SHA and 0 mismatches; Arm A reports deeply clipped > 0
    shas = {arm: wrapped_affine_snap_sha256(models[arm]) for arm in qep.STAGE1_ARMS}
    assert shas["orig"] == shas["centered"] == shas["dither"]
    assert init_audits["orig"]["arm_a_source_clipping"]["n_deeply_clipped"] >= 2
    assert init_audits["centered"]["max_master_abs_diff_from_w_hat"] == 0.0
    assert init_audits["dither"]["max_master_abs_diff_from_w_hat"] > 0.0

    # Shared step-1 input & synthetic teacher distribution (top-K forward KL, matching QAD)
    x = torch.randn((4, 64), dtype=torch.bfloat16)
    teacher_probs = F.softmax(torch.randn((4, 32), dtype=torch.float32), dim=-1)

    losses = {}
    grads = {}
    grad_digests = {}
    for arm in qep.STAGE1_ARMS:
        m = models[arm]
        m.zero_grad(set_to_none=True)
        logits = m(x).float()
        log_q = F.log_softmax(logits, dim=-1)
        loss = (teacher_probs * (teacher_probs.clamp_min(1e-12).log() - log_q)).sum(dim=-1).mean()
        loss.backward()
        losses[arm] = float(loss.item())
        grad_digests[arm] = qep.compute_wrapped_grad_digest(m)
        grads[arm] = {
            name: mod.weight.grad.detach().clone()
            for name, mod in m.named_modules()
            if isinstance(mod, AffineSTEQuantizedLinear)
        }

    # Exact bit-equality of step-1 forward loss & backward gradients across A, B, and C!
    assert losses["orig"] == losses["centered"] == losses["dither"]
    assert grad_digests["orig"]["grad_sha256"] == grad_digests["centered"]["grad_sha256"] == grad_digests["dither"]["grad_sha256"]
    for arm in ("centered", "dither"):
        assert grad_digests[arm]["affine_buffer_nonzero_grads"] == 0
        assert grad_digests[arm]["non_decoder_nonzero_grads"] == 0
        for name in grads["orig"]:
            max_diff = float((grads[arm][name].float() - grads["orig"][name].float()).abs().max().item())
            assert max_diff == 0.0, f"{arm} grad mismatch on {name}: {max_diff}"
            assert torch.equal(grads[arm][name], grads["orig"][name])

    # Causal mechanism check: a small uniform step (~0.04 bin widths) flips 0 codes in Arm B but flips codes in Arm C!
    flips_after_small_step = {}
    for arm in ("centered", "dither"):
        flips = 0
        with torch.no_grad():
            for name, mod in models[arm].named_modules():
                if isinstance(mod, AffineSTEQuantizedLinear):
                    c0 = mod.snap_to_grid().codes
                    s_exp = mod.affine_scales.float().repeat_interleave(AFFINE_GROUP_SIZE, dim=1)
                    step_sign = torch.sign(mod.weight.grad.float())
                    mod.weight.copy_((mod.weight.float() - 0.04 * s_exp * step_sign).to(torch.bfloat16))
                    c1 = mod.snap_to_grid().codes
                    flips += int((c1 != c0).sum().item())
        flips_after_small_step[arm] = flips
    assert flips_after_small_step["centered"] == 0
    assert flips_after_small_step["dither"] > 0


# ---------------------------------------------------------------------------
# Test 3: Stochastic-rounding analytic sanity test on interior & outermost weights
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("delta", (0.05, -0.05, 0.25, -0.40, 0.75))
def test_03_stochastic_rounding_analytic_identities_interior_and_outermost(delta: float):
    # Use clean power-of-two scale (s = 1.0) so BF16 ULP is tiny (~0.008*s at c-z in {-3..3})
    n_rows = 4000
    n_cols = 64  # 256,000 weights -> SE on P(flip) <= 0.001!
    scales = torch.ones((n_rows, n_cols // AFFINE_GROUP_SIZE), dtype=torch.bfloat16)
    zps = torch.full((n_rows, n_cols // AFFINE_GROUP_SIZE), 3, dtype=torch.int8)

    # (a) Interior code c = 3 (w_hat = 0.0): exact P(flip) ~= |delta|, E[dw_hat] ~= delta*s, Var ~= s^2 |delta|(1-|delta|)
    codes_int = torch.full((n_rows, n_cols), 3, dtype=torch.int8)
    w_hat_int = affine_dequantize(codes_int, scales, zps, AFFINE_GROUP_SIZE)
    w_c_int, _ = qep.code_preserving_uniform_dither(w_hat_int, codes_int, scales, zps, seed=12345)
    w_after = (w_c_int.float() + delta * 1.0).to(torch.bfloat16)
    c_after = affine_quantize_to_codes(w_after, scales, zps, AFFINE_GROUP_SIZE)
    w_hat_after = affine_dequantize(c_after, scales, zps, AFFINE_GROUP_SIZE)

    emp_flip = float((c_after != codes_int).float().mean().item())
    dw_hat = (w_hat_after.float() - w_hat_int.float())
    emp_mean = float(dw_hat.mean().item())
    emp_var = float(dw_hat.var(unbiased=False).item())
    theo_flip = min(abs(delta), 1.0)
    theo_var = theo_flip * (1.0 - theo_flip)

    assert abs(emp_flip - theo_flip) < 0.012, f"delta={delta}: emp_flip={emp_flip} vs theo={theo_flip}"
    assert abs(emp_mean - delta) < 0.012, f"delta={delta}: emp_mean={emp_mean} vs delta={delta}"
    assert abs(emp_var - theo_var) < 0.015, f"delta={delta}: emp_var={emp_var} vs theo_var={theo_var}"

    # (b) Outermost c = 0: inward (delta > 0) has P(flip) ~= |delta| (NO 2x bias!); outward (delta < 0) has P(flip) == 0!
    codes_lo = torch.zeros((n_rows, n_cols), dtype=torch.int8)
    w_hat_lo = affine_dequantize(codes_lo, scales, zps, AFFINE_GROUP_SIZE)
    w_c_lo, _ = qep.code_preserving_uniform_dither(w_hat_lo, codes_lo, scales, zps, seed=23456)
    c_lo_after = affine_quantize_to_codes((w_c_lo.float() + delta).to(torch.bfloat16), scales, zps, AFFINE_GROUP_SIZE)
    emp_flip_lo = float((c_lo_after != codes_lo).float().mean().item())
    if delta < 0:
        assert emp_flip_lo == 0.0
    else:
        assert abs(emp_flip_lo - min(delta, 1.0)) < 0.015

    # (c) Outermost c = 7: inward (delta < 0) has P(flip) ~= |delta|; outward (delta > 0) has P(flip) == 0!
    codes_hi = torch.full((n_rows, n_cols), 7, dtype=torch.int8)
    w_hat_hi = affine_dequantize(codes_hi, scales, zps, AFFINE_GROUP_SIZE)
    w_c_hi, _ = qep.code_preserving_uniform_dither(w_hat_hi, codes_hi, scales, zps, seed=34567)
    c_hi_after = affine_quantize_to_codes((w_c_hi.float() + delta).to(torch.bfloat16), scales, zps, AFFINE_GROUP_SIZE)
    emp_flip_hi = float((c_hi_after != codes_hi).float().mean().item())
    if delta > 0:
        assert emp_flip_hi == 0.0
    else:
        assert abs(emp_flip_hi - min(abs(delta), 1.0)) < 0.015


# ---------------------------------------------------------------------------
# Test 4: Counterfactual flip & multiplier estimator correctness (sparse == dense exact!)
# ---------------------------------------------------------------------------


def test_04_counterfactual_and_multiplier_estimator_sparse_matches_dense_exactly(tmp_path: Path):
    gen = torch.Generator().manual_seed(2026)
    paths = [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.mlp.gate_proj",
    ]
    w0_tensors = {}
    wend_tensors = {}
    scales_map = {}
    zps_map = {}
    snap_digests = {}

    for idx, p in enumerate(paths):
        w0 = (torch.randn((32, 128), generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        # Inject known deeply clipped elements in layer 0
        if idx == 0:
            w0[0, 0] = 5.0
            w0[0, 1] = -5.0
        gs = refine_scales(w0, snap_affine8(w0, AFFINE_GROUP_SIZE, None, zero_point="int3"), None)
        if idx == 0:
            w0[0, 0] = 5.0
            w0[0, 1] = -5.0
        scales_map[p] = gs.scales.clone()
        zps_map[p] = gs.offsets.clone()
        snap0 = snap_affine_weight(w0, gs.scales, gs.offsets, AFFINE_GROUP_SIZE)
        snap_digests[f"{p}.weight"] = bf16_bytes_sha256(snap0.snapped_weight)

        # Typical small post-training displacement: mean |dw|/s ~= 0.015 with a few larger moves
        s_exp = gs.scales.float().repeat_interleave(AFFINE_GROUP_SIZE, dim=1)
        dw = torch.randn((32, 128), generator=gen, dtype=torch.float32) * (0.02 * s_exp)
        dw[1, :16] = 0.0  # exact zero-update elements
        wend = (w0.float() + dw).to(torch.bfloat16)

        w0_tensors[f"{p}.weight"] = w0
        wend_tensors[f"{p}.weight"] = wend
        wend_tensors[f"{p}{AFFINE_SCALES_SUFFIX}"] = gs.scales.clone()
        wend_tensors[f"{p}{AFFINE_ZP_SUFFIX}"] = gs.offsets.clone()

    b1_dir = tmp_path / "b1_600"
    s250_dir = tmp_path / "step250"
    b1_dir.mkdir()
    s250_dir.mkdir()
    save_file(w0_tensors, str(b1_dir / "model.safetensors"))
    save_file(wend_tensors, str(s250_dir / "model.safetensors"))
    params_path = tmp_path / "affine_params.safetensors"
    save_affine_params(
        params_path,
        scales_map,
        zps_map,
        metadata={"reference_snapped_decoder_linear_sha256": named_digest_sha256(snap_digests)},
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text('{"wrap": {"wrapped_paths": ' + str(paths).replace("'", '"') + "}}\n", encoding="utf-8")

    out_json = tmp_path / "counterfactual.json"
    out_md = tmp_path / "counterfactual.md"
    report = qep.run_stage0_counterfactual(
        b1_dir=b1_dir,
        step250_dir=s250_dir,
        step125_dir=None,
        affine_params_path=params_path,
        manifest_path=manifest_path,
        out_json=out_json,
        out_md=out_md,
        verify_expected_shas=False,
    )
    assert report["passed"] is True
    assert out_json.is_file() and out_md.is_file()
    tr = report["transitions"]["step250"]
    assert tr["step0_parity_all_arms_identical"] is True
    assert tr["arm_a_clipping"]["n_deeply_clipped"] >= 2
    assert tr["arms"]["orig"]["flips_all"] > tr["arms"]["centered"]["flips_all"]
    assert tr["arms"]["dither"]["flips_all"] > tr["arms"]["centered"]["flips_all"]

    # Brute-force dense verification of EVERY multiplier in MULTIPLIER_GRID (zero discrepancy!)
    for m in qep.MULTIPLIER_GRID:
        dense_flips = 0
        dense_jump2 = 0
        for p in sorted(paths):
            w0 = w0_tensors[f"{p}.weight"]
            wend = wend_tensors[f"{p}.weight"]
            sc, zp = scales_map[p], zps_map[p]
            c0 = affine_quantize_to_codes(w0, sc, zp, AFFINE_GROUP_SIZE)
            wb = affine_dequantize(c0, sc, zp, AFFINE_GROUP_SIZE)
            dw = wend.float() - w0.float()
            wbm = (wb.float() + float(m) * dw).to(torch.bfloat16)
            cm = affine_quantize_to_codes(wbm, sc, zp, AFFINE_GROUP_SIZE)
            diff = (cm.to(torch.int16) - c0.to(torch.int16)).abs()
            dense_flips += int((diff > 0).sum().item())
            dense_jump2 += int((diff >= 2).sum().item())
        sparse_rec = tr["centered_lr_multiplier_sweep"][str(m)]
        assert sparse_rec["flips"] == dense_flips, f"m={m}: sparse {sparse_rec['flips']} != dense {dense_flips}"
        assert sparse_rec["jump_ge2_count"] == dense_jump2

    # m* estimation produces a finite positive multiplier in [1, 100]
    m_star_a = tr["estimated_m_star_matching_orig"]["m_star"]
    m_star_c = tr["estimated_m_star_matching_dither"]["m_star"]
    assert m_star_a is not None and 1.0 <= m_star_a <= 100.0
    assert m_star_c is not None and 1.0 <= m_star_c <= 100.0
    assert "Mobility-Matched Centered LR Multiplier Sweep" in out_md.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Test 5: Stage 1 runtime config builder, Arm D hold guard, Modal runner, and bootstrap/R math
# ---------------------------------------------------------------------------


def test_05_stage1_config_arm_d_hold_modal_runner_and_bootstrap_math(monkeypatch):
    # (a) Arm D strictly held in qep_21q and modal_qep_21q!
    with pytest.raises(ValueError, match="STRICTLY HELD"):
        qep.require_stage1_arm("centered_highlr")
    with pytest.raises(ValueError, match="STRICTLY HELD"):
        qep.build_stage1_arm_config("centered_highlr")

    # (b) Runtime Stage 1 config matches §2.2 protocol and adds ZERO files under configs/edgethink/recipes/
    recipes_dir = REPO_ROOT / "configs" / "edgethink" / "recipes"
    before_yamls = sorted(p.name for p in recipes_dir.glob("*.yaml"))
    for arm in qep.STAGE1_ARMS:
        halo, _, plan = qep.build_stage1_arm_config(arm)
        assert halo["max_steps"] == 100
        assert halo["warmup_steps"] == 10
        assert halo["learning_rate"] == pytest.approx(6.0e-6)
        assert halo["lr_scheduler_type"] == "cosine"
        assert halo["per_device_train_batch_size"] == 4
        assert halo["gradient_accumulation_steps"] == 2
        assert halo["eval_strategy"] == "steps"
        assert halo["eval_steps"] == 25
        assert halo["eval_on_start"] is True
        assert halo["save_steps"] == 100
        assert halo["save_total_limit"] == 1
        assert halo["seed"] == 42
        assert halo["output_dir"] == f"/mnt/halo/runs/qep_21q/{arm}"
        assert plan["affine_params_sha256"] == qep.EXPECTED_AFFINE_PARAMS_SHA256
        assert plan["start_snap_sha256"] == qep.EXPECTED_START_SNAP_SHA256
        assert plan["mask_assistant_header"] is True
    after_yamls = sorted(p.name for p in recipes_dir.glob("*.yaml"))
    assert before_yamls == after_yamls

    # (c) Modal runner contract: dedicated app name, strict timeouts, Arm D refusal
    runner = _load_modal_runner_without_modal(monkeypatch)
    assert runner.APP_NAME == "edgethink-21q-qep"
    assert runner.STAGE0_TIMEOUT_S <= 15 * 60
    assert runner.TRAIN_ARM_TIMEOUT_S <= 25 * 60
    assert runner.PROBE_TIMEOUT_S <= 15 * 60
    with pytest.raises(ValueError, match="STRICTLY HELD"):
        runner.train_arm_commands("run1", arm="centered_highlr")
    cmd = runner.train_arm_commands("run1", arm="dither")[0]
    assert "qep_21q.py" in cmd[1] and "train-arm" in cmd and "dither" in cmd

    # (d) Paired row-level bootstrap CI & Restoration Ratio R math
    toks = [100, 200, 150, 250, 300, 100, 200, 150]
    # L_orig = 0.08, L_centered = 0.10, L_dither = 0.085 -> R = (0.10 - 0.085) / (0.10 - 0.08) = 0.75 exactly
    s_orig = [0.08 * t for t in toks]
    s_cent = [0.10 * t for t in toks]
    s_dith = [0.085 * t for t in toks]
    ci_ba = qep.paired_row_bootstrap_ci(toks, s_cent, s_orig, n_draws=2000, seed=7)
    assert ci_ba["diff_a_minus_b"] == pytest.approx(0.02)
    assert ci_ba["ci95_lo"] == pytest.approx(0.02)
    assert ci_ba["ci_excludes_zero"] is True

    r_boot = qep.restoration_ratio_bootstrap(toks, s_orig, s_cent, s_dith, n_draws=2000, seed=7)
    assert r_boot["well_defined"] is True
    assert r_boot["R_point"] == pytest.approx(0.75)
    assert r_boot["R_ci95"][0] == pytest.approx(0.75)
    assert r_boot["R_ci95"][1] == pytest.approx(0.75)

    # Scalar restoration ratio helper
    r_sc = qep.compute_scalar_restoration_ratio(0.08, 0.10, 0.085)
    assert r_sc["R"] == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# Test 6: Arm D opt-in, lr-only config difference, weight-decay refusal, Modal legs and budget gate
# ---------------------------------------------------------------------------


def test_06_arm_d_opt_in_config_and_modal_budget_gate(monkeypatch):
    assert qep.require_qep_arm(qep.ARM_D, allow_arm_d=True) == qep.ARM_D
    with pytest.raises(ValueError, match="STRICTLY HELD"):
        qep.require_qep_arm(qep.ARM_D)
    with pytest.raises(ValueError, match="arm must be one of"):
        qep.require_qep_arm("bogus", allow_arm_d=True)
    assert qep.resolve_arm_init_kind(qep.ARM_D) == qep.resolve_arm_init_kind("centered") == "centered"

    halo_b, edge_b, plan_b = qep.build_stage1_arm_config("centered")
    halo_d, edge_d, plan_d = qep.build_stage1_arm_config(qep.ARM_D, allow_arm_d=True)
    assert halo_d["learning_rate"] == 6.0e-5 == 10 * halo_b["learning_rate"]
    assert halo_d["weight_decay"] == 0.0 and plan_d["qep_recipe_weight_decay"] == 0.0
    assert halo_d["output_dir"] == "/mnt/halo/runs/qep_21q/centered_highlr"
    differing = {key for key in set(halo_b) | set(halo_d) if halo_b.get(key) != halo_d.get(key)}
    assert differing == {"learning_rate", "output_dir"}
    assert {k: v for k, v in edge_d.items() if k != "init_tag"} == {k: v for k, v in edge_b.items() if k != "init_tag"}
    assert plan_d["start_snap_sha256"] == qep.EXPECTED_START_SNAP_SHA256
    assert plan_d["affine_params_sha256"] == qep.EXPECTED_AFFINE_PARAMS_SHA256

    with pytest.raises(ValueError, match="weight_decay must be exactly 0.0"):
        qep.build_stage1_arm_config(qep.ARM_D, allow_arm_d=True, extra_sets=["weight_decay=0.01"])
    with pytest.raises(ValueError, match="weight_decay must be exactly 0.0"):
        qep.build_stage1_arm_config("centered", extra_sets=["weight_decay=0.01"])

    runner = _load_modal_runner_without_modal(monkeypatch)
    with pytest.raises(ValueError, match="STRICTLY HELD"):
        runner.train_arm_commands("run1", arm=qep.ARM_D)
    cmd = runner.train_arm_commands("run1", arm=qep.ARM_D, allow_arm_d=True, clean_output_dir=True)[0]
    assert cmd[cmd.index("--arm") + 1] == qep.ARM_D and "--allow-arm-d" in cmd and "--clean-output-dir" in cmd
    assert "--allow-arm-d" not in runner.train_arm_commands("run1", arm="dither")[0]
    assert "preflight-arm-d" in runner.preflight_arm_d_commands("run1")[0]
    probe_cmd = runner.probe_arm_d_commands("run1")[0]
    assert "probe-arms" in probe_cmd and "--incremental" in probe_cmd

    assert list(runner.ARM_D_LEGS) == ["preflight-arm-d", "train-arm", "probe-arm-d"]
    assert runner.ARM_D_LEGS["preflight-arm-d"]["timeout_s"] <= 8 * 60
    assert runner.ARM_D_LEGS["train-arm"]["timeout_s"] <= 25 * 60
    assert runner.ARM_D_LEGS["probe-arm-d"]["timeout_s"] <= 12 * 60
    assert runner.QEP_GROSS_HARD_CAP_USD == 8.50 and runner.QEP_OPERATIONAL_ABORT_USD == 8.40

    gate = runner.arm_d_budget_gate("preflight-arm-d", 5.8096)
    assert gate["allowed"] is True and gate["remaining_legs"] == ["preflight-arm-d", "train-arm", "probe-arm-d"]
    rate, startup = runner.BILLED_USD_PER_SECOND, runner.BILLED_STARTUP_SECONDS
    expected = 5.8096 + sum((leg["expected_s"] + startup) * rate for leg in runner.ARM_D_LEGS.values())
    assert gate["expected_gross_after_remaining_legs_usd"] == pytest.approx(expected, abs=1e-4)
    assert gate["worst_case_gross_usd"] == pytest.approx(5.8096 + (6 * 60 + startup) * rate, abs=1e-4)
    assert runner.arm_d_budget_gate("train-arm", 7.30)["allowed"] is False
    assert runner.arm_d_budget_gate("probe-arm-d", 7.6222)["allowed"] is True
    assert runner.arm_d_budget_gate("probe-arm-d", 8.20)["allowed"] is False
    with pytest.raises(ValueError, match="gross-spend-usd"):
        runner.arm_d_budget_gate("train-arm", -1.0)
    with pytest.raises(ValueError, match="job must be one of"):
        runner.arm_d_budget_gate("probe-arms", 5.0)
    for job in runner.ARM_D_LEGS:
        for cents in range(500, 851):
            verdict = runner.arm_d_budget_gate(job, cents / 100)
            if verdict["allowed"]:
                assert verdict["worst_case_gross_usd"] <= 8.50
                assert verdict["expected_gross_after_remaining_legs_usd"] <= 8.40


# ---------------------------------------------------------------------------
# Test 7: Arm D starts bit-exact on Arm B's centered master and shares A/B/C's step-1 gradient
# ---------------------------------------------------------------------------


def _wrapped_tiny_arms(arms):
    torch.manual_seed(42)
    base_model = _TinyGemmaLikeModel(hidden=64, inter=128, vocab=32)
    scales, zps = _calibrate_tiny(base_model, seed=42)
    models, audits = {}, {}
    for arm in arms:
        model = copy.deepcopy(base_model)
        wrap_decoder_linears_affine(model, scales, zps, group_size=AFFINE_GROUP_SIZE, freeze_non_targets=True)
        audits[arm] = qep.apply_qep_arm_init_to_model(model, arm, base_seed=qep.BASE_DITHER_SEED)
        models[arm] = model
    return base_model, scales, zps, models, audits


def test_07_arm_d_step0_bit_parity_and_step1_gradient_parity_with_abc():
    arms = (*qep.STAGE1_ARMS, qep.ARM_D)
    _, _, _, models, audits = _wrapped_tiny_arms(arms)

    shas = {arm: wrapped_affine_snap_sha256(models[arm]) for arm in arms}
    assert len(set(shas.values())) == 1
    assert audits[qep.ARM_D]["total_code_mismatches"] == 0
    assert audits[qep.ARM_D]["step0_snap_sha256"] == audits["orig"]["step0_snap_sha256"]
    assert audits[qep.ARM_D]["max_master_abs_diff_from_w_hat"] == 0.0
    for (name_b, mod_b), (name_d, mod_d) in zip(
        models["centered"].named_modules(), models[qep.ARM_D].named_modules(), strict=True
    ):
        if isinstance(mod_b, AffineSTEQuantizedLinear):
            assert name_b == name_d and torch.equal(mod_b.weight, mod_d.weight)

    fresh = copy.deepcopy(models["centered"])
    with pytest.raises(RuntimeError, match="step-0 snapped SHA"):
        qep.apply_qep_arm_init_to_model(fresh, qep.ARM_D, expected_snap_sha256="0" * 64)

    x = torch.randn((4, 64), dtype=torch.bfloat16)
    teacher_probs = F.softmax(torch.randn((4, 32), dtype=torch.float32), dim=-1)
    losses, digests = {}, {}
    for arm in arms:
        model = models[arm]
        model.zero_grad(set_to_none=True)
        log_q = F.log_softmax(model(x).float(), dim=-1)
        loss = (teacher_probs * (teacher_probs.clamp_min(1e-12).log() - log_q)).sum(dim=-1).mean()
        loss.backward()
        losses[arm] = float(loss.item())
        digests[arm] = qep.compute_wrapped_grad_digest(model)
    assert len(set(losses.values())) == 1
    assert len({d["grad_sha256"] for d in digests.values()}) == 1
    assert digests[qep.ARM_D]["affine_buffer_nonzero_grads"] == 0
    assert digests[qep.ARM_D]["non_decoder_nonzero_grads"] == 0


# ---------------------------------------------------------------------------
# Test 8: live optimizer weight-decay audit, training-curve extraction and the preflight gate
# ---------------------------------------------------------------------------


def _preflight_report(**overrides):
    curve = [
        {"step": step, "loss": 0.11 - 0.002 * step, "grad_norm": 2.0 - 0.1 * step, "learning_rate": 6e-6 * (step - 1)}
        for step in range(1, 6)
    ]
    report = {
        "global_step": 5,
        "aborted": None,
        "non_finite_events": 0,
        "optimizer_weight_decay_all_zero": True,
        "passed": True,
        "train_curve": curve,
        "mobility_step5": {"code_flip_rate": 0.002, "multi_bin_share_of_flips": 0.0},
    }
    report.update(overrides)
    return report


def test_08_weight_decay_audit_training_curve_and_preflight_gate():
    decayed = nn.Linear(4, 4, bias=False)
    plain = nn.Linear(4, 2, bias=False)
    optimizer = torch.optim.AdamW(
        [{"params": decayed.parameters(), "weight_decay": 0.0}, {"params": [], "weight_decay": 0.0}], lr=6.0e-5
    )
    groups = qep.summarize_param_groups(optimizer)
    assert groups == [
        {"index": 0, "lr": 6.0e-5, "weight_decay": 0.0, "tensors": 1, "parameters": 16},
        {"index": 1, "lr": 6.0e-5, "weight_decay": 0.0, "tensors": 0, "parameters": 0},
    ]
    qep.require_zero_weight_decay(1, groups)
    empty_decaying = [dict(groups[0]), {**groups[1], "weight_decay": 0.01}]
    qep.require_zero_weight_decay(1, empty_decaying)
    coupled = torch.optim.AdamW(
        [{"params": decayed.parameters(), "weight_decay": 0.0}, {"params": plain.parameters(), "weight_decay": 0.01}],
        lr=6.0e-5,
    )
    with pytest.raises(RuntimeError, match="weight_decay must be exactly 0.0"):
        qep.require_zero_weight_decay(100, qep.summarize_param_groups(coupled))

    logs = [{"step": 0, "eval_loss": 0.12, "eval_distillation_loss": 0.12, "eval_sft_loss": 0.4}]
    logs += [
        {"step": s, "loss": 0.1 + s / 1000, "distillation_loss": 0.1, "sft_loss": 0.3, "grad_norm": 1.0 + s / 100,
         "learning_rate": 1e-6 * s, "num_unmasked_output_tokens_seen": 7000 * s}
        for s in range(1, 101)
    ]
    traj = qep._extract_training_trajectories({"logs": logs})
    assert [row["step"] for row in traj["train_curve"]] == list(range(1, 101))
    assert traj["step1_log"]["loss"] == 0.101 and traj["step100_log"]["num_unmasked_output_tokens_seen"] == 700000
    assert traj["eval_points"]["0"]["eval_distillation_loss"] == 0.12
    assert traj["grad_norm_summary"] == {"count": 100, "min": 1.01, "mean": pytest.approx(1.505), "max": 2.0}

    gate = qep.evaluate_arm_d_preflight(_preflight_report())
    assert gate["passed"] is True and all(gate["checks"].values())
    assert gate["thresholds"] == {
        "steps": 5,
        "max_final_loss": 0.30,
        "max_grad_norm": 10.0,
        "max_code_flip_rate": 0.05,
        "max_multi_bin_share_of_flips": 0.10,
    }

    def failing(check: str, **overrides) -> None:
        verdict = qep.evaluate_arm_d_preflight(_preflight_report(**overrides))
        assert verdict["passed"] is False and verdict["checks"][check] is False, check

    def curve_with(step: int, **values):
        curve = [dict(row) for row in _preflight_report()["train_curve"]]
        curve[step - 1].update(values)
        return curve

    failing("loss_not_exploding", train_curve=curve_with(5, loss=0.30))
    failing("grad_norm_bounded", train_curve=curve_with(3, grad_norm=10.5))
    failing("zero_non_finite", train_curve=curve_with(2, loss=float("nan")))
    failing("zero_non_finite", non_finite_events=1)
    failing("flip_rate_not_catastrophic", mobility_step5={"code_flip_rate": 0.05, "multi_bin_share_of_flips": 0.0})
    failing(
        "multi_bin_share_not_catastrophic", mobility_step5={"code_flip_rate": 0.01, "multi_bin_share_of_flips": 0.10}
    )
    failing("ran_exactly_the_preflight_steps", global_step=4, train_curve=_preflight_report()["train_curve"][:4])
    failing("weight_decay_zero_in_live_optimizer", optimizer_weight_decay_all_zero=False)
    failing("not_aborted", aborted="step 3: training loss is nan")
    failing("step0_and_buffer_invariants", passed=False)


# ---------------------------------------------------------------------------
# Test 9: mobility read from a live model equals mobility read from its saved checkpoint
# ---------------------------------------------------------------------------


def test_09_live_and_checkpoint_mobility_agree_and_buffer_drift_is_caught(tmp_path: Path):
    base_model, scales, zps, models, _ = _wrapped_tiny_arms((qep.ARM_D,))
    model = models[qep.ARM_D]
    wrapped = {n: m for n, m in model.named_modules() if isinstance(m, AffineSTEQuantizedLinear)}
    assert sorted(wrapped) == sorted(scales)

    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for layer in wrapped.values():
            s_exp = layer.affine_scales.float().repeat_interleave(AFFINE_GROUP_SIZE, dim=1)
            step = torch.randn(layer.weight.shape, generator=gen) * 0.6 * s_exp
            step[0, :8] = 0.0
            step[1, :4] = 2.5 * s_exp[1, :4]
            layer.weight.copy_((layer.weight.float() + step).to(torch.bfloat16))

    b1_dir, ckpt_dir = tmp_path / "b1", tmp_path / "checkpoint-5"
    b1_dir.mkdir()
    ckpt_dir.mkdir()
    save_file(
        {f"{path}.weight": base_model.get_submodule(path).weight.detach().clone() for path in scales},
        str(b1_dir / "model.safetensors"),
    )
    saved = {}
    for path, layer in wrapped.items():
        saved[f"{path}.weight"] = layer.weight.detach().clone()
        saved[f"{path}{AFFINE_SCALES_SUFFIX}"] = layer.affine_scales.detach().clone()
        saved[f"{path}{AFFINE_ZP_SUFFIX}"] = layer.affine_zero_points.detach().clone()
    save_file(saved, str(ckpt_dir / "model.safetensors"))

    shared = {"b1_start_dir": b1_dir, "scales_by_path": scales, "zps_by_path": zps}
    live = qep.compute_endpoint_mobility(
        arm=qep.ARM_D, end_weight=qep.live_weight_reader(model), end_label="live", **shared
    )
    from_ckpt = qep.compute_endpoint_mobility(
        arm=qep.ARM_D, end_weight=qep.checkpoint_weight_reader(ckpt_dir), end_label="live", **shared
    )
    as_arm_b = qep.compute_endpoint_mobility(
        arm="centered", end_weight=qep.checkpoint_weight_reader(ckpt_dir), end_label="live", **shared
    )
    assert live == from_ckpt
    assert {k: v for k, v in live.items() if k != "arm"} == {k: v for k, v in as_arm_b.items() if k != "arm"}
    assert live["flips_all"] > 0 and live["flips_step_gt1"] > 0
    assert live["flips_all"] == live["flips_step1"] + live["flips_step_gt1"]
    assert live["multi_bin_share_of_flips"] == live["flips_step_gt1"] / live["flips_all"]
    assert live["code_flip_rate"] == live["flips_all"] / live["n_total"]
    assert live["n_moved_from_arm_init"] < live["n_total"]

    assert qep.verify_live_buffers_unchanged(model, scales, zps) == {
        "layers_verified": len(scales),
        "scales_identical": True,
        "zero_points_identical": True,
    }
    first = next(iter(wrapped.values()))
    with torch.no_grad():
        first.affine_scales.mul_(2.0)
    with pytest.raises(ValueError, match="affine buffer drift"):
        qep.verify_live_buffers_unchanged(model, scales, zps)


# ---------------------------------------------------------------------------
# Test 10: two-sided bootstrap p-values and the archived + Arm D probe merge
# ---------------------------------------------------------------------------


def _probe_endpoint(token_counts, kl_per_token, master_kl, top1=0.92):
    total = float(sum(token_counts))
    kl_sums = [k * t for k, t in zip(kl_per_token, token_counts, strict=True)]
    row = {
        "token_counts": list(token_counts),
        "kl_sums": kl_sums,
        "top1_sums": [top1 * t for t in token_counts],
    }
    master_row = {**row, "kl_sums": [master_kl * t for t in token_counts]}
    return {
        "snapped_decoder_linear_sha256": "ab" * 32,
        "kl_teacher_vs_snapped": {"all": {"mean_kl": sum(kl_sums) / total, "same_top_token_as_the_teacher": top1}},
        "kl_teacher_vs_master": {"all": {"mean_kl": master_kl}},
        "kl_master_vs_snapped": {"all": {"mean_kl": 0.0}},
        "row_level_t_q": row,
        "row_level_t_m": master_row,
    }


def _probe_reports():
    gen = np.random.default_rng(5)
    toks = [int(t) for t in gen.integers(800, 2400, size=32)]
    groups = ["math"] * 16 + ["general_qa"] * 16
    noise = gen.normal(0.0, 0.004, size=(6, 32))
    kl = {
        "step0": 0.103 + noise[0],
        "orig": 0.0745 + noise[1],
        "centered": 0.1031 + noise[0] + 0.0001 * noise[2],
        "dither": 0.0746 + noise[1] + 0.02 * noise[3],
        qep.STEP0_CENTERED_LABEL: 0.103 + noise[0] + 1e-5,
        qep.ARM_D: 0.080 + noise[4],
    }
    master = {"step0": 0.0422, "orig": 0.1, "centered": 1.99, "dither": 0.18, qep.STEP0_CENTERED_LABEL: 0.1, qep.ARM_D: 0.3}
    scored = {name: _probe_endpoint(toks, kl[name].tolist(), master[name]) for name in kl}
    common_fields = {
        "rows": 32,
        "row_ids": [f"row{i}" for i in range(32)],
        "row_groups": groups,
        "scored_tokens": sum(toks),
        "bootstrap_draws": qep.BOOTSTRAP_DRAWS,
        "bootstrap_seed": qep.BOOTSTRAP_SEED,
        "affine_params_binding": {"sha256": qep.EXPECTED_AFFINE_PARAMS_SHA256},
    }
    archived_scored = {name: scored[name] for name in qep.ARCHIVED_PROBE_ENDPOINTS}
    archived = {
        **common_fields,
        "utc": "2026-12-06T13:30:00Z",
        "endpoints": archived_scored,
        "paired_bootstrap": qep._comparisons_all_and_by_group(
            archived_scored, groups, qep.PROBE_PAIRS_STAGE1, ("dither",)
        ),
    }
    incremental = {
        **common_fields,
        "utc": "2026-12-06T22:30:00Z",
        "endpoints": {name: scored[name] for name in (qep.STEP0_CENTERED_LABEL, qep.ARM_D)},
    }
    return archived, incremental


def test_10_two_sided_bootstrap_p_values_and_probe_merge():
    toks = [100, 200, 150, 250, 300, 100, 200, 150]
    always_higher = qep.paired_row_bootstrap_ci(toks, [0.10 * t for t in toks], [0.08 * t for t in toks], n_draws=2000, seed=7)
    assert always_higher["p_diff_gt_0"] == 1.0
    assert always_higher["p_two_sided"] == 0.0
    assert always_higher["p_two_sided_resolution"] == 2.0 / 2000

    gen = np.random.default_rng(3)
    tok = [int(t) for t in gen.integers(500, 1500, size=32)]
    sums_a = [float(0.075 * t + gen.normal(0.0, 0.5)) for t in tok]
    sums_b = [float(0.075 * t + gen.normal(0.0, 0.5)) for t in tok]
    noisy = qep.paired_row_bootstrap_ci(tok, sums_a, sums_b, n_draws=4000, seed=11)
    idx = np.random.default_rng(11).integers(0, 32, size=(4000, 32))
    boot = (np.asarray(sums_a)[idx].sum(axis=1) - np.asarray(sums_b)[idx].sum(axis=1)) / np.asarray(tok, float)[idx].sum(axis=1)
    reference = 2.0 * min(float((boot >= 0).mean()), float((boot <= 0).mean()))
    assert noisy["p_two_sided"] == pytest.approx(reference, abs=1e-12)
    assert noisy["p_two_sided"] == pytest.approx(2.0 * min(noisy["p_diff_gt_0"], 1.0 - noisy["p_diff_gt_0"]), abs=1e-12)
    assert 0.05 < noisy["p_two_sided"] <= 1.0 and not noisy["ci_excludes_zero"]
    # The #21Q C - A case: a directional probability of 0.6137 is a two-sided p of 0.7726, not 0.6137.
    assert 2.0 * min(0.6137, 1.0 - 0.6137) == pytest.approx(0.7726)

    archived, incremental = _probe_reports()
    merged = qep.merge_probe_reports(archived, incremental)
    assert merged["archived_stage1_bootstrap_reproduced"] is True
    kl_pairs = merged["paired_bootstrap"]["all"]["kl_teacher_vs_snapped"]
    assert set(kl_pairs) == {p[0] for p in qep.PROBE_PAIRS_STAGE1 + qep.PROBE_PAIRS_ARM_D}
    assert set(merged["paired_bootstrap"]["by_group"]) == {"math", "general_qa"}
    for pname in ("B_minus_A", "C_minus_A"):
        for field in ("diff_a_minus_b", "ci95_lo", "ci95_hi"):
            assert kl_pairs[pname][field] == archived["paired_bootstrap"]["all"]["kl_teacher_vs_snapped"][pname][field]
    assert kl_pairs["D_minus_B"]["ci_excludes_zero"] and kl_pairs["D_minus_B"]["p_two_sided"] == 0.0
    assert kl_pairs["D_minus_A"]["diff_a_minus_b"] == pytest.approx(
        merged["endpoint_summary"][qep.ARM_D]["kl_teacher_vs_snapped"]
        - merged["endpoint_summary"]["orig"]["kl_teacher_vs_snapped"]
    )
    assert kl_pairs["step0centered_minus_step0"]["diff_a_minus_b"] == pytest.approx(1e-5)
    restoration_d = merged["paired_bootstrap"]["all"][f"restoration_ratio_kl_{qep.ARM_D}"]
    assert restoration_d["R_point"] == pytest.approx(
        (restoration_d["L_centered"] - restoration_d["L_dither"])
        / (restoration_d["L_centered"] - restoration_d["L_original"])
    )
    assert 0.0 < restoration_d["R_point"] < 1.0
    assert "restoration_ratio_kl" in merged["paired_bootstrap"]["all"]

    parity = merged["step0_centered_parity"]
    assert parity["kl_teacher_vs_master_step0_centered"] == 0.1
    assert parity["abs_diff"] == pytest.approx(abs(0.1 - parity["kl_teacher_vs_snapped_step0_b1_600_archived"]))
    divergence = merged["master_divergence_vs_step0_centered"]
    assert divergence["arm_b_ratio"] == pytest.approx(1.99 / 0.1)
    assert divergence["arm_d_ratio"] == pytest.approx(0.3 / 0.1)

    wrong_rows = {**incremental, "row_ids": list(reversed(incremental["row_ids"]))}
    with pytest.raises(ValueError, match="did not score the same rows"):
        qep.merge_probe_reports(archived, wrong_rows)
    wrong_grid = {**incremental, "affine_params_binding": {"sha256": "0" * 64}}
    with pytest.raises(ValueError, match="different affine_params"):
        qep.merge_probe_reports(archived, wrong_grid)
    tampered = copy.deepcopy(archived)
    tampered["endpoints"]["orig"]["row_level_t_q"]["kl_sums"][0] += 5.0
    with pytest.raises(ValueError, match="is not reproduced"):
        qep.merge_probe_reports(tampered, incremental)
    missing = {**incremental, "endpoints": {qep.ARM_D: incremental["endpoints"][qep.ARM_D]}}
    with pytest.raises(ValueError, match="lack endpoints"):
        qep.merge_probe_reports(archived, missing)
