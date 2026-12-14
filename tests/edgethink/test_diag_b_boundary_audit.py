"""Unit tests for Diagnostic B directional boundary-distance audit (``scripts/edgethink/diag_b_boundary_audit.py``)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import diag_b_boundary_audit as diag_b  # noqa: E402


def test_exact_geometry_zero_update_zero_residual_outermost_and_invisible():
    # Synthetic W3 symmetric layer (q_min=-3, q_max=3, group_size=4) with exact scale s0 = 1.0 (bf16).
    # Construct 1 row of 8 weights (2 groups of 4):
    #   Group 0 (interior group, absmax=3.0 -> s0=1.0):
    #     idx 0: w0=0.25 -> c0=0, r0=+0.25; dw=+0.50 -> w1=0.75 -> c1=1 (aligned, d_dir=0.25, flipped)
    #     idx 1: w0=0.25 -> c0=0, r0=+0.25; dw=-0.125 -> w1=0.125 -> c1=0 (anti-aligned, d_dir=0.75, invisible move)
    #     idx 2: w0=0.0  -> c0=0, r0=0.0;   dw=+0.125 -> w1=0.125 -> c1=0 (zero residual, d_dir=0.50, invisible move)
    #     idx 3: w0=3.0  -> c0=3, r0=0.0;   dw=0.0 -> w1=3.0 -> c1=3 (outermost unclipped, zero update)
    #   Group 1 (saturated group with clip_factor=0.5, absmax=6.0 -> s0=1.0):
    #     idx 4: w0=6.0  -> raw0=6 > 3 -> c0=3 (clipped_saturated, r0=+3.0); dw=+0.5 -> outward (no boundary!)
    #     idx 5: w0=-3.0 -> c0=-3 (outermost_unclipped, r0=0.0); dw=+0.25 -> inward (d_dir=0.50, unflipped)
    #     idx 6: w0=-0.25-> c0=0, r0=-0.25; dw=-0.50 -> w1=-0.75 -> c1=-1 (aligned, d_dir=0.25, flipped)
    #     idx 7: w0=1.0  -> c0=1, r0=0.0;   dw=0.0 -> w1=1.0 -> c1=1 (zero update)
    w0 = torch.tensor([[0.25, 0.25, 0.0, 3.0, 6.0, -3.0, -0.25, 1.0]], dtype=torch.bfloat16)
    w1 = torch.tensor([[0.75, 0.125, 0.125, 3.0, 6.5, -2.75, -0.75, 1.0]], dtype=torch.bfloat16)
    s0 = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)
    s1 = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)
    u0 = w0.to(torch.float32) / torch.tensor([[1.0] * 8])
    raw0 = torch.round(u0)
    c0 = raw0.clamp(-3, 3).to(torch.int8)
    raw1 = torch.round(w1.to(torch.float32))
    c1 = raw1.clamp(-3, 3).to(torch.int8)

    acc = diag_b.PairAuditAccumulator("toy", {"parent": "P", "child": "C", "regime": "test"})
    acc.add_layer(
        mod_path="model.language_model.layers.0.mlp.gate_proj",
        bits=3,
        group_size=4,
        q_min=-3,
        q_max=3,
        w0=w0,
        w1=w1,
        c0=c0,
        s0=s0,
        u0=u0,
        raw0=raw0,
        c1=c1,
        s1=s1,
        raw1=raw1,
        c1_frozen_scale=c1,
    )
    out = acc.finalize()
    ov = out["overall"]
    assert ov["n_total"] == 8
    assert ov["zero_update_count"] == 2  # idx 3, 7
    assert ov["zero_residual_count"] == 4  # idx 2, 3, 5, 7
    assert ov["nonzero_update_zero_residual_count"] == 2  # idx 2, 5
    # Active (dw != 0 and r0 != 0): idx 0 (+,+ aligned), idx 1 (+,- anti), idx 4 (+,+ aligned), idx 6 (-,- aligned) -> 3/4!
    assert ov["active_count"] == 4
    assert ov["alignment_observed"] == pytest.approx(0.75)
    # Code flips: idx 0 (0->1) and idx 6 (0->-1) -> 2/8 = 0.25!
    assert ov["code_flip_count"] == 2
    assert ov["code_flip_rate"] == pytest.approx(0.25)
    # Invisible moves (dw != 0 and c1 == c0): idx 1, 2, 4, 5 -> 4 of 6 moved weights!
    assert ov["invisible_move_count"] == 4
    assert ov["invisible_move_share_of_moved"] == pytest.approx(4.0 / 6.0)
    # Outermost outward no boundary: idx 4 only!
    assert ov["outermost_outward_no_boundary_count"] == 1
    # Finite directional boundaries: strictly interior moved (idx 0: 0.25, idx 1: 0.75, idx 2: 0.50, idx 6: 0.25)
    # + outermost inward (idx 5: 0.50) -> 5 elements, mean = (0.25 + 0.75 + 0.50 + 0.25 + 0.50) / 5 = 0.45!
    assert ov["directional_boundary_finite_count"] == 5
    assert ov["mean_directional_boundary_norm"] == pytest.approx(0.45)
    assert ov["mean_directional_boundary_norm_flipped"] == pytest.approx(0.25)
    assert ov["mean_directional_boundary_norm_unflipped"] == pytest.approx((0.75 + 0.50 + 0.50) / 3.0)

    # Code regimes: strictly_interior (idx 0,1,2,6,7), outermost_unclipped (idx 3,5), clipped_saturated (idx 4)
    assert out["by_code_regime"]["strictly_interior"]["n_total"] == 5
    assert out["by_code_regime"]["outermost_unclipped"]["n_total"] == 2
    assert out["by_code_regime"]["clipped_saturated"]["n_total"] == 1
    # Group saturation: 1 interior group (4 elems) and 1 saturated group (4 elems).
    assert out["group_scale_and_saturation"]["parent_saturated_groups"] == 1
    assert out["by_group_saturation"]["interior_group"]["n_total"] == 4
    assert out["by_group_saturation"]["saturated_group"]["n_total"] == 4


def test_within_layer_hypergeometric_sign_perm_null_matches_monte_carlo_under_skewed_marginals():
    # Skewed marginals: P(r > 0) = 0.80, P(dw > 0) = 0.70, independent signs -> expected alignment = 0.8*0.7 + 0.2*0.3 = 0.62!
    n = 20_000
    gen = torch.Generator().manual_seed(99)
    r_sign = torch.where(torch.arange(n) < int(0.80 * n), 1.0, -1.0)
    dw_sign = torch.where(torch.arange(n) < int(0.70 * n), 1.0, -1.0)
    # Randomly shuffle dw_sign independently of r_sign so true alignment is drawn from the null.
    dw_sign = dw_sign[torch.randperm(n, generator=gen)]

    w0 = (0.25 * r_sign).reshape(100, 200).to(torch.bfloat16)
    w1 = (w0.to(torch.float32) + 0.05 * dw_sign.reshape(100, 200)).to(torch.bfloat16)
    s0 = torch.ones((100, 5), dtype=torch.bfloat16)
    u0 = w0.to(torch.float32)
    raw0 = torch.round(u0)
    c0 = raw0.clamp(-3, 3).to(torch.int8)
    raw1 = torch.round(w1.to(torch.float32))
    c1 = raw1.clamp(-3, 3).to(torch.int8)

    acc = diag_b.PairAuditAccumulator("skew_null", {"parent": "P", "child": "C", "regime": "test"})
    acc.add_layer(
        mod_path="model.language_model.layers.5.self_attn.q_proj",
        bits=4,
        group_size=40,
        q_min=-7,
        q_max=7,
        w0=w0,
        w1=w1,
        c0=c0,
        s0=s0,
        u0=u0,
        raw0=raw0,
        c1=c1,
        s1=s0,
        raw1=raw1,
        c1_frozen_scale=c1,
    )
    out = acc.finalize()
    ov = out["overall"]
    assert ov["alignment_null_within_layer_perm"] == pytest.approx(0.62, abs=1e-6)
    # Observed independent shuffle should be within ~3.5 SE of 0.62 (NOT centered at 0.50!).
    assert abs(ov["alignment_z_score"]) < 4.0
    mc = out["mc_sign_perm_sanity_check"]
    assert abs(mc["empirical_perm_alignment"] - mc["analytical_hypergeom_alignment"]) < 0.015


def test_affine_w3_quantizer_matches_expected_codes_and_residuals():
    # w_g = [-2.0, 0.0, 0.4, 3.6, 5.0, -3.0, 1.0, 2.0], scale = 1.0, zp = 3 -> u = w/s + 3 = [1, 3, 3.4, 6.6, 8.0, 0, 4, 5]
    # raw = [1, 3, 3, 7, 8, 0, 4, 5]; clamped {0..7} = [1, 3, 3, 7, 7, 0, 4, 5]
    # clipped saturated: idx 4 (raw=8 > 7, r = 8.0 - 7 = +1.0)
    w = torch.tensor([[-2.0, 0.0, 0.4, 3.6, 5.0, -3.0, 1.0, 2.0]], dtype=torch.bfloat16)
    sc = torch.tensor([[1.0]], dtype=torch.bfloat16)
    zp = torch.tensor([[3]], dtype=torch.int8)
    codes, _, snapped, u_cont, raw, q_min, q_max = diag_b.quantize_affine_layer(w, sc, zp, group_size=8)
    assert (q_min, q_max) == (0, 7)
    assert codes.tolist() == [[1, 3, 3, 7, 7, 0, 4, 5]]
    assert snapped.tolist() == [[-2.0, 0.0, 0.0, 4.0, 4.0, -3.0, 1.0, 2.0]]
    assert raw[0, 4].item() == pytest.approx(8.0)
    assert (u_cont[0, 2] - codes[0, 2]).item() == pytest.approx(float(torch.tensor(0.4, dtype=torch.bfloat16)), abs=1e-3)


def test_three_way_arm_accumulator_counts_shared_specific_and_conflicting_flips():
    c0 = torch.tensor([[0, 0, 0, 0, 0, 0]], dtype=torch.int8)
    ca = torch.tensor([[0, 1, 1, 1, 1, 0]], dtype=torch.int8)
    cb = torch.tensor([[0, 1, 2, -1, 0, -1]], dtype=torch.int8)
    w0 = torch.zeros((1, 6), dtype=torch.bfloat16)
    wa = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 0.0]], dtype=torch.bfloat16)
    wb = torch.tensor([[0.0, 1.0, 2.0, -1.0, 0.0, -1.0]], dtype=torch.bfloat16)

    acc = diag_b.ThreeWayArmAccumulator()
    acc.add_layer(mod_path="model.language_model.layers.0.mlp.up_proj", bits=3, w0=w0, w_a=wa, w_b=wb, c0=c0, c_a=ca, c_b=cb)
    res = acc.finalize()["overall"]
    assert res["n_total"] == 6
    assert res["neither_flipped_rate"] == pytest.approx(1 / 6)
    assert res["shared_same_code_flip_count"] == 1  # idx 1
    assert res["shared_same_dir_diff_mag_count"] == 1  # idx 2
    assert res["conflicting_code_flip_count"] == 1  # idx 3
    assert res["arm_a_only_flip_count"] == 1  # idx 4
    assert res["arm_b_only_flip_count"] == 1  # idx 5
    # Cosine: dot = 1 + 2 - 1 = 2; ||wa|| = sqrt(4) = 2; ||wb|| = sqrt(1+4+1+1) = sqrt(7) -> 2 / (2*sqrt(7)) = 1/sqrt(7)
    assert res["master_displacement_cosine"] == pytest.approx(1.0 / math.sqrt(7.0), abs=1e-5)
    # Both moved on idx 1 (+,+), 2 (+,+), 3 (+,-) -> 2/3 sign agreement
    assert res["master_displacement_sign_agreement"] == pytest.approx(2.0 / 3.0)


def test_b1_sidecar_compatibility_rejects_mismatched_grid_or_clip_factors():
    b1_spec = {"clip_factors": {"sha256": "a" * 64}}
    good_q = {
        "exploratory": "pilot_b1_w4_attn_down_act",
        "bits": 3,
        "group_size": 64,
        "bits_by_kind": {"q_proj": 4, "gate_proj": 3},
        "scale_policy_by_kind": {"q_proj": "dynamic_absmax", "gate_proj": "fixed_clip_factor"},
        "scale_dtype": "bfloat16",
        "scale_clamp_min": 1e-8,
        "wrapped_layers": 258,
        "clip_factors": {"sha256": "a" * 64},
    }
    p = {"label": "P", "sidecar": {"quantizer": dict(good_q)}}
    c = {"label": "C", "sidecar": {"quantizer": dict(good_q)}}
    assert diag_b.verify_b1_sidecar_compatibility(p, c, b1_spec)["compatible"] is True

    bad_grid = {"label": "C", "sidecar": {"quantizer": {**good_q, "group_size": 32}}}
    with pytest.raises(ValueError, match="B1 sidecar mismatch"):
        diag_b.verify_b1_sidecar_compatibility(p, bad_grid, b1_spec)

    bad_clip = {"label": "C", "sidecar": {"quantizer": {**good_q, "clip_factors": {"sha256": "b" * 64}}}}
    with pytest.raises(ValueError, match="clip_factors SHA mismatch"):
        diag_b.verify_b1_sidecar_compatibility(p, bad_clip, b1_spec)


def test_markdown_renderer_includes_guardrails_and_all_sections(tmp_path: Path):
    # Minimal synthetic report through PairAuditAccumulator + ThreeWayArmAccumulator + render_markdown_report.
    w0 = torch.linspace(-1.0, 1.0, 64, dtype=torch.bfloat16).reshape(1, 64)
    wa = (w0.to(torch.float32) + 0.02).to(torch.bfloat16)
    wb = (w0.to(torch.float32) + 0.015).to(torch.bfloat16)
    c0, s0, u0, raw0, qmin, qmax = diag_b.quantize_b1_layer(w0, bits=4, group_size=64, clip_factors=None)
    ca, sa, _, rawa, _, _ = diag_b.quantize_b1_layer(wa, bits=4, group_size=64, clip_factors=None)
    cb, sb, _, rawb, _, _ = diag_b.quantize_b1_layer(wb, bits=4, group_size=64, clip_factors=None)

    def _pair(name: str, regime: str):
        acc = diag_b.PairAuditAccumulator(name, {"parent": "P", "child": "C", "regime": regime})
        acc.add_layer(
            mod_path="model.language_model.layers.0.self_attn.q_proj",
            bits=4, group_size=64, q_min=qmin, q_max=qmax,
            w0=w0, w1=wa, c0=c0, s0=s0, u0=u0, raw0=raw0, c1=ca, s1=sa, raw1=rawa, c1_frozen_scale=ca,
        )
        return acc.finalize()

    tw = diag_b.ThreeWayArmAccumulator()
    tw.add_layer(mod_path="model.language_model.layers.0.self_attn.q_proj", bits=4, w0=w0, w_a=wa, w_b=wb, c0=c0, c_a=ca, c_b=cb)

    report = {
        "schema_version": 1,
        "diagnostic": "Diagnostic B — Directional Boundary-Distance Audit",
        "generated_utc": "2026-12-06T00:00:00Z",
        "runtime_seconds": 1.0,
        "execution_environment": {"cpu_cores": 8, "memory_mb": 16384},
        "scientific_guardrails": diag_b.SCIENTIFIC_GUARDRAILS,
        "checkpoints_verified": {
            "b1_600": {"label": "B1-600", "dir": "/mnt/halo/b1", "weights_bytes": 128, "weights_sha256": "0" * 64, "pinned_sha256_matches": True}
        },
        "b1_clip_factors_verified": {"sha256": "1" * 64, "layers_with_fixed_clip": 84},
        "pairs": {
            "b1_to_arm_a": _pair("b1_to_arm_a", "cross_objective_adaptation"),
            "b1_to_arm_b": _pair("b1_to_arm_b", "cross_objective_adaptation"),
            "arm_b_to_smpo_21d": _pair("arm_b_to_smpo_21d", "cross_objective_adaptation"),
            "b1_to_21b2_qad250": _pair("b1_to_21b2_qad250", "same_objective_continuation_new_grid"),
        },
        "arm_a_vs_arm_b_from_b1": tw.finalize(),
    }
    md = diag_b.render_markdown_report(report)
    assert diag_b.SCIENTIFIC_GUARDRAILS in md
    assert "Three-Way Comparison" in md
    assert "b1_to_21b2_qad250" in md
    # Also verify --render-only-from-json CLI path works cleanly.
    j_path = tmp_path / "r.json"
    m_path = tmp_path / "r.md"
    j_path.write_text(json.dumps(report), encoding="utf-8")
    assert diag_b.main(["--render-only-from-json", str(j_path), "--md-out", str(m_path)]) == 0
    assert m_path.read_text(encoding="utf-8") == md


def test_sharded_merge_matches_sequential_identically() -> None:
    """Merging sharded PairAuditAccumulator and ThreeWayArmAccumulator reproduces sequential totals."""
    torch.manual_seed(7)
    layers = [
        ("model.language_model.layers.0.self_attn.q_proj", 4),
        ("model.language_model.layers.5.mlp.gate_proj", 3),
        ("model.language_model.layers.20.mlp.up_proj", 3),
        ("model.language_model.layers.35.mlp.down_proj", 4),
    ]
    seq_p = diag_b.PairAuditAccumulator("seq", {"regime": "cross_objective_adaptation"})
    seq_t = diag_b.ThreeWayArmAccumulator()
    sh0_p = diag_b.PairAuditAccumulator("s0", {"regime": "cross_objective_adaptation"})
    sh1_p = diag_b.PairAuditAccumulator("s1", {"regime": "cross_objective_adaptation"})
    sh0_t = diag_b.ThreeWayArmAccumulator()
    sh1_t = diag_b.ThreeWayArmAccumulator()

    for idx, (path, bits) in enumerate(layers):
        w0 = torch.randn((8, 64), dtype=torch.bfloat16)
        wa = (w0.float() + 0.05 * torch.randn_like(w0.float())).to(torch.bfloat16)
        wb = (w0.float() + 0.05 * torch.randn_like(w0.float())).to(torch.bfloat16)
        c0, s0, u0, raw0, qmin, qmax = diag_b.quantize_b1_layer(w0, bits=bits, group_size=32, clip_factors=None)
        ca, sa, _, rawa, _, _ = diag_b.quantize_b1_layer(wa, bits=bits, group_size=32, clip_factors=None)
        cb, _, _, _, _, _ = diag_b.quantize_b1_layer(wb, bits=bits, group_size=32, clip_factors=None)
        kwargs = dict(
            mod_path=path, bits=bits, group_size=32, q_min=qmin, q_max=qmax,
            w0=w0, w1=wa, c0=c0, s0=s0, u0=u0, raw0=raw0, c1=ca, s1=sa, raw1=rawa, c1_frozen_scale=ca,
        )
        seq_p.add_layer(**kwargs)
        (sh0_p if idx % 2 == 0 else sh1_p).add_layer(**kwargs)
        t_kw = dict(mod_path=path, bits=bits, w0=w0, w_a=wa, w_b=wb, c0=c0, c_a=ca, c_b=cb)
        seq_t.add_layer(**t_kw)
        (sh0_t if idx % 2 == 0 else sh1_t).add_layer(**t_kw)

    merged_p = diag_b.PairAuditAccumulator("seq", {"regime": "cross_objective_adaptation"})
    merged_p.merge_from(sh0_p)
    merged_p.merge_from(sh1_p)
    merged_t = diag_b.ThreeWayArmAccumulator()
    merged_t.merge_from(sh0_t)
    merged_t.merge_from(sh1_t)

    fin_seq = seq_p.finalize()
    fin_mrg = merged_p.finalize()
    for key in (
        "n_total", "zero_update_count", "active_count", "code_flip_count", "invisible_move_count"
    ):
        assert fin_mrg["overall"][key] == fin_seq["overall"][key]
    assert fin_mrg["overall"]["alignment_observed"] == pytest.approx(fin_seq["overall"]["alignment_observed"], rel=1e-12)
    assert fin_mrg["overall"]["alignment_null_within_layer_perm"] == pytest.approx(
        fin_seq["overall"]["alignment_null_within_layer_perm"], rel=1e-12
    )
    assert fin_mrg["overall"]["mean_abs_dw_over_s0"] == pytest.approx(fin_seq["overall"]["mean_abs_dw_over_s0"], rel=1e-7)
    for label, _, _ in diag_b.MAG_BINS:
        assert fin_mrg["by_norm_update_mag"][label]["n_total"] == fin_seq["by_norm_update_mag"][label]["n_total"]
        assert fin_mrg["by_norm_update_mag"][label]["active_count"] == fin_seq["by_norm_update_mag"][label]["active_count"]
    assert fin_mrg["quantiles"] == fin_seq["quantiles"]
    assert [r["path"] for r in fin_mrg["per_layer"]] == [r["path"] for r in fin_seq["per_layer"]]

    t_seq = seq_t.finalize()["overall"]
    t_mrg = merged_t.finalize()["overall"]
    assert t_mrg["shared_same_code_flip_count"] == t_seq["shared_same_code_flip_count"]
    assert t_mrg["conflicting_code_flip_count"] == t_seq["conflicting_code_flip_count"]
    assert t_mrg["master_displacement_cosine"] == pytest.approx(t_seq["master_displacement_cosine"], rel=1e-7)


def test_c_kernel_matches_python_reference_bit_for_bit() -> None:
    """When gcc is available, the single-pass C99+OpenMP kernel matches the Python reference exactly."""
    if diag_b._load_c_kernel() is None:
        pytest.skip("gcc not available on this host")
    assert diag_b.verify_c_kernel_parity() is True
