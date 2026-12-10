"""Task E: the CPDI feasibility parity logic and spec. CPU only, seeded synthetic tensors, the repo's quantizers."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import cpdi_feasibility as cf  # noqa: E402
from quantization.affine_ste import affine_quantize_to_codes  # noqa: E402
from quantization.hybrid_affine import snap_hybrid_masters  # noqa: E402
from quantization.ste import dequantize, snap_weight  # noqa: E402

SPEC = REPO_ROOT / "configs" / "edgethink" / "cpdi_feasibility.json"
FAILING_MANTISSAS = [20, 28, 36, 44, 52, 60, 68, 76, 84, 92, 100, 108, 116, 124]


@pytest.fixture(scope="module")
def model():
    return cf.build_synthetic_model(cf.PARITY_SEED)


@pytest.fixture(scope="module")
def step0(model):
    return cf.protocol_a_step0(model), cf.protocol_b_step0(model)


@pytest.fixture(scope="module")
def spec():
    return json.loads(SPEC.read_text(encoding="utf-8"))


# --- W4: live absmax re-quantization -------------------------------------------------------------------------------


def test_arbitrary_bf16_scales_fail_on_exactly_the_tie_mantissas():
    sweep = cf.bf16_scale_sweep()
    assert sweep["failing_mantissas"] == FAILING_MANTISSAS
    assert sweep["failing_mantissa_fraction"] == pytest.approx(14 / 128)
    assert sweep["outcome_depends_on_mantissa_only"]
    assert sweep["groups_codes_changed"] == 0
    assert set(sweep["scale_delta_ulps"]) == {"-1", "1"}
    assert sweep["second_pass_groups_scale_changed"] == 0
    assert not sweep["exact"]


def test_every_scale_the_quantizer_emits_re_absmaxes_exactly():
    sweep = cf.w4_reachable_absmax_sweep()
    assert sweep["exact"]
    assert sweep["groups_scale_changed"] == 0 and sweep["groups_codes_changed"] == 0
    assert sweep["excluded_bf16_overflow_absmax"] == [pytest.approx(3.3895313892515355e38)]
    assert sweep["distinct_scale_mantissas_reachable"] == 115
    assert sweep["reachable_mantissas_in_the_arbitrary_scale_failures"] == [sweep["clamp_scale_mantissa"]] == [44]


def test_requantize_parity_detects_a_foreign_scale():
    codes = torch.zeros(1, 64, dtype=torch.int8)
    codes[0, 0], codes[0, 1] = 7, -3
    scale = torch.tensor([[(120 << 7) | 20]], dtype=torch.int16).view(torch.bfloat16)  # failing mantissa 20
    report = cf.w4_requantize_parity(codes, scale)
    assert not report["exact"] and report["groups_scale_changed"] == 1 and report["groups_codes_changed"] == 0


def test_scales_that_fail_re_absmax_are_exactly_those_no_master_can_have():
    sweep = cf.w4_reachable_absmax_sweep()
    assert sweep["swept_scales_that_fail_re_absmax"] == 14 * len(cf.SWEEP_EXPONENT_FIELDS)
    assert sweep["swept_scales_that_fail_re_absmax_and_are_emittable"] == 0
    gen = torch.Generator().manual_seed(1)
    codes = torch.randint(-7, 8, (8, 128), generator=gen, dtype=torch.int8)
    codes[:, 0], codes[:, 64] = 7, -7
    mantissas = torch.tensor(FAILING_MANTISSAS[:8]).repeat_interleave(2).view(8, 2)
    foreign = ((118 << 7) | mantissas).to(torch.int16).view(torch.bfloat16)
    assert not bool(cf.w4_scales_emittable(foreign).any())
    assert not cf.w4_requantize_parity(codes, foreign)["exact"]
    with pytest.raises(RuntimeError):
        cf.reconstruct_w4_packed_only(codes, foreign, max_ulps=64)
    own = snap_weight(dequantize(codes, foreign, 64), 4, 64).scales  # what the quantizer makes of that weight
    assert bool(cf.w4_scales_emittable(own).all())
    weight, audit = cf.reconstruct_w4_packed_only(codes, own)
    assert audit["groups_repaired"] == 0 and torch.equal(snap_weight(weight, 4, 64).scales, own)


def test_w4_dither_preserves_grid_breaks_ties_and_is_seeded(model):
    key = sorted(model["w4"])[0]
    packed = snap_weight(model["w4"][key], 4, 64)
    base, _ = cf.reconstruct_w4_packed_only(packed.codes, packed.scales)
    first, audit = cf.w4_scale_preserving_dither(base, packed.codes, packed.scales, seed=3)
    again, _ = cf.w4_scale_preserving_dither(base, packed.codes, packed.scales, seed=3)
    other, _ = cf.w4_scale_preserving_dither(base, packed.codes, packed.scales, seed=4)
    snap = snap_weight(first, 4, 64)
    assert torch.equal(snap.codes, packed.codes) and torch.equal(snap.scales, packed.scales)
    assert torch.equal(first.view(torch.int16), again.view(torch.int16))
    assert not torch.equal(first.view(torch.int16), other.view(torch.int16))
    assert 0.23 < audit["residual_abs_mean_bins"] < 0.27
    magnitude = first.abs().unflatten(1, (-1, 64))
    assert int(((magnitude == magnitude.amax(-1, keepdim=True)).sum(-1) > 1).sum()) == 0


# --- Protocol A / B step 0 -----------------------------------------------------------------------------------------


def test_protocol_a_three_arms_one_digest_identical_w4(step0):
    a, _ = step0
    assert a["one_digest"] and a["w4_masters_identical_across_arms"]
    for audit in a["w3"].values():
        assert all(audit[arm]["codes_equal_orig"] and audit[arm]["snapped_equal_orig"] for arm in ("orig", "centered", "cpdi"))
        assert audit["centered"]["beyond_half_bin"] == 0 and audit["orig"]["beyond_half_bin"] > 0
        assert 0.24 < audit["cpdi"]["residual_abs_mean_bins"] < 0.26


def test_protocol_a_digest_moves_when_a_w3_master_crosses_a_bin(model, step0):
    a, _ = step0
    masters = dict(a["masters"]["cpdi"])
    path = sorted(model["w3"])[0]
    master, scales, zero_points = model["w3"][path]
    shifted = masters[f"{path}.weight"].clone()
    shifted[0, 0] = (shifted[0, 0].float() + 2.0 * scales[0, 0].float()).to(torch.bfloat16)
    assert not torch.equal(affine_quantize_to_codes(shifted, scales, zero_points), affine_quantize_to_codes(master, scales, zero_points))
    masters[f"{path}.weight"] = shifted
    s = {p: g[1] for p, g in model["w3"].items()}
    z = {p: g[2] for p, g in model["w3"].items()}
    digest = snap_hybrid_masters(masters, s, z, bits=4, group_size=64, device="cpu")[0]
    assert digest != a["hybrid_snap_sha256"]["orig"]


def test_protocol_b_packed_only_start_reproduces_the_reference(step0):
    _, b = step0
    assert b["naive_equals_reference"] and b["repaired_equals_reference"] and b["w4_dither_equals_reference"]
    assert b["w3_centered_master_equals_snapped"] and b["w4_naive_master_equals_snapped"]
    assert all(r["groups_scale_changed"] == 0 for r in b["w4_naive_requantize"].values())
    assert all(r["groups_repaired"] == 0 for r in b["w4_anchor_repair"].values())


def test_protocol_b_naive_start_breaks_on_scales_from_another_quantizer(model):
    key = sorted(model["w4"])[0]
    packed = snap_weight(model["w4"][key], 4, 64)
    foreign = ((packed.scales.view(torch.int16).to(torch.int32) & ~0x7F) | 20).to(torch.int16).view(torch.bfloat16)
    naive = snap_weight(dequantize(packed.codes, foreign, 64), 4, 64)
    assert not torch.equal(naive.scales, foreign)
    assert not bool(cf.w4_scales_emittable(foreign).any())
    assert bool(cf.w4_scales_emittable(packed.scales).all())


# --- Mobility records ----------------------------------------------------------------------------------------------


def test_w3_mobility_counts_crossings_and_two_bin_moves(model):
    path = sorted(model["w3"])[0]
    master, scales, zero_points = model["w3"][path]
    codes = affine_quantize_to_codes(master, scales, zero_points)
    inside = torch.nonzero((codes > 1) & (codes < 6))
    (r1, c1), (r2, c2) = inside[0].tolist(), inside[1].tolist()
    moved = master.clone()
    g1, g2 = c1 // 32, c2 // 32
    moved[r1, c1] = (moved[r1, c1].float() + scales[r1, g1].float()).to(torch.bfloat16)
    moved[r2, c2] = (moved[r2, c2].float() - 2.0 * scales[r2, g2].float()).to(torch.bfloat16)
    key = f"{path}.weight"
    record = cf.w3_mobility({key: moved}, {key: scales}, {key: zero_points}, {key: codes})
    assert tuple(record) == cf.W3_MOBILITY_FIELDS
    assert record["w3_code_flips_vs_step0"] == 2 and record["w3_flips_two_or_more_bins"] == 1
    assert record["w3_layers_with_flips"] == 1


def test_w4_mobility_separates_bin_crossings_from_regridding():
    gen = torch.Generator().manual_seed(5)
    master = (0.02 * torch.randn(4, 128, generator=gen)).to(torch.bfloat16)
    base = snap_weight(master, 4, 64)
    moved = master.clone()
    # Row 0, group 0: one interior element moves one bin outward; the group's absmax and scale do not move.
    small = int(torch.nonzero((base.codes[0, :64].abs() > 0) & (base.codes[0, :64].abs() < 5))[0])
    moved[0, small] = (moved[0, small].float() + torch.sign(moved[0, small].float()) * base.scales[0, 0].float()).to(torch.bfloat16)
    # Row 1, group 0: the absmax anchor grows by half, so the live scale rises and the group re-grids.
    anchor = int(master[1, :64].float().abs().argmax())
    moved[1, anchor] = (moved[1, anchor].float() * 1.5).to(torch.bfloat16)
    snaps = {"w": base}
    record, _ = cf.w4_mobility({"w": moved}, snaps, snaps)
    assert tuple(record) == cf.W4_MOBILITY_FIELDS
    assert record["w4_scale_groups_changed_vs_step0"] == 1 and record["w4_scale_up_vs_step0"] == 1
    assert record["w4_code_flips_in_unchanged_scale_groups"] >= 1
    assert record["w4_code_flips_in_changed_scale_groups"] >= 1
    assert record["w4_code_flips_vs_step0"] == (
        record["w4_code_flips_in_unchanged_scale_groups"] + record["w4_code_flips_in_changed_scale_groups"]
    )


def test_one_update_shows_what_parity_does_not_fix(model, step0):
    a, b = step0
    out = cf.one_update_mobility(model, a, b, step_bins=0.02, seed=cf.PARITY_SEED + 7)
    w4_sha = {arm: out[arm]["step1"]["w4_snapped_sha256"] for arm in ("A_orig", "A_centered", "A_cpdi")}
    assert len(set(w4_sha.values())) == 1
    assert out["A_centered"]["step1"]["w3_code_flips_vs_step0"] == 0 < out["A_orig"]["step1"]["w3_code_flips_vs_step0"]
    assert out["B_centered_repaired"]["step1"]["w4_code_flips_vs_step0"] == 0 < out["A_orig"]["step1"]["w4_code_flips_vs_step0"]
    assert out["B_centered_repaired"]["step0"]["w4_groups_with_tied_absmax"] > 10 * out["A_orig"]["step0"]["w4_groups_with_tied_absmax"]
    assert out["B_cpdi_w3w4"]["step0"]["w4_groups_with_tied_absmax"] == 0
    assert out["B_cpdi_w3w4"]["step1"]["w4_code_flips_vs_step0"] > 0.9 * out["A_orig"]["step1"]["w4_code_flips_vs_step0"]


# --- The spec ------------------------------------------------------------------------------------------------------


def test_spec_logging_fields_are_the_records(spec):
    cf.check_logging_fields(spec)
    broken = copy.deepcopy(spec)
    broken["mobility_logging"]["w4_fields"] = broken["mobility_logging"]["w4_fields"][:-1]
    with pytest.raises(ValueError):
        cf.check_logging_fields(broken)


def test_spec_costs_add_up_and_tampering_is_caught(spec):
    table = cf.cost_table(spec)
    assert table["protocol_a"] == {"base_dollars": 13.05, "with_gated_dollars": 15.48}
    assert table["protocol_b"] == {"base_dollars": 13.41, "with_gated_dollars": 19.61}
    assert table["combined_a_and_b"] == {"base_dollars": 22.44, "with_gated_dollars": 30.26}
    broken = copy.deepcopy(spec)
    broken["costs"]["protocol_b"]["items"][0]["dollars"] = 0.10
    with pytest.raises(ValueError):
        cf.cost_table(broken)


def test_spec_pins_the_inputs(spec):
    inputs = spec["inputs"]
    assert inputs["w4_master"]["sha256"] == "acb4226fb2416cbc4b5748367d495876765b3a37fb28c3cda50af6d7b18c9b55"
    assert inputs["affine_params"]["sha256"] == cf.AFFINE_PARAMS_SHA256
    assert inputs["reference_decoder_sha256"].startswith("1aa88e95") and inputs["reference_decoder_sha256"].endswith("8adb")
    assert inputs["packed_pre_wave_d"]["durably_stored"] is False
    assert inputs["packed_pre_wave_d"]["h3_affine_8"]["model_safetensors_sha256"].startswith("4ef3e617")


def test_parity_cli_writes_verdicts(tmp_path):
    out = tmp_path / "parity.json"
    assert cf.main(["parity", "--out", str(out)]) == 0
    verdicts = json.loads(out.read_text(encoding="utf-8"))["verdicts"]
    assert verdicts["protocol_a_step0_parity"] and verdicts["protocol_b_naive_step0_parity"]
    assert verdicts["w4_naive_parity_for_every_scale_the_quantizer_can_emit"]
