"""CPU tests of the alternative three-bit representations of Prompt 20b, on small toy tensors."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from quantization.mixed_precision import packed_bpw, snap_weight_clipped
from quantization.ste import snap_weight
from quantization.w3_representations import (
    PHYSICAL_STORAGE,
    ZERO_POINT_BITS,
    ZERO_POINTS,
    GridSnap,
    act_weighted_mse,
    apply_smoothing,
    bpw_accounting,
    choose_smoothing,
    codebook_counts,
    codebook_utilization,
    dequantize_grid,
    refine_scales,
    saturation_counts,
    saturation_rates,
    smoothed_moments,
    smoothing_factors,
    snap_affine8,
    snap_signed8,
    snap_symmetric7,
    verify_on_grid,
)


def _weight(rows=8, columns=64, seed=0, dtype=torch.bfloat16):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, columns, generator=generator) * 0.02).to(dtype)


def _moments(columns=64, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(columns, generator=generator) * 4 + 0.01


def _group_errors(weight, snapped, moments, group_size):
    squares = (snapped.float() - weight.float()).square() * moments.float()
    return squares.unflatten(1, (-1, group_size)).sum(-1)


def test_symmetric7_is_the_act_and_mse_snap_byte_for_byte():
    weight, moments = _weight(), _moments()
    for channel_weights in (None, moments):
        ours = snap_symmetric7(weight, 32, channel_weights)
        theirs, _ = snap_weight_clipped(weight, 3, 32, channel_weights=channel_weights)
        assert torch.equal(ours.codes, theirs.codes) and torch.equal(ours.scales, theirs.scales)
        assert torch.equal(ours.snapped_weight, theirs.snapped_weight)
        assert (ours.q_min, ours.q_max, ours.levels) == (-3, 3, 7)
    absmax = snap_symmetric7(weight, 64, factors=(1.0,))
    assert torch.equal(absmax.snapped_weight, snap_weight(weight, 3, 64).snapped_weight)


def test_signed8_uses_minus_four_and_reproduces_its_own_grid_exactly():
    codes = torch.arange(-4, 4, dtype=torch.float32).repeat(2, 4)  # every group holds -4..3
    weight = (codes * 0.25).to(torch.bfloat16)
    snap = snap_signed8(weight, 32)
    verify_on_grid(snap)
    assert torch.equal(snap.snapped_weight, weight)
    assert int(snap.codes.min()) == -4 and int(snap.codes.max()) == 3
    assert snap.levels == 8
    seven = snap_symmetric7(weight, 32)
    assert float((seven.snapped_weight.float() - weight.float()).abs().max()) > 0  # seven levels cannot hold eight


def test_signed8_search_is_no_worse_than_its_unclipped_scale_and_respects_weights():
    weight, moments = _weight(seed=3), _moments(seed=4)
    searched = snap_signed8(weight, 32, moments)
    unclipped = snap_signed8(weight, 32, moments, factors=(1.0,))
    for snap in (searched, unclipped):
        verify_on_grid(snap)
        assert int(snap.codes.min()) >= -4 and int(snap.codes.max()) <= 3
    assert bool((_group_errors(weight, searched.snapped_weight, moments, 32)
                 <= _group_errors(weight, unclipped.snapped_weight, moments, 32) + 1e-12).all())  # fmt: skip
    with pytest.raises(ValueError, match="contain 1"):
        snap_signed8(weight, 32, factors=(0.9,))
    with pytest.raises(ValueError, match="tile"):
        snap_signed8(weight[:, :48], 32)


def test_affine8_int3_zero_point_is_exact_on_its_grid_and_keeps_zero():
    codes = torch.arange(0, 8, dtype=torch.float32).repeat(2, 4)
    weight = ((codes - 2) * 0.25).to(torch.bfloat16)  # range [-0.5, 1.25]: z = 2, s = 0.25
    snap = snap_affine8(weight, 32, zero_point="int3")
    verify_on_grid(snap)
    assert torch.equal(snap.snapped_weight, weight)
    assert snap.offsets.dtype == torch.int8 and bool((snap.offsets == 2).all())
    assert int(snap.codes.min()) == 0 and int(snap.codes.max()) == 7
    zeros = torch.zeros(2, 32, dtype=torch.bfloat16)
    assert torch.equal(snap_affine8(zeros, 32).snapped_weight, zeros)


def test_affine8_bf16_offset_represents_a_shifted_range_exactly():
    codes = torch.arange(0, 8, dtype=torch.float32).repeat(2, 4)
    weight = (1.0 + codes * 0.125).to(torch.bfloat16)  # all positive: an offset of 1, a scale of 1/8
    snap = snap_affine8(weight, 32, zero_point="bf16")
    verify_on_grid(snap)
    assert torch.equal(snap.snapped_weight, weight)
    assert snap.offsets.dtype == torch.bfloat16
    int3 = snap_affine8(weight, 32, zero_point="int3")  # its range must hold 0, so the steps are coarser
    assert float((int3.snapped_weight.float() - weight.float()).abs().max()) > 0
    with pytest.raises(ValueError, match="zero_point"):
        snap_affine8(weight, 32, zero_point="int4")


@pytest.mark.parametrize("snapper", [snap_symmetric7, snap_signed8, snap_affine8,
                                     lambda w, g, h: snap_affine8(w, g, h, zero_point="bf16")])  # fmt: skip
def test_refine_never_raises_a_groups_weighted_error_and_stays_on_grid(snapper):
    weight, moments = _weight(rows=16, seed=5), _moments(seed=6)
    start = snapper(weight, 32, moments)
    refined = refine_scales(weight, start, moments)
    verify_on_grid(refined)
    before = _group_errors(weight, start.snapped_weight, moments, 32)
    after = _group_errors(weight, refined.snapped_weight, moments, 32)
    assert bool((after <= before * (1 + 1e-6) + 1e-12).all())
    assert torch.equal(refine_scales(weight, start, moments, passes=0).snapped_weight, start.snapped_weight)


def test_refine_finds_the_closed_form_scale_of_a_group():
    generator = torch.Generator().manual_seed(7)
    codes = torch.randint(-3, 4, (4, 32), generator=generator).float()
    codes[:, 0] = 3
    noise = 1 + 0.02 * (torch.rand(4, 32, generator=generator) * 2 - 1)
    weight = codes * 0.01 * noise
    weight[:, 0] = 3 * 0.01 * 1.05  # the absmax scale starts 5% too large
    weight = weight.to(torch.bfloat16)
    start = snap_symmetric7(weight, 32, factors=(1.0,))
    assert torch.equal(start.codes.float(), codes)
    refined = refine_scales(weight, start, torch.ones(32))
    assert torch.equal(refined.codes.float(), codes)
    closed = (codes * weight.float()).sum(-1) / codes.square().sum(-1)
    assert torch.allclose(refined.scales.float().squeeze(-1), closed, rtol=2**-7)
    assert float(refined.scales.float().max()) < float(start.scales.float().min())
    moments = torch.ones(32)
    assert float(_group_errors(weight, refined.snapped_weight, moments, 32).sum()) < float(
        _group_errors(weight, start.snapped_weight, moments, 32).sum()
    )


def test_verify_on_grid_refuses_codes_and_values_off_the_grid():
    weight = _weight()
    snap = snap_symmetric7(weight, 32)
    verify_on_grid(snap)
    bad_codes = snap.codes.clone()
    bad_codes[0, 0] = 4
    with pytest.raises(ValueError, match="leave"):
        verify_on_grid(GridSnap(bad_codes, snap.scales, None, snap.snapped_weight, -3, 3, 32))
    nudged = snap.snapped_weight.clone()
    nudged[0, 0] += 0.5
    with pytest.raises(ValueError, match="dequantized"):
        verify_on_grid(GridSnap(snap.codes, snap.scales, None, nudged, -3, 3, 32))
    wide = snap_signed8((torch.arange(-4, 4).repeat(1, 4) * 0.25).to(torch.bfloat16), 32)
    with pytest.raises(ValueError, match="leave"):
        verify_on_grid(GridSnap(wide.codes, wide.scales, None, wide.snapped_weight, -3, 3, 32))


def test_act_weighted_mse_is_the_channel_weighted_mean_squared_error():
    weight, moments = _weight(), _moments()
    approximation = snap_symmetric7(weight, 32).snapped_weight
    expected = float(((approximation.float() - weight.float()).square() * moments).sum()) / weight.numel()
    assert act_weighted_mse(weight, approximation, moments) == pytest.approx(expected, rel=1e-6)


def test_saturation_counts_the_weights_beyond_a_clipped_scale():
    weight = torch.zeros(2, 32)
    weight[0, 0], weight[0, 1], weight[1, :] = 3.0, 1.0, 0.5
    scales = torch.tensor([[0.5], [0.5]], dtype=torch.bfloat16)  # group 0 clips its 3.0 (6 > 3); group 1 does not
    codes = torch.round(weight / 0.5).clamp(-3, 3).to(torch.int8)
    snap = GridSnap(codes, scales, None, dequantize_grid(codes, scales, None, None, 32), -3, 3, 32)
    counts = saturation_counts(weight, snap)
    assert counts == {"elements": 64, "saturated_elements": 1, "groups": 2, "saturated_groups": 1}
    assert saturation_rates(counts) == {"element_rate": 1 / 64, "group_rate": 0.5}
    assert saturation_counts(weight, snap_symmetric7(weight.to(torch.bfloat16), 32, factors=(1.0,)))[
        "saturated_elements"
    ] == 0


def test_codebook_counts_and_utilization():
    weight = (torch.arange(-4, 4, dtype=torch.float32).repeat(1, 4) * 0.25).to(torch.bfloat16)
    snap = snap_signed8(weight, 32)
    counts = codebook_counts(snap)
    assert counts["q_min"] == -4 and counts["counts"] == [4] * 8
    assert counts["groups"] == 1 and counts["groups_using_every_level"] == 1
    used = codebook_utilization(counts)
    assert used["levels"] == list(range(-4, 4)) and used["levels_used"] == 8
    assert used["entropy_bits"] == pytest.approx(3.0)
    assert used["share_of_groups_using_every_level"] == 1.0
    sparse = codebook_counts(snap_symmetric7(torch.zeros(1, 32, dtype=torch.bfloat16), 32))
    assert sparse["counts"] == [0, 0, 0, 32, 0, 0, 0] and codebook_utilization(sparse)["entropy_bits"] == 0.0


def test_bpw_accounting_counts_codes_scales_and_zero_points():
    assert sorted(ZERO_POINT_BITS) == sorted(ZERO_POINTS)
    int3 = bpw_accounting(8, 32, "int3")
    assert int3["packed_bpw"] == pytest.approx((32 * 3 + 16 + 3) / 32) == pytest.approx(3.59375)
    assert bpw_accounting(8, 32, "bf16")["packed_bpw"] == pytest.approx(4.0)
    seven = bpw_accounting(7, 32)
    assert seven["packed_bpw"] == packed_bpw(3, 32) == 3.5
    assert seven["numerical_bpw"] == pytest.approx(math.log2(7)) and seven["code_bits"] == 3
    assert bpw_accounting(8, 32)["numerical_bpw"] == 3.0
    assert int3["physical_storage"] == PHYSICAL_STORAGE == "not verified (simulated BF16 snap)"
    with pytest.raises(ValueError):
        bpw_accounting(8, 32, "int4")


def _gated_mlp(x, gate, up, down):
    return F.linear(F.gelu(F.linear(x, gate), approximate="tanh") * F.linear(x, up), down)


def _toy_mlp(hidden=32, intermediate=64, seed=11):
    generator = torch.Generator().manual_seed(seed)
    gate = torch.randn(intermediate, hidden, generator=generator) * 0.2
    up = torch.randn(intermediate, hidden, generator=generator) * torch.logspace(-2, 1, intermediate).unsqueeze(1)
    down = torch.randn(hidden, intermediate, generator=generator) * torch.logspace(1, -2, intermediate).unsqueeze(0)
    x = torch.randn(256, hidden, generator=generator)
    return gate, up, down, x


@pytest.mark.parametrize("power_of_two", [False, True])
def test_smoothing_preserves_a_gated_mlp_exactly_in_float32(power_of_two):
    gate, up, down, x = _toy_mlp()
    factors = smoothing_factors(up, down, 0.5, power_of_two=power_of_two)
    assert not bool(torch.all(factors == 1.0))  # the transform does something
    smoothed_up, smoothed_down = apply_smoothing(up, down, factors)
    assert float((_gated_mlp(x, gate, smoothed_up, smoothed_down) - _gated_mlp(x, gate, up, down)).abs().max()) < 1e-5
    wrong_up, _ = apply_smoothing(up, down, factors)
    assert float((_gated_mlp(x, gate, wrong_up, down) - _gated_mlp(x, gate, up, down)).abs().max()) > 1e-3


def test_power_of_two_smoothing_is_bit_exact_in_bf16():
    gate, up, down, x = (tensor.to(torch.bfloat16) for tensor in _toy_mlp(seed=12))
    factors = smoothing_factors(up, down, 1.0, power_of_two=True)
    smoothed_up, smoothed_down = apply_smoothing(up, down, factors)
    assert torch.equal((smoothed_up.float() / factors.unsqueeze(1)).to(torch.bfloat16), up)
    assert torch.equal(_gated_mlp(x, gate, smoothed_up, smoothed_down), _gated_mlp(x, gate, up, down))


def test_smoothed_down_moments_are_d_squared_times_the_original_empirically():
    gate, up, down, x = _toy_mlp(seed=13)
    factors = smoothing_factors(up, down, 0.5, power_of_two=False)
    smoothed_up, _ = apply_smoothing(up, down, factors)
    original = F.gelu(F.linear(x, gate), approximate="tanh") * F.linear(x, up)
    transformed = F.gelu(F.linear(x, gate), approximate="tanh") * F.linear(x, smoothed_up)
    moments = original.square().mean(0)
    assert torch.allclose(smoothed_moments(moments, factors), transformed.square().mean(0), rtol=1e-4, atol=1e-8)
    assert not torch.allclose(moments, transformed.square().mean(0), rtol=1e-2)


def test_smoothing_factors_balance_ranges_and_respect_bounds():
    _, up, down, _ = _toy_mlp(seed=14)
    balanced = smoothing_factors(up, down, 0.5, max_ratio=1e6, power_of_two=False)
    smoothed_up, smoothed_down = apply_smoothing(up, down, balanced)
    ratio = smoothed_up.abs().amax(1) / smoothed_down.abs().amax(0)
    assert torch.allclose(ratio, ratio[0].expand_as(ratio), rtol=1e-4)  # equal up to the common normalization
    assert float(balanced.log().mean()) == pytest.approx(0.0, abs=1e-5)
    bounded = smoothing_factors(up, down, 1.0, max_ratio=4.0, power_of_two=True)
    exponents = bounded.log2()
    assert bool((exponents == exponents.round()).all()) and float(exponents.abs().max()) <= 2
    dead_up = up.clone()
    dead_up[3] = 0
    assert float(smoothing_factors(dead_up, down, 0.5)[3]) == 1.0
    with pytest.raises(ValueError):
        smoothing_factors(up, down.T, 0.5)
    with pytest.raises(ValueError):
        apply_smoothing(up, down, -torch.ones(up.shape[0]))


def test_up_snap_is_invariant_under_power_of_two_row_scaling():
    _, up, down, _ = _toy_mlp(seed=15)
    up, down = up.to(torch.bfloat16), down.to(torch.bfloat16)
    factors = smoothing_factors(up, down, 1.0)
    smoothed_up, _ = apply_smoothing(up, down, factors)
    moments = _moments(up.shape[1], seed=16)
    plain = snap_symmetric7(up, 32, moments).snapped_weight.float()
    scaled = snap_symmetric7(smoothed_up, 32, moments).snapped_weight.float()
    assert torch.equal(scaled / factors.unsqueeze(1), plain)


def test_choose_smoothing_picks_a_transform_that_lowers_the_down_error():
    _, up, down, _ = _toy_mlp(seed=17)
    up, down = up.to(torch.bfloat16), down.to(torch.bfloat16)
    moments = _moments(down.shape[1], seed=18)

    def snap(weight, channel_weights):
        return snap_symmetric7(weight, 32, channel_weights).snapped_weight

    factors, info = choose_smoothing(up, down, moments, snap)
    errors = info["weighted_squared_error"]
    assert set(errors) == {"none", "alpha_0.5", "alpha_1"}
    assert info["chosen"] != "none" and errors[info["chosen"]] < errors["none"]
    assert errors[info["chosen"]] == min(errors.values())
    assert not bool(torch.all(factors == 1.0))
    flat_up, flat_down = torch.ones_like(up) * 0.01, torch.ones_like(down) * 0.01  # nothing to even out
    flat, flat_info = choose_smoothing(flat_up, flat_down, torch.ones(down.shape[1]), snap)
    assert flat_info["chosen"] == "none" and bool(torch.all(flat == 1.0))
