"""Task E: CPU feasibility of downstream CPDI on the H3-Affine hybrid (fixed affine W3 gate/up, live symmetric W4
attention/down). Launches nothing, downloads nothing.

    python scripts/edgethink/cpdi_feasibility.py parity --out logs/cpdi_feasibility/parity.json \
        [--affine-params artifacts/conv_w4_23/wave_c/calibration/affine_params_conv_w4_h3_affine.safetensors]
    python scripts/edgethink/cpdi_feasibility.py costs --config configs/edgethink/cpdi_feasibility.json \
        --out logs/cpdi_feasibility/costs.json

``parity`` answers, on seeded synthetic tensors and the repo's own quantizers (``quantization.ste.snap_weight``,
``quantization.affine_ste``, ``quantization.hybrid_affine.snap_hybrid_masters``, ``qep_21q``'s centered and dither
builders; none is reimplemented here):

* Protocol A: do Original, Centered and CPDI masters on the fixed W3 grid, with byte-identical W4 masters, snap to
  one hybrid decoder digest at step 0?
* Protocol B: does a master rebuilt from packed codes and scales alone reproduce the packed W4 grid when the live
  symmetric absmax scale is recomputed from it? Exhaustively over bf16 scale mantissas, and with the anchor repair
  that makes it exact.
* Why step-0 parity is not dynamics parity: W3 bin crossings and W4 scale-group / code changes after one identical
  update, arm by arm.

``costs`` itemizes the spec's compute and checks its totals.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import torch  # noqa: E402
from torch import Tensor  # noqa: E402

import qep_21q as qep  # noqa: E402
from quantization.affine_ste import (  # noqa: E402
    AFFINE_GROUP_SIZE,
    affine_quantize_to_codes,
    load_affine_params,
    snap_affine_weight,
)
from quantization.fixed_clip import bf16_bytes_sha256  # noqa: E402
from quantization.hybrid_affine import snap_hybrid_masters  # noqa: E402
from quantization.mixed_precision import file_sha256, named_digest_sha256  # noqa: E402
from quantization.ste import (  # noqa: E402
    SCALE_CLAMP_MIN,
    compute_dynamic_grid_telemetry,
    compute_group_scales,
    dequantize,
    quantization_levels,
    snap_weight,
)

W4_BITS = 4
W4_GROUP_SIZE = 64
PARITY_SEED = 20261207
DITHER_BASE_SEED = qep.BASE_DITHER_SEED
AFFINE_PARAMS_SHA256 = "3049efa31c09ab22df4f730dbdecd90fe020cbcb9cd14d419d2aab4e4f7784bc"
REPAIR_MAX_ULPS = 4
# bf16 exponent fields swept: scales 2^-26 .. 2^-1, above the 1e-8 clamp and covering every realistic group scale.
SWEEP_EXPONENT_FIELDS = tuple(range(101, 127))
# Per-step mobility record fields; the spec's logging section must name exactly these.
W3_MOBILITY_FIELDS = (
    "w3_codes", "w3_code_flips_vs_step0", "w3_code_flip_rate_vs_step0", "w3_flips_two_or_more_bins",
    "w3_layers_with_flips", "w3_master_residual_abs_mean_bins", "w3_master_beyond_half_bin",
    "w3_snapped_sha256",
)  # fmt: skip
W4_MOBILITY_FIELDS = (
    "w4_groups", "w4_scale_groups_changed_vs_step0", "w4_scale_groups_changed_vs_prev", "w4_scale_up_vs_step0",
    "w4_scale_down_vs_step0", "w4_code_flips_vs_step0", "w4_code_flips_in_unchanged_scale_groups",
    "w4_code_flips_in_changed_scale_groups", "w4_groups_with_tied_absmax", "w4_rel_dequant_frobenius_change_vs_prev",
    "w4_snapped_sha256",
)  # fmt: skip


# ---------------------------------------------------------------------------
# W4: live symmetric absmax re-quantization of dequantized weights
# ---------------------------------------------------------------------------


def bf16_from_fields(exponent_fields: Sequence[int]) -> Tensor:
    """Every positive normal bf16 value whose exponent field is in ``exponent_fields``, mantissa-minor order."""
    bits = [(int(e) << 7) | m for e in exponent_fields for m in range(128)]
    return torch.tensor(bits, dtype=torch.int16).view(torch.bfloat16)


def w4_requantize_parity(codes: Tensor, scales: Tensor, group_size: int = W4_GROUP_SIZE) -> dict[str, Any]:
    """Re-run the live W4 quantizer on ``dequantize(codes, scales)`` (the packed-only naive master) and count, per
    group, where its scales, codes and snapped weight differ from the packed ones; also whether a second pass moves."""
    w_hat = dequantize(codes, scales, group_size)
    again = snap_weight(w_hat, W4_BITS, group_size, SCALE_CLAMP_MIN)
    groups = scales.numel()
    scale_bad = again.scales != scales
    code_bad = (again.codes != codes).unflatten(1, (-1, group_size)).any(-1)
    snap_bad = (again.snapped_weight.view(torch.int16) != w_hat.view(torch.int16)).unflatten(1, (-1, group_size))
    delta = again.scales.view(torch.int16).to(torch.int32) - scales.view(torch.int16).to(torch.int32)
    twice = snap_weight(again.snapped_weight, W4_BITS, group_size, SCALE_CLAMP_MIN)
    _, q_max = quantization_levels(W4_BITS)
    max_code = codes.to(torch.int16).abs().unflatten(1, (-1, group_size)).amax(-1)
    return {
        "groups": groups,
        "groups_scale_changed": int(scale_bad.sum()),
        "fraction_scale_changed": float(scale_bad.float().mean()),
        "groups_codes_changed": int(code_bad.sum()),
        "groups_snapped_changed": int(snap_bad.any(-1).sum()),
        "scale_delta_ulps": {str(int(k)): int(v) for k, v in zip(*delta[scale_bad].unique(return_counts=True))},
        "second_pass_groups_scale_changed": int((twice.scales != again.scales).sum()),
        "groups_max_abs_code_is_qmax": int((max_code == q_max).sum()),
        "exact": bool(not scale_bad.any() and not code_bad.any() and not snap_bad.any()),
    }


def bf16_scale_sweep(exponent_fields: Sequence[int] = SWEEP_EXPONENT_FIELDS) -> dict[str, Any]:
    """Exhaustive over bf16 scale values: one group per scale holding codes ``+7`` and ``-7..6``, run through
    :func:`w4_requantize_parity`. The outcome depends on the scale's mantissa only (no clamp, no subnormal here)."""
    scales = bf16_from_fields(exponent_fields)
    codes = torch.zeros(scales.numel(), W4_GROUP_SIZE, dtype=torch.int8)
    codes[:, 0] = 7
    codes[:, 1:15] = torch.arange(-7, 7, dtype=torch.int8)
    report = w4_requantize_parity(codes, scales.unsqueeze(1))
    again = snap_weight(dequantize(codes, scales.unsqueeze(1), W4_GROUP_SIZE), W4_BITS, W4_GROUP_SIZE)
    bad = (again.scales.squeeze(1) != scales)
    mantissas = scales.view(torch.int16).to(torch.int32) & 0x7F
    failing = sorted({int(m) for m in mantissas[bad].tolist()})
    per_mantissa_consistent = all(
        bool(bad[mantissas == m].all()) or not bool(bad[mantissas == m].any()) for m in range(128)
    )
    return {
        **report,
        "exponent_fields": [min(exponent_fields), max(exponent_fields)],
        "failing_mantissas": failing,
        "failing_mantissa_fraction": len(failing) / 128,
        "outcome_depends_on_mantissa_only": per_mantissa_consistent,
    }


def emittable_w4_scale_bits() -> Tensor:
    """Sorted int16 bit patterns of every BF16 scale ``compute_group_scales`` can return for a finite bf16 group
    (its absmax is one of the 32,639 finite positive bf16 values or zero): the only scales a live W4 master can have."""
    absmax = torch.arange(1, 0x7F80, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    weight = torch.zeros(absmax.numel() + 1, W4_GROUP_SIZE, dtype=torch.bfloat16)
    weight[1:, 0] = absmax
    scales = compute_group_scales(weight, W4_BITS, W4_GROUP_SIZE, SCALE_CLAMP_MIN)
    return torch.unique(scales.view(torch.int16).flatten())


def w4_scales_emittable(scales: Tensor) -> Tensor:
    """Per group, whether some bf16 master group has this live W4 scale. Where it is ``False`` no reconstruction of
    any kind gives exact step-0 parity under live absmax recomputation."""
    table = emittable_w4_scale_bits()
    bits = scales.view(torch.int16).flatten()
    position = torch.searchsorted(table, bits).clamp_max(table.numel() - 1)
    return (table[position] == bits).view(scales.shape)


def w4_reachable_absmax_sweep() -> dict[str, Any]:
    """Exhaustive over every finite positive bf16 group absmax ``a`` (subnormals and the 1e-8 clamp included): snap a
    group whose only non-zero element is ``a`` with the live W4 quantizer, then re-snap its dequantized weight.

    A group's live scale depends on its absmax alone, and the other elements' codes ``c`` (``|c| <= 7``) re-round to
    themselves under an unchanged scale because ``|bf16(c s) / s - c| <= 7 * 2**-9 < 0.5``; so this sweep decides
    step-0 parity of the naive packed-only W4 master for every group the quantizer can have packed."""
    bits = torch.arange(1, 0x7F80, dtype=torch.int32).to(torch.int16)
    absmax = bits.view(torch.bfloat16)
    weight = torch.zeros(absmax.numel(), W4_GROUP_SIZE, dtype=torch.bfloat16)
    weight[:, 0] = absmax
    weight[:, 1] = -absmax
    packed = snap_weight(weight, W4_BITS, W4_GROUP_SIZE, SCALE_CLAMP_MIN)
    overflow = ~torch.isfinite(packed.snapped_weight.to(torch.float32)).all(1)
    finite = ~overflow
    report = w4_requantize_parity(packed.codes[finite], packed.scales[finite])
    mantissas = {int(m) for m in (packed.scales.view(torch.int16).to(torch.int32) & 0x7F).flatten().tolist()}
    arbitrary_failing = set(bf16_scale_sweep()["failing_mantissas"])
    clamp = torch.tensor(SCALE_CLAMP_MIN).to(torch.bfloat16)
    clamped = packed.scales.squeeze(1) == clamp
    arbitrary = bf16_from_fields(SWEEP_EXPONENT_FIELDS)
    emittable = w4_scales_emittable(arbitrary)
    failing = torch.tensor([m in arbitrary_failing for m in (arbitrary.view(torch.int16).to(torch.int32) & 0x7F).tolist()])
    return {
        **report,
        "distinct_scales_emittable": int(emittable_w4_scale_bits().numel()),
        "swept_scales_that_fail_re_absmax_and_are_emittable": int((failing & emittable).sum()),
        "swept_scales_that_fail_re_absmax": int(failing.sum()),
        "absmax_values": absmax.numel(),
        "excluded_bf16_overflow_absmax": [float(v) for v in absmax[overflow].tolist()],
        "groups_on_the_clamp": int(clamped.sum()),
        "distinct_scale_mantissas_reachable": len(mantissas),
        "reachable_mantissas_in_the_arbitrary_scale_failures": sorted(mantissas & arbitrary_failing),
        "clamp_scale_mantissa": int(clamp.view(torch.int16).item()) & 0x7F,
    }


def reconstruct_w4_packed_only(
    codes: Tensor, scales: Tensor, group_size: int = W4_GROUP_SIZE, max_ulps: int = REPAIR_MAX_ULPS
) -> tuple[Tensor, dict[str, Any]]:
    """A BF16 master built from packed ``(codes, scales)`` alone whose live W4 snap is exactly those codes, scales and
    snapped weight. It is ``dequantize(codes, scales)`` except, in groups where re-absmax moves the scale, the
    elements at ``|code| == q_max`` (the absmax anchors) are set to the nearest bf16 magnitude, within ``max_ulps``
    of ``|7 s|``, whose live scale is ``s``: they stay in their bin. Raises ``RuntimeError`` when no candidate works,
    which is always the case for a scale :func:`w4_scales_emittable` rejects; for every scale it accepts the naive
    dequantization is already exact and nothing is repaired (``w4_reachable_absmax_sweep``): a guard, not a fix.
    """
    _, q_max = quantization_levels(W4_BITS)
    w_hat = dequantize(codes, scales, group_size)
    snap = snap_weight(w_hat, W4_BITS, group_size, SCALE_CLAMP_MIN)
    bad_rows, bad_groups = torch.nonzero(snap.scales != scales, as_tuple=True)
    weight = w_hat.clone()
    if bad_rows.numel():
        anchor_bits = weight.unflatten(1, (-1, group_size))[bad_rows, bad_groups].abs().amax(-1).view(torch.int16)
        target = scales[bad_rows, bad_groups]
        chosen = torch.zeros_like(anchor_bits)
        found = torch.zeros(bad_rows.numel(), dtype=torch.bool)
        for step in sorted(range(-max_ulps, max_ulps + 1), key=abs):
            candidate = (anchor_bits.to(torch.int32) + step).to(torch.int16)
            values = candidate.view(torch.bfloat16).to(torch.float32)
            # The live scale of a group whose absmax is ``values``; the anchor's code must stay q_max.
            live = (values / q_max).clamp_min(SCALE_CLAMP_MIN).to(torch.bfloat16)
            keeps = torch.round(values / target.to(torch.float32)) == q_max
            ok = (live == target) & keeps & ~found
            chosen = torch.where(ok, candidate, chosen)
            found |= ok
        if not bool(found.all()):
            raise RuntimeError(f"{int((~found).sum())} groups have no anchor within {max_ulps} ulps of 7*scale")
        grouped = weight.unflatten(1, (-1, group_size))
        sub = grouped[bad_rows, bad_groups]
        anchors = codes.unflatten(1, (-1, group_size))[bad_rows, bad_groups].to(torch.int16).abs() == q_max
        magnitude = chosen.view(torch.bfloat16).unsqueeze(1).expand_as(sub)
        sub = torch.where(anchors, torch.where(sub < 0, -magnitude, magnitude), sub)
        grouped[bad_rows, bad_groups] = sub
        weight = grouped.flatten(1)
    check = snap_weight(weight, W4_BITS, group_size, SCALE_CLAMP_MIN)
    exact = (
        torch.equal(check.codes, codes)
        and torch.equal(check.scales, scales)
        and torch.equal(check.snapped_weight.view(torch.int16), w_hat.view(torch.int16))
    )
    if not exact:
        raise RuntimeError("the repaired packed-only master does not re-snap to the packed W4 grid")
    moved = weight.view(torch.int16) != w_hat.view(torch.int16)
    return weight, {
        "groups": scales.numel(),
        "groups_repaired": int(bad_rows.numel()),
        "elements_moved_off_center": int(moved.sum()),
        "max_offset_bins": float(
            ((weight.float() - w_hat.float()).abs() / scales.float().repeat_interleave(group_size, 1)).max()
        ),
        "exact": True,
    }


def w4_scale_preserving_dither(
    weight: Tensor, codes: Tensor, scales: Tensor, *, seed: int, group_size: int = W4_GROUP_SIZE, max_steps: int = 8
) -> tuple[Tensor, dict[str, Any]]:
    """Optional W4 CPDI on a packed-only master ``weight`` (from :func:`reconstruct_w4_packed_only`): every element
    but the first absmax anchor of each group moves by ``u * s``, ``u ~ U(-0.5, 0.5)`` from a local CPU generator,
    capped one bf16 ulp below the anchor so the live absmax scale cannot move and the anchor is the group's only
    absmax element (the centered master ties every ``|code| == 7`` element); elements whose bf16 rounding crossed a
    bin edge step back toward their center (``torch.nextafter``). Raises unless codes, scales and snapped weight are
    exactly the packed ones."""
    _, q_max = quantization_levels(W4_BITS)
    w_hat = dequantize(codes, scales, group_size)
    s_exp = scales.to(torch.float32).repeat_interleave(group_size, 1)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    u = torch.rand(weight.shape, generator=gen, dtype=torch.float32) - 0.5
    grouped_codes = codes.to(torch.int16).abs().unflatten(1, (-1, group_size))
    first_anchor = torch.zeros_like(grouped_codes, dtype=torch.bool)
    first_anchor.scatter_(-1, (grouped_codes == q_max).to(torch.int8).argmax(-1, keepdim=True), True)
    first_anchor &= grouped_codes == q_max
    first_anchor = first_anchor.flatten(1)
    anchor = weight.abs().unflatten(1, (-1, group_size)).amax(-1).repeat_interleave(group_size, 1)
    cap = torch.nextafter(anchor, torch.zeros_like(anchor))  # strictly below the anchor: no tie for the absmax
    moved = (w_hat.to(torch.float32) + u * s_exp).to(torch.bfloat16)
    moved = torch.where(moved.abs() > cap, torch.where(moved < 0, -cap, cap), moved)
    candidate = torch.where(first_anchor, weight, moved)
    initial = 0
    for step in range(max_steps + 1):
        again = snap_weight(candidate, W4_BITS, group_size, SCALE_CLAMP_MIN)
        wrong = again.codes != codes
        if step == 0:
            initial = int(wrong.sum())
        if not wrong.any():
            break
        candidate = torch.where(wrong, torch.nextafter(candidate, w_hat), candidate)
    check = snap_weight(candidate, W4_BITS, group_size, SCALE_CLAMP_MIN)
    if not (
        torch.equal(check.codes, codes)
        and torch.equal(check.scales, scales)
        and torch.equal(check.snapped_weight.view(torch.int16), w_hat.view(torch.int16))
    ):
        raise RuntimeError("W4 dither did not preserve the packed codes and scales")
    residual = (candidate.to(torch.float32) - w_hat.to(torch.float32)) / s_exp
    return candidate, {
        "elements": candidate.numel(),
        "initial_bin_crossings_repaired": initial,
        "residual_abs_mean_bins": float(residual.abs().mean()),
        "residual_abs_max_bins": float(residual.abs().max()),
        "exact": True,
    }


# ---------------------------------------------------------------------------
# W3: fixed affine grid, the three arms of Prompt 23
# ---------------------------------------------------------------------------


def w3_residual_bins(weight: Tensor, scales: Tensor, zero_points: Tensor, group_size: int = AFFINE_GROUP_SIZE) -> Tensor:
    """Within-bin position of each element in bins: ``w / s - (code - z)``; in ``[-0.5, 0.5]`` inside the grid, beyond
    it only where the outermost codes clip."""
    codes = affine_quantize_to_codes(weight, scales, zero_points, group_size)
    s = scales.to(torch.float32).repeat_interleave(group_size, 1)
    z = zero_points.to(torch.float32).repeat_interleave(group_size, 1)
    return weight.to(torch.float32) / s - (codes.to(torch.float32) - z)


def w3_arm_masters(
    master: Tensor, scales: Tensor, zero_points: Tensor, *, seed: int, group_size: int = AFFINE_GROUP_SIZE
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """``orig`` / ``centered`` / ``cpdi`` masters of one fixed-affine layer, by ``qep_21q``'s builders, and their
    step-0 audit: identical codes and snapped weight, and how far each master sits from its bin center."""
    codes_0 = affine_quantize_to_codes(master, scales, zero_points, group_size)
    centered = qep.build_centered_weight(codes_0, scales, zero_points, group_size)
    cpdi, dither = qep.code_preserving_uniform_dither(
        centered, codes_0, scales, zero_points, seed=seed, group_size=group_size, work_device="cpu"
    )
    arms = {"orig": master, "centered": centered, "cpdi": cpdi}
    reference = snap_affine_weight(master, scales, zero_points, group_size)
    audit: dict[str, Any] = {}
    for name, weight in arms.items():
        snap = snap_affine_weight(weight, scales, zero_points, group_size)
        residual = w3_residual_bins(weight, scales, zero_points, group_size)
        audit[name] = {
            "codes_equal_orig": bool(torch.equal(snap.codes, reference.codes)),
            "snapped_equal_orig": bool(torch.equal(snap.snapped_weight, reference.snapped_weight)),
            "residual_abs_mean_bins": float(residual.abs().mean()),
            "beyond_half_bin": int((residual.abs() > 0.5).sum()),
            "zero_residual": int((residual == 0).sum()),
        }
    audit["cpdi_initial_bf16_bin_crossings"] = int(dither["initial_bf16_mismatches"])
    audit["elements"] = int(master.numel())
    return arms, audit


# ---------------------------------------------------------------------------
# Mobility records (the per-step fields of the spec)
# ---------------------------------------------------------------------------


def w3_mobility(
    masters: Mapping[str, Tensor],
    scales: Mapping[str, Tensor],
    zero_points: Mapping[str, Tensor],
    codes_0: Mapping[str, Tensor],
) -> dict[str, Any]:
    """The W3 fields of one mobility record over the fixed-affine layers: bin crossings against step 0 (the fixed
    grid never moves, so every code change is a crossing) and where the masters sit in their bins."""
    total = flips = multi = touched = beyond = 0
    abs_sum = 0.0
    digests: dict[str, bytes] = {}
    for key in sorted(masters):
        snap = snap_affine_weight(masters[key], scales[key], zero_points[key])
        distance = (snap.codes.to(torch.int16) - codes_0[key].to(torch.int16)).abs()
        residual = w3_residual_bins(masters[key], scales[key], zero_points[key])
        total += snap.codes.numel()
        flips += int((distance > 0).sum())
        multi += int((distance > 1).sum())
        touched += int(bool((distance > 0).any()))
        beyond += int((residual.abs() > 0.5).sum())
        abs_sum += float(residual.abs().sum(dtype=torch.float64))
        digests[key] = bf16_bytes_sha256(snap.snapped_weight)
    record = {
        "w3_codes": total, "w3_code_flips_vs_step0": flips, "w3_code_flip_rate_vs_step0": flips / max(1, total),
        "w3_flips_two_or_more_bins": multi, "w3_layers_with_flips": touched,
        "w3_master_residual_abs_mean_bins": abs_sum / max(1, total), "w3_master_beyond_half_bin": beyond,
        "w3_snapped_sha256": named_digest_sha256(digests),
    }  # fmt: skip
    assert tuple(record) == W3_MOBILITY_FIELDS
    return record


def w4_mobility(
    masters: Mapping[str, Tensor],
    step0: Mapping[str, Any],
    previous: Mapping[str, Any],
    group_size: int = W4_GROUP_SIZE,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The W4 fields of one mobility record over the live-grid layers, separating code flips inside groups whose
    live scale held (bin crossings) from those in groups whose scale moved (re-gridding). ``step0`` and
    ``previous`` map each key to its ``SnappedWeight``; returns the record and this step's snapshots."""
    current = {key: snap_weight(masters[key], W4_BITS, group_size, SCALE_CLAMP_MIN) for key in sorted(masters)}
    groups = changed0 = changed_prev = up = down = flips = flips_same = flips_moved = tied = 0
    frob_num = frob_den = 0.0
    digests: dict[str, bytes] = {}
    for key, snap in current.items():
        base, prev = step0[key], previous[key]
        moved = snap.scales != base.scales
        groups += snap.scales.numel()
        changed0 += int(moved.sum())
        changed_prev += int((snap.scales != prev.scales).sum())
        up += int((snap.scales.float() > base.scales.float()).sum())
        down += int((snap.scales.float() < base.scales.float()).sum())
        flipped = (snap.codes != base.codes).unflatten(1, (-1, group_size))
        flips += int(flipped.sum())
        flips_same += int((flipped & ~moved.unsqueeze(-1)).sum())
        flips_moved += int((flipped & moved.unsqueeze(-1)).sum())
        magnitude = masters[key].abs().unflatten(1, (-1, group_size))
        tied += int(((magnitude == magnitude.amax(-1, keepdim=True)).sum(-1) > 1).sum())
        telemetry = compute_dynamic_grid_telemetry(prev, snap, W4_BITS, group_size)
        prev_norm = float(torch.linalg.norm(prev.snapped_weight.to(torch.float32)))
        frob_num += (telemetry["rel_dequant_frobenius_change"] * prev_norm) ** 2
        frob_den += prev_norm**2
        digests[key] = bf16_bytes_sha256(snap.snapped_weight)
    record = {
        "w4_groups": groups, "w4_scale_groups_changed_vs_step0": changed0, "w4_scale_groups_changed_vs_prev": changed_prev,
        "w4_scale_up_vs_step0": up, "w4_scale_down_vs_step0": down, "w4_code_flips_vs_step0": flips,
        "w4_code_flips_in_unchanged_scale_groups": flips_same, "w4_code_flips_in_changed_scale_groups": flips_moved,
        "w4_groups_with_tied_absmax": tied,
        "w4_rel_dequant_frobenius_change_vs_prev": (frob_num**0.5) / frob_den**0.5 if frob_den else 0.0,
        "w4_snapped_sha256": named_digest_sha256(digests),
    }  # fmt: skip
    assert tuple(record) == W4_MOBILITY_FIELDS
    return record, current


# ---------------------------------------------------------------------------
# The synthetic model and the parity run
# ---------------------------------------------------------------------------


def synthetic_w4_master(shape: tuple[int, int], *, heavy_tail: bool, generator: torch.Generator) -> Tensor:
    """A seeded BF16 stand-in for an attention/down master: Gaussian, or Student-t (df 4) for outlier groups."""
    if heavy_tail:
        normal = torch.randn(shape, generator=generator)
        chi = torch.randn((4, *shape), generator=generator).square().sum(0)
        values = normal / (chi / 4).sqrt()
    else:
        values = torch.randn(shape, generator=generator)
    return (0.02 * values).to(torch.bfloat16)


def synthetic_w3_layer(
    rows: int, groups: int, *, generator: torch.Generator, real: Optional[tuple[Tensor, Tensor]] = None
) -> tuple[Tensor, Tensor, Tensor]:
    """``(master, scales, zero points)`` of a gate/up stand-in on a fixed affine W3 g=32 grid. With ``real`` the
    scales and zero points are a slice of the published calibration; the master is drawn around each group's grid
    center with spread 1.6 bins, so some elements clip at the outermost codes as real ones do."""
    if real is None:
        scales = (0.004 * (1 + torch.rand(rows, groups, generator=generator))).to(torch.bfloat16)
        zero_points = torch.randint(2, 6, (rows, groups), generator=generator, dtype=torch.int8)
    else:
        scales, zero_points = real[0][:rows, :groups].contiguous(), real[1][:rows, :groups].contiguous()
    s = scales.to(torch.float32).repeat_interleave(AFFINE_GROUP_SIZE, 1)
    center = (3.5 - zero_points.to(torch.float32)).repeat_interleave(AFFINE_GROUP_SIZE, 1)
    noise = torch.randn((rows, groups * AFFINE_GROUP_SIZE), generator=generator)
    return (s * (center + 1.6 * noise)).to(torch.bfloat16), scales, zero_points


def build_synthetic_model(
    seed: int = PARITY_SEED, real_affine: Optional[tuple[Tensor, Tensor]] = None
) -> dict[str, Any]:
    """Two W4 layers (one Gaussian, one heavy-tailed) and two W3 layers, keyed like decoder linears."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    w4 = {
        "model.language_model.layers.0.self_attn.q_proj.weight": synthetic_w4_master((256, 1024), heavy_tail=False, generator=gen),
        "model.language_model.layers.0.mlp.down_proj.weight": synthetic_w4_master((256, 1024), heavy_tail=True, generator=gen),
    }  # fmt: skip
    w3: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
    for kind in ("gate_proj", "up_proj"):
        w3[f"model.language_model.layers.0.mlp.{kind}"] = synthetic_w3_layer(128, 32, generator=gen, real=real_affine)
    return {"w4": w4, "w3": w3}


def load_real_affine_slice(path: Path, expected_sha256: str = AFFINE_PARAMS_SHA256) -> tuple[Tensor, Tensor, str]:
    """The first gate/up layer's published affine scales and zero points, after a SHA-256 check of the file."""
    found = file_sha256(path)
    if found != expected_sha256:
        raise ValueError(f"{path} is {found}, not the published affine parameters {expected_sha256}")
    scales, zero_points, _ = load_affine_params(path)
    key = sorted(scales)[0]
    return scales[key], zero_points[key], key


def protocol_a_step0(model: Mapping[str, Any], seed: int = DITHER_BASE_SEED) -> dict[str, Any]:
    """Protocol A at step 0: W4 masters byte-identical across arms, W3 masters orig / centered / cpdi; each arm's
    hybrid snap digest (``snap_hybrid_masters``) must be the same."""
    scales = {path: grid[1] for path, grid in model["w3"].items()}
    zero_points = {path: grid[2] for path, grid in model["w3"].items()}
    per_arm: dict[str, dict[str, Tensor]] = {arm: dict(model["w4"]) for arm in ("orig", "centered", "cpdi")}
    audits = {}
    for index, path in enumerate(sorted(model["w3"])):
        master, s, z = model["w3"][path]
        arms, audit = w3_arm_masters(master, s, z, seed=seed + index)
        audits[path] = audit
        for arm, weight in arms.items():
            per_arm[arm][f"{path}.weight"] = weight
    digests = {
        arm: snap_hybrid_masters(masters, scales, zero_points, bits=W4_BITS, group_size=W4_GROUP_SIZE, device="cpu")[0]
        for arm, masters in per_arm.items()
    }
    w4_identical = all(
        torch.equal(per_arm[arm][key].view(torch.int16), model["w4"][key].view(torch.int16))
        for arm in per_arm for key in model["w4"]
    )  # fmt: skip
    return {
        "hybrid_snap_sha256": digests,
        "one_digest": len(set(digests.values())) == 1,
        "w4_masters_identical_across_arms": w4_identical,
        "w3": audits,
        "masters": per_arm,
    }


def protocol_b_step0(model: Mapping[str, Any], seed: int = DITHER_BASE_SEED) -> dict[str, Any]:
    """Protocol B at step 0: pack the synthetic hybrid (W4 codes and scales by ``snap_weight``, W3 codes on the
    fixed grid), rebuild masters from that alone, and compare their hybrid digest with the original's: naive
    dequantization, then the anchor repair, then the optional scale-preserving W4 dither."""
    scales = {path: grid[1] for path, grid in model["w3"].items()}
    zero_points = {path: grid[2] for path, grid in model["w3"].items()}
    original = {**model["w4"], **{f"{p}.weight": g[0] for p, g in model["w3"].items()}}
    reference = snap_hybrid_masters(original, scales, zero_points, bits=W4_BITS, group_size=W4_GROUP_SIZE, device="cpu")[0]
    packed_w4 = {key: snap_weight(weight, W4_BITS, W4_GROUP_SIZE) for key, weight in model["w4"].items()}
    w3_centered = {}
    for path, (master, s, z) in model["w3"].items():
        codes = affine_quantize_to_codes(master, s, z)
        w3_centered[f"{path}.weight"] = qep.build_centered_weight(codes, s, z)
    emittable = {key: int(w4_scales_emittable(p.scales).sum()) for key, p in packed_w4.items()}
    naive = {key: dequantize(p.codes, p.scales, W4_GROUP_SIZE) for key, p in packed_w4.items()}
    naive_parity = {key: w4_requantize_parity(p.codes, p.scales) for key, p in packed_w4.items()}
    repaired, repair_audit = {}, {}
    for key, p in packed_w4.items():
        repaired[key], repair_audit[key] = reconstruct_w4_packed_only(p.codes, p.scales)
    dithered, dither_audit = {}, {}
    for index, (key, p) in enumerate(sorted(packed_w4.items())):
        dithered[key], dither_audit[key] = w4_scale_preserving_dither(repaired[key], p.codes, p.scales, seed=seed + 1000 + index)

    def digest(w4: Mapping[str, Tensor]) -> str:
        masters = {**w4, **w3_centered}
        return snap_hybrid_masters(masters, scales, zero_points, bits=W4_BITS, group_size=W4_GROUP_SIZE, device="cpu")[0]

    digests = {"naive_dequantized": digest(naive), "anchor_repaired": digest(repaired), "repaired_w4_dither": digest(dithered)}
    return {
        "reference_hybrid_snap_sha256": reference,
        "hybrid_snap_sha256": digests,
        "naive_equals_reference": digests["naive_dequantized"] == reference,
        "repaired_equals_reference": digests["anchor_repaired"] == reference,
        "w4_dither_equals_reference": digests["repaired_w4_dither"] == reference,
        "w4_groups_with_an_emittable_scale": emittable,
        "w4_naive_requantize": naive_parity,
        "w4_anchor_repair": repair_audit,
        "w4_scale_preserving_dither": dither_audit,
        # The packed-only master is the snapped weight byte for byte: zero residual against the bf16 grid point
        # (``w3_residual_bins`` measures against the exact real center, off by the product's bf16 rounding).
        "w3_centered_master_equals_snapped": all(
            torch.equal(w3_centered[f"{p}.weight"].view(torch.int16),
                        snap_affine_weight(g[0], g[1], g[2]).snapped_weight.view(torch.int16))
            for p, g in model["w3"].items()
        ),  # fmt: skip
        "w4_naive_master_equals_snapped": all(
            torch.equal(naive[key].view(torch.int16), packed_w4[key].snapped_weight.view(torch.int16)) for key in naive
        ),
        "masters": {"repaired": repaired, "dithered": dithered, "w3_centered": w3_centered},
    }


def one_update_mobility(
    model: Mapping[str, Any], a_step0: Mapping[str, Any], b_step0: Mapping[str, Any], *, step_bins: float, seed: int
) -> dict[str, Any]:
    """Apply one identical update (``step_bins`` times each element's own bin width times a seeded normal) to every
    arm's masters and log the W3 and W4 mobility records: what step-0 parity does not fix."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    keys_w4 = sorted(model["w4"])
    step0_w4 = {key: snap_weight(model["w4"][key], W4_BITS, W4_GROUP_SIZE) for key in keys_w4}
    updates = {}
    for key in keys_w4:
        width = step0_w4[key].scales.to(torch.float32).repeat_interleave(W4_GROUP_SIZE, 1)
        updates[key] = step_bins * width * torch.randn(model["w4"][key].shape, generator=gen)
    w3_keys = sorted(model["w3"])
    scales = {f"{p}.weight": model["w3"][p][1] for p in w3_keys}
    zero_points = {f"{p}.weight": model["w3"][p][2] for p in w3_keys}
    codes_0 = {f"{p}.weight": affine_quantize_to_codes(*model["w3"][p]) for p in w3_keys}
    for key in scales:
        width = scales[key].to(torch.float32).repeat_interleave(AFFINE_GROUP_SIZE, 1)
        updates[key] = step_bins * width * torch.randn(codes_0[key].shape, generator=gen)

    def stepped(masters: Mapping[str, Tensor]) -> dict[str, Tensor]:
        return {key: (masters[key].to(torch.float32) + updates[key]).to(torch.bfloat16) for key in updates}

    arms = {
        "A_orig": a_step0["masters"]["orig"],
        "A_centered": a_step0["masters"]["centered"],
        "A_cpdi": a_step0["masters"]["cpdi"],
        "B_centered_repaired": {**b_step0["masters"]["repaired"], **b_step0["masters"]["w3_centered"]},
        "B_cpdi_w3": {**b_step0["masters"]["repaired"], **{k: a_step0["masters"]["cpdi"][k] for k in scales}},
        "B_cpdi_w3w4": {**b_step0["masters"]["dithered"], **{k: a_step0["masters"]["cpdi"][k] for k in scales}},
    }
    out: dict[str, Any] = {}
    for arm, masters in arms.items():
        after = stepped(masters)
        w3 = w3_mobility({k: after[k] for k in scales}, scales, zero_points, codes_0)
        w3_before = w3_mobility({k: masters[k] for k in scales}, scales, zero_points, codes_0)
        w4, _ = w4_mobility({k: after[k] for k in keys_w4}, step0_w4, step0_w4)
        w4_before, _ = w4_mobility({k: masters[k] for k in keys_w4}, step0_w4, step0_w4)
        out[arm] = {"step0": {**w3_before, **w4_before}, "step1": {**w3, **w4}}
    return out


def _strip_tensors(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _strip_tensors(v) for k, v in value.items() if k != "masters"}
    if isinstance(value, (list, tuple)):
        return [_strip_tensors(v) for v in value]
    if hasattr(value, "tolist") and not isinstance(value, (int, float, str, bool)):
        return value.tolist()
    return value


def run_parity(seed: int = PARITY_SEED, affine_params: Optional[Path] = None) -> dict[str, Any]:
    """The whole parity analysis; the report is JSON-ready."""
    real = None
    source = "synthetic scales and zero points"
    if affine_params is not None:
        s, z, key = load_real_affine_slice(affine_params)
        real = (s, z)
        source = f"published affine parameters {AFFINE_PARAMS_SHA256[:8]}..., layer {key}, rows 0:128, groups 0:32"
    model = build_synthetic_model(seed, real)
    a = protocol_a_step0(model)
    b = protocol_b_step0(model)
    mobility = {
        f"step_{bins}_bins": one_update_mobility(model, a, b, step_bins=bins, seed=seed + 7) for bins in (0.02, 0.2)
    }
    sweep = bf16_scale_sweep()
    reachable = w4_reachable_absmax_sweep()
    return _strip_tensors({
        "seed": seed,
        "w3_grid_source": source,
        "quantizers": {
            "w4": "quantization.ste.snap_weight (bits 4, g 64, codes [-7, 7], RNE, BF16 scale = bf16(fp32(absmax)/7))",
            "w3": "quantization.affine_ste.snap_affine_weight (codes 0..7 = clamp(round(w/s)+z))",
            "hybrid_digest": "quantization.hybrid_affine.snap_hybrid_masters",
            "w3_centered_and_cpdi": "qep_21q.build_centered_weight / code_preserving_uniform_dither",
        },
        "w4_arbitrary_bf16_scale_sweep": sweep,
        "w4_every_bf16_absmax_sweep": reachable,
        "protocol_a_step0": a,
        "protocol_b_step0": b,
        "one_identical_update": mobility,
        "verdicts": {
            "protocol_a_step0_parity": bool(a["one_digest"] and a["w4_masters_identical_across_arms"]),
            "protocol_b_naive_step0_parity": bool(b["naive_equals_reference"]),
            "protocol_b_repaired_step0_parity": bool(b["repaired_equals_reference"]),
            "w4_naive_parity_for_every_scale_the_quantizer_can_emit": bool(reachable["exact"]),
            "w4_fraction_of_arbitrary_bf16_scale_mantissas_off_by_one_ulp": sweep["failing_mantissa_fraction"],
        },
    })


# ---------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------


def cost_table(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Itemized cost of each protocol from ``spec["costs"]``: base items, gated items, and the totals; raises
    ``ValueError`` when an item's ``count * unit_dollars`` or a stated total disagrees with the arithmetic."""
    out: dict[str, Any] = {}
    costs = spec["costs"]
    for protocol in ("protocol_a", "protocol_b"):
        block = costs[protocol]
        sums = {"base": 0.0, "gated": 0.0}
        for item in block["items"]:
            amount = round(item["count"] * item["unit_dollars"], 2)
            if abs(amount - item["dollars"]) > 0.011:
                raise ValueError(f"{protocol}/{item['name']}: {item['count']} x {item['unit_dollars']} is not {item['dollars']}")
            sums["gated" if item.get("gated") else "base"] += item["dollars"]
        totals = {"base_dollars": round(sums["base"], 2), "with_gated_dollars": round(sums["base"] + sums["gated"], 2)}
        for key, value in totals.items():
            if abs(block[key] - value) > 0.011:
                raise ValueError(f"{protocol}: stated {key} {block[key]} is not the sum {value}")
        out[protocol] = totals
    shared = costs["shared_items_dollars"]
    combined = {
        "base_dollars": round(out["protocol_a"]["base_dollars"] + out["protocol_b"]["base_dollars"] - shared["base"], 2),
        "with_gated_dollars": round(
            out["protocol_a"]["with_gated_dollars"] + out["protocol_b"]["with_gated_dollars"] - shared["with_gated"], 2
        ),
    }
    for key, value in combined.items():
        if abs(costs["combined"][key] - value) > 0.011:
            raise ValueError(f"combined: stated {key} {costs['combined'][key]} is not {value}")
    out["combined_a_and_b"] = combined
    return out


def check_logging_fields(spec: Mapping[str, Any]) -> None:
    """Raises ``ValueError`` unless the spec's W3 and W4 logging fields are exactly this module's records."""
    logging_spec = spec["mobility_logging"]
    if tuple(logging_spec["w3_fields"]) != W3_MOBILITY_FIELDS or tuple(logging_spec["w4_fields"]) != W4_MOBILITY_FIELDS:
        raise ValueError("the spec's mobility fields are not the ones w3_mobility / w4_mobility record")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    parity = commands.add_parser("parity", help="step-0 parity analysis on seeded synthetic tensors (CPU)")
    parity.add_argument("--out", type=Path, required=True)
    parity.add_argument("--seed", type=int, default=PARITY_SEED)
    parity.add_argument("--affine-params", type=Path, default=None, help="published W3 grid to slice (sha-checked)")
    costs = commands.add_parser("costs", help="itemize and check the spec's costs and logging fields")
    costs.add_argument("--config", type=Path, required=True)
    costs.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "parity":
        report = run_parity(args.seed, args.affine_params)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["verdicts"], indent=2))
        return 0
    spec = json.loads(args.config.read_text(encoding="utf-8"))
    check_logging_fields(spec)
    table = cost_table(spec)
    args.out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(table, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
