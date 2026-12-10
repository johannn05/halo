"""Alternative three-bit representations of a decoder linear: 8-level grids, refined scales and intra-MLP smoothing.

Diagnostic only: the locked quantizer reads nothing here. A weight is ``[out_features, in_features]`` with groups of
``group_size`` columns inside one row; ``channel_weights`` are the mean squared input ``h_i`` of each input channel.
Every snap is a simulated BF16 grid (codes times stored BF16 scales, with a zero point or an offset), not a packed
format.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, get_args

import torch
from torch import Tensor

from quantization.mixed_precision import (
    MSE_CHUNK_ROWS,
    MSE_CLIP_FACTORS,
    measure_snap_error,
    snap_weight_clipped,
    validate_channel_weights,
)
from quantization.ste import SCALE_BITS, SCALE_CLAMP_MIN, SCALE_DTYPE

SYMMETRIC_7 = (-3, 3)
SIGNED_8 = (-4, 3)
AFFINE_8 = (0, 7)
ZeroPoint = Literal["int3", "bf16"]
ZERO_POINTS = get_args(ZeroPoint)
ZERO_POINT_BITS = {"int3": 3, "bf16": 16}
REFINE_PASSES = 3
SMOOTHING_MAX_RATIO = 8.0
PHYSICAL_STORAGE = "not verified (simulated BF16 snap)"
SIMULATED_STORAGE_BPW = 16


@dataclass(frozen=True)
class GridSnap:
    """A weight on a three-bit grid: integer codes, per-group BF16 scales, an optional zero point and the product."""

    codes: Tensor  # int8 [out, in], each in [q_min, q_max]
    scales: Tensor  # bfloat16 [out, groups]
    offsets: Optional[Tensor]  # int8 zero points (int3) or bfloat16 offsets (bf16) [out, groups]; None if symmetric
    snapped_weight: Tensor  # bfloat16 [out, in]
    q_min: int
    q_max: int
    group_size: int
    zero_point: Optional[str] = None

    @property
    def levels(self) -> int:
        return self.q_max - self.q_min + 1


def _check_tiling(weight: Tensor, group_size: int) -> None:
    if weight.ndim != 2 or group_size <= 0 or weight.shape[1] % group_size:
        raise ValueError(f"a {tuple(weight.shape)} weight does not tile into groups of {group_size} along dim=1")


def _check_factors(factors: Sequence[float]) -> list[float]:
    ordered = sorted(set(float(factor) for factor in factors), reverse=True)
    if not ordered or ordered[0] != 1.0 or ordered[-1] <= 0.0:
        raise ValueError(f"clipping factors must lie in (0, 1] and contain 1, got {tuple(factors)}")
    return ordered


def _group_objective(channel_weights: Optional[Tensor], in_features: int, group_size: int, device: Any) -> Tensor:
    """``[groups, group_size]`` channel weights divided by each group's largest; ones for a group without any."""
    if channel_weights is None:
        return torch.ones((in_features // group_size, group_size), dtype=torch.float32, device=device)
    validate_channel_weights(channel_weights, in_features)
    by_group = channel_weights.detach().to(device=device, dtype=torch.float32).unflatten(0, (-1, group_size))
    largest = by_group.amax(dim=-1, keepdim=True)
    return torch.where(largest > 0, by_group / torch.where(largest > 0, largest, 1.0), 1.0)


def _expand(per_group: Tensor) -> Tensor:
    return per_group.unsqueeze(-1)


def _encode(
    grouped: Tensor, scales: Tensor, offsets: Optional[Tensor], zero_point: Optional[str], q_min: int, q_max: int
) -> tuple[Tensor, Tensor]:
    """Clamped int8 codes of float32 ``grouped`` ``[rows, groups, g]`` and the rounded values before the clamp."""
    scale = _expand(scales.to(torch.float32))
    if zero_point is None:
        raw = torch.round(grouped / scale)
    elif zero_point == "int3":
        raw = torch.round(grouped / scale) + _expand(offsets.to(torch.float32))
    else:
        raw = torch.round((grouped - _expand(offsets.to(torch.float32))) / scale)
    return raw.clamp(q_min, q_max).to(torch.int8), raw


def _dequantize_grouped(codes: Tensor, scales: Tensor, offsets: Optional[Tensor], zero_point: Optional[str]) -> Tensor:
    scale = _expand(scales)
    if zero_point is None:
        return codes.to(torch.bfloat16) * scale
    if zero_point == "int3":
        return (codes.to(torch.int16) - _expand(offsets.to(torch.int16))).to(torch.bfloat16) * scale
    return codes.to(torch.bfloat16) * scale + _expand(offsets)


def dequantize_grid(
    codes: Tensor, scales: Tensor, offsets: Optional[Tensor], zero_point: Optional[str], group_size: int
) -> Tensor:
    """The BF16 weight of ``[out, in]`` codes: ``codes * s``, ``(codes - z) * s`` (int3) or ``codes * s + m``."""
    grouped = codes.unflatten(1, (-1, group_size))
    return _dequantize_grouped(grouped, scales, offsets, zero_point).flatten(1)


def _weighted_error(snapped: Tensor, grouped: Tensor, objective: Tensor) -> Tensor:
    return ((snapped.to(torch.float32) - grouped).square() * objective).sum(dim=-1)


def _search(
    weight: Tensor,
    group_size: int,
    levels: tuple[int, int],
    zero_point: Optional[str],
    candidate: Callable[[Tensor, float], tuple[Tensor, Optional[Tensor]]],
    channel_weights: Optional[Tensor],
    factors: Sequence[float],
) -> GridSnap:
    """Per group, the candidate of ``factors`` whose BF16 snap has the smallest (weighted) squared error.

    ``candidate(grouped, factor)`` gives the stored scales and offsets of one factor. Ties keep the larger factor.
    """
    _check_tiling(weight, group_size)
    ordered = _check_factors(factors)
    q_min, q_max = levels
    out_features, in_features = weight.shape
    objective = _group_objective(channel_weights, in_features, group_size, weight.device)
    codes = torch.empty((out_features, in_features), dtype=torch.int8, device=weight.device)
    scales = torch.empty((out_features, in_features // group_size), dtype=SCALE_DTYPE, device=weight.device)
    offsets = None
    if zero_point is not None:
        offset_dtype = torch.int8 if zero_point == "int3" else torch.bfloat16
        offsets = torch.empty((out_features, in_features // group_size), dtype=offset_dtype, device=weight.device)
    with torch.no_grad():
        for start in range(0, out_features, MSE_CHUNK_ROWS):
            rows = slice(start, start + MSE_CHUNK_ROWS)
            grouped = weight[rows].detach().to(torch.float32).unflatten(1, (-1, group_size))
            best = None
            for factor in ordered:
                scale, offset = candidate(grouped, factor)
                code, _ = _encode(grouped, scale, offset, zero_point, q_min, q_max)
                error = _weighted_error(_dequantize_grouped(code, scale, offset, zero_point), grouped, objective)
                if best is None:
                    best = [code, scale, offset, error]
                    continue
                closer = error < best[3]
                best[0] = torch.where(_expand(closer), code, best[0])
                best[1] = torch.where(closer, scale, best[1])
                if offset is not None:
                    best[2] = torch.where(closer, offset, best[2])
                best[3] = torch.where(closer, error, best[3])
            codes[rows], scales[rows] = best[0].flatten(1), best[1]
            if offsets is not None:
                offsets[rows] = best[2]
    snapped = dequantize_grid(codes, scales, offsets, zero_point, group_size)
    return GridSnap(codes, scales, offsets, snapped, q_min, q_max, group_size, zero_point)


def _stored_scale(raw: Tensor) -> Tensor:
    return raw.clamp_min(SCALE_CLAMP_MIN).to(SCALE_DTYPE)


def snap_symmetric7(
    weight: Tensor,
    group_size: int,
    channel_weights: Optional[Tensor] = None,
    factors: Sequence[float] = MSE_CLIP_FACTORS,
) -> GridSnap:
    """The 7-level reference ``{-3..3}``: ``mixed_precision.snap_weight_clipped`` at three bits (``act`` with
    ``channel_weights``, ``mse`` without), byte for byte."""
    snap, _ = snap_weight_clipped(weight, 3, group_size, factors, channel_weights=channel_weights)
    return GridSnap(snap.codes, snap.scales, None, snap.snapped_weight, *SYMMETRIC_7, group_size)


def snap_signed8(
    weight: Tensor,
    group_size: int,
    channel_weights: Optional[Tensor] = None,
    factors: Sequence[float] = MSE_CLIP_FACTORS,
) -> GridSnap:
    """Signed INT3 ``{-4..3}`` with a per-group scale searched over ``factor * s0``.

    ``s0 = max(max_+ / 3, max_- / 4)`` is the smallest scale that clips neither side of the asymmetric codebook.
    """
    q_min, q_max = SIGNED_8

    def candidate(grouped: Tensor, factor: float) -> tuple[Tensor, None]:
        positive, negative = grouped.amax(dim=-1).clamp_min(0.0), (-grouped).amax(dim=-1).clamp_min(0.0)
        return _stored_scale(factor * torch.maximum(positive / q_max, negative / -q_min)), None

    return _search(weight, group_size, SIGNED_8, None, candidate, channel_weights, factors)


def snap_affine8(
    weight: Tensor,
    group_size: int,
    channel_weights: Optional[Tensor] = None,
    zero_point: str = "int3",
    factors: Sequence[float] = MSE_CLIP_FACTORS,
) -> GridSnap:
    """Asymmetric ``{0..7}``: ``w = (c - z) * s`` with a 3-bit integer zero point, or ``w = c * s + m`` with a BF16
    offset, its range searched over ``factors``.

    The integer zero point spans ``[factor * min(w, 0), factor * max(w, 0)]``, which holds 0, so 0 is exact. The
    BF16 offset spans the group's own ``[min, max]`` shrunk about its midpoint by ``factor``.
    """
    if zero_point not in ZERO_POINTS:
        raise ValueError(f"zero_point must be one of {ZERO_POINTS}, got {zero_point!r}")
    q_min, q_max = AFFINE_8

    def candidate(grouped: Tensor, factor: float) -> tuple[Tensor, Tensor]:
        smallest, largest = grouped.amin(dim=-1), grouped.amax(dim=-1)
        if zero_point == "int3":
            low, high = factor * smallest.clamp_max(0.0), factor * largest.clamp_min(0.0)
        else:
            middle, half = (largest + smallest) / 2, factor * (largest - smallest) / 2
            low, high = middle - half, middle + half
        scale = _stored_scale((high - low) / (q_max - q_min))
        if zero_point == "int3":
            return scale, torch.round(-low / scale.to(torch.float32)).clamp(q_min, q_max).to(torch.int8)
        return scale, low.to(torch.bfloat16)

    return _search(weight, group_size, AFFINE_8, zero_point, candidate, channel_weights, factors)


def _least_squares_affine(codes: Tensor, grouped: Tensor, objective: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Per group, the weighted least-squares ``(a, b)`` of ``w ~ a c + b`` and whether the system is determined."""
    total, code_sum = objective.sum(-1), (objective * codes).sum(-1)
    weight_sum, code_square = (objective * grouped).sum(-1), (objective * codes * codes).sum(-1)
    cross = (objective * codes * grouped).sum(-1)
    determinant = total * code_square - code_sum.square()
    solvable = determinant > 1e-12 * total.clamp_min(1e-30) * code_square.clamp_min(1e-30)
    safe = torch.where(solvable, determinant, 1.0)
    slope = (total * cross - code_sum * weight_sum) / safe
    intercept = (weight_sum - slope * code_sum) / torch.where(total > 0, total, 1.0)
    return slope, intercept, solvable & (slope > 0)


def refine_scales(
    weight: Tensor, snap: GridSnap, channel_weights: Optional[Tensor] = None, passes: int = REFINE_PASSES
) -> GridSnap:
    """``passes`` rounds of closed-form ACT-weighted scales alternating with re-coding, from ``snap``.

    Symmetric grids take ``a* = sum(h c w) / sum(h c^2)`` per group; the affine grid fits ``w ~ a c + b`` by
    weighted least squares, then (int3) rounds ``z = -b / a`` into ``[0, 7]`` and refits ``a`` for it. Scales and
    offsets are stored in BF16 before re-coding. A group keeps a round only if its weighted error falls, so the
    result is never worse than ``snap`` on that objective.
    """
    _check_tiling(weight, snap.group_size)
    if weight.shape != snap.codes.shape:
        raise ValueError(f"the snap is {tuple(snap.codes.shape)}, the weight {tuple(weight.shape)}")
    group_size, zero_point, q_min, q_max = snap.group_size, snap.zero_point, snap.q_min, snap.q_max
    objective = _group_objective(channel_weights, weight.shape[1], group_size, weight.device)
    codes, scales = snap.codes.clone(), snap.scales.clone()
    offsets = None if snap.offsets is None else snap.offsets.clone()
    with torch.no_grad():
        for start in range(0, weight.shape[0], MSE_CHUNK_ROWS):
            rows = slice(start, start + MSE_CHUNK_ROWS)
            grouped = weight[rows].detach().to(torch.float32).unflatten(1, (-1, group_size))
            code, scale = codes[rows].unflatten(1, (-1, group_size)), scales[rows]
            offset = None if offsets is None else offsets[rows]
            error = _weighted_error(_dequantize_grouped(code, scale, offset, zero_point), grouped, objective)
            for _ in range(passes):
                values = code.to(torch.float32)
                if zero_point is None:
                    denominator = (objective * values * values).sum(-1)
                    fitted = (objective * values * grouped).sum(-1) / torch.where(denominator > 0, denominator, 1.0)
                    keep = denominator <= 0
                    new_scale, new_offset = _stored_scale(torch.where(keep, scale.to(torch.float32), fitted)), None
                else:
                    slope, intercept, solvable = _least_squares_affine(values, grouped, objective)
                    slope = torch.where(solvable, slope, scale.to(torch.float32))
                    if zero_point == "int3":
                        intercept = torch.where(solvable, intercept, -slope * offset.to(torch.float32))
                        zero = torch.round(-intercept / slope.clamp_min(SCALE_CLAMP_MIN)).clamp(q_min, q_max)
                        shifted = values - _expand(zero)
                        denominator = (objective * shifted * shifted).sum(-1)
                        positive = denominator > 0
                        refit = (objective * shifted * grouped).sum(-1) / torch.where(positive, denominator, 1.0)
                        new_scale = _stored_scale(torch.where(positive, refit, slope))
                        new_offset = zero.to(torch.int8)
                    else:
                        intercept = torch.where(solvable, intercept, offset.to(torch.float32))
                        new_scale, new_offset = _stored_scale(slope), intercept.to(torch.bfloat16)
                new_code, _ = _encode(grouped, new_scale, new_offset, zero_point, q_min, q_max)
                new_error = _weighted_error(
                    _dequantize_grouped(new_code, new_scale, new_offset, zero_point), grouped, objective
                )
                better = new_error < error
                code = torch.where(_expand(better), new_code, code)
                scale = torch.where(better, new_scale, scale)
                if offset is not None:
                    offset = torch.where(better, new_offset, offset)
                error = torch.where(better, new_error, error)
            codes[rows], scales[rows] = code.flatten(1), scale
            if offsets is not None:
                offsets[rows] = offset
    snapped = dequantize_grid(codes, scales, offsets, zero_point, group_size)
    return GridSnap(codes, scales, offsets, snapped, q_min, q_max, group_size, zero_point)


def verify_on_grid(snap: GridSnap) -> None:
    """Raises ``ValueError`` when a code leaves ``[q_min, q_max]`` or the stored weight is not the dequantized codes
    bit for bit (so no group holds more distinct values than the grid has levels)."""
    if snap.codes.numel() and (int(snap.codes.min()) < snap.q_min or int(snap.codes.max()) > snap.q_max):
        raise ValueError(f"codes leave [{snap.q_min}, {snap.q_max}]")
    expected = dequantize_grid(snap.codes, snap.scales, snap.offsets, snap.zero_point, snap.group_size)
    if snap.snapped_weight.dtype != torch.bfloat16 or not torch.equal(expected, snap.snapped_weight):
        raise ValueError("the stored weight is not its codes dequantized")


def act_weighted_mse(weight: Tensor, approximation: Tensor, channel_weights: Tensor) -> float:
    """``sum_i h_i sum_rows (w - q)^2 / numel``: the mean ACT-weighted squared reconstruction error of a layer."""
    return measure_snap_error(weight, approximation, channel_weights)["weighted_squared_error"] / weight.numel()


def saturation_counts(weight: Tensor, snap: GridSnap) -> dict[str, int]:
    """Weights whose rounded value lies beyond the grid before the clamp, and the groups holding one."""
    grouped = weight.detach().to(torch.float32).unflatten(1, (-1, snap.group_size))
    _, raw = _encode(grouped, snap.scales, snap.offsets, snap.zero_point, snap.q_min, snap.q_max)
    beyond = (raw < snap.q_min) | (raw > snap.q_max)
    return {
        "elements": grouped.numel(),
        "saturated_elements": int(beyond.sum()),
        "groups": beyond.shape[0] * beyond.shape[1],
        "saturated_groups": int(beyond.any(dim=-1).sum()),
    }


def saturation_rates(counts: Mapping[str, int]) -> dict[str, float]:
    """Element and group saturation rates of :func:`saturation_counts`, possibly summed over layers."""
    return {
        "element_rate": counts["saturated_elements"] / counts["elements"] if counts["elements"] else 0.0,
        "group_rate": counts["saturated_groups"] / counts["groups"] if counts["groups"] else 0.0,
    }


def codebook_counts(snap: GridSnap) -> dict[str, Any]:
    """How often each code is used, from ``q_min`` up, and the groups that use every level."""
    shifted = (snap.codes.to(torch.int64) - snap.q_min).flatten()
    counts = torch.bincount(shifted, minlength=snap.levels)[: snap.levels]
    grouped = snap.codes.unflatten(1, (-1, snap.group_size)).to(torch.int64) - snap.q_min
    present = torch.zeros((*grouped.shape[:2], snap.levels), dtype=torch.bool, device=grouped.device)
    present.scatter_(-1, grouped, True)
    return {
        "q_min": snap.q_min,
        "counts": [int(count) for count in counts.tolist()],
        "groups": grouped.shape[0] * grouped.shape[1],
        "groups_using_every_level": int(present.all(dim=-1).sum()),
    }


def codebook_utilization(counts: Mapping[str, Any]) -> dict[str, Any]:
    """Shares per level, the levels used and the code entropy in bits, from (summed) :func:`codebook_counts`."""
    total = sum(counts["counts"])
    shares = [count / total for count in counts["counts"]] if total else [0.0] * len(counts["counts"])
    return {
        "levels": list(range(counts["q_min"], counts["q_min"] + len(counts["counts"]))),
        "share": shares,
        "levels_used": sum(1 for count in counts["counts"] if count),
        "entropy_bits": -sum(share * math.log2(share) for share in shares if share > 0),
        "share_of_groups_using_every_level": counts["groups_using_every_level"] / counts["groups"]
        if counts["groups"]
        else 0.0,
    }


def bpw_accounting(
    levels: int, group_size: int, zero_point: Optional[str] = None, scale_bits: int = SCALE_BITS
) -> dict[str, Any]:
    """Bits per weight of a grid. ``numerical_bpw`` is ``log2(levels)``, the information a code can carry;
    ``packed_bpw`` is whole code bits plus a BF16 scale and the zero point or offset of each group, amortized."""
    if levels < 2 or group_size <= 0:
        raise ValueError(f"expected at least two levels and a positive group size, got {levels} and {group_size}")
    if zero_point is not None and zero_point not in ZERO_POINTS:
        raise ValueError(f"zero_point must be None or one of {ZERO_POINTS}, got {zero_point!r}")
    code_bits = math.ceil(math.log2(levels))
    metadata = scale_bits + (ZERO_POINT_BITS[zero_point] if zero_point else 0)
    return {
        "levels": levels,
        "group_size": group_size,
        "zero_point": zero_point,
        "code_bits": code_bits,
        "numerical_bpw": math.log2(levels),
        "metadata_bits_per_group": metadata,
        "packed_bpw": code_bits + metadata / group_size,
        "simulated_storage_bpw": SIMULATED_STORAGE_BPW,
        "physical_storage": PHYSICAL_STORAGE,
    }


def smoothing_factors(
    up: Tensor, down: Tensor, alpha: float, *, max_ratio: float = SMOOTHING_MAX_RATIO, power_of_two: bool = True
) -> Tensor:
    """``d_j > 0`` per intermediate channel: ``c_j^alpha / r_j^(1 - alpha)``, ``c_j`` the absmax of ``down``'s
    column ``j`` and ``r_j`` that of ``up``'s row ``j``.

    ``alpha = 0.5`` balances the two ranges, ``alpha = 1`` evens out ``down``'s columns. The factors are divided by
    their geometric mean, bounded to ``[1 / max_ratio, max_ratio]`` and, with ``power_of_two``, rounded to powers of
    two so that scaling a BF16 weight by them is exact. A channel with an all-zero row or column takes 1.
    """
    if up.ndim != 2 or down.ndim != 2 or up.shape[0] != down.shape[1]:
        raise ValueError(f"up {tuple(up.shape)} and down {tuple(down.shape)} do not share an intermediate dimension")
    if not 0.0 <= alpha <= 1.0 or max_ratio < 1.0:
        raise ValueError(f"alpha must lie in [0, 1] and max_ratio be at least 1, got {alpha} and {max_ratio}")
    rows, columns = up.detach().to(torch.float32).abs().amax(dim=1), down.detach().to(torch.float32).abs().amax(dim=0)
    live = (rows > 0) & (columns > 0)
    tiny = torch.finfo(torch.float32).tiny
    log_d = alpha * columns.clamp_min(tiny).log() - (1.0 - alpha) * rows.clamp_min(tiny).log()
    log_d = torch.where(live, log_d - (log_d[live].mean() if bool(live.any()) else 0.0), 0.0)
    if power_of_two:
        exponent = math.floor(math.log2(max_ratio))
        return torch.exp2(torch.round(log_d / math.log(2.0)).clamp(-exponent, exponent))
    return log_d.clamp(-math.log(max_ratio), math.log(max_ratio)).exp()


def apply_smoothing(up: Tensor, down: Tensor, factors: Tensor) -> tuple[Tensor, Tensor]:
    """``(diag(d) @ W_up, W_down @ diag(1 / d))`` in the inputs' dtype, computed in float32.

    For ``down(act(gate(x)) * up(x))`` this leaves the function unchanged: channel ``j`` of ``up`` is scaled by
    ``d_j`` and ``down``'s input ``j`` by ``1 / d_j``. ``down``'s input moments become ``d^2 * h``
    (:func:`smoothed_moments`); ``up``'s are unchanged.
    """
    if factors.shape != (up.shape[0],) or bool((factors <= 0).any()):
        raise ValueError(f"expected {up.shape[0]} positive factors, got {tuple(factors.shape)}")
    scale = factors.detach().to(device=up.device, dtype=torch.float32)
    smoothed_up = (up.detach().to(torch.float32) * scale.unsqueeze(1)).to(up.dtype)
    smoothed_down = (down.detach().to(torch.float32) / scale.to(down.device).unsqueeze(0)).to(down.dtype)
    return smoothed_up, smoothed_down


def smoothed_moments(down_moments: Tensor, factors: Tensor) -> Tensor:
    """The input moments of ``W_down @ diag(1 / d)``: ``h'_j = d_j^2 h_j``."""
    return down_moments.to(torch.float32) * factors.to(device=down_moments.device, dtype=torch.float32).square()


def choose_smoothing(
    up: Tensor,
    down: Tensor,
    down_moments: Tensor,
    snap: Callable[[Tensor, Tensor], Tensor],
    alphas: Sequence[float] = (0.5, 1.0),
    *,
    max_ratio: float = SMOOTHING_MAX_RATIO,
) -> tuple[Tensor, dict[str, Any]]:
    """The power-of-two factors among no smoothing and ``alphas`` whose snapped ``down`` has the smallest
    ACT-weighted error in the original space.

    ``snap(weight, channel_weights)`` returns a BF16 snap. With power-of-two factors ``up``'s snap is unchanged up to
    the scaling (its groups lie inside one row), so only ``down`` decides. Returns the factors and each option's
    error; no smoothing wins a tie.
    """
    options: dict[str, Tensor] = {"none": torch.ones(up.shape[0], dtype=torch.float32, device=up.device)}
    for alpha in alphas:
        options[f"alpha_{alpha:g}"] = smoothing_factors(up, down, alpha, max_ratio=max_ratio, power_of_two=True)
    errors: dict[str, float] = {}
    for name, factors in options.items():
        _, smoothed_down = apply_smoothing(up, down, factors)
        snapped = snap(smoothed_down, smoothed_moments(down_moments, factors))
        restored = snapped.to(torch.float32) * factors.to(snapped.device).unsqueeze(0)
        errors[name] = measure_snap_error(down, restored, down_moments)["weighted_squared_error"]
    chosen = min(errors, key=lambda name: (errors[name], name != "none"))
    return options[chosen], {"chosen": chosen, "weighted_squared_error": errors}
