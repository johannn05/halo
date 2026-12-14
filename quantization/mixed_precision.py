"""Mixed precision by module kind for the decoder linears: what an assignment costs, and a snapped checkpoint of it.

For planning and diagnostics. The active grid (three bits, group size 64, every wrapped layer) is not changed by
anything here: no recipe, launcher or export of the locked path reads this module.

A *kind* is the last name of a wrapped layer's path (``q_proj``, ``down_proj``, ...). An assignment maps kinds, or
the group names of :data:`KIND_GROUPS`, to a bit width; every other kind keeps the default. The snap also reads
group size 32 and, for every kind or the kinds named, a per-group clipped scale (``mse``, or ``act``: the same
search with every input channel weighted by its mean squared activation); the quantizer itself offers none of it.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union, get_args

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from quantization.ste import (
    FROZEN_PARAM_BITS,
    SCALE_BITS,
    SCALE_CLAMP_MIN,
    SCALE_DTYPE,
    SUPPORTED_GROUP_SIZES,
    TARGET_MODULES,
    SnappedWeight,
    STEQuantizedLinear,
    quantization_levels,
    snap_weight,
)

KIND_GROUPS = {
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}
WEIGHT_SUFFIX = ".safetensors"
TRAINING_STATE_SUFFIXES = (".pt", ".pth", ".bin")  # optimizer, schedule and RNG state: no part of a served model
SNAP_REPORT_NAME = "snap_report.json"
DIAGNOSTIC_GROUP_SIZES = (*SUPPORTED_GROUP_SIZES, 32)  # 32 exists for the snap only: the quantizer refuses it
MSE_CLIP_FACTORS = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)  # of a group's absmax; 1 is the quantizer's
MSE_CHUNK_ROWS = 1024  # rows of a weight whose candidates are held at once
MOMENT_SUFFIX = ".input_second_moment"  # after a module path: its mean squared input, one value per channel
CLIP_FACTOR_SUFFIX = ".clip_factor_index"  # after a module path: the index in the factors of each group's own

Calibration = Literal["rtn", "mse", "act"]
CALIBRATIONS = get_args(Calibration)
SEARCHED_CALIBRATIONS = ("mse", "act")  # those that pick a clipped scale per group


def module_kind(path: str) -> str:
    """The kind of a wrapped layer: the last name of its module path."""
    return path.rsplit(".", 1)[-1]


def _resolve_by_kind(
    assignment: Mapping[str, Any], default: Any, validate: Callable[[Any], Any], unit: str
) -> dict[str, Any]:
    """The value of every kind of ``TARGET_MODULES``: the one ``assignment`` gives it, else ``default``.

    ``validate`` raises on a value that is not allowed; ``unit`` follows a value in the error for a kind given two.
    """
    validate(default)
    asked: dict[str, Any] = {}
    for name, value in assignment.items():
        validate(value)
        for kind in KIND_GROUPS.get(name, (name,)):
            if kind not in TARGET_MODULES:
                known = sorted((*TARGET_MODULES, *KIND_GROUPS))
                raise ValueError(f"{name!r} is not a module kind or a group of kinds; known: {known}")
            if asked.get(kind, value) != value:
                raise ValueError(f"{kind} is given {asked[kind]}{unit} and {value}{unit}")
            asked[kind] = value
    return {kind: asked.get(kind, default) for kind in TARGET_MODULES}


def resolve_bits_by_kind(assignment: Mapping[str, int], default_bits: int) -> dict[str, int]:
    """Bits for every kind of :data:`~quantization.ste.TARGET_MODULES`.

    ``assignment`` names kinds or groups of :data:`KIND_GROUPS`. Raises ``ValueError`` on a name that is neither,
    on an unsupported bit width, and on a kind given two different widths (once by name and once through a group,
    or through two groups).
    """
    return _resolve_by_kind(assignment, default_bits, quantization_levels, " bits")


def validate_calibration(calibration: str) -> None:
    """Raises ``ValueError`` on a calibration the diagnostic snap does not know."""
    if calibration not in CALIBRATIONS:
        raise ValueError(f"calibration must be one of {CALIBRATIONS}, got {calibration!r}")


def resolve_calibration_by_kind(assignment: Mapping[str, str], default: str = "rtn") -> dict[str, str]:
    """A calibration for every kind of :data:`~quantization.ste.TARGET_MODULES`.

    ``assignment`` names kinds or groups of :data:`KIND_GROUPS`; every other kind takes ``default``. Raises
    ``ValueError`` on a name that is neither, on an unknown calibration, and on a kind given two different
    calibrations (once by name and once through a group, or through two groups).
    """
    return _resolve_by_kind(assignment, default, validate_calibration, "")


def validate_diagnostic_grid(group_size: int, calibration: str = "rtn") -> None:
    """Raises ``ValueError`` on a group size or a calibration the diagnostic snap does not know."""
    if group_size not in DIAGNOSTIC_GROUP_SIZES:
        raise ValueError(f"group_size must be one of {DIAGNOSTIC_GROUP_SIZES}, got {group_size!r}")
    validate_calibration(calibration)


def packed_bpw(bits: int, group_size: int) -> float:
    """Bits per weight of packed codes with one scale per group, at any diagnostic group size."""
    quantization_levels(bits)
    validate_diagnostic_grid(group_size)
    return bits + SCALE_BITS / group_size


def _entry(total_bits: int, params: int) -> dict[str, Any]:
    return {"params": params, "bpw": total_bits / params, "bytes": math.ceil(total_bits / 8)}


def plan_mixed_precision(
    modules: Sequence[Mapping[str, Any]],
    assignment: Mapping[str, int],
    *,
    default_bits: int,
    group_size: int,
    text_frozen_params: int = 0,
    multimodal_frozen_params: int = 0,
) -> dict[str, Any]:
    """Packed size of an assignment, from the ``modules`` of a module manifest.

    Only the entries marked ``quantized`` count; each needs ``path`` and ``param_count``. Codes take their kind's
    bits per weight and every group of ``group_size`` weights one 16-bit scale; frozen parameters take 16 bits.
    The result gives each kind, the three scopes of ``compute_effective_bpw`` (decoder linears, text-only,
    multimodal), the same three with every kind at ``default_bits``, and the bytes the assignment adds to that.
    """
    bits_by_kind = resolve_bits_by_kind(assignment, default_bits)
    validate_diagnostic_grid(group_size)
    params_by_kind = {kind: 0 for kind in TARGET_MODULES}
    layers_by_kind = {kind: 0 for kind in TARGET_MODULES}
    for module in modules:
        if not module.get("quantized"):
            continue
        kind = module_kind(module["path"])
        if kind not in params_by_kind:
            raise ValueError(f"{module['path']} is quantized but {kind!r} is not a known module kind")
        if module["param_count"] % group_size:
            raise ValueError(
                f"{module['path']}: {module['param_count']} weights do not tile into groups of {group_size}"
            )
        params_by_kind[kind] += int(module["param_count"])
        layers_by_kind[kind] += 1
    decoder_params = sum(params_by_kind.values())
    if decoder_params == 0:
        raise ValueError("the manifest lists no quantized module")

    def decoder_bits(bits_for: Mapping[str, int]) -> int:
        return sum(
            params * bits_for[kind] + (params // group_size) * SCALE_BITS for kind, params in params_by_kind.items()
        )

    def scopes(bits: int) -> dict[str, Any]:
        text_bits = bits + text_frozen_params * FROZEN_PARAM_BITS
        text_params = decoder_params + text_frozen_params
        return {
            "decoder_linear": _entry(bits, decoder_params),
            "text_only": _entry(text_bits, text_params),
            "multimodal": _entry(
                text_bits + multimodal_frozen_params * FROZEN_PARAM_BITS, text_params + multimodal_frozen_params
            ),
        }

    mixed = decoder_bits(bits_by_kind)
    uniform = decoder_bits({kind: default_bits for kind in TARGET_MODULES})
    return {
        "default_bits": default_bits,
        "group_size": group_size,
        "bits_by_kind": bits_by_kind,
        "kinds": {
            kind: {
                "layers": layers_by_kind[kind],
                "params": params,
                "share_of_decoder_linear_params": params / decoder_params,
                "bits": bits_by_kind[kind],
                "bpw": packed_bpw(bits_by_kind[kind], group_size),
            }
            for kind, params in params_by_kind.items()
        },
        **scopes(mixed),
        "uniform": scopes(uniform),
        "added_bytes": math.ceil(mixed / 8) - math.ceil(uniform / 8),
    }


def apply_bits_by_kind(
    model: nn.Module, assignment: Mapping[str, int], *, default_bits: Optional[int] = None
) -> dict[str, int]:
    """Give the wrapped layers of ``model`` their kind's bit width; returns the number of layers per width.

    The model must already be wrapped (``quantization.wrap.wrap_decoder_linears``): only ``bits`` of each
    :class:`~quantization.ste.STEQuantizedLinear` changes, never a weight, a group size or what is wrapped.
    ``default_bits`` is what unnamed kinds get; by default each keeps the width it has. Raises ``ValueError`` when
    the model holds no wrapped layer or a wrapped layer of an unknown kind.
    """
    wrapped = [(name, module) for name, module in model.named_modules() if isinstance(module, STEQuantizedLinear)]
    if not wrapped:
        raise ValueError("the model holds no STEQuantizedLinear: wrap it first")
    asked = resolve_bits_by_kind(assignment, default_bits or wrapped[0][1].bits)
    named = {kind for name in assignment for kind in KIND_GROUPS.get(name, (name,))}
    unknown = sorted({module_kind(name) for name, _ in wrapped} - set(TARGET_MODULES))
    if unknown:
        raise ValueError(f"wrapped layers of unknown kinds: {unknown}")
    counts: dict[str, int] = {}
    for name, module in wrapped:
        kind = module_kind(name)
        if kind in named or default_bits is not None:
            module.bits = asked[kind]
        counts[str(module.bits)] = counts.get(str(module.bits), 0) + 1
    return counts


def _snap_groups(grouped: Tensor, raw_scales: Tensor, q_max: int) -> tuple[Tensor, Tensor, Tensor]:
    """Codes, stored BF16 scales and the BF16 product for float32 ``grouped`` ``[rows, groups, group_size]``.

    The arithmetic of ``quantize_to_codes`` and ``dequantize``, operation for operation, on scales given per group.
    """
    scales = raw_scales.clamp_min(SCALE_CLAMP_MIN).to(SCALE_DTYPE)
    codes = torch.round(grouped / scales.to(torch.float32).unsqueeze(-1)).clamp_(-q_max, q_max).to(torch.int8)
    return codes, scales, codes.to(torch.bfloat16) * scales.unsqueeze(-1)


def _group_squared_error(values: Tensor, grouped: Tensor, weights: Optional[Tensor] = None) -> Tensor:
    squares = (values.to(torch.float32) - grouped).square()
    return (squares if weights is None else squares * weights).sum(dim=-1)


def validate_channel_weights(channel_weights: Tensor, in_features: int) -> None:
    """Raises ``ValueError`` unless ``channel_weights`` is one finite value, not negative, per input channel."""
    if channel_weights.shape != (in_features,):
        raise ValueError(f"channel weights must have shape ({in_features},), got {tuple(channel_weights.shape)}")
    if not bool(torch.isfinite(channel_weights).all()) or bool((channel_weights < 0).any()):
        raise ValueError("channel weights must be finite and not negative")


def snap_weight_clipped(
    weight: Tensor,
    bits: int,
    group_size: int,
    factors: Sequence[float] = MSE_CLIP_FACTORS,
    *,
    channel_weights: Optional[Tensor] = None,
    chunk_rows: int = MSE_CHUNK_ROWS,
) -> tuple[SnappedWeight, dict[str, Any]]:
    """Snap ``weight`` with each group's scale picked from ``factors``: the one whose snapped group is closest.

    A group's candidate scales are ``factor * absmax / q_max``, clamped below and cast to BF16 as the quantizer
    stores them. Codes are rounded to nearest even against the stored scale and clamped to the grid; the candidate
    with the smallest squared error of the BF16 product ``codes * scale`` against the weight wins, the larger
    factor on a tie (an all-zero group keeps factor 1). Factor 1 is the quantizer's absmax scale, so
    ``factors=(1.0,)`` is ``snap_weight`` at any diagnostic group size.

    With ``channel_weights`` (``a_i``, one per input channel) a group's candidates are compared on
    ``sum_i a_i * (w_i - q_i)^2`` over its channels instead. The weights of a group are divided by its largest, so
    a group whose weights are all equal is searched exactly as without them; a group whose weights are all zero is
    searched unweighted.

    Returns the snap and its statistics: the squared error (never weighted), the squared error at factor 1, the
    groups per chosen factor, and how many groups come back from the quantizer's dynamic absmax snap of the weight
    clamped to ``+-q_max * scale`` (the same scale; the same snapped values); with ``channel_weights`` also the
    groups searched unweighted for want of a nonzero weight. Raises ``ValueError`` on a weight that does not tile
    into groups along ``dim=1``, on factors outside ``(0, 1]``, without 1 or equal at two decimals, and on channel
    weights that are not one finite, non-negative value per input channel.
    """
    _, q_max = quantization_levels(bits)
    validate_diagnostic_grid(group_size)
    if weight.ndim != 2 or weight.shape[1] % group_size:
        raise ValueError(f"a {tuple(weight.shape)} weight does not tile into groups of {group_size} along dim=1")
    ordered = sorted(set(factors), reverse=True)
    if not ordered or ordered[0] != 1.0 or ordered[-1] <= 0.0:
        raise ValueError(f"clipping factors must lie in (0, 1] and contain 1, got {tuple(factors)}")
    if len({f"{factor:.2f}" for factor in ordered}) != len(ordered):
        raise ValueError(f"clipping factors must differ at two decimals, got {tuple(factors)}")

    out_features, in_features = weight.shape
    device = weight.device
    objective = None
    if channel_weights is not None:
        validate_channel_weights(channel_weights, in_features)
        by_group = channel_weights.detach().to(device=device, dtype=torch.float32).unflatten(0, (-1, group_size))
        largest = by_group.amax(dim=-1, keepdim=True)
        objective = torch.where(largest > 0, by_group / torch.where(largest > 0, largest, 1.0), 1.0)
    codes = torch.empty((out_features, in_features), dtype=torch.int8, device=device)
    scales = torch.empty((out_features, in_features // group_size), dtype=SCALE_DTYPE, device=device)
    snapped = torch.empty((out_features, in_features), dtype=torch.bfloat16, device=device)
    chosen = torch.zeros(len(ordered), dtype=torch.int64, device=device)
    sums = {"squared_error": 0.0, "rtn_squared_error": 0.0, "weight_squared_norm": 0.0}
    same_scale = same_snap = 0
    with torch.no_grad():
        for start in range(0, out_features, chunk_rows):
            rows = slice(start, start + chunk_rows)
            grouped = weight[rows].detach().to(torch.float32).unflatten(1, (-1, group_size))
            absmax = grouped.abs().amax(dim=-1)
            best_codes, best_scales, best_snapped = _snap_groups(grouped, (absmax * ordered[0]) / q_max, q_max)
            rtn_error = _group_squared_error(best_snapped, grouped)
            best_error = rtn_error if objective is None else _group_squared_error(best_snapped, grouped, objective)
            best_factor = torch.zeros_like(absmax, dtype=torch.int64)
            for index, factor in enumerate(ordered[1:], start=1):
                candidate = _snap_groups(grouped, (absmax * factor) / q_max, q_max)
                error = _group_squared_error(candidate[2], grouped, objective)
                closer = error < best_error
                best_codes = torch.where(closer.unsqueeze(-1), candidate[0], best_codes)
                best_scales = torch.where(closer, candidate[1], best_scales)
                best_snapped = torch.where(closer.unsqueeze(-1), candidate[2], best_snapped)
                best_error = torch.where(closer, error, best_error)
                best_factor = torch.where(closer, index, best_factor)
            codes[rows], scales[rows], snapped[rows] = best_codes.flatten(1), best_scales, best_snapped.flatten(1)
            chosen += torch.bincount(best_factor.flatten(), minlength=len(ordered))
            unweighted = best_error if objective is None else _group_squared_error(best_snapped, grouped)
            sums["squared_error"] += float(unweighted.sum(dtype=torch.float64))
            sums["rtn_squared_error"] += float(rtn_error.sum(dtype=torch.float64))
            sums["weight_squared_norm"] += float(grouped.square().sum(dtype=torch.float64))

            bound = (q_max * best_scales.to(torch.float32)).unsqueeze(-1)
            clamped = torch.minimum(torch.maximum(grouped, -bound), bound).to(torch.bfloat16).to(torch.float32)
            _, again_scales, again_snapped = _snap_groups(clamped, clamped.abs().amax(dim=-1) / q_max, q_max)
            same_scale += int((again_scales == best_scales).sum())
            same_snap += int((again_snapped == best_snapped).all(dim=-1).sum())
    statistics = {
        "groups": scales.numel(),
        **sums,
        "groups_by_factor": {f"{factor:.2f}": int(count) for factor, count in zip(ordered, chosen.tolist())},
        "clamped_init_groups_with_the_same_scale": same_scale,
        "clamped_init_groups_with_the_same_snap": same_snap,
    }
    if channel_weights is not None:
        statistics["groups_without_activation"] = int((largest <= 0).sum()) * out_features
    return SnappedWeight(codes, scales, snapped, bits, group_size), statistics


def clip_factor_indices(
    weight: Tensor, scales: Tensor, bits: int, group_size: int, factors: Sequence[float] = MSE_CLIP_FACTORS
) -> Tensor:
    """For each group, the index in ``factors`` of the largest factor whose stored scale is the group's (uint8).

    ``scales`` are the stored scales of a clipped snap of ``weight``. Raises ``ValueError`` when they are not one
    per group or a group's scale is the stored scale of none of the factors.
    """
    _, q_max = quantization_levels(bits)
    validate_diagnostic_grid(group_size)
    absmax = weight.detach().to(torch.float32).unflatten(1, (-1, group_size)).abs().amax(dim=-1)
    if scales.shape != absmax.shape:
        raise ValueError(f"expected one scale per group {tuple(absmax.shape)}, got {tuple(scales.shape)}")
    unmatched = len(factors)
    indices = torch.full(absmax.shape, unmatched, dtype=torch.int64, device=weight.device)
    for index, factor in sorted(enumerate(factors), key=lambda pair: pair[1]):  # ascending: the largest match stays
        candidate = ((absmax * factor) / q_max).clamp_min(SCALE_CLAMP_MIN).to(SCALE_DTYPE)
        indices = torch.where(candidate == scales, index, indices)
    missing = int((indices == unmatched).sum())
    if missing:
        raise ValueError(f"{missing} groups hold a scale that none of the factors {tuple(factors)} gives")
    return indices.to(torch.uint8)


def snap_weight_at_factors(
    weight: Tensor, bits: int, group_size: int, indices: Tensor, factors: Sequence[float] = MSE_CLIP_FACTORS
) -> SnappedWeight:
    """Snap ``weight`` with each group's scale at the factor ``indices`` names, with no search.

    For the indices :func:`clip_factor_indices` reads off a clipped snap this is that snap, byte for byte. Raises
    ``ValueError`` on indices that are not one per group or name no factor.
    """
    _, q_max = quantization_levels(bits)
    validate_diagnostic_grid(group_size)
    with torch.no_grad():
        grouped = weight.detach().to(torch.float32).unflatten(1, (-1, group_size))
        if indices.shape != grouped.shape[:2] or int(indices.max()) >= len(factors):
            raise ValueError(
                f"expected one index below {len(factors)} per group {tuple(grouped.shape[:2])}, got "
                f"{tuple(indices.shape)} with largest index {int(indices.max())}"
            )
        chosen = torch.tensor(list(factors), dtype=torch.float32, device=weight.device)[indices.to(torch.int64)]
        codes, scales, snapped = _snap_groups(grouped, (grouped.abs().amax(dim=-1) * chosen) / q_max, q_max)
    return SnappedWeight(codes.flatten(1), scales, snapped.flatten(1), bits, group_size)


def measure_snap_error(weight: Tensor, snapped: Tensor, channel_weights: Optional[Tensor] = None) -> dict[str, float]:
    """The squared error of ``snapped`` against ``weight`` and the weight's squared norm, summed in float64.

    With ``channel_weights`` (``a_i = E[x_i^2]`` of the layer's input) also both with every input channel weighted:
    ``sum_i a_i * (w_i - q_i)^2`` over the rows is the mean squared change of the layer's output if its input
    channels were uncorrelated, and the weighted norm the mean squared output itself.
    """
    master = weight.detach().to(torch.float32)
    error = (snapped.detach().to(torch.float32) - master).square().sum(dim=0, dtype=torch.float64)
    norm = master.square().sum(dim=0, dtype=torch.float64)
    measured = {"squared_error": float(error.sum()), "weight_squared_norm": float(norm.sum())}
    if channel_weights is not None:
        validate_channel_weights(channel_weights, weight.shape[1])
        moments = channel_weights.detach().to(device=weight.device, dtype=torch.float64)
        measured["weighted_squared_error"] = float((error * moments).sum())
        measured["weighted_squared_norm"] = float((norm * moments).sum())
    return measured


def summarize_snap_error(layers: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """Relative errors over the layers of :func:`measure_snap_error`: of their sums, and the mean of each layer's.

    The mean over layers gives every layer the same say; the ratio of sums follows the layers with the largest
    weights or, weighted, the largest activations.
    """

    def relative(error: str, norm: str) -> dict[str, float]:
        total = sum(layer[norm] for layer in layers)
        ratios = [layer[error] / layer[norm] if layer[norm] else 0.0 for layer in layers]
        return {
            "of_sums": sum(layer[error] for layer in layers) / total if total else 0.0,
            "mean_over_layers": sum(ratios) / len(ratios),
        }

    summary: dict[str, Any] = {
        "layers": len(layers),
        "relative_squared_error": relative("squared_error", "weight_squared_norm"),
    }
    if all("weighted_squared_error" in layer for layer in layers):
        summary["relative_weighted_squared_error"] = relative("weighted_squared_error", "weighted_squared_norm")
    return summary


def merge_calibration_statistics(parts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The statistics of :func:`snap_weight_clipped` summed over several weights."""
    merged: dict[str, Any] = {"groups_by_factor": {}}
    for part in parts:
        for key, value in part.items():
            if key == "groups_by_factor":
                for factor, count in value.items():
                    merged[key][factor] = merged[key].get(factor, 0) + count
            else:
                merged[key] = merged.get(key, 0) + value
    return merged


def summarize_calibration(statistics: Mapping[str, Any]) -> dict[str, Any]:
    """What a clipped snap gained over factor 1 and which factors it chose, from summed statistics."""
    groups, by_factor = statistics["groups"], statistics["groups_by_factor"]
    error, rtn_error, norm = (
        statistics[key] for key in ("squared_error", "rtn_squared_error", "weight_squared_norm")
    )
    without = statistics.get("groups_without_activation")
    return {
        "groups": groups,
        **({} if without is None else {"share_of_groups_without_activation": without / groups}),
        "mse_reduction_percent_against_rtn": 100.0 * (1.0 - error / rtn_error) if rtn_error else 0.0,
        "relative_squared_error": error / norm if norm else 0.0,
        "rtn_relative_squared_error": rtn_error / norm if norm else 0.0,
        "mean_factor": sum(float(factor) * count for factor, count in by_factor.items()) / groups,
        "share_of_groups_clipped": 1.0 - by_factor.get("1.00", 0) / groups,
        "share_of_groups_by_factor": {factor: count / groups for factor, count in sorted(by_factor.items())},
        "clamped_init_same_scale_share": statistics["clamped_init_groups_with_the_same_scale"] / groups,
        "clamped_init_same_snap_share": statistics["clamped_init_groups_with_the_same_snap"] / groups,
    }


def snap_on_grid(
    weight: Tensor, bits: int, group_size: int, calibration: str = "rtn", channel_weights: Optional[Tensor] = None
) -> tuple[SnappedWeight, Optional[dict[str, Any]]]:
    """The snap of ``weight`` (codes, scales and their BF16 product), checked to lie on the ``bits``-bit grid.

    ``rtn`` on a group size of the quantizer is the quantizer's own ``snap_weight``; group size 32, ``mse`` and
    ``act`` go through :func:`snap_weight_clipped`, whose statistics are returned for the two that search
    (``None`` for ``rtn``). Only ``act`` reads ``channel_weights``, and needs them. Raises ``ValueError`` when
    ``act`` is given none, a code leaves ``[-q_max, q_max]`` or a group of the result holds more distinct values
    than the grid has levels.
    """
    _, q_max = quantization_levels(bits)
    validate_diagnostic_grid(group_size, calibration)
    statistics = None
    if calibration == "rtn" and group_size in SUPPORTED_GROUP_SIZES:
        snap = snap_weight(weight, bits, group_size)
    elif calibration == "rtn":
        snap, _ = snap_weight_clipped(weight, bits, group_size, (1.0,))
    elif calibration == "mse":
        snap, statistics = snap_weight_clipped(weight, bits, group_size)
    elif channel_weights is None:
        raise ValueError("the act calibration needs the mean squared input of the layer's channels")
    else:
        snap, statistics = snap_weight_clipped(weight, bits, group_size, channel_weights=channel_weights)
    ordered = snap.snapped_weight.float().unflatten(1, (-1, group_size)).sort(dim=-1).values
    distinct = 1 + (ordered[..., 1:] != ordered[..., :-1]).sum(dim=-1)
    largest_code, most_values = int(snap.codes.abs().max()), int(distinct.max())
    if largest_code > q_max or most_values > 2 * q_max + 1:
        raise ValueError(
            f"off the W{bits} grid: largest code {largest_code} (limit {q_max}), {most_values} distinct values in "
            f"a group (limit {2 * q_max + 1})"
        )
    return snap, statistics


def _same_bytes(left: Tensor, right: Tensor) -> bool:
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    return torch.equal(left.reshape(-1).view(torch.uint8), right.reshape(-1).view(torch.uint8))


def named_digest_sha256(digests: Mapping[str, bytes]) -> str:
    """One SHA-256 over tensor names and the SHA-256 of each tensor's bytes, in name order."""
    digest = hashlib.sha256()
    for key in sorted(digests):
        digest.update(key.encode("utf-8") + digests[key])
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_channel_weights(path: Union[str, Path], target_paths: Sequence[str]) -> dict[str, Tensor]:
    """Module path to the mean squared input of each of its channels, from a file of ``<path>.input_second_moment``.

    Raises ``ValueError`` when the file lacks one of ``target_paths``.
    """
    tensors = load_file(str(path))
    missing = [name for name in target_paths if f"{name}{MOMENT_SUFFIX}" not in tensors]
    if missing:
        raise ValueError(f"{path} holds no input moments of {len(missing)} decoder linears, e.g. {missing[0]}")
    return {name: tensors[f"{name}{MOMENT_SUFFIX}"] for name in target_paths}


def save_clip_factors(
    path: Union[str, Path], indices: Mapping[str, Tensor], description: Mapping[str, Any]
) -> dict[str, Any]:
    """Write each module path's per-group factor indices to ``path`` and read them back; returns what was written.

    ``description`` (the factors, the group size, the bits and the calibration of each kind, the source) is stored
    as one metadata entry, so the same indices and description give the same bytes. Raises ``ValueError`` when the
    file reads back differently.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {f"{name}{CLIP_FACTOR_SUFFIX}": index.to("cpu", torch.uint8) for name, index in indices.items()}
    save_file(tensors, str(path), metadata={"description": json.dumps(description, sort_keys=True)})
    written = load_file(str(path))
    if sorted(written) != sorted(tensors) or any(not _same_bytes(written[key], tensors[key]) for key in tensors):
        raise ValueError(f"{path} reads back differently from the clipping factors meant to be in it")
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "layers": len(tensors),
        "groups": sum(index.numel() for index in tensors.values()),
        "each_layer_snapped_from_its_indices_is_the_searched_snap": True,
    }


def load_clip_factors(path: Union[str, Path]) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """What :func:`save_clip_factors` wrote: module path to per-group factor indices, and the description."""
    with safe_open(str(path), framework="pt") as handle:
        description = json.loads((handle.metadata() or {})["description"])
    tensors = load_file(str(path))
    return {key.removesuffix(CLIP_FACTOR_SUFFIX): value for key, value in tensors.items()}, description


def snap_checkpoint_by_kind(
    source: Union[str, Path],
    out: Union[str, Path],
    target_paths: Sequence[str],
    assignment: Mapping[str, int],
    *,
    default_bits: int,
    group_size: int,
    calibration: str = "rtn",
    calibration_by_kind: Optional[Mapping[str, str]] = None,
    channel_weights: Optional[Mapping[str, Tensor]] = None,
    clip_factors_out: Optional[Union[str, Path]] = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Write the checkpoint in ``source`` to ``out`` with each decoder linear snapped to its kind's grid.

    ``source`` holds BF16 master weights as ``*.safetensors`` files; ``target_paths`` are the module paths of the
    decoder linears, whose tensors are ``<path>.weight``. Each is replaced by its snapped BF16 weight at its
    kind's bit width (:func:`resolve_bits_by_kind`); every other tensor is written as it was read, and each
    written file is read back and compared byte for byte with what was meant to be in it. Files that are neither
    weights nor training state are copied, and ``snap_report.json`` says what was done.

    A kind takes the calibration ``calibration_by_kind`` gives it, else ``calibration``
    (:func:`resolve_calibration_by_kind`). Under ``mse`` and ``act`` each group's scale is the clipped one of
    :func:`snap_weight_clipped`, and the report carries what that gained over the absmax scale, for each kind
    snapped that way and over those kinds together. ``channel_weights`` maps every target path to the mean squared
    input of its channels: ``act`` searches with them, and with them the report's errors of every layer are also
    given weighted (:func:`measure_snap_error`), whatever its calibration. ``clip_factors_out`` names a file for
    the factor each group of a searched layer took, written only after each such layer snapped again from its
    indices alone gave the same bytes.

    Raises ``ValueError`` when ``out`` is not empty, ``source`` holds no weight file, a target tensor is missing,
    met twice, not 2-D BF16 or off its grid after snapping, ``act`` is asked without ``channel_weights``, a path
    has none, nothing was searched for ``clip_factors_out``, or a file reads back differently.
    """
    source, out = Path(source), Path(out)
    bits_by_kind = resolve_bits_by_kind(assignment, default_bits)
    validate_diagnostic_grid(group_size)
    calibrations = resolve_calibration_by_kind(calibration_by_kind or {}, calibration)
    wanted = {f"{path}.weight": module_kind(path) for path in target_paths}
    unknown = sorted({kind for kind in wanted.values() if kind not in bits_by_kind})
    if unknown:
        raise ValueError(f"target paths of unknown module kinds: {unknown}")
    used = {calibrations[kind] for kind in wanted.values()}
    if channel_weights is None and "act" in used:
        raise ValueError("the act calibration needs channel_weights: the mean squared input of every layer")
    if channel_weights is not None and set(target_paths) - set(channel_weights):
        absent = sorted(set(target_paths) - set(channel_weights))
        raise ValueError(f"channel_weights lacks {len(absent)} decoder linears, e.g. {absent[0]}")
    if clip_factors_out is not None and not used & {*SEARCHED_CALIBRATIONS}:
        raise ValueError("no kind is searched for a clipped scale: there are no clipping factors to write")
    files = sorted(source.glob(f"*{WEIGHT_SUFFIX}"))
    if not files:
        raise ValueError(f"{source} holds no {WEIGHT_SUFFIX} file")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty: a snapped checkpoint is written to a new directory")
    present: set[str] = set()
    for file in files:
        with safe_open(str(file), framework="pt") as handle:
            present.update(handle.keys())
    missing = sorted(set(wanted) - present)
    if missing:
        raise ValueError(f"{len(missing)} decoder linears are in no weight file of {source}, e.g. {missing[0]}")
    out.mkdir(parents=True, exist_ok=True)

    snapped: dict[str, int] = {}
    searched: dict[str, list[dict[str, Any]]] = {}
    errors: dict[str, list[dict[str, float]]] = {}
    factor_indices: dict[str, Tensor] = {}
    digests: dict[str, bytes] = {}
    num_tensors = changed = 0
    for file in files:
        with safe_open(str(file), framework="pt") as handle:
            metadata = handle.metadata()
        tensors = load_file(str(file))
        for key in sorted(set(tensors) & set(wanted)):
            weight = tensors[key]
            if key in snapped:
                raise ValueError(f"{key} is in two weight files")
            if weight.ndim != 2 or weight.dtype != torch.bfloat16:
                found = f"{weight.dtype} {tuple(weight.shape)}"
                raise ValueError(f"{key}: expected a 2-D bfloat16 master weight, got {found}")
            kind, path = wanted[key], key.removesuffix(".weight")
            bits = bits_by_kind[kind]
            master = weight.to(device)
            moments = None if channel_weights is None else channel_weights[path].to(device)
            try:
                snap, statistics = snap_on_grid(master, bits, group_size, calibrations[kind], moments)
                errors.setdefault(kind, []).append(measure_snap_error(master, snap.snapped_weight, moments))
                if statistics is not None and clip_factors_out is not None:
                    indices = clip_factor_indices(master, snap.scales, bits, group_size)
                    again = snap_weight_at_factors(master, bits, group_size, indices)
                    if not _same_bytes(again.snapped_weight, snap.snapped_weight):
                        raise ValueError("its clipping factors do not give the searched snap back")
                    factor_indices[path] = indices.to("cpu")
            except ValueError as error:
                raise ValueError(f"{key}: {error}") from None
            on_grid = snap.snapped_weight.to("cpu")
            if statistics is not None:
                searched.setdefault(kind, []).append(statistics)
            changed += int(not _same_bytes(on_grid, weight))
            raw = on_grid.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            digests[key] = hashlib.sha256(raw).digest()
            tensors[key] = on_grid
            snapped[key] = bits
        save_file(tensors, str(out / file.name), metadata=metadata)
        with safe_open(str(out / file.name), framework="pt") as written:
            if sorted(written.keys()) != sorted(tensors):
                raise ValueError(f"{file.name}: the written file does not hold the tensors of the source file")
            differing = [key for key in tensors if not _same_bytes(written.get_tensor(key), tensors[key])]
        if differing:
            raise ValueError(f"{file.name}: {len(differing)} tensors read back differently, e.g. {differing[0]}")
        num_tensors += len(tensors)

    copied = []
    for path in sorted(source.iterdir()):
        skip = path.suffix in (WEIGHT_SUFFIX, *TRAINING_STATE_SUFFIXES) or path.name == SNAP_REPORT_NAME
        if path.is_file() and not skip:
            shutil.copyfile(path, out / path.name)
            copied.append(path.name)
    layers_by_bits: dict[str, int] = {}
    for bits in snapped.values():
        layers_by_bits[str(bits)] = layers_by_bits.get(str(bits), 0) + 1
    report = {
        "what": "a diagnostic checkpoint: BF16 tensors, each decoder linear snapped to its kind's grid; not packed",
        "source": str(source),
        "default_bits": default_bits,
        "group_size": group_size,
        "calibration": calibration,
        "calibration_by_kind": calibrations,
        "bits_by_kind": bits_by_kind,
        "snapped_layers": len(snapped),
        "layers_by_bits": layers_by_bits,
        "changed_by_snapping": changed,
        "every_snapped_tensor_on_its_grid": True,
        "tensors": num_tensors,
        "tensors_written_as_read": num_tensors - len(snapped),
        "every_file_read_back_identical": True,
        "weight_files": [file.name for file in files],
        "copied_files": copied,
        "snapped_decoder_linear_sha256": named_digest_sha256(digests),
        "snap_error": {
            "weighted_by": None if channel_weights is None else "the mean squared input of each channel",
            "all": summarize_snap_error([layer for kind in TARGET_MODULES for layer in errors.get(kind, [])]),
            "by_kind": {kind: summarize_snap_error(errors[kind]) for kind in TARGET_MODULES if kind in errors},
        },
    }
    if searched:
        merged = {kind: merge_calibration_statistics(parts) for kind, parts in searched.items()}
        report["calibration_search"] = {
            "factors": list(MSE_CLIP_FACTORS),
            "all": summarize_calibration(merge_calibration_statistics(list(merged.values()))),
            "by_kind": {kind: summarize_calibration(merged[kind]) for kind in TARGET_MODULES if kind in merged},
        }
    if clip_factors_out is not None:
        report["clip_factors"] = save_clip_factors(
            clip_factors_out,
            factor_indices,
            {
                "factors": list(MSE_CLIP_FACTORS),
                "group_size": group_size,
                "bits_by_kind": bits_by_kind,
                "calibration_by_kind": calibrations,
                "source": str(source),
                "snapped_decoder_linear_sha256": report["snapped_decoder_linear_sha256"],
            },
        )
    (out / SNAP_REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
