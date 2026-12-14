"""Opt-in hybrid fake quantization of the decoder linears: a fixed affine INT3 grid on some module kinds (gate and
up), the live symmetric grid of ``STEQuantizedLinear`` on the rest.

Both wrappers are the existing ones, unchanged. This module moves the layers of the fixed kinds from one to the
other, and gives the two together one snap digest, one frozen-for-generation form and one gradient count.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import torch
from torch import Tensor, nn

from quantization.affine_ste import (
    AFFINE_GROUP_SIZE,
    AffineSnappedLinear,
    AffineSTEQuantizedLinear,
    snap_affine_weight,
    validate_affine_scales,
    validate_affine_shape,
    validate_affine_zero_points,
)
from quantization.fixed_clip import bf16_bytes_sha256
from quantization.mixed_precision import module_kind, named_digest_sha256
from quantization.ste import SCALE_CLAMP_MIN, SnappedLinear, STEQuantizedLinear, snap_weight

FIXED_AFFINE_KINDS = ("gate_proj", "up_proj")
HYBRID_QUANTIZER_KIND = "fixed_affine_int3_on_gate_up__live_symmetric_elsewhere"


def named_hybrid_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """``(path, layer)`` of every fake-quantized linear of ``model``, of either wrapper, in module order."""
    wrappers = (STEQuantizedLinear, AffineSTEQuantizedLinear)
    return [(name, module) for name, module in model.named_modules() if isinstance(module, wrappers)]


def apply_fixed_affine(
    model: nn.Module,
    scales_by_path: Mapping[str, Tensor],
    zero_points_by_path: Mapping[str, Tensor],
    *,
    kinds: Sequence[str] = FIXED_AFFINE_KINDS,
    group_size: int = AFFINE_GROUP_SIZE,
) -> dict[str, int]:
    """Move the wrapped layers of ``kinds`` to the fixed affine grid of the given scales and zero points.

    Each such ``STEQuantizedLinear`` is replaced by an ``AffineSTEQuantizedLinear`` that adopts its weight and bias
    parameters and holds its scales and zero points as persistent buffers; every other layer is left as it is.
    Raises ``ValueError``, before any layer is replaced, unless the parameters cover exactly the wrapped layers of
    ``kinds`` at their group shapes. Returns the layer count on each grid.
    """
    wrapped = {name: module for name, module in model.named_modules() if isinstance(module, STEQuantizedLinear)}
    chosen = sorted(name for name in wrapped if module_kind(name) in kinds)
    if not chosen or chosen != sorted(scales_by_path) or chosen != sorted(zero_points_by_path):
        raise ValueError(
            f"the model holds {len(chosen)} wrapped layers of {tuple(kinds)}, the affine parameters cover "
            f"{len(scales_by_path)} scale and {len(zero_points_by_path)} zero-point layers: not the same set"
        )
    for name in chosen:
        expected = validate_affine_shape(wrapped[name].weight, group_size)
        validate_affine_scales(scales_by_path[name], expected)
        validate_affine_zero_points(zero_points_by_path[name], expected)
    for name in chosen:
        layer = wrapped[name]
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        replacement = AffineSTEQuantizedLinear(
            layer.weight, scales_by_path[name], zero_points_by_path[name], bias=layer.bias, group_size=group_size
        )
        setattr(parent, leaf, replacement.train(layer.training))
    return {"fixed_affine_layers": len(chosen), "live_symmetric_layers": len(wrapped) - len(chosen)}


def snap_hybrid_layer(layer: nn.Module, device: Optional[str] = None) -> Tensor:
    """The BF16 weight a fake-quantized layer of either wrapper computes with, on ``device`` (its own by default).
    No master weight is moved or changed."""
    if isinstance(layer, AffineSTEQuantizedLinear):
        if device is None:
            return layer.snap_to_grid().snapped_weight
        return snap_affine_weight(
            layer.weight.detach().to(device), layer.affine_scales.detach().to(device),
            layer.affine_zero_points.detach().to(device), layer.group_size,
        ).snapped_weight  # fmt: skip
    if device is None:
        return layer.snap_to_grid().snapped_weight
    factors = layer.group_clip_factors()
    return snap_weight(
        layer.weight.detach().to(device), layer.bits, layer.group_size, layer.scale_clamp_min,
        None if factors is None else factors.to(device), layer.exploratory,
    ).snapped_weight  # fmt: skip


def hybrid_snap_sha256(model: nn.Module, device: Optional[str] = None) -> str:
    """One SHA-256 over the fake-quantized BF16 weight of every wrapped layer of ``model``, keyed ``<path>.weight``:
    the layout of ``fixed_clip.wrapped_snap_sha256``, over both wrappers. Raises ``ValueError`` on a model that
    holds no wrapped layer."""
    layers = named_hybrid_layers(model)
    if not layers:
        raise ValueError("the model holds no fake-quantized linear")
    return named_digest_sha256(
        {f"{name}.weight": bf16_bytes_sha256(snap_hybrid_layer(layer, device)) for name, layer in layers}
    )


def snap_hybrid_masters(
    masters: Mapping[str, Tensor],
    scales_by_path: Mapping[str, Tensor],
    zero_points_by_path: Mapping[str, Tensor],
    *,
    bits: int,
    group_size: int,
    device: str,
    affine_group_size: int = AFFINE_GROUP_SIZE,
) -> tuple[str, dict[str, Tensor]]:
    """``(snap digest, BF16 live-grid scales by key)`` of master weights held as tensors keyed ``<path>.weight``.

    A path with given scales and zero points snaps on that fixed affine grid, every other one on the live symmetric
    grid of ``bits`` and ``group_size``: the digest :func:`hybrid_snap_sha256` gives for a model holding them.
    """
    digests: dict[str, bytes] = {}
    live_scales: dict[str, Tensor] = {}
    for key, master in masters.items():
        path, weight = key.removesuffix(".weight"), master.to(device)
        if path in scales_by_path:
            snapped = snap_affine_weight(
                weight, scales_by_path[path].to(device), zero_points_by_path[path].to(device), affine_group_size
            ).snapped_weight
        else:
            snap = snap_weight(weight, bits, group_size, SCALE_CLAMP_MIN)
            snapped, live_scales[key] = snap.snapped_weight, snap.scales.to(torch.bfloat16).cpu()
        digests[key] = bf16_bytes_sha256(snapped)
    return named_digest_sha256(digests), live_scales


def freeze_hybrid_layers(model: nn.Module) -> int:
    """Replace every fake-quantized layer of ``model`` by a frozen linear on its snapped weight, for generation
    with a key-value cache; returns how many. The outputs are those of the wrapped layer bit for bit."""
    replaced = 0
    with torch.no_grad():
        for name, layer in named_hybrid_layers(model):
            if isinstance(layer, AffineSTEQuantizedLinear):
                frozen: nn.Module = AffineSnappedLinear.from_affine_ste_linear(layer)
            else:
                frozen = SnappedLinear.from_ste_linear(layer)
            parent_name, _, leaf = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, leaf, frozen.to(layer.weight.device))
            replaced += 1
    return replaced


def hybrid_gradient_counts(model: nn.Module) -> dict[str, int]:
    """How many wrapped master weights, of either wrapper, hold a gradient, a finite one and one that is not all
    zero, and how many of those with a non-zero finite gradient sit on the fixed affine grid."""
    layers = [layer for _, layer in named_hybrid_layers(model)]
    reached = [
        layer
        for layer in layers
        if layer.weight.grad is not None
        and bool(torch.isfinite(layer.weight.grad).all())
        and bool(layer.weight.grad.ne(0).any())
    ]
    present = [layer.weight.grad for layer in layers if layer.weight.grad is not None]
    return {
        "wrapped": len(layers),
        "with_gradient": len(present),
        "finite": sum(bool(torch.isfinite(grad).all()) for grad in present),
        "nonzero": sum(bool(grad.ne(0).any()) for grad in present),
        "finite_and_nonzero": len(reached),
        "finite_and_nonzero_on_fixed_affine": sum(isinstance(layer, AffineSTEQuantizedLinear) for layer in reached),
    }


def affine_buffers_equal(
    model: nn.Module, scales_by_path: Mapping[str, Tensor], zero_points_by_path: Mapping[str, Tensor]
) -> dict[str, int]:
    """How many fixed-affine layers of ``model`` hold exactly the given scales and zero points, of how many."""
    layers = [pair for pair in named_hybrid_layers(model) if isinstance(pair[1], AffineSTEQuantizedLinear)]
    equal = sum(
        name in scales_by_path
        and layer.affine_scales.dtype == scales_by_path[name].dtype
        and torch.equal(layer.affine_scales.cpu(), scales_by_path[name].cpu())
        and torch.equal(layer.affine_zero_points.cpu(), zero_points_by_path[name].cpu())
        for name, layer in layers
    )
    return {"fixed_affine_layers": len(layers), "identical_to_given": int(equal)}
