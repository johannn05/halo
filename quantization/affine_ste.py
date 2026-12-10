"""Opt-in trainable 8-level asymmetric uniform W3 quantizer (5c_nosmooth) with fixed calibrated buffers.

Holds frozen per-group BF16 scales and 3-bit integer zero points (g=32, codes in {0..7}, 3.59375 physical bpw)
as persistent module buffers while training BF16 master shadow weights via exact identity STE. Isolated from
``quantization/ste.py`` and ``quantization/fixed_clip.py``; never read by the locked or B1 quantizer paths.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Hashable, Mapping, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from quantization.fixed_clip import SHA256_HEX_LENGTH, bf16_bytes_sha256
from quantization.mixed_precision import file_sha256, named_digest_sha256
from quantization.ste import (
    FROZEN_COMPONENTS,
    FUSED_PROJECTION_PATTERNS,
    MULTIMODAL_COMPONENTS,
    SCALE_BITS,
    SCALE_CLAMP_MIN,
    SCALE_DTYPE,
    TARGET_MODULES,
    write_module_manifest,
)

try:  # Public since torch 2.5; absent on builds without torch.distributed.
    from torch.distributed.tensor import DTensor
except Exception:  # pragma: no cover
    DTensor = None

AFFINE_BITS = 3
AFFINE_Q_MIN = 0
AFFINE_Q_MAX = 7
AFFINE_LEVELS = 8
AFFINE_GROUP_SIZE = 32
AFFINE_ZERO_POINT_BITS = 3
AFFINE_SCALE_BITS = SCALE_BITS
AFFINE_SCALE_DTYPE = SCALE_DTYPE
AFFINE_ZP_DTYPE = torch.int8
AFFINE_PHYSICAL_BPW = AFFINE_BITS + (AFFINE_SCALE_BITS + AFFINE_ZERO_POINT_BITS) / AFFINE_GROUP_SIZE
AFFINE_QUANTIZER_KIND = "affine8_int3_fixed_buffers"
AFFINE_GRID_NAME = "5c_nosmooth"
AFFINE_PARAMS_SCHEMA_VERSION = 1
AFFINE_SCALES_SUFFIX = ".affine_scales"
AFFINE_ZP_SUFFIX = ".affine_zero_points"
AFFINE_METADATA_KEY = "edgethink_affine_params"


@dataclass(frozen=True)
class AffineSnappedWeight:
    """Asymmetric W3 snapshot: int8 codes in {0..7}, BF16 scales, int8 ZPs in {0..7}, and exact BF16 product."""

    codes: Tensor  # int8 [out_features, in_features]
    affine_scales: Tensor  # bfloat16 [out_features, in_features // group_size]
    affine_zero_points: Tensor  # int8 [out_features, in_features // group_size]
    snapped_weight: Tensor  # bfloat16 [out_features, in_features]
    group_size: int = AFFINE_GROUP_SIZE


def _is_dtensor(tensor: Any) -> bool:
    return DTensor is not None and isinstance(tensor, DTensor)


def _reject_dtensor(tensor: Any) -> None:
    if _is_dtensor(tensor):
        raise ValueError(
            "AffineSTEQuantizedLinear with fixed calibrated buffers is single-process: a DTensor weight is refused."
        )


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == SHA256_HEX_LENGTH and all(c in "0123456789abcdef" for c in value)


def validate_affine_shape(weight: Tensor, group_size: int = AFFINE_GROUP_SIZE) -> tuple[int, int]:
    """Return ``(out_features, n_groups)`` for a 2D weight tiling into ``group_size`` along ``dim=1``."""
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size!r}")
    if weight.ndim != 2:
        raise ValueError(f"expected a 2D [out_features, in_features] weight, got shape {tuple(weight.shape)}")
    if weight.shape[1] == 0 or weight.shape[1] % group_size != 0:
        raise ValueError(
            f"in_features={weight.shape[1]} is not divisible by group_size={group_size}; groups must tile dim=1"
        )
    return int(weight.shape[0]), int(weight.shape[1] // group_size)


def validate_affine_scales(
    affine_scales: Tensor,
    expected_shape: tuple[int, int],
    *,
    scale_clamp_min: float = SCALE_CLAMP_MIN,
) -> Tensor:
    """Verify per-group BF16 scales match ``expected_shape``, are finite, and are ``>= scale_clamp_min``."""
    if affine_scales.dtype != AFFINE_SCALE_DTYPE:
        raise ValueError(f"affine_scales must be {AFFINE_SCALE_DTYPE}, got {affine_scales.dtype}")
    if tuple(affine_scales.shape) != tuple(expected_shape):
        raise ValueError(
            f"affine_scales must have shape {tuple(expected_shape)}, got {tuple(affine_scales.shape)}"
        )
    if affine_scales.numel():
        scales_f = affine_scales.detach().to(torch.float32)
        if not bool(torch.isfinite(scales_f).all()):
            raise ValueError("affine_scales contains non-finite (NaN or Inf) values")
        min_val = float(scales_f.min().item())
        if min_val < float(scale_clamp_min):
            raise ValueError(
                f"affine_scales contains value {min_val} below SCALE_CLAMP_MIN={scale_clamp_min}"
            )
    return affine_scales


def validate_affine_zero_points(affine_zero_points: Tensor, expected_shape: tuple[int, int]) -> Tensor:
    """Verify per-group int8 zero points match ``expected_shape`` and lie strictly in ``[0, 7]``."""
    if affine_zero_points.dtype != AFFINE_ZP_DTYPE:
        raise ValueError(f"affine_zero_points must be {AFFINE_ZP_DTYPE}, got {affine_zero_points.dtype}")
    if tuple(affine_zero_points.shape) != tuple(expected_shape):
        raise ValueError(
            f"affine_zero_points must have shape {tuple(expected_shape)}, got {tuple(affine_zero_points.shape)}"
        )
    if affine_zero_points.numel():
        z_min = int(affine_zero_points.min().item())
        z_max = int(affine_zero_points.max().item())
        if z_min < AFFINE_Q_MIN or z_max > AFFINE_Q_MAX:
            raise ValueError(
                f"affine_zero_points must lie in [{AFFINE_Q_MIN}, {AFFINE_Q_MAX}], got [{z_min}, {z_max}]"
            )
    return affine_zero_points


def affine_quantize_to_codes(
    weight: Tensor,
    affine_scales: Tensor,
    affine_zero_points: Tensor,
    group_size: int = AFFINE_GROUP_SIZE,
) -> Tensor:
    """Quantize ``weight`` onto fixed asymmetric grid ``{0..7}`` with round-to-nearest-even rounding.

    Matches ``quantization.w3_representations._encode(..., zero_point='int3', q_min=0, q_max=7)`` bit-for-bit.
    """
    _reject_dtensor(weight)
    expected = validate_affine_shape(weight, group_size)
    validate_affine_scales(affine_scales, expected)
    validate_affine_zero_points(affine_zero_points, expected)
    w_g = weight.detach().to(torch.float32).unflatten(1, (-1, group_size))
    s_f = affine_scales.detach().to(device=weight.device, dtype=torch.float32).unsqueeze(-1)
    z_f = affine_zero_points.detach().to(device=weight.device, dtype=torch.float32).unsqueeze(-1)
    raw = torch.round(w_g / s_f) + z_f
    return raw.clamp(AFFINE_Q_MIN, AFFINE_Q_MAX).to(torch.int8).flatten(1)


def affine_dequantize(
    codes: Tensor,
    affine_scales: Tensor,
    affine_zero_points: Tensor,
    group_size: int = AFFINE_GROUP_SIZE,
) -> Tensor:
    """Dequantize int8 codes ``{0..7}`` to exact BF16 grid values ``(codes - zp) * scale``.

    Matches ``quantization.w3_representations.dequantize_grid(..., zero_point='int3')`` bit-for-bit.
    """
    expected = validate_affine_shape(codes, group_size)
    if codes.dtype != torch.int8:
        raise ValueError(f"codes must be torch.int8, got {codes.dtype}")
    if codes.numel():
        c_min, c_max = int(codes.min().item()), int(codes.max().item())
        if c_min < AFFINE_Q_MIN or c_max > AFFINE_Q_MAX:
            raise ValueError(f"codes must lie in [{AFFINE_Q_MIN}, {AFFINE_Q_MAX}], got [{c_min}, {c_max}]")
    validate_affine_scales(affine_scales, expected)
    validate_affine_zero_points(affine_zero_points, expected)
    codes_g = codes.unflatten(1, (-1, group_size)).to(torch.int16)
    zp_g = affine_zero_points.to(device=codes.device, dtype=torch.int16).unsqueeze(-1)
    scale_g = affine_scales.to(device=codes.device, dtype=torch.bfloat16).unsqueeze(-1)
    return ((codes_g - zp_g).to(torch.bfloat16) * scale_g).flatten(1)


class GroupAffineQuantizeSTE(torch.autograd.Function):
    """Exact BF16 asymmetric fake-quantization forward with exact identity STE backward on master weight.

    Returns ``w_hat`` directly (never ``w + (w_hat - w).detach()``) so BF16 outputs lie bit-for-bit on the
    asymmetric grid. Incoming gradients pass unchanged to ``weight`` (interior and clipped elements alike), and
    gradients to ``affine_scales`` and ``affine_zero_points`` are ``None``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        weight: Tensor,
        affine_scales: Tensor,
        affine_zero_points: Tensor,
        group_size: int = AFFINE_GROUP_SIZE,
    ) -> Tensor:
        codes = affine_quantize_to_codes(weight, affine_scales, affine_zero_points, group_size)
        w_hat = affine_dequantize(codes, affine_scales, affine_zero_points, group_size)
        if weight.dtype == torch.bfloat16:
            return w_hat
        return w_hat.to(weight.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor):
        return grad_output, None, None, None


def affine_ste_quantize(
    weight: Tensor,
    affine_scales: Tensor,
    affine_zero_points: Tensor,
    group_size: int = AFFINE_GROUP_SIZE,
) -> Tensor:
    """Functional entry point for :class:`GroupAffineQuantizeSTE`."""
    _reject_dtensor(weight)
    return GroupAffineQuantizeSTE.apply(weight, affine_scales, affine_zero_points, group_size)


def snap_affine_weight(
    weight: Tensor,
    affine_scales: Tensor,
    affine_zero_points: Tensor,
    group_size: int = AFFINE_GROUP_SIZE,
) -> AffineSnappedWeight:
    """Snap ``weight`` onto fixed calibrated ``(affine_scales, affine_zero_points)`` without mutating ``weight``."""
    _reject_dtensor(weight)
    with torch.no_grad():
        codes = affine_quantize_to_codes(weight, affine_scales, affine_zero_points, group_size)
        snapped = affine_dequantize(codes, affine_scales, affine_zero_points, group_size)
    return AffineSnappedWeight(
        codes=codes,
        affine_scales=affine_scales.detach().clone(),
        affine_zero_points=affine_zero_points.detach().clone(),
        snapped_weight=snapped,
        group_size=int(group_size),
    )


def verify_affine_on_grid(snap: AffineSnappedWeight) -> None:
    """Raise ``ValueError`` if codes, scales, ZPs, or ``snapped_weight`` deviate from the exact BF16 grid."""
    expected = validate_affine_shape(snap.codes, snap.group_size)
    validate_affine_scales(snap.affine_scales, expected)
    validate_affine_zero_points(snap.affine_zero_points, expected)
    rebuilt = affine_dequantize(snap.codes, snap.affine_scales, snap.affine_zero_points, snap.group_size)
    if snap.snapped_weight.dtype != torch.bfloat16 or not torch.equal(rebuilt, snap.snapped_weight):
        raise ValueError("snapped_weight does not match affine_dequantize(codes, affine_scales, affine_zero_points)")


class AffineSTEQuantizedLinear(nn.Module):
    """Linear layer with trainable BF16 master shadow weight and fixed persistent ``5c_nosmooth`` buffers.

    ``affine_scales`` (BF16) and ``affine_zero_points`` (int8 in ``{0..7}``) are registered as persistent
    non-trainable buffers (``requires_grad=False``) so every HF checkpoint stores ``(weight, affine_scales,
    affine_zero_points)`` automatically without re-calibration or scale/ZP drift.
    """

    def __init__(
        self,
        weight: Tensor,
        affine_scales: Tensor,
        affine_zero_points: Tensor,
        bias: Tensor | None = None,
        group_size: int = AFFINE_GROUP_SIZE,
    ) -> None:
        super().__init__()
        _reject_dtensor(weight)
        expected = validate_affine_shape(weight, group_size)
        validate_affine_scales(affine_scales, expected)
        validate_affine_zero_points(affine_zero_points, expected)
        self.weight = weight if isinstance(weight, nn.Parameter) else nn.Parameter(weight)
        if bias is None or isinstance(bias, nn.Parameter):
            self.bias = bias
        else:
            self.bias = nn.Parameter(bias)
        self.group_size = int(group_size)
        self.register_buffer(
            "affine_scales",
            affine_scales.detach().to(device=self.weight.device, dtype=AFFINE_SCALE_DTYPE).clone(),
            persistent=True,
        )
        self.register_buffer(
            "affine_zero_points",
            affine_zero_points.detach().to(device=self.weight.device, dtype=AFFINE_ZP_DTYPE).clone(),
            persistent=True,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        affine_scales: Tensor,
        affine_zero_points: Tensor,
        group_size: int = AFFINE_GROUP_SIZE,
    ) -> "AffineSTEQuantizedLinear":
        """Wrap ``linear``, adopting its ``weight`` and ``bias`` parameters without copying master weights."""
        return cls(
            linear.weight,
            affine_scales=affine_scales,
            affine_zero_points=affine_zero_points,
            bias=linear.bias,
            group_size=group_size,
        )

    @property
    def in_features(self) -> int:
        return int(self.weight.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.weight.shape[0])

    def quantized_weight(self) -> Tensor:
        return affine_ste_quantize(self.weight, self.affine_scales, self.affine_zero_points, self.group_size)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.quantized_weight(), self.bias)

    def snap_to_grid(self) -> AffineSnappedWeight:
        return snap_affine_weight(self.weight, self.affine_scales, self.affine_zero_points, self.group_size)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, grid={AFFINE_GRID_NAME}, group_size={self.group_size}, "
            f"bpw={AFFINE_PHYSICAL_BPW:.5f}"
        )


class AffineSnappedLinear(nn.Module):
    """Frozen linear layer running directly on stored snapped BF16 weights for fast KV-cached generation."""

    def __init__(self, snapshot: AffineSnappedWeight, bias: Tensor | None = None) -> None:
        super().__init__()
        verify_affine_on_grid(snapshot)
        self.group_size = int(snapshot.group_size)
        self.register_buffer("codes", snapshot.codes.detach().clone())
        self.register_buffer("affine_scales", snapshot.affine_scales.detach().clone())
        self.register_buffer("affine_zero_points", snapshot.affine_zero_points.detach().clone())
        self.register_buffer("snapped_weight", snapshot.snapped_weight.detach().clone())
        self.register_buffer("bias", None if bias is None else bias.detach().clone())

    @classmethod
    def from_affine_ste_linear(cls, layer: AffineSTEQuantizedLinear) -> "AffineSnappedLinear":
        return cls(layer.snap_to_grid(), layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.snapped_weight, self.bias)


# ---------------------------------------------------------------------------
# Module manifest and wrapping (group_size=32 compatible without touching ste.py)
# ---------------------------------------------------------------------------


def _param_storage_key(param: Tensor) -> Hashable:
    if param.device.type == "meta":
        return ("meta", id(param))
    return ("ptr", param.untyped_storage().data_ptr(), param.storage_offset(), tuple(param.shape))


def _frozen_component(path_parts: Sequence[str], frozen_components: Sequence[str]) -> Optional[str]:
    for component in frozen_components:
        if component == "norms":
            if any("norm" in part.lower() for part in path_parts):
                return component
        elif component in path_parts:
            return component
    return None


def _under_prefix(path: str, prefixes: Sequence[str]) -> bool:
    return any(path == prefix or path.startswith(prefix + ".") for prefix in prefixes)


def build_affine_module_manifest(
    model: nn.Module,
    *,
    group_size: int = AFFINE_GROUP_SIZE,
    target_modules: Sequence[str] = TARGET_MODULES,
    frozen_components: Sequence[str] = FROZEN_COMPONENTS,
    multimodal_components: Sequence[str] = MULTIMODAL_COMPONENTS,
    fused_patterns: Sequence[str] = FUSED_PROJECTION_PATTERNS,
    allowed_target_prefixes: Optional[Sequence[str]] = ("model.language_model",),
) -> dict[str, Any]:
    """Inspect ``model`` for asymmetric W3 ``group_size`` targets (mirrors ``ste.build_module_manifest``)."""
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size!r}")
    if isinstance(allowed_target_prefixes, str):
        raise TypeError("allowed_target_prefixes must be a sequence of path prefixes, not a string")
    if allowed_target_prefixes is not None:
        allowed_target_prefixes = tuple(allowed_target_prefixes)
        if not allowed_target_prefixes or any(not prefix for prefix in allowed_target_prefixes):
            raise ValueError("allowed_target_prefixes must hold at least one non-empty prefix")

    owners: dict[Hashable, list[str]] = {}
    for path, module in model.named_modules():
        for param_name, param in module._parameters.items():
            if param is None or param.numel() == 0:
                continue
            ref = f"{path}.{param_name}" if path else param_name
            owners.setdefault(_param_storage_key(param), []).append(ref)

    modules: list[dict[str, Any]] = []
    totals = {"decoder_linear": 0, "text_frozen": 0, "multimodal_frozen": 0}
    counted_storage: set[Hashable] = set()
    violations: list[str] = []
    fused_paths: list[str] = []

    for path, module in model.named_modules():
        params = {k: p for k, p in module._parameters.items() if p is not None}
        if not params:
            continue
        parts = path.split(".") if path else []
        leaf = parts[-1] if parts else ""
        weight = params.get("weight")

        frozen_by = _frozen_component(parts, frozen_components)
        fused = any(pattern in leaf for pattern in fused_patterns)
        is_target = isinstance(module, nn.Linear) and leaf in target_modules
        in_scope = allowed_target_prefixes is None or _under_prefix(path, allowed_target_prefixes)
        quantized = is_target and frozen_by is None and not fused and in_scope
        if quantized:
            frozen_reason = None
        elif frozen_by is not None:
            frozen_reason = f"frozen_component:{frozen_by}"
        elif fused:
            frozen_reason = "fused_projection"
        elif is_target and not in_scope:
            frozen_reason = "outside_allowed_target_prefixes"
        else:
            frozen_reason = "not_a_target"

        is_multimodal = any(component in parts for component in multimodal_components)
        if quantized:
            component = "decoder_linear"
        elif is_multimodal:
            component = "multimodal_frozen"
        else:
            component = "text_frozen"

        group_divisible = None
        if weight is not None and weight.ndim == 2:
            group_divisible = weight.shape[1] % group_size == 0

        tied_with: list[str] = []
        for param_name, param in params.items():
            if param.numel() == 0:
                continue
            ref = f"{path}.{param_name}" if path else param_name
            key = _param_storage_key(param)
            tied_with.extend(other for other in owners[key] if other != ref)
            if key in counted_storage:
                continue
            counted_storage.add(key)
            if quantized and param_name != "weight":
                totals["text_frozen"] += param.numel()
            else:
                totals[component] += param.numel()
        tied_with = sorted(set(tied_with))

        if fused:
            fused_paths.append(path)
            violations.append(f"{path}: fused projection cannot be quantized per-projection")
        if quantized and not group_divisible:
            violations.append(
                f"{path}: in_features={weight.shape[1]} not divisible by group_size={group_size}"
            )
        if quantized and tied_with:
            violations.append(f"{path}: quantized weight shares storage with {tied_with}")

        modules.append(
            {
                "path": path,
                "class_name": type(module).__name__,
                "weight_shape": None if weight is None else list(weight.shape),
                "param_count": sum(p.numel() for p in params.values()),
                "has_bias": params.get("bias") is not None,
                "requires_grad": any(p.requires_grad for p in params.values()),
                "trainable": quantized,
                "quantized": quantized,
                "component": component,
                "frozen_reason": frozen_reason,
                "group_divisible": group_divisible,
                "tied_with": tied_with,
                "fused_projection": fused,
            }
        )

    tied_groups = sorted(sorted(refs) for refs in owners.values() if len(refs) > 1)
    return {
        "group_size": group_size,
        "grid": AFFINE_GRID_NAME,
        "target_modules": list(target_modules),
        "frozen_components": list(frozen_components),
        "allowed_target_prefixes": None if allowed_target_prefixes is None else list(allowed_target_prefixes),
        "modules": modules,
        "summary": {
            "num_modules": len(modules),
            "num_quantized_modules": sum(m["quantized"] for m in modules),
            "total_params": sum(totals.values()),
            "decoder_linear_params": totals["decoder_linear"],
            "text_frozen_params": totals["text_frozen"],
            "multimodal_frozen_params": totals["multimodal_frozen"],
            "tied_groups": tied_groups,
            "fused_projections": fused_paths,
            "violations": violations,
        },
    }


def wrap_decoder_linears_affine(
    model: nn.Module,
    scales_by_path: Mapping[str, Tensor],
    zero_points_by_path: Mapping[str, Tensor],
    *,
    group_size: int = AFFINE_GROUP_SIZE,
    allowed_target_prefixes: Optional[Sequence[str]] = ("model.language_model",),
    freeze_non_targets: bool = True,
    manifest_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Replace every target ``nn.Linear`` in ``model`` with :class:`AffineSTEQuantizedLinear`.

    Validates the manifest, every target's ``affine_scales`` and ``affine_zero_points``, and rejects instance-level
    shadowed ``forward`` attributes before mutating any module. Freezes all non-target parameters and biases.
    """
    manifest = build_affine_module_manifest(
        model, group_size=group_size, allowed_target_prefixes=allowed_target_prefixes
    )
    violations = manifest["summary"]["violations"]
    if violations:
        raise ValueError(
            f"module manifest has {len(violations)} violation(s); nothing was wrapped:\n  " + "\n  ".join(violations)
        )
    targets = [entry["path"] for entry in manifest["modules"] if entry["quantized"]]
    if not targets:
        raise ValueError("module manifest lists no quantization target; nothing was wrapped")

    missing_scales = sorted(set(targets) - set(scales_by_path))
    extra_scales = sorted(set(scales_by_path) - set(targets))
    missing_zps = sorted(set(targets) - set(zero_points_by_path))
    extra_zps = sorted(set(zero_points_by_path) - set(targets))
    if missing_scales or extra_scales or missing_zps or extra_zps:
        raise ValueError(
            f"calibrated affine buffers do not match the {len(targets)} model targets: "
            f"missing_scales={missing_scales[:3]} extra_scales={extra_scales[:3]} "
            f"missing_zps={missing_zps[:3]} extra_zps={extra_zps[:3]}"
        )

    resolved: list[tuple[nn.Module, str, nn.Linear, str]] = []
    shadowed: list[str] = []
    for path in targets:
        parent_path, _, leaf = path.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        linear = getattr(parent, leaf)
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"{path}: expected nn.Linear, found {type(linear).__name__}")
        instance_forward = vars(linear).get("forward")
        if instance_forward is not None:
            shadowed.append(f"{path} ({getattr(instance_forward, '__qualname__', instance_forward)!r})")
        expected = validate_affine_shape(linear.weight, group_size)
        validate_affine_scales(scales_by_path[path], expected)
        validate_affine_zero_points(zero_points_by_path[path], expected)
        resolved.append((parent, leaf, linear, path))
    if shadowed:
        raise TypeError(
            f"{len(shadowed)} target(s) carry an instance-level forward shadowing class forward:\n  "
            + "\n  ".join(shadowed)
        )

    wrapped: list[AffineSTEQuantizedLinear] = []
    for parent, leaf, linear, path in resolved:
        layer = AffineSTEQuantizedLinear.from_linear(
            linear,
            affine_scales=scales_by_path[path],
            affine_zero_points=zero_points_by_path[path],
            group_size=group_size,
        )
        setattr(parent, leaf, layer)
        wrapped.append(layer)

    if freeze_non_targets:
        for param in model.parameters():
            param.requires_grad_(False)
        for layer in wrapped:
            layer.weight.requires_grad_(True)
            if layer.bias is not None:
                layer.bias.requires_grad_(False)

    manifest["wrap"] = {
        "quantizer_kind": AFFINE_QUANTIZER_KIND,
        "grid": AFFINE_GRID_NAME,
        "bits": AFFINE_BITS,
        "levels": AFFINE_LEVELS,
        "group_size": group_size,
        "physical_bpw": AFFINE_PHYSICAL_BPW,
        "num_wrapped_modules": len(wrapped),
        "wrapped_paths": targets,
        "freeze_non_targets": freeze_non_targets,
        "num_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    if manifest_path is not None:
        write_module_manifest(manifest, manifest_path)
    return manifest


# ---------------------------------------------------------------------------
# Calibrated parameter persistence, digests, sidecar binding, and export
# ---------------------------------------------------------------------------


def save_affine_params(
    path: Union[str, Path],
    scales_by_path: Mapping[str, Tensor],
    zero_points_by_path: Mapping[str, Tensor],
    *,
    metadata: Mapping[str, Any],
    group_size: int = AFFINE_GROUP_SIZE,
) -> dict[str, Any]:
    """Write calibrated ``affine_scales`` (BF16) and ``affine_zero_points`` (int8) to one immutable safetensors."""
    if sorted(scales_by_path) != sorted(zero_points_by_path) or not scales_by_path:
        raise ValueError("scales_by_path and zero_points_by_path must be non-empty and hold identical layer keys")
    tensors: dict[str, Tensor] = {}
    shapes: dict[str, bytes] = {}
    total_groups = 0
    for name in sorted(scales_by_path):
        sc = scales_by_path[name].detach().to("cpu").contiguous()
        zp = zero_points_by_path[name].detach().to("cpu").contiguous()
        if sc.ndim != 2:
            raise ValueError(f"{name}: expected 2D scale tensor, got shape {tuple(sc.shape)}")
        expected = (int(sc.shape[0]), int(sc.shape[1]))
        validate_affine_scales(sc, expected)
        validate_affine_zero_points(zp, expected)
        tensors[f"{name}{AFFINE_SCALES_SUFFIX}"] = sc
        tensors[f"{name}{AFFINE_ZP_SUFFIX}"] = zp
        shapes[name] = hashlib.sha256(repr(expected).encode("utf-8")).digest()
        total_groups += int(sc.numel())

    header_meta = {
        "schema_version": AFFINE_PARAMS_SCHEMA_VERSION,
        "quantizer_kind": AFFINE_QUANTIZER_KIND,
        "grid": AFFINE_GRID_NAME,
        "group_size": int(group_size),
        "layers": len(scales_by_path),
        "groups": total_groups,
        "tensor_names_and_shapes_sha256": named_digest_sha256(shapes),
        **dict(metadata),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(target), metadata={AFFINE_METADATA_KEY: json.dumps(header_meta, sort_keys=True)})
    digest = file_sha256(target)
    return {
        "file": str(target),
        "sha256": digest,
        "bytes": target.stat().st_size,
        "layers": len(scales_by_path),
        "groups": total_groups,
        "tensor_names_and_shapes_sha256": header_meta["tensor_names_and_shapes_sha256"],
        "metadata": header_meta,
    }


def load_affine_params(
    path: Union[str, Path],
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Any]]:
    """Read and validate calibrated ``(scales_by_path, zero_points_by_path, metadata)`` from ``path``."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"calibrated affine params file does not exist: {target}")
    with safe_open(str(target), framework="pt") as handle:
        raw_meta = handle.metadata() or {}
    if AFFINE_METADATA_KEY not in raw_meta:
        raise ValueError(f"{target} does not carry {AFFINE_METADATA_KEY!r} metadata")
    metadata = json.loads(raw_meta[AFFINE_METADATA_KEY])
    loaded = load_file(str(target))
    scales_by_path: dict[str, Tensor] = {}
    zero_points_by_path: dict[str, Tensor] = {}
    for key, tensor in loaded.items():
        if key.endswith(AFFINE_SCALES_SUFFIX):
            scales_by_path[key.removesuffix(AFFINE_SCALES_SUFFIX)] = tensor
        elif key.endswith(AFFINE_ZP_SUFFIX):
            zero_points_by_path[key.removesuffix(AFFINE_ZP_SUFFIX)] = tensor
        else:
            raise ValueError(f"{target}: unexpected tensor key {key!r}")
    if sorted(scales_by_path) != sorted(zero_points_by_path) or not scales_by_path:
        raise ValueError(f"{target}: mismatched or empty affine_scales / affine_zero_points keys")
    for name in sorted(scales_by_path):
        sc = scales_by_path[name]
        zp = zero_points_by_path[name]
        if sc.ndim != 2:
            raise ValueError(f"{target}: {name} scale must be 2D, got {tuple(sc.shape)}")
        expected = (int(sc.shape[0]), int(sc.shape[1]))
        validate_affine_scales(sc, expected)
        validate_affine_zero_points(zp, expected)
    return scales_by_path, zero_points_by_path, metadata


def verify_affine_params(
    path: Union[str, Path],
    expected_sha256: str,
    expected_shapes: Mapping[str, tuple[int, int]],
    *,
    group_size: int = AFFINE_GROUP_SIZE,
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Any]]:
    """Verify ``path`` SHA-256, schema, group_size, and exact per-layer shapes; return ``(scales, zps, binding)``."""
    if not _is_sha256(expected_sha256):
        raise ValueError(f"expected_sha256 must be 64 lowercase hex chars, got {expected_sha256!r}")
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"calibrated affine params file missing: {target}")
    actual_sha = file_sha256(target)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"{target}: SHA-256 mismatch ({actual_sha} != expected {expected_sha256}); "
            "refusing to quantize under unverified calibration buffers"
        )
    scales_by_path, zero_points_by_path, metadata = load_affine_params(target)
    if int(metadata.get("group_size", -1)) != int(group_size):
        raise ValueError(f"{target}: group_size={metadata.get('group_size')!r}, expected {group_size}")
    if metadata.get("grid") != AFFINE_GRID_NAME:
        raise ValueError(f"{target}: grid={metadata.get('grid')!r}, expected {AFFINE_GRID_NAME!r}")
    if sorted(scales_by_path) != sorted(expected_shapes):
        absent = sorted(set(expected_shapes) - set(scales_by_path))
        extra = sorted(set(scales_by_path) - set(expected_shapes))
        raise ValueError(
            f"{target}: layer set mismatch (absent={absent[:3]}, extra={extra[:3]})"
        )
    shapes_digests: dict[str, bytes] = {}
    for name, expected in expected_shapes.items():
        validate_affine_scales(scales_by_path[name], expected)
        validate_affine_zero_points(zero_points_by_path[name], expected)
        shapes_digests[name] = hashlib.sha256(repr(tuple(expected)).encode("utf-8")).digest()
    binding = {
        "file": str(target),
        "sha256": actual_sha,
        "bytes": target.stat().st_size,
        "layers": len(scales_by_path),
        "groups": sum(int(t.numel()) for t in scales_by_path.values()),
        "tensor_names_and_shapes_sha256": named_digest_sha256(shapes_digests),
        "source_master_sha256": metadata.get("source_master_sha256"),
        "moments_sha256": metadata.get("moments_sha256"),
        "reference_snapped_decoder_linear_sha256": metadata.get("reference_snapped_decoder_linear_sha256"),
    }
    return scales_by_path, zero_points_by_path, binding


def build_affine_quantizer_binding(
    *,
    params_binding: Mapping[str, Any],
    start_checkpoint: str,
    start_snap_sha256: str,
    wrapped_layers: int,
    allowed_target_prefixes: Sequence[str] = ("model.language_model",),
    group_size: int = AFFINE_GROUP_SIZE,
) -> dict[str, Any]:
    """Canonical sidecar ``quantizer`` block binding a run to immutable ``affine_params`` and start snap."""
    if not _is_sha256(start_snap_sha256):
        raise ValueError(f"start_snap_sha256 must be 64 lowercase hex chars, got {start_snap_sha256!r}")
    return {
        "quantizer_kind": AFFINE_QUANTIZER_KIND,
        "grid": AFFINE_GRID_NAME,
        "bits": AFFINE_BITS,
        "levels": AFFINE_LEVELS,
        "q_min": AFFINE_Q_MIN,
        "q_max": AFFINE_Q_MAX,
        "group_size": int(group_size),
        "zero_point": "int3",
        "physical_bpw": AFFINE_PHYSICAL_BPW,
        "scales_trainable": False,
        "zero_points_trainable": False,
        "scale_dtype": str(AFFINE_SCALE_DTYPE).removeprefix("torch."),
        "scale_clamp_min": SCALE_CLAMP_MIN,
        "allowed_target_prefixes": list(allowed_target_prefixes),
        "expected_wrapped_linears": int(wrapped_layers),
        "start_checkpoint": str(start_checkpoint),
        "start_snap_sha256": str(start_snap_sha256),
        "affine_params": {
            "sha256": str(params_binding["sha256"]),
            "bytes": int(params_binding["bytes"]),
            "layers": int(params_binding["layers"]),
            "groups": int(params_binding["groups"]),
            "tensor_names_and_shapes_sha256": str(params_binding["tensor_names_and_shapes_sha256"]),
            "source_master_sha256": params_binding.get("source_master_sha256"),
            "moments_sha256": params_binding.get("moments_sha256"),
            "reference_snapped_decoder_linear_sha256": params_binding.get("reference_snapped_decoder_linear_sha256"),
        },
    }


def verify_affine_sidecar_binding(
    recorded: Mapping[str, Any], expected: Mapping[str, Any], where: str
) -> None:
    """Raise ``ValueError`` if ``recorded`` sidecar quantizer differs from ``expected`` on any field."""
    keys = sorted(set(recorded) | set(expected))
    differing = [key for key in keys if recorded.get(key, "<absent>") != expected.get(key, "<absent>")]
    if differing:
        raise ValueError(
            f"{where} records a different affine quantizer binding; differing keys: {differing}. "
            "A checkpoint may only be resumed or exported under its exact SHA-bound affine_params."
        )


def wrapped_affine_snap_sha256(model: nn.Module, device: Optional[str] = None) -> str:
    """Deterministic SHA-256 over snapped BF16 weights of every :class:`AffineSTEQuantizedLinear` layer.

    Matches ``w3_rep_screen.build_candidate`` and ``fixed_clip.wrapped_snap_sha256`` digest layout.
    """
    digests: dict[str, bytes] = {}
    for name, layer in model.named_modules():
        if not isinstance(layer, AffineSTEQuantizedLinear):
            continue
        if device is None:
            snap = layer.snap_to_grid()
        else:
            snap = snap_affine_weight(
                layer.weight.detach().to(device),
                layer.affine_scales.detach().to(device),
                layer.affine_zero_points.detach().to(device),
                layer.group_size,
            )
        digests[f"{name}.weight"] = bf16_bytes_sha256(snap.snapped_weight)
    if not digests:
        raise ValueError("model holds no AffineSTEQuantizedLinear layers")
    return named_digest_sha256(digests)


def verify_checkpoint_buffers_unchanged(
    checkpoint_dir: Union[str, Path],
    scales_by_path: Mapping[str, Tensor],
    zero_points_by_path: Mapping[str, Tensor],
) -> dict[str, Any]:
    """Verify stored ``*.affine_scales`` and ``*.affine_zero_points`` in a saved HF checkpoint match calibrated tensors."""
    directory = Path(checkpoint_dir)
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors files found in {directory}")
    found_scales: dict[str, Tensor] = {}
    found_zps: dict[str, Tensor] = {}
    for file in files:
        with safe_open(str(file), framework="pt") as handle:
            for key in handle.keys():
                if key.endswith(AFFINE_SCALES_SUFFIX):
                    found_scales[key.removesuffix(AFFINE_SCALES_SUFFIX)] = handle.get_tensor(key)
                elif key.endswith(AFFINE_ZP_SUFFIX):
                    found_zps[key.removesuffix(AFFINE_ZP_SUFFIX)] = handle.get_tensor(key)
    if sorted(found_scales) != sorted(scales_by_path) or sorted(found_zps) != sorted(zero_points_by_path):
        raise ValueError(
            f"{directory}: stored buffer layer keys do not match calibrated affine_params "
            f"(scales={len(found_scales)}/{len(scales_by_path)}, zps={len(found_zps)}/{len(zero_points_by_path)})"
        )
    scale_mismatches: list[str] = []
    zp_mismatches: list[str] = []
    for name in sorted(scales_by_path):
        if not torch.equal(found_scales[name].cpu(), scales_by_path[name].cpu()):
            scale_mismatches.append(name)
        if not torch.equal(found_zps[name].cpu(), zero_points_by_path[name].cpu()):
            zp_mismatches.append(name)
    if scale_mismatches or zp_mismatches:
        raise ValueError(
            f"{directory}: affine buffer drift detected (scales={scale_mismatches[:3]}, zps={zp_mismatches[:3]})"
        )
    return {
        "layers_verified": len(scales_by_path),
        "scales_identical": True,
        "zero_points_identical": True,
    }
