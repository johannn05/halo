"""Group-wise symmetric uniform weight quantization with an identity STE.

This module is the reference implementation of the quantizer contract in
``docs/preregistration.md`` section 2 and ``configs/protocol.yaml``:

* Weights are 2D ``[out_features, in_features]`` and are grouped along
  ``dim=1`` in blocks of ``group_size`` columns. Every group lives inside a
  single row, so row-sharding (FSDP2 ``Shard(0)``) never splits a group.
* Each group gets a dynamic absmax scale, computed in float32, clamped below,
  detached, and stored in bfloat16.
* Codes are signed integers in ``[-q_max, q_max]`` with
  ``q_max = 2**(bits - 1) - 1`` and round-to-nearest-even rounding. Zero is
  always representable.
* The backward pass is an exact identity: the gradient with respect to the
  master weight equals the gradient with respect to the quantized weight.

Terminology used throughout:

``master shadow weights``
    The trainable full-precision (BF16) parameters that sit behind fake
    quantization. The optimizer updates these.
``snapped weights``
    ``codes * scales`` materialised in BF16. They lie exactly on the
    quantization grid and are what a rollout or deployment engine loads.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Hashable, Mapping, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:  # Public since torch 2.5. A build without torch.distributed simply never produces one.
    from torch.distributed.tensor import DTensor
except Exception:  # pragma: no cover - depends on the torch build
    DTensor = None

SUPPORTED_BITS = (3, 4)
SUPPORTED_GROUP_SIZES = (128, 64)
EXPLORATORY_GROUP_SIZES = (32,)  # accepted only where a caller passes exploratory=True; never the locked grid
DEFAULT_BITS = 3
DEFAULT_GROUP_SIZE = 128
SCALE_CLAMP_MIN = 1e-8
SCALE_DTYPE = torch.bfloat16
SCALE_BITS = 16
FROZEN_PARAM_BITS = 16

TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
FROZEN_COMPONENTS = (
    "vision_tower",
    "audio_tower",
    "embed_tokens",
    "per_layer_embeddings",
    "norms",
    "lm_head",
)
MULTIMODAL_COMPONENTS = ("vision_tower", "audio_tower")
FUSED_PROJECTION_PATTERNS = ("qkv_proj", "gate_up_proj")

CHECKPOINT_FORMATS = (
    "master_shadow_bf16",
    "snapped_w3_grid_bf16",
    "packed_w3",
    "w4_container_w3_codes",
)

_SNAPPED_CHECKPOINT_VERSION = 1


# ---------------------------------------------------------------------------
# Core quantizer
# ---------------------------------------------------------------------------


def quantization_levels(bits: int) -> tuple[int, int]:
    """Return ``(q_min, q_max)`` for a symmetric signed grid of ``bits`` bits."""
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS}, got {bits!r}")
    q_max = 2 ** (bits - 1) - 1
    return -q_max, q_max


def _check_group_size(group_size: int, exploratory: bool = False) -> None:
    allowed = (*SUPPORTED_GROUP_SIZES, *EXPLORATORY_GROUP_SIZES) if exploratory else SUPPORTED_GROUP_SIZES
    if group_size not in allowed:
        raise ValueError(
            f"group_size must be one of {allowed}, got {group_size!r}"
        )


def _check_weight(weight: Tensor, group_size: int, exploratory: bool = False) -> None:
    _check_group_size(group_size, exploratory)
    if weight.ndim != 2:
        raise AssertionError(
            "expected a 2D [out_features, in_features] weight, "
            f"got shape {tuple(weight.shape)}"
        )
    if weight.shape[1] % group_size != 0:
        raise AssertionError(
            f"in_features={weight.shape[1]} is not divisible by "
            f"group_size={group_size}; groups must tile dim=1 exactly"
        )


def expand_group_scales(scales: Tensor, group_size: int) -> Tensor:
    """Broadcast per-group scales ``[out, n_groups]`` to ``[out, in_features]``."""
    return scales.repeat_interleave(group_size, dim=1)


def _check_clip_factors(clip_factors: Tensor, weight: Tensor, group_size: int) -> None:
    expected = (weight.shape[0], weight.shape[1] // group_size)
    if clip_factors.dtype != torch.float32 or tuple(clip_factors.shape) != expected:
        raise ValueError(
            f"clip_factors must be float32 of shape {expected} (one per group), "
            f"got {clip_factors.dtype} {tuple(clip_factors.shape)}"
        )


def compute_group_scales(
    weight: Tensor,
    bits: int = DEFAULT_BITS,
    group_size: int = DEFAULT_GROUP_SIZE,
    scale_clamp_min: float = SCALE_CLAMP_MIN,
    clip_factors: Optional[Tensor] = None,
    exploratory: bool = False,
) -> Tensor:
    """Per-group absmax scales, shape ``[out_features, in_features // group_size]``.

    Computed in float32, clamped below at ``scale_clamp_min``, detached from
    the graph and stored in bfloat16.

    ``clip_factors`` (exploratory, float32, one per group) multiplies each
    group's absmax before the division: a fixed fraction of the live absmax.
    It is read detached, like the weight. ``exploratory`` also admits
    ``EXPLORATORY_GROUP_SIZES``. With neither, this is the locked scale.
    """
    _, q_max = quantization_levels(bits)
    _check_weight(weight, group_size, exploratory)
    w = weight.detach().to(torch.float32)
    absmax = w.abs().unflatten(1, (-1, group_size)).amax(dim=-1)
    if clip_factors is not None:
        _check_clip_factors(clip_factors, weight, group_size)
        absmax = absmax * clip_factors.detach()
    return (absmax / q_max).clamp_min(scale_clamp_min).to(SCALE_DTYPE)


def quantize_to_codes(
    weight: Tensor,
    bits: int = DEFAULT_BITS,
    group_size: int = DEFAULT_GROUP_SIZE,
    scale_clamp_min: float = SCALE_CLAMP_MIN,
    clip_factors: Optional[Tensor] = None,
    exploratory: bool = False,
) -> tuple[Tensor, Tensor]:
    """Quantize ``weight`` to integer codes and per-group scales.

    Returns ``(codes, scales)`` with ``codes`` int8 of the same shape as
    ``weight`` and ``scales`` bfloat16 of shape ``[out, in // group_size]``.
    The division uses the stored bfloat16 scale (upcast to float32), so the
    codes are consistent with the scale that is actually saved.
    ``clip_factors`` and ``exploratory`` are those of
    :func:`compute_group_scales`; a weight beyond a clipped scale's range
    takes the outermost code.
    """
    q_min, q_max = quantization_levels(bits)
    scales = compute_group_scales(weight, bits, group_size, scale_clamp_min, clip_factors, exploratory)
    w = weight.detach().to(torch.float32)
    s = expand_group_scales(scales.to(torch.float32), group_size)
    codes = torch.round(w / s).clamp_(q_min, q_max).to(torch.int8)
    return codes, scales


def dequantize(
    codes: Tensor,
    scales: Tensor,
    group_size: int = DEFAULT_GROUP_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Return ``codes * scales`` in ``dtype`` (both operands cast first)."""
    return codes.to(dtype) * expand_group_scales(scales, group_size).to(dtype)


def _is_dtensor(tensor: Any) -> bool:
    return DTensor is not None and isinstance(tensor, DTensor)


def _dtensor_like(local: Tensor, like: Any) -> Any:
    """Re-wrap a shard-local result with the mesh and placements of ``like``."""
    return type(like).from_local(local, like.device_mesh, like.placements, run_check=False)


def _reject_exploratory_dtensor(weight: Any) -> None:
    if _is_dtensor(weight):
        raise ValueError(
            "an exploratory scale (fixed clipping factors or an exploratory group size) is single-process: "
            "a DTensor weight is refused. Run it without FSDP sharding."
        )


class GroupSymmetricQuantizeSTE(torch.autograd.Function):
    """Fake quantization with an exact identity straight-through gradient.

    ``forward`` returns the quantized weight itself rather than
    ``w + (w_hat - w).detach()``; the latter re-rounds in BF16 and can leave
    the grid. ``backward`` passes the incoming gradient through unchanged.
    With a dynamic absmax scale no element is ever clipped beyond rounding,
    so the clipped STE and the identity STE coincide.

    ``exploratory_inputs`` is empty on the locked path, or
    ``(clip_factors, exploratory)`` as :func:`compute_group_scales` reads
    them. The gradient stays the identity there too, for a weight beyond a
    clipped scale's range as for any other, and none reaches the clipping
    factors or the absmax.
    """

    @staticmethod
    def forward(
        ctx: Any,
        weight: Tensor,
        bits: int = DEFAULT_BITS,
        group_size: int = DEFAULT_GROUP_SIZE,
        scale_clamp_min: float = SCALE_CLAMP_MIN,
        *exploratory_inputs: Any,
    ) -> Tensor:
        ctx.exploratory_inputs = len(exploratory_inputs)
        codes, scales = quantize_to_codes(weight, bits, group_size, scale_clamp_min, *exploratory_inputs)
        return dequantize(codes, scales, group_size, weight.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor):
        return (grad_output, None, None, None) + (None,) * ctx.exploratory_inputs


def ste_quantize(
    weight: Tensor,
    bits: int = DEFAULT_BITS,
    group_size: int = DEFAULT_GROUP_SIZE,
    scale_clamp_min: float = SCALE_CLAMP_MIN,
    clip_factors: Optional[Tensor] = None,
    exploratory: bool = False,
) -> Tensor:
    """Functional form of :class:`GroupSymmetricQuantizeSTE`.

    A ``DTensor`` is quantized shard-locally and re-wrapped with its own mesh
    and placements, as Halo's ``halo/kernels/lowp/linear.py`` does. Groups run
    along ``dim=1`` inside one row, so a row shard holds whole groups and the
    result is bit-identical to quantizing the full tensor. A shard whose local
    ``in_features`` is not a multiple of ``group_size`` is refused by the same
    check as any other weight. DTensor dispatch has no rule for the custom
    autograd function, which is why the shard is unwrapped first.

    ``clip_factors`` and ``exploratory`` are those of
    :func:`compute_group_scales`. Raises ``ValueError`` for a ``DTensor``
    with either: the clipping factors of a shard are not defined.
    """
    if clip_factors is not None or exploratory:
        _reject_exploratory_dtensor(weight)
        return GroupSymmetricQuantizeSTE.apply(weight, bits, group_size, scale_clamp_min, clip_factors, exploratory)
    if _is_dtensor(weight):
        local = GroupSymmetricQuantizeSTE.apply(weight.to_local(), bits, group_size, scale_clamp_min)
        return _dtensor_like(local, weight)
    return GroupSymmetricQuantizeSTE.apply(weight, bits, group_size, scale_clamp_min)


# ---------------------------------------------------------------------------
# Snapshots and modules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SnappedWeight:
    """A quantized weight: integer codes, group scales and their BF16 product."""

    codes: Tensor  # int8, [out_features, in_features]
    scales: Tensor  # bfloat16, [out_features, in_features // group_size]
    snapped_weight: Tensor  # bfloat16, [out_features, in_features]
    bits: int
    group_size: int


def snap_weight(
    weight: Tensor,
    bits: int = DEFAULT_BITS,
    group_size: int = DEFAULT_GROUP_SIZE,
    scale_clamp_min: float = SCALE_CLAMP_MIN,
    clip_factors: Optional[Tensor] = None,
    exploratory: bool = False,
) -> SnappedWeight:
    """Quantize ``weight`` and return a :class:`SnappedWeight` (no mutation).

    For a ``DTensor`` the shard is quantized locally and codes, scales and the
    snapped weight are returned as ``DTensor`` objects with the mesh and
    placements of ``weight``; gather them with ``full_tensor()``.

    ``clip_factors`` and ``exploratory`` are those of
    :func:`compute_group_scales`; with either a ``DTensor`` raises
    ``ValueError``.
    """
    if clip_factors is not None or exploratory:
        _reject_exploratory_dtensor(weight)
        with torch.no_grad():
            codes, scales = quantize_to_codes(weight, bits, group_size, scale_clamp_min, clip_factors, exploratory)
            snapped = dequantize(codes, scales, group_size, torch.bfloat16)
        return SnappedWeight(codes, scales, snapped, bits, group_size)
    if _is_dtensor(weight):
        local = snap_weight(weight.to_local(), bits, group_size, scale_clamp_min)
        return SnappedWeight(
            _dtensor_like(local.codes, weight),
            _dtensor_like(local.scales, weight),
            _dtensor_like(local.snapped_weight, weight),
            bits,
            group_size,
        )
    with torch.no_grad():
        codes, scales = quantize_to_codes(weight, bits, group_size, scale_clamp_min)
        snapped = dequantize(codes, scales, group_size, torch.bfloat16)
    return SnappedWeight(codes, scales, snapped, bits, group_size)


class STEQuantizedLinear(nn.Module):
    """Linear layer whose master shadow weight is fake-quantized on every forward.

    ``weight`` holds the trainable master shadow weight. In ``fake_quant``
    mode the forward pass uses the quantized weight and gradients reach the
    master weight through the identity STE. The bias, if present, is carried
    over unquantized.

    For a BF16 master weight the fake-quant forward is bit-identical to a
    forward through the snapped BF16 weight returned by :meth:`snap_to_grid`.
    For a float32 master the fake-quant product is formed in float32, while
    the snapped checkpoint is always BF16.

    A layer on the locked path holds no clipping factors and is not
    exploratory. :meth:`use_exploratory_grid` and :meth:`attach_clip_factors`
    change that for a diagnostic run; nothing else does.
    """

    MODES = ("fake_quant",)

    def __init__(
        self,
        weight: Tensor,
        bias: Tensor | None = None,
        bits: int = DEFAULT_BITS,
        group_size: int = DEFAULT_GROUP_SIZE,
        mode: str = "fake_quant",
        scale_clamp_min: float = SCALE_CLAMP_MIN,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        quantization_levels(bits)
        _check_weight(weight, group_size)
        self.weight = weight if isinstance(weight, nn.Parameter) else nn.Parameter(weight)
        if bias is None or isinstance(bias, nn.Parameter):
            self.bias = bias
        else:
            self.bias = nn.Parameter(bias)
        self.bits = bits
        self.group_size = group_size
        self.mode = mode
        self.scale_clamp_min = scale_clamp_min
        self.exploratory = False
        self.clip_factor_values: tuple[float, ...] = ()
        # Not persistent: a checkpoint of this layer holds the master weight and nothing of the scale policy.
        self.register_buffer("clip_factor_index", None, persistent=False)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        bits: int = DEFAULT_BITS,
        group_size: int = DEFAULT_GROUP_SIZE,
    ) -> "STEQuantizedLinear":
        """Wrap ``linear``, adopting its parameters as the master shadow weights.

        The parameters are reused, not copied, so the wrapped layer starts
        from the original weights and no second copy is held in memory.
        """
        return cls(linear.weight, linear.bias, bits=bits, group_size=group_size)

    @property
    def in_features(self) -> int:
        return self.weight.shape[1]

    @property
    def out_features(self) -> int:
        return self.weight.shape[0]

    def use_exploratory_grid(self, *, bits: int, group_size: int) -> None:
        """Move this layer to ``bits`` and ``group_size`` for a diagnostic run and mark it exploratory.

        ``group_size`` may be one of ``EXPLORATORY_GROUP_SIZES``. Raises ``ValueError`` on a grid the weight
        does not tile, and when clipping factors of another grid are attached.
        """
        quantization_levels(bits)
        _check_weight(self.weight, group_size, exploratory=True)
        if self.clip_factor_index is not None and group_size != self.group_size:
            raise ValueError("clipping factors are attached for another group size; build the layer afresh")
        self.bits, self.group_size, self.exploratory = bits, group_size, True

    def attach_clip_factors(self, index: Tensor, values: Sequence[float]) -> None:
        """Fix each group's scale at ``values[index] * absmax / q_max`` (exploratory, frozen, not saved).

        ``index`` is uint8, one per group ``[out_features, in_features // group_size]``, into ``values``, which
        lie in ``(0, 1]``. It is held as a non-persistent buffer, so ``state_dict`` is unchanged. Raises
        ``ValueError`` unless the layer is exploratory (:meth:`use_exploratory_grid`), and on an index of
        another dtype or shape, an index that names no value, a value outside ``(0, 1]`` and a ``DTensor`` weight.
        """
        if not self.exploratory:
            raise ValueError("fixed clipping factors are exploratory: call use_exploratory_grid first")
        _reject_exploratory_dtensor(self.weight)
        expected = (self.out_features, self.in_features // self.group_size)
        if index.dtype != torch.uint8 or tuple(index.shape) != expected:
            raise ValueError(
                f"clip factor indices must be uint8 of shape {expected} (one per group of {self.group_size}), "
                f"got {index.dtype} {tuple(index.shape)}"
            )
        values = tuple(float(value) for value in values)
        if not values or any(not 0.0 < value <= 1.0 for value in values):
            raise ValueError(f"clipping factors must lie in (0, 1], got {values}")
        if int(index.max()) >= len(values):
            raise ValueError(f"a clip factor index names factor {int(index.max())} of {len(values)}")
        self.clip_factor_values = values
        self.clip_factor_index = index.detach().to(self.weight.device).clone()

    def group_clip_factors(self) -> Optional[Tensor]:
        """The float32 clipping factor of every group, or ``None`` on a dynamic absmax scale."""
        if self.clip_factor_index is None:
            return None
        table = torch.tensor(self.clip_factor_values, dtype=torch.float32, device=self.clip_factor_index.device)
        return table[self.clip_factor_index.to(torch.int64)]

    def quantized_weight(self) -> Tensor:
        """Quantized weight in the master dtype, with the STE attached."""
        if self.exploratory:
            return ste_quantize(
                self.weight, self.bits, self.group_size, self.scale_clamp_min, self.group_clip_factors(), True
            )
        return ste_quantize(self.weight, self.bits, self.group_size, self.scale_clamp_min)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.quantized_weight(), self.bias)

    def snap_to_grid(self) -> SnappedWeight:
        """Snapshot codes, scales and snapped BF16 weight; master weight is untouched."""
        if self.exploratory:
            return snap_weight(
                self.weight, self.bits, self.group_size, self.scale_clamp_min, self.group_clip_factors(), True
            )
        return snap_weight(self.weight, self.bits, self.group_size, self.scale_clamp_min)

    def extra_repr(self) -> str:
        policy = ""
        if self.exploratory:
            scale = "dynamic_absmax" if self.clip_factor_index is None else "fixed_clip_factor"
            policy = f", exploratory=True, scale_policy={scale}"
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, bits={self.bits}, "
            f"group_size={self.group_size}, mode={self.mode}{policy}"
        )


class SnappedLinear(nn.Module):
    """Frozen linear layer that runs on stored snapped BF16 weights.

    Codes, scales and the snapped weight are plain buffers. Nothing is
    requantized: the forward pass uses the stored snapped weight as is.
    Construction verifies that the three tensors are mutually consistent.
    """

    def __init__(self, snapshot: SnappedWeight, bias: Tensor | None = None) -> None:
        super().__init__()
        q_min, q_max = quantization_levels(snapshot.bits)
        _check_weight(snapshot.snapped_weight, snapshot.group_size)
        codes, scales, weight = snapshot.codes, snapshot.scales, snapshot.snapped_weight
        if codes.dtype != torch.int8:
            raise ValueError(f"codes must be int8, got {codes.dtype}")
        if scales.dtype != SCALE_DTYPE or weight.dtype != torch.bfloat16:
            raise ValueError("scales and snapped_weight must be bfloat16")
        if codes.numel() and (int(codes.min()) < q_min or int(codes.max()) > q_max):
            raise ValueError(f"codes fall outside [{q_min}, {q_max}]")
        if not torch.equal(weight, dequantize(codes, scales, snapshot.group_size)):
            raise ValueError("snapped_weight does not equal codes * scales")
        self.bits = snapshot.bits
        self.group_size = snapshot.group_size
        self.register_buffer("codes", codes.clone())
        self.register_buffer("scales", scales.clone())
        self.register_buffer("snapped_weight", weight.clone())
        self.register_buffer("bias", None if bias is None else bias.detach().clone())

    @classmethod
    def from_ste_linear(cls, layer: STEQuantizedLinear) -> "SnappedLinear":
        return cls(layer.snap_to_grid(), layer.bias)

    def snapshot(self) -> SnappedWeight:
        return SnappedWeight(
            self.codes, self.scales, self.snapped_weight, self.bits, self.group_size
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.snapped_weight, self.bias)

    def extra_repr(self) -> str:
        out_features, in_features = self.snapped_weight.shape
        return (
            f"in_features={in_features}, out_features={out_features}, "
            f"bias={self.bias is not None}, bits={self.bits}, "
            f"group_size={self.group_size}"
        )


def snapped_checkpoint_format(bits: int) -> str:
    """Format tag of a snapped-grid BF16 checkpoint, e.g. ``snapped_w3_grid_bf16``."""
    quantization_levels(bits)
    return f"snapped_w{bits}_grid_bf16"


def export_snapped_checkpoint(module: nn.Module, path: Union[str, Path]) -> dict[str, Any]:
    """Write the snapped state of every quantized layer under ``module`` to ``path``.

    Collects :class:`STEQuantizedLinear` layers (snapped on the fly, master
    weights left untouched) and :class:`SnappedLinear` layers (stored state
    copied verbatim). The file holds codes, scales and snapped BF16 weights
    only; master shadow weights are never written here. Returns the payload.
    """
    layers: dict[str, dict[str, Any]] = {}
    for name, sub in module.named_modules():
        if isinstance(sub, STEQuantizedLinear):
            snap = sub.snap_to_grid()
        elif isinstance(sub, SnappedLinear):
            snap = sub.snapshot()
        else:
            continue
        layers[name] = {
            "codes": snap.codes.detach().cpu().clone(),
            "scales": snap.scales.detach().cpu().clone(),
            "snapped_weight": snap.snapped_weight.detach().cpu().clone(),
            "bias": None if sub.bias is None else sub.bias.detach().cpu().clone(),
            "bits": snap.bits,
            "group_size": snap.group_size,
        }
    if not layers:
        raise ValueError("no quantized layers found to export")
    all_bits = sorted({layer["bits"] for layer in layers.values()})
    payload = {
        "format": snapped_checkpoint_format(all_bits[0]) if len(all_bits) == 1 else "snapped_mixed_grid_bf16",
        "format_version": _SNAPPED_CHECKPOINT_VERSION,
        "contains_master_shadow_weights": False,
        "layers": layers,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return payload


def load_snapped_checkpoint(path: Union[str, Path]) -> dict[str, SnappedLinear]:
    """Load a snapped checkpoint as ``{module_path: SnappedLinear}``.

    Stored codes, scales and snapped weights are used exactly as saved; the
    quantizer is not run. A single exported layer is keyed by ``""``.
    """
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format_version") != _SNAPPED_CHECKPOINT_VERSION:
        raise ValueError(f"unsupported snapped checkpoint version: {payload.get('format_version')!r}")
    if payload.get("contains_master_shadow_weights", True):
        raise ValueError("not a snapped checkpoint: file claims to hold master shadow weights")
    layers = {}
    for name, entry in payload["layers"].items():
        snap = SnappedWeight(
            entry["codes"],
            entry["scales"],
            entry["snapped_weight"],
            int(entry["bits"]),
            int(entry["group_size"]),
        )
        layers[name] = SnappedLinear(snap, entry["bias"])
    return layers


# ---------------------------------------------------------------------------
# Dynamic-grid telemetry
# ---------------------------------------------------------------------------


def _as_snapshot(
    state: Union[SnappedWeight, Tensor], bits: int, group_size: int, scale_clamp_min: float
) -> SnappedWeight:
    if isinstance(state, SnappedWeight):
        return state
    return snap_weight(state, bits, group_size, scale_clamp_min)


def compute_dynamic_grid_telemetry(
    prev: Union[SnappedWeight, Tensor],
    curr: Union[SnappedWeight, Tensor],
    bits: int = DEFAULT_BITS,
    group_size: int = DEFAULT_GROUP_SIZE,
    scale_clamp_min: float = SCALE_CLAMP_MIN,
) -> dict[str, float]:
    """Compare two quantized states of the same weight.

    Each argument is either a :class:`SnappedWeight` or a master weight
    tensor (quantized here with ``bits`` / ``group_size``). Returns

    ``code_flip_rate``
        Fraction of elements whose integer code changed.
    ``scale_change_rate``
        Fraction of groups whose BF16 scale changed.
    ``rel_dequant_frobenius_change``
        ``||Q(W_curr) - Q(W_prev)||_F / ||Q(W_prev)||_F`` in float32. Because
        the grid is dynamic this can be non-zero with no code flips. It is
        0.0 when both norms are zero and ``inf`` when only the previous norm
        is zero.
    """
    a = _as_snapshot(prev, bits, group_size, scale_clamp_min)
    b = _as_snapshot(curr, bits, group_size, scale_clamp_min)
    if (a.bits, a.group_size) != (b.bits, b.group_size):
        raise ValueError("previous and current states use different quantization grids")
    if a.codes.shape != b.codes.shape:
        raise ValueError("previous and current states have different shapes")

    code_flip_rate = (a.codes != b.codes).float().mean().item()
    scale_change_rate = (a.scales != b.scales).float().mean().item()

    q_prev = a.snapped_weight.to(torch.float32)
    q_curr = b.snapped_weight.to(torch.float32)
    diff_norm = torch.linalg.norm(q_curr - q_prev).item()
    prev_norm = torch.linalg.norm(q_prev).item()
    if prev_norm > 0.0:
        rel_change = diff_norm / prev_norm
    else:
        rel_change = 0.0 if diff_norm == 0.0 else math.inf

    return {
        "code_flip_rate": code_flip_rate,
        "scale_change_rate": scale_change_rate,
        "rel_dequant_frobenius_change": rel_change,
    }


# ---------------------------------------------------------------------------
# Effective bits per weight
# ---------------------------------------------------------------------------

# name -> (bits stored per decoder-linear weight, group scales stored, description)
_FORMAT_SPECS: dict[str, tuple[int, bool, str]] = {
    "master_shadow_bf16": (
        16,
        False,
        "Trainable BF16 master shadow weights; scales are recomputed, not stored.",
    ),
    "snapped_w3_grid_bf16": (
        16,
        False,
        "Weights snapped to the W3 grid but physically stored as BF16 (numerical emulation).",
    ),
    "packed_w3": (
        3,
        True,
        "True 3-bit integer codes plus one BF16 scale per group.",
    ),
    "w4_container_w3_codes": (
        4,
        True,
        "W3 codes stored in a 4-bit container plus one BF16 scale per group.",
    ),
}


def decoder_linear_bpw(bits: int, group_size: int, scale_bits: int = SCALE_BITS) -> float:
    """Bits per weight of packed decoder linears: codes plus amortised group scales."""
    quantization_levels(bits)
    _check_group_size(group_size)
    return bits + scale_bits / group_size


def _size_entry(total_bits: int, params: int) -> dict[str, float]:
    total_bytes = math.ceil(total_bits / 8)
    return {
        "params": params,
        "bpw": total_bits / params,
        "bytes": total_bytes,
        "gb": total_bytes / 1e9,
    }


def _size_report(
    decoder_linear_params: int,
    text_frozen_params: int,
    multimodal_frozen_params: int,
    weight_bits: int,
    stores_scales: bool,
    group_size: int,
    scale_bits: int,
    frozen_bits: int,
) -> dict[str, dict[str, float]]:
    decoder_bits = decoder_linear_params * weight_bits
    if stores_scales:
        decoder_bits += (decoder_linear_params // group_size) * scale_bits
    text_bits = decoder_bits + text_frozen_params * frozen_bits
    multimodal_bits = text_bits + multimodal_frozen_params * frozen_bits
    text_params = decoder_linear_params + text_frozen_params
    return {
        "decoder_linear": _size_entry(decoder_bits, decoder_linear_params),
        "text_only": _size_entry(text_bits, text_params),
        "multimodal": _size_entry(multimodal_bits, text_params + multimodal_frozen_params),
    }


def compute_effective_bpw(
    decoder_linear_params: int,
    text_frozen_params: int = 0,
    multimodal_frozen_params: int = 0,
    bits: int = DEFAULT_BITS,
    group_size: int = DEFAULT_GROUP_SIZE,
    scale_bits: int = SCALE_BITS,
    frozen_bits: int = FROZEN_PARAM_BITS,
) -> dict[str, Any]:
    """Effective bits per weight and checkpoint sizes, reported at three scopes.

    Parameter counts:

    ``decoder_linear_params``
        Weights of the quantized text-decoder linears.
    ``text_frozen_params``
        Frozen text-side parameters kept at BF16: embeddings, per-layer
        embeddings, norms. A tied LM head shares storage with the input
        embedding and must be counted once.
    ``multimodal_frozen_params``
        Frozen vision and audio encoder parameters kept at BF16.

    The top-level ``decoder_linear`` / ``text_only`` / ``multimodal`` entries
    describe packed ``bits``-bit codes with one ``scale_bits`` scale per
    group. ``checkpoint_formats`` gives the same three scopes for each of the
    four W3 checkpoint formats, which differ only in how decoder linears are
    physically stored. Sizes are in bytes and decimal GB (1e9 bytes).
    """
    quantization_levels(bits)
    _check_group_size(group_size)
    if decoder_linear_params <= 0:
        raise ValueError("decoder_linear_params must be positive")
    if decoder_linear_params % group_size != 0:
        raise ValueError("decoder_linear_params must be a multiple of group_size")
    if text_frozen_params < 0 or multimodal_frozen_params < 0:
        raise ValueError("parameter counts must be non-negative")

    counts = (decoder_linear_params, text_frozen_params, multimodal_frozen_params)
    report: dict[str, Any] = {
        "bits": bits,
        "group_size": group_size,
        "scale_bits": scale_bits,
        "frozen_bits": frozen_bits,
        "decoder_linear_params": decoder_linear_params,
        "text_frozen_params": text_frozen_params,
        "multimodal_frozen_params": multimodal_frozen_params,
    }
    report.update(_size_report(*counts, bits, True, group_size, scale_bits, frozen_bits))
    report["checkpoint_formats"] = {
        name: {
            "description": description,
            **_size_report(*counts, weight_bits, stores_scales, group_size, scale_bits, frozen_bits),
        }
        for name, (weight_bits, stores_scales, description) in _FORMAT_SPECS.items()
    }
    return report


# ---------------------------------------------------------------------------
# Module manifest
# ---------------------------------------------------------------------------


def _frozen_component(path_parts: Sequence[str], frozen_components: Sequence[str]) -> str | None:
    """Name of the frozen component a module path falls under, if any."""
    for component in frozen_components:
        if component == "norms":
            if any("norm" in part.lower() for part in path_parts):
                return component
        elif component in path_parts:
            return component
    return None


def _param_storage_key(param: Tensor) -> Hashable:
    """Key under which parameters that share memory compare equal.

    Parameters on the ``meta`` device have no storage, and every one of them
    reports a data pointer of 0, so pointers cannot be compared there. Tied
    weights on ``meta`` are still the same ``Parameter`` object, which object
    identity detects. Materialized parameters are keyed by storage pointer,
    offset and shape.
    """
    if param.device.type == "meta":
        return ("meta", id(param))
    return ("ptr", param.untyped_storage().data_ptr(), param.storage_offset(), tuple(param.shape))


def _under_prefix(path: str, prefixes: Sequence[str]) -> bool:
    return any(path == prefix or path.startswith(prefix + ".") for prefix in prefixes)


def build_module_manifest(
    model: nn.Module,
    group_size: int = DEFAULT_GROUP_SIZE,
    target_modules: Sequence[str] = TARGET_MODULES,
    frozen_components: Sequence[str] = FROZEN_COMPONENTS,
    multimodal_components: Sequence[str] = MULTIMODAL_COMPONENTS,
    fused_patterns: Sequence[str] = FUSED_PROJECTION_PATTERNS,
    allowed_target_prefixes: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Inspect ``model`` before wrapping and describe how each module is treated.

    One entry is produced per module that directly owns parameters:

    * ``quantized`` — an ``nn.Linear`` whose attribute name is in
      ``target_modules`` and which is not inside a frozen component (vision
      and audio towers reuse names such as ``q_proj``). When
      ``allowed_target_prefixes`` is given, the module path must also lie
      under one of those prefixes (for example ``("model.language_model",)``),
      which restricts targets to the text-decoder subtree.
    * ``trainable`` — the planned training status; only quantized modules
      train. ``requires_grad`` records the model's current flag.
    * ``group_divisible`` — ``in_features % group_size == 0`` for 2D weights.
    * ``tied_with`` — other parameters sharing the same underlying storage.
    * ``fused_projection`` — name matches a fused pattern such as
      ``qkv_proj`` or ``gate_up_proj``; these are never quantized here.

    ``summary`` carries deduplicated parameter totals (shared storage counted
    once) split into decoder-linear, text-frozen and multimodal-frozen, plus
    a list of ``violations`` that must be empty before wrapping. The result
    is JSON-serializable.

    The model may live on the ``meta`` device (no weights loaded); shapes,
    counts and tying are all that is read.
    """
    _check_group_size(group_size)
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


def write_module_manifest(manifest: Mapping[str, Any], path: Union[str, Path]) -> Path:
    """Write a manifest from :func:`build_module_manifest` as indented JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path
