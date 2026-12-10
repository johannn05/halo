"""The exploratory quantizer of a diagnostic run: bits by module kind, group size 32 and fixed clipping factors.

Opt-in only. A run names a configuration file; the locked grid (three bits, group size 64, a dynamic absmax scale
on every wrapped layer) reads nothing here. Under ``fixed_clip_factor`` a group's scale is a calibrated fraction of
its live absmax, the fractions read from an immutable ``*.clip_factors.safetensors`` file bound by SHA-256.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import torch
from safetensors import safe_open
from torch import Tensor, nn

from quantization.mixed_precision import (
    KIND_GROUPS,
    file_sha256,
    load_clip_factors,
    module_kind,
    named_digest_sha256,
    resolve_bits_by_kind,
)
from quantization.ste import (
    EXPLORATORY_GROUP_SIZES,
    SCALE_CLAMP_MIN,
    SCALE_DTYPE,
    SUPPORTED_GROUP_SIZES,
    TARGET_MODULES,
    STEQuantizedLinear,
    snap_weight,
)

SCALE_POLICIES = ("dynamic_absmax", "fixed_clip_factor")
GROUPING_AXIS = 1  # groups run along in_features, inside one row
CONFIG_KEYS = (
    "name", "status", "stock_model", "stock_revision", "group_size", "default_bits", "bits_by_kind",
    "fixed_clip_kinds", "clip_factors", "reference_snapped_decoder_linear_sha256",
)  # fmt: skip
CLIP_FILE_KEYS = ("file", "sha256", "bytes", "calibration")
SHA256_HEX_LENGTH = 64


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == SHA256_HEX_LENGTH and all(c in "0123456789abcdef" for c in value)


def load_exploratory_quantizer(path: Union[str, Path]) -> dict[str, Any]:
    """The exploratory quantizer a configuration file asks for, every kind resolved.

    Returns the file's fields with ``bits_by_kind`` and ``scale_policy_by_kind`` given for every kind of
    ``TARGET_MODULES``. Raises ``ValueError`` on a missing or unknown key, an unsupported group size or bit width,
    a kind that is no module kind, a hash that is not a SHA-256, and clipping factors asked for no kind or
    described for none.
    """
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or sorted(config) != sorted(CONFIG_KEYS):
        found = sorted(config) if isinstance(config, dict) else type(config).__name__
        raise ValueError(f"{path}: an exploratory quantizer holds exactly the keys {sorted(CONFIG_KEYS)}, got {found}")
    group_size = config["group_size"]
    if group_size not in (*SUPPORTED_GROUP_SIZES, *EXPLORATORY_GROUP_SIZES):
        raise ValueError(f"{path}: group_size {group_size!r} is neither a supported nor an exploratory size")
    bits_by_kind = resolve_bits_by_kind(config["bits_by_kind"], config["default_bits"])
    fixed: set[str] = set()
    for name in config["fixed_clip_kinds"]:
        kinds = KIND_GROUPS.get(name, (name,))
        if any(kind not in TARGET_MODULES for kind in kinds):
            raise ValueError(f"{path}: {name!r} is not a module kind or a group of kinds")
        fixed.update(kinds)
    clip = config["clip_factors"]
    if bool(fixed) != (clip is not None):
        raise ValueError(f"{path}: fixed_clip_kinds and clip_factors are given together or not at all")
    if clip is not None:
        if not isinstance(clip, dict) or sorted(clip) != sorted(CLIP_FILE_KEYS):
            raise ValueError(f"{path}: clip_factors holds exactly the keys {sorted(CLIP_FILE_KEYS)}")
        if not _is_sha256(clip["sha256"]):
            raise ValueError(f"{path}: clip_factors.sha256 is not a SHA-256 in lower-case hex")
    reference = config["reference_snapped_decoder_linear_sha256"]
    if reference is not None and not _is_sha256(reference):
        raise ValueError(f"{path}: reference_snapped_decoder_linear_sha256 is not a SHA-256 in lower-case hex")
    for key in ("name", "status", "stock_model", "stock_revision"):
        if not isinstance(config[key], str) or not config[key]:
            raise ValueError(f"{path}: {key} must be a non-empty string")
    return {
        **config,
        "bits_by_kind": bits_by_kind,
        "scale_policy_by_kind": {
            kind: SCALE_POLICIES[1] if kind in fixed else SCALE_POLICIES[0] for kind in TARGET_MODULES
        },
    }


def verify_clip_factors(
    spec: Mapping[str, Any], group_shapes: Mapping[str, tuple[int, int]]
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """The clipping-factor indices of ``spec``'s file, and what binds a run to that file.

    ``group_shapes`` maps the path of every layer under ``fixed_clip_factor`` to its ``(out_features, groups)``.
    The file must be the one the configuration names: its SHA-256 and size, the group size, bit widths and
    calibration its description records, the snap it was read off, and exactly one uint8 tensor of the right shape
    per such layer. Raises ``ValueError`` on any difference, and ``FileNotFoundError`` when the file is absent.
    """
    clip = spec["clip_factors"]
    path = Path(clip["file"])
    if not path.is_file():
        raise FileNotFoundError(f"the clipping factors {path} are not there: nothing is quantized without them")
    size, digest = path.stat().st_size, file_sha256(path)
    if size != clip["bytes"] or digest != clip["sha256"]:
        raise ValueError(
            f"{path} is {size} bytes with SHA-256 {digest}; the configuration binds {clip['bytes']} bytes and "
            f"{clip['sha256']}"
        )
    indices, description = load_clip_factors(path)
    fixed = [kind for kind, policy in spec["scale_policy_by_kind"].items() if policy == SCALE_POLICIES[1]]
    wanted = {
        "group_size": spec["group_size"],
        "bits_by_kind": dict(spec["bits_by_kind"]),
        "snapped_decoder_linear_sha256": spec["reference_snapped_decoder_linear_sha256"],
    }
    differing = {key: description.get(key) for key, value in wanted.items() if description.get(key) != value}
    calibrations = description.get("calibration_by_kind") or {}
    searched = sorted(kind for kind, calibration in calibrations.items() if calibration == clip["calibration"])
    if searched != sorted(fixed) or any(calibrations.get(kind) != "rtn" for kind in set(calibrations) - set(fixed)):
        differing["calibration_by_kind"] = calibrations
    if differing:
        raise ValueError(f"{path} describes another quantizer than the configuration: {differing}")
    factors = description.get("factors")
    if not isinstance(factors, list) or not factors or any(not 0.0 < float(factor) <= 1.0 for factor in factors):
        raise ValueError(f"{path} records the clipping factors {factors!r}, which do not lie in (0, 1]")
    if sorted(indices) != sorted(group_shapes):
        absent, extra = sorted(set(group_shapes) - set(indices)), sorted(set(indices) - set(group_shapes))
        raise ValueError(
            f"{path} holds factors of {len(indices)} layers, the model has {len(group_shapes)} under "
            f"fixed_clip_factor ({len(absent)} absent, {len(extra)} unknown): {(absent or extra)[0]}"
        )
    for name, index in indices.items():
        if index.dtype != torch.uint8 or tuple(index.shape) != tuple(group_shapes[name]):
            raise ValueError(
                f"{path}: {name} holds {index.dtype} {tuple(index.shape)}, expected uint8 "
                f"{tuple(group_shapes[name])} at group size {spec['group_size']}"
            )
        if int(index.max()) >= len(factors):
            raise ValueError(f"{path}: {name} names factor {int(index.max())} of {len(factors)}")
    shapes = {
        name: hashlib.sha256(repr(tuple(index.shape)).encode("utf-8")).digest() for name, index in indices.items()
    }
    binding = {
        "file": str(clip["file"]),
        "sha256": digest,
        "bytes": size,
        "calibration": clip["calibration"],
        "factors": [float(factor) for factor in factors],
        "tensors": len(indices),
        "groups": sum(index.numel() for index in indices.values()),
        "tensor_names_and_shapes_sha256": named_digest_sha256(shapes),
    }
    return indices, binding


def apply_exploratory_quantizer(model: nn.Module, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Move the wrapped layers of ``model`` to ``spec``'s grid and scale policy; returns what the run is bound to.

    The model is already wrapped on the locked grid (``quantization.wrap.wrap_decoder_linears``). Each wrapped
    layer takes its kind's bit width and ``spec``'s group size, and a layer under ``fixed_clip_factor`` its
    clipping factors, verified first (:func:`verify_clip_factors`): nothing is changed when that raises. No weight
    is touched. Raises ``ValueError`` when the model holds no wrapped layer or one of an unknown kind.
    """
    wrapped = {name: module for name, module in model.named_modules() if isinstance(module, STEQuantizedLinear)}
    unknown = sorted({module_kind(name) for name in wrapped} - set(TARGET_MODULES))
    if not wrapped or unknown:
        raise ValueError(f"the model holds {len(wrapped)} wrapped layers, of unknown kinds {unknown}: wrap it first")
    group_size, policies = spec["group_size"], spec["scale_policy_by_kind"]
    fixed = {name for name in wrapped if policies[module_kind(name)] == SCALE_POLICIES[1]}
    indices: dict[str, Tensor] = {}
    clip_binding = None
    if fixed:
        shapes = {name: (wrapped[name].out_features, wrapped[name].in_features // group_size) for name in fixed}
        indices, clip_binding = verify_clip_factors(spec, shapes)
    for name, layer in wrapped.items():
        layer.use_exploratory_grid(bits=spec["bits_by_kind"][module_kind(name)], group_size=group_size)
        if name in fixed:
            layer.attach_clip_factors(indices[name], clip_binding["factors"])
    return {
        "exploratory": spec["name"],
        "status": spec["status"],
        "bits": spec["default_bits"],
        "group_size": group_size,
        "bits_by_kind": dict(spec["bits_by_kind"]),
        "scale_policy_by_kind": dict(policies),
        "grouping_axis": GROUPING_AXIS,
        "scale_dtype": str(SCALE_DTYPE).removeprefix("torch."),
        "scale_clamp_min": SCALE_CLAMP_MIN,
        "stock_model": spec["stock_model"],
        "stock_revision": spec["stock_revision"],
        "clip_factors": clip_binding,
        "reference_snapped_decoder_linear_sha256": spec["reference_snapped_decoder_linear_sha256"],
        "wrapped_layers": len(wrapped),
        "layers_under_fixed_clip_factor": len(fixed),
    }


def verify_quantizer_binding(recorded: Mapping[str, Any], binding: Mapping[str, Any], where: str) -> None:
    """Raises ``ValueError`` unless ``recorded``, the quantizer a sidecar holds, is ``binding`` key for key."""
    keys = sorted(set(recorded) | set(binding))
    differing = [key for key in keys if recorded.get(key, "<absent>") != binding.get(key, "<absent>")]
    if differing:
        raise ValueError(
            f"{where} records another quantizer than this run builds; differing: {differing}. A checkpoint is "
            "resumed or exported only under the quantizer it was trained with."
        )


def bf16_bytes_sha256(tensor: Tensor) -> bytes:
    """The SHA-256 of a bfloat16 tensor's bytes in row order. Raises ``ValueError`` on another dtype."""
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"expected a bfloat16 tensor, got {tensor.dtype}")
    raw = tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).digest()


def wrapped_snap_sha256(model: nn.Module, device: Optional[str] = None) -> str:
    """One SHA-256 over the snapped BF16 weight of every wrapped layer of ``model``, keyed ``<path>.weight``.

    The digest ``mixed_precision.snap_checkpoint_by_kind`` reports for the same tensors. ``device`` is where each
    snap is computed (the layer's own by default); no master weight is moved or changed.
    """
    digests = {}
    for name, layer in model.named_modules():
        if not isinstance(layer, STEQuantizedLinear):
            continue
        if device is None:
            snap = layer.snap_to_grid()
        else:
            factors = layer.group_clip_factors()
            snap = snap_weight(
                layer.weight.detach().to(device), layer.bits, layer.group_size, layer.scale_clamp_min,
                None if factors is None else factors.to(device), layer.exploratory,
            )
        digests[f"{name}.weight"] = bf16_bytes_sha256(snap.snapped_weight)
    return named_digest_sha256(digests)


def stored_snap_sha256(directory: Union[str, Path], target_paths: Sequence[str]) -> str:
    """:func:`wrapped_snap_sha256` of the model an export holds, read from the export's stored decoder linears (an
    export's weights are its snap). Raises ``ValueError`` when a target weight is missing or is not BF16."""
    wanted = {f"{path}.weight" for path in target_paths}
    digests: dict[str, bytes] = {}
    for file in sorted(Path(directory).glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as handle:
            for key in wanted & set(handle.keys()):
                digests[key] = bf16_bytes_sha256(handle.get_tensor(key))
    missing = sorted(wanted - set(digests))
    if missing:
        raise ValueError(f"{len(missing)} decoder linears are in no weight file of {directory}, e.g. {missing[0]}")
    return named_digest_sha256(digests)


def verify_reference_snap(model: nn.Module, spec: Mapping[str, Any], device: Optional[str] = None) -> str:
    """The snap digest of ``model``, which must be the one ``spec`` records for the stock weights.

    For a model that holds the stock weights under ``spec``'s quantizer, before any step. Raises ``ValueError``
    when the digest differs: the weights, the clipping factors or the arithmetic are not those of the reference.
    """
    digest, reference = wrapped_snap_sha256(model, device), spec["reference_snapped_decoder_linear_sha256"]
    if digest != reference:
        raise ValueError(
            f"the wrapped stock model snaps to {digest}, the reference snap of {spec['name']} is {reference}: "
            "nothing is trained or exported on a quantizer that does not reproduce its calibration"
        )
    return digest
