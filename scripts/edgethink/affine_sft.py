"""Fixed-affine W3 SFT arms behind ``train_sft.py``'s opt-in ``edgethink.affine_sft`` block.

    python scripts/edgethink/affine_sft.py snap-and-pack --source DIR --affine-params F --affine-params-sha256 S \
        --start-snap-sha256 S --out-dir DIR --out report.json
    python scripts/edgethink/affine_sft.py compare-arms orig.json centered.json cpdi.json --out parity.json

Owns the packed-decoder input contract, the three master initializations (``orig``, ``centered``, ``cpdi``), the
checks that keep a public-only arm away from a continuous decoder master, and each run's parity record.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import fixed_clip_health  # noqa: E402
import humming_int3_probe_21c1 as int3  # noqa: E402
import launcher_common as common  # noqa: E402
import qep_21q as qep  # noqa: E402
import train_qad_21b2 as qad21b2  # noqa: E402
from quantization.affine_ste import (  # noqa: E402
    AFFINE_BITS,
    AFFINE_GRID_NAME,
    AFFINE_GROUP_SIZE,
    AFFINE_LEVELS,
    AFFINE_PHYSICAL_BPW,
    AFFINE_QUANTIZER_KIND,
    AFFINE_SCALE_DTYPE,
    AffineSTEQuantizedLinear,
    affine_dequantize,
    affine_quantize_to_codes,
    build_affine_module_manifest,
    build_affine_quantizer_binding,
    verify_affine_params,
    verify_affine_sidecar_binding,
    verify_checkpoint_buffers_unchanged,
    wrap_decoder_linears_affine,
)
from quantization.fixed_clip import bf16_bytes_sha256  # noqa: E402
from quantization.mixed_precision import file_sha256, named_digest_sha256  # noqa: E402

AFFINE_SFT_KEY = "affine_sft"
ARMS: tuple[str, ...] = ("orig", "centered", "cpdi")
PUBLIC_ONLY_ARMS: tuple[str, ...] = ("centered", "cpdi")
QEP_INIT_KIND: dict[str, str] = {"orig": "orig", "centered": "centered", "cpdi": "dither"}
ARM_REPORT_FILE = "edgethink_affine_sft_arm.json"
PACKED_WEIGHTS_FILE = "model.safetensors"
PACKED_CODES_SUFFIX = ".weight_packed"
PACKED_SCALE_SUFFIX = ".weight_scale"
PACKED_SHAPE_SUFFIX = ".weight_shape"
PACKED_ZERO_POINT_SUFFIX = ".weight_zero_point"
PACKED_SUFFIXES: tuple[str, ...] = (
    PACKED_CODES_SUFFIX, PACKED_SCALE_SUFFIX, PACKED_SHAPE_SUFFIX, PACKED_ZERO_POINT_SUFFIX,
)  # fmt: skip
MASTER_KEYS: tuple[str, ...] = ("master_checkpoint", "master_sha256", "affine_params_file", "affine_params_sha256")
PACKED_KEYS: tuple[str, ...] = ("packed_checkpoint", "packed_sha256")
BLOCK_KEYS: tuple[str, ...] = (
    "arm", "non_decoder_source", "start_snap_sha256", "intermediate_checkpoint_step", "dither_seed",
    "isolated_from", *MASTER_KEYS, *PACKED_KEYS,
)  # fmt: skip
# The only keys of a public-only arm's recipe that may name a path outside the checkout.
PUBLIC_HALO_PATH_KEYS: tuple[str, ...] = ("model_name_or_path", "dataset", "output_dir", "resume_from_checkpoint")
PUBLIC_BLOCK_PATH_KEYS: tuple[str, ...] = ("non_decoder_source", "packed_checkpoint", "isolated_from")
ARM_PATCH = "load_policy_model -> the fixed-affine W3 arm loader (5c_nosmooth buffers; orig, centered or cpdi master)"
STEP_SCALARS: tuple[str, ...] = ("loss", "grad_norm", "learning_rate", "num_unmasked_output_tokens_seen")
INVARIANT_FIELDS: tuple[str, ...] = (
    "step0_snap_sha256", "affine_buffers_sha256", "non_decoder_sha256", "halo_config_sha256",
    "mask_assistant_header", "wrapped_linears",
)  # fmt: skip

_SHA256 = re.compile(r"[0-9a-f]{64}")
_OUTSIDE_PATH = re.compile(r"^(/|~|[A-Za-z]:[\\/]|\\\\)")


# ---------------------------------------------------------------------------
# Recipe validation
# ---------------------------------------------------------------------------


def _outside_paths(value: Any, where: str) -> Iterator[tuple[str, str]]:
    """Every string under ``value`` that names a path outside the checkout, with the key it sits at."""
    if isinstance(value, str):
        if _OUTSIDE_PATH.match(value):
            yield where, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _outside_paths(item, f"{where}.{key}" if where else str(key))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _outside_paths(item, where)


def reject_reachable_master(halo: Mapping[str, Any], edge: Mapping[str, Any]) -> list[str]:
    """The problems of a public-only arm's recipe: a master key in its block, or a path at a key that is not one
    of the arm's own inputs. A recipe that passes names no file the arm could read a continuous decoder from."""
    block = edge[AFFINE_SFT_KEY]
    problems = [
        f"edgethink.{AFFINE_SFT_KEY}.{key} is set: arm {block.get('arm')!r} reads the packed checkpoint alone"
        for key in MASTER_KEYS
        if block.get(key) is not None
    ]
    problems += [
        f"edgethink.{key} is set: arm {block.get('arm')!r} starts from no trained checkpoint"
        for key in common.START_KEYS
        if edge.get(key) is not None
    ]
    for where, value in _outside_paths(dict(halo), ""):
        if where.split(".")[0] not in PUBLIC_HALO_PATH_KEYS:
            problems.append(f"{where} names the path {value!r}: a public-only arm may not reach it")
    rest = {key: value for key, value in edge.items() if key != AFFINE_SFT_KEY}
    for where, value in _outside_paths(rest, "edgethink"):
        problems.append(f"{where} names the path {value!r}: a public-only arm may not reach it")
    for where, value in _outside_paths(dict(block), ""):
        if where.split(".")[0] not in PUBLIC_BLOCK_PATH_KEYS:
            problems.append(
                f"edgethink.{AFFINE_SFT_KEY}.{where} names the path {value!r}: a public-only arm may not reach it"
            )
    return problems


def halo_config_sha256(halo: Mapping[str, Any]) -> str:
    """One SHA-256 over the Halo part of a recipe without the keys that name the run's own directory."""
    shared = {key: value for key, value in halo.items() if key not in ("output_dir", "resume_from_checkpoint")}
    return hashlib.sha256(json.dumps(shared, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def validate_recipe(
    halo: Mapping[str, Any], edge: Mapping[str, Any], *, required: Mapping[str, Any], script: str
) -> dict[str, Any]:
    """Check a recipe with an ``edgethink.affine_sft`` block and return the SFT plan. Raises
    :class:`launcher_common.RecipeError` listing every problem."""
    block = edge.get(AFFINE_SFT_KEY)
    if not isinstance(block, Mapping):
        raise common.RecipeError([f"edgethink.{AFFINE_SFT_KEY} must be a mapping, got {type(block).__name__}"])
    problems: list[str] = []
    unknown = sorted(set(block) - set(BLOCK_KEYS))
    if unknown:
        problems.append(f"edgethink.{AFFINE_SFT_KEY} has unknown keys {unknown}")
    if edge.get("stage") != "sft":
        problems.append(f"edgethink.stage is {edge.get('stage')!r}, this launcher runs stage 'sft'")
    arm = block.get("arm")
    if arm not in ARMS:
        problems.append(f"edgethink.{AFFINE_SFT_KEY}.arm is {arm!r}, expected one of {list(ARMS)}")
    mask_header = edge.get("mask_assistant_header")
    if not isinstance(mask_header, bool):
        problems.append(f"edgethink.mask_assistant_header is {mask_header!r}: the arms must state it, true or false")

    quantizer = dict(edge.get("quantizer") or {})
    expected_quantizer = {
        "grid": AFFINE_GRID_NAME,
        "bits": AFFINE_BITS,
        "group_size": AFFINE_GROUP_SIZE,
        "allowed_target_prefixes": ["model.language_model"],
        "expected_wrapped_linears": qad21b2.EXPECTED_WRAPPED_LINEARS,
    }
    for key, value in expected_quantizer.items():
        if quantizer.get(key) != value:
            problems.append(f"edgethink.quantizer.{key} is {quantizer.get(key)!r}, expected {value!r}")

    for key in ("model_name_or_path", "output_dir"):
        if not halo.get(key):
            problems.append(f"{key} is not set")
    source = block.get("non_decoder_source")
    if not isinstance(source, str) or Path(source).name != qad21b2.STOCK_REVISION:
        problems.append(
            f"edgethink.{AFFINE_SFT_KEY}.non_decoder_source is {source!r}: every arm takes its non-decoder tensors "
            f"from the stock snapshot {qad21b2.STOCK_MODEL_ID}@{qad21b2.STOCK_REVISION}"
        )
    elif halo.get("model_name_or_path") != source:
        problems.append(
            f"model_name_or_path {halo.get('model_name_or_path')!r} is not "
            f"edgethink.{AFFINE_SFT_KEY}.non_decoder_source {source!r}"
        )
    if not (isinstance(block.get("start_snap_sha256"), str) and _SHA256.fullmatch(block["start_snap_sha256"])):
        problems.append(f"edgethink.{AFFINE_SFT_KEY}.start_snap_sha256 must be a SHA-256 in lower-case hexadecimal")

    wanted = MASTER_KEYS if arm == "orig" else PACKED_KEYS
    for key in wanted if arm in ARMS else ():
        value = block.get(key)
        if not isinstance(value, str) or not value:
            problems.append(f"edgethink.{AFFINE_SFT_KEY}.{key} is not set: arm {arm!r} needs it")
        elif key.endswith("sha256") and not _SHA256.fullmatch(value):
            problems.append(f"edgethink.{AFFINE_SFT_KEY}.{key} must be a SHA-256 in lower-case hexadecimal")
    if arm == "orig":
        problems += [
            f"edgethink.{AFFINE_SFT_KEY}.{key} is set: arm 'orig' reads the master and its affine parameters"
            for key in PACKED_KEYS
            if block.get(key) is not None
        ]
    elif arm in PUBLIC_ONLY_ARMS:
        problems += reject_reachable_master(halo, edge)
    seed = block.get("dither_seed")
    if arm == "cpdi" and (not isinstance(seed, int) or isinstance(seed, bool)):
        problems.append(f"edgethink.{AFFINE_SFT_KEY}.dither_seed is {seed!r}: arm 'cpdi' needs an integer seed")
    if arm in ("orig", "centered") and seed is not None:
        problems.append(f"edgethink.{AFFINE_SFT_KEY}.dither_seed is set: arm {arm!r} draws no dither")
    isolated = block.get("isolated_from", [])
    if not isinstance(isolated, list) or any(not isinstance(item, str) for item in isolated):
        problems.append(f"edgethink.{AFFINE_SFT_KEY}.isolated_from must be a list of paths")
        isolated = []

    if halo.get("use_peft"):
        problems.append("use_peft is set: the arms train the master weights of the wrapped linears")
    if halo.get("lowp_precision") not in (None, "bf16"):
        problems.append("lowp_precision is set: Halo's low-precision kernels are not the W3 quantizer")
    if halo.get("save_strategy") != "steps":
        problems.append(f"save_strategy is {halo.get('save_strategy')!r}: the arms checkpoint by step")
    if halo.get("weight_decay") != 0.0:
        problems.append(
            f"weight_decay is {halo.get('weight_decay')!r}: it must be exactly 0.0, a decay pulls an orig master "
            "and a centered one toward different codes"
        )
    step, max_steps = block.get("intermediate_checkpoint_step"), halo.get("max_steps")
    if step is not None:
        if not isinstance(step, int) or isinstance(step, bool) or not isinstance(max_steps, int):
            problems.append(f"edgethink.{AFFINE_SFT_KEY}.intermediate_checkpoint_step needs integer steps")
        elif not 1 <= step < max_steps:
            problems.append(
                f"edgethink.{AFFINE_SFT_KEY}.intermediate_checkpoint_step is {step}, outside 1..{max_steps - 1}"
            )
        elif halo.get("save_total_limit") is not None and halo["save_total_limit"] < 2:
            problems.append("save_total_limit is below 2: the intermediate checkpoint would be deleted at the end")
    problems += common.check_values(halo, required)
    if problems:
        raise common.RecipeError(problems)

    inputs = {key: block[key] for key in wanted}
    return {
        "stage": "sft",
        "quantizer": {
            "quantizer_kind": AFFINE_QUANTIZER_KIND,
            "levels": AFFINE_LEVELS,
            "physical_bpw": AFFINE_PHYSICAL_BPW,
            **expected_quantizer,
        },
        "student": halo["model_name_or_path"],
        "output_dir": halo["output_dir"],
        "halo_script": script,
        "mask_assistant_header": mask_header,
        AFFINE_SFT_KEY: {
            "arm": arm,
            "non_decoder_source": source,
            "start_snap_sha256": block["start_snap_sha256"],
            "intermediate_checkpoint_step": step,
            "dither_seed": seed,
            "isolated_from": list(isolated),
            "halo_config_sha256": halo_config_sha256(halo),
            **inputs,
        },
        "runtime_patches": [
            common.PER_TOWER_ATTENTION_PATCH,
            ARM_PATCH,
            "run_trainer -> the staged runner (stop step, non-finite guard) and the arm's parity record",
        ],
    }


# ---------------------------------------------------------------------------
# The packed-decoder contract
# ---------------------------------------------------------------------------


def tensor_bytes_sha256(tensor: Tensor) -> bytes:
    """The SHA-256 of a tensor's bytes in row order, whatever its dtype."""
    raw = tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).digest()


def packed_layer_tensors(path: str, codes: Tensor, scales: Tensor, zero_points: Tensor) -> dict[str, Tensor]:
    """One decoder linear as the four tensors a served W3 checkpoint holds for it: the codes as the dense 3-bit
    stream along ``dim=1``, the zero points along ``dim=0``, the scales as BF16, and the weight's shape."""
    return {
        path + PACKED_CODES_SUFFIX: int3.pack_dense_int3(codes.to(torch.uint8), packed_dim=1).cpu(),
        path + PACKED_ZERO_POINT_SUFFIX: int3.pack_dense_int3(zero_points.to(torch.uint8), packed_dim=0).cpu(),
        path + PACKED_SCALE_SUFFIX: scales.to(AFFINE_SCALE_DTYPE).cpu(),
        path + PACKED_SHAPE_SUFFIX: torch.tensor(list(codes.shape), dtype=torch.int64),
    }


def write_packed_decoder(
    out_dir: Path, layers: Mapping[str, tuple[Tensor, Tensor, Tensor]], extra: Optional[Mapping[str, Tensor]] = None
) -> Path:
    """Write ``{path: (codes, scales, zero_points)}`` as a packed decoder, with the tensors of ``extra`` beside
    it, and return the file."""
    tensors: dict[str, Tensor] = dict(extra or {})
    for path, layer in layers.items():
        tensors.update(packed_layer_tensors(path, *layer))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / PACKED_WEIGHTS_FILE), metadata={"format": "pt"})
    return out_dir / PACKED_WEIGHTS_FILE


def verify_packed_checkpoint(packed_dir: Path, expected_sha256: str, paths: Sequence[str]) -> dict[str, Any]:
    """Raise unless ``packed_dir`` is a packed decoder for ``paths`` and nothing more a decoder could be read from.

    Its ``model.safetensors`` must hash to ``expected_sha256`` and hold the four packed tensors of every path. No
    weight file of the directory may hold ``<path>.weight``, the key a continuous decoder linear is stored under.
    """
    packed_dir = Path(packed_dir)
    weights = packed_dir / PACKED_WEIGHTS_FILE
    if not weights.is_file():
        raise FileNotFoundError(f"{packed_dir} holds no {PACKED_WEIGHTS_FILE}")
    continuous = {f"{path}.weight" for path in paths}
    for file in sorted(packed_dir.rglob("*.safetensors")):
        with safe_open(str(file), framework="pt") as handle:
            found = sorted(continuous.intersection(handle.keys()))
        if found:
            raise ValueError(
                f"{file} holds {len(found)} continuous decoder weights (first {found[0]}): a packed checkpoint "
                "carries codes, scales and zero points only; point packed_checkpoint at a directory without them"
            )
    actual = file_sha256(weights)
    if actual != expected_sha256:
        raise ValueError(f"{weights}: SHA-256 {actual} is not the pinned packed_sha256 {expected_sha256}")
    with safe_open(str(weights), framework="pt") as handle:
        keys = set(handle.keys())
    missing = [path + suffix for path in paths for suffix in PACKED_SUFFIXES if path + suffix not in keys]
    if missing:
        raise ValueError(f"{weights} lacks {len(missing)} packed decoder tensors (first {missing[0]})")
    return {"file": str(weights), "sha256": actual, "bytes": weights.stat().st_size, "layers": len(paths)}


def read_packed_grid(handle: Any, path: str, device: str = "cpu") -> tuple[Tensor, Tensor]:
    """``(scales, zero_points)`` of one decoder linear from an open packed checkpoint: BF16 scales and int8 zero
    points in ``0..7``, each ``[out, in / 32]``. Raises ``ValueError`` when they do not fit the stored shape."""
    out_features, in_features = (int(side) for side in handle.get_tensor(path + PACKED_SHAPE_SUFFIX).tolist())
    expected = (out_features, in_features // AFFINE_GROUP_SIZE)
    zero_points = int3.unpack_dense_int3(handle.get_tensor(path + PACKED_ZERO_POINT_SUFFIX).to(device), packed_dim=0)
    scales = handle.get_tensor(path + PACKED_SCALE_SUFFIX).to(device)
    if tuple(zero_points.shape) != expected or tuple(scales.shape) != expected or scales.dtype != AFFINE_SCALE_DTYPE:
        raise ValueError(
            f"{path}: scales {scales.dtype} {tuple(scales.shape)} and zero points {tuple(zero_points.shape)} do not "
            f"fit the stored shape {[out_features, in_features]}"
        )
    return scales, zero_points.to(torch.int8)


def read_packed_codes(handle: Any, path: str, device: str = "cpu") -> Tensor:
    """The int8 codes in ``0..7`` of one decoder linear from an open packed checkpoint, in the weight's shape."""
    shape = tuple(int(side) for side in handle.get_tensor(path + PACKED_SHAPE_SUFFIX).tolist())
    codes = int3.unpack_dense_int3(handle.get_tensor(path + PACKED_CODES_SUFFIX).to(device), packed_dim=1)
    if tuple(codes.shape) != shape:
        raise ValueError(f"{path}: the packed codes unpack to {tuple(codes.shape)}, the stored shape is {list(shape)}")
    return codes.to(torch.int8)


def read_packed_layer(handle: Any, path: str, device: str = "cpu") -> tuple[Tensor, Tensor, Tensor]:
    """``(codes, scales, zero_points)`` of one decoder linear from an open packed checkpoint."""
    scales, zero_points = read_packed_grid(handle, path, device)
    return read_packed_codes(handle, path, device), scales, zero_points


def snap_and_pack(
    source: Path,
    affine_params: Path,
    affine_params_sha256: str,
    start_snap_sha256: str,
    out_dir: Path,
    module_manifest: Path = REPO_ROOT / qep.MODULE_MANIFEST_REL,
) -> dict[str, Any]:
    """Pack the decoder of ``source`` (a master or its snapped export) on the calibrated affine grid into
    ``out_dir``, decoder tensors only. Raises, writing nothing, unless the codes dequantize to
    ``start_snap_sha256``; an ``out_dir`` that already holds a packed file is never overwritten."""
    started = time.monotonic()
    out_dir = Path(out_dir)
    if (out_dir / PACKED_WEIGHTS_FILE).exists():
        raise FileExistsError(f"{out_dir / PACKED_WEIGHTS_FILE} exists: pack into a new directory")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    manifest = json.loads(Path(module_manifest).read_text(encoding="utf-8"))
    shapes = {
        module["path"]: (int(module["weight_shape"][0]), int(module["weight_shape"][1]) // AFFINE_GROUP_SIZE)
        for module in manifest["modules"]
        if module["quantized"]
    }
    scales, zero_points, binding = verify_affine_params(affine_params, affine_params_sha256, shapes)
    tensors: dict[str, Tensor] = {}
    digests: dict[str, bytes] = {}
    keys = [f"{path}.weight" for path in shapes]
    with contextlib.ExitStack() as stack:
        holders = fixed_clip_health.open_weights(stack, Path(source), keys)
        for path, key in zip(shapes, keys, strict=True):
            scale, zero = scales[path].to(device), zero_points[path].to(device)
            codes = affine_quantize_to_codes(holders[key].get_tensor(key).to(device), scale, zero)
            digests[key] = bf16_bytes_sha256(affine_dequantize(codes, scale, zero))
            tensors.update(packed_layer_tensors(path, codes, scale, zero))
    snap = named_digest_sha256(digests)
    if snap != start_snap_sha256:
        raise ValueError(f"{source} snaps to {snap} on {affine_params}, not the expected {start_snap_sha256}")
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = out_dir / PACKED_WEIGHTS_FILE
    save_file(tensors, str(weights), metadata={"format": "pt"})
    return {
        "source": str(source),
        "affine_params": binding,
        "served_decoder_linear_sha256": snap,
        "packed_checkpoint": str(out_dir),
        "packed_sha256": file_sha256(weights),
        "packed_bytes": weights.stat().st_size,
        "layers": len(shapes),
        "device": device,
        "seconds": round(time.monotonic() - started, 1),
    }


# ---------------------------------------------------------------------------
# Arm initialization
# ---------------------------------------------------------------------------


def _result_model(result: Any) -> tuple[Any, Any]:
    if hasattr(result, "model"):
        return result.model, getattr(result, "tokenizer", None)
    return result[0], result[1]


def wrapped_layers(model: nn.Module) -> dict[str, AffineSTEQuantizedLinear]:
    return {name: module for name, module in model.named_modules() if isinstance(module, AffineSTEQuantizedLinear)}


def affine_buffers_sha256(model: nn.Module) -> str:
    """One SHA-256 over the scales and zero points of every wrapped layer of ``model``."""
    digests: dict[str, bytes] = {}
    for name, layer in wrapped_layers(model).items():
        digests[f"{name}.affine_scales"] = tensor_bytes_sha256(layer.affine_scales)
        digests[f"{name}.affine_zero_points"] = tensor_bytes_sha256(layer.affine_zero_points)
    return named_digest_sha256(digests)


def non_decoder_sha256(model: nn.Module) -> str:
    """One SHA-256 over every tensor of ``model``'s state that is no wrapped layer's weight, scales or zero points."""
    wrapped = wrapped_layers(model)
    skipped = {f"{name}.{leaf}" for name in wrapped for leaf in ("weight", "affine_scales", "affine_zero_points")}
    state = model.state_dict()
    return named_digest_sha256({key: tensor_bytes_sha256(state[key]) for key in state if key not in skipped})


def reject_reachable_paths(paths: Sequence[str]) -> None:
    """Raise when one of ``paths``, where a continuous decoder master is kept, exists on this machine."""
    reachable = [path for path in paths if Path(path).exists()]
    if reachable:
        raise RuntimeError(
            f"{reachable} exist in this container: a public-only arm runs where the historical master is not "
            f"mounted (edgethink.{AFFINE_SFT_KEY}.isolated_from)"
        )


def master_non_decoder_differences(master: Path, model: nn.Module, skipped: Sequence[str]) -> dict[str, Any]:
    """How the tensors of a master checkpoint that are no decoder weight compare with the loaded model's: the
    ``orig`` arm takes them from the stock snapshot, and this says what the historical master held instead."""
    state = model.state_dict()
    compared, differing, absent = 0, [], 0
    for file in sorted(Path(master).glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as handle:
            for key in handle.keys():
                if key in skipped:
                    continue
                if key not in state:
                    absent += 1
                    continue
                compared += 1
                stored = handle.get_tensor(key)
                live = state[key]
                if stored.shape != live.shape or not torch.equal(stored.to(live.device, live.dtype), live):
                    differing.append(key)
    return {
        "compared": compared,
        "differing": len(differing),
        "first_differing": differing[:5],
        "master_keys_not_in_model": absent,
    }


def initialize_arm(model: nn.Module, plan: Mapping[str, Any], device: str) -> dict[str, Any]:
    """Wrap ``model``'s decoder linears on the arm's fixed affine grid and give them the arm's step-0 master.

    ``orig`` reads the continuous master and its calibrated affine parameters. ``centered`` and ``cpdi`` read the
    packed checkpoint alone: its codes, scales and zero points. Every other tensor stays the loaded model's, and
    is frozen. Raises unless all layers are set and the arm deploys exactly ``start_snap_sha256``. Returns the
    audit, with the step-0 codes under ``codes_0`` and the buffers under ``scales`` and ``zero_points``.
    """
    arm = plan[AFFINE_SFT_KEY]
    prefixes = tuple(plan["quantizer"]["allowed_target_prefixes"])
    manifest = build_affine_module_manifest(model, group_size=AFFINE_GROUP_SIZE, allowed_target_prefixes=prefixes)
    if manifest["summary"]["violations"]:
        raise RuntimeError(f"affine manifest violations: {manifest['summary']['violations']}")
    shapes = {
        module["path"]: (int(module["weight_shape"][0]), int(module["weight_shape"][1]) // AFFINE_GROUP_SIZE)
        for module in manifest["modules"]
        if module["quantized"]
    }
    paths = list(shapes)
    with contextlib.ExitStack() as stack:
        if arm["arm"] == "orig":
            scales, zero_points, params = verify_affine_params(
                arm["affine_params_file"], arm["affine_params_sha256"], shapes
            )
            master = Path(arm["master_checkpoint"])
            master_sha = file_sha256(master / PACKED_WEIGHTS_FILE)
            if master_sha != arm["master_sha256"]:
                raise ValueError(f"{master}: SHA-256 {master_sha} is not the pinned master_sha256")
            holders = fixed_clip_health.open_weights(stack, master, [f"{path}.weight" for path in paths])

            def start_weight(path: str) -> Tensor:
                return holders[f"{path}.weight"].get_tensor(f"{path}.weight")

            inputs = {
                "master_checkpoint": str(master),
                "master_sha256": master_sha,
                "affine_params": params,
                "master_non_decoder_vs_loaded_model": master_non_decoder_differences(
                    master, model, [f"{path}.weight" for path in paths]
                ),
            }
        else:
            reject_reachable_paths(arm["isolated_from"])
            packed = verify_packed_checkpoint(Path(arm["packed_checkpoint"]), arm["packed_sha256"], paths)
            handle = stack.enter_context(safe_open(packed["file"], framework="pt"))
            scales, zero_points = {}, {}
            for path in paths:
                scale, zero = read_packed_grid(handle, path)
                if tuple(scale.shape) != shapes[path]:
                    raise ValueError(f"{path}: packed grid {tuple(scale.shape)} is not the model's {shapes[path]}")
                scales[path], zero_points[path] = scale, zero

            def start_weight(path: str) -> Tensor:
                return qep.build_centered_weight(
                    read_packed_codes(handle, path, device), scales[path].to(device), zero_points[path].to(device)
                )

            params = {
                "file": packed["file"],
                "sha256": packed["sha256"],
                "bytes": packed["bytes"],
                "layers": len(paths),
                "groups": sum(int(tensor.numel()) for tensor in scales.values()),
                "tensor_names_and_shapes_sha256": named_digest_sha256(
                    {path: hashlib.sha256(repr(tuple(shapes[path])).encode("utf-8")).digest() for path in paths}
                ),
            }
            inputs = {"packed_checkpoint": packed}

        wrap = wrap_decoder_linears_affine(model, scales, zero_points, allowed_target_prefixes=prefixes)
        layers = wrapped_layers(model)
        if sorted(layers) != sorted(paths) or len(paths) != int(plan["quantizer"]["expected_wrapped_linears"]):
            raise RuntimeError(
                f"wrapped {len(layers)} affine linears, expected {plan['quantizer']['expected_wrapped_linears']}"
            )
        with torch.no_grad():
            for path, layer in layers.items():
                weight = start_weight(path)
                if weight.dtype != torch.bfloat16 or weight.shape != layer.weight.shape:
                    raise ValueError(f"{path}: start weight is {weight.dtype} {tuple(weight.shape)}")
                layer.weight.copy_(weight.to(layer.weight.device))
    init = qep.apply_qep_arm_init_to_model(
        model,
        QEP_INIT_KIND[arm["arm"]],
        base_seed=arm["dither_seed"] if arm["arm"] == "cpdi" else 0,
        expected_snap_sha256=arm["start_snap_sha256"],
        work_device=device,
    )
    with torch.no_grad():
        codes_0 = {
            path: affine_quantize_to_codes(
                layer.weight.detach().to(device), layer.affine_scales.to(device), layer.affine_zero_points.to(device)
            ).cpu()
            for path, layer in layers.items()
        }
    return {
        "arm": arm["arm"],
        "inputs": inputs,
        "params_binding": params,
        "wrap": wrap,
        "init": {**init, "arm": arm["arm"]},
        "step0_snap_sha256": init["step0_snap_sha256"],
        "affine_buffers_sha256": affine_buffers_sha256(model),
        "non_decoder_sha256": non_decoder_sha256(model),
        "codes_0": codes_0,
        "scales": scales,
        "zero_points": zero_points,
    }


def arm_loader(
    original: Callable[..., Any], halo: Mapping[str, Any], plan: Mapping[str, Any], state: dict[str, Any]
) -> Callable[..., Any]:
    """Halo's policy loader followed by :func:`initialize_arm`, the run's quantizer sidecar and its arm record.

    A resume must come from the run's own output directory, whose sidecar must record the same binding; Halo then
    loads that checkpoint's master over the step-0 one set here.
    """
    output_dir = Path(plan["output_dir"])
    resume_from = halo.get("resume_from_checkpoint")

    def load(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        model, tokenizer = _result_model(result)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        audit = initialize_arm(model, plan, device)
        arm = plan[AFFINE_SFT_KEY]
        binding = build_affine_quantizer_binding(
            params_binding=audit["params_binding"],
            start_checkpoint=str(arm.get("master_checkpoint") or arm["packed_checkpoint"]),
            start_snap_sha256=arm["start_snap_sha256"],
            wrapped_layers=len(audit["codes_0"]),
            allowed_target_prefixes=tuple(plan["quantizer"]["allowed_target_prefixes"]),
        )
        if resume_from:
            resume = output_dir if resume_from is True else Path(str(resume_from))
            if resume.resolve() != output_dir.resolve() and output_dir.resolve() not in resume.resolve().parents:
                raise ValueError(f"{resume} is not a checkpoint of {output_dir}: a run resumes only from its own")
            sidecar = common.find_checkpoint_sidecar(resume)
            if sidecar is None:
                raise ValueError(f"no {common.QUANTIZER_SIDECAR} beside the resumed checkpoint {resume}")
            recorded = json.loads(sidecar.read_text(encoding="utf-8")).get("quantizer") or {}
            verify_affine_sidecar_binding(recorded, binding, str(sidecar))
        record = {
            "stage": "sft",
            "arm": arm["arm"],
            "dither_seed": arm["dither_seed"],
            "mask_assistant_header": plan["mask_assistant_header"],
            "halo_config_sha256": arm["halo_config_sha256"],
            "non_decoder_source": arm["non_decoder_source"],
            "non_decoder_sha256": audit["non_decoder_sha256"],
            "affine_buffers_sha256": audit["affine_buffers_sha256"],
            "inputs": audit["inputs"],
            "isolated_from": arm["isolated_from"],
            common.START_SNAP_KEY: arm["start_snap_sha256"],
        }
        state["sidecar"] = str(common.write_quantizer_sidecar(output_dir, binding, record))
        state.update(
            resumed=bool(resume_from),
            manifest=audit["wrap"],
            model=model,
            tokenizer=tokenizer,
            affine_scales=audit.pop("scales"),
            affine_zero_points=audit.pop("zero_points"),
            codes_0=audit.pop("codes_0"),
            step0_snap_sha256=audit["step0_snap_sha256"],
            start_snap_check=f"byte-exact match to start_snap_sha256 (arm={arm['arm']})",
            affine_quantizer_binding=binding,
            arm_audit={key: value for key, value in audit.items() if key not in ("wrap", "params_binding")},
        )
        print(
            f"[affine-sft:{arm['arm']}] step-0 master set on {len(state['codes_0'])} layers, "
            f"deployed decoder {audit['step0_snap_sha256'][:16]}, non-decoder {audit['non_decoder_sha256'][:16]}",
            flush=True,
        )
        return result

    return load


# ---------------------------------------------------------------------------
# Parity record
# ---------------------------------------------------------------------------


def code_flip_stats(model: nn.Module, codes_0: Mapping[str, Tensor], device: str) -> dict[str, Any]:
    """How far the deployed codes of ``model`` are from ``codes_0``, with the digest of the deployed decoder."""
    total = flips = multi = touched = 0
    digests: dict[str, bytes] = {}
    with torch.no_grad():
        for path, layer in wrapped_layers(model).items():
            scales, zero_points = layer.affine_scales.to(device), layer.affine_zero_points.to(device)
            codes = affine_quantize_to_codes(layer.weight.detach().to(device), scales, zero_points)
            distance = (codes.to(torch.int16) - codes_0[path].to(device=device, dtype=torch.int16)).abs()
            changed = int((distance > 0).sum().item())
            total += codes.numel()
            flips += changed
            multi += int((distance > 1).sum().item())
            touched += int(changed > 0)
            digests[f"{path}.weight"] = bf16_bytes_sha256(affine_dequantize(codes, scales, zero_points))
    return {
        "codes": total,
        "flips": flips,
        "code_flip_rate": flips / max(1, total),
        "flips_of_two_or_more_bins": multi,
        "layers_with_flips": touched,
        "layers": len(digests),
        "snapped_decoder_linear_sha256": named_digest_sha256(digests),
    }


def checkpoint_file_audit(
    checkpoint: Path,
    scales: Mapping[str, Tensor],
    zero_points: Mapping[str, Tensor],
    device: str,
    live: Optional[nn.Module] = None,
) -> dict[str, Any]:
    """A saved checkpoint read back from its files: its buffers must be the calibrated ones. Returns the digest it
    deploys and, given the model it was saved from, how many of its master weights are not that model's bytes."""
    buffers = verify_checkpoint_buffers_unchanged(checkpoint, scales, zero_points)
    keys = [f"{path}.weight" for path in scales]
    layers = wrapped_layers(live) if live is not None else {}
    digests: dict[str, bytes] = {}
    unequal = 0
    with contextlib.ExitStack() as stack:
        holders = fixed_clip_health.open_weights(stack, Path(checkpoint), keys)
        for path, key in zip(scales, keys, strict=True):
            scale, zero = scales[path].to(device), zero_points[path].to(device)
            weight = holders[key].get_tensor(key).to(device)
            codes = affine_quantize_to_codes(weight, scale, zero)
            digests[key] = bf16_bytes_sha256(affine_dequantize(codes, scale, zero))
            if live is not None:
                unequal += int(not torch.equal(weight, layers[path].weight.detach().to(device)))
    return {
        **buffers,
        "checkpoint": str(checkpoint),
        "snapped_decoder_linear_sha256": named_digest_sha256(digests),
        "master_weights_not_equal_to_live": unequal if live is not None else None,
    }


def parity_observer(plan: Mapping[str, Any]) -> Callable[[Any, dict[str, Any]], Optional[Callable[[], None]]]:
    """A ``train_sft`` observer recording what the matched arms are compared on: the step-1 gradient digest, the
    optimizer groups (a decaying group raises), non-finite log values, and at every save the live buffers and the
    code flips since step 0. It also has the trainer save at the plan's intermediate checkpoint step."""
    intermediate = plan[AFFINE_SFT_KEY]["intermediate_checkpoint_step"]

    def observe(trainer: Any, state: dict[str, Any]) -> None:
        import transformers  # noqa: PLC0415

        state.update(non_finite_events=0, optimizer_groups=[], checkpoint_audits={})
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        class Parity(transformers.TrainerCallback):
            def on_pre_optimizer_step(self, args, trainer_state, control, model=None, **kw):
                step = int(trainer_state.global_step) + 1
                groups = qep.summarize_param_groups(trainer.optimizer)
                if len(state["optimizer_groups"]) < 3:
                    state["optimizer_groups"].append({"step": step, "groups": groups})
                qep.require_zero_weight_decay(step, groups)
                if step == 1 and "step1_grad_parity" not in state:
                    state["step1_grad_parity"] = qep.compute_wrapped_grad_digest(state["model"])

            def on_step_end(self, args, trainer_state, control, **kw):
                if intermediate is not None and trainer_state.global_step == intermediate:
                    control.should_save = True
                return control

            def on_save(self, args, trainer_state, control, **kw):
                model = state["model"]
                state["checkpoint_audits"][str(int(trainer_state.global_step))] = {
                    "live_buffers": qep.verify_live_buffers_unchanged(
                        model, state["affine_scales"], state["affine_zero_points"]
                    ),
                    "live_codes": code_flip_stats(model, state["codes_0"], device),
                }

            def on_log(self, args, trainer_state, control, logs=None, **kw):
                for key, value in (logs or {}).items():
                    if key.endswith(("loss", "grad_norm")) and isinstance(value, float) and not math.isfinite(value):
                        state["non_finite_events"] += 1

        trainer.add_callback(Parity())

    return observe


def build_arm_report(plan: Mapping[str, Any], state: Mapping[str, Any], copy: Optional[Path] = None) -> dict[str, Any]:
    """The run's parity record, written beside its checkpoints (``edgethink_affine_sft_arm.json``) and to ``copy``.

    Each saved checkpoint is read back: its buffers must be the calibrated ones and it must deploy the decoder the
    live model deployed when it was saved. ``passed`` is the run's own invariants, not a comparison with an arm.
    """
    arm, record = plan[AFFINE_SFT_KEY], state.get("smoke") or {}
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    output_dir = Path(plan["output_dir"])
    audits: dict[str, Any] = {}
    for step, audit in state.get("checkpoint_audits", {}).items():
        checkpoint = output_dir / f"checkpoint-{step}"
        audits[step] = dict(audit)
        if checkpoint.is_dir():
            # Only the last checkpoint still has its weights in the live model.
            live = state["model"] if int(step) == int(record.get("global_step") or -1) else None
            saved = checkpoint_file_audit(
                checkpoint, state["affine_scales"], state["affine_zero_points"], device, live
            )
            audits[step]["saved"] = saved
            audits[step]["saved_deploys_what_was_live"] = (
                saved["snapped_decoder_linear_sha256"] == audit["live_codes"]["snapped_decoder_linear_sha256"]
            )
    logs = record.get("logs", [])
    train_curve = [{"step": int(entry["step"]), **{key: entry.get(key) for key in STEP_SCALARS}}
                   for entry in logs if "loss" in entry]  # fmt: skip
    evals = {str(int(entry["step"])): entry["eval_loss"] for entry in logs if "eval_loss" in entry}
    groups = state.get("optimizer_groups", [])
    steps = record.get("steps", [])
    init = state["arm_audit"]["init"]
    report = {
        "stage": "affine_sft_arm",
        "arm": arm["arm"],
        "dither_seed": arm["dither_seed"],
        "output_dir": str(output_dir),
        "resumed": bool(state.get("resumed")),
        "mask_assistant_header": plan["mask_assistant_header"],
        "header_masking_stats": state.get("header_masking_stats"),
        "wrapped_linears": len(state["codes_0"]),
        "step0_snap_sha256": state["step0_snap_sha256"],
        "affine_buffers_sha256": state["arm_audit"]["affine_buffers_sha256"],
        "non_decoder_sha256": state["arm_audit"]["non_decoder_sha256"],
        "non_decoder_source": arm["non_decoder_source"],
        "halo_config_sha256": arm["halo_config_sha256"],
        "inputs": state["arm_audit"]["inputs"],
        "isolated_from": arm["isolated_from"],
        "init": {key: value for key, value in init.items() if key != "arm_c_dither_stats"},
        "dither": init.get("arm_c_dither_stats"),
        "step1_grad_parity": state.get("step1_grad_parity"),
        "step0_eval_loss": evals.get("0"),
        "eval_loss_by_step": evals,
        "step1_log": next((row for row in train_curve if row["step"] == 1), None),
        "train_curve": train_curve,
        "optimizer_groups_first_step": groups[0] if groups else None,
        "non_finite_events": state.get("non_finite_events"),
        "checkpoints": audits,
        "global_step": record.get("global_step"),
        "stopped_at_step": state.get("stopped_at_step"),
        "final_checkpoint": state.get("final_checkpoint"),
        "aborted": state.get("aborted"),
        "trainer_class": record.get("trainer_class"),
        "optimizer_class": record.get("optimizer_class"),
        "gradients_first_steps": record.get("gradients"),
        "peak_reserved_bytes": max((step["peak_reserved"] or 0 for step in steps), default=0),
        "seconds_per_step": [step["seconds"] for step in steps][:400],
        "train_seconds": record.get("run_seconds"),
    }
    report["passed"] = bool(
        report["non_finite_events"] == 0
        and not report["aborted"]
        and audits
        and all(audit.get("saved_deploys_what_was_live") for audit in audits.values())
        and not any(audit["saved"]["master_weights_not_equal_to_live"] for audit in audits.values())
        and init["total_code_mismatches"] == 0
        and report["step0_snap_sha256"] == arm["start_snap_sha256"]
        and (report["step1_grad_parity"] is not None or report["resumed"])
    )
    for path in (output_dir / ARM_REPORT_FILE, copy):
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def compare_arm_reports(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Whether matched arms started and were fed alike. ``passed`` needs the bit-exact invariants and the token
    exposure to agree; the step-0 and step-1 scalars are reported with their spread, since a GPU backward pass is
    not bit-reproducible."""
    arms = [str(report["arm"]) for report in reports]
    invariants = {
        field: {arm: report.get(field) for arm, report in zip(arms, reports, strict=True)}
        for field in INVARIANT_FIELDS
    }
    equal = {field: len({json.dumps(value, sort_keys=True) for value in by_arm.values()}) == 1
             for field, by_arm in invariants.items()}  # fmt: skip
    exposure = {
        arm: [(row["step"], row["num_unmasked_output_tokens_seen"]) for row in report.get("train_curve", [])]
        for arm, report in zip(arms, reports, strict=True)
    }
    shared_steps = min((len(rows) for rows in exposure.values()), default=0)
    equal["supervised_token_exposure"] = shared_steps > 0 and (
        len({json.dumps(rows[:shared_steps]) for rows in exposure.values()}) == 1
    )
    # The mask's counts cover a whole run, so they are compared between runs of one length only.
    masking = {json.dumps(report.get("header_masking_stats"), sort_keys=True) for report in reports}
    equal["header_masking_stats"] = len(masking) == 1 or len({len(rows) for rows in exposure.values()}) > 1
    scalars: dict[str, Any] = {}
    for name, read in (
        ("step0_eval_loss", lambda report: report.get("step0_eval_loss")),
        ("step1_loss", lambda report: (report.get("step1_log") or {}).get("loss")),
        ("step1_grad_norm", lambda report: (report.get("step1_log") or {}).get("grad_norm")),
        ("step1_grad_sha256", lambda report: (report.get("step1_grad_parity") or {}).get("grad_sha256")),
        ("step1_grad_l2_norm", lambda report: (report.get("step1_grad_parity") or {}).get("grad_l2_norm")),
    ):
        values = {arm: read(report) for arm, report in zip(arms, reports, strict=True)}
        numbers = [value for value in values.values() if isinstance(value, (int, float))]
        scalars[name] = {
            "by_arm": values,
            "identical": len({json.dumps(value) for value in values.values()}) == 1,
            "spread": max(numbers) - min(numbers) if len(numbers) == len(values) and numbers else None,
        }
    return {
        "arms": arms,
        "invariants": invariants,
        "equal": equal,
        "steps_compared_for_exposure": shared_steps,
        "scalars": scalars,
        "every_arm_passed": all(bool(report.get("passed")) for report in reports),
        "passed": len(set(arms)) == len(arms) > 1 and all(equal.values()),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("snap-and-pack", help="pack a master's or a snapped export's decoder, decoder only")
    pack.add_argument("--source", type=Path, required=True)
    pack.add_argument("--affine-params", type=Path, required=True)
    pack.add_argument("--affine-params-sha256", required=True)
    pack.add_argument("--start-snap-sha256", required=True)
    pack.add_argument("--out-dir", type=Path, required=True)
    pack.add_argument("--out", type=Path, required=True)
    compare = commands.add_parser("compare-arms", help="compare the arm records of matched runs")
    compare.add_argument("reports", type=Path, nargs="+")
    compare.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "snap-and-pack":
        report = snap_and_pack(
            args.source, args.affine_params, args.affine_params_sha256, args.start_snap_sha256, args.out_dir
        )
    else:
        report = compare_arm_reports([json.loads(path.read_text(encoding="utf-8")) for path in args.reports])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in ("invariants", "scalars")}, indent=2))
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
