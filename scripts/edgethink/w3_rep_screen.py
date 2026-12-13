"""Prompt 20b: a uniform W3 g=32 representation screen and projection-only B1 interpolation.

    python scripts/edgethink/w3_rep_screen.py prep --out /mnt/halo/rep_screen_20b/prep.json   # Modal CPU, read-only
    python scripts/edgethink/w3_rep_screen.py submit-stage1 --bucket johannn05/edgethink-runs  # prints the job
    python scripts/edgethink/w3_rep_screen.py submit-stage2 --bucket johannn05/edgethink-runs  # prints the job

``prep`` compares every tensor outside the 258 decoder linears across B1's pinned checkpoints 300 and 600 and the
stock snapshot, and describes ``optimizer.pt`` without reading meaning into it. ``stage1`` (one GPU job, 40 min)
scores each candidate of :func:`stage1_candidates` on ACT-weighted error, saturation, codebook use and bits per
weight (Tier 1A), then the strongest on an exact full-vocabulary KL probe (Tier 1B). ``stage2`` (45 min) serves the
two or three best by :func:`select_stage2` on the frozen ``dev_math`` and MMLU-Pro rows. Snapped weights live only
in ``/tmp`` of a job. Both jobs run Halo's vLLM image with the private bucket at ``/outputs``; the submit commands
are dry runs unless ``--submit``. A diagnostic: nothing here trains, and the active grid is untouched.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import torch
import transformers
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import activation_moments  # noqa: E402
import export_w3_ptq  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import hf_jobs_snap_sweep as sweep  # noqa: E402
import hf_jobs_vllm as vllm_jobs  # noqa: E402
import teacher_kl_probe as kl_probe  # noqa: E402
import three_way_scorer as scorer  # noqa: E402
from integrations.halo.runtime_patch import gemma4_attn_implementation  # noqa: E402
from quantization.fixed_clip import (  # noqa: E402
    SCALE_POLICIES,
    bf16_bytes_sha256,
    load_exploratory_quantizer,
    verify_clip_factors,
)
from quantization.mixed_precision import (  # noqa: E402
    TRAINING_STATE_SUFFIXES,
    WEIGHT_SUFFIX,
    load_channel_weights,
    measure_snap_error,
    module_kind,
    named_digest_sha256,
    plan_mixed_precision,
    summarize_snap_error,
)
from quantization.ste import SCALE_CLAMP_MIN, TARGET_MODULES, snap_weight  # noqa: E402
from quantization.w3_representations import (  # noqa: E402
    AFFINE_8,
    PHYSICAL_STORAGE,
    SIGNED_8,
    SYMMETRIC_7,
    GridSnap,
    apply_smoothing,
    bpw_accounting,
    choose_smoothing,
    codebook_counts,
    codebook_utilization,
    refine_scales,
    saturation_counts,
    saturation_rates,
    smoothed_moments,
    snap_affine8,
    snap_signed8,
    snap_symmetric7,
    verify_on_grid,
)

MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"
B1_QUANTIZER = REPO_ROOT / "configs" / "edgethink" / "exploratory" / "pilot_b1_w4_attn_down_act.json"
DEFAULT_ROWS_DIR = REPO_ROOT / "artifacts" / "act_calibration" / "rows"
DEFAULT_SANITY = REPO_ROOT / "artifacts" / "generation" / "sanity.json"
OUTPUT_MOUNT = jobs.OUTPUT_MOUNT
REMOTE_REPO = jobs.REMOTE_REPO
REMOTE_ROOT = "rep_screen_20b"
WORK_DIR = "/tmp/rep20b"
SOURCE_ROOT = "/tmp/rep20b_sources"
CANDIDATE_ROOT = "/tmp/rep20b_candidates"
FLAVOR = "rtx-pro-6000"
STAGES = {
    "stage1": {
        "job": "edgethink-20b-rep-screen", "timeout": "40m", "inputs": ("calibration_rows.jsonl", "probe_rows.jsonl"),
    },
    "stage2": {"job": "edgethink-20b-behav-screen", "timeout": "45m", "inputs": ()},
}
JOB_FILES = (
    "scripts/edgethink/w3_rep_screen.py", "scripts/edgethink/three_way_scorer.py",
    "scripts/edgethink/teacher_kl_probe.py", "scripts/edgethink/activation_moments.py",
    "scripts/edgethink/modal_train_eval.py", "scripts/edgethink/export_w3_ptq.py",
    "scripts/edgethink/hf_jobs_snap_sweep.py", "quantization/w3_representations.py",
)  # fmt: skip
STOCK_SOURCE = {"model": jobs.MODEL_ID, "revision": jobs.MODEL_REVISION}
MASTER_PATHS = {"b1_600": "tmp_20b/b1_step600_master", "b1_300": "tmp_20b/b1_step300_master"}
STOCK_MOMENTS = "calibration/act_full/activation_moments.safetensors"
B1_CLIP_FACTORS = "calibration/act_full/stock_w4_attn_down_act.clip_factors.safetensors"
B1_MOMENTS_NAME = "activation_moments_b1_600.safetensors"
REFERENCE_DIGESTS = {  # snaps of the 258 decoder linears recorded by earlier runs (RUN_LOG, logs/15b)
    "0": "846965edb35a2fc2f82e966bf1992a17f1588d3220ce704abac3ba371c348834",
    "b1_grid_stock": "c8a33105639ca3d530771f99948ca229f46295790119c3c6f722f584823951b3",
    "b1_600_ref": "33ed86c4f08f85c9de1c6db06a94ca064e2a798bc849fb37476048e99c9bd96f",
    "b1_300_ref": "89ff8e116ec160c3e6b285fd6104a85bd028fe5e2a55861d23a47abd25562e17",
}
UNIFORM_GROUP_SIZE = 32
INTERPOLATION_ALPHAS = (0.3, 0.5, 0.7)
INTERPOLATION_LABEL = "projection_only_interpolation"
STAGE2_LABEL = "snapped BF16 behavioral evaluation (simulated numerical grid; physical packing not verified)"
STAGE2_SUITES = {"dev_math": 150, "mmlu_pro_non_math": 240}
TIER1B_BUDGET_SECONDS = 32 * 60  # of the job's 40 minutes, measured from the start of the in-job process
TIER1B_FIRST_ESTIMATE_SECONDS = 75.0
STAGE2_BUDGET_SECONDS = 42 * 60
STAGE2_CANDIDATE_ESTIMATE_SECONDS = 9 * 60
FP32_RELATIVE_TOLERANCE = 1e-5
BF16_MEAN_LOGIT_TOLERANCE = 1e-3
BF16_MAX_LOGIT_TOLERANCE = 0.05
GATE_TOKENS = 512
HASH_CHUNK_ELEMENTS = 1 << 26
LISTED_OPTIMIZER_ENTRIES = 400
PREP_DEFAULTS = {
    "ckpt_300": "/mnt/halo/runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-300",
    "ckpt_600": "/mnt/halo/runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600",
    "rotation": "/mnt/halo/runs/pilot_b1_w4_attn_down_act/checkpoint-600",
    "stock": "/mnt/halo/hf/hub/models--google--gemma-4-E4B-it/snapshots/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
}
# Representation of a uniform-grid candidate: its snap, whether its scales are refined, and its bit accounting.
REPRESENTATIONS = {
    "sym7": (snap_symmetric7, {}, SYMMETRIC_7, None),
    "signed8": (snap_signed8, {}, SIGNED_8, None),
    "affine8_int3": (snap_affine8, {"zero_point": "int3"}, AFFINE_8, "int3"),
    "affine8_bf16": (snap_affine8, {"zero_point": "bf16"}, AFFINE_8, "bf16"),
}
STOCK_REPRESENTATION_CANDIDATES = ("0", "1a", "1b", "2a", "2b", "2c")  # what candidate 4 picks its grid from
STOCK_WINNER_CANDIDATES = ("1a", "1b", "2a", "2b", "2c", "3", "4")  # 1c is a 4.0 bpw grid: never a winner

Sink = Callable[[str, Tensor], None]


def _candidate(name: str, label: str, family: str, **fields: Any) -> dict[str, Any]:
    spec = {
        "name": name, "label": label, "family": family, "base": "stock", "masters": {"stock": 1.0},
        "grid": "w3_g32", "representation": "sym7", "moments": "stock", "smoothing": False, "tier1a_only": False,
    }  # fmt: skip
    spec.update(fields)
    return spec


def stage1_candidates() -> list[dict[str, Any]]:
    """The fixed candidates of Stage 1; ``4`` and ``5c`` are resolved from Tier 1A (:func:`resolve_smoothed_best`,
    :func:`resolve_b1_combined`)."""
    stock, b1 = "stock_representation", "b1_uniform_w3"
    interpolations = [
        _candidate(
            f"6_a{round(alpha * 10):02d}", f"{INTERPOLATION_LABEL}: (1-a) W300 + a W600 at a={alpha}, B1 grid",
            "interpolation", base="b1_600", masters={"b1_300": round(1.0 - alpha, 6), "b1_600": alpha}, grid="b1",
            moments="b1", alpha=alpha,
        )
        for alpha in INTERPOLATION_ALPHAS
    ]  # fmt: skip
    return [
        _candidate("0", "7-level {-3..3}, ACT-searched clip (stock_w3_act_g32)", stock),
        _candidate("1a", "8-level signed {-4..3}, ACT-searched scale", stock, representation="signed8"),
        _candidate(
            "1b", "8-level affine {0..7}, 3-bit zero point, ACT-searched", stock, representation="affine8_int3"
        ),
        _candidate(
            "1c", "8-level affine {0..7}, BF16 offset (4.0 bpw), ACT-searched", stock, representation="affine8_bf16",
            tier1a_only=True,
        ),
        _candidate("2a", "7-level, iterated ACT-optimal scale", stock, representation="sym7_iter"),
        _candidate("2b", "8-level signed, iterated ACT-optimal scale", stock, representation="signed8_iter"),
        _candidate("2c", "8-level affine, iterated weighted (a*, z*)", stock, representation="affine8_int3_iter"),
        _candidate("3", "7-level ACT clip after intra-MLP power-of-two smoothing", stock, smoothing=True),
        _candidate("5a", "B1-600 master, uniform W3 g32 7-level, stock moments", b1, base="b1_600",
                   masters={"b1_600": 1.0}),
        _candidate("5b", "B1-600 master, uniform W3 g32 7-level, B1 moments", b1, base="b1_600",
                   masters={"b1_600": 1.0}, moments="b1"),
        *interpolations,
        _candidate("b1_600_ref", "B1 step 600 on its own grid", "reference", base="b1_600", masters={"b1_600": 1.0},
                   grid="b1", moments="b1"),
        _candidate("b1_300_ref", "B1 step 300 on its own grid", "reference", base="b1_300", masters={"b1_300": 1.0},
                   grid="b1", moments="b1"),
        _candidate("b1_grid_stock", "stock weights on the B1 grid (reference digest check)", "reference",
                   grid="b1", tier1a_only=True),
    ]  # fmt: skip


def pooled_error(record: Mapping[str, Any], moments: str = "stock") -> Optional[float]:
    """The ratio-of-sums relative ACT-weighted error over all 258 layers, or ``None`` without a result."""
    try:
        return float(record["tier1a"]["error"][moments]["all"]["relative_weighted_squared_error"]["of_sums"])
    except (KeyError, TypeError):
        return None


def _ranked(records: Mapping[str, Mapping[str, Any]], names: Sequence[str], moments: str = "stock") -> list[str]:
    scored = [(pooled_error(records[name], moments), name) for name in names if name in records]
    return [name for error, name in sorted((error, name) for error, name in scored if error is not None)]


def resolve_smoothed_best(records: Mapping[str, Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """Candidate ``4``: smoothing with the best grid of Tier 1A, the lowest pooled stock-moment error among
    :data:`STOCK_REPRESENTATION_CANDIDATES`. Redundant with ``3`` when that grid is ``0``'s; ``None`` without any."""
    ranked = _ranked(records, STOCK_REPRESENTATION_CANDIDATES)
    if not ranked:
        return None
    best = records[ranked[0]]["spec"]["representation"]
    spec = _candidate("4", f"{best} after intra-MLP smoothing (best Tier 1A grid: {ranked[0]})",
                      "stock_representation", representation=best, smoothing=True)  # fmt: skip
    if best == "sym7":
        spec["redundant_with"] = "3"
    return spec


def resolve_b1_combined(records: Mapping[str, Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """Candidate ``5c``: the B1-600 master on B1 moments with the best stock grid, smoothed when its smoothed form
    (``3`` or ``4``) beat it in Tier 1A. Redundant with ``5b`` when that is the same snap; ``None`` without a grid."""
    ranked = _ranked(records, STOCK_REPRESENTATION_CANDIDATES)
    if not ranked:
        return None
    best = records[ranked[0]]["spec"]["representation"]
    smoothed_error = pooled_error(records.get("3" if best == "sym7" else "4", {}))
    smoothed = smoothed_error is not None and smoothed_error < pooled_error(records[ranked[0]])
    spec = _candidate("5c", f"B1-600 master, {best}{' + smoothing' if smoothed else ''}, B1 moments", "b1_uniform_w3",
                      base="b1_600", masters={"b1_600": 1.0}, moments="b1", representation=best, smoothing=smoothed)
    if best == "sym7" and not smoothed:
        spec["redundant_with"] = "5b"
    return spec


def tier1b_order(records: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Tier 1B candidates in priority order: what is pruned for time goes last.

    Always ``0``, the top two stock winners of Tier 1A, ``5a``, ``5b``, ``5c``, the three interpolations and both B1
    references; failed, Tier-1A-only and redundant candidates are left out.
    """
    usable = {
        name for name, record in records.items()
        if "error" not in record and not record["spec"].get("tier1a_only") and not record["spec"].get("redundant_with")
    }  # fmt: skip
    winners = [name for name in _ranked(records, STOCK_WINNER_CANDIDATES) if name in usable][:2]
    order = ["0", "b1_600_ref", *winners[:1], "5a", "5b", "6_a05", "5c", *winners[1:], "6_a03", "6_a07", "b1_300_ref"]
    return [name for name in order if name in usable]


def should_prune(elapsed: float, durations: Sequence[float], budget: float = TIER1B_BUDGET_SECONDS) -> bool:
    """Whether one more candidate, at the mean of ``durations`` (a first guess before any), would pass ``budget``."""
    estimate = sum(durations) / len(durations) if durations else TIER1B_FIRST_ESTIMATE_SECONDS
    return elapsed + estimate > budget


def _mean_kl(record: Mapping[str, Any]) -> Optional[float]:
    try:
        return float(record["tier1b"]["kl_teacher"]["all"]["mean_kl"])
    except (KeyError, TypeError):
        return None


def select_stage2(stage1: Mapping[str, Any], max_candidates: int = 3) -> list[dict[str, Any]]:
    """The Stage 2 candidates by joint evidence, best first.

    A candidate needs a Tier 1B result and 258 of 258 layers on its grid. It must beat its family's reference on
    mean ``KL(pT || pQ)``: candidate ``0`` for the stock representations and B1-600 on uniform W3, B1-600 on its grid
    (``b1_600_ref``) for the interpolations; references and ``0`` itself, already served, are not candidates. One per
    family (the lowest KL, then the lowest pooled ACT error), at most ``max_candidates``, in order of KL.
    """
    records = stage1["candidates"]
    baselines = {
        "stock_representation": _mean_kl(records.get("0", {})),
        "b1_uniform_w3": _mean_kl(records.get("0", {})),
        "interpolation": _mean_kl(records.get("b1_600_ref", {})),
    }
    best: dict[str, tuple[float, float, str]] = {}
    for name, record in records.items():
        family, kl = record["spec"]["family"], _mean_kl(record)
        if family not in baselines or name == "0" or kl is None or "error" in record.get("tier1b", {}):
            continue
        if record.get("tier1a", {}).get("layers_on_grid") != record.get("tier1a", {}).get("layers"):
            continue
        if baselines[family] is not None and kl >= baselines[family]:
            continue
        key = (kl, pooled_error(record) or float("inf"), name)
        if family not in best or key < best[family]:
            best[family] = key
    chosen = sorted(best.values())[:max_candidates]
    return [
        {"name": name, "family": records[name]["spec"]["family"], "mean_kl_teacher": kl,
         "baseline_mean_kl": baselines[records[name]["spec"]["family"]]}
        for kl, _, name in chosen
    ]  # fmt: skip


class TensorSource:
    """Every tensor of a checkpoint directory's ``*.safetensors`` files, read one at a time."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.handles: dict[str, Any] = {}
        files = sorted(self.directory.glob(f"*{WEIGHT_SUFFIX}"))
        if not files:
            raise ValueError(f"{self.directory} holds no {WEIGHT_SUFFIX} file")
        for file in files:
            handle = safe_open(str(file), framework="pt")
            for key in handle.keys():
                if key in self.handles:
                    raise ValueError(f"{key} is in two weight files of {self.directory}")
                self.handles[key] = handle

    def get(self, key: str) -> Tensor:
        if key not in self.handles:
            raise ValueError(f"{self.directory} holds no tensor {key}")
        return self.handles[key].get_tensor(key)

    def shape(self, key: str) -> tuple[int, ...]:
        return tuple(self.handles[key].get_slice(key).get_shape())


@dataclass
class ScreenContext:
    """What a candidate is built from: the module paths, the sources, the moment sets, the B1 grid, the device."""

    targets: list[str]
    sources: dict[str, TensorSource]
    moments: dict[str, dict[str, Tensor]]
    b1_grid: Optional[dict[str, Any]]
    device: str


def target_paths(manifest: Path = MODULE_MANIFEST) -> list[str]:
    return list(json.loads(manifest.read_text(encoding="utf-8"))["wrap"]["wrapped_paths"])


def mlp_prefix(path: str) -> str:
    return path.rsplit(".", 1)[0]


def load_b1_grid(
    clip_file: Path, shapes: Mapping[str, tuple[int, ...]], config: Path = B1_QUANTIZER
) -> dict[str, Any]:
    """B1's exploratory quantizer with its clipping factors read from ``clip_file``, verified by SHA-256 and shape."""
    spec = load_exploratory_quantizer(config)
    spec = {**spec, "clip_factors": {**spec["clip_factors"], "file": str(clip_file)}}
    group_size = spec["group_size"]
    fixed = {
        path: (shape[0], shape[1] // group_size) for path, shape in shapes.items()
        if spec["scale_policy_by_kind"][module_kind(path)] == SCALE_POLICIES[1]
    }  # fmt: skip
    indices, binding = verify_clip_factors(spec, fixed)
    return {"spec": spec, "indices": indices, "factors": binding["factors"], "binding": binding}


def snap_b1(weight: Tensor, path: str, grid: Mapping[str, Any]) -> GridSnap:
    """``weight`` on B1's grid as the wrapped exploratory layer snaps it (``STEQuantizedLinear.snap_to_grid``)."""
    spec = grid["spec"]
    bits, group_size = spec["bits_by_kind"][module_kind(path)], spec["group_size"]
    clip = None
    if path in grid["indices"]:
        table = torch.tensor(grid["factors"], dtype=torch.float32, device=weight.device)
        clip = table[grid["indices"][path].to(device=weight.device, dtype=torch.int64)]
    snap = snap_weight(weight, bits, group_size, SCALE_CLAMP_MIN, clip, True)
    q_max = 2 ** (bits - 1) - 1
    return GridSnap(snap.codes, snap.scales, None, snap.snapped_weight, -q_max, q_max, group_size)


def snap_uniform(weight: Tensor, representation: str, channel_weights: Optional[Tensor]) -> GridSnap:
    """``weight`` on the uniform g=32 grid of ``representation`` (``<grid>`` or ``<grid>_iter``)."""
    snap, options, _, _ = REPRESENTATIONS[representation.removesuffix("_iter")]
    result = snap(weight, UNIFORM_GROUP_SIZE, channel_weights, **options)
    return refine_scales(weight, result, channel_weights) if representation.endswith("_iter") else result


def candidate_bpw(spec: Mapping[str, Any], modules: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Bits per weight of a candidate's decoder linears: the uniform grid's accounting, or B1's mixed plan."""
    if spec["grid"] == "w3_g32":
        _, _, (q_min, q_max), zero_point = REPRESENTATIONS[spec["representation"].removesuffix("_iter")]
        return bpw_accounting(q_max - q_min + 1, UNIFORM_GROUP_SIZE, zero_point)
    b1 = load_exploratory_quantizer(B1_QUANTIZER)
    plan = plan_mixed_precision(modules, b1["bits_by_kind"], default_bits=b1["default_bits"],
                                group_size=b1["group_size"])  # fmt: skip
    return {"packed_bpw": plan["decoder_linear"]["bpw"], "bits_by_kind": plan["bits_by_kind"],
            "group_size": plan["group_size"], "physical_storage": PHYSICAL_STORAGE}


def master_weight(spec: Mapping[str, Any], sources: Mapping[str, TensorSource], key: str, device: str) -> Tensor:
    """The candidate's BF16 master of ``key``: one source, or the float32 combination of several cast to BF16."""
    parts = spec["masters"]
    if len(parts) == 1 and next(iter(parts.values())) == 1.0:
        return sources[next(iter(parts))].get(key).to(device)
    total = sum(float(weight) * sources[name].get(key).to(device, torch.float32) for name, weight in parts.items())
    return total.to(torch.bfloat16)


def _merge_counts(into: dict[str, Any], part: Mapping[str, Any]) -> None:
    for key, value in part.items():
        if isinstance(value, list):
            into[key] = [a + b for a, b in zip(into[key], value)] if key in into else list(value)
        elif key == "q_min":
            into[key] = value
        else:
            into[key] = into.get(key, 0) + value


def build_candidate(
    spec: Mapping[str, Any],
    context: ScreenContext,
    *,
    smoothing: Optional[Mapping[str, Tensor]] = None,
    sink: Optional[Sink] = None,
) -> dict[str, Any]:
    """Snap the candidate's 258 decoder linears one at a time; hand each served BF16 tensor to ``sink``.

    Under smoothing ``up_proj`` and ``down_proj`` are snapped in the smoothed space (``down`` searched on
    ``d^2 h``) and measured after the smoothing is undone, against the unsmoothed master. Every error is measured
    with every moment set of ``context``. Grid ``master`` hands the masters over unsnapped and measures nothing.
    Raises ``ValueError`` on a layer off its grid.
    """
    errors: dict[str, dict[str, list[dict[str, float]]]] = {name: {} for name in context.moments}
    saturation: dict[str, dict[str, int]] = {}
    codebooks: dict[str, dict[str, Any]] = {}
    digests: dict[str, bytes] = {}
    pending: dict[str, tuple[Tensor, Tensor]] = {}
    on_grid = 0
    for path in context.targets:
        key, kind = f"{path}.weight", module_kind(path)
        if kind == "down_proj" and path in pending:
            master, weight = pending.pop(path)
        else:
            master = master_weight(spec, context.sources, key, context.device)
            weight = master
        factors = None if smoothing is None else smoothing.get(mlp_prefix(path))
        if factors is not None:
            factors = factors.to(context.device)
            if kind == "down_proj" and weight is master:
                raise ValueError(f"{key} comes before its up_proj: the smoothing of its MLP is not known yet")
        if factors is not None and kind == "up_proj":
            down_path = f"{mlp_prefix(path)}.down_proj"
            down_master = master_weight(spec, context.sources, f"{down_path}.weight", context.device)
            weight, smoothed_down = apply_smoothing(master, down_master, factors)
            pending[down_path] = (down_master, smoothed_down)
        if spec["grid"] == "master":
            served = weight
        else:
            if spec["grid"] == "b1":
                snap = snap_b1(weight, path, context.b1_grid)
            else:
                search = context.moments[spec["moments"]][path].to(context.device)
                if factors is not None and kind == "down_proj":
                    search = smoothed_moments(search, factors)
                snap = snap_uniform(weight, spec["representation"], search)
            try:
                verify_on_grid(snap)
            except ValueError as error:
                raise ValueError(f"{key}: {error}") from None
            on_grid += 1
            served = snap.snapped_weight
            restored = served.to(torch.float32)
            if factors is not None and kind == "up_proj":
                restored = restored / factors.unsqueeze(1)
            elif factors is not None and kind == "down_proj":
                restored = restored * factors.unsqueeze(0)
            for name, moments in context.moments.items():
                measured = measure_snap_error(master, restored, moments[path].to(context.device))
                errors[name].setdefault(kind, []).append(measured)
            _merge_counts(saturation.setdefault(kind, {}), saturation_counts(weight, snap))
            _merge_counts(codebooks.setdefault(kind, {}), codebook_counts(snap))
        digests[key] = bf16_bytes_sha256(served)
        if sink is not None:
            sink(key, served)
    if pending:
        raise ValueError(f"the smoothed {sorted(pending)[0]} is not among the targets")
    result: dict[str, Any] = {
        "layers": len(context.targets), "served_decoder_linear_sha256": named_digest_sha256(digests),
    }  # fmt: skip
    if spec["grid"] == "master":
        return result
    all_saturation: dict[str, int] = {}
    for counts in saturation.values():
        _merge_counts(all_saturation, counts)
    by_levels: dict[str, dict[str, Any]] = {}
    for kind, counts in codebooks.items():
        _merge_counts(by_levels.setdefault(str(len(counts["counts"])), {}), counts)
    result.update({
        "layers_on_grid": on_grid,
        "error": {
            name: {
                "all": summarize_snap_error([layer for kind in TARGET_MODULES for layer in by_kind.get(kind, [])]),
                "by_kind": {kind: summarize_snap_error(by_kind[kind]) for kind in TARGET_MODULES if kind in by_kind},
            }
            for name, by_kind in errors.items()
        },
        "saturation": {"all": saturation_rates(all_saturation),
                       "by_kind": {kind: saturation_rates(counts) for kind, counts in saturation.items()}},
        "codebook": {"by_kind": {kind: codebook_utilization(counts) for kind, counts in codebooks.items()},
                     "by_levels": {levels: codebook_utilization(counts) for levels, counts in by_levels.items()}},
    })  # fmt: skip
    return result


def choose_candidate_smoothing(spec: Mapping[str, Any], context: ScreenContext) -> tuple[dict[str, Tensor], dict]:
    """Per MLP, the smoothing factors :func:`choose_smoothing` picks for the candidate's grid and moments."""
    factors: dict[str, Tensor] = {}
    chosen: dict[str, int] = {}
    for path in context.targets:
        if module_kind(path) != "up_proj":
            continue
        prefix = mlp_prefix(path)
        up = master_weight(spec, context.sources, f"{path}.weight", context.device)
        down = master_weight(spec, context.sources, f"{prefix}.down_proj.weight", context.device)
        moments = context.moments[spec["moments"]][f"{prefix}.down_proj"].to(context.device)
        d, info = choose_smoothing(
            up, down, moments, lambda weight, cw: snap_uniform(weight, spec["representation"], cw).snapped_weight
        )
        factors[prefix] = d.cpu()
        chosen[info["chosen"]] = chosen.get(info["chosen"], 0) + 1
    exponents = torch.cat([value.log2() for value in factors.values()])
    return factors, {
        "mlps": len(factors), "chosen": chosen, "smoothed_channels_share": float((exponents != 0).float().mean()),
        "exponent_range": [float(exponents.min()), float(exponents.max())],
    }  # fmt: skip


def load_model(path: Path, device: str) -> nn.Module:
    """The checkpoint at ``path`` in BF16 for scoring, as ``three_way_scorer.trace_model`` loads it."""
    config = transformers.AutoConfig.from_pretrained(path)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, attn_implementation=gemma4_attn_implementation(config, scorer.TEXT_ATTENTION), dtype=torch.bfloat16
    )
    return model.to(device).eval()


def install_sink(model: nn.Module) -> Sink:
    """A sink that copies each served tensor into the model's parameter of the same name."""

    def sink(key: str, tensor: Tensor) -> None:
        with torch.no_grad():
            model.get_submodule(key.removesuffix(".weight")).weight.copy_(tensor)

    return sink


def trace_loaded(model: nn.Module, name: str, rows: Sequence[Mapping[str, Any]], positions: Sequence[Tensor],
                 device: str) -> scorer.ModelTrace:  # fmt: skip
    """The :class:`three_way_scorer.ModelTrace` of a loaded model, with its forward check."""
    started = time.monotonic()
    backbone, head = model.model, model.get_output_embeddings()
    config = model.config
    softcap = getattr(getattr(config, "text_config", config), "final_logit_softcapping", None)
    with torch.inference_mode():
        first = torch.tensor([list(rows[0]["input_ids"][: scorer.FORWARD_CHECK_TOKENS])], device=device)
        check = scorer.forward_check(model, backbone, head, softcap, first)
        hidden = [
            scorer.scored_hidden(backbone, row["input_ids"], spans, device) for row, spans in zip(rows, positions)
        ]
    notes = {
        "forward_check": check, "final_logit_softcapping": softcap, "seconds": round(time.monotonic() - started, 1),
    }  # fmt: skip
    return scorer.ModelTrace(name, hidden, head, softcap, notes)


def kl_summary(reference: scorer.ModelTrace, student: scorer.ModelTrace, tokens: Sequence[Tensor],
               groups: Sequence[str]) -> dict[str, Any]:  # fmt: skip
    """``KL(p_reference || p_student)`` pooled, per row and per category (``teacher_kl_probe.summarize_student``)."""
    as_teacher = scorer.ModelTrace("teacher", reference.hidden, reference.head, reference.softcap)
    stand_in = scorer.ModelTrace("master", reference.hidden, reference.head, reference.softcap)
    as_student = scorer.ModelTrace("student", student.hidden, student.head, student.softcap)
    fields = scorer.score_traces([as_teacher, stand_in, as_student], tokens)
    return kl_probe.summarize_student(fields, groups)


def smoothing_gate(model: nn.Module, factors: Mapping[str, Tensor], ids: Tensor) -> dict[str, Any]:
    """Whether smoothing leaves the model's function as it is, on real inputs, before anything is snapped.

    Each MLP of ``factors`` is run in float32 on its captured input with and without the transform; then the BF16
    model's logits are compared with every MLP smoothed. The model's weights are restored either way.
    """
    captured: dict[str, Tensor] = {}
    handles = [
        model.get_submodule(prefix).register_forward_pre_hook(
            lambda _, arguments, prefix=prefix: captured.__setitem__(prefix, arguments[0].detach())
        )
        for prefix in factors
    ]
    try:
        with torch.no_grad():
            reference = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits.float()
    finally:
        for handle in handles:
            handle.remove()
    worst_absolute = worst_relative = 0.0
    with torch.no_grad():
        for prefix, d in factors.items():
            mlp = copy.deepcopy(model.get_submodule(prefix)).float()
            inputs = captured[prefix].float()
            before = mlp(inputs)
            up, down = apply_smoothing(mlp.up_proj.weight, mlp.down_proj.weight, d)
            mlp.up_proj.weight.copy_(up)
            mlp.down_proj.weight.copy_(down)
            difference = float((mlp(inputs) - before).abs().max())
            worst_absolute = max(worst_absolute, difference)
            worst_relative = max(worst_relative, difference / max(1.0, float(before.abs().max())))
            del mlp
        originals = {}
        for prefix, d in factors.items():
            mlp = model.get_submodule(prefix)
            up_weight, down_weight = mlp.up_proj.weight, mlp.down_proj.weight
            originals[prefix] = (up_weight.detach().to("cpu", copy=True), down_weight.detach().to("cpu", copy=True))
            up, down = apply_smoothing(mlp.up_proj.weight, mlp.down_proj.weight, d.to(mlp.up_proj.weight.device))
            mlp.up_proj.weight.copy_(up)
            mlp.down_proj.weight.copy_(down)
        try:
            smoothed = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits.float()
        finally:
            for prefix, (up, down) in originals.items():
                mlp = model.get_submodule(prefix)
                mlp.up_proj.weight.copy_(up)
                mlp.down_proj.weight.copy_(down)
    logit_difference = (smoothed - reference).abs()
    result = {
        "mlps": len(factors),
        "tokens": int(ids.shape[1]),
        "fp32_mlp_max_abs_diff": worst_absolute,
        "fp32_mlp_max_relative_diff": worst_relative,
        "bf16_logits_max_abs_diff": float(logit_difference.max()),
        "bf16_logits_mean_abs_diff": float(logit_difference.mean()),
    }
    result["passed"] = bool(
        worst_relative < FP32_RELATIVE_TOLERANCE
        and result["bf16_logits_mean_abs_diff"] < BF16_MEAN_LOGIT_TOLERANCE
        and result["bf16_logits_max_abs_diff"] < BF16_MAX_LOGIT_TOLERANCE
    )
    return result


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` as indented JSON through a temporary file, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _failure(error: BaseException) -> dict[str, Any]:
    return {"error": f"{type(error).__name__}: {error}"[:500], "traceback": traceback.format_exc()[-1500:]}


class ModelHolder:
    """One loaded base model at a time, reloaded when a candidate needs another base."""

    def __init__(self, directories: Mapping[str, Path], device: str) -> None:
        self.directories, self.device = directories, device
        self.name: Optional[str] = None
        self.model: Optional[nn.Module] = None

    def ensure(self, name: str) -> nn.Module:
        if self.name != name:
            self.model = None
            if self.device != "cpu":
                torch.cuda.empty_cache()
            self.model, self.name = load_model(self.directories[name], self.device), name
        return self.model


def _master_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    return {**spec, "grid": "master", "smoothing": False}


def _master_key(spec: Mapping[str, Any]) -> str:
    parts = "+".join(f"{name}*{weight:g}" for name, weight in sorted(spec["masters"].items()))
    return f"{spec['base']}:{parts}"


STOCK_MASTER_KEY = _master_key({"base": "stock", "masters": {"stock": 1.0}})


def fetch_inputs(plan: Mapping[str, Any], output_mount: Path, work: Path, needed: Sequence[str]) -> dict[str, Path]:
    """The stock snapshot and the masters ``needed`` on the job's disk, and the calibration files beside them."""
    directories = {"stock": sweep.fetch_source("stock", plan["stock"], output_mount, Path(SOURCE_ROOT))}
    for name in needed:
        if name != "stock":
            source = {"bucket_path": plan["masters"][name]}
            directories[name] = sweep.fetch_source(name, source, output_mount, Path(SOURCE_ROOT))
    for key in ("stock_moments", "b1_clip_factors"):
        target = work / Path(plan[key]).name
        if not target.exists():
            shutil.copyfile(output_mount / vllm_jobs.check_bucket_path(plan[key]), target)
    return directories


def build_context(plan: Mapping[str, Any], directories: Mapping[str, Path], work: Path, b1_moments: Optional[Path],
                  device: str) -> ScreenContext:  # fmt: skip
    targets = target_paths()
    sources = {name: TensorSource(directory) for name, directory in directories.items()}
    moments = {"stock": load_channel_weights(work / Path(plan["stock_moments"]).name, targets)}
    if b1_moments is not None:
        moments["b1"] = load_channel_weights(b1_moments, targets)
    shapes = {path: sources["stock"].shape(f"{path}.weight") for path in targets}
    b1_grid = load_b1_grid(work / Path(plan["b1_clip_factors"]).name, shapes)
    return ScreenContext(targets, sources, moments, b1_grid, device)


def run_stage1(
    plan: Mapping[str, Any], *, output_mount: Path = Path(OUTPUT_MOUNT), work: Path = Path(WORK_DIR)
) -> dict[str, Any]:
    """Stage 1 inside the job. Every candidate's failure is recorded and the rest go on; the JSON is rewritten
    after every step, ending as ``stage1.json``."""
    started = time.monotonic()
    remote = output_mount / plan["remote_dir"]
    remote.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    modules = json.loads(MODULE_MANIFEST.read_text(encoding="utf-8"))["modules"]
    report: dict[str, Any] = {"stage": "stage1", "plan": dict(plan), "device": device, "torch": torch.__version__,
                              "transformers": transformers.__version__, "steps": {}, "candidates": {}}  # fmt: skip

    def elapsed() -> float:
        return time.monotonic() - started

    def save(final: bool = False) -> None:
        report["seconds"] = round(elapsed(), 1)
        write_json(remote / ("stage1.json" if final else "stage1.partial.json"), report)

    print(f"stage 1 estimate: fetch ~3 min, B1 moments ~1 min, Tier 1A ~20 s per candidate (19), Tier 1B "
          f"~{TIER1B_FIRST_ESTIMATE_SECONDS:.0f} s per candidate (11) within {TIER1B_BUDGET_SECONDS // 60} min",
          flush=True)
    clock = time.monotonic()
    try:
        directories = fetch_inputs(plan, output_mount, work, ["stock", *MASTER_PATHS])
    except Exception as error:  # nothing can be screened without the weights; say why
        report["steps"]["fetch"] = _failure(error)
        save(final=True)
        return report
    report["steps"]["fetch"] = {"seconds": round(time.monotonic() - clock, 1)}
    clock = time.monotonic()
    b1_moments = None
    try:
        described = activation_moments.collect(
            str(directories["b1_600"]), Path(plan["calibration_rows"]), work / "moments_b1", MODULE_MANIFEST, device
        )
        b1_moments = work / B1_MOMENTS_NAME
        shutil.copyfile(work / "moments_b1" / activation_moments.MOMENTS_NAME, b1_moments)
        shutil.copyfile(b1_moments, remote / B1_MOMENTS_NAME)
        report["steps"]["b1_moments"] = {key: value for key, value in described.items() if key != "by_kind"}
    except Exception as error:
        report["steps"]["b1_moments"] = _failure(error)
    report["steps"]["b1_moments"]["seconds"] = round(time.monotonic() - clock, 1)
    if device != "cpu":
        torch.cuda.empty_cache()
    try:
        context = build_context(plan, directories, work, b1_moments, device)
    except Exception as error:
        report["steps"]["context"] = _failure(error)
        save(final=True)
        return report
    report["steps"]["b1_grid"] = context.b1_grid["binding"]
    save()

    rows = scorer.read_rows(Path(plan["probe_rows"]))
    positions = [scorer.validate_row(row) for row in rows]
    tokens = [torch.tensor(row["input_ids"], dtype=torch.int64)[spans] for row, spans in zip(rows, positions)]
    groups = [str(row.get("group", "all")) for row in rows]
    gate_ids = torch.tensor([list(rows[0]["input_ids"][:GATE_TOKENS])], device=device)
    holder = ModelHolder(directories, device)
    smoothings: dict[str, dict[str, Tensor]] = {}
    records = report["candidates"]

    def tier1a(spec: dict[str, Any]) -> None:
        clock = time.monotonic()
        record: dict[str, Any] = {"spec": spec}
        records[spec["name"]] = record
        if spec.get("redundant_with"):
            record["skipped"] = f"redundant with {spec['redundant_with']}"
            return
        try:
            if any(name not in context.sources for name in spec["masters"]) or spec["moments"] not in context.moments:
                raise ValueError(f"the {spec['moments']} moments or a master of {sorted(spec['masters'])} are missing")
            factors = None
            if spec["smoothing"]:
                factors, record["smoothing"] = choose_candidate_smoothing(spec, context)
                model = holder.ensure(spec["base"])
                build_candidate(_master_spec(spec), context, sink=install_sink(model))
                record["gate"] = smoothing_gate(model, factors, gate_ids)
                if not record["gate"]["passed"]:
                    raise ValueError(f"the smoothing gate failed: {record['gate']}")
                smoothings[spec["name"]] = factors
            record["tier1a"] = build_candidate(spec, context, smoothing=factors)
            record["tier1a"]["bpw"] = candidate_bpw(spec, modules)
            reference = REFERENCE_DIGESTS.get(spec["name"])
            if reference is not None:
                digest = record["tier1a"]["served_decoder_linear_sha256"]
                record["tier1a"]["matches_recorded_digest"] = digest == reference
            if spec["family"] == "interpolation":
                record["tier1a"]["label"] = INTERPOLATION_LABEL
        except Exception as error:
            record.update(_failure(error))
        record["tier1a_seconds"] = round(time.monotonic() - clock, 1)
        print(f"tier 1A {spec['name']}: {pooled_error(record)} ({record.get('error', 'ok')}) "
              f"in {record['tier1a_seconds']} s", flush=True)
        save()

    for spec in stage1_candidates():
        tier1a(spec)
    for resolve in (resolve_smoothed_best, resolve_b1_combined):
        spec = resolve(records)
        if spec is not None:
            tier1a(spec)
    screened = [name for name, record in records.items() if record["spec"]["family"] != "reference"]
    report["tier1a_ranking"] = {
        "stock_moments": _ranked(records, screened), "b1_moments": _ranked(records, screened, "b1"),
    }  # fmt: skip

    order = tier1b_order(records)
    report["tier1b_order"] = order
    print(f"tier 1B: {len(order)} candidates, projected {len(order) * TIER1B_FIRST_ESTIMATE_SECONDS / 60:.0f} min "
          f"after {elapsed() / 60:.1f} min", flush=True)
    durations: list[float] = []
    traces: dict[str, scorer.ModelTrace] = {}
    master_kl: dict[str, Any] = {STOCK_MASTER_KEY: {"mean_kl": 0.0, "note": "the master is the teacher"}}
    try:
        stock = holder.ensure("stock")
        build_candidate(_master_spec(_candidate("stock", "", "")), context, sink=install_sink(stock))
        teacher = trace_loaded(stock, "teacher", rows, positions, device)
        traces[STOCK_MASTER_KEY] = teacher
        report["steps"]["teacher"] = teacher.notes
    except Exception as error:
        report["steps"]["teacher"] = _failure(error)
        order = []
    for name in order:
        record = records[name]
        if should_prune(elapsed(), durations):
            record["tier1b"] = {"pruned_for_time": True, "elapsed_seconds": round(elapsed(), 1)}
            continue
        clock = time.monotonic()
        spec = record["spec"]
        try:
            model = holder.ensure(spec["base"])
            key = _master_key(spec)
            if key not in traces:
                build_candidate(_master_spec(spec), context, sink=install_sink(model))
                traces[key] = trace_loaded(model, "master", rows, positions, device)
                master_kl[key] = kl_summary(teacher, traces[key], tokens, groups)["all"]
            built = build_candidate(spec, context, smoothing=smoothings.get(name), sink=install_sink(model))
            if built["served_decoder_linear_sha256"] != record["tier1a"]["served_decoder_linear_sha256"]:
                raise ValueError("the rebuilt candidate differs from its Tier 1A snap")
            student = trace_loaded(model, "student", rows, positions, device)
            record["tier1b"] = {
                "master": key,
                "kl_teacher": kl_summary(teacher, student, tokens, groups),
                "kl_master": kl_summary(traces[key], student, tokens, groups),
                "master_kl_from_teacher": master_kl[key],
                "forward_check": student.notes["forward_check"],
            }
            del student
        except Exception as error:
            record["tier1b"] = _failure(error)
        durations.append(time.monotonic() - clock)
        record["tier1b"]["seconds"] = round(durations[-1], 1)
        print(f"tier 1B {name}: KL {_mean_kl(record)} in {record['tier1b']['seconds']} s", flush=True)
        save()
    report["stage2_preview"] = select_stage2(report)
    report["passed"] = bool(order) and all("error" not in records[name].get("tier1b", {}) for name in order)
    save(final=True)
    return report


def write_candidate_dir(base: Path, out: Path, weights: Mapping[str, Tensor], aux: Path) -> dict[str, Any]:
    """A servable checkpoint: ``base``'s weight files with ``weights`` in place of their tensors, ``base``'s other
    files but training state, then every non-weight file of ``aux`` (the stock snapshot) over them. Raises
    ``ValueError`` when a tensor of ``weights`` is in no file of ``base``, or ``out`` is not empty."""
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    replaced: set[str] = set()
    for file in sorted(base.glob(f"*{WEIGHT_SUFFIX}")):
        with safe_open(str(file), framework="pt") as handle:
            metadata = handle.metadata()
        tensors = load_file(str(file))
        for key in set(tensors) & set(weights):
            if tensors[key].shape != weights[key].shape or tensors[key].dtype != weights[key].dtype:
                raise ValueError(f"{key}: {tuple(weights[key].shape)} {weights[key].dtype} does not replace "
                                 f"{tuple(tensors[key].shape)} {tensors[key].dtype}")  # fmt: skip
            tensors[key] = weights[key].to("cpu").contiguous()
            replaced.add(key)
        save_file(tensors, str(out / file.name), metadata=metadata)
    missing = sorted(set(weights) - replaced)
    if missing:
        raise ValueError(f"{len(missing)} tensors are in no weight file of {base}, e.g. {missing[0]}")
    for path in sorted(base.iterdir()):
        if path.is_file() and path.suffix not in (WEIGHT_SUFFIX, *TRAINING_STATE_SUFFIXES):
            shutil.copyfile(path, out / path.name)
    return {"replaced": len(replaced), "auxiliary_files": export_w3_ptq.copy_auxiliary_files(str(aux), None, out)}


def read_requests(path: Path) -> list[dict[str, Any]]:
    """The Stage 2 requests: exactly :data:`STAGE2_SUITES`, by suite. Raises ``ValueError`` on anything else."""
    rows = scorer.read_rows(path)
    counts: dict[str, int] = {}
    for row in rows:
        suite = row["id"].split("::", 1)[0]
        counts[suite] = counts.get(suite, 0) + 1
    if counts != STAGE2_SUITES:
        raise ValueError(f"{path} holds {counts}; Stage 2 answers {STAGE2_SUITES}")
    return rows


def run_stage2(
    plan: Mapping[str, Any],
    *,
    output_mount: Path = Path(OUTPUT_MOUNT),
    work: Path = Path(WORK_DIR),
    candidate_root: Path = Path(CANDIDATE_ROOT),
    run: Callable[[Sequence[str]], int] = lambda command: subprocess.run(list(command)).returncode,
) -> dict[str, Any]:
    """Stage 2 inside the job: snap each selected candidate to ``/tmp``, serve it, keep its completions, delete it."""
    started = time.monotonic()
    remote = output_mount / plan["remote_dir"]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    summary: dict[str, Any] = {"stage": "stage2", "label": STAGE2_LABEL, "plan": dict(plan), "candidates": {}}
    work.mkdir(parents=True, exist_ok=True)
    try:
        stage1 = json.loads((output_mount / plan["stage1_json"]).read_text(encoding="utf-8"))
        selected = select_stage2(stage1, plan["max_candidates"])
        summary["selected"] = selected
        specs = {entry["name"]: stage1["candidates"][entry["name"]]["spec"] for entry in selected}
        needed = sorted({name for spec in specs.values() for name in (spec["base"], *spec["masters"])})
        requests = work / "requests.jsonl"
        shutil.copyfile(output_mount / plan["requests"], requests)
        summary["requests"] = len(read_requests(requests))
        directories = fetch_inputs(plan, output_mount, work, needed)
        b1_moments = None
        if any(spec["moments"] == "b1" for spec in specs.values()):
            b1_moments = work / B1_MOMENTS_NAME
            shutil.copyfile(output_mount / plan["b1_moments"], b1_moments)
        context = build_context(plan, directories, work, b1_moments, device)
    except Exception as error:
        summary.update(_failure(error))
        write_json(remote / "summary.json", summary)
        return summary
    for entry in selected:
        name, clock = entry["name"], time.monotonic()
        result: dict[str, Any] = {"label": STAGE2_LABEL, "spec": specs[name]}
        summary["candidates"][name] = result
        if time.monotonic() - started + STAGE2_CANDIDATE_ESTIMATE_SECONDS > STAGE2_BUDGET_SECONDS:
            result["skipped_for_time"] = True
            continue
        out = candidate_root / name
        try:
            spec = specs[name]
            factors = choose_candidate_smoothing(spec, context)[0] if spec["smoothing"] else None
            weights: dict[str, Tensor] = {}
            built = build_candidate(
                spec, context, smoothing=factors, sink=lambda key, tensor: weights.__setitem__(key, tensor.cpu())
            )
            expected = stage1["candidates"][name]["tier1a"]["served_decoder_linear_sha256"]
            if built["served_decoder_linear_sha256"] != expected:
                raise ValueError("the snap differs from the one Stage 1 scored")
            if device != "cpu":
                torch.cuda.empty_cache()
            result["checkpoint"] = write_candidate_dir(directories[spec["base"]], out, weights, directories["stock"])
            del weights
            target = work / name
            target.mkdir(parents=True, exist_ok=True)
            description = {
                "model": str(out), "revision": None, "requests": str(requests),
                "out": str(target / "completions.jsonl"), "sanity": plan["sanity"], "concurrency": plan["concurrency"],
            }  # fmt: skip
            client = [sys.executable, str(SCRIPTS / "modal_train_eval.py"), json.dumps(description)]
            result["client_exit"] = run(client)
            result["passed"] = result["client_exit"] == 0
            destination = remote / name
            destination.mkdir(parents=True, exist_ok=True)
            for file in vllm_jobs.RESULT_FILES:
                if (target / file).exists():
                    shutil.copyfile(target / file, destination / file)
            write_json(destination / "candidate.json", {**result, "served_decoder_linear_sha256": expected})
        except Exception as error:
            result.update(_failure(error))
        finally:
            if out.exists():
                shutil.rmtree(out)
        result["seconds"] = round(time.monotonic() - clock, 1)
        print(f"stage 2 {name}: {'passed' if result.get('passed') else 'FAILED'} in {result['seconds']} s", flush=True)
        write_json(remote / "summary.json", summary)
    summary["passed"] = bool(selected) and all(result.get("passed") for result in summary["candidates"].values())
    summary["seconds"] = round(time.monotonic() - started, 1)
    write_json(remote / "summary.json", summary)
    return summary


def tensor_sha256(handle: Any, key: str, chunk_elements: int = HASH_CHUNK_ELEMENTS) -> str:
    """SHA-256 of a tensor's dtype, shape and bytes in row order, read a block of rows at a time."""
    view = handle.get_slice(key)
    shape, dtype = list(view.get_shape()), str(view.get_dtype())
    digest = hashlib.sha256(f"{dtype}{shape}".encode("utf-8"))
    if not shape:
        digest.update(handle.get_tensor(key).reshape(-1).view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()
    row = max(1, int(torch.tensor(shape[1:], dtype=torch.int64).prod())) if len(shape) > 1 else 1
    step = max(1, chunk_elements // row)
    for start in range(0, shape[0], step):
        block = view[start : start + step].contiguous().reshape(-1)
        digest.update(block.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def compare_non_targets(directories: Mapping[str, Path], target_keys: set[str]) -> dict[str, Any]:
    """Every tensor outside ``target_keys``, hashed in each directory one at a time, and where they differ."""
    handles = {name: {} for name in directories}
    for name, directory in directories.items():
        for file in sorted(Path(directory).glob(f"*{WEIGHT_SUFFIX}")):
            handle = safe_open(str(file), framework="pt")
            handles[name].update({key: handle for key in handle.keys()})
    keys = sorted(set().union(*(set(found) for found in handles.values())) - target_keys)
    identical, differing, missing = 0, [], {name: [] for name in directories}
    for key in keys:
        digests = {}
        for name in directories:
            if key in handles[name]:
                digests[name] = tensor_sha256(handles[name][key], key)
            else:
                missing[name].append(key)
        if len(digests) == len(directories) and len(set(digests.values())) == 1:
            identical += 1
        else:
            differing.append({"key": key, "sha256": digests})
    return {
        "non_target_tensors": len(keys),
        "identical_in_all": identical,
        "differing": differing[:50],
        "differing_count": len(differing),
        "missing": {name: found[:20] for name, found in missing.items()},
        "missing_count": {name: len(found) for name, found in missing.items()},
        "target_tensors_present": {name: len(target_keys & set(found)) for name, found in handles.items()},
    }


def _describe(value: Any, depth: int = 0) -> Any:
    if isinstance(value, Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch.")}
    if isinstance(value, Mapping) and depth < 3:
        items = list(value.items())
        described = {str(key): _describe(item, depth + 1) for key, item in items[:LISTED_OPTIMIZER_ENTRIES]}
        if len(items) > LISTED_OPTIMIZER_ENTRIES:
            described["..."] = f"{len(items) - LISTED_OPTIMIZER_ENTRIES} more"
        return described
    if isinstance(value, (list, tuple)) and depth < 3:
        return [_describe(item, depth + 1) for item in value[:LISTED_OPTIMIZER_ENTRIES]]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return type(value).__name__


def inspect_optimizer(path: Path, wrapped_shapes: Sequence[Sequence[int]]) -> dict[str, Any]:
    """What ``optimizer.pt`` holds, read memory-mapped: keys, the state of each parameter and the step counts.

    Nothing is loaded without ``mmap``. ``exp_avg_sq`` is reported as stored; no Fisher reading is claimed.
    """
    if not path.is_file():
        return {"present": False, "path": str(path)}
    try:
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except Exception as error:  # an archive that cannot be memory-mapped is described as such, not loaded whole
        return {"present": True, "path": str(path), "bytes": path.stat().st_size, "mmap_load": _failure(error)}
    report: dict[str, Any] = {"present": True, "path": str(path), "bytes": path.stat().st_size,
                              "top_level_keys": sorted(map(str, state)) if isinstance(state, Mapping) else None}
    entries = state.get("state", {}) if isinstance(state, Mapping) else {}
    shapes, steps, with_second_moment = [], set(), 0
    for entry in entries.values():
        moment = entry.get("exp_avg_sq") if isinstance(entry, Mapping) else None
        if isinstance(moment, Tensor):
            with_second_moment += 1
            shapes.append(list(moment.shape))
        step = entry.get("step") if isinstance(entry, Mapping) else None
        if step is not None:
            steps.add(float(step) if not isinstance(step, Tensor) else float(step.float().item()))
    report.update({
        "parameters_with_state": len(entries),
        "state_keys": sorted({str(key) for entry in entries.values() if isinstance(entry, Mapping) for key in entry}),
        "parameters_with_exp_avg_sq": with_second_moment,
        "exp_avg_sq_dtypes": sorted({str(entry["exp_avg_sq"].dtype) for entry in entries.values()
                                     if isinstance(entry, Mapping) and isinstance(entry.get("exp_avg_sq"), Tensor)}),
        "step_counts": sorted(steps),
        "exp_avg_sq_shapes_follow_the_manifest_order": shapes == [list(shape) for shape in wrapped_shapes],
        "param_groups": _describe(state.get("param_groups")) if isinstance(state, Mapping) else None,
        "structure": _describe({key: value for key, value in state.items() if key != "param_groups"})
        if isinstance(state, Mapping) else _describe(state),
        "semantics": "AdamW second-moment estimates as stored; not a Fisher information estimate",
    })  # fmt: skip
    return report


def run_prep(ckpt_300: Path, ckpt_600: Path, stock: Path, rotation: Path, out: Path) -> dict[str, Any]:
    """The read-only comparison of the two pinned B1 checkpoints with the stock snapshot, and their optimizer state."""
    started = time.monotonic()
    targets = target_paths()
    stock_tensors = TensorSource(stock)
    directories = {"ckpt_300": ckpt_300, "ckpt_600": ckpt_600, "stock": stock}
    report: dict[str, Any] = {
        "directories": {name: str(path) for name, path in directories.items()},
        "listing": {name: sorted(p.name for p in Path(path).iterdir()) for name, path in directories.items()},
        "comparison": compare_non_targets(directories, {f"{path}.weight" for path in targets}),
    }
    pinned = ckpt_600 / "pinned_sha256.txt"
    report["pinned_sha256_lists"] = pinned.read_text(encoding="utf-8").splitlines() if pinned.is_file() else None
    optimizer = ckpt_600 / "optimizer.pt"
    if not optimizer.is_file() and rotation.is_dir():
        report["rotation_listing"] = sorted(path.name for path in rotation.iterdir())
        optimizer = rotation / "optimizer.pt"
    report["optimizer"] = inspect_optimizer(optimizer, [stock_tensors.shape(f"{path}.weight") for path in targets])
    report["seconds"] = round(time.monotonic() - started, 1)
    write_json(out, report)
    return report


def stage_remote_dir(stage: str) -> str:
    return f"{REMOTE_ROOT}/{stage}"


def build_plan(stage: str, *, sanity: Sequence[Mapping[str, Any]] = (), concurrency: int = 96,
               max_candidates: int = 3) -> dict[str, Any]:  # fmt: skip
    """What a stage's job reads; every path is inside the job or relative to the bucket."""
    plan: dict[str, Any] = {
        "stage": stage, "remote_dir": stage_remote_dir(stage), "stock": dict(STOCK_SOURCE),
        "masters": dict(MASTER_PATHS), "stock_moments": STOCK_MOMENTS, "b1_clip_factors": B1_CLIP_FACTORS,
    }  # fmt: skip
    if stage == "stage1":
        plan |= {
            "calibration_rows": f"{WORK_DIR}/calibration_rows.jsonl", "probe_rows": f"{WORK_DIR}/probe_rows.jsonl",
            "tier1b_budget_seconds": TIER1B_BUDGET_SECONDS,
        }  # fmt: skip
    elif stage == "stage2":
        plan |= {
            "stage1_json": f"{stage_remote_dir('stage1')}/stage1.json",
            "b1_moments": f"{stage_remote_dir('stage1')}/{B1_MOMENTS_NAME}",
            "requests": f"{stage_remote_dir('stage2')}/requests.jsonl", "sanity": list(sanity),
            "concurrency": int(concurrency), "max_candidates": int(max_candidates),
        }  # fmt: skip
    else:
        raise ValueError(f"{stage!r} is not a stage; known: {sorted(STAGES)}")
    return plan


def job_shell_command(stage: str) -> str:
    """What a job runs: unpack the committed checkout, fetch its inputs, run the stage."""
    source = f"{OUTPUT_MOUNT}/{stage_remote_dir(stage)}/_inputs"
    files = " ".join(f"{source}/{name}" for name in (*STAGES[stage]["inputs"], "plan.json"))
    return (
        f"mkdir -p {REMOTE_REPO} {WORK_DIR} && "
        f"tar -xzf {source}/{jobs.CODE_ARCHIVE_NAME} -C {REMOTE_REPO} && "
        f"cp {files} {WORK_DIR}/ && "
        f"python3 -u {REMOTE_REPO}/scripts/edgethink/w3_rep_screen.py {stage} --plan {WORK_DIR}/plan.json"
    )


def job_command(stage: str, *, bucket: str, submit: bool = False) -> list[str]:
    """``hf jobs run`` for one stage, in the user's own namespace: no ``--namespace`` is ever passed."""
    return [
        "hf", "jobs", "run", "--detach" if submit else "--dry-run",
        "--name", STAGES[stage]["job"],
        "--flavor", FLAVOR,
        "--timeout", STAGES[stage]["timeout"],
        "--secrets", "HF_TOKEN",
        "-e", "HF_HOME=/tmp/hf",
        "-v", f"{jobs.bucket_uri(bucket)}:{OUTPUT_MOUNT}",
        jobs.VLLM_IMAGE,
        "--",
        "bash", "-lc", job_shell_command(stage),
    ]  # fmt: skip


def uncommitted_job_files(repo: Path = REPO_ROOT) -> list[str]:
    """The files a job runs that ``HEAD`` does not hold. The job's code is an archive of ``HEAD``."""
    listed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", *sorted({str(Path(name).parent) for name in JOB_FILES})],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.splitlines()  # fmt: skip
    return [name for name in JOB_FILES if name not in listed]


def submit(stage: str, args: argparse.Namespace, run_cli: jobs.Runner = jobs.run_cli) -> int:
    """Print the stage's job; with ``--submit`` check, pack, upload and submit it detached."""
    try:
        jobs.check_bucket(args.bucket)
        inputs = [vllm_jobs.require_uploadable(args.rows_dir / name) for name in STAGES[stage]["inputs"]]
        sanity = []
        if stage == "stage2":
            sanity = json.loads(vllm_jobs.require_uploadable(args.sanity).read_text(encoding="utf-8"))
        plan = build_plan(stage, sanity=sanity, max_candidates=args.max_candidates)
        command = job_command(stage, bucket=args.bucket, submit=args.submit)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    limit = jobs.parse_duration(STAGES[stage]["timeout"])
    ceiling = limit * vllm_jobs.DOLLARS_PER_HOUR[FLAVOR] / 3600
    print(f"{stage}: job {STAGES[stage]['job']}, {FLAVOR} for at most {STAGES[stage]['timeout']}: ${ceiling:.2f}")
    if not args.submit:
        print("# Dry run: nothing is uploaded and nothing is submitted.")
        print(shlex.join(command))
        return 0
    if shutil.which("hf") is None:
        raise SystemExit("the `hf` CLI is not on PATH: uv tool install 'huggingface_hub>=1.8.0', then hf auth login")
    dirty = jobs.tracked_changes()
    if dirty:
        raise SystemExit(f"{len(dirty)} tracked file(s) differ from HEAD and would not be in the archive: {dirty[:5]}")
    missing = uncommitted_job_files()
    if missing:
        raise SystemExit(f"HEAD does not hold {missing}: the job would not find them in its archive")
    archive = args.stage_dir / f"rep20b_{stage}_{jobs.CODE_ARCHIVE_NAME}"
    planned = args.stage_dir / f"rep20b_{stage}_plan.json"
    try:
        record = jobs.require_private_bucket(args.bucket, run_cli)
        print(f"bucket {record.get('id', args.bucket)}: private")
        packed = jobs.build_checkout_archive(archive)
        print(f"packed {packed['files']} committed files, {packed['bytes']:,} bytes, sha256 {packed['sha256'][:16]}")
        planned.write_text(json.dumps(plan) + "\n", encoding="utf-8", newline="\n")
        uploads = [(archive, jobs.CODE_ARCHIVE_NAME), *((path, path.name) for path in inputs), (planned, "plan.json")]
        for local, name in uploads:
            destination = jobs.bucket_uri(args.bucket, f"{plan['remote_dir']}/_inputs/{name}")
            result = run_cli(["hf", "buckets", "cp", str(local), destination])
            if result.returncode != 0:
                detail = result.stderr.strip()[:300]
                raise RuntimeError(f"upload to {destination} failed (exit {result.returncode}): {detail}")
            print(f"uploaded {destination}")
    except RuntimeError as error:
        print(f"stopped before the job was submitted: {error}")
        return 2
    try:
        print(shlex.join(command))
        job_id = jobs.submit_job(command, run_cli)
    except RuntimeError as error:
        print(f"submission failed: {error}")
        for leftover in jobs.active_jobs_named([STAGES[stage]["job"]], run_cli):
            print(f"cancel {leftover}: {'sent' if jobs.cancel_job(leftover, run_cli) else 'not accepted'}")
        return 3
    submitted = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"job {job_id} submitted {submitted}; to stop it: hf jobs cancel {job_id}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prep", help="Modal CPU, Volume at /mnt/halo: compare tensors, describe optimizer.pt")
    for name, default in PREP_DEFAULTS.items():
        prep.add_argument(f"--{name.replace('_', '-')}", type=Path, default=Path(default))
    prep.add_argument("--out", type=Path, required=True, help="the JSON to write")
    for stage in STAGES:
        inside = commands.add_parser(stage, help=f"inside the job: run {stage}")
        inside.add_argument("--plan", type=Path, required=True)
        launcher = commands.add_parser(f"submit-{stage}", help=f"print (or with --submit, submit) the {stage} job")
        launcher.add_argument("--bucket", required=True, help="<user>/<bucket>, mounted at /outputs; must be private")
        launcher.add_argument("--rows-dir", type=Path, default=DEFAULT_ROWS_DIR)
        launcher.add_argument("--sanity", type=Path, default=DEFAULT_SANITY)
        launcher.add_argument("--max-candidates", type=int, default=3)
        launcher.add_argument("--submit", action="store_true", help="upload and submit (default: print, send nothing)")
        launcher.add_argument("--stage-dir", type=Path, default=jobs.DEFAULT_STAGE)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prep":
        report = run_prep(args.ckpt_300, args.ckpt_600, args.stock, args.rotation, args.out)
        print(json.dumps({key: report[key] for key in ("comparison", "seconds")}, indent=2, default=str)[:4000])
        return 0
    if args.command in STAGES:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        result = run_stage1(plan) if args.command == "stage1" else run_stage2(plan)
        print(json.dumps({key: result.get(key) for key in ("passed", "seconds", "selected", "stage2_preview")},
                         indent=2, default=str))  # fmt: skip
        return 0 if result.get("passed") else 1
    return submit(args.command.removeprefix("submit-"), args)


if __name__ == "__main__":
    sys.exit(main())
