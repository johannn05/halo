"""#22F deployment benchmark: packed candidates, conventional W4 + PLE controls and repeated serving trials.

    python scripts/edgethink/deploy_bench_22f.py freeze
    python scripts/edgethink/deploy_bench_22f.py plan --bucket <bucket>
    python scripts/edgethink/deploy_bench_22f.py submit --job hybrid --bucket <bucket> [--submit]
    python scripts/edgethink/deploy_bench_22f.py submit --job pregate --bucket <bucket> --packed-sha256 <hex>

Each target is packed for the unmodified vLLM 0.32 image, gated on its live ``EngineCore`` dispatch, put to the
frozen 710-prompt queue and timed in warmed streaming trials at fixed concurrency. Packing, probing and evaluation
reuse ``combined_deploy_21c3``; this module owns the #22F targets, the serving benchmark and the frozen manifests.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import combined_deploy_21c3 as c3  # noqa: E402
import fixed_clip_health  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import hf_jobs_vllm as vllm_jobs  # noqa: E402
import humming_int3_probe_21c1 as c1  # noqa: E402
import modal_train_eval as modal_eval  # noqa: E402
import packed_probe  # noqa: E402
import ple_probe_21c2 as ple  # noqa: E402
import w3_rep_screen as rep  # noqa: E402
from quantization import affine_ste, fixed_clip  # noqa: E402
from quantization.fixed_clip import bf16_bytes_sha256  # noqa: E402
from quantization.ste import SCALE_CLAMP_MIN, dequantize, quantization_levels, snap_weight  # noqa: E402
from quantization.w3_representations import dequantize_grid, verify_on_grid  # noqa: E402

LOG_DIR = REPO_ROOT / "logs" / "22f"
REQUESTS_MANIFEST = "frozen_requests_710_manifest.json"
SERVING_MANIFEST = "frozen_serving_manifest.json"
GENERATION_DIR = REPO_ROOT / "artifacts" / "generation"
SEED_REQUESTS = {
    0: GENERATION_DIR / "retention" / "requests.jsonl",
    1: GENERATION_DIR / "retention_seed1" / "requests.jsonl",
    2: GENERATION_DIR / "retention_seed2" / "requests.jsonl",
}
CONCISE_REQUESTS = GENERATION_DIR / "concise_bf16" / "requests.jsonl"
SANITY_REQUESTS = GENERATION_DIR / "sanity.json"

REMOTE_ROOT = "deploy_22f"
WORK_DIR = "/tmp/22f"
STAGING_PREFIX = "tmp_22f"
ARM_B_MASTER_BUCKET = f"{STAGING_PREFIX}/arm_b_step350_master"
ARM_B_MOMENTS_BUCKET = f"{STAGING_PREFIX}/activation_moments_arm_b_350.safetensors"
ARM_B_MOMENTS_SHA256 = "776e09cd962cf5ce8f9ad538717d113b8ce31e87dd54398e7ea0243d0ff648c5"
ARM_B_AFFINE_DECODER_SHA256 = "785d7c7eb72aea6afc5a8b56edde71062e504c94dc282f8aaa4ceeb9b881bbf6"
# The snapped export of that decoder (#21B2 Pre-Gate B) and the calibrated scales and zero points it lies on.
ARM_B_AFFINE_EXPORT_FILE_SHA256 = "75506ceae002d18abf38fa784a7abf50cd029680e05df76e044cb151660be916"
ARM_B_AFFINE_PARAMS_SHA256 = "fa79702f9adb653d1793e11673309a4f71c03be239f09e71924628f4dfb3efa7"
ARM_B_AFFINE_PACKED_BUCKET = f"{STAGING_PREFIX}/arm_b_affine_w3_ple_int8_packed"
# The anchor's packed checkpoint: the grid, the INT8 PLE and every tensor outside the decoder of a sweep pack.
ARM_B_AFFINE_PACKED_SHA256 = "58372df6d7079e6615b09bac7f1b7c3f1bf38bbdee85f6aecf106f31405a52ef"
SWEEP_ARMS = ("orig", "centered", "cpdi")
SWEEP_STEPS = (125, 350)
SWEEP_JOBS = ("sweep_gate", "sweep_full")
PACKED_SUFFIXES = ("weight_packed", "weight_scale", "weight_shape", "weight_zero_point")
PACKED_AUX_FILES = (
    "README.md", "chat_template.jinja", "config.json", "generation_config.json", "processor_config.json",
    "tokenizer.json", "tokenizer_config.json",
)  # fmt: skip
QUASAR_ID = "QUASAR-QAT/gemma-4-E4B-it-QUASAR-W4A16-G64"
QUASAR_REVISION = "2847dd018aec5d82a823c0d9ce3ceff609c17f9a"
# Google's own W4 QAT release, served unchanged: compressed-tensors pack-quantized int4, symmetric, g=32.
GOOGLE_QAT_ID = "google/gemma-4-E4B-it-qat-w4a16-ct"
GOOGLE_QAT_REVISION = "6cd26aaa2357fb2bad8c51699a7558a4d1a965bb"
GOOGLE_QAT_CAP_DOLLARS = 1.50
REF_ARM_B_MIXED_PARITY = "deploy_21c3/job1/arm_b_mixed_w3w4_humming.json"

# Measured live on rtx-pro-6000 in #21C3: the mixed W3/W4 checkpoint with a BF16 PLE, and the served linears
# no config group touches.
REF_ARM_B_MIXED_WEIGHTS_GIB = 9.78
UNQUANTIZED_SERVED_LINEARS = 334
MAX_HYBRID_RESIDENT_GIB = 7.30

STAGING_GUARD_BYTES = int(82.5e9)
HF_CAP_DOLLARS = 14.00
HF_ABORT_DOLLARS = 12.50
SEEDS_CAP_DOLLARS = 3.50
EVAL_CONCURRENCY = 96
SEED_STRIDE = 100000
EXPECTED_SUITES = {"ifeval": 160, "mmlu_pro_non_math": 240, "dev_math": 150, "bfcl_tool_use": 160}
SERVING_SUITE = "dev_math"
SERVING_PROMPTS = 64
SERVING_C1_PROMPTS = 4
SERVING_REPEATS = 3
SERVING_CONCURRENCIES = (1, 32)
SERVING_GPUS = 1
SERVER_READY_TIMEOUT_SECONDS = 600
STREAM_TIMEOUT_SECONDS = 3600.0
PERCENTILES = (10, 25, 50, 75, 90)
SCALE_ULP_STEPS = (0, 1, -1, 2, -2)
PART_RESERVE_SECONDS = {"pack": 150, "probe": 240, "parity": 150, "eval": 480, "bench": 600}
# The deterministic parity probe: prompts per suite of the frozen seed-0 file, each sent alone, and the greedy
# tokens generated after each.
PARITY_PROBE_PER_SUITE = 4
PARITY_PROBE_NEW_TOKENS = 32
PARITY_PROBE_TIMEOUT_SECONDS = 420
FETCH_PACKED_TIMEOUT_SECONDS = 300
JOB_FILES = (*c3.JOB_FILES, "scripts/edgethink/deploy_bench_22f.py")


@dataclasses.dataclass(frozen=True)
class Decoder:
    """How one decoder grid is obtained, packed and expected to dispatch.

    ``kind_decoders`` names, for a module kind, the decoder whose grid the layers of that kind take in its place.
    ``fixed_affine_sha256`` is the SHA-256 of the published affine parameters a decoder's own layers are quantized
    on from a continuous master: the grid it was trained on, where another affine decoder searches one.
    """

    source: str
    group_size: int
    affine: bool
    c3_twin: Optional[str]
    kernels: Mapping[str, str]
    expected_sha256: Optional[str]
    kind_decoders: Mapping[str, str] = dataclasses.field(default_factory=dict)
    fixed_affine_sha256: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class Target:
    """One served checkpoint: a packed decoder with a quantized PLE, or a Hub repository served as it is."""

    decoder: Optional[str] = None
    ple: Optional[str] = None
    hub: Optional[str] = None
    baseline_weights_gib: float = 0.0
    min_vram_drop_gib: float = 0.0
    parity_key: str = ""
    min_parity_top1: float = 0.0
    max_resident_gib: Optional[float] = None


@dataclasses.dataclass(frozen=True)
class Step:
    """What a job does with one target, in order: probe, evaluate each request set, benchmark.

    ``packed`` names a bucket directory that already holds the packed target: the job verifies and serves it
    where it would otherwise pack one. ``parity`` records the deterministic parity probe before anything else.
    """

    target: str
    probe: bool = False
    evals: tuple[str, ...] = ()
    bench: Optional[str] = None
    bench_concurrency: tuple[int, ...] = SERVING_CONCURRENCIES
    parity_refs: tuple[tuple[str, str], ...] = ()
    packed: Optional[str] = None
    parity: bool = False


@dataclasses.dataclass(frozen=True)
class Job:
    name: str
    timeout_minutes: int
    expected_minutes: int
    steps: tuple[Step, ...]
    staged: tuple[str, ...] = ()
    optional: bool = False


@dataclasses.dataclass(frozen=True)
class LayerGrid:
    """One decoder linear on its grid: codes, BF16 group scales, int3 zero points if affine, and the product."""

    codes: torch.Tensor
    scales: torch.Tensor
    zero_points: Optional[torch.Tensor]
    snapped: torch.Tensor
    bits: int


_MARLIN, _HUMMING = "MarlinLinearKernel", "HummingLinearKernel"
_FUSED_LINEARS = ("gate_up_proj", "down_proj", "qkv_proj", "o_proj")
FUSED_KIND = {
    "gate_proj": "gate_up_proj", "up_proj": "gate_up_proj", "down_proj": "down_proj",
    "q_proj": "qkv_proj", "k_proj": "qkv_proj", "v_proj": "qkv_proj", "o_proj": "o_proj",
}  # fmt: skip
# The stock snapshot under the conventional-W4 decoder master (``conventional_w4_23``).
CONV_W4_MASTER = "conv_w4_master"
# The stock snapshot under the decoder master of the H3-Affine hybrid QAT-SFT run (``h3_qat_23``), which trained
# gate/up on the affine parameters Wave C published for ``conv_w4_h3_affine`` and its reference digest.
H3_QAT_MASTER = "h3_qat_master"
CONV_W4_H3_AFFINE_PARAMS_SHA256 = "3049efa31c09ab22df4f730dbdecd90fe020cbcb9cd14d419d2aab4e4f7784bc"
CONV_W4_H3_AFFINE_DECODER_SHA256 = "1aa88e9575c47ebdd778115b381e4c9f38a57161d37adb0ee8a28359cd108adb"

DECODERS = {
    "arm_b_mixed": Decoder(
        "arm_b_export", 64, False, None,
        {"gate_up_proj": _HUMMING, "down_proj": _MARLIN, "qkv_proj": _MARLIN, "o_proj": _MARLIN},
        c1.EXPECTED_ARM_B_DECODER_SHA256,
    ),
    "arm_b_marlin": Decoder(
        "arm_b_export", 64, False, "arm_b_marlin", dict.fromkeys(_FUSED_LINEARS, _MARLIN),
        c1.EXPECTED_ARM_B_DECODER_SHA256,
    ),
    "stock_w4": Decoder("stock", 64, False, "arm_b_marlin", dict.fromkeys(_FUSED_LINEARS, _MARLIN), None),
    "arm_b_affine_w3": Decoder(
        "arm_b_master", 32, True, "5c_humming", dict.fromkeys(_FUSED_LINEARS, _HUMMING), ARM_B_AFFINE_DECODER_SHA256
    ),
    "conv_w4": Decoder(CONV_W4_MASTER, 64, False, "arm_b_marlin", dict.fromkeys(_FUSED_LINEARS, _MARLIN), None),
    "conv_w4_u3": Decoder(CONV_W4_MASTER, 32, True, "5c_humming", dict.fromkeys(_FUSED_LINEARS, _HUMMING), None),
    # Affine INT3 g=32 on gate/up alone: attention and down keep the trained W4 grid of ``conv_w4``.
    "conv_w4_h3_affine": Decoder(
        CONV_W4_MASTER, 32, True, "5c_humming",
        {"gate_up_proj": _HUMMING, "down_proj": _MARLIN, "qkv_proj": _MARLIN, "o_proj": _MARLIN}, None,
        dict.fromkeys(("q_proj", "k_proj", "v_proj", "o_proj", "down_proj"), "conv_w4"),
    ),
    "h3_qat_w4": Decoder(H3_QAT_MASTER, 64, False, "arm_b_marlin", dict.fromkeys(_FUSED_LINEARS, _MARLIN), None),
    # The grids ``h3_qat_23`` trained on: gate/up on the published affine parameters, the rest on live W4.
    "h3_qat": Decoder(
        H3_QAT_MASTER, 32, True, "5c_humming",
        {"gate_up_proj": _HUMMING, "down_proj": _MARLIN, "qkv_proj": _MARLIN, "o_proj": _MARLIN}, None,
        dict.fromkeys(("q_proj", "k_proj", "v_proj", "o_proj", "down_proj"), "h3_qat_w4"),
        CONV_W4_H3_AFFINE_PARAMS_SHA256,
    ),
}  # fmt: skip

TARGETS = {
    "arm_b_mixed_w3w4_ple_int8": Target(
        "arm_b_mixed", "int8", None, REF_ARM_B_MIXED_WEIGHTS_GIB, c3.INT8_MIN_VRAM_DROP_GIB,
        "parity_against_arm_b_mixed_bf16_ple", c3.INT8_MIN_PARITY_TOP1, MAX_HYBRID_RESIDENT_GIB,
    ),
    "arm_b_mixed_w3w4_ple_int4": Target(
        "arm_b_mixed", "int4", None, REF_ARM_B_MIXED_WEIGHTS_GIB, c3.INT4_MIN_VRAM_DROP_GIB,
        "parity_against_arm_b_mixed_bf16_ple", c3.INT4_MIN_PARITY_TOP1,
    ),
    "arm_b_marlin_ple_int8": Target(
        "arm_b_marlin", "int8", None, c3.REF_ARM_B_MARLIN_WEIGHTS_GIB, c3.INT8_MIN_VRAM_DROP_GIB,
        "parity_against_arm_b_marlin_bf16_ple", c3.INT8_MIN_PARITY_TOP1,
    ),
    "stock_w4_marlin_ple_int8": Target(
        "stock_w4", "int8", None, c3.REF_STOCK_BF16_WEIGHTS_GIB, c3.INT8_MIN_VRAM_DROP_GIB,
        "parity_against_stock_bf16",
    ),
    "stock_w4_marlin_ple_int4": Target(
        "stock_w4", "int4", None, c3.REF_STOCK_BF16_WEIGHTS_GIB, c3.INT4_MIN_VRAM_DROP_GIB,
        "parity_against_stock_bf16",
    ),
    "arm_b_affine_w3_ple_int8": Target(
        "arm_b_affine_w3", "int8", None, c3.REF_5C_HUMMING_WEIGHTS_GIB, c3.INT8_MIN_VRAM_DROP_GIB,
        "parity_against_arm_b_snapped_bf16",
    ),
    "stock_bf16": Target(hub="stock"),
    "quasar_w4a16_g64": Target(hub="quasar"),
    "google_qat_w4a16": Target(hub="google_qat"),
    "conv_w4_marlin_ple_int4": Target(
        "conv_w4", "int4", None, c3.REF_STOCK_BF16_WEIGHTS_GIB, c3.INT4_MIN_VRAM_DROP_GIB,
        "parity_against_stock_bf16",
    ),
    "conv_w4_u3_ple_int8": Target(
        "conv_w4_u3", "int8", None, c3.REF_STOCK_BF16_WEIGHTS_GIB, c3.INT8_MIN_VRAM_DROP_GIB,
        "parity_against_stock_bf16",
    ),
    "conv_w4_h3_affine_ple_int8": Target(
        "conv_w4_h3_affine", "int8", None, c3.REF_STOCK_BF16_WEIGHTS_GIB, c3.INT8_MIN_VRAM_DROP_GIB,
        "parity_against_stock_bf16",
    ),
    "conv_w4_h3_affine_ple_int4": Target(
        "conv_w4_h3_affine", "int4", None, c3.REF_STOCK_BF16_WEIGHTS_GIB, c3.INT4_MIN_VRAM_DROP_GIB,
        "parity_against_stock_bf16",
    ),
    "h3_qat_ple_int8": Target(
        "h3_qat", "int8", None, c3.REF_STOCK_BF16_WEIGHTS_GIB, c3.INT8_MIN_VRAM_DROP_GIB,
        "parity_against_stock_bf16",
    ),
    "h3_qat_ple_int4": Target(
        "h3_qat", "int4", None, c3.REF_STOCK_BF16_WEIGHTS_GIB, c3.INT4_MIN_VRAM_DROP_GIB,
        "parity_against_stock_bf16",
    ),
}  # fmt: skip


def sweep_target(arm: str, step: int) -> str:
    """The served target of one fixed-affine SFT arm's checkpoint: the anchor's grid and PLE, the arm's codes."""
    return f"affine_sft_23_{arm}_s{step}_ple_int8"


SWEEP_TARGETS = {sweep_target(arm, step): (arm, step) for arm in SWEEP_ARMS for step in SWEEP_STEPS}
TARGETS.update(dict.fromkeys(SWEEP_TARGETS, TARGETS["arm_b_affine_w3_ple_int8"]))

_STOCK_PARITY = (("parity_against_stock_bf16", "out:stock_bf16.json"),)
_ARM_B_PARITY = (
    ("parity_against_arm_b_snapped_bf16", c3.REF_ARM_B_SNAPPED_PARITY),
    ("parity_against_arm_b_mixed_bf16_ple", REF_ARM_B_MIXED_PARITY),
    ("parity_against_arm_b_marlin_bf16_ple", c3.REF_ARM_B_MARLIN_PARITY),
)

JOBS = {
    "hybrid": Job("edgethink-22f-hybrid", 40, 33, (
        Step("arm_b_mixed_w3w4_ple_int8", True, ("seed0",), "plain", parity_refs=_ARM_B_PARITY),
        Step("arm_b_marlin_ple_int8", bench="plain"),
    )),
    "stock_controls": Job("edgethink-22f-stock-w4", 58, 46, (
        Step("stock_bf16", True),
        Step("stock_w4_marlin_ple_int8", True, ("seed0",), "plain", parity_refs=_STOCK_PARITY),
        Step("stock_w4_marlin_ple_int4", True, ("seed0",), parity_refs=_STOCK_PARITY),
    )),
    "bf16_anchors": Job("edgethink-22f-bf16", 50, 43, (
        Step("stock_bf16", evals=("seed0",), bench="plain"),
        Step("stock_bf16", evals=("concise",), bench="concise", bench_concurrency=(32,)),
    )),
    "quasar": Job("edgethink-22f-quasar", 32, 26, (Step("quasar_w4a16_g64", True, ("seed0",), "plain"),)),
    "pregate": Job(
        "edgethink-22f-armb-affine-w3", 34, 25,
        (Step(
            "arm_b_affine_w3_ple_int8", True, ("seed0",), "plain", parity_refs=_ARM_B_PARITY,
            packed=ARM_B_AFFINE_PACKED_BUCKET,
        ),),
        staged=(ARM_B_AFFINE_PACKED_BUCKET,),
    ),
    "hybrid_int4": Job(
        "edgethink-22f-hybrid-int4", 20, 13,
        (Step("arm_b_mixed_w3w4_ple_int4", True, ("seed0",), parity_refs=_ARM_B_PARITY),), optional=True,
    ),
    "seeds": Job(
        "edgethink-22f-seeds", 22, 17, (Step("arm_b_mixed_w3w4_ple_int8", evals=("seed1", "seed2")),), optional=True
    ),
    # One sweep checkpoint per run, named with --target: the step is a template for it.
    "sweep_gate": Job(
        "edgethink-23-sweep-gate", 15, 8, (Step(sweep_target("orig", 125), evals=("seed0",)),), optional=True
    ),
    "sweep_full": Job(
        "edgethink-23-sweep-full", 30, 21,
        (Step(sweep_target("orig", 350), True, ("seed0",), "plain", parity_refs=_ARM_B_PARITY),), optional=True,
    ),
    "int4_confirm": Job(
        "edgethink-23-int4-confirm", 28, 22,
        (Step("arm_b_mixed_w3w4_ple_int4", evals=("seed1", "seed2"), bench="plain"),), optional=True,
    ),
    "parity": Job(
        "edgethink-23-parity", 12, 8,
        (Step("arm_b_mixed_w3w4_ple_int8", parity=True), Step("arm_b_marlin_ple_int8", parity=True)), optional=True,
    ),
    # Google's comparator against the H3-QAT-4 seed-0 protocol: with the seed-0 queue, or the serving trials alone.
    "google_qat": Job(
        "edgethink-23f-google-qat", 30, 20, (Step("google_qat_w4a16", True, ("seed0",), "plain"),), optional=True
    ),
    "google_qat_bench": Job(
        "edgethink-23f-google-qat-bench", 20, 13, (Step("google_qat_w4a16", True, (), "plain"),), optional=True
    ),
    # The two other frozen request seeds, for the three-seed comparison; the seed-0 job already probed the file.
    "google_qat_seeds12": Job(
        "edgethink-23f-google-qat-seeds12", 23, 21, (Step("google_qat_w4a16", False, ("seed1", "seed2")),),
        optional=True,
    ),
}  # fmt: skip
# Prompt 23 jobs under their own budget lines, outside the #22F launch table.
PROMPT_23_JOBS = ("int4_confirm", "parity")
GOOGLE_QAT_JOBS = ("google_qat", "google_qat_bench", "google_qat_seeds12")


# ---------------------------------------------------------------------------
# quantization_config, dispatch gate and theoretical accounting
# ---------------------------------------------------------------------------


def load_modules() -> list[dict[str, Any]]:
    return json.loads(c3.MODULE_MANIFEST.read_text(encoding="utf-8"))["modules"]


def load_b1_spec() -> dict[str, Any]:
    return fixed_clip.load_exploratory_quantizer(REPO_ROOT / c3.B1_QUANTIZER_REL)


def layer_decoder(decoder: str, path: str) -> str:
    """The decoder whose grid one layer of ``decoder`` takes: its own unless the layer's kind names another."""
    return DECODERS[decoder].kind_decoders.get(path.rsplit(".", 1)[-1], decoder)


def grid_bits(decoder: str, path: str, b1_spec: Mapping[str, Any]) -> int:
    """The width of a layer's code grid."""
    rule = DECODERS[layer_decoder(decoder, path)]
    if rule.source == "arm_b_export":
        return packed_probe.layer_bits("native_w3_w4", b1_spec, path)
    return 3 if rule.affine else packed_probe.CONTAINER_BITS


def word_bits(decoder: str, path: str, b1_spec: Mapping[str, Any]) -> int:
    """The width of the words a layer's codes are packed into: dense 3-bit only where Humming serves it."""
    humming = DECODERS[decoder].kernels[FUSED_KIND[path.rsplit(".", 1)[-1]]] == _HUMMING
    return grid_bits(decoder, path, b1_spec) if humming else 4


def claiming_groups(quantization: Mapping[str, Any], path: str, class_name: str = "Linear") -> list[str]:
    """The config groups whose targets claim a module, as compressed-tensors matches them: a ``re:`` target
    against the module path from its start, any other target against the path or the class name."""
    return [
        group
        for group, body in quantization["config_groups"].items()
        if any(
            re.match(target.removeprefix("re:"), path) if target.startswith("re:") else target in (path, class_name)
            for target in body["targets"]
        )
    ]


def _two_grid_quantization_config(
    name: str, modules: Sequence[Mapping[str, Any]], b1_spec: Optional[Mapping[str, Any]]
) -> dict[str, Any]:
    """The hybrid's ``quantization_config`` with each decoder group's weights replaced by those #21C3 served for
    the grid its layers take.

    Raises ``ValueError`` unless every decoder linear is then claimed by exactly one group, and that group states
    the layer's width, symmetry and group size.
    """
    target = TARGETS[name]
    hybrid = c3.build_combined_quantization_config("arm_b_mixed_w3w4_humming", modules, b1_spec=b1_spec)
    ple_group = c3.build_combined_quantization_config(f"arm_b_marlin_ple_{target.ple}", modules)["config_groups"]
    paths = [str(module["path"]) for module in modules if module["quantized"]]
    spec = b1_spec if b1_spec is not None else load_b1_spec()
    groups: dict[str, Any] = {}
    for group, body in hybrid["config_groups"].items():
        rules = {layer_decoder(target.decoder, path) for path in paths if group in claiming_groups(hybrid, path)}
        if len(rules) != 1:
            raise ValueError(f"{name}: {group} of the hybrid's config claims layers of {sorted(rules)}, not one grid")
        served = c3.build_combined_quantization_config(f"{DECODERS[rules.pop()].c3_twin}_ple_{target.ple}", modules)
        groups[group] = {**body, "weights": dict(served["config_groups"]["group_0"]["weights"])}
    groups[f"group_{len(groups)}"] = ple_group["group_1"]
    config = {**hybrid, "config_groups": groups, "ignore": c3.combined_ignore_list(modules)}
    for path in paths:
        rule = DECODERS[layer_decoder(target.decoder, path)]
        stated = [groups[group]["weights"] for group in claiming_groups(config, path)]
        wanted = (grid_bits(target.decoder, path, spec), not rule.affine, rule.group_size)
        if [(w["num_bits"], w["symmetric"], w["group_size"]) for w in stated] != [wanted]:
            raise ValueError(f"{name}: {path} is on (bits, symmetric, group size) {wanted}, its groups state {stated}")
    return config


def build_quantization_config(
    name: str, modules: Sequence[Mapping[str, Any]], *, b1_spec: Optional[Mapping[str, Any]] = None
) -> dict[str, Any]:
    """The ``quantization_config`` of a packed target, from the groups #21C3 served on the unmodified image.

    The hybrid keeps the two decoder groups of ``arm_b_mixed_w3w4_humming`` and adds the PLE group; with the PLE
    quantized its ``ignore`` is the combined one, which leaves the PLE out.
    """
    target = TARGETS[name]
    if target.decoder is None or target.ple is None:
        raise ValueError(f"{name} is served as it is: it has no quantization_config of ours")
    if DECODERS[target.decoder].kind_decoders:
        return _two_grid_quantization_config(name, modules, b1_spec)
    twin = DECODERS[target.decoder].c3_twin
    if twin is not None:
        return c3.build_combined_quantization_config(f"{twin}_ple_{target.ple}", modules)
    base = c3.build_combined_quantization_config("arm_b_mixed_w3w4_humming", modules, b1_spec=b1_spec)
    with_ple = c3.build_combined_quantization_config(f"arm_b_marlin_ple_{target.ple}", modules)
    ple_group = with_ple["config_groups"]["group_1"]
    groups = {**base["config_groups"], f"group_{len(base['config_groups'])}": ple_group}
    return {**base, "config_groups": groups, "ignore": c3.combined_ignore_list(modules)}


def expected_kernel_histogram(decoder: str) -> dict[str, int]:
    """The live ``linear_kernel_histogram`` of a packed decoder: one fused linear of each kind per layer."""
    histogram = Counter({"UnquantizedLinearMethod:none": UNQUANTIZED_SERVED_LINEARS})
    for kernel in DECODERS[decoder].kernels.values():
        histogram[f"CompressedTensorsLinearMethod:{kernel}"] += ple.NUM_DECODER_LAYERS
    return dict(histogram)


def evaluate_dispatch(served_entry: Mapping[str, Any], name: str) -> dict[str, Any]:
    """The load gate of one probed target.

    A Hub anchor passes on a clean ``EngineCore`` inspection and finite log-probabilities. A packed target adds
    the #21C3 gate (PLE dispatch, BF16 ``embed_tokens``, unquantized non-decoder linears, resident drop, parity)
    with the decoder check replaced by this target's kernel of each fused linear and its full histogram.
    """
    target = TARGETS[name]
    body = served_entry.get("served") or {}
    gpu = body.get("gpu_inspect") or {}
    if target.decoder is None:
        rpc_ok = bool(gpu) and body.get("gpu_inspect_error") is None
        finite_ok = not body.get("has_non_finite_logprob")
        return {
            "passed": bool(served_entry.get("returncode") == 0 and rpc_ok and finite_ok),
            "inspect_only": True,
            "rpc_ok": rpc_ok,
            "finite_ok": finite_ok,
            "weights_gib": served_entry.get("weights_gib"),
            "linear_kernel_histogram": gpu.get("linear_kernel_histogram"),
        }
    decoder = DECODERS[target.decoder]
    base = c3.evaluate_combined_dispatch_and_gates(
        served_entry,
        expected_decoder_kernel=decoder.kernels["down_proj"],
        expect_ple_quantized=target.ple is not None,
        baseline_weights_gib=target.baseline_weights_gib,
        min_vram_drop_gib=target.min_vram_drop_gib,
        min_parity_top1=target.min_parity_top1,
        parity_key=target.parity_key,
    )
    linears = gpu.get("decoder_linears") or {}
    observed = {label: (linears.get(label) or {}).get("kernel") for label in decoder.kernels}
    kernels_ok = observed == dict(decoder.kernels)
    histogram_ok = gpu.get("linear_kernel_histogram") == expected_kernel_histogram(target.decoder)
    dispatch_ok = bool(
        base["rpc_ok"] and base["ple_dispatch_ok"] and base["embed_tokens_unquantized_ok"]
        and base["non_decoder_unquantized_ok"] and kernels_ok and histogram_ok
    )  # fmt: skip
    weights = base["weights_gib"]
    return {
        **base,
        "passed": bool(base["returncode_ok"] and dispatch_ok and base["vram_drop_ok"] and base["parity_ok"]),
        "decoder_kernels": observed,
        "decoder_kernel_ok": kernels_ok,
        "histogram_ok": histogram_ok,
        "dispatch_ok": dispatch_ok,
        "resident_within_target": (
            None if target.max_resident_gib is None or weights is None else weights <= target.max_resident_gib
        ),
    }


def packed_tensor_shapes(
    out_features: int, in_features: int, word: int, group_size: int, affine: bool
) -> dict[str, list[int]]:
    """The shape of each tensor a packed linear writes: int32 words, BF16 scales, its shape, dense int3 zero points."""
    groups = in_features // group_size
    words = in_features * 3 // 32 if word == 3 else -(-in_features * word // 32)
    shapes = {"weight_packed": [out_features, words], "weight_scale": [out_features, groups], "weight_shape": [2]}
    if affine:
        shapes["weight_zero_point"] = [out_features * 3 // 32, groups]
    return shapes


def expected_ple_tensors(mode: str, modules: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Shapes, bytes and bits per weight of the PLE under ``int8`` or ``int4`` (g=128, BF16 scales)."""
    weights = c3.PLE_SCHEME_SPECS[mode]["weights"]
    vocab, dim = next(module["weight_shape"] for module in modules if module["path"] == ple.PLE_MODULE_PATH)
    shapes = packed_tensor_shapes(vocab, dim, int(weights["num_bits"]), int(weights["group_size"]), False)
    total = shapes["weight_packed"][1] * vocab * 4 + shapes["weight_scale"][1] * vocab * 2 + 16
    return {"shapes": shapes, "total_bytes": total, "bits_per_weight": total * 8 / (vocab * dim)}


def theoretical_accounting(
    name: str, modules: Sequence[Mapping[str, Any]], b1_spec: Optional[Mapping[str, Any]] = None
) -> dict[str, Any]:
    """What packing ``name`` must write, from the module manifest alone: tensor shapes and decoder bits per weight.

    ``numerical`` counts code, scale and zero-point bits; ``physical`` counts the int32 words that hold them.
    """
    target = TARGETS[name]
    spec = b1_spec if b1_spec is not None else load_b1_spec()
    tensors: dict[str, list[int]] = {}
    params = code_bits = scale_elems = zero_elems = packed_bits = 0
    for module in modules:
        if not module["quantized"]:
            continue
        path = str(module["path"])
        out_features, in_features = (int(side) for side in module["weight_shape"])
        word = word_bits(target.decoder, path, spec)
        rule = DECODERS[layer_decoder(target.decoder, path)]
        shapes = packed_tensor_shapes(out_features, in_features, word, rule.group_size, rule.affine)
        tensors.update({f"{path}.{suffix}": shape for suffix, shape in shapes.items()})
        groups = out_features * shapes["weight_scale"][1]
        params += out_features * in_features
        code_bits += grid_bits(target.decoder, path, spec) * out_features * in_features
        scale_elems += groups
        zero_elems += groups if rule.affine else 0
        packed_bits += 32 * out_features * shapes["weight_packed"][1] + 16 * groups
        if rule.affine:
            packed_bits += 32 * shapes["weight_zero_point"][0] * shapes["weight_zero_point"][1]
    ple_tensors = expected_ple_tensors(target.ple, modules)
    tensors.update({f"{ple.PLE_MODULE_PATH}.{suffix}": shape for suffix, shape in ple_tensors["shapes"].items()})
    return {
        "decoder_layers": sum(bool(module["quantized"]) for module in modules),
        "params": params,
        "code_bits": code_bits,
        "scales": scale_elems,
        "zero_point_elems": zero_elems,
        "packed_word_bits": packed_bits,
        "numerical_decoder_bpw": (code_bits + 16 * scale_elems + 3 * zero_elems) / params,
        "physical_decoder_bpw": packed_bits / params,
        "ple": ple_tensors,
        "tensors": tensors,
    }


# ---------------------------------------------------------------------------
# Packing (inside the GPU job)
# ---------------------------------------------------------------------------


def recover_symmetric_grid(snapped: torch.Tensor, bits: int, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Codes and BF16 group scales whose product is ``snapped``, byte for byte.

    A snapped export keeps no codes. The smallest nonzero magnitude of a group is ``|code| * scale`` for a code of
    at most ``q_max``, so each ``magnitude / divisor`` and its BF16 neighbours (the product is rounded) is tried
    and kept only where it rebuilds the whole group. Raises ``ValueError`` when a group lies on no such grid.
    """
    if snapped.ndim != 2 or snapped.dtype != torch.bfloat16:
        raise ValueError(f"expected a 2D bfloat16 weight, got {tuple(snapped.shape)} {snapped.dtype}")
    q_min, q_max = quantization_levels(bits)
    groups = snapped.unflatten(1, (-1, group_size)).flatten(0, 1).contiguous()
    codes = torch.zeros(groups.shape, dtype=torch.int8, device=snapped.device)
    scales = torch.ones(groups.shape[0], dtype=torch.bfloat16, device=snapped.device)
    magnitude = groups.to(torch.float32).abs()
    smallest = magnitude.masked_fill(magnitude == 0, float("inf")).amin(dim=1)
    pending = torch.nonzero(torch.isfinite(smallest)).squeeze(1)
    for divisor in range(1, q_max + 1):
        for step in SCALE_ULP_STEPS:
            if pending.numel() == 0:
                break
            values = groups[pending]
            base = (smallest[pending] / divisor).to(torch.bfloat16)
            candidate = (base.view(torch.int16) + step).view(torch.bfloat16)
            trial = torch.round(values.to(torch.float32) / candidate.to(torch.float32).unsqueeze(1))
            rebuilt = trial.to(torch.bfloat16) * candidate.unsqueeze(1)
            exact = rebuilt.view(torch.int16) == values.view(torch.int16)
            solved = ((trial >= q_min) & (trial <= q_max) & exact).all(dim=1) & (candidate > 0)
            rows = pending[solved]
            codes[rows] = trial[solved].to(torch.int8)
            scales[rows] = candidate[solved]
            pending = pending[~solved]
    if pending.numel():
        raise ValueError(f"{pending.numel()} of {groups.shape[0]} groups lie on no symmetric {bits}-bit grid")
    return codes.view(snapped.shape), scales.view(snapped.shape[0], -1)


def snap_layer(
    decoder: str,
    path: str,
    weight: torch.Tensor,
    b1_spec: Mapping[str, Any],
    channel: Optional[torch.Tensor],
    fixed: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> LayerGrid:
    """One decoder linear of ``decoder`` on its grid, from the tensor its source holds.

    ``fixed`` gives an affine decoder's calibrated ``(scales, zero points)``: ``weight`` is then a snapped export
    and is read back to its codes. Raises ``ValueError`` when it does not lie on that grid byte for byte. Under a
    decoder with ``fixed_affine_sha256`` ``weight`` is the master, which is quantized onto them.
    """
    spec = DECODERS[layer_decoder(decoder, path)]
    bits = grid_bits(decoder, path, b1_spec)
    if fixed is not None:
        scales, zero_points = (tensor.to(weight.device) for tensor in fixed)
        snap = affine_ste.snap_affine_weight(weight, scales, zero_points, spec.group_size)
        export = spec.fixed_affine_sha256 is None
        if export and (weight.dtype != torch.bfloat16 or not packed_probe._equal_bytes(snap.snapped_weight, weight)):
            raise ValueError(f"{path}: the export does not lie on its calibrated affine grid")
        return LayerGrid(snap.codes, snap.affine_scales, snap.affine_zero_points, snap.snapped_weight, bits)
    if spec.source == "arm_b_export":
        codes, scales = recover_symmetric_grid(weight, bits, spec.group_size)
        return LayerGrid(codes, scales, None, weight, bits)
    if not spec.affine:
        snap = snap_weight(weight, bits, spec.group_size, SCALE_CLAMP_MIN)
        return LayerGrid(snap.codes, snap.scales.to(torch.bfloat16), None, snap.snapped_weight, bits)
    grid = rep.snap_uniform(weight, "affine8_int3_iter", channel)
    verify_on_grid(grid)
    return LayerGrid(grid.codes, grid.scales.to(torch.bfloat16), grid.offsets, grid.snapped_weight, bits)


def pack_layer(
    grid: LayerGrid,
    word: int,
    group_size: int,
    pack_to_int32: Callable[..., torch.Tensor],
    unpack_from_int32: Callable[..., torch.Tensor],
) -> tuple[dict[str, torch.Tensor], bool, float]:
    """``(tensors by suffix, dequantizes exactly, largest absolute difference)`` of one linear in ``word``-bit words.

    Three-bit words are the dense stream Humming reads; four-bit words are compressed-tensors' own. Raises
    ``ValueError`` for zero points outside three-bit words: no served kernel reads them.
    """
    scales = grid.scales.to(torch.bfloat16).cpu()
    snapped = grid.snapped.cpu()
    zero: Optional[torch.Tensor] = None
    if word == 3:
        if grid.zero_points is None:
            packed = c1.pack_dense_int3(c1.encode_signed_int3(grid.codes).cpu(), packed_dim=1)
        else:
            packed = c1.pack_dense_int3(grid.codes.to(torch.uint8).cpu(), packed_dim=1)
            zero = c1.pack_dense_int3(grid.zero_points.to(torch.uint8).cpu(), packed_dim=0)
        exact, _, max_diff = c1._verify_dense_int3_dequant(
            packed, scales, snapped, group_size=group_size, zero_point_packed=zero
        )
    else:
        if grid.zero_points is not None:
            raise ValueError(f"zero points are packed in three-bit words only, not {word}-bit ones")
        words = pack_to_int32(grid.codes, word)
        back = unpack_from_int32(words, word, torch.Size(grid.codes.shape)).to(torch.int8).cpu()
        rebuilt = dequantize(back, scales, group_size)
        exact = packed_probe._equal_bytes(rebuilt, snapped)
        max_diff = float((rebuilt.float() - snapped.float()).abs().max().item())
        packed = words.cpu()
    tensors = {
        "weight_packed": packed,
        "weight_scale": scales,
        "weight_shape": torch.tensor(list(grid.codes.shape), dtype=torch.int64),
    }
    if zero is not None:
        tensors["weight_zero_point"] = zero
    return tensors, bool(exact), max_diff


def unpack_grid(
    tensors: Mapping[str, torch.Tensor],
    word: int,
    group_size: int,
    unpack_from_int32: Optional[Callable[..., torch.Tensor]] = None,
) -> LayerGrid:
    """The grid the tensors ``pack_layer`` wrote for one linear hold: codes as ``snap_layer`` gives them, the stored
    scales, zero points if any and the BF16 weight they dequantize to; ``bits`` is the word width.

    Four-bit words need compressed-tensors' ``unpack_from_int32``.
    """
    scales = tensors["weight_scale"]
    if word != 3:
        shape = torch.Size(tensors["weight_shape"].tolist())
        codes = unpack_from_int32(tensors["weight_packed"], word, shape).to(torch.int8)
        return LayerGrid(codes, scales, None, dequantize(codes, scales, group_size), word)
    unsigned = c1.unpack_dense_int3(tensors["weight_packed"], packed_dim=1)
    if "weight_zero_point" not in tensors:
        codes = c1.decode_signed_int3(unsigned)
        return LayerGrid(codes, scales, None, dequantize_grid(codes, scales, None, None, group_size), word)
    zero_points = c1.unpack_dense_int3(tensors["weight_zero_point"], packed_dim=0).to(torch.int8)
    codes = unsigned.to(torch.int8)
    return LayerGrid(codes, scales, zero_points, dequantize_grid(codes, scales, zero_points, "int3", group_size), word)


def unpack_layer(
    tensors: Mapping[str, torch.Tensor],
    word: int,
    group_size: int,
    unpack_from_int32: Optional[Callable[..., torch.Tensor]] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``(BF16 weight, zero points or None)`` that the tensors ``pack_layer`` wrote for one linear dequantize to."""
    grid = unpack_grid(tensors, word, group_size, unpack_from_int32)
    return grid.snapped, grid.zero_points


def load_fixed_affine(
    affine_params: Path,
    decoder: Decoder,
    modules: Sequence[Mapping[str, Any]],
    *,
    expected_affine_sha256: Optional[str] = None,
    expected_step0_sha256: Optional[str] = None,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
    """Path to ``(scales, zero points)`` of the Arm B-350 affine calibration, and the file's binding. For a
    decoder with ``fixed_affine_sha256`` the file is the published one of that digest (or fresh-run override),
    over its own layers alone.

    Raises ``ValueError`` unless the file is the pinned one, covers exactly those decoder linears at their group
    shapes and names the digest of the snap it was calibrated with: ``decoder``'s, or the Wave C hybrid's.
    """
    published = decoder.fixed_affine_sha256 is not None
    shapes = {
        str(module["path"]): (int(module["weight_shape"][0]), int(module["weight_shape"][1]) // decoder.group_size)
        for module in modules
        if module["quantized"]
        and not (published and str(module["path"]).rsplit(".", 1)[-1] in decoder.kind_decoders)
    }
    if expected_affine_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", expected_affine_sha256):
        raise ValueError("--affine-params-sha256 must be a 64-character lowercase hex SHA-256")
    if expected_step0_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", expected_step0_sha256):
        raise ValueError("--step0-sha256 must be a 64-character lowercase hex SHA-256")
    pinned = (expected_affine_sha256 or decoder.fixed_affine_sha256) if published else ARM_B_AFFINE_PARAMS_SHA256
    calibrated = (expected_step0_sha256 or CONV_W4_H3_AFFINE_DECODER_SHA256) if published else decoder.expected_sha256
    scales, zero_points, binding = affine_ste.verify_affine_params(
        affine_params, pinned, shapes, group_size=decoder.group_size
    )
    if binding["reference_snapped_decoder_linear_sha256"] != calibrated:
        raise ValueError(f"{affine_params} was calibrated with another snap than {calibrated}")
    return {path: (scales[path], zero_points[path]) for path in shapes}, binding


def _verify_pack_inputs(
    decoder: Decoder,
    source: Path,
    moments: Optional[Path],
    affine_params: Optional[Path] = None,
    *,
    expected_affine_sha256: Optional[str] = None,
) -> dict[str, str]:
    if decoder.fixed_affine_sha256 is not None:
        if affine_params is None or moments is not None:
            raise ValueError("a decoder trained on published affine parameters packs with --affine-params alone")
        if expected_affine_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", expected_affine_sha256):
            raise ValueError("--affine-params-sha256 must be a 64-character lowercase hex SHA-256")
        # The master under the stock snapshot is bound by `verify-packed`, against the training job's digest.
        return {
            "stock_revision": jobs.MODEL_REVISION,
            "decoder": decoder.source,
            "affine_params_sha256": c1.verify_sha256(
                affine_params, expected_affine_sha256 or decoder.fixed_affine_sha256, "the published affine parameters"
            ),
        }
    if affine_params is not None:
        if not decoder.affine or moments is not None:
            raise ValueError("--affine-params packs an affine decoder's snapped export, without --moments")
        weights = source / "model.safetensors"
        return {
            "arm_b_affine_export_sha256": c1.verify_sha256(
                weights, ARM_B_AFFINE_EXPORT_FILE_SHA256, "Arm B-350 affine W3 snapped export"
            ),
        }
    if decoder.source == "arm_b_export":
        weights, expected = source / "model.safetensors", c1.EXPECTED_ARM_B_SNAPPED_FILE_SHA256
        return {"arm_b_snapped_file_sha256": c1.verify_sha256(weights, expected, "Arm B-350 snapped export")}
    if decoder.source == "arm_b_master":
        if moments is None:
            raise ValueError("the affine W3 snap needs --moments, the Arm B-350 activation moments")
        weights, expected = source / "model.safetensors", c1.EXPECTED_ARM_B_MASTER_SHA256
        return {
            "arm_b_master_sha256": c1.verify_sha256(weights, expected, "Arm B-350 master"),
            "arm_b_moments_sha256": c1.verify_sha256(moments, ARM_B_MOMENTS_SHA256, "Arm B-350 activation moments"),
        }
    if decoder.source == CONV_W4_MASTER:
        if decoder.affine and moments is None:
            raise ValueError("the affine W3 snap needs --moments, collected on the conventional-W4 master")
        # The decoder under the stock snapshot is bound by `verify-reference`, against the trained snap's digest.
        collected = {} if moments is None else {"moments_sha256": c1.file_sha256(moments)}
        return {"stock_revision": jobs.MODEL_REVISION, "decoder": CONV_W4_MASTER, **collected}
    return {"stock_revision": jobs.MODEL_REVISION}


def audit_packed_keys(name: str, tensor_keys: Sequence[str], paths: Sequence[str]) -> dict[str, Any]:
    """#21C3's key audit of a packed target. A decoder on two grids is audited once per grid, zero points
    expected on its affine layers alone."""
    decoder = TARGETS[name].decoder
    by_rule: dict[str, list[str]] = {}
    for path in paths:
        by_rule.setdefault(layer_decoder(decoder, path), []).append(path)
    audits = {
        rule: c3.audit_combined_tensor_keys(
            tensor_keys, held, expect_decoder_zp=DECODERS[rule].affine, expect_ple_packed=True
        )
        for rule, held in by_rule.items()
    }
    if len(audits) == 1:
        return next(iter(audits.values()))
    return {"passed": all(audit["passed"] for audit in audits.values()), "by_grid": audits}


def pack_target(args: argparse.Namespace) -> int:
    """Pack one #22F target into ``args.out_dir`` and write its accounting to ``args.out``.

    Raises ``RuntimeError`` unless all 258 decoder linears dequantize byte for byte to their snap, the decoder
    digest is the expected one where one is known, ``embed_tokens`` is the stock tensor and the keys audit clean.
    """
    started = time.monotonic()
    name = str(args.config)
    target = TARGETS[name]
    decoder = DECODERS[target.decoder]
    source, out_dir = Path(args.source), Path(args.out_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pack_to_int32, unpack_from_int32, ct_version = packed_probe._packer()
    modules = load_modules()
    paths = [str(module["path"]) for module in modules if module["quantized"]]
    keys = [f"{path}.weight" for path in paths]
    b1_spec = load_b1_spec()
    expected_affine_sha = getattr(args, "affine_params_sha256", None)
    expected_step0_sha = getattr(args, "step0_sha256", None)
    inputs: dict[str, Any] = {
        "config": name,
        "compressed_tensors": ct_version,
        **_verify_pack_inputs(
            decoder, source, args.moments, args.affine_params, expected_affine_sha256=expected_affine_sha
        ),
    }
    fixed: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if args.affine_params is not None:
        fixed, inputs["affine_params"] = load_fixed_affine(
            args.affine_params,
            decoder,
            modules,
            expected_affine_sha256=expected_affine_sha,
            expected_step0_sha256=expected_step0_sha,
        )
    channels = c1.load_channel_weights(args.moments, paths) if decoder.affine and not fixed else {}
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    checks = dict.fromkeys(
        ("on_grid", "dequantizes_exact", "params", "scales", "zero_point_elems", "code_bits", "packed_word_bits"), 0
    )
    checks.update(layers=len(paths), max_dequant_abs_diff=0.0)
    packed: dict[str, torch.Tensor] = {}
    digests: dict[str, bytes] = {}
    with contextlib.ExitStack() as stack:
        holders = fixed_clip_health.open_weights(stack, source, keys)
        for path, key in zip(paths, keys, strict=True):
            channel = channels[path].to(device) if channels else None
            rule = DECODERS[layer_decoder(target.decoder, path)]
            grid = snap_layer(
                target.decoder, path, holders[key].get_tensor(key).to(device), b1_spec, channel, fixed.get(path)
            )
            tensors, exact, max_diff = pack_layer(
                grid, word_bits(target.decoder, path, b1_spec), rule.group_size, pack_to_int32, unpack_from_int32
            )
            digests[key] = bf16_bytes_sha256(grid.snapped)
            checks["on_grid"] += 1
            checks["dequantizes_exact"] += int(exact)
            checks["max_dequant_abs_diff"] = max(checks["max_dequant_abs_diff"], max_diff)
            checks["params"] += grid.codes.numel()
            checks["scales"] += tensors["weight_scale"].numel()
            checks["zero_point_elems"] += tensors["weight_scale"].numel() if rule.affine else 0
            checks["code_bits"] += grid.bits * grid.codes.numel()
            checks["packed_word_bits"] += 16 * tensors["weight_scale"].numel() + 32 * sum(
                tensors[suffix].numel() for suffix in ("weight_packed", "weight_zero_point") if suffix in tensors
            )
            packed.update({f"{path}.{suffix}": tensor for suffix, tensor in tensors.items()})

    decoder_sha = c1.named_digest_sha256(digests)
    if decoder.expected_sha256 is not None and decoder_sha != decoder.expected_sha256:
        raise RuntimeError(f"{name}: decoder SHA-256 {decoder_sha} is not the expected {decoder.expected_sha256}")
    if checks["dequantizes_exact"] != len(paths):
        raise RuntimeError(f"{name}: {checks['dequantizes_exact']} of {len(paths)} linears dequantize exactly")

    ple_tensors, ple_stats = c3._quantize_ple_from_safetensors(source, target.ple, pack_to_int32, device)
    skipped = {*keys, ple.PLE_WEIGHT_KEY}
    rest: dict[str, torch.Tensor] = {}
    for weights in sorted(source.glob("*.safetensors")):
        with safe_open(str(weights), framework="pt") as handle:
            names = handle.keys()  # safe_open is not a mapping: it has no __iter__
            rest.update({key: handle.get_tensor(key) for key in names if key not in skipped})
    embed_sha = ple._tensor_sha256(rest[ple.EMBED_TOKENS_KEY])
    if embed_sha != c3.EXPECTED_EMBED_TOKENS_SHA256:
        raise RuntimeError(f"{name}: embed_tokens SHA-256 {embed_sha} is not the stock tensor's")
    everything = {**rest, **packed, **ple_tensors}
    audit = audit_packed_keys(name, list(everything), paths)
    if not audit["passed"]:
        raise RuntimeError(f"{name}: the tensor keys do not audit clean: {audit}")

    save_file(everything, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    for extra in source.iterdir():
        if extra.is_file() and extra.suffix != ".safetensors" and extra.name != "config.json":
            shutil.copy2(extra, out_dir / extra.name)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    quantization = build_quantization_config(name, modules, b1_spec=b1_spec)
    (out_dir / "config.json").write_text(
        json.dumps({**config, "quantization_config": quantization}, indent=2) + "\n", encoding="utf-8"
    )
    serialized = (out_dir / "model.safetensors").stat().st_size
    report = {
        "config": name,
        "inputs_verified": inputs,
        "served_decoder_linear_sha256": decoder_sha,
        "embed_tokens_sha256": embed_sha,
        "checks": checks,
        "key_audit": audit,
        "numerical_decoder_bpw": (
            checks["code_bits"] + 16 * checks["scales"] + 3 * checks["zero_point_elems"]
        ) / checks["params"],
        "physical_decoder_bpw": checks["packed_word_bits"] / checks["params"],
        "ple_stats": ple_stats,
        "serialized_checkpoint_bytes": serialized,
        "serialized_checkpoint_gib": round(serialized / 2**30, 4),
        "quantization_config_summary": {
            "groups": {
                group: {"targets": body["targets"], "weights": body["weights"]}
                for group, body in quantization["config_groups"].items()
            },
            "ignore_count": len(quantization["ignore"]),
        },
        "out_dir": str(out_dir),
        "seconds": round(time.monotonic() - started, 1),
    }  # fmt: skip
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("config", "served_decoder_linear_sha256", "seconds")}), flush=True)
    return 0


def _same_tensor(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Whether two tensors hold the same bytes under the same dtype and shape."""
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    flat = (left.contiguous().reshape(-1), right.contiguous().reshape(-1))
    return torch.equal(*(side.view(torch.uint8) if side.numel() else side for side in flat))


def _open_tensor_files(stack: contextlib.ExitStack, directory: Path) -> dict[str, Any]:
    """Tensor name to the open ``*.safetensors`` file of ``directory`` that holds it."""
    held: dict[str, Any] = {}
    for file in sorted(Path(directory).glob("*.safetensors")):
        handle = stack.enter_context(safe_open(str(file), framework="pt"))
        held.update(dict.fromkeys(handle.keys(), handle))
    if not held:
        raise FileNotFoundError(f"no *.safetensors files found in {directory}")
    return held


def pack_sweep_checkpoint(args: argparse.Namespace) -> int:
    """Pack one fixed-affine SFT checkpoint as the anchor's served checkpoint with the arm's codes.

    The master of ``args.checkpoint`` is quantized on its own buffers; everything outside the decoder, the INT8 PLE
    included, is the anchor's tensor. Raises, writing nothing, unless the codes deploy
    ``args.expected_decoder_sha256``, all 258 scales and zero points are the anchor's byte for byte, the anchor's
    PLE is the one quantized from ``args.stock``, the checkpoint holds the anchor's tensors outside the decoder and
    the stock PLE, and ``args.out_dir`` does not exist yet.
    """
    started = time.monotonic()
    name = str(args.config)
    if name not in SWEEP_TARGETS:
        raise ValueError(f"{name} is not a sweep target: {sorted(SWEEP_TARGETS)}")
    expected_sha = str(args.expected_decoder_sha256)
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError("--expected-decoder-sha256 is the deployed decoder digest of the checkpoint's arm record")
    target = TARGETS[name]
    decoder = DECODERS[target.decoder]
    checkpoint, anchor_dir, out_dir = Path(args.checkpoint), Path(args.anchor), Path(args.out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists: a sweep checkpoint is packed into a new directory")
    anchor_file = anchor_dir / "model.safetensors"
    inputs: dict[str, Any] = {
        "config": name,
        "checkpoint": str(checkpoint),
        "anchor_model_safetensors_sha256": c1.verify_sha256(
            anchor_file, ARM_B_AFFINE_PACKED_SHA256, "the uniform-W3 anchor's packed checkpoint"
        ),
        "stock": str(args.stock),
    }
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pack_to_int32, unpack_from_int32, inputs["compressed_tensors"] = packed_probe._packer()
    modules = load_modules()
    b1_spec = load_b1_spec()
    paths = [str(module["path"]) for module in modules if module["quantized"]]
    decoder_keys = {f"{path}.{suffix}" for path in paths for suffix in PACKED_SUFFIXES}
    ple_prefix = f"{ple.PLE_MODULE_PATH}."

    config_text = (anchor_dir / "config.json").read_text(encoding="utf-8")
    built = json.loads(json.dumps(build_quantization_config(name, modules, b1_spec=b1_spec)))
    if json.loads(config_text).get("quantization_config") != built:
        raise RuntimeError(f"{name}: the anchor's quantization_config is not this target's")

    checks = {"layers": len(paths), "dequantizes_exact": 0, "checkpoint_buffers_are_anchors": 0,
              "packed_scales_and_zero_points_are_anchors": 0, "codes": 0, "codes_changed_from_anchor": 0,
              "layers_with_changed_codes": 0, "max_dequant_abs_diff": 0.0}  # fmt: skip
    everything: dict[str, torch.Tensor] = {}
    digests: dict[str, bytes] = {}
    with contextlib.ExitStack() as stack:
        held = _open_tensor_files(stack, checkpoint)
        anchor = stack.enter_context(safe_open(str(anchor_file), framework="pt"))
        differing, absent, compared = [], [], 0
        for key in sorted(set(anchor.keys()) - decoder_keys):
            everything[key] = anchor.get_tensor(key)
            if key.startswith(ple_prefix):
                continue
            if key not in held:
                absent.append(key)
                continue
            compared += 1
            if not _same_tensor(held[key].get_tensor(key), everything[key]):
                differing.append(key)
        if differing or not compared:
            raise RuntimeError(
                f"{name}: {len(differing)} of {compared} tensors outside the decoder differ between the checkpoint "
                f"and the anchor (first {differing[:3]}): the anchor's are not what this arm ran with"
            )
        stock = _open_tensor_files(stack, Path(args.stock))
        if not _same_tensor(
            held[ple.PLE_WEIGHT_KEY].get_tensor(ple.PLE_WEIGHT_KEY),
            stock[ple.PLE_WEIGHT_KEY].get_tensor(ple.PLE_WEIGHT_KEY),
        ):
            raise RuntimeError(f"{name}: the checkpoint's PLE is not the stock snapshot's")
        ple_tensors, ple_stats = c3._quantize_ple_from_safetensors(Path(args.stock), target.ple, pack_to_int32, device)
        anchor_ple = {key for key in everything if key.startswith(ple_prefix)}
        if anchor_ple != set(ple_tensors) or not all(
            _same_tensor(tensor.cpu(), everything[key]) for key, tensor in ple_tensors.items()
        ):
            raise RuntimeError(f"{name}: the anchor's PLE is not the {target.ple} PLE of the stock snapshot")

        for path in paths:
            anchor_tensors = {suffix: anchor.get_tensor(f"{path}.{suffix}") for suffix in PACKED_SUFFIXES}
            anchor_zero = c1.unpack_dense_int3(anchor_tensors["weight_zero_point"], packed_dim=0)
            scales = held[path + affine_ste.AFFINE_SCALES_SUFFIX].get_tensor(path + affine_ste.AFFINE_SCALES_SUFFIX)
            zero_points = held[path + affine_ste.AFFINE_ZP_SUFFIX].get_tensor(path + affine_ste.AFFINE_ZP_SUFFIX)
            checks["checkpoint_buffers_are_anchors"] += int(
                _same_tensor(scales, anchor_tensors["weight_scale"])
                and zero_points.shape == anchor_zero.shape
                and torch.equal(zero_points.to(torch.int16), anchor_zero.to(torch.int16))
            )
            weight = held[f"{path}.weight"].get_tensor(f"{path}.weight").to(device)
            snap = affine_ste.snap_affine_weight(weight, scales.to(device), zero_points.to(device), decoder.group_size)
            grid = LayerGrid(snap.codes, snap.affine_scales, snap.affine_zero_points, snap.snapped_weight, 3)
            tensors, exact, max_diff = pack_layer(grid, 3, decoder.group_size, pack_to_int32, unpack_from_int32)
            digests[f"{path}.weight"] = bf16_bytes_sha256(grid.snapped)
            anchor_codes = c1.unpack_dense_int3(anchor_tensors["weight_packed"], packed_dim=1)
            changed = int((anchor_codes.to(torch.int16) != grid.codes.cpu().to(torch.int16)).sum().item())
            checks["dequantizes_exact"] += int(exact)
            checks["max_dequant_abs_diff"] = max(checks["max_dequant_abs_diff"], max_diff)
            checks["packed_scales_and_zero_points_are_anchors"] += int(all(
                _same_tensor(tensors[suffix], anchor_tensors[suffix])
                for suffix in ("weight_scale", "weight_zero_point", "weight_shape")
            ))  # fmt: skip
            checks["codes"] += grid.codes.numel()
            checks["codes_changed_from_anchor"] += changed
            checks["layers_with_changed_codes"] += int(changed > 0)
            everything.update({f"{path}.{suffix}": tensor for suffix, tensor in tensors.items()})

    decoder_sha = c1.named_digest_sha256(digests)
    if decoder_sha != expected_sha:
        raise RuntimeError(f"{name}: {checkpoint} deploys decoder {decoder_sha}, its arm record says {expected_sha}")
    for check in ("dequantizes_exact", "checkpoint_buffers_are_anchors", "packed_scales_and_zero_points_are_anchors"):
        if checks[check] != len(paths):
            raise RuntimeError(f"{name}: {check} holds for {checks[check]} of {len(paths)} linears")
    audit = c3.audit_combined_tensor_keys(list(everything), paths, expect_decoder_zp=True, expect_ple_packed=True)
    if not audit["passed"]:
        raise RuntimeError(f"{name}: the tensor keys do not audit clean: {audit}")

    out_dir.mkdir(parents=True)
    save_file(everything, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    for aux in PACKED_AUX_FILES:
        shutil.copy2(anchor_dir / aux, out_dir / aux)
    serialized = (out_dir / "model.safetensors").stat().st_size
    report = {
        "config": name,
        "arm": SWEEP_TARGETS[name][0],
        "step": SWEEP_TARGETS[name][1],
        "inputs_verified": inputs,
        "served_decoder_linear_sha256": decoder_sha,
        "expected_decoder_linear_sha256": expected_sha,
        "checks": checks,
        "code_change_rate_from_anchor": checks["codes_changed_from_anchor"] / checks["codes"],
        "non_decoder": {
            "tensors_from_anchor": len(everything) - len(paths) * len(PACKED_SUFFIXES),
            "compared_with_checkpoint": compared,
            "differing": 0,
            "anchor_tensors_not_in_checkpoint": absent,
            "anchor_ple_is_stock_ple_quantized": True,
            "checkpoint_ple_is_stock": True,
        },
        "ple_stats": ple_stats,
        "key_audit": audit,
        "model_safetensors_sha256": c1.file_sha256(out_dir / "model.safetensors"),
        "serialized_checkpoint_bytes": serialized,
        "serialized_checkpoint_gib": round(serialized / 2**30, 4),
        "out_dir": str(out_dir),
        "device": str(device),
        "seconds": round(time.monotonic() - started, 1),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    brief = ("config", "served_decoder_linear_sha256", "model_safetensors_sha256", "code_change_rate_from_anchor")
    print(json.dumps({key: report[key] for key in (*brief, "seconds")}), flush=True)
    return 0


def verify_packed(args: argparse.Namespace) -> int:
    """Dequantize every decoder linear of a packed checkpoint and write what it holds to ``args.out``.

    Raises ``RuntimeError`` unless the 258 linears rebuild the expected decoder digest (the target's, or the one
    given for a sweep checkpoint), and unless the stored scales and zero points are byte for byte the calibrated
    ones with ``--affine-params`` and the anchor's packed ones with ``--anchor``.
    """
    started = time.monotonic()
    name = str(args.config)
    decoder_name = TARGETS[name].decoder
    decoder = DECODERS[decoder_name]
    expected_sha = args.expected_decoder_sha256 or decoder.expected_sha256
    if name in SWEEP_TARGETS and not args.expected_decoder_sha256:
        raise ValueError(f"{name} is a sweep checkpoint: give --expected-decoder-sha256 from its arm record")
    if expected_sha is None:
        raise ValueError(f"{name} has no expected decoder digest to verify against")
    weights = Path(args.model) / "model.safetensors"
    modules = load_modules()
    paths = [str(module["path"]) for module in modules if module["quantized"]]
    b1_spec = load_b1_spec()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    words = {path: word_bits(decoder_name, path, b1_spec) for path in paths}
    unpack_from_int32 = packed_probe._packer()[1] if any(word != 3 for word in words.values()) else None
    fixed, binding = ({}, None)
    if args.affine_params is not None:
        fixed, binding = load_fixed_affine(
            args.affine_params,
            decoder,
            modules,
            expected_affine_sha256=getattr(args, "affine_params_sha256", None),
            expected_step0_sha256=getattr(args, "step0_sha256", None),
        )
    digests: dict[str, bytes] = {}
    calibration_equal = anchor_equal = 0
    with contextlib.ExitStack() as stack:
        handle = stack.enter_context(safe_open(str(weights), framework="pt"))
        anchor = None
        if args.anchor is not None:
            anchor_file = Path(args.anchor) / "model.safetensors"
            c1.verify_sha256(anchor_file, ARM_B_AFFINE_PACKED_SHA256, "the uniform-W3 anchor's packed checkpoint")
            anchor = stack.enter_context(safe_open(str(anchor_file), framework="pt"))
        stored = set(handle.keys())
        for path in paths:
            tensors = {
                suffix: handle.get_tensor(f"{path}.{suffix}").to(device)
                for suffix in ("weight_packed", "weight_scale", "weight_shape", "weight_zero_point")
                if f"{path}.{suffix}" in stored
            }
            group_size = DECODERS[layer_decoder(decoder_name, path)].group_size
            rebuilt, zero_points = unpack_layer(tensors, words[path], group_size, unpack_from_int32)
            digests[f"{path}.weight"] = bf16_bytes_sha256(rebuilt)
            if path in fixed and zero_points is not None:
                scales, calibrated = (tensor.to(device) for tensor in fixed[path])
                calibration_equal += int(
                    packed_probe._equal_bytes(tensors["weight_scale"], scales) and torch.equal(zero_points, calibrated)
                )
            if anchor is not None:
                anchor_equal += int(all(
                    f"{path}.{suffix}" in stored and _same_tensor(
                        tensors[suffix].cpu(), anchor.get_tensor(f"{path}.{suffix}")
                    )
                    for suffix in ("weight_scale", "weight_zero_point", "weight_shape")
                ))  # fmt: skip
        quantization = json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8"))
    decoder_sha = c1.named_digest_sha256(digests)
    report = {
        "config": name,
        "model_safetensors_sha256": c1.file_sha256(weights),
        "model_safetensors_bytes": weights.stat().st_size,
        "decoder_layers": len(paths),
        "served_decoder_linear_sha256": decoder_sha,
        "expected_decoder_linear_sha256": expected_sha,
        "decoder_codes_exact": decoder_sha == expected_sha,
        "affine_params": binding,
        "layers_on_calibrated_scales_and_zero_points": calibration_equal if fixed else None,
        "layers_on_anchor_scales_and_zero_points": anchor_equal if args.anchor is not None else None,
        "quantization_config_groups": {
            group: {"targets": body["targets"], "weights": body["weights"]}
            for group, body in quantization["quantization_config"]["config_groups"].items()
        },
        "device": str(device),
        "seconds": round(time.monotonic() - started, 1),
    }
    report["passed"] = bool(
        report["decoder_codes_exact"]
        and calibration_equal == len(fixed)
        and (args.anchor is None or anchor_equal == len(paths))
    )
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise RuntimeError(
            f"{name}: decoder digest {decoder_sha} against {expected_sha}, {calibration_equal} of {len(fixed)} "
            f"layers on the calibrated scales and zero points, {anchor_equal} on the anchor's"
        )
    print(json.dumps({key: report[key] for key in ("config", "served_decoder_linear_sha256", "seconds")}), flush=True)
    return 0


def _same_codes(left: torch.Tensor, right: torch.Tensor) -> bool:
    return left.shape == right.shape and torch.equal(left.to(torch.int16), right.to(torch.int16))


def verify_reference(args: argparse.Namespace) -> int:
    """Rebuild every decoder linear of ``args.config`` from ``args.source`` and require the packed checkpoint in
    ``args.model`` to hold exactly that: its codes, scales, zero points and dequantized BF16 weight.

    With ``args.trained_snap_sha256`` the source's plain symmetric W4 snap must be that digest, and the report
    counts the linears whose packed codes and scales are that snap's. ``args.affine_params_out`` receives the
    reference scales and zero points of the affine layers. Raises ``RuntimeError``, after writing ``args.out``,
    unless all of it holds, a decoder on two grids included: its W4 layers must then be the trained snap's.
    """
    started = time.monotonic()
    name = str(args.config)
    decoder_name = TARGETS[name].decoder
    decoder = DECODERS[decoder_name]
    weights = Path(args.model) / "model.safetensors"
    modules = load_modules()
    paths = [str(module["path"]) for module in modules if module["quantized"]]
    b1_spec = load_b1_spec()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    unpack_from_int32 = packed_probe._packer()[1]
    inputs = _verify_pack_inputs(decoder, Path(args.source), args.moments)
    channels = c1.load_channel_weights(args.moments, paths) if decoder.affine else {}
    checks = ("codes", "scales", "zero_points", "dequantized")
    exact = dict.fromkeys(checks, 0)
    failed: list[str] = []
    by_kind: dict[str, dict[str, Any]] = {}
    reference_digests: dict[str, bytes] = {}
    served_digests: dict[str, bytes] = {}
    w4_digests: dict[str, bytes] = {}
    scales_by_path: dict[str, torch.Tensor] = {}
    zero_points_by_path: dict[str, torch.Tensor] = {}
    with contextlib.ExitStack() as stack:
        handle = stack.enter_context(safe_open(str(weights), framework="pt"))
        stored = set(handle.keys())
        holders = fixed_clip_health.open_weights(stack, Path(args.source), [f"{path}.weight" for path in paths])
        for path in paths:
            key = f"{path}.weight"
            rule = DECODERS[layer_decoder(decoder_name, path)]
            master = holders[key].get_tensor(key).to(device)
            reference = snap_layer(
                decoder_name, path, master, b1_spec, channels[path].to(device) if rule.affine else None
            )
            tensors = {
                suffix: handle.get_tensor(f"{path}.{suffix}").to(device)
                for suffix in PACKED_SUFFIXES
                if f"{path}.{suffix}" in stored
            }
            word = word_bits(decoder_name, path, b1_spec)
            held = unpack_grid(tensors, word, rule.group_size, unpack_from_int32)
            layer = {
                "codes": _same_codes(held.codes, reference.codes),
                "scales": _same_tensor(held.scales, reference.scales.to(torch.bfloat16)),
                "zero_points": (
                    held.zero_points is None
                    if reference.zero_points is None
                    else held.zero_points is not None and _same_codes(held.zero_points, reference.zero_points)
                ),
                "dequantized": _same_tensor(held.snapped, reference.snapped),
            }
            for check in checks:
                exact[check] += int(layer[check])
            if not all(layer.values()):
                failed.append(path)
            reference_digests[key] = bf16_bytes_sha256(reference.snapped)
            served_digests[key] = bf16_bytes_sha256(held.snapped)
            name_of_kind = path.rsplit(".", 1)[-1]
            kind = by_kind.setdefault(name_of_kind, {
                "layers": 0, "bits": reference.bits, "word_bits": word, "group_size": rule.group_size,
                "symmetric": not rule.affine, "kernel": decoder.kernels[FUSED_KIND[name_of_kind]],
                "layers_on_the_trained_w4_grid": 0,
            })  # fmt: skip
            kind["layers"] += 1
            if reference.zero_points is not None:
                scales_by_path[path] = reference.scales.to(torch.bfloat16).cpu()
                zero_points_by_path[path] = reference.zero_points.to(torch.int8).cpu()
            if args.trained_snap_sha256:
                trained = snap_layer("conv_w4", path, master, b1_spec, None)
                w4_digests[key] = bf16_bytes_sha256(trained.snapped)
                kind["layers_on_the_trained_w4_grid"] += int(
                    held.zero_points is None
                    and _same_codes(held.codes, trained.codes)
                    and _same_tensor(held.scales, trained.scales.to(torch.bfloat16))
                )
    report: dict[str, Any] = {
        "config": name,
        "inputs_verified": inputs,
        "model_safetensors_sha256": c1.file_sha256(weights),
        "model_safetensors_bytes": weights.stat().st_size,
        "decoder_layers": len(paths),
        "reference_decoder_linear_sha256": c1.named_digest_sha256(reference_digests),
        "served_decoder_linear_sha256": c1.named_digest_sha256(served_digests),
        "layers_exact": exact,
        "layers_not_exact": failed[:10],
        "representation_by_kind": by_kind,
        "trained_w4": None,
        "affine_params": None,
        "device": str(device),
    }
    passed = all(exact[check] == len(paths) for check in checks)
    if args.trained_snap_sha256:
        w4_layers = [path for path in paths if not DECODERS[layer_decoder(decoder_name, path)].affine]
        on_grid = sum(kind["layers_on_the_trained_w4_grid"] for kind in by_kind.values())
        w4_sha = c1.named_digest_sha256(w4_digests)
        report["trained_w4"] = {
            "source_w4_snap_sha256": w4_sha,
            "trained_snap_sha256": args.trained_snap_sha256,
            "source_is_the_trained_model": w4_sha == args.trained_snap_sha256,
            "w4_layers": len(w4_layers),
            "layers_with_the_trained_codes_and_scales": on_grid,
            "w4_layers_are_the_trained_grid": on_grid == len(w4_layers),
        }
        passed = passed and w4_sha == args.trained_snap_sha256 and on_grid == len(w4_layers)
    if args.affine_params_out is not None and scales_by_path:
        report["affine_params"] = affine_ste.save_affine_params(
            args.affine_params_out,
            scales_by_path,
            zero_points_by_path,
            metadata={
                "candidate": decoder_name,
                "source_master": decoder.source,
                "moments_sha256": inputs.get("moments_sha256"),
                "reference_snapped_decoder_linear_sha256": report["reference_decoder_linear_sha256"],
            },
            group_size=decoder.group_size,
        )
    report["passed"] = bool(passed)
    report["seconds"] = round(time.monotonic() - started, 1)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise RuntimeError(
            f"{name}: the packed checkpoint is not its reference: {exact} of {len(paths)} layers exact, "
            f"trained W4 {report['trained_w4']}"
        )
    brief = ("config", "reference_decoder_linear_sha256", "model_safetensors_sha256", "layers_exact", "seconds")
    print(json.dumps({key: report[key] for key in brief}), flush=True)
    return 0


# ---------------------------------------------------------------------------
# Serving benchmark: warmed streaming trials at fixed concurrency
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], rank: float) -> float:
    """The ``rank``-th percentile of ``values`` by linear interpolation between order statistics."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * rank / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def distribution(values: Sequence[float]) -> dict[str, Any]:
    """``n``, mean, p10/p25/p50/p75/p90 and max of ``values``; every statistic is ``None`` when it is empty."""
    names = ("mean", *(f"p{rank}" for rank in PERCENTILES), "max")
    if not values:
        return {"n": 0, **dict.fromkeys(names)}
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        **{f"p{rank}": percentile(values, rank) for rank in PERCENTILES},
        "max": max(values),
    }


def completion_length_distributions(per_item: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Completion-token distributions of scored items, over all and split by strict and by relaxed correctness.

    Each item is ``{"tokens", "strict", "relaxed"}``.
    """
    items = list(per_item.values())
    split = {"all": [int(item["tokens"]) for item in items]}
    for rule in ("strict", "relaxed"):
        split[f"correct_{rule}"] = [int(item["tokens"]) for item in items if item[rule]]
        split[f"incorrect_{rule}"] = [int(item["tokens"]) for item in items if not item[rule]]
    return {group: distribution(tokens) for group, tokens in split.items()}


def gpu_seconds_per_correct(wall_seconds: float, correct: int, gpus: int = SERVING_GPUS) -> Optional[float]:
    """GPU-seconds a trial spent for each correct answer; ``None`` when none is correct."""
    return wall_seconds * gpus / correct if correct else None


def parse_completion_stream(lines: Iterable[bytes], started: float, clock: Callable[[], float]) -> dict[str, Any]:
    """Read one ``/v1/completions`` event stream: the text, its timing and the usage of the closing chunk.

    ``ttft_seconds`` is the arrival of the first chunk that carries text, ``e2e_seconds`` the end of the stream,
    both from ``started``.
    """
    pieces: list[str] = []
    first: Optional[float] = None
    finish: Optional[str] = None
    usage: Mapping[str, Any] = {}
    for raw in lines:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        if data == "[DONE]":
            break
        payload = json.loads(data)
        usage = payload.get("usage") or usage
        for choice in payload.get("choices") or ():
            if choice.get("text"):
                first = clock() - started if first is None else first
                pieces.append(choice["text"])
            finish = choice.get("finish_reason") or finish
    return {
        "text": "".join(pieces),
        "ttft_seconds": first,
        "e2e_seconds": clock() - started,
        "finish_reason": finish,
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
    }


def stream_record(request: Mapping[str, Any], parsed: Mapping[str, Any]) -> dict[str, Any]:
    """The completion record of one streamed request. Raises ``ValueError`` when the stream reported no usage."""
    tokens, first, total = parsed["completion_tokens"], parsed["ttft_seconds"], parsed["e2e_seconds"]
    if tokens is None or first is None:
        raise ValueError("the stream ended without text or without a usage chunk")
    expected = request.get("prompt_tokens")
    return {
        "id": request["id"],
        "text": parsed["text"],
        "num_tokens": int(tokens),
        "finish_reason": parsed["finish_reason"],
        "truncated": parsed["finish_reason"] == "length",
        "prompt_tokens": parsed["prompt_tokens"],
        "prompt_tokens_match": None if expected is None else parsed["prompt_tokens"] == expected,
        "ttft_seconds": first,
        "e2e_seconds": total,
        "decode_ms_per_token": 1000.0 * (total - first) / (int(tokens) - 1) if int(tokens) > 1 else None,
    }


def stream_completion(request: Mapping[str, Any]) -> dict[str, Any]:
    body = {**modal_eval.completion_body(dict(request)), "stream": True, "stream_options": {"include_usage": True}}
    body.pop("return_token_ids")
    call = urllib.request.Request(
        f"http://127.0.0.1:{modal_eval.VLLM_PORT}/v1/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(call, timeout=STREAM_TIMEOUT_SECONDS) as reply:
            return stream_record(request, parse_completion_stream(reply, started, time.monotonic))
    except Exception as error:  # noqa: BLE001 - one failed request must not lose the trial
        return {"id": request["id"], "error": f"{type(error).__name__}: {error}"[:500]}


def run_trial(requests: Sequence[Mapping[str, Any]], concurrency: int) -> tuple[list[dict[str, Any]], float]:
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        records = list(pool.map(stream_completion, requests))
    return records, time.monotonic() - started


def summarize_trial(
    records: Sequence[Mapping[str, Any]],
    wall_seconds: float,
    concurrency: int,
    correct: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """The metrics of one trial; with ``correct`` (id to ``{"strict", "relaxed"}``) also GPU-seconds per correct."""
    answered = [record for record in records if "error" not in record]
    tokens = sum(int(record["num_tokens"]) for record in answered)
    decode = [record["decode_ms_per_token"] for record in answered if record["decode_ms_per_token"] is not None]
    summary = {
        "concurrency": concurrency,
        "requests": len(records),
        "failed_requests": len(records) - len(answered),
        "truncated": sum(bool(record["truncated"]) for record in answered),
        "prompt_token_mismatches": sum(record["prompt_tokens_match"] is False for record in answered),
        "completion_tokens": tokens,
        "wall_seconds": wall_seconds,
        "gpu_seconds": wall_seconds * SERVING_GPUS,
        "tokens_per_second": tokens / wall_seconds if wall_seconds > 0 else None,
        "ttft_seconds": distribution([record["ttft_seconds"] for record in answered]),
        "e2e_seconds": distribution([record["e2e_seconds"] for record in answered]),
        "decode_ms_per_token": distribution(decode),
        "completion_tokens_distribution": distribution([int(record["num_tokens"]) for record in answered]),
    }
    if correct is not None:
        for rule in ("strict", "relaxed"):
            count = sum(bool(correct[str(record["id"])][rule]) for record in answered)
            summary[f"correct_{rule}"] = count
            summary[f"gpu_seconds_per_correct_{rule}"] = gpu_seconds_per_correct(wall_seconds, count)
    return summary


def _trial_metric(trial: Mapping[str, Any], metric: str) -> Optional[float]:
    value = trial.get(metric)
    return value.get("p50") if isinstance(value, Mapping) else value


def aggregate_trials(trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean, sample SD, min and max over the repeated trials of one concurrency; ``complete`` needs every repeat
    answered in full. The latency distributions enter by their per-trial median."""
    metrics = (
        "tokens_per_second", "wall_seconds", "completion_tokens", "ttft_seconds", "e2e_seconds",
        "decode_ms_per_token", "gpu_seconds_per_correct_strict", "gpu_seconds_per_correct_relaxed",
    )  # fmt: skip
    aggregate: dict[str, Any] = {
        "trials": len(trials),
        "failed_requests": sum(int(trial["failed_requests"]) for trial in trials),
    }
    aggregate["complete"] = len(trials) >= SERVING_REPEATS and aggregate["failed_requests"] == 0
    for metric in metrics:
        values = [_trial_metric(trial, metric) for trial in trials]
        if not values or any(value is None for value in values):
            continue
        aggregate[metric] = {
            "mean": statistics.fmean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else None,
            "min": min(values),
            "max": max(values),
            "values": values,
        }
    return aggregate


@contextlib.contextmanager
def vllm_server(model_dir: Path, log_path: Path) -> Iterator[float]:
    """``vllm serve`` on ``model_dir`` for the body of the block; yields the seconds it took to answer ``/health``.

    Raises ``RuntimeError`` when a server already answers on the port, exits early or is not ready in time.
    """
    if modal_eval._healthy():
        raise RuntimeError(f"a server already answers on port {modal_eval.VLLM_PORT}")
    started = time.monotonic()
    with open(log_path, "w", encoding="utf-8") as log:
        server = subprocess.Popen(
            modal_eval.vllm_serve_command(str(model_dir), None), stdout=log, stderr=subprocess.STDOUT
        )
        try:
            while not modal_eval._healthy():
                if server.poll() is not None:
                    raise RuntimeError(f"vllm serve exited with {server.returncode} before it was ready")
                if time.monotonic() - started > SERVER_READY_TIMEOUT_SECONDS:
                    raise RuntimeError(f"vllm serve was not ready after {SERVER_READY_TIMEOUT_SECONDS} s")
                time.sleep(5)
            yield round(time.monotonic() - started, 1)
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=15)
            time.sleep(3)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_serving_bench(
    model_dir: Path,
    requests_path: Path,
    sanity: Sequence[Mapping[str, Any]],
    out_dir: Path,
    tag: str,
    *,
    concurrencies: Sequence[int],
    deadline: float,
) -> dict[str, Any]:
    """Time ``SERVING_REPEATS`` trials at each concurrency on one warmed server and write ``<tag>.serving.json``.

    Every prompt is answered once at ``c3.WARMUP_MAX_TOKENS`` before timing, so each trial meets the same kernels
    and the same prefix cache. A trial is not started past ``deadline`` (``time.monotonic``).
    """
    requests = read_jsonl(requests_path)
    summary: dict[str, Any] = {
        "tag": tag,
        "model": str(model_dir),
        "requests_sha256": c1.file_sha256(requests_path),
        "prompts": len(requests),
        "repeats": SERVING_REPEATS,
        "trials": [],
    }
    try:
        with vllm_server(model_dir, out_dir / f"{tag}.serving.server.log") as ready_seconds:
            summary["server_ready_seconds"] = ready_seconds
            checked = [modal_eval.answer(dict(request)) for request in sanity]
            problems = modal_eval.sanity_problems(checked, list(sanity))
            if problems:
                raise RuntimeError("; ".join(problems))
            warm, warm_seconds = run_trial(
                [{**request, "max_tokens": c3.WARMUP_MAX_TOKENS} for request in requests], max(concurrencies)
            )
            summary["warmup"] = summarize_trial(warm, warm_seconds, max(concurrencies))
            if summary["warmup"]["failed_requests"]:
                raise RuntimeError(f"warm-up failed: {next(record['error'] for record in warm if 'error' in record)}")
            for concurrency in concurrencies:
                subset = requests[:SERVING_C1_PROMPTS] if concurrency == 1 else requests
                for repeat in range(SERVING_REPEATS):
                    if time.monotonic() > deadline:
                        summary["stopped_for_budget"] = True
                        break
                    records, wall_seconds = run_trial(subset, concurrency)
                    completions = f"{tag}.c{concurrency}.r{repeat}.completions.jsonl"
                    write_jsonl(out_dir / completions, records)
                    trial = summarize_trial(records, wall_seconds, concurrency)
                    summary["trials"].append({"repeat": repeat, "completions_file": completions, **trial})
                    print(f"[{tag}] c={concurrency} repeat {repeat}: {wall_seconds:.1f} s", flush=True)
    except RuntimeError as error:
        summary["error"] = str(error)
    summary["aggregate"] = {
        str(concurrency): aggregate_trials([t for t in summary["trials"] if t["concurrency"] == concurrency])
        for concurrency in concurrencies
    }
    summary["complete"] = "error" not in summary and all(
        aggregate["complete"] for aggregate in summary["aggregate"].values()
    )
    (out_dir / f"{tag}.serving.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Frozen manifests
# ---------------------------------------------------------------------------


def _digest(parts: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _display_path(path: Path) -> str:
    resolved = Path(path).resolve()
    return resolved.relative_to(REPO_ROOT).as_posix() if resolved.is_relative_to(REPO_ROOT) else str(resolved)


def request_file_facts(path: Path) -> dict[str, Any]:
    """What pins one request file: its bytes, queue order, prompts, seeds and token budget."""
    rows = read_jsonl(path)
    return {
        "path": _display_path(path),
        "sha256": c1.file_sha256(path),
        "bytes": Path(path).stat().st_size,
        "rows": len(rows),
        "suites": dict(Counter(str(row["id"]).partition("::")[0] for row in rows)),
        "queue_order_sha256": _digest(str(row["id"]) for row in rows),
        "prompts_sha256": _digest(str(row["prompt"]) for row in rows),
        "seeds_sha256": _digest(str(row["seed"]) for row in rows),
        "max_tokens": sorted({int(row["max_tokens"]) for row in rows}),
    }


def _contract() -> dict[str, Any]:
    return {
        "image": jobs.VLLM_IMAGE,
        "flavor": c3.FLAVOR,
        "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120)",
        "server_command": modal_eval.vllm_serve_command("<model>"),
        "sampling": dict(modal_eval.SAMPLING),
    }


def build_frozen_requests_manifest(seed_files: Mapping[int, Path], concise: Path, sanity: Path) -> dict[str, Any]:
    """The canonical 710-prompt queue of every #22F evaluation, one file per seed, and its concise twin.

    Raises ``ValueError`` unless seed 0 holds the four suites at their sizes, every other seed file keeps its
    ids, order and prompts with each seed moved by ``seed * SEED_STRIDE``, and the concise file is the
    ``dev_math`` rows of seed 0 (ids, order, seeds) under a different prompt.
    """
    base = read_jsonl(seed_files[0])
    suites = dict(Counter(str(row["id"]).partition("::")[0] for row in base))
    if suites != EXPECTED_SUITES:
        raise ValueError(f"{seed_files[0]} holds {suites}, not {EXPECTED_SUITES}")
    for seed, path in seed_files.items():
        rows = read_jsonl(path)
        if [(row["id"], row["prompt"]) for row in rows] != [(row["id"], row["prompt"]) for row in base]:
            raise ValueError(f"{path}: its ids, order or prompts are not those of seed 0")
        if [int(row["seed"]) for row in rows] != [int(row["seed"]) + seed * SEED_STRIDE for row in base]:
            raise ValueError(f"{path}: its seeds are not those of seed 0 moved by {seed * SEED_STRIDE}")
    math_rows = [row for row in base if str(row["id"]).startswith(f"{SERVING_SUITE}::")]
    concise_rows = read_jsonl(concise)
    if [(row["id"], row["seed"]) for row in concise_rows] != [(row["id"], row["seed"]) for row in math_rows]:
        raise ValueError(f"{concise}: its ids, order or seeds are not those of the seed-0 {SERVING_SUITE} rows")
    if any(ours["prompt"] == plain["prompt"] for ours, plain in zip(concise_rows, math_rows, strict=True)):
        raise ValueError(f"{concise}: a prompt is the plain one, without the concise instruction")
    return {
        "frozen_utc": _utc(),
        **_contract(),
        "concurrency": EVAL_CONCURRENCY,
        "math_grader": "sympy, locked (evaluation.require_locked_math_grader)",
        "queue_parity": "runs are compared only when answered from the same file, in file order, at this concurrency",
        "seed_stride": SEED_STRIDE,
        "seeds": {str(seed): request_file_facts(path) for seed, path in sorted(seed_files.items())},
        "concise_dev_math": {
            **request_file_facts(concise),
            "instruction": "evaluation.prompting.CONCISE_MATH_INSTRUCTION, appended to dev_math only",
            "paired_with": f"the seed-0 {SERVING_SUITE} rows: same ids, order and per-item seeds",
        },
        "sanity": {"path": _display_path(sanity), "sha256": c1.file_sha256(sanity)},
    }


def build_frozen_serving_manifest(seed0: Path, concise: Path, out_dir: Path) -> dict[str, Any]:
    """Write the serving prompt files into ``out_dir`` and return the manifest that pins the benchmark."""
    plain = [row for row in read_jsonl(seed0) if str(row["id"]).startswith(f"{SERVING_SUITE}::")][:SERVING_PROMPTS]
    if len(plain) != SERVING_PROMPTS:
        raise ValueError(f"{seed0} holds {len(plain)} {SERVING_SUITE} prompts, fewer than {SERVING_PROMPTS}")
    by_id = {row["id"]: row for row in read_jsonl(concise)}
    files = {"plain": out_dir / "serving_requests.jsonl", "concise": out_dir / "serving_requests_concise.jsonl"}
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(files["plain"], plain)
    write_jsonl(files["concise"], [by_id[row["id"]] for row in plain])
    return {
        "frozen_utc": _utc(),
        **_contract(),
        "gpus": SERVING_GPUS,
        "prompt_set": {
            "selection": f"the first {SERVING_PROMPTS} {SERVING_SUITE} rows of the frozen seed-0 queue, in order",
            "source_sha256": c1.file_sha256(seed0),
            **{label: request_file_facts(path) for label, path in files.items()},
        },
        "concurrency": list(SERVING_CONCURRENCIES),
        "optional_concurrency": [8],
        "c1_subset": {
            "selection": f"the first {SERVING_C1_PROMPTS} prompts of the set, one request at a time",
            "ids": [row["id"] for row in plain[:SERVING_C1_PROMPTS]],
        },
        "repeats": SERVING_REPEATS,
        "warmup": (
            f"every prompt answered once at max_tokens={c3.WARMUP_MAX_TOKENS} and the highest concurrency, untimed; "
            "each timed trial then meets the same compiled kernels and the same prefix cache"
        ),
        "definitions": {
            "ttft_seconds": "request sent to the first streamed /v1/completions chunk that carries text",
            "e2e_seconds": "request sent to the end of its stream",
            "decode_ms_per_token": "(e2e - ttft) / (completion tokens - 1), in milliseconds",
            "tokens_per_second": "completion tokens of a trial over its wall-clock seconds",
            "gpu_seconds_per_correct": "wall-clock seconds of a c=32 trial times the GPU count, over its correct "
            "answers (strict: boxed and graded; relaxed: also an unboxed closing answer)",
            "aggregate": "mean and sample SD over the repeats; a latency enters by its per-trial median",
        },
    }


def freeze(out_dir: Path) -> dict[str, Path]:
    """Write both manifests into ``out_dir``. Raises ``SystemExit`` when one exists and pins something else."""
    built = {
        REQUESTS_MANIFEST: build_frozen_requests_manifest(SEED_REQUESTS, CONCISE_REQUESTS, SANITY_REQUESTS),
        SERVING_MANIFEST: build_frozen_serving_manifest(SEED_REQUESTS[0], CONCISE_REQUESTS, out_dir),
    }
    written = {}
    for name, manifest in built.items():
        path = out_dir / name
        if path.exists():
            frozen = json.loads(path.read_text(encoding="utf-8"))
            if {**frozen, "frozen_utc": None} != {**json.loads(json.dumps(manifest)), "frozen_utc": None}:
                raise SystemExit(f"{path} is frozen and pins something else: it is not rewritten")
        else:
            path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        written[name] = path
    return written


# ---------------------------------------------------------------------------
# Deterministic parity probe of two served targets
# ---------------------------------------------------------------------------


def parity_probe_rows(requests: Sequence[Mapping[str, Any]], per_suite: int = PARITY_PROBE_PER_SUITE) -> list[dict]:
    """The first ``per_suite`` requests of each suite, in the frozen file's order."""
    return [dict(row) for suite in packed_probe.SUITES
            for row in [r for r in requests if str(r["id"]).startswith(f"{suite}::")][:per_suite]]  # fmt: skip


def parity_probe(args: argparse.Namespace) -> int:
    """Inside the job: load one target in vLLM and record, one prompt at a time at temperature 0, the top
    log-probabilities at every prompt position and over a short greedy continuation."""
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from vllm import LLM, SamplingParams  # noqa: PLC0415 - in the vLLM image only

    rows = parity_probe_rows(read_jsonl(Path(args.requests)))
    started = time.monotonic()
    llm = LLM(
        model=str(args.model), dtype="bfloat16", max_model_len=packed_probe.MAX_MODEL_LEN,
        gpu_memory_utilization=packed_probe.GPU_MEMORY_UTILIZATION, seed=0, enable_prefix_caching=False,
    )  # fmt: skip
    load_seconds = round(time.monotonic() - started, 2)
    tokenizer = llm.get_tokenizer()
    greedy = SamplingParams(
        temperature=0.0, max_tokens=PARITY_PROBE_NEW_TOKENS, logprobs=packed_probe.TOP_LOGPROBS,
        prompt_logprobs=packed_probe.TOP_LOGPROBS,
    )  # fmt: skip
    records = []
    for row in rows:
        tokens = tokenizer.encode(row["prompt"], add_special_tokens=False)
        output = llm.generate([{"prompt_token_ids": tokens}], greedy)[0]
        completion = output.outputs[0]
        records.append({
            "id": row["id"],
            "prompt_token_ids": tokens,
            "prompt_logprobs": [packed_probe._logprob_table(entry) for entry in (output.prompt_logprobs or [])[1:]],
            "greedy_token_ids": list(completion.token_ids),
            "greedy_logprobs": [packed_probe._logprob_table(entry) for entry in (completion.logprobs or [])],
        })  # fmt: skip
    finite = all(math.isfinite(value) for record in records
                 for table in (*record["prompt_logprobs"], *record["greedy_logprobs"]) for value in table.values())  # fmt: skip
    result = {"model": str(args.model), "load_seconds": load_seconds, "prompts": len(records), "batch_size": 1,
              "temperature": 0.0, "new_tokens": PARITY_PROBE_NEW_TOKENS, "top_logprobs": packed_probe.TOP_LOGPROBS,
              "has_non_finite_logprob": not finite, "parity": records}  # fmt: skip
    Path(args.out).write_text(json.dumps(result) + "\n", encoding="utf-8")
    return 0


def _top1(table: Mapping[Any, float]) -> int:
    return int(max(table, key=lambda token: table[token]))


def parity_contrast(reference: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Two targets' parity records compared where both saw the same prefix.

    Every prompt position is teacher-forced, so its prefix is the same for both; a greedy position counts only
    up to and including the first token at which the continuations differ, since later ones follow different
    prefixes. The log-probability difference is taken on the reference's top token where the candidate lists it.
    Raises ``ValueError`` when the records are not the same prompts in the same order.
    """
    counts = {"prompt": [0, 0], "greedy": [0, 0]}
    differences: list[float] = []
    unlisted = identical = 0
    divergence = []
    for ours, theirs in zip(reference, candidate, strict=True):
        if ours["id"] != theirs["id"] or ours["prompt_token_ids"] != theirs["prompt_token_ids"]:
            raise ValueError(f"the parity records differ in prompt or order at {ours['id']} / {theirs['id']}")
        mine, other = list(ours["greedy_token_ids"]), list(theirs["greedy_token_ids"])
        first = next((i for i, (a, b) in enumerate(zip(mine, other)) if a != b), None)
        if first is None and len(mine) != len(other):
            first = min(len(mine), len(other))
        identical += first is None
        divergence.append({"id": ours["id"], "first_divergent_greedy_token": first, "greedy_tokens": len(mine)})
        aligned = min(len(mine), len(other)) if first is None else first + 1
        parts = (("prompt", zip(ours["prompt_logprobs"], theirs["prompt_logprobs"], strict=True)),
                 ("greedy", list(zip(ours["greedy_logprobs"], theirs["greedy_logprobs"]))[:aligned]))  # fmt: skip
        for kind, steps in parts:
            for left, right in steps:
                if not left or not right:
                    continue
                left = {int(token): value for token, value in left.items()}
                right = {int(token): value for token, value in right.items()}
                top = _top1(left)
                counts[kind][0] += top == _top1(right)
                counts[kind][1] += 1
                if top in right:
                    differences.append(abs(left[top] - right[top]))
                else:
                    unlisted += 1
    agree, positions = (sum(pair[index] for pair in counts.values()) for index in (0, 1))
    if not positions:
        raise ValueError("the parity records hold no position with log-probabilities")
    ordered = sorted(differences)
    return {
        "prompts": len(divergence),
        "aligned_positions": positions,
        "top1_agreement": agree / positions,
        "top1_agreement_prompt_positions": counts["prompt"][0] / counts["prompt"][1] if counts["prompt"][1] else None,
        "top1_agreement_aligned_greedy_positions": (
            counts["greedy"][0] / counts["greedy"][1] if counts["greedy"][1] else None
        ),
        "prompt_positions": counts["prompt"][1],
        "aligned_greedy_positions": counts["greedy"][1],
        "mean_abs_logprob_difference_on_reference_top1": sum(differences) / len(differences) if differences else None,
        "median_abs_logprob_difference_on_reference_top1": ordered[len(ordered) // 2] if ordered else None,
        "max_abs_logprob_difference_on_reference_top1": ordered[-1] if ordered else None,
        "reference_top1_not_in_candidate_top_list": unlisted,
        "identical_greedy_continuations": identical,
        "divergence": divergence,
    }


def parity_compare(args: argparse.Namespace) -> int:
    """Workstation: write the contrast of two ``parity-probe`` records."""
    reference, candidate = (json.loads(Path(path).read_text(encoding="utf-8")) for path in (args.reference, args.candidate))
    report = {
        "reference": str(args.reference), "candidate": str(args.candidate),
        "settings": {key: reference.get(key) for key in ("batch_size", "temperature", "new_tokens", "top_logprobs")},
        "has_non_finite_logprob": bool(reference["has_non_finite_logprob"] or candidate["has_non_finite_logprob"]),
        **parity_contrast(reference["parity"], candidate["parity"]),
    }  # fmt: skip
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "divergence"}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# In-job driver
# ---------------------------------------------------------------------------


def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _source_dir(kind: str, plan: Mapping[str, Any], work: Path, sources: dict[str, Path]) -> Path:
    if kind not in sources:
        spec, local = plan["sources"][kind], work / "src" / kind
        if "repo_id" in spec:
            snapshot_download(spec["repo_id"], revision=spec["revision"], local_dir=str(local))
        else:
            shutil.copytree(spec["path"], local)
        sources[kind] = local
    return sources[kind]


def _fetch_packed(step: Mapping[str, Any], plan: Mapping[str, Any], model_dir: Path, out: Path) -> dict[str, Any]:
    """Copy a step's packed checkpoint from the bucket and verify its file digest and its decoder codes."""
    name = step["target"]
    started = time.monotonic()
    shutil.copytree(step["packed"], model_dir)
    digest = c1.file_sha256(model_dir / "model.safetensors")
    verify_json = out / f"{name}_verify.json"
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "verify-packed", "--config", name,
               "--model", str(model_dir), "--out", str(verify_json)]  # fmt: skip
    if plan.get("decoder_sha256"):
        command += ["--expected-decoder-sha256", plan["decoder_sha256"]]
    child = c3._child(command, out / f"{name}_verify.log", FETCH_PACKED_TIMEOUT_SECONDS)
    verified = json.loads(verify_json.read_text(encoding="utf-8")) if verify_json.exists() else {}
    return {
        "packed_from": step["packed"],
        "model_safetensors_sha256": digest,
        "expected_model_safetensors_sha256": plan["packed_sha256"],
        "verify": {**verified, "child": child},
        "passed": bool(digest == plan["packed_sha256"] and child["returncode"] == 0 and verified.get("passed")),
        "seconds": round(time.monotonic() - started, 1),
    }


def _run_step(
    step: Mapping[str, Any],
    plan: Mapping[str, Any],
    record: dict[str, Any],
    *,
    work: Path,
    out: Path,
    sources: dict[str, Path],
    prompts_file: Path,
    remaining: Callable[[], float],
    publish: Callable[[], None],
    after_pack: Optional[Callable[[Path], Optional[str]]] = None,
    before_cleanup: Optional[Callable[[Path], None]] = None,
) -> str:
    """Run one step and return its verdict. A part is skipped when less than its reserve is left of the budget.

    ``after_pack`` is given a packed target's directory before anything serves it; a verdict it returns ends the
    step.
    """
    name = step["target"]
    target = TARGETS[name]
    me = [sys.executable, "-u"]
    if target.decoder is None:
        model_dir = _source_dir(target.hub, plan, work, sources)
    elif step.get("packed"):
        if remaining() < PART_RESERVE_SECONDS["pack"]:
            return "SKIPPED_BUDGET"
        model_dir = work / name
        record["pack"] = _fetch_packed(step, plan, model_dir, out)
        publish()
        if not record["pack"]["passed"]:
            shutil.rmtree(model_dir, ignore_errors=True)
            return "FAILED_AT_PACKING"
    else:
        if remaining() < PART_RESERVE_SECONDS["pack"]:
            return "SKIPPED_BUDGET"
        model_dir, pack_json = work / name, out / f"{name}_pack.json"
        command = [
            *me, str(Path(__file__).resolve()), "pack", "--config", name,
            "--source", str(_source_dir(DECODERS[target.decoder].source, plan, work, sources)),
            "--out-dir", str(model_dir), "--out", str(pack_json),
        ]  # fmt: skip
        if DECODERS[target.decoder].fixed_affine_sha256 is not None:
            command += ["--affine-params", plan["affine_params"]]
            if plan.get("affine_params_sha256"):
                command += ["--affine-params-sha256", str(plan["affine_params_sha256"])]
            if plan.get("step0_sha256"):
                command += ["--step0-sha256", str(plan["step0_sha256"])]
        elif DECODERS[target.decoder].affine:
            command += ["--moments", plan["moments"]]
        child = c3._child(command, out / f"{name}_pack.log", c3.PACK_TIMEOUT_SECONDS)
        packed = json.loads(pack_json.read_text(encoding="utf-8")) if pack_json.exists() else {}
        record["pack"] = {**packed, "child": child}
        publish()
        if child["returncode"] != 0:
            return "FAILED_AT_PACKING"
    try:
        if after_pack is not None and target.decoder is not None:
            verdict = after_pack(model_dir)
            if verdict is not None:
                return verdict
        if step.get("parity"):
            if remaining() < PART_RESERVE_SECONDS["parity"]:
                return "SKIPPED_BUDGET"
            parity_json = out / f"{name}.parity.json"
            child = c3._child(
                [*me, str(Path(__file__).resolve()), "parity-probe", "--model", str(model_dir),
                 "--requests", plan["requests"]["seed0"], "--out", str(parity_json)],
                out / f"{name}.parity.log",
                PARITY_PROBE_TIMEOUT_SECONDS,
            )  # fmt: skip
            body = json.loads(parity_json.read_text(encoding="utf-8")) if parity_json.exists() else {}
            record["parity_probe"] = {
                **{key: child[key] for key in ("returncode", "seconds")},
                **{key: body.get(key) for key in ("prompts", "load_seconds", "has_non_finite_logprob")},
            }
            publish()
            if child["returncode"] != 0 or body.get("has_non_finite_logprob") is not False:
                return "PARITY_PROBE_FAILED"
        if step["probe"]:
            if remaining() < PART_RESERVE_SECONDS["probe"]:
                return "SKIPPED_BUDGET"
            probe_json = out / f"{name}.json"
            child = c3._child(
                [*me, str(c3.SCRIPTS / "combined_deploy_21c3.py"), "serve-probe", "--model", str(model_dir),
                 "--prompts", str(prompts_file), "--out", str(probe_json)],
                out / f"{name}.log",
                c3.SERVE_PROBE_TIMEOUT_SECONDS,
            )  # fmt: skip
            body = json.loads(probe_json.read_text(encoding="utf-8")) if probe_json.exists() else None
            refs = {}
            for key, path in step["parity_refs"]:
                try:
                    refs[key] = c3._load_parity_ref(Path(path))
                except (OSError, ValueError) as error:
                    record.setdefault("parity_ref_errors", {})[key] = f"{type(error).__name__}: {error}"
            served = {**child, "served": body, **c3._compare_against_refs(body, refs)}
            record["serve_probe"] = c3._compact_served_entry(served, name)
            record["gate"] = evaluate_dispatch(served, name)
            publish()
            if not record["gate"]["passed"]:
                return "GATE_FAILED"
        for label in step["evals"]:
            if remaining() < PART_RESERVE_SECONDS["eval"]:
                return "SKIPPED_BUDGET"
            record.setdefault("eval", {})[label] = c3.run_vllm_eval(
                model_dir, Path(plan["requests"][label]), plan["sanity"], out, f"{name}_{label}",
                concurrency=int(plan["concurrency"]),
            )  # fmt: skip
            publish()
            if not record["eval"][label].get("passed"):
                return "EVAL_FAILED"
        if step["bench"]:
            if remaining() < PART_RESERVE_SECONDS["bench"]:
                return "SKIPPED_BUDGET"
            bench = run_serving_bench(
                model_dir, Path(plan["serving"][step["bench"]]), plan["sanity"], out, f"{name}_{step['bench']}",
                concurrencies=step["bench_concurrency"],
                deadline=time.monotonic() + remaining() - PART_RESERVE_SECONDS["pack"],
            )  # fmt: skip
            record.setdefault("serving", {})[step["bench"]] = bench
            if not bench["complete"]:
                return "BENCH_INCOMPLETE"
        return "COMPLETED"
    finally:
        if target.decoder is not None:
            if before_cleanup is not None:
                before_cleanup(model_dir)
            shutil.rmtree(model_dir, ignore_errors=True)


def run_job(args: argparse.Namespace) -> int:
    """Run the steps of ``plan.json`` in order, publishing ``report.json`` after every part."""
    started = time.monotonic()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    work, out, publish_dir = Path(WORK_DIR), Path(args.out_dir), Path(args.publish_dir)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "job": plan["job"], "started_utc": _utc(), "budget_seconds": plan["budget_seconds"],
        "steps": [], "tmp_cleaned": False,
    }  # fmt: skip

    def remaining() -> float:
        return float(plan["budget_seconds"]) - (time.monotonic() - started)

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)

    try:
        prompts_file = c3._prepare_prompts_bundle(Path(plan["requests"]["seed0"]), out)
        sources: dict[str, Path] = {}
        for step in plan["steps"]:
            record: dict[str, Any] = {"target": step["target"], "step": step}
            report["steps"].append(record)
            record["verdict"] = _run_step(
                step, plan, record, work=work, out=out, sources=sources, prompts_file=prompts_file,
                remaining=remaining, publish=publish,
            )  # fmt: skip
            publish()
        return 0 if all(record["verdict"] == "COMPLETED" for record in report["steps"]) else 1
    except Exception as error:  # noqa: BLE001 - the report must say why the job stopped
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()[-2000:]
        return 1
    finally:
        shutil.rmtree(work, ignore_errors=True)
        report["tmp_cleaned"] = not work.exists()
        report["ended_utc"] = _utc()
        publish()


# ---------------------------------------------------------------------------
# Workstation: plan, guards and submission
# ---------------------------------------------------------------------------


def require_staging_headroom(bucket_bytes: int, staged_bytes: int = 0, guard: int = STAGING_GUARD_BYTES) -> int:
    """The bucket's size after staging ``staged_bytes``. Raises ``SystemExit`` when it would reach ``guard``."""
    peak = bucket_bytes + staged_bytes
    if peak >= guard:
        raise SystemExit(
            f"the bucket would hold {peak / 1e9:.3f} GB ({bucket_bytes / 1e9:.3f} GB now, {staged_bytes / 1e9:.3f} GB "
            f"staged), at or over the {guard / 1e9:.1f} GB guard: free space or stage less before going on"
        )
    return peak


def job_steps(job: str, targets: Sequence[str] = ()) -> tuple[Step, ...]:
    """The steps of ``job``; ``targets`` name what the ``seeds`` job evaluates, its steps once per target, in order."""
    steps = JOBS[job].steps
    if job in SWEEP_JOBS:
        if len(targets) != 1 or targets[0] not in SWEEP_TARGETS:
            raise ValueError(f"{job} runs one sweep checkpoint: give --target once, one of {sorted(SWEEP_TARGETS)}")
        packed = f"{STAGING_PREFIX}/{targets[0]}_packed"
        return tuple(dataclasses.replace(step, target=targets[0], packed=packed) for step in steps)
    if not targets:
        return steps
    if job != "seeds":
        raise ValueError("--target names what the seeds job evaluates only")
    if len(set(targets)) != len(targets):
        raise ValueError(f"a target is named twice: {list(targets)}")
    return tuple(dataclasses.replace(step, target=target) for target in targets for step in steps)


def remote_job_dir(job: str, steps: Sequence[Step], run_tag: Optional[str] = None) -> str:
    """The bucket folder of a job's inputs and outputs under ``REMOTE_ROOT``.

    Raises ``ValueError`` when ``steps`` are not the job's own and no ``run_tag`` keeps them out of its folder.
    """
    if run_tag is None:
        if tuple(steps) != JOBS[job].steps:
            raise ValueError(f"{job} on other targets needs --run-tag: {REMOTE_ROOT}/{job} holds its own run")
        return job
    if not run_tag.isidentifier():
        raise ValueError(f"--run-tag {run_tag!r} is not a plain name")
    return f"{job}_{run_tag}"


def timeout_cap_minutes(job: str, steps: Sequence[Step]) -> int:
    """The job's cap, scaled when ``steps`` repeat its own once per target."""
    return JOBS[job].timeout_minutes * max(1, len(steps) // len(JOBS[job].steps))


def cost_ceiling(minutes: float) -> float:
    return minutes * vllm_jobs.DOLLARS_PER_HOUR[c3.FLAVOR] / 60.0


def job_shell_command(job: str) -> str:
    """The job's command; ``job`` is its bucket folder (``remote_job_dir``)."""
    source = f"{jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}/_inputs/{job}"
    return (
        f"mkdir -p {jobs.REMOTE_REPO} {WORK_DIR}_io && "
        f"tar -xzf {source}/{jobs.CODE_ARCHIVE_NAME} -C {jobs.REMOTE_REPO} && "
        f"cp {source}/*.json {source}/*.jsonl {WORK_DIR}_io/ && "
        f"python3 -u {jobs.REMOTE_REPO}/scripts/edgethink/deploy_bench_22f.py run-job "
        f"--plan {WORK_DIR}_io/plan.json --out-dir {WORK_DIR}_out "
        f"--publish-dir {jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}/{job}"
    )


def build_hf_job_command(
    *, bucket: str, job: str, timeout: str, submit: bool = False, steps: Optional[Sequence[Step]] = None,
    run_tag: Optional[str] = None,
) -> list[str]:  # fmt: skip
    """``hf jobs run`` for ``job``. Raises ``ValueError`` when ``timeout`` is over the job's cap."""
    spec = JOBS[job]
    steps = spec.steps if steps is None else steps
    cap = timeout_cap_minutes(job, steps)
    if jobs.parse_duration(timeout) > cap * 60:
        raise ValueError(f"--timeout {timeout} is over the {cap}m cap of {spec.name}")
    return [
        "hf", "jobs", "run", "--detach" if submit else "--dry-run",
        "--name", spec.name,
        "--flavor", c3.FLAVOR,
        "--timeout", timeout,
        "--secrets", "HF_TOKEN",
        "-e", "HF_HOME=/tmp/hf",
        "-e", "VLLM_ALLOW_INSECURE_SERIALIZATION=1",
        "-v", f"{jobs.bucket_uri(bucket)}:{jobs.OUTPUT_MOUNT}",
        jobs.VLLM_IMAGE,
        "--",
        "bash", "-lc", job_shell_command(remote_job_dir(job, steps, run_tag)),
    ]  # fmt: skip


def job_table(bucket: str) -> list[dict[str, Any]]:
    """Every #22F job in launch order with its command, cap, expected cost and the staging it waits for; the
    sweep jobs, one run per ``--target`` under their own budget, are not among them."""
    return [
        {
            "job": key,
            "name": spec.name,
            "optional": spec.optional,
            "timeout_minutes": spec.timeout_minutes,
            "cost_ceiling": round(cost_ceiling(spec.timeout_minutes), 2),
            "expected_minutes": spec.expected_minutes,
            "expected_cost": round(cost_ceiling(spec.expected_minutes), 2),
            "staged_inputs": list(spec.staged),
            "steps": [dataclasses.asdict(step) for step in spec.steps],
            "launch": f"python scripts/edgethink/deploy_bench_22f.py submit --job {key} --bucket {bucket} --submit",
        }
        for key, spec in JOBS.items()
        if key not in SWEEP_JOBS and key not in PROMPT_23_JOBS and key not in GOOGLE_QAT_JOBS
    ]


def build_plan(
    job: str,
    steps: Sequence[Step],
    sanity: Sequence[Mapping[str, Any]],
    timeout: str,
    packed_sha256: Optional[str] = None,
    decoder_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """``plan.json`` of one job: every path as the job's container sees it.

    Raises ``ValueError`` when a step serves a packed checkpoint and ``packed_sha256`` is not its file's SHA-256,
    and when it serves a sweep checkpoint and ``decoder_sha256`` is not a decoder digest.
    """
    mount, io_dir = jobs.OUTPUT_MOUNT, f"{WORK_DIR}_io"
    if any(step.packed for step in steps) and not re.fullmatch(r"[0-9a-f]{64}", packed_sha256 or ""):
        raise ValueError(f"{job} serves a packed checkpoint: give --packed-sha256, its model.safetensors SHA-256")
    sweep = any(step.target in SWEEP_TARGETS for step in steps)
    if sweep != bool(decoder_sha256) or (sweep and not re.fullmatch(r"[0-9a-f]{64}", decoder_sha256 or "")):
        raise ValueError(
            f"{job}: --decoder-sha256 is the deployed decoder digest of a sweep checkpoint's arm record, "
            "given for a sweep target and for no other"
        )
    labels = sorted({label for step in steps for label in step.evals} | {"seed0"})
    resolved = []
    for step in steps:
        refs = [
            (key, f"{WORK_DIR}_out/{path.removeprefix('out:')}" if path.startswith("out:") else f"{mount}/{path}")
            for key, path in step.parity_refs
        ]
        packed = f"{mount}/{step.packed}" if step.packed else None
        resolved.append({**dataclasses.asdict(step), "parity_refs": refs, "packed": packed})
    return {
        "job": job,
        "budget_seconds": jobs.parse_duration(timeout),
        "concurrency": EVAL_CONCURRENCY,
        "sanity": list(sanity),
        "requests": {label: f"{io_dir}/requests_{label}.jsonl" for label in labels},
        "serving": {
            "plain": f"{io_dir}/serving_requests.jsonl",
            "concise": f"{io_dir}/serving_requests_concise.jsonl",
        },
        "moments": f"{mount}/{ARM_B_MOMENTS_BUCKET}",
        "packed_sha256": packed_sha256,
        "decoder_sha256": decoder_sha256,
        "sources": {
            "arm_b_export": {"path": f"{mount}/{c3.ARM_B_SNAPPED_BUCKET}"},
            "arm_b_master": {"path": f"{mount}/{ARM_B_MASTER_BUCKET}"},
            "stock": {"repo_id": jobs.MODEL_ID, "revision": jobs.MODEL_REVISION},
            "quasar": {"repo_id": QUASAR_ID, "revision": QUASAR_REVISION},
            "google_qat": {"repo_id": GOOGLE_QAT_ID, "revision": GOOGLE_QAT_REVISION},
        },
        "steps": resolved,
    }


def frozen_inputs(labels: Iterable[str], log_dir: Path = LOG_DIR) -> dict[str, Path]:
    """Upload name to local file of a job's request files, each checked against the frozen manifests.

    Raises ``SystemExit`` when a manifest is missing or a file's SHA-256 is not the frozen one.
    """
    try:
        requests = json.loads((log_dir / REQUESTS_MANIFEST).read_text(encoding="utf-8"))
        serving = json.loads((log_dir / SERVING_MANIFEST).read_text(encoding="utf-8"))
    except OSError as error:
        raise SystemExit(f"run `freeze` first: {error}") from error
    pinned = {f"requests_{label}.jsonl": requests["seeds"][label.removeprefix("seed")]
              for label in labels if label != "concise"}  # fmt: skip
    if "concise" in labels:
        pinned["requests_concise.jsonl"] = requests["concise_dev_math"]
    pinned["serving_requests.jsonl"] = serving["prompt_set"]["plain"]
    pinned["serving_requests_concise.jsonl"] = serving["prompt_set"]["concise"]
    files = {}
    for name, facts in pinned.items():
        path = Path(facts["path"]) if Path(facts["path"]).is_absolute() else REPO_ROOT / facts["path"]
        if c1.file_sha256(path) != facts["sha256"]:
            raise SystemExit(f"{path} is not the frozen file ({facts['sha256']})")
        files[name] = vllm_jobs.require_uploadable(path)
    return files


def submit(args: argparse.Namespace, run_cli: jobs.Runner = jobs.run_cli) -> int:
    """Check the guards, upload the job's inputs and submit it; without ``--submit`` only print the command."""
    spec = JOBS[args.job]
    steps = job_steps(args.job, args.target or ())
    remote = remote_job_dir(args.job, steps, args.run_tag)
    timeout = args.timeout or f"{timeout_cap_minutes(args.job, steps)}m"
    command = build_hf_job_command(
        bucket=args.bucket, job=args.job, timeout=timeout, submit=args.submit, steps=steps, run_tag=args.run_tag
    )
    ceiling = cost_ceiling(jobs.parse_duration(timeout) / 60)
    print(f"#22F {spec.name}: {c3.FLAVOR} <= {timeout} (${ceiling:.2f} at most)", flush=True)
    if not args.submit:
        print("# Dry run: nothing uploaded or submitted.")
        print(shlex.join(command))
        return 0
    if shutil.which("hf") is None:
        raise SystemExit("the `hf` CLI is not on PATH")
    dirty = jobs.tracked_changes()
    if dirty and not args.allow_dirty:
        raise SystemExit(f"{len(dirty)} tracked file(s) differ from HEAD: {dirty[:5]}")
    if dirty:
        print(f"--allow-dirty: the job runs HEAD's code; {len(dirty)} tracked file(s) differ: {dirty}", flush=True)
    listed = subprocess.run(["git", "ls-files", "--error-unmatch", *JOB_FILES], cwd=REPO_ROOT, capture_output=True)
    if listed.returncode != 0:
        raise SystemExit(f"commit every job file first: {JOB_FILES}")
    record = jobs.require_private_bucket(args.bucket, run_cli)
    # The record's size lags a deletion; --bucket-bytes gives the sum of a recursive listing in its place.
    require_staging_headroom(int(record.get("size") or 0) if args.bucket_bytes is None else args.bucket_bytes)

    labels = sorted({label for step in steps for label in step.evals} | {"seed0"})
    uploads = dict(frozen_inputs(labels))
    stage = args.stage_dir / f"22f_{remote}"
    stage.mkdir(parents=True, exist_ok=True)
    jobs.build_checkout_archive(stage / jobs.CODE_ARCHIVE_NAME)
    uploads[jobs.CODE_ARCHIVE_NAME] = stage / jobs.CODE_ARCHIVE_NAME
    sanity = json.loads(vllm_jobs.require_uploadable(SANITY_REQUESTS).read_text(encoding="utf-8"))
    plan_file = stage / "plan.json"
    plan = build_plan(remote, steps, sanity, timeout, args.packed_sha256, args.decoder_sha256)
    plan_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
    uploads["plan.json"] = plan_file
    for name, local in uploads.items():
        destination = jobs.bucket_uri(args.bucket, f"{REMOTE_ROOT}/_inputs/{remote}/{name}")
        result = run_cli(["hf", "buckets", "cp", str(local), destination])
        if result.returncode != 0:
            raise SystemExit(f"upload to {destination} failed: {result.stderr.strip()[:300]}")
        print(f"uploaded {destination}", flush=True)
    job_id = jobs.submit_job(command, run_cli)
    print(f"job {job_id} submitted ({spec.name}); cancel: hf jobs cancel {job_id}", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    freezing = commands.add_parser("freeze", help="write the frozen request and serving manifests")
    freezing.add_argument("--out-dir", type=Path, default=LOG_DIR)

    planning = commands.add_parser("plan", help="print every job in launch order")
    planning.add_argument("--bucket", required=True)

    checking = commands.add_parser("stage-check", help="refuse a staging copy that would reach the guard")
    checking.add_argument("--bucket", required=True)
    checking.add_argument("--bytes", type=int, required=True)

    submitting = commands.add_parser("submit", help="upload a job's inputs and submit it")
    submitting.add_argument("--job", required=True, choices=sorted(JOBS))
    submitting.add_argument("--bucket", required=True)
    submitting.add_argument("--target", choices=sorted(TARGETS), action="append", help="seeds job: repeat per target")
    submitting.add_argument("--run-tag", default=None, help="suffix of the bucket folder of a run on other targets")
    submitting.add_argument("--allow-dirty", action="store_true", help="submit HEAD's code from a changed tree")
    submitting.add_argument("--timeout", default=None)
    submitting.add_argument(
        "--packed-sha256", default=None, help="model.safetensors SHA-256 of a staged packed target"
    )
    submitting.add_argument("--decoder-sha256", default=None, help="deployed decoder digest of a sweep target")
    submitting.add_argument("--bucket-bytes", type=int, default=None, help="the bucket's size, from a listing")
    submitting.add_argument("--submit", action="store_true")
    submitting.add_argument("--stage-dir", type=Path, default=jobs.DEFAULT_STAGE)

    running = commands.add_parser("run-job", help="inside the job: run plan.json")
    running.add_argument("--plan", type=Path, required=True)
    running.add_argument("--out-dir", type=Path, required=True)
    running.add_argument("--publish-dir", type=Path, required=True)

    packing = commands.add_parser("pack", help="inside the job: pack one target")
    packing.add_argument("--config", required=True, choices=sorted(n for n, t in TARGETS.items() if t.decoder))
    packing.add_argument("--source", type=Path, required=True)
    packing.add_argument("--moments", type=Path, default=None)
    packing.add_argument("--affine-params", type=Path, default=None)
    packing.add_argument("--affine-params-sha256", default=None, help="override Stage-2 affine params SHA-256 for fresh retraining")
    packing.add_argument("--step0-sha256", default=None, help="override Stage-2 step-0 snapped decoder SHA-256 for fresh retraining")
    packing.add_argument("--out-dir", type=Path, required=True)
    packing.add_argument("--out", type=Path, required=True)

    verifying = commands.add_parser("verify-packed", help="rebuild a packed target's decoder and check its digest")
    verifying.add_argument("--config", required=True, choices=sorted(n for n, t in TARGETS.items() if t.decoder))
    verifying.add_argument("--model", type=Path, required=True)
    verifying.add_argument("--affine-params", type=Path, default=None)
    verifying.add_argument("--affine-params-sha256", default=None, help="override Stage-2 affine params SHA-256 for fresh retraining")
    verifying.add_argument("--step0-sha256", default=None, help="override Stage-2 step-0 snapped decoder SHA-256 for fresh retraining")
    verifying.add_argument("--expected-decoder-sha256", default=None)
    verifying.add_argument("--anchor", type=Path, default=None, help="the anchor's packed directory")
    verifying.add_argument("--out", type=Path, required=True)

    referring = commands.add_parser("verify-reference", help="require a packed target to be its source's grid")
    referring.add_argument("--config", required=True, choices=sorted(n for n, t in TARGETS.items() if t.decoder))
    referring.add_argument("--model", type=Path, required=True)
    referring.add_argument("--source", type=Path, required=True)
    referring.add_argument("--moments", type=Path, default=None)
    referring.add_argument("--trained-snap-sha256", default=None, help="digest of the trained model's W4 snap")
    referring.add_argument("--affine-params-out", type=Path, default=None)
    referring.add_argument("--out", type=Path, required=True)

    sweeping = commands.add_parser("pack-sweep", help="pack one fixed-affine SFT checkpoint on the anchor's grid")
    sweeping.add_argument("--config", required=True, choices=sorted(SWEEP_TARGETS))
    sweeping.add_argument("--checkpoint", type=Path, required=True)
    sweeping.add_argument("--anchor", type=Path, required=True)
    sweeping.add_argument("--stock", type=Path, required=True)
    sweeping.add_argument("--expected-decoder-sha256", required=True)
    sweeping.add_argument("--out-dir", type=Path, required=True)
    sweeping.add_argument("--out", type=Path, required=True)

    probing = commands.add_parser("parity-probe", help="inside the job: deterministic parity record of one target")
    probing.add_argument("--model", type=Path, required=True)
    probing.add_argument("--requests", type=Path, required=True)
    probing.add_argument("--out", type=Path, required=True)

    comparing = commands.add_parser("parity-compare", help="contrast two parity-probe records")
    comparing.add_argument("--reference", type=Path, required=True)
    comparing.add_argument("--candidate", type=Path, required=True)
    comparing.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "parity-probe":
        return parity_probe(args)
    if args.command == "parity-compare":
        return parity_compare(args)
    if args.command == "freeze":
        for name, path in freeze(args.out_dir).items():
            print(f"{name}: {path}")
        return 0
    if args.command == "plan":
        print(json.dumps(job_table(args.bucket), indent=2))
        return 0
    if args.command == "stage-check":
        size = int(jobs.require_private_bucket(args.bucket).get("size") or 0)
        peak = require_staging_headroom(size, args.bytes)
        print(f"{size / 1e9:.3f} GB now, {peak / 1e9:.3f} GB after staging: under the guard")
        return 0
    if args.command == "submit":
        return submit(args)
    if args.command == "run-job":
        return run_job(args)
    if args.command == "verify-packed":
        return verify_packed(args)
    if args.command == "verify-reference":
        return verify_reference(args)
    if args.command == "pack-sweep":
        return pack_sweep_checkpoint(args)
    return pack_target(args)


if __name__ == "__main__":
    sys.exit(main())
