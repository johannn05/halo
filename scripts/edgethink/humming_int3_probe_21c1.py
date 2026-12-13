"""Prompt #21C1: Arm B-350 Marlin deployment sanity check + Native Humming dense INT3 packing (HF GPU).

    python scripts/edgethink/humming_int3_probe_21c1.py submit-job1 --bucket johannn05/edgethink-runs
    python scripts/edgethink/humming_int3_probe_21c1.py submit-job1 --bucket johannn05/edgethink-runs --submit
    python scripts/edgethink/humming_int3_probe_21c1.py score-pilot30 \
        --bf16 logs/21c1/job1/stock_bf16_pilot30.jsonl \
        --marlin logs/21c1/job1/arm_b_marlin_pilot30.jsonl \
        --report logs/21c1/job1/arm_b_marlin_report.json \
        --suites-dir artifacts/retention_suites \
        --out logs/21c1/arm_b_marlin_scored.json

Runs strictly inside unmodified ``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` (zero pip installs,
zero vLLM patches, zero custom kernels). Preserves working Marlin deployment untouched.
Bucket safety: holds AT MOST ONE 15.9 GB master checkpoint in ``tmp_21c1/`` at a time.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import fixed_clip_health  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import hf_jobs_vllm as vllm_jobs  # noqa: E402
import packed_probe  # noqa: E402
import w3_rep_screen as rep  # noqa: E402
from quantization import fixed_clip, mixed_precision  # noqa: E402
from quantization.fixed_clip import bf16_bytes_sha256  # noqa: E402
from quantization.mixed_precision import load_channel_weights, named_digest_sha256  # noqa: E402
from quantization.ste import SCALE_CLAMP_MIN, snap_weight  # noqa: E402
from quantization.w3_representations import (  # noqa: E402
    AFFINE_8,
    SIGNED_8,
    SYMMETRIC_7,
    GridSnap,
    dequantize_grid,
    verify_on_grid,
)

MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"
B1_QUANTIZER_REL = "configs/edgethink/exploratory/pilot_b1_w4_attn_down_act.json"
CLIP_FACTORS_BUCKET = "calibration/act_full/stock_w4_attn_down_act.clip_factors.safetensors"
ARM_B_MASTER_BUCKET = "tmp_21c1/arm_b_step350_master"
ARM_B_SNAPPED_BUCKET = "checkpoints/sft_21a_b1_shortest_natural_step350"
B1_MASTER_BUCKET = "tmp_21c1/b1_step600_master"
B1_MOMENTS_BUCKET = "rep_screen_20b/stage1/activation_moments_b1_600.safetensors"

EXPECTED_ARM_B_MASTER_SHA256 = "6d288887332e091989a1aa6f605fe165f6b06ec6963c7b485051ad49d752eea5"
EXPECTED_ARM_B_SNAPPED_FILE_SHA256 = "17636f67a7c00d7e7735bbe6d11bb24f65fd597602e453769334b757a78cd048"
EXPECTED_ARM_B_DECODER_SHA256 = "8a09f230b99ad5e03cd7c49103b630278844b3c78916c64698c0bbe7f98dbbdd"
EXPECTED_CLIP_FACTORS_SHA256 = "07efb08dd06862b2588c3b34248f06f68b82ac12f251261ffa95e489c10e12e5"
EXPECTED_B1_MASTER_SHA256 = "533a361a3fdf6da10b0c68c474177a74a096cd23716a6839657c83d2da9e914d"
EXPECTED_B1_MOMENTS_SHA256 = "1cf0ee86c2cb5527bd2e55fdbe38e60793c97c43b14adb521df14912e723f19a"
EXPECTED_5D_SIGNED8_PREFIX = "b6bfa107"
EXPECTED_5D_SIGNED8_SUFFIX = "d58f"
EXPECTED_5C_NOSMOOTH_PREFIX = "94f76a88"
EXPECTED_5C_NOSMOOTH_SUFFIX = "096b"
EXPECTED_B1_SNAPPED_DECODER_SHA256 = "33ed86c4f08f85c9de1c6db06a94ca064e2a798bc849fb37476048e99c9bd96f"
B1_SNAPPED_BUCKET = "checkpoints/pilot_b1_w4_attn_down_act_step600"
TEST4_MIN_REMAINING_SECONDS = 600  # launch optional Test 4 only if >= 10 min remain in Job 2
PREGATE_TIMEOUT_SECONDS = 180

REMOTE_ROOT = "deploy_21c1"
WORK_DIR = "/tmp/21c1"
FLAVOR = "rtx-pro-6000"
JOB1_NAME = "edgethink-21c1-marlin-inspect"
JOB1_MAX_TIMEOUT_MIN = 25
JOB2_NAME = "edgethink-21c1-humming-int3"
JOB2_MAX_TIMEOUT_MIN = 35
PILOT30_COUNT = 30
PILOT30_SEED = 20261205
PILOT30_CONCURRENCY = 32
MAX_BUCKET_BYTES_BEFORE_STAGING = 67 * 1024**3  # enforce <= 66.5 GB peak rule
SERVE_TIMEOUT_SECONDS = 540
PACK_TIMEOUT_SECONDS = 480
INSPECT_TIMEOUT_SECONDS = 120
MODEL_TURN_HEADER = "<|turn>model\n"

# Includes HummingLinearKernel (unlike packed_probe.LOG_PATTERNS which omitted Humming).
LOG_PATTERNS = {
    "kernel": re.compile(
        r"[A-Za-z0-9_]*(?:Humming|Marlin|Machete|Exllama|Conch|Allspark|Cutlass|Bitblas)[A-Za-z0-9_]*Kernel"
    ),
    "weights_gib": re.compile(r"Model loading took ([\d.]+) GiB"),
    "kv_cache_gib": re.compile(r"Available KV cache memory: ([\d.]+) GiB"),
    "kv_cache_tokens": re.compile(r"GPU KV cache size: ([\d,]+) tokens"),
}

JOB_FILES = (
    "scripts/edgethink/humming_int3_probe_21c1.py",
    "scripts/edgethink/packed_probe.py",
    "scripts/edgethink/fixed_clip_health.py",
    "scripts/edgethink/w3_rep_screen.py",
    "scripts/edgethink/three_way_scorer.py",
    "scripts/edgethink/teacher_kl_probe.py",
    "scripts/edgethink/activation_moments.py",
    "scripts/edgethink/export_w3_ptq.py",
    "scripts/edgethink/hf_jobs_snap_sweep.py",
    "scripts/edgethink/modal_train_eval.py",
    "scripts/edgethink/hf_jobs_vllm.py",
    "scripts/edgethink/hf_jobs_probe_sync.py",
    "configs/edgethink/exploratory/pilot_b1_w4_attn_down_act.json",
    "manifests/gemma4_module_manifest.json",
    "quantization/w3_representations.py",
)


# ---------------------------------------------------------------------------
# Pure CPU helpers (log parsing, SHA checks, stratified 30-item pilot selection)
# ---------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str, label: str) -> str:
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch at {path}: got {actual}, expected {expected}")
    return actual


def log_facts(text: str) -> dict[str, Any]:
    """Parse vLLM log for selected kernels (incl. HummingLinearKernel), model weights GiB, KV cache, and errors."""
    kernels = sorted(set(LOG_PATTERNS["kernel"].findall(text)))
    facts: dict[str, Any] = {"kernels_named": kernels}
    for key in ("weights_gib", "kv_cache_gib"):
        found = LOG_PATTERNS[key].findall(text)
        facts[key] = float(found[-1]) if found else None
    tokens = LOG_PATTERNS["kv_cache_tokens"].findall(text)
    facts["kv_cache_tokens"] = int(tokens[-1].replace(",", "")) if tokens else None
    errors = [line for line in text.splitlines() if re.search(r"(Error|Exception|Unsupported|not supported|AssertionError)", line)]
    facts["error_lines"] = errors[-10:]
    return facts


def select_pilot30_math_requests(
    requests: Sequence[Mapping[str, Any]],
    *,
    count: int = PILOT30_COUNT,
    seed: int = PILOT30_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically select 30 ``dev_math`` items stratified evenly across 3 prompt-token tertiles (10/10/10).

    Uses ONLY prompt length and item ID (never any model's scores), preserving original frozen order in output.
    """
    math_rows = [
        (idx, dict(row))
        for idx, row in enumerate(requests)
        if str(row["id"]).startswith("dev_math::")
    ]
    if len(math_rows) < count or count % 3 != 0:
        raise ValueError(f"need at least {count} dev_math rows (divisible by 3), found {len(math_rows)}")
    ordered = sorted(math_rows, key=lambda pair: (int(pair[1].get("prompt_tokens") or 0), str(pair[1]["id"])))
    n = len(ordered)
    per_stratum = count // 3
    bounds = [(0, n // 3), (n // 3, (2 * n) // 3), ((2 * n) // 3, n)]
    rng = random.Random(seed)
    chosen_pairs: list[tuple[int, dict[str, Any]]] = []
    strata_meta: list[dict[str, Any]] = []
    for s_idx, (lo, hi) in enumerate(bounds):
        bucket = ordered[lo:hi]
        picked = rng.sample(bucket, per_stratum)
        chosen_pairs.extend(picked)
        toks = [int(p[1].get("prompt_tokens") or 0) for p in bucket]
        strata_meta.append(
            {
                "tertile": s_idx,
                "pool_size": len(bucket),
                "picked": per_stratum,
                "prompt_tokens_min": min(toks),
                "prompt_tokens_max": max(toks),
            }
        )
    chosen_pairs.sort(key=lambda pair: pair[0])
    chosen = [row for _, row in chosen_pairs]
    meta = {
        "count": len(chosen),
        "seed": seed,
        "stratification": "3 equal prompt_tokens tertiles (10/10/10), deterministic seed, no model scores read",
        "strata": strata_meta,
        "ids": [str(r["id"]) for r in chosen],
    }
    return chosen, meta


# ---------------------------------------------------------------------------
# Dense 3-bit bitstream packer/unpacker for unmodified HummingLinearKernel
# ---------------------------------------------------------------------------


def encode_signed_int3(codes: torch.Tensor) -> torch.Tensor:
    """Shift signed 3-bit codes in ``[-4, 3]`` (covering both sym7 ``{-3..3}`` and signed8 ``{-4..3}``) to offset-binary ``{0..7}``."""
    if codes.numel() and (int(codes.min()) < -4 or int(codes.max()) > 3):
        raise ValueError(f"signed int3 codes must lie in [-4, 3], got [{int(codes.min())}, {int(codes.max())}]")
    return (codes.to(torch.int16) + 4).to(torch.uint8)


def decode_signed_int3(unsigned: torch.Tensor) -> torch.Tensor:
    """Decode offset-binary ``{0..7}`` back to signed int8 codes in ``[-4, 3]``."""
    if unsigned.numel() and (int(unsigned.min()) < 0 or int(unsigned.max()) > 7):
        raise ValueError(f"unsigned int3 codes must lie in [0, 7], got [{int(unsigned.min())}, {int(unsigned.max())}]")
    return (unsigned.to(torch.int16) - 4).to(torch.int8)


def pack_dense_int3(unsigned_codes: torch.Tensor, packed_dim: int = 1) -> torch.Tensor:
    """Pack a 2D tensor of unsigned 3-bit codes ``{0..7}`` into a dense contiguous 3-bit ``int32`` bitstream.

    Matches unmodified vLLM 0.32 ``CompressedTensorsWNA16`` (``ceil(dim * 3 / 32)`` words) and
    ``humming.ops.pack_weight(..., 3)``: every 32 consecutive 3-bit codes (96 bits) pack LSB-first into
    3 consecutive ``int32`` words, with element 10 straddling words 0/1 and element 21 straddling words 1/2.
    """
    if unsigned_codes.ndim != 2:
        raise ValueError(f"expected 2D tensor, got shape {tuple(unsigned_codes.shape)}")
    if packed_dim not in (0, 1):
        raise ValueError(f"packed_dim must be 0 or 1, got {packed_dim}")
    if unsigned_codes.numel() and (int(unsigned_codes.min()) < 0 or int(unsigned_codes.max()) > 7):
        raise ValueError(
            f"unsigned 3-bit codes must lie in [0, 7], got [{int(unsigned_codes.min())}, {int(unsigned_codes.max())}]"
        )
    x = unsigned_codes.transpose(0, 1).contiguous() if packed_dim == 0 else unsigned_codes.contiguous()
    rows, cols = x.shape
    if cols % 32 != 0:
        raise ValueError(f"packed dimension {cols} must be divisible by 32 for dense 3-bit packing")

    # Shape: [rows, cols // 32, 32]
    v = x.to(torch.int64).view(rows, cols // 32, 32)
    # Word 0: elements 0..9 (bits 0..29) + low 2 bits of element 10 (bits 30..31)
    w0 = torch.zeros((rows, cols // 32), dtype=torch.int64, device=x.device)
    for j in range(10):
        w0 = w0 | (v[:, :, j] << (3 * j))
    w0 = w0 | ((v[:, :, 10] & 0x3) << 30)

    # Word 1: high 1 bit of element 10 (bit 0) + elements 11..20 (bits 1..30) + low 1 bit of element 21 (bit 31)
    w1 = (v[:, :, 10] >> 2) & 0x1
    for j in range(11, 21):
        w1 = w1 | (v[:, :, j] << (3 * j - 32))
    w1 = w1 | ((v[:, :, 21] & 0x1) << 31)

    # Word 2: high 2 bits of element 21 (bits 0..1) + elements 22..31 (bits 2..31)
    w2 = (v[:, :, 21] >> 1) & 0x3
    for j in range(22, 32):
        w2 = w2 | (v[:, :, j] << (3 * j - 64))

    words_u32 = torch.stack((w0, w1, w2), dim=-1).view(rows, (cols * 3) // 32)
    packed = torch.where(words_u32 >= (1 << 31), words_u32 - (1 << 32), words_u32).to(torch.int32)
    return packed.transpose(0, 1).contiguous() if packed_dim == 0 else packed.contiguous()


def unpack_dense_int3(packed: torch.Tensor, packed_dim: int = 1) -> torch.Tensor:
    """Inverse of :func:`pack_dense_int3`: unpacks dense 3-bit ``int32`` words back to ``uint8`` codes in ``{0..7}``."""
    if packed.ndim != 2:
        raise ValueError(f"expected 2D packed tensor, got shape {tuple(packed.shape)}")
    if packed.dtype != torch.int32:
        raise ValueError(f"expected torch.int32 packed tensor, got {packed.dtype}")
    if packed_dim not in (0, 1):
        raise ValueError(f"packed_dim must be 0 or 1, got {packed_dim}")
    p = packed.transpose(0, 1).contiguous() if packed_dim == 0 else packed.contiguous()
    rows, pcols = p.shape
    if pcols % 3 != 0:
        raise ValueError(f"packed word dimension {pcols} must be divisible by 3")

    u = p.to(torch.int64) & 0xFFFFFFFF
    blocks = u.view(rows, pcols // 3, 3)
    w0, w1, w2 = blocks[:, :, 0], blocks[:, :, 1], blocks[:, :, 2]

    out = torch.empty((rows, pcols // 3, 32), dtype=torch.uint8, device=packed.device)
    for j in range(10):
        out[:, :, j] = ((w0 >> (3 * j)) & 0x7).to(torch.uint8)
    out[:, :, 10] = (((w0 >> 30) & 0x3) | ((w1 & 0x1) << 2)).to(torch.uint8)
    for j in range(11, 21):
        out[:, :, j] = ((w1 >> (3 * j - 32)) & 0x7).to(torch.uint8)
    out[:, :, 21] = (((w1 >> 31) & 0x1) | ((w2 & 0x3) << 1)).to(torch.uint8)
    for j in range(22, 32):
        out[:, :, j] = ((w2 >> (3 * j - 64)) & 0x7).to(torch.uint8)

    flat = out.view(rows, (pcols // 3) * 32)
    return flat.transpose(0, 1).contiguous() if packed_dim == 0 else flat.contiguous()


def quantization_config_uniform_w3(
    ignore: Sequence[str],
    *,
    group_size: int = 32,
    symmetric: bool = True,
) -> dict[str, Any]:
    """``quantization_config`` for uniform dense W3 (symmetric or asymmetric int3 ZP) on all 258 decoder linears."""
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": int(group_size),
                    "num_bits": 3,
                    "observer": "memoryless_minmax",
                    "observer_kwargs": {},
                    "scale_dtype": None,
                    "strategy": "group",
                    "symmetric": bool(symmetric),
                    "type": "int",
                    "zp_dtype": None,
                },
                "input_activations": None,
                "output_activations": None,
                "format": "pack-quantized",
            }
        },
        "ignore": list(ignore),
        "kv_cache_scheme": None,
        "global_compression_ratio": None,
    }


def _verify_dense_int3_dequant(
    packed: torch.Tensor,
    scales: torch.Tensor,
    expected_snapped: torch.Tensor,
    *,
    group_size: int,
    zero_point_packed: Optional[torch.Tensor] = None,
) -> tuple[bool, bool, float]:
    """Unpack dense 3-bit ``packed`` (and optional ``zero_point_packed``) and check BF16 dequant parity."""
    u3 = unpack_dense_int3(packed, packed_dim=1)
    if zero_point_packed is None:
        codes = decode_signed_int3(u3)
        deq = dequantize_grid(codes, scales, None, None, group_size)
    else:
        zp = unpack_dense_int3(zero_point_packed, packed_dim=0).to(torch.int8)
        deq = dequantize_grid(u3.to(torch.int8), scales, zp, "int3", group_size)
    exact = packed_probe._equal_bytes(deq, expected_snapped)
    max_diff = float((deq.float() - expected_snapped.float()).abs().max().item())
    return exact, (zero_point_packed is not None), max_diff


# ---------------------------------------------------------------------------
# Job 2 Pre-gate: Humming CUDA header inspect + pack_weight parity + single-layer GEMM parity
# ---------------------------------------------------------------------------


def pregate_humming(args: argparse.Namespace) -> int:
    """Mandatory GPU pre-gate before full-model packing:
    1) Dump humming C++/CUDA headers (incl. pack_weight.cuh) & vLLM utils/humming package.
    2) Verify pack_dense_int3 / unpack_dense_int3 match humming.ops.pack_weight / unpack_weight bit-for-bit.
    3) Load real B1-600 layer 0 gate_up_proj (MergedColumnParallelLinear) + down_proj (RowParallelLinear)
       into unmodified vLLM CompressedTensorsConfig + HummingLinearKernel for sym7, signed8, and affine8+ZP,
       and check matmul output parity against BF16 F.linear(x, snapped_weight).
    """
    import humming  # noqa: PLC0415
    import humming.ops as h_ops  # noqa: PLC0415
    import vllm  # noqa: PLC0415
    from vllm.config import VllmConfig, set_current_vllm_config  # noqa: PLC0415
    from vllm.distributed.parallel_state import (  # noqa: PLC0415
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, RowParallelLinear  # noqa: PLC0415
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: PLC0415
        CompressedTensorsConfig,
    )

    started = time.monotonic()
    # 1) Dump humming C++/CUDA headers & vllm utils/humming/*.py
    vllm_root = Path(vllm.__file__).resolve().parent
    humming_root = Path(humming.__file__).resolve().parent
    dump_sections: list[str] = [
        f"vllm=={vllm.__version__}  torch=={torch.__version__}  humming_root={humming_root}",
    ]
    for label, root, patterns in (
        ("vllm utils/humming", vllm_root / "model_executor" / "layers" / "quantization" / "utils" / "humming", ("*.py",)),
        ("vllm top utils/humming.py", vllm_root / "utils", ("humming*.py",)),
        ("humming CUDA/C++ headers", humming_root, ("*pack*.cuh", "*pack*.h", "*pack*.cu", "*weight*.cuh", "*weight*.cu")),
    ):
        dump_sections.append(f"\n================ {label} ({root}) ================")
        if root.exists():
            matched: list[Path] = []
            for pat in patterns:
                matched.extend(root.rglob(pat))
            for path in sorted(set(matched)):
                dump_sections.append(f"\n--- {path} ---")
                dump_sections.append(_read_full(path, max_lines=500))
        else:
            dump_sections.append("PATH NOT FOUND")
    Path(args.inspect_out).write_text("\n".join(dump_sections) + "\n", encoding="utf-8")

    # 2) Bit-exact pack_dense_int3 vs humming.ops.pack_weight / unpack_weight
    torch.manual_seed(0)
    bit_checks: list[dict[str, Any]] = []
    for label, shape, pdim in (
        ("edge_small_dim1", (32, 64), 1),
        ("gemma4_q_proj_dim1", (512, 2560), 1),
        ("gemma4_down_proj_dim1", (2560, 10240), 1),
        ("gemma4_gate_proj_dim1", (10240, 2560), 1),
        ("gemma4_zp_gate_dim0", (10240, 80), 0),
        ("gemma4_zp_down_dim0", (2560, 320), 0),
    ):
        u3 = torch.randint(0, 8, shape, dtype=torch.uint8)
        ours = pack_dense_int3(u3, packed_dim=pdim)
        if pdim == 1:
            ref = h_ops.pack_weight(u3.to(torch.int32).cuda(), 3).cpu()
            ref_unpacked = h_ops.unpack_weight(ours.cuda(), 3).cpu().to(torch.uint8)
        else:
            u3_t = u3.transpose(0, 1).contiguous()
            ref = h_ops.pack_weight(u3_t.to(torch.int32).cuda(), 3).transpose(0, 1).contiguous().cpu()
            ref_unpacked = (
                h_ops.unpack_weight(ours.transpose(0, 1).contiguous().cuda(), 3)
                .transpose(0, 1)
                .contiguous()
                .cpu()
                .to(torch.uint8)
            )
        pack_eq = bool(torch.equal(ours, ref))
        unpack_eq = bool(torch.equal(ref_unpacked, u3))
        ours_unpack_eq = bool(torch.equal(unpack_dense_int3(ours, packed_dim=pdim), u3))
        bit_checks.append(
            {
                "case": label,
                "shape": list(shape),
                "packed_dim": pdim,
                "packed_shape": list(ours.shape),
                "pack_bit_exact_vs_humming": pack_eq,
                "humming_unpack_matches_u3": unpack_eq,
                "ours_unpack_matches_u3": ours_unpack_eq,
            }
        )
    all_bit_exact = all(
        c["pack_bit_exact_vs_humming"] and c["humming_unpack_matches_u3"] and c["ours_unpack_matches_u3"]
        for c in bit_checks
    )

    # 3) Single real Gemma 4 layer-0 gate_up_proj + down_proj GEMM parity inside unmodified HummingLinearKernel
    master_dir = Path(args.master)
    moments_path = Path(args.moments)
    gate_path = "model.language_model.layers.0.mlp.gate_proj"
    up_path = "model.language_model.layers.0.mlp.up_proj"
    down_path = "model.language_model.layers.0.mlp.down_proj"
    ch_weights = load_channel_weights(moments_path, [gate_path, up_path, down_path])
    src = rep.TensorSource(master_dir)
    w_gate = src.get(f"{gate_path}.weight").cuda()
    w_up = src.get(f"{up_path}.weight").cuda()
    w_down = src.get(f"{down_path}.weight").cuda()

    torch.manual_seed(1234)
    x_gate_up = (torch.randn(8, w_gate.shape[1], dtype=torch.bfloat16, device="cuda") * 0.5).contiguous()
    x_down = (torch.randn(8, w_down.shape[1], dtype=torch.bfloat16, device="cuda") * 0.5).contiguous()

    def _snap_for_mode(w: torch.Tensor, path: str, mode: str) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        if mode == "sym7":
            s = snap_weight(w, 3, 32, SCALE_CLAMP_MIN, None, True)
            return encode_signed_int3(s.codes).cpu(), s.scales.to(torch.bfloat16).cpu(), None, s.snapped_weight
        if mode == "signed8":
            s = rep.snap_uniform(w, "signed8_iter", ch_weights[path].cuda())
            return encode_signed_int3(s.codes).cpu(), s.scales.to(torch.bfloat16).cpu(), None, s.snapped_weight
        if mode == "affine8_int3":
            s = rep.snap_uniform(w, "affine8_int3_iter", ch_weights[path].cuda())
            return s.codes.to(torch.uint8).cpu(), s.scales.to(torch.bfloat16).cpu(), s.offsets.to(torch.uint8).cpu(), s.snapped_weight
        raise ValueError(mode)

    mode_results: dict[str, Any] = {}
    if all_bit_exact:
        dist_file = Path(tempfile.mkdtemp(prefix="vllm_21c1_pregate_")) / "dist_init"
        vllm_cfg = VllmConfig()
        with set_current_vllm_config(vllm_cfg):
            init_distributed_environment(
                world_size=1, rank=0, distributed_init_method=f"file://{dist_file}", local_rank=0, backend="nccl"
            )
            initialize_model_parallel(tensor_model_parallel_size=1)
            try:
                for mode, symmetric in (("sym7", True), ("signed8", True), ("affine8_int3", False)):
                    entry: dict[str, Any] = {"symmetric": symmetric, "layers": {}, "passed": False}
                    try:
                        qcfg = CompressedTensorsConfig.from_config(
                            quantization_config_uniform_w3([], group_size=32, symmetric=symmetric)
                        )
                        # (a) MergedColumnParallelLinear gate_up_proj [20480, 2560]
                        u_g, sc_g, zp_g, snap_g = _snap_for_mode(w_gate, gate_path, mode)
                        u_u, sc_u, zp_u, snap_u = _snap_for_mode(w_up, up_path, mode)
                        gate_up = MergedColumnParallelLinear(
                            input_size=w_gate.shape[1],
                            output_sizes=[w_gate.shape[0], w_up.shape[0]],
                            bias=False,
                            params_dtype=torch.bfloat16,
                            quant_config=qcfg,
                            prefix="language_model.model.layers.0.mlp.gate_up_proj",
                        ).cuda()
                        gu_kernel = type(gate_up.scheme.kernel).__name__
                        for shard_id, (u3, sc, zp, orig_shape) in enumerate(
                            ((u_g, sc_g, zp_g, w_gate.shape), (u_u, sc_u, zp_u, w_up.shape))
                        ):
                            wp = pack_dense_int3(u3, packed_dim=1)
                            gate_up.weight_packed.weight_loader(gate_up.weight_packed, wp, shard_id)
                            gate_up.weight_scale.weight_loader(gate_up.weight_scale, sc, shard_id)
                            gate_up.weight_shape.weight_loader(
                                gate_up.weight_shape, torch.tensor(list(orig_shape), dtype=torch.int64), shard_id
                            )
                            if not symmetric:
                                zpp = pack_dense_int3(zp, packed_dim=0)
                                gate_up.weight_zero_point.weight_loader(gate_up.weight_zero_point, zpp, shard_id)
                        gate_up.quant_method.process_weights_after_loading(gate_up)
                        y_gu = gate_up(x_gate_up)[0]
                        y_gu_ref = torch.nn.functional.linear(x_gate_up, torch.cat([snap_g, snap_u], dim=0))
                        diff_gu = (y_gu.float() - y_gu_ref.float()).abs()
                        cos_gu = float(
                            torch.nn.functional.cosine_similarity(
                                y_gu.float().flatten(), y_gu_ref.float().flatten(), dim=0
                            ).item()
                        )
                        rel_gu = float(
                            (y_gu.float() - y_gu_ref.float()).norm().item()
                            / max(y_gu_ref.float().norm().item(), 1e-12)
                        )
                        lcfg_gu = getattr(gate_up.scheme.kernel, "layer_config", None)
                        entry["layers"]["gate_up_proj"] = {
                            "kernel": gu_kernel,
                            "humming_layer_config": repr(lcfg_gu)[:400],
                            "all_finite": bool(torch.isfinite(y_gu).all().item()),
                            "max_abs_diff": float(diff_gu.max().item()),
                            "mean_abs_diff": float(diff_gu.mean().item()),
                            "rel_l2_err": rel_gu,
                            "cosine_sim": cos_gu,
                            "resident_weight_bytes": int(gate_up.weight.numel() * gate_up.weight.element_size())
                            if hasattr(gate_up, "weight")
                            else None,
                        }
                        del gate_up

                        # (b) RowParallelLinear down_proj [2560, 10240]
                        u_d, sc_d, zp_d, snap_d = _snap_for_mode(w_down, down_path, mode)
                        down = RowParallelLinear(
                            input_size=w_down.shape[1],
                            output_size=w_down.shape[0],
                            bias=False,
                            params_dtype=torch.bfloat16,
                            quant_config=qcfg,
                            prefix="language_model.model.layers.0.mlp.down_proj",
                        ).cuda()
                        d_kernel = type(down.scheme.kernel).__name__
                        down.weight_packed.weight_loader(down.weight_packed, pack_dense_int3(u_d, packed_dim=1))
                        down.weight_scale.weight_loader(down.weight_scale, sc_d)
                        down.weight_shape.weight_loader(
                            down.weight_shape, torch.tensor(list(w_down.shape), dtype=torch.int64)
                        )
                        if not symmetric:
                            down.weight_zero_point.weight_loader(
                                down.weight_zero_point, pack_dense_int3(zp_d, packed_dim=0)
                            )
                        down.quant_method.process_weights_after_loading(down)
                        y_d = down(x_down)[0]
                        y_d_ref = torch.nn.functional.linear(x_down, snap_d)
                        diff_d = (y_d.float() - y_d_ref.float()).abs()
                        cos_d = float(
                            torch.nn.functional.cosine_similarity(
                                y_d.float().flatten(), y_d_ref.float().flatten(), dim=0
                            ).item()
                        )
                        rel_d = float(
                            (y_d.float() - y_d_ref.float()).norm().item() / max(y_d_ref.float().norm().item(), 1e-12)
                        )
                        lcfg_d = getattr(down.scheme.kernel, "layer_config", None)
                        entry["layers"]["down_proj"] = {
                            "kernel": d_kernel,
                            "humming_layer_config": repr(lcfg_d)[:400],
                            "all_finite": bool(torch.isfinite(y_d).all().item()),
                            "max_abs_diff": float(diff_d.max().item()),
                            "mean_abs_diff": float(diff_d.mean().item()),
                            "rel_l2_err": rel_d,
                            "cosine_sim": cos_d,
                            "resident_weight_bytes": int(down.weight.numel() * down.weight.element_size())
                            if hasattr(down, "weight")
                            else None,
                        }
                        del down
                        torch.cuda.empty_cache()

                        entry["passed"] = all(
                            m["kernel"] == "HummingLinearKernel"
                            and m["all_finite"]
                            and m["cosine_sim"] > 0.999
                            and m["rel_l2_err"] < 0.02
                            for m in entry["layers"].values()
                        )
                    except Exception as err:
                        entry["error"] = f"{type(err).__name__}: {err}"
                        entry["traceback"] = traceback.format_exc()[-1500:]
                    mode_results[mode] = entry
            finally:
                with contextlib.suppress(Exception):
                    destroy_model_parallel()
                with contextlib.suppress(Exception):
                    destroy_distributed_environment()

    result = {
        "all_bit_exact_vs_humming_ops": all_bit_exact,
        "bit_checks": bit_checks,
        "modes": mode_results,
        "any_mode_passed": any(m.get("passed") for m in mode_results.values()),
        "seconds": round(time.monotonic() - started, 1),
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if (all_bit_exact and result["any_mode_passed"]) else 1


# ---------------------------------------------------------------------------
# Job 2 Packer: sym7_stock, 5d_signed8, 5c_nosmooth, optional mixed_w3_w4_b1
# ---------------------------------------------------------------------------


def pack_int3_candidate(args: argparse.Namespace) -> int:
    """Snap and pack all 258 Gemma 4 decoder linears into dense INT3 (or mixed W3/W4) + snapped BF16 baseline."""
    started = time.monotonic()
    mode = str(args.mode)
    if mode not in ("sym7_stock", "5d_signed8", "5c_nosmooth", "mixed_w3_w4_b1"):
        raise ValueError(f"unsupported pack mode: {mode}")

    master_dir = Path(args.master)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    modules = json.loads(MODULE_MANIFEST.read_text(encoding="utf-8"))["modules"]
    paths = [m["path"] for m in modules if m["quantized"]]
    keys = [f"{p}.weight" for p in paths]
    ignore = packed_probe.ignore_list(modules)
    group_size = 32

    inputs_verified: dict[str, Any] = {"mode": mode}
    ch_weights: Optional[dict[str, torch.Tensor]] = None
    b1_spec: Optional[dict[str, Any]] = None
    b1_indices: dict[str, torch.Tensor] = {}
    b1_table: Optional[torch.Tensor] = None
    pack_to_int32_ct = None
    unpack_from_int32_ct = None

    if mode in ("5d_signed8", "5c_nosmooth", "mixed_w3_w4_b1"):
        inputs_verified["b1_master_sha256"] = verify_sha256(
            master_dir / "model.safetensors", EXPECTED_B1_MASTER_SHA256, "B1-600 master"
        )
    if mode in ("5d_signed8", "5c_nosmooth"):
        moments_path = Path(args.moments)
        inputs_verified["b1_moments_sha256"] = verify_sha256(
            moments_path, EXPECTED_B1_MOMENTS_SHA256, "B1 activation moments"
        )
        ch_weights = load_channel_weights(moments_path, paths)
    if mode == "mixed_w3_w4_b1":
        clip_path = Path(args.clip_factors)
        inputs_verified["clip_factors_sha256"] = verify_sha256(
            clip_path, EXPECTED_CLIP_FACTORS_SHA256, "B1 clip factors"
        )
        b1_spec = fixed_clip.load_exploratory_quantizer(args.exploratory_quantizer)
        b1_spec["clip_factors"]["file"] = str(clip_path)
        group_size = int(b1_spec["group_size"])
        pack_to_int32_ct, unpack_from_int32_ct, ct_ver = packed_probe._packer()
        inputs_verified["compressed_tensors"] = ct_ver

    src = rep.TensorSource(master_dir)
    if mode == "mixed_w3_w4_b1":
        assert b1_spec is not None
        policies = b1_spec["scale_policy_by_kind"]
        fixed = [p for p in paths if policies[mixed_precision.module_kind(p)] == fixed_clip.SCALE_POLICIES[1]]
        shapes = {p: (src.shape(f"{p}.weight")[0], src.shape(f"{p}.weight")[1] // group_size) for p in fixed}
        b1_indices, binding = fixed_clip.verify_clip_factors(b1_spec, shapes)
        b1_table = torch.tensor(binding["factors"], dtype=torch.float32, device=device)

    snapped_tensors: dict[str, torch.Tensor] = {}
    packed_tensors: dict[str, torch.Tensor] = {}
    decoder_digests: dict[str, bytes] = {}
    checks = {
        "layers": len(paths),
        "on_grid": 0,
        "dequantizes_to_snapped_exact": 0,
        "max_dequant_abs_diff": 0.0,
        "params": 0,
        "scales": 0,
        "zero_point_elems": 0,
        "code_bits": 0,
        "packed_word_bits": 0,
        "layers_with_code_zero_u3": 0,
    }

    for path, key in zip(paths, keys):
        w = src.get(key).to(device)
        if mode == "sym7_stock":
            s = snap_weight(w, 3, group_size, SCALE_CLAMP_MIN, None, True)
            snapped_w = s.snapped_weight
            scales = s.scales.to(torch.bfloat16).cpu()
            u3 = encode_signed_int3(s.codes).cpu()
            wp = pack_dense_int3(u3, packed_dim=1)
            zpp = None
            bits = 3
            checks["on_grid"] += 1
        elif mode == "5d_signed8":
            assert ch_weights is not None
            gs = rep.snap_uniform(w, "signed8_iter", ch_weights[path].to(device))
            verify_on_grid(gs)
            checks["on_grid"] += 1
            snapped_w = gs.snapped_weight
            scales = gs.scales.to(torch.bfloat16).cpu()
            u3 = encode_signed_int3(gs.codes).cpu()
            wp = pack_dense_int3(u3, packed_dim=1)
            zpp = None
            bits = 3
        elif mode == "5c_nosmooth":
            assert ch_weights is not None
            gs = rep.snap_uniform(w, "affine8_int3_iter", ch_weights[path].to(device))
            verify_on_grid(gs)
            checks["on_grid"] += 1
            snapped_w = gs.snapped_weight
            scales = gs.scales.to(torch.bfloat16).cpu()
            u3 = gs.codes.to(torch.uint8).cpu()
            zp_u3 = gs.offsets.to(torch.uint8).cpu()
            wp = pack_dense_int3(u3, packed_dim=1)
            zpp = pack_dense_int3(zp_u3, packed_dim=0)
            bits = 3
        else:  # mixed_w3_w4_b1
            assert b1_spec is not None and b1_table is not None
            bits = int(b1_spec["bits_by_kind"][mixed_precision.module_kind(path)])
            factors = b1_table[b1_indices[path].to(device=device, dtype=torch.int64)] if path in b1_indices else None
            s = snap_weight(w, bits, group_size, SCALE_CLAMP_MIN, factors, True)
            snapped_w = s.snapped_weight
            scales = s.scales.to(torch.bfloat16).cpu()
            zpp = None
            checks["on_grid"] += 1
            if bits == 3:
                u3 = encode_signed_int3(s.codes).cpu()
                wp = pack_dense_int3(u3, packed_dim=1)
            else:
                u3 = None
                wp = pack_to_int32_ct(s.codes, 4).cpu()

        snapped_cpu = snapped_w.cpu()
        decoder_digests[key] = bf16_bytes_sha256(snapped_cpu)
        snapped_tensors[key] = snapped_cpu

        if bits == 3:
            assert u3 is not None
            if bool((u3 == 0).any().item()):
                checks["layers_with_code_zero_u3"] += 1
            exact, _, max_diff = _verify_dense_int3_dequant(
                wp, scales, snapped_cpu, group_size=group_size, zero_point_packed=zpp
            )
            checks["dequantizes_to_snapped_exact"] += int(exact)
            checks["max_dequant_abs_diff"] = max(checks["max_dequant_abs_diff"], max_diff)
        else:
            back = unpack_from_int32_ct(wp, 4, torch.Size(snapped_cpu.shape)).to(torch.bfloat16)
            deq = back * scales.repeat_interleave(group_size, dim=1)
            exact = packed_probe._equal_bytes(deq, snapped_cpu)
            checks["dequantizes_to_snapped_exact"] += int(exact)
            checks["max_dequant_abs_diff"] = max(
                checks["max_dequant_abs_diff"], float((deq.float() - snapped_cpu.float()).abs().max().item())
            )

        checks["params"] += snapped_cpu.numel()
        checks["scales"] += scales.numel()
        checks["code_bits"] += bits * snapped_cpu.numel()
        zp_bits = zpp.numel() * 32 if zpp is not None else 0
        if zpp is not None:
            checks["zero_point_elems"] += scales.numel()
        checks["packed_word_bits"] += wp.numel() * 32 + scales.numel() * 16 + zp_bits

        packed_tensors[f"{path}.weight_packed"] = wp
        packed_tensors[f"{path}.weight_scale"] = scales
        packed_tensors[f"{path}.weight_shape"] = torch.tensor(list(snapped_cpu.shape), dtype=torch.int64)
        if zpp is not None:
            packed_tensors[f"{path}.weight_zero_point"] = zpp

    decoder_sha = named_digest_sha256(decoder_digests)
    if mode == "5d_signed8" and not (
        decoder_sha.startswith(EXPECTED_5D_SIGNED8_PREFIX) and decoder_sha.endswith(EXPECTED_5D_SIGNED8_SUFFIX)
    ):
        raise RuntimeError(
            f"5d_signed8 SHA mismatch: {decoder_sha} (expected {EXPECTED_5D_SIGNED8_PREFIX}...{EXPECTED_5D_SIGNED8_SUFFIX})"
        )
    if mode == "5c_nosmooth" and not (
        decoder_sha.startswith(EXPECTED_5C_NOSMOOTH_PREFIX) and decoder_sha.endswith(EXPECTED_5C_NOSMOOTH_SUFFIX)
    ):
        raise RuntimeError(
            f"5c_nosmooth SHA mismatch: {decoder_sha} (expected {EXPECTED_5C_NOSMOOTH_PREFIX}...{EXPECTED_5C_NOSMOOTH_SUFFIX})"
        )
    if mode == "mixed_w3_w4_b1" and decoder_sha != EXPECTED_B1_SNAPPED_DECODER_SHA256:
        raise RuntimeError(
            f"mixed_w3_w4_b1 SHA mismatch: {decoder_sha} != {EXPECTED_B1_SNAPPED_DECODER_SHA256}"
        )
    if checks["dequantizes_to_snapped_exact"] != len(paths):
        raise RuntimeError(f"dense INT3 pack parity failed: {checks}")

    decoder_set = set(keys)
    rest: dict[str, torch.Tensor] = {}
    for st_file in sorted(master_dir.glob("*.safetensors")):
        with safe_open(str(st_file), framework="pt") as handle:
            rest.update({k: handle.get_tensor(k) for k in handle.keys() if k not in decoder_set})

    def _copy_aux(dst: Path) -> None:
        for aux in master_dir.iterdir():
            if aux.is_file() and not aux.name.endswith(".safetensors") and aux.name != "config.json":
                shutil.copy2(aux, dst / aux.name)

    base_config = json.loads((master_dir / "config.json").read_text(encoding="utf-8"))

    # Write snapped BF16 baseline (unless skipped when already available)
    snapped_dir = Path(args.snapped_out_dir)
    if snapped_dir.exists():
        shutil.rmtree(snapped_dir)
    snapped_dir.mkdir(parents=True, exist_ok=True)
    save_file({**rest, **snapped_tensors}, str(snapped_dir / "model.safetensors"), metadata={"format": "pt"})
    _copy_aux(snapped_dir)
    (snapped_dir / "config.json").write_text(json.dumps(base_config, indent=2) + "\n", encoding="utf-8")

    # Write packed dense INT3 / mixed checkpoint
    packed_dir = Path(args.packed_out_dir)
    if packed_dir.exists():
        shutil.rmtree(packed_dir)
    packed_dir.mkdir(parents=True, exist_ok=True)
    save_file({**rest, **packed_tensors}, str(packed_dir / "model.safetensors"), metadata={"format": "pt"})
    _copy_aux(packed_dir)
    if mode == "mixed_w3_w4_b1":
        assert b1_spec is not None
        qcfg_dict = packed_probe.quantization_config("native_w3_w4", b1_spec, paths, ignore)
    else:
        qcfg_dict = quantization_config_uniform_w3(
            ignore, group_size=group_size, symmetric=(mode != "5c_nosmooth")
        )
    (packed_dir / "config.json").write_text(
        json.dumps({**base_config, "quantization_config": qcfg_dict}, indent=2) + "\n", encoding="utf-8"
    )

    nominal_bpw = (
        checks["code_bits"] + checks["scales"] * 16 + checks["zero_point_elems"] * 3
    ) / checks["params"]
    physical_bpw = checks["packed_word_bits"] / checks["params"]
    report = {
        "mode": mode,
        "inputs_verified": inputs_verified,
        "served_decoder_linear_sha256": decoder_sha,
        "checks": checks,
        "nominal_bpw": nominal_bpw,
        "physical_storage_bpw": physical_bpw,
        "snapped_bytes": (snapped_dir / "model.safetensors").stat().st_size,
        "packed_bytes": (packed_dir / "model.safetensors").stat().st_size,
        "packed_linear_bytes": sum(
            t.numel() * t.element_size() for k, t in packed_tensors.items() if not k.endswith("_shape")
        ),
        "quantization_config_summary": {
            "groups": {k: v["weights"] for k, v in qcfg_dict["config_groups"].items()},
            "ignore_count": len(qcfg_dict["ignore"]),
        },
        "snapped_dir": str(snapped_dir),
        "packed_dir": str(packed_dir),
        "seconds": round(time.monotonic() - started, 1),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


# ---------------------------------------------------------------------------
# Job 1 Step A: inspect unmodified vLLM + humming-kernels dense 3-bit format
# ---------------------------------------------------------------------------


def _read_full(path: Path, max_lines: int = 1200) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    shown = [f"{i:5d}| {ln}" for i, ln in enumerate(lines[:max_lines], 1)]
    if len(lines) > max_lines:
        shown.append(f"... ({len(lines) - max_lines} more lines truncated)")
    return "\n".join(shown)


def inspect_humming(args: argparse.Namespace) -> int:
    """Dump exact Humming vLLM glue + humming-kernels package source so Part 2 matches bit-order/ZP with zero guesswork."""
    import vllm  # noqa: PLC0415

    vllm_root = Path(vllm.__file__).resolve().parent
    sections: list[str] = [
        f"vllm=={vllm.__version__}  torch=={torch.__version__}",
    ]
    for pkg in ("humming-kernels", "humming", "compressed-tensors"):
        try:
            sections.append(f"dist {pkg} == {importlib.metadata.version(pkg)}")
        except Exception as err:
            sections.append(f"dist {pkg} == absent ({err!r})")

    targets = [
        ("vllm utils/humming.py", vllm_root / "model_executor" / "layers" / "quantization" / "utils" / "humming.py"),
        ("vllm kernels/mixed_precision/humming.py", vllm_root / "model_executor" / "kernels" / "linear" / "mixed_precision" / "humming.py"),
        (
            "vllm compressed_tensors_wNa16.py",
            vllm_root / "model_executor" / "layers" / "quantization" / "compressed_tensors" / "schemes" / "compressed_tensors_wNa16.py",
        ),
        ("vllm parameter.py", vllm_root / "model_executor" / "parameter.py"),
    ]
    for label, path in targets:
        sections.append(f"\n================ {label} ({path}) ================")
        if path.exists():
            sections.append(_read_full(path, max_lines=700))
        else:
            sections.append("FILE NOT FOUND")

    # Inspect installed humming / humming_kernels Python package source completely!
    sections.append("\n================ humming package source ================")
    for mod_name in ("humming", "humming_kernels"):
        try:
            mod = importlib.import_module(mod_name)
            mod_file = Path(getattr(mod, "__file__", ""))
            sections.append(f"imported {mod_name}: {mod_file}  dir={sorted(dir(mod))}")
            pkg_dir = mod_file.parent if mod_file.is_file() else None
            if pkg_dir and pkg_dir.exists():
                for py in sorted(pkg_dir.rglob("*.py")):
                    rel = py.relative_to(pkg_dir)
                    sections.append(f"\n--- {mod_name}/{rel} ---")
                    sections.append(_read_full(py, max_lines=600))
                so_files = sorted(str(p.relative_to(pkg_dir)) for p in pkg_dir.rglob("*.so"))
                sections.append(f"\n--- {mod_name} compiled extensions: {so_files} ---")
        except Exception as err:
            sections.append(f"import {mod_name} failed: {err!r}")

    # Also inspect humming ops registered in torch.ops if any
    sections.append("\n================ torch.ops humming check ================")
    try:
        ops_found = [name for name in dir(torch.ops) if "humming" in name.lower()]
        sections.append(f"torch.ops namespaces matching humming: {ops_found}")
        for ns in ops_found:
            ns_obj = getattr(torch.ops, ns)
            sections.append(f"  torch.ops.{ns}: {sorted(dir(ns_obj))}")
    except Exception as err:
        sections.append(f"torch.ops check error: {err!r}")

    # Inspect vLLM scalar_types uint3 / uint3b4 definition
    sections.append("\n================ vllm scalar_type.py ================")
    st_path = vllm_root / "scalar_type.py"
    if st_path.exists():
        sections.append(_read_full(st_path, max_lines=400))

    # Inspect compressed_tensors wNa16 / pack_quantized helpers
    sections.append("\n================ compressed_tensors pack_quantized ================")
    try:
        import compressed_tensors  # noqa: PLC0415

        ct_root = Path(compressed_tensors.__file__).resolve().parent
        for py in sorted((ct_root / "compressors" / "pack_quantized").rglob("*.py")):
            sections.append(f"\n--- compressed_tensors/{py.relative_to(ct_root)} ---")
            sections.append(_read_full(py, max_lines=300))
    except Exception as err:
        sections.append(f"compressed_tensors inspect error: {err!r}")

    text = "\n".join(sections) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"wrote humming inspection ({len(text):,} bytes) to {args.out}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Job 1 Step B: Arm B-350 Marlin w3_in_w4 pack (258/258 byte-exact parity)
# ---------------------------------------------------------------------------


def pack_arm_b_marlin(args: argparse.Namespace) -> int:
    """Pack Arm B-350 master into w3_in_w4 (MarlinLinearKernel), verifying SHA-256 and 258/258 byte equality."""
    started = time.monotonic()
    master_dir = Path(args.master)
    snapped_dir = Path(args.snapped)
    clip_file = Path(args.clip_factors)

    master_sha = verify_sha256(master_dir / "model.safetensors", EXPECTED_ARM_B_MASTER_SHA256, "Arm B-350 master")
    snapped_file_sha = verify_sha256(
        snapped_dir / "model.safetensors", EXPECTED_ARM_B_SNAPPED_FILE_SHA256, "Arm B-350 snapped export"
    )
    clip_sha = verify_sha256(clip_file, EXPECTED_CLIP_FACTORS_SHA256, "B1 clip factors")

    pack_to_int32, unpack_from_int32, ct_version = packed_probe._packer()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    spec = fixed_clip.load_exploratory_quantizer(args.exploratory_quantizer)
    spec["clip_factors"]["file"] = str(clip_file)
    modules = json.loads(MODULE_MANIFEST.read_text(encoding="utf-8"))["modules"]
    paths = [m["path"] for m in modules if m["quantized"]]
    keys = [f"{p}.weight" for p in paths]
    group_size = spec["group_size"]

    packed_tensors: dict[str, torch.Tensor] = {}
    decoder_digests: dict[str, bytes] = {}
    checks = {
        "layers": len(paths),
        "snap_equals_export": 0,
        "unpacks_to_codes": 0,
        "dequantizes_to_export": 0,
        "params": 0,
        "scales": 0,
        "code_bits": 0,
        "packed_word_bits": 0,
    }
    with contextlib.ExitStack() as stack:
        masters = fixed_clip_health.open_weights(stack, master_dir, keys)
        exported = fixed_clip_health.open_weights(stack, snapped_dir, keys)
        policies = spec["scale_policy_by_kind"]
        fixed = [p for p in paths if policies[mixed_precision.module_kind(p)] == fixed_clip.SCALE_POLICIES[1]]
        shapes = {
            p: (masters[f"{p}.weight"].get_slice(f"{p}.weight").get_shape()[0],
                masters[f"{p}.weight"].get_slice(f"{p}.weight").get_shape()[1] // group_size)
            for p in fixed
        }
        indices, binding = fixed_clip.verify_clip_factors(spec, shapes)
        table = torch.tensor(binding["factors"], dtype=torch.float32, device=device)

        for path, key in zip(paths, keys):
            bits = int(spec["bits_by_kind"][mixed_precision.module_kind(path)])
            factors = table[indices[path].to(device=device, dtype=torch.int64)] if path in indices else None
            master_w = masters[key].get_tensor(key).to(device)
            export_w = exported[key].get_tensor(key).to(device)
            snap = snap_weight(master_w, bits, group_size, SCALE_CLAMP_MIN, factors, True)
            decoder_digests[key] = bf16_bytes_sha256(export_w)
            checks["snap_equals_export"] += int(packed_probe._equal_bytes(snap.snapped_weight, export_w))
            scales = snap.scales.to(torch.bfloat16)
            expanded = scales.repeat_interleave(group_size, dim=1)
            word = pack_to_int32(snap.codes, packed_probe.CONTAINER_BITS)
            back = unpack_from_int32(word, packed_probe.CONTAINER_BITS, torch.Size(snap.codes.shape)).to(snap.codes.device)
            checks["unpacks_to_codes"] += int(torch.equal(back.to(torch.int8), snap.codes))
            checks["dequantizes_to_export"] += int(packed_probe._equal_bytes(back.to(torch.bfloat16) * expanded, export_w))
            checks["params"] += snap.codes.numel()
            checks["scales"] += snap.scales.numel()
            checks["code_bits"] += bits * snap.codes.numel()
            checks["packed_word_bits"] += word.numel() * 32 + snap.scales.numel() * 16
            packed_tensors[f"{path}.weight_packed"] = word.cpu()
            packed_tensors[f"{path}.weight_scale"] = scales.cpu()
            packed_tensors[f"{path}.weight_shape"] = torch.tensor(list(snap.codes.shape), dtype=torch.int64)

        decoder_set = set(keys)
        rest: dict[str, torch.Tensor] = {}
        for st_file in sorted(snapped_dir.glob("*.safetensors")):
            with safe_open(str(st_file), framework="pt") as handle:
                rest.update({k: handle.get_tensor(k) for k in handle.keys() if k not in decoder_set})

    decoder_sha = named_digest_sha256(decoder_digests)
    if decoder_sha != EXPECTED_ARM_B_DECODER_SHA256:
        raise RuntimeError(f"Arm B decoder SHA mismatch: {decoder_sha} != {EXPECTED_ARM_B_DECODER_SHA256}")
    if checks["snap_equals_export"] != 258 or checks["dequantizes_to_export"] != 258:
        raise RuntimeError(f"Arm B pack parity failed: {checks}")

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({**rest, **packed_tensors}, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    for aux in snapped_dir.iterdir():
        if aux.is_file() and not aux.name.endswith(".safetensors") and aux.name != "config.json":
            shutil.copy2(aux, out_dir / aux.name)
    config = json.loads((snapped_dir / "config.json").read_text(encoding="utf-8"))
    ignore = packed_probe.ignore_list(modules)
    config_out = {**config, "quantization_config": packed_probe.quantization_config("w3_in_w4", spec, paths, ignore)}
    (out_dir / "config.json").write_text(json.dumps(config_out, indent=2) + "\n", encoding="utf-8")

    report = {
        "compressed_tensors": ct_version,
        "inputs_verified": {
            "arm_b_master_sha256": master_sha,
            "arm_b_snapped_file_sha256": snapped_file_sha,
            "arm_b_decoder_linear_sha256": decoder_sha,
            "clip_factors_sha256": clip_sha,
        },
        "checks": checks,
        "numerical_bpw": (checks["code_bits"] + checks["scales"] * 16) / checks["params"],
        "physical_storage_bpw": checks["packed_word_bits"] / checks["params"],
        "snapped_export_bytes": (snapped_dir / "model.safetensors").stat().st_size,
        "packed_marlin_bytes": (out_dir / "model.safetensors").stat().st_size,
        "packed_linear_bytes": sum(
            t.numel() * t.element_size() for k, t in packed_tensors.items() if not k.endswith("_shape")
        ),
        "out_dir": str(out_dir),
        "seconds": round(time.monotonic() - started, 1),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


# ---------------------------------------------------------------------------
# Serve subprocess (parity + 32p throughput + optional matched 30-item pilot)
# ---------------------------------------------------------------------------


def serve_check(args: argparse.Namespace) -> int:
    """Load one checkpoint in unmodified vLLM 0.32; run parity, 32p throughput, and optional 30-item math pilot."""
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    started = time.monotonic()
    llm_kwargs: dict[str, Any] = {
        "model": str(args.model),
        "dtype": "bfloat16",
        "max_model_len": packed_probe.MAX_MODEL_LEN,
        "gpu_memory_utilization": packed_probe.GPU_MEMORY_UTILIZATION,
        "seed": 0,
        "enable_prefix_caching": False,
    }
    if args.max_num_seqs:
        llm_kwargs["max_num_seqs"] = int(args.max_num_seqs)
    llm = LLM(**llm_kwargs)
    load_seconds = time.monotonic() - started
    memory = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    tokenizer = llm.get_tokenizer()

    def encode_row(row: Mapping[str, Any]) -> dict[str, Any]:
        return {"prompt_token_ids": tokenizer.encode(row["prompt"], add_special_tokens=False)}

    parity: Optional[list[dict[str, Any]]] = None
    has_non_finite = False
    if not args.skip_parity:
        greedy = SamplingParams(
            temperature=0.0,
            max_tokens=packed_probe.PARITY_NEW_TOKENS,
            logprobs=packed_probe.TOP_LOGPROBS,
            prompt_logprobs=packed_probe.TOP_LOGPROBS,
        )
        parity = []
        for row, output in zip(prompts["parity"], llm.generate([encode_row(r) for r in prompts["parity"]], greedy)):
            completion = output.outputs[0]
            p_lp = [packed_probe._logprob_table(e) for e in (output.prompt_logprobs or [])[1:]]
            g_lp = [packed_probe._logprob_table(e) for e in (completion.logprobs or [])]
            for tbl in p_lp + g_lp:
                if any(not math.isfinite(v) for v in tbl.values()):
                    has_non_finite = True
            parity.append(
                {
                    "id": row["id"],
                    "prompt_logprobs": p_lp,
                    "greedy_token_ids": list(completion.token_ids),
                    "greedy_logprobs": g_lp,
                }
            )

    # 32-prompt x 1,024-token throughput (exact packed_probe.py protocol)
    sampled_tp = [
        SamplingParams(**packed_probe.SAMPLING, max_tokens=packed_probe.THROUGHPUT_MAX_TOKENS, seed=int(row["seed"]))
        for row in prompts["throughput"]
    ]
    t0 = time.monotonic()
    tp_outputs = llm.generate([encode_row(r) for r in prompts["throughput"]], sampled_tp)
    tp_seconds = time.monotonic() - t0
    tp_tokens = sum(len(o.outputs[0].token_ids) for o in tp_outputs)

    pilot30_summary: Optional[dict[str, Any]] = None
    if args.pilot30_out:
        pilot_rows = prompts["pilot30"]
        pilot_params = []
        pilot_inputs = []
        for row in pilot_rows:
            ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
            room = packed_probe.MAX_MODEL_LEN - len(ids) - 8
            max_tok = max(1, min(int(row["max_tokens"]), room))
            pilot_inputs.append({"prompt_token_ids": ids})
            pilot_params.append(
                SamplingParams(
                    **packed_probe.SAMPLING,
                    max_tokens=max_tok,
                    seed=int(row.get("seed", 0)),
                    skip_special_tokens=False,
                )
            )
        t_p0 = time.monotonic()
        pilot_outputs = llm.generate(pilot_inputs, pilot_params)
        pilot_seconds = time.monotonic() - t_p0
        total_pilot_tokens = 0
        mismatches = 0
        out_p = Path(args.pilot30_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8", newline="\n") as handle:
            for row, inp, output in zip(pilot_rows, pilot_inputs, pilot_outputs):
                comp = output.outputs[0]
                ntok = len(comp.token_ids)
                total_pilot_tokens += ntok
                expected_pt = row.get("prompt_tokens")
                actual_pt = len(inp["prompt_token_ids"])
                match = None if expected_pt is None else (actual_pt == expected_pt)
                if match is False:
                    mismatches += 1
                rec = {
                    "id": row["id"],
                    "text": comp.text,
                    "num_tokens": ntok,
                    "finish_reason": comp.finish_reason,
                    "truncated": comp.finish_reason == "length",
                    "token_ids": list(comp.token_ids),
                    "prompt_tokens": actual_pt,
                    "prompt_tokens_match": match,
                }
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        pilot30_summary = {
            "prompts": len(pilot_rows),
            "concurrency": int(args.max_num_seqs or PILOT30_CONCURRENCY),
            "generation_wall_clock_seconds": round(pilot_seconds, 3),
            "total_completion_tokens": total_pilot_tokens,
            "tokens_per_second": round(total_pilot_tokens / pilot_seconds, 2) if pilot_seconds > 0 else None,
            "prompt_token_mismatches": mismatches,
            "completions_file": out_p.name,
        }

    result = {
        "model": str(args.model),
        "load_seconds": round(load_seconds, 2),
        "nvidia_smi_used_total_mib": memory,
        "has_non_finite_logprob": has_non_finite,
        "parity": parity,
        "throughput": {
            "prompts": len(tp_outputs),
            "max_tokens": packed_probe.THROUGHPUT_MAX_TOKENS,
            "completion_tokens": tp_tokens,
            "seconds": round(tp_seconds, 3),
            "tokens_per_second": round(tp_tokens / tp_seconds, 2) if tp_seconds > 0 else None,
        },
        "pilot30": pilot30_summary,
    }
    Path(args.out).write_text(json.dumps(result) + "\n", encoding="utf-8")
    return 0


def _child(command: Sequence[str], log: Path, timeout: int) -> dict[str, Any]:
    started = time.monotonic()
    with open(log, "w", encoding="utf-8") as handle:
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode: Optional[int] = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            returncode = None
    text = log.read_text(encoding="utf-8", errors="replace")
    return {
        "returncode": returncode,
        "seconds": round(time.monotonic() - started, 1),
        "log": str(log),
        "tail": text.splitlines()[-30:],
        **log_facts(text),
    }


def run_job1(args: argparse.Namespace) -> int:
    """Job 1 driver: dump Humming source + Arm B-350 Marlin pack/parity/throughput + matched 30-item pilot."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    started = time.monotonic()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    work = Path(WORK_DIR)
    out = Path(args.out_dir)
    publish_dir = Path(args.publish_dir)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    publish_dir.mkdir(parents=True, exist_ok=True)
    me = [sys.executable, "-u", str(Path(__file__).resolve())]
    report: dict[str, Any] = {
        "job": "job1_arm_b_marlin_and_humming_inspect",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "humming_inspect": None,
        "pack_arm_b_marlin": None,
        "served": {},
        "pilot30_meta": None,
        "tmp_cleaned": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "arm_b_marlin_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        j1_pub = publish_dir / "job1"
        j1_pub.mkdir(parents=True, exist_ok=True)
        for item in out.iterdir():
            if item.is_file():
                shutil.copy2(item, j1_pub / item.name)
                if item.name in ("humming_source_inspect.txt", "arm_b_marlin_report.json"):
                    shutil.copy2(item, publish_dir / item.name)

    try:
        # Step A: Dump exact Humming source & humming-kernels layout (< 15 s).
        humming_txt = out / "humming_source_inspect.txt"
        ins_child = _child(
            [*me, "inspect-humming", "--out", str(humming_txt)],
            out / "inspect_humming.log",
            INSPECT_TIMEOUT_SECONDS,
        )
        report["humming_inspect"] = {
            **ins_child,
            "bytes": humming_txt.stat().st_size if humming_txt.exists() else 0,
        }
        publish()

        # Prepare prompts bundle (8 parity, 32 throughput, 30 stratified dev_math pilot)
        all_reqs = [
            json.loads(ln) for ln in Path(plan["requests"]).read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        probe_bundle = packed_probe.probe_prompts(all_reqs)
        pilot30, pilot30_meta = select_pilot30_math_requests(all_reqs)
        probe_bundle["pilot30"] = pilot30
        report["pilot30_meta"] = pilot30_meta
        prompts_file = out / "prompts_job1.json"
        prompts_file.write_text(json.dumps(probe_bundle) + "\n", encoding="utf-8")

        # Step B: Copy Arm B-350 snapped export to /tmp and pack Arm B-350 Marlin (w3_in_w4)
        snapped_local = work / "arm_b_snapped_bf16"
        t0 = time.monotonic()
        shutil.copytree(plan["arm_b_snapped"], snapped_local)
        report["snapped_copy_seconds"] = round(time.monotonic() - t0, 1)

        marlin_local = work / "arm_b_marlin"
        pack_json = out / "pack_arm_b_marlin.json"
        pack_child = _child(
            [
                *me, "pack-arm-b-marlin",
                "--master", plan["arm_b_master"],
                "--snapped", str(snapped_local),
                "--clip-factors", plan["clip_factors"],
                "--exploratory-quantizer", str(REPO_ROOT / B1_QUANTIZER_REL),
                "--out-dir", str(marlin_local),
                "--out", str(pack_json),
            ],
            out / "pack_arm_b_marlin.log",
            PACK_TIMEOUT_SECONDS,
        )
        pack_data = json.loads(pack_json.read_text(encoding="utf-8")) if pack_json.exists() else {}
        report["pack_arm_b_marlin"] = {**pack_data, "child": pack_child}
        publish()
        if pack_child["returncode"] != 0:
            return 1

        # Step C1: Serve Arm B-350 snapped BF16 (8 parity + 32p throughput)
        snap_rec_path = out / "arm_b_snapped_bf16.json"
        snap_child = _child(
            [
                *me, "serve-check", "--model", str(snapped_local), "--prompts", str(prompts_file),
                "--out", str(snap_rec_path),
            ],
            out / "arm_b_snapped_bf16.log",
            SERVE_TIMEOUT_SECONDS,
        )
        snap_body = json.loads(snap_rec_path.read_text(encoding="utf-8")) if snap_rec_path.exists() else None
        report["served"]["arm_b_snapped_bf16"] = {**snap_child, "served": snap_body}
        shutil.rmtree(snapped_local, ignore_errors=True)
        publish()

        # Step C2: Serve Arm B-350 Marlin (8 parity + 32p throughput + 30-item matched pilot at concurrency=32)
        marlin_rec_path = out / "arm_b_marlin.json"
        marlin_pilot_path = out / "arm_b_marlin_pilot30.jsonl"
        marlin_child = _child(
            [
                *me, "serve-check", "--model", str(marlin_local), "--prompts", str(prompts_file),
                "--out", str(marlin_rec_path), "--pilot30-out", str(marlin_pilot_path),
                "--max-num-seqs", str(PILOT30_CONCURRENCY),
            ],
            out / "arm_b_marlin.log",
            SERVE_TIMEOUT_SECONDS,
        )
        marlin_body = json.loads(marlin_rec_path.read_text(encoding="utf-8")) if marlin_rec_path.exists() else None
        marlin_entry: dict[str, Any] = {**marlin_child, "served": marlin_body}
        if snap_body and marlin_body and snap_body.get("parity") and marlin_body.get("parity"):
            parity_cmp = packed_probe.compare_logprobs(snap_body["parity"], marlin_body["parity"])
            parity_cmp["has_non_finite"] = bool(marlin_body.get("has_non_finite_logprob"))
            marlin_entry["parity_against_arm_b_snapped_bf16"] = parity_cmp
        report["served"]["arm_b_marlin"] = marlin_entry
        shutil.rmtree(marlin_local, ignore_errors=True)
        publish()

        # Step C3: Serve stock BF16 (Hub download + 32p throughput + exact same 30-item matched pilot at concurrency=32)
        t_dl = time.monotonic()
        stock_dir = Path(snapshot_download(repo_id=plan["stock_model"], revision=plan["stock_revision"]))
        report["stock_download_seconds"] = round(time.monotonic() - t_dl, 1)
        bf16_rec_path = out / "stock_bf16.json"
        bf16_pilot_path = out / "stock_bf16_pilot30.jsonl"
        bf16_child = _child(
            [
                *me, "serve-check", "--model", str(stock_dir), "--prompts", str(prompts_file),
                "--out", str(bf16_rec_path), "--pilot30-out", str(bf16_pilot_path),
                "--max-num-seqs", str(PILOT30_CONCURRENCY), "--skip-parity",
            ],
            out / "stock_bf16.log",
            SERVE_TIMEOUT_SECONDS,
        )
        bf16_body = json.loads(bf16_rec_path.read_text(encoding="utf-8")) if bf16_rec_path.exists() else None
        report["served"]["stock_bf16"] = {**bf16_child, "served": bf16_body}

        # Compact verbose parity arrays in summary report (full records stay in *.json files).
        for k, entry in report["served"].items():
            body = entry.get("served")
            if isinstance(body, dict) and isinstance(body.get("parity"), list):
                entry["served"] = {**body, "parity": f"{len(body['parity'])} records in {k}.json"}
        publish()
        ok = (
            ins_child["returncode"] == 0
            and marlin_child["returncode"] == 0
            and bf16_child["returncode"] == 0
        )
        return 0 if ok else 1
    except Exception as err:
        report["error"] = f"{type(err).__name__}: {err}"
        report["traceback"] = traceback.format_exc()[-2000:]
        return 1
    finally:
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        report["tmp_cleaned"] = not work.exists()
        report["ended_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        publish()


def _test_passed_serving(entry: Mapping[str, Any], *, require_humming: bool = True) -> bool:
    """Strict deployment proof: exit 0, expected kernel selected, finite logprobs, high parity, valid throughput."""
    if entry.get("returncode") != 0:
        return False
    kernels = entry.get("kernels_named") or []
    if require_humming and "HummingLinearKernel" not in kernels:
        return False
    parity = entry.get("parity_against_snapped_bf16") or {}
    if parity.get("has_non_finite"):
        return False
    if (parity.get("top1_agreement") or 0.0) < 0.95:
        return False
    tp = (entry.get("served") or {}).get("throughput") or {}
    return (tp.get("tokens_per_second") or 0.0) > 0.0


def run_job2(args: argparse.Namespace) -> int:
    """Job 2 driver: Humming GPU pre-gate + ordered full-model dense INT3 tests (sym7, 5d_signed8, 5c_nosmooth, optional mixed W3/W4)."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    started = time.monotonic()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    budget_seconds = int(plan.get("budget_seconds") or (JOB2_MAX_TIMEOUT_MIN * 60))
    work = Path(WORK_DIR)
    out = Path(args.out_dir)
    publish_dir = Path(args.publish_dir)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    publish_dir.mkdir(parents=True, exist_ok=True)
    me = [sys.executable, "-u", str(Path(__file__).resolve())]

    report: dict[str, Any] = {
        "job": "job2_humming_dense_int3",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "budget_seconds": budget_seconds,
        "pregate": None,
        "tests": {},
        "verdicts": {},
        "tmp_cleaned": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "int3_deployment_report.json").write_text(
            json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
        )
        j2_pub = publish_dir / "job2"
        j2_pub.mkdir(parents=True, exist_ok=True)
        for item in out.iterdir():
            if item.is_file():
                shutil.copy2(item, j2_pub / item.name)
                if item.name in ("int3_deployment_report.json", "humming_cuh_inspect.txt", "pregate_humming.json"):
                    shutil.copy2(item, publish_dir / item.name)

    def remaining_seconds() -> float:
        return budget_seconds - (time.monotonic() - started)

    try:
        all_reqs = [
            json.loads(ln) for ln in Path(plan["requests"]).read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        probe_bundle = packed_probe.probe_prompts(all_reqs)
        prompts_file = out / "prompts_job2.json"
        prompts_file.write_text(json.dumps(probe_bundle) + "\n", encoding="utf-8")

        # Stage stock model (Hub -> /tmp/hf) and copy B1-600 master once to local NVMe for fast multi-test reads
        t_dl = time.monotonic()
        stock_dir = Path(snapshot_download(repo_id=plan["stock_model"], revision=plan["stock_revision"]))
        report["stock_download_seconds"] = round(time.monotonic() - t_dl, 1)

        t_cp = time.monotonic()
        b1_local = work / "b1_master"
        shutil.copytree(plan["b1_master"], b1_local)
        report["b1_master_copy_seconds"] = round(time.monotonic() - t_cp, 1)
        publish()

        # Pre-gate: dump pack_weight.cuh + verify pack_dense_int3 bit-exact + single-layer gate_up/down GEMM parity
        pregate_json = out / "pregate_humming.json"
        pregate_txt = out / "humming_cuh_inspect.txt"
        pg_child = _child(
            [
                *me, "pregate-humming",
                "--master", str(b1_local),
                "--moments", plan["b1_moments"],
                "--inspect-out", str(pregate_txt),
                "--out", str(pregate_json),
            ],
            out / "pregate_humming.log",
            PREGATE_TIMEOUT_SECONDS,
        )
        pg_data = json.loads(pregate_json.read_text(encoding="utf-8")) if pregate_json.exists() else {}
        report["pregate"] = {**pg_data, "child": pg_child}
        publish()

        if not pg_data.get("all_bit_exact_vs_humming_ops"):
            report["verdicts"]["pregate"] = "FAILED_BIT_LAYOUT_MISMATCH"
            publish()
            return 1

        def run_one_test(
            test_key: str,
            mode: str,
            master_path: Path,
            pregate_mode: Optional[str],
            *,
            extra_pack_args: Sequence[str] = (),
        ) -> bool:
            pg_modes = pg_data.get("modes") or {}
            if pregate_mode is not None and not (pg_modes.get(pregate_mode) or {}).get("passed"):
                report["tests"][test_key] = {
                    "mode": mode,
                    "skipped_reason": f"pregate mode {pregate_mode!r} did not pass single-layer Humming GEMM check",
                    "pregate_detail": pg_modes.get(pregate_mode),
                }
                report["verdicts"][test_key] = "FAILED_AT_PREGATE"
                publish()
                return False

            snapped_dir = work / f"{test_key}_snapped"
            packed_dir = work / f"{test_key}_packed"
            pack_json = out / f"{test_key}_pack.json"
            test_rec: dict[str, Any] = {"mode": mode, "pack": None, "snapped_bf16": None, "packed_humming": None}
            try:
                pack_cmd = [
                    *me, "pack-int3",
                    "--mode", mode,
                    "--master", str(master_path),
                    "--snapped-out-dir", str(snapped_dir),
                    "--packed-out-dir", str(packed_dir),
                    "--out", str(pack_json),
                    *extra_pack_args,
                ]
                pack_child = _child(pack_cmd, out / f"{test_key}_pack.log", PACK_TIMEOUT_SECONDS)
                pack_data = json.loads(pack_json.read_text(encoding="utf-8")) if pack_json.exists() else {}
                test_rec["pack"] = {**pack_data, "child": pack_child}
                report["tests"][test_key] = test_rec
                publish()
                if pack_child["returncode"] != 0:
                    report["verdicts"][test_key] = "FAILED_AT_PACKING"
                    publish()
                    return False

                # Serve snapped BF16 baseline (exact parity reference)
                snap_rec_path = out / f"{test_key}_snapped_bf16.json"
                snap_child = _child(
                    [*me, "serve-check", "--model", str(snapped_dir), "--prompts", str(prompts_file), "--out", str(snap_rec_path)],
                    out / f"{test_key}_snapped_bf16.log",
                    SERVE_TIMEOUT_SECONDS,
                )
                snap_body = json.loads(snap_rec_path.read_text(encoding="utf-8")) if snap_rec_path.exists() else None
                test_rec["snapped_bf16"] = {**snap_child, "served": snap_body}
                shutil.rmtree(snapped_dir, ignore_errors=True)
                publish()

                # Serve packed dense INT3 (HummingLinearKernel)
                pk_rec_path = out / f"{test_key}_packed_humming.json"
                pk_child = _child(
                    [*me, "serve-check", "--model", str(packed_dir), "--prompts", str(prompts_file), "--out", str(pk_rec_path)],
                    out / f"{test_key}_packed_humming.log",
                    SERVE_TIMEOUT_SECONDS,
                )
                pk_body = json.loads(pk_rec_path.read_text(encoding="utf-8")) if pk_rec_path.exists() else None
                pk_entry: dict[str, Any] = {**pk_child, "served": pk_body}
                if snap_body and pk_body and snap_body.get("parity") and pk_body.get("parity"):
                    parity_cmp = packed_probe.compare_logprobs(snap_body["parity"], pk_body["parity"])
                    parity_cmp["has_non_finite"] = bool(pk_body.get("has_non_finite_logprob"))
                    pk_entry["parity_against_snapped_bf16"] = parity_cmp
                if snap_child.get("weights_gib") is not None and pk_child.get("weights_gib") is not None:
                    pk_entry["vram_drop_gib_vs_snapped"] = round(snap_child["weights_gib"] - pk_child["weights_gib"], 3)
                test_rec["packed_humming"] = pk_entry
                shutil.rmtree(packed_dir, ignore_errors=True)

                # Compact raw parity arrays in summary report (full JSON stays in out/<test>_*.json)
                for subk in ("snapped_bf16", "packed_humming"):
                    sub = test_rec.get(subk)
                    if isinstance(sub, dict) and isinstance(sub.get("served"), dict) and isinstance(sub["served"].get("parity"), list):
                        sub["served"] = {**sub["served"], "parity": f"{len(sub['served']['parity'])} records in {test_key}_{subk}.json"}

                passed = _test_passed_serving(pk_entry, require_humming=True)
                report["verdicts"][test_key] = "VERIFIED_HUMMING_INT3" if passed else "FAILED_SERVING_OR_PARITY"
                publish()
                return passed
            finally:
                shutil.rmtree(snapped_dir, ignore_errors=True)
                shutil.rmtree(packed_dir, ignore_errors=True)

        # Ordered Test 1: Conventional symmetric W3 g=32 {-3..3} from stock BF16
        t1_ok = run_one_test("test1_sym7_stock", "sym7_stock", stock_dir, "sym7")

        # Ordered Test 2: Zero-point-free signed 8-level 5d_signed8 {-4..3} (3.500 bpw) from B1-600
        t2_ok = run_one_test(
            "test2_5d_signed8",
            "5d_signed8",
            b1_local,
            "signed8",
            extra_pack_args=("--moments", plan["b1_moments"]),
        )

        # Ordered Test 3: Asymmetric 8-level 5c_nosmooth {0..7} + 3-bit ZP (3.59375 bpw) from B1-600
        t3_ok = run_one_test(
            "test3_5c_nosmooth",
            "5c_nosmooth",
            b1_local,
            "affine8_int3",
            extra_pack_args=("--moments", plan["b1_moments"]),
        )

        # Optional Test 4: Mixed W3/W4 (dense INT3 on gate/up + W4 on attn/down) ONLY if Tests 1-2 pass AND >= 10 min left
        rem = remaining_seconds()
        report["remaining_seconds_before_test4"] = round(rem, 1)
        if t1_ok and t2_ok and rem >= TEST4_MIN_REMAINING_SECONDS:
            run_one_test(
                "test4_mixed_w3_w4_b1",
                "mixed_w3_w4_b1",
                b1_local,
                "sym7",
                extra_pack_args=(
                    "--clip-factors", plan["clip_factors"],
                    "--exploratory-quantizer", str(REPO_ROOT / B1_QUANTIZER_REL),
                ),
            )
        else:
            report["verdicts"]["test4_mixed_w3_w4_b1"] = (
                f"SKIPPED (t1_ok={t1_ok}, t2_ok={t2_ok}, remaining={rem:.1f}s < {TEST4_MIN_REMAINING_SECONDS}s)"
            )
        publish()
        return 0 if (t1_ok or t2_ok or t3_ok) else 1
    except Exception as err:
        report["error"] = f"{type(err).__name__}: {err}"
        report["traceback"] = traceback.format_exc()[-2000:]
        return 1
    finally:
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        report["tmp_cleaned"] = not work.exists()
        report["ended_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        publish()


# ---------------------------------------------------------------------------
# Workstation submission & local 30-item pilot scoring
# ---------------------------------------------------------------------------


def job1_shell_command() -> str:
    source = f"{jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}/_inputs/job1"
    return (
        f"mkdir -p {jobs.REMOTE_REPO} {WORK_DIR}_io && "
        f"tar -xzf {source}/{jobs.CODE_ARCHIVE_NAME} -C {jobs.REMOTE_REPO} && "
        f"cp {source}/plan.json {source}/requests.jsonl {WORK_DIR}_io/ && "
        f"python3 -u {jobs.REMOTE_REPO}/scripts/edgethink/humming_int3_probe_21c1.py run-job1 "
        f"--plan {WORK_DIR}_io/plan.json --out-dir {WORK_DIR}_out --publish-dir {jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}"
    )


def job2_shell_command() -> str:
    source = f"{jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}/_inputs/job2"
    return (
        f"mkdir -p {jobs.REMOTE_REPO} {WORK_DIR}_io && "
        f"tar -xzf {source}/{jobs.CODE_ARCHIVE_NAME} -C {jobs.REMOTE_REPO} && "
        f"cp {source}/plan.json {source}/requests.jsonl {WORK_DIR}_io/ && "
        f"python3 -u {jobs.REMOTE_REPO}/scripts/edgethink/humming_int3_probe_21c1.py run-job2 "
        f"--plan {WORK_DIR}_io/plan.json --out-dir {WORK_DIR}_out --publish-dir {jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}"
    )


def job1_command(*, bucket: str, timeout: str = "25m", submit: bool = False) -> list[str]:
    if jobs.parse_duration(timeout) > JOB1_MAX_TIMEOUT_MIN * 60:
        raise ValueError(f"--timeout {timeout} exceeds Job 1 cap of {JOB1_MAX_TIMEOUT_MIN}m")
    return [
        "hf", "jobs", "run", "--detach" if submit else "--dry-run",
        "--name", JOB1_NAME,
        "--flavor", FLAVOR,
        "--timeout", timeout,
        "--secrets", "HF_TOKEN",
        "-e", "HF_HOME=/tmp/hf",
        "-v", f"{jobs.bucket_uri(bucket)}:{jobs.OUTPUT_MOUNT}",
        jobs.VLLM_IMAGE,
        "--",
        "bash", "-lc", job1_shell_command(),
    ]


def job2_command(*, bucket: str, timeout: str = "35m", submit: bool = False) -> list[str]:
    if jobs.parse_duration(timeout) > JOB2_MAX_TIMEOUT_MIN * 60:
        raise ValueError(f"--timeout {timeout} exceeds Job 2 cap of {JOB2_MAX_TIMEOUT_MIN}m")
    return [
        "hf", "jobs", "run", "--detach" if submit else "--dry-run",
        "--name", JOB2_NAME,
        "--flavor", FLAVOR,
        "--timeout", timeout,
        "--secrets", "HF_TOKEN",
        "-e", "HF_HOME=/tmp/hf",
        "-v", f"{jobs.bucket_uri(bucket)}:{jobs.OUTPUT_MOUNT}",
        jobs.VLLM_IMAGE,
        "--",
        "bash", "-lc", job2_shell_command(),
    ]


def submit_job2(args: argparse.Namespace, run_cli: jobs.Runner = jobs.run_cli) -> int:
    jobs.check_bucket(args.bucket)
    requests_path = vllm_jobs.require_uploadable(args.requests)
    command = job2_command(bucket=args.bucket, timeout=args.timeout, submit=args.submit)
    timeout_secs = jobs.parse_duration(args.timeout)
    ceiling = timeout_secs * vllm_jobs.DOLLARS_PER_HOUR[FLAVOR] / 3600
    print(f"#21C1 Job 2 ({JOB2_NAME}): {FLAVOR} <= {args.timeout} (${ceiling:.2f} max)", flush=True)
    if not args.submit:
        print("# Dry run: nothing uploaded or submitted.")
        print(shlex.join(command))
        return 0
    dirty = jobs.tracked_changes()
    if dirty:
        raise SystemExit(f"{len(dirty)} tracked file(s) differ from HEAD: {dirty[:5]}")
    listed = subprocess.run(
        ["git", "ls-files", "--error-unmatch", *JOB_FILES], cwd=REPO_ROOT, capture_output=True
    )
    if listed.returncode != 0:
        raise SystemExit(f"commit all required job files first: {JOB_FILES}")
    record = jobs.require_private_bucket(args.bucket, run_cli)
    size = int(record.get("size") or 0)
    print(f"bucket {record.get('id', args.bucket)}: private ({size / 1e9:.2f} GB)", flush=True)
    if size > MAX_BUCKET_BYTES_BEFORE_STAGING:
        raise SystemExit(f"bucket size {size / 1e9:.2f} GB exceeds 67 GB headroom guard (delete tmp_21c1/arm_b_step350_master first!)")
    stage = args.stage_dir / "21c1_job2"
    stage.mkdir(parents=True, exist_ok=True)
    archive = stage / jobs.CODE_ARCHIVE_NAME
    jobs.build_checkout_archive(archive)
    mount = jobs.OUTPUT_MOUNT
    plan = {
        "stock_model": jobs.MODEL_ID,
        "stock_revision": jobs.MODEL_REVISION,
        "b1_master": f"{mount}/{B1_MASTER_BUCKET}",
        "b1_moments": f"{mount}/{B1_MOMENTS_BUCKET}",
        "clip_factors": f"{mount}/{CLIP_FACTORS_BUCKET}",
        "requests": f"{WORK_DIR}_io/requests.jsonl",
        "budget_seconds": timeout_secs,
    }
    plan_file = stage / "plan.json"
    plan_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
    for local, name in (
        (archive, jobs.CODE_ARCHIVE_NAME),
        (requests_path, "requests.jsonl"),
        (plan_file, "plan.json"),
    ):
        dest = jobs.bucket_uri(args.bucket, f"{REMOTE_ROOT}/_inputs/job2/{name}")
        res = run_cli(["hf", "buckets", "cp", str(local), dest])
        if res.returncode != 0:
            raise SystemExit(f"upload to {dest} failed: {res.stderr.strip()[:300]}")
        print(f"uploaded {dest}", flush=True)
    job_id = jobs.submit_job(command, run_cli)
    print(f"job {job_id} submitted ({JOB2_NAME}); cancel: hf jobs cancel {job_id}", flush=True)
    return 0


def submit_job1(args: argparse.Namespace, run_cli: jobs.Runner = jobs.run_cli) -> int:
    jobs.check_bucket(args.bucket)
    requests_path = vllm_jobs.require_uploadable(args.requests)
    command = job1_command(bucket=args.bucket, timeout=args.timeout, submit=args.submit)
    ceiling = jobs.parse_duration(args.timeout) * vllm_jobs.DOLLARS_PER_HOUR[FLAVOR] / 3600
    print(f"#21C1 Job 1 ({JOB1_NAME}): {FLAVOR} <= {args.timeout} (${ceiling:.2f} max)", flush=True)
    if not args.submit:
        print("# Dry run: nothing uploaded or submitted.")
        print(shlex.join(command))
        return 0
    dirty = jobs.tracked_changes()
    if dirty:
        raise SystemExit(f"{len(dirty)} tracked file(s) differ from HEAD: {dirty[:5]}")
    listed = subprocess.run(
        ["git", "ls-files", "--error-unmatch", *JOB_FILES], cwd=REPO_ROOT, capture_output=True
    )
    if listed.returncode != 0:
        raise SystemExit(f"commit all required job files first: {JOB_FILES}")
    record = jobs.require_private_bucket(args.bucket, run_cli)
    size = int(record.get("size") or 0)
    print(f"bucket {record.get('id', args.bucket)}: private ({size / 1e9:.2f} GB)", flush=True)
    if size > MAX_BUCKET_BYTES_BEFORE_STAGING:
        raise SystemExit(f"bucket size {size / 1e9:.2f} GB exceeds 67 GB headroom guard")
    stage = args.stage_dir / "21c1_job1"
    stage.mkdir(parents=True, exist_ok=True)
    archive = stage / jobs.CODE_ARCHIVE_NAME
    jobs.build_checkout_archive(archive)
    mount = jobs.OUTPUT_MOUNT
    plan = {
        "stock_model": jobs.MODEL_ID,
        "stock_revision": jobs.MODEL_REVISION,
        "arm_b_master": f"{mount}/{ARM_B_MASTER_BUCKET}",
        "arm_b_snapped": f"{mount}/{ARM_B_SNAPPED_BUCKET}",
        "clip_factors": f"{mount}/{CLIP_FACTORS_BUCKET}",
        "requests": f"{WORK_DIR}_io/requests.jsonl",
    }
    plan_file = stage / "plan.json"
    plan_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
    for local, name in (
        (archive, jobs.CODE_ARCHIVE_NAME),
        (requests_path, "requests.jsonl"),
        (plan_file, "plan.json"),
    ):
        dest = jobs.bucket_uri(args.bucket, f"{REMOTE_ROOT}/_inputs/job1/{name}")
        res = run_cli(["hf", "buckets", "cp", str(local), dest])
        if res.returncode != 0:
            raise SystemExit(f"upload to {dest} failed: {res.stderr.strip()[:300]}")
        print(f"uploaded {dest}", flush=True)
    job_id = jobs.submit_job(command, run_cli)
    print(f"job {job_id} submitted ({JOB1_NAME}); cancel: hf jobs cancel {job_id}", flush=True)
    return 0


def score_pilot30(
    bf16_jsonl: Path,
    marlin_jsonl: Path,
    report_json: Path,
    suites_dir: Path,
) -> dict[str, Any]:
    """Grade the matched 30-item dev_math pilot and compute actual GPU seconds per strict/relaxed correct answer."""
    import grpo_pilot  # noqa: PLC0415
    import unboxed_answer_audit as unboxed  # noqa: PLC0415
    from evaluation import active_math_grader_backend, require_locked_math_grader, score_dev_math  # noqa: PLC0415
    from evaluation.parsing import compute_degenerate_loop_rate  # noqa: PLC0415

    require_locked_math_grader()
    report = json.loads(report_json.read_text(encoding="utf-8"))
    math_suite = {
        str(row["id"]): row
        for row in (
            json.loads(ln)
            for ln in (suites_dir / "dev_math.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    }

    def grade_one(jsonl_path: Path, wall_seconds: float) -> dict[str, Any]:
        raw = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        cleaned = [{**r, "id": str(r["id"]).partition("::")[2]} for r in raw]
        items = [math_suite[str(r["id"])] for r in cleaned]
        graded = score_dev_math(items, cleaned, enforce_size=False)
        by_id = {str(r["id"]): r for r in cleaned}
        n = len(graded["items"])
        strict_ok = relaxed_ok = boxed_ok = trunc_cnt = total_tok = 0
        for item in graded["items"]:
            iid = str(item["id"])
            rec = by_id[iid]
            tok = int(rec["num_tokens"])
            total_tok += tok
            ok_s = bool(item["correct"])
            vf = bool(item["valid_format"])
            tr = bool(rec["truncated"])
            ok_r = ok_s
            if not ok_s and not vf and not tr:
                ok_r = unboxed.relaxed_match(str(rec["text"]), str(math_suite[iid]["answer"])) is not None
            strict_ok += int(ok_s)
            relaxed_ok += int(ok_r)
            boxed_ok += int(vf)
            trunc_cnt += int(tr)
        loop = compute_degenerate_loop_rate([r.get("token_ids") or [] for r in raw])
        return {
            "n": n,
            "generation_wall_clock_seconds": wall_seconds,
            "total_completion_tokens": total_tok,
            "mean_tokens": total_tok / n if n else None,
            "measured_tokens_per_second": round(total_tok / wall_seconds, 2) if wall_seconds > 0 else None,
            "strict_correct": strict_ok,
            "strict_accuracy": strict_ok / n if n else None,
            "relaxed_correct": relaxed_ok,
            "relaxed_accuracy": relaxed_ok / n if n else None,
            "boxed_valid_rate": boxed_ok / n if n else None,
            "truncation_rate": trunc_cnt / n if n else None,
            "pooled_tokens_per_correct_strict": total_tok / strict_ok if strict_ok else float("inf"),
            "pooled_tokens_per_correct_relaxed": total_tok / relaxed_ok if relaxed_ok else float("inf"),
            "gpu_seconds_per_strict_correct": round(wall_seconds / strict_ok, 3) if strict_ok else float("inf"),
            "gpu_seconds_per_relaxed_correct": round(wall_seconds / relaxed_ok, 3) if relaxed_ok else float("inf"),
            "stutters": sum(grpo_pilot.opens_thought_twice(str(r.get("text") or "")) for r in raw),
            "collapsed": sum(grpo_pilot.is_collapsed(str(r.get("text") or "")) for r in raw),
            "degenerate_loop_rate": loop["degenerate_loop_rate"],
            "duplicate_model_header_rows": sum(MODEL_TURN_HEADER in str(r.get("text") or "") for r in raw),
        }

    bf16_sec = float(report["served"]["stock_bf16"]["served"]["pilot30"]["generation_wall_clock_seconds"])
    marlin_sec = float(report["served"]["arm_b_marlin"]["served"]["pilot30"]["generation_wall_clock_seconds"])
    bf16_m = grade_one(bf16_jsonl, bf16_sec)
    marlin_m = grade_one(marlin_jsonl, marlin_sec)
    strict_speedup = (
        round(bf16_m["gpu_seconds_per_strict_correct"] / marlin_m["gpu_seconds_per_strict_correct"], 3)
        if marlin_m["strict_correct"] and bf16_m["strict_correct"]
        else None
    )
    relaxed_speedup = (
        round(bf16_m["gpu_seconds_per_relaxed_correct"] / marlin_m["gpu_seconds_per_relaxed_correct"], 3)
        if marlin_m["relaxed_correct"] and bf16_m["relaxed_correct"]
        else None
    )
    return {
        "note": "Small 30-item matched dev_math pilot check (seed 0, concurrency=32, rtx-pro-6000) — NOT a full multi-baseline serving benchmark.",
        "math_grader_backend": active_math_grader_backend(),
        "pilot30_meta": report.get("pilot30_meta"),
        "stock_bf16": bf16_m,
        "arm_b_marlin": marlin_m,
        "gpu_seconds_per_correct_speedup": {
            "strict_bf16_over_marlin": strict_speedup,
            "relaxed_bf16_over_marlin": relaxed_speedup,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    s1 = commands.add_parser("submit-job1")
    s1.add_argument("--bucket", required=True)
    s1.add_argument("--requests", type=Path, required=True)
    s1.add_argument("--timeout", default="25m")
    s1.add_argument("--submit", action="store_true")
    s1.add_argument("--stage-dir", type=Path, default=jobs.DEFAULT_STAGE)

    s2 = commands.add_parser("submit-job2")
    s2.add_argument("--bucket", required=True)
    s2.add_argument("--requests", type=Path, required=True)
    s2.add_argument("--timeout", default="35m")
    s2.add_argument("--submit", action="store_true")
    s2.add_argument("--stage-dir", type=Path, default=jobs.DEFAULT_STAGE)

    r1 = commands.add_parser("run-job1")
    r1.add_argument("--plan", type=Path, required=True)
    r1.add_argument("--out-dir", type=Path, required=True)
    r1.add_argument("--publish-dir", type=Path, required=True)

    r2 = commands.add_parser("run-job2")
    r2.add_argument("--plan", type=Path, required=True)
    r2.add_argument("--out-dir", type=Path, required=True)
    r2.add_argument("--publish-dir", type=Path, required=True)

    pg = commands.add_parser("pregate-humming")
    pg.add_argument("--master", type=Path, required=True)
    pg.add_argument("--moments", type=Path, required=True)
    pg.add_argument("--inspect-out", type=Path, required=True)
    pg.add_argument("--out", type=Path, required=True)

    pi = commands.add_parser("pack-int3")
    pi.add_argument("--mode", required=True, choices=("sym7_stock", "5d_signed8", "5c_nosmooth", "mixed_w3_w4_b1"))
    pi.add_argument("--master", type=Path, required=True)
    pi.add_argument("--moments", type=Path, default=None)
    pi.add_argument("--clip-factors", type=Path, default=None)
    pi.add_argument("--exploratory-quantizer", type=Path, default=None)
    pi.add_argument("--snapped-out-dir", type=Path, required=True)
    pi.add_argument("--packed-out-dir", type=Path, required=True)
    pi.add_argument("--out", type=Path, required=True)

    ih = commands.add_parser("inspect-humming")
    ih.add_argument("--out", type=Path, required=True)

    pm = commands.add_parser("pack-arm-b-marlin")
    pm.add_argument("--master", type=Path, required=True)
    pm.add_argument("--snapped", type=Path, required=True)
    pm.add_argument("--clip-factors", type=Path, required=True)
    pm.add_argument("--exploratory-quantizer", type=Path, required=True)
    pm.add_argument("--out-dir", type=Path, required=True)
    pm.add_argument("--out", type=Path, required=True)

    sc = commands.add_parser("serve-check")
    sc.add_argument("--model", type=Path, required=True)
    sc.add_argument("--prompts", type=Path, required=True)
    sc.add_argument("--out", type=Path, required=True)
    sc.add_argument("--pilot30-out", type=Path, default=None)
    sc.add_argument("--max-num-seqs", type=int, default=None)
    sc.add_argument("--skip-parity", action="store_true")

    sp = commands.add_parser("score-pilot30")
    sp.add_argument("--bf16", type=Path, required=True)
    sp.add_argument("--marlin", type=Path, required=True)
    sp.add_argument("--report", type=Path, required=True)
    sp.add_argument("--suites-dir", type=Path, required=True)
    sp.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "submit-job1":
        return submit_job1(args)
    if args.command == "submit-job2":
        return submit_job2(args)
    if args.command == "run-job1":
        return run_job1(args)
    if args.command == "run-job2":
        return run_job2(args)
    if args.command == "pregate-humming":
        return pregate_humming(args)
    if args.command == "pack-int3":
        return pack_int3_candidate(args)
    if args.command == "inspect-humming":
        return inspect_humming(args)
    if args.command == "pack-arm-b-marlin":
        return pack_arm_b_marlin(args)
    if args.command == "serve-check":
        return serve_check(args)
    if args.command == "score-pilot30":
        scored = score_pilot30(args.bf16, args.marlin, args.report, args.suites_dir)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(scored, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(scored, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
