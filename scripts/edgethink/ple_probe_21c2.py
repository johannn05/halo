"""Prompt #21C2: native Per-Layer Embedding (PLE) compression feasibility in unmodified vLLM 0.32.

    python scripts/edgethink/ple_probe_21c2.py submit --bucket johannn05/edgethink-runs --mode int8
    python scripts/edgethink/ple_probe_21c2.py submit --bucket johannn05/edgethink-runs --mode int8 --submit
    python scripts/edgethink/ple_probe_21c2.py score --completions logs/21c2/int8/completions_screen.jsonl \
        --out logs/21c2/int8/screen_scores.json

Strictly isolates ``model.language_model.embed_tokens_per_layer.weight`` ([262144, 10752], 5.64 GB BF16):
all 258 decoder linears and ``embed_tokens`` (tied ``lm_head``) stay untouched in stock BF16. Runs inside
unmodified ``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` with zero pip installs, zero vLLM patches,
and zero checkpoints uploaded to the HF bucket (results/logs only under ``deploy_21c2/``).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import inspect
import json
import math
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import hf_jobs_probe_sync as jobs  # noqa: E402
import hf_jobs_vllm as vllm_jobs  # noqa: E402
import modal_train_eval as modal_eval  # noqa: E402
import packed_probe  # noqa: E402

MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"
REMOTE_ROOT = "deploy_21c2"
WORK_DIR = "/tmp/ple_21c2"
FLAVOR = "rtx-pro-6000"
MODES = ("int8", "int4")
MAX_TIMEOUT_MINUTES = 30
DEFAULT_TIMEOUT = "30m"
PLE_MODULE_PATH = "model.language_model.embed_tokens_per_layer"
PLE_WEIGHT_KEY = f"{PLE_MODULE_PATH}.weight"
EMBED_TOKENS_KEY = "model.language_model.embed_tokens.weight"
STOCK_PLE_BYTES = 262144 * 10752 * 2  # 5,637,144,576 bytes in BF16
NUM_DECODER_LAYERS = 42
LATENCY_MAX_TOKENS = 256
LATENCY_PROMPTS_COUNT = 4
SCREEN_SUITES = ("dev_math", "mmlu_pro_non_math")
EXPECTED_SCREEN_COUNTS = {"dev_math": 150, "mmlu_pro_non_math": 240}
STEM_SUBJECTS = ("engineering", "chemistry", "physics")
MODEL_TURN_HEADER = "<|turn>model\n"
MIN_RESIDENT_DROP_GIB = {"int8": 2.0, "int4": 3.0}
MIN_PARITY_TOP1 = 0.97
MAX_SYNTHETIC_EMBED_DIFF = 0.25
PACK_CHUNK_ROWS = 16384
SERVE_PROBE_TIMEOUT_SECONDS = 480
INSPECT_TIMEOUT_SECONDS = 120
PACK_TIMEOUT_SECONDS = 600
JOB_FILES = (
    "scripts/edgethink/ple_probe_21c2.py",
    "scripts/edgethink/packed_probe.py",
    "scripts/edgethink/modal_train_eval.py",
    "scripts/edgethink/hf_jobs_vllm.py",
    "scripts/edgethink/hf_jobs_probe_sync.py",
    "manifests/gemma4_module_manifest.json",
)

# Candidate compressed-tensors embedding schemes probed live against unmodified vLLM 0.32 in Stage 0.
STAGE0_SCHEME_CANDIDATES: tuple[dict[str, Any], ...] = (
    # INT8 candidates (Stage 1 primary)
    {
        "name": "int8_channel",
        "family": "int8",
        "format": "int-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": None,
            "num_bits": 8, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "channel", "symmetric": True, "type": "int", "zp_dtype": None,
        },
    },
    {
        "name": "int8_group128",
        "family": "int8",
        "format": "int-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": 128,
            "num_bits": 8, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "group", "symmetric": True, "type": "int", "zp_dtype": None,
        },
    },
    {
        "name": "int8_group64",
        "family": "int8",
        "format": "int-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": 64,
            "num_bits": 8, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "group", "symmetric": True, "type": "int", "zp_dtype": None,
        },
    },
    {
        "name": "int8_naive_channel",
        "family": "int8",
        "format": "naive-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": None,
            "num_bits": 8, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "channel", "symmetric": True, "type": "int", "zp_dtype": None,
        },
    },
    {
        "name": "int8_pack_g128",
        "family": "int8",
        "format": "pack-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": 128,
            "num_bits": 8, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "group", "symmetric": True, "type": "int", "zp_dtype": None,
        },
    },
    {
        "name": "int8_channel_asym",
        "family": "int8",
        "format": "int-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": None,
            "num_bits": 8, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "channel", "symmetric": False, "type": "int", "zp_dtype": None,
        },
    },
    # FP8 fallback candidates (Stage 1 fallback if INT8 unsupported)
    {
        "name": "fp8_channel",
        "family": "int8",
        "format": "float-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": None,
            "num_bits": 8, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "channel", "symmetric": True, "type": "float", "zp_dtype": None,
        },
    },
    {
        "name": "fp8_tensor",
        "family": "int8",
        "format": "float-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": None,
            "num_bits": 8, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "tensor", "symmetric": True, "type": "float", "zp_dtype": None,
        },
    },
    # INT4 candidates (probed in Stage 0 to gate Stage 2 / Job 2)
    {
        "name": "int4_pack_g128",
        "family": "int4",
        "format": "pack-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": 128,
            "num_bits": 4, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "group", "symmetric": True, "type": "int", "zp_dtype": None,
        },
    },
    {
        "name": "int4_pack_g64",
        "family": "int4",
        "format": "pack-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": 64,
            "num_bits": 4, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "group", "symmetric": True, "type": "int", "zp_dtype": None,
        },
    },
    {
        "name": "int4_pack_g32",
        "family": "int4",
        "format": "pack-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": 32,
            "num_bits": 4, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "group", "symmetric": True, "type": "int", "zp_dtype": None,
        },
    },
    {
        "name": "int4_pack_channel",
        "family": "int4",
        "format": "pack-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": None,
            "num_bits": 4, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "channel", "symmetric": True, "type": "int", "zp_dtype": None,
        },
    },
    {
        "name": "int4_int_g128",
        "family": "int4",
        "format": "int-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": 128,
            "num_bits": 4, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "group", "symmetric": True, "type": "int", "zp_dtype": None,
        },
    },
    {
        "name": "int4_pack_asym_g128",
        "family": "int4",
        "format": "pack-quantized",
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": 128,
            "num_bits": 4, "observer": "minmax", "observer_kwargs": {}, "scale_dtype": None,
            "strategy": "group", "symmetric": False, "type": "int", "zp_dtype": None,
        },
    },
)

PLE_TARGET_VARIANTS: tuple[tuple[str, list[str]], ...] = (
    ("regex_ple", [r"re:.*embed_tokens_per_layer$"]),
    ("embedding_class", ["Embedding"]),
    ("vocab_parallel_embedding_class", ["VocabParallelEmbedding"]),
)


# ---------------------------------------------------------------------------
# Pure CPU helpers (manifest ignore list, config builder, quantization math)
# ---------------------------------------------------------------------------


def ple_only_ignore_list(modules: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every linear and embedding EXCEPT ``model.language_model.embed_tokens_per_layer``.

    Includes all 258 decoder linears (plus vLLM's fused ``qkv_proj`` and ``gate_up_proj`` names),
    ``embed_tokens``, ``lm_head``, vision/audio towers, and per-layer projections under every prefix
    variant vLLM or the checkpoint may assign.
    """
    names: set[str] = set()
    for module in modules:
        path = module["path"]
        if path == PLE_MODULE_PATH:
            continue
        if module["class_name"] not in ("Linear", "Gemma4TextScaledWordEmbedding"):
            continue
        bare = path.removeprefix("model.")
        names |= {path, bare}
        if bare.startswith("language_model."):
            names.add("language_model.model." + bare.removeprefix("language_model."))
        if path == "lm_head":
            names |= {"model.lm_head", "language_model.lm_head"}
    # Explicitly add vLLM's fused decoder linear names so no decoder projection can ever match.
    for idx in range(NUM_DECODER_LAYERS):
        for suffix in (f"layers.{idx}.self_attn.qkv_proj", f"layers.{idx}.mlp.gate_up_proj"):
            names |= {
                f"model.language_model.{suffix}",
                f"language_model.{suffix}",
                f"language_model.model.{suffix}",
            }
    # Never allow PLE itself in ignore.
    ple_variants = {
        PLE_MODULE_PATH,
        PLE_MODULE_PATH.removeprefix("model."),
        "language_model.model.embed_tokens_per_layer",
    }
    names -= ple_variants
    return sorted(names)


def build_ple_quantization_config(
    scheme: Mapping[str, Any],
    ignore: Sequence[str],
    *,
    targets: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Build a ``compressed-tensors`` ``quantization_config`` targeting ONLY ``embed_tokens_per_layer``."""
    fmt = str(scheme["format"])
    group_targets = list(targets) if targets is not None else [r"re:.*embed_tokens_per_layer$"]
    return {
        "quant_method": "compressed-tensors",
        "format": fmt,
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": group_targets,
                "weights": dict(scheme["weights"]),
                "input_activations": None,
                "output_activations": None,
                "format": fmt,
            }
        },
        "ignore": list(ignore),
        "kv_cache_scheme": None,
        "global_compression_ratio": None,
    }


def quantize_embedding_tensor(
    weight: torch.Tensor,
    scheme: Mapping[str, Any],
    *,
    scale_dtype: torch.dtype = torch.bfloat16,
    scale_ndim: int = 2,
    pack_fn: Optional[Any] = None,
    weight_param_name: str = "weight",
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Quantize a 2D embedding weight ``[vocab, dim]`` according to ``scheme``.

    Returns ``(tensors_by_suffix, dequantized_bf16)`` where suffixes are e.g. ``weight`` + ``weight_scale``
    (or ``weight_packed`` + ``weight_scale`` + ``weight_shape`` for ``pack-quantized``).
    """
    if weight.ndim != 2:
        raise ValueError(f"expected 2D embedding weight, got {tuple(weight.shape)}")
    vocab, dim = weight.shape
    w_cfg = scheme["weights"]
    w_type = str(w_cfg["type"])
    num_bits = int(w_cfg["num_bits"])
    strategy = str(w_cfg["strategy"])
    symmetric = bool(w_cfg["symmetric"])
    group_size = w_cfg.get("group_size")
    fmt = str(scheme["format"])
    wf = weight.detach().to(torch.float32)

    if w_type == "float" and num_bits == 8:
        fp8_dtype = torch.float8_e4m3fn
        fmax = float(torch.finfo(fp8_dtype).max)
        if strategy == "channel":
            amax = wf.abs().amax(dim=1, keepdim=True)
            scale = (amax / fmax).clamp_min(1e-12)
            q = (wf / scale).clamp(-fmax, fmax).to(fp8_dtype)
            stored_scale = scale.to(scale_dtype)
            deq = (q.to(torch.float32) * stored_scale.to(torch.float32)).to(torch.bfloat16)
            if scale_ndim == 1:
                stored_scale = stored_scale.squeeze(-1)
        elif strategy == "tensor":
            amax = wf.abs().amax()
            scale = (amax / fmax).clamp_min(1e-12).reshape(1)
            q = (wf / scale).clamp(-fmax, fmax).to(fp8_dtype)
            stored_scale = scale.to(scale_dtype)
            if scale_ndim == 2:
                stored_scale = stored_scale.reshape(1, 1)
            elif scale_ndim == 0:
                stored_scale = stored_scale.reshape(())
            deq = (q.to(torch.float32) * stored_scale.to(torch.float32)).to(torch.bfloat16)
        else:
            raise ValueError(f"unsupported FP8 embedding strategy {strategy!r}")
        return {weight_param_name: q, "weight_scale": stored_scale}, deq

    if w_type != "int":
        raise ValueError(f"unsupported weight type {w_type!r}")

    if not symmetric:
        q_min, q_max = 0, (1 << num_bits) - 1
    else:
        q_max = (1 << (num_bits - 1)) - 1
        q_min = -q_max  # symmetric [-127, 127] for int8, [-7, 7] for int4

    if strategy == "channel":
        grouped = wf.unsqueeze(1)  # [vocab, 1, dim]
        effective_g = dim
    elif strategy == "group":
        if not group_size or dim % int(group_size) != 0:
            raise ValueError(f"dim {dim} is not divisible by group_size {group_size}")
        effective_g = int(group_size)
        grouped = wf.view(vocab, dim // effective_g, effective_g)
    else:
        raise ValueError(f"unsupported INT embedding strategy {strategy!r}")

    zp_tensor: Optional[torch.Tensor] = None
    if symmetric:
        amax = grouped.abs().amax(dim=-1, keepdim=True)
        scale = (amax / float(q_max)).clamp_min(1e-8)
        stored_scale = scale.squeeze(-1).to(scale_dtype)
        s_eff = stored_scale.to(torch.float32).unsqueeze(-1)
        codes = torch.round(grouped / s_eff).clamp(q_min, q_max).to(torch.int8)
        deq = (codes.to(torch.float32) * s_eff).view(vocab, dim).to(torch.bfloat16)
    else:
        lo = grouped.amin(dim=-1, keepdim=True).clamp_max(0.0)
        hi = grouped.amax(dim=-1, keepdim=True).clamp_min(0.0)
        scale = ((hi - lo) / float(q_max - q_min)).clamp_min(1e-8)
        stored_scale = scale.squeeze(-1).to(scale_dtype)
        s_eff = stored_scale.to(torch.float32).unsqueeze(-1)
        zp = torch.round(-lo / s_eff).clamp(q_min, q_max).to(torch.int8)
        codes = torch.round(grouped / s_eff + zp.to(torch.float32)).clamp(q_min, q_max).to(torch.int8)
        deq = ((codes.to(torch.float32) - zp.to(torch.float32)) * s_eff).view(vocab, dim).to(torch.bfloat16)
        zp_tensor = zp.squeeze(-1)

    codes_2d = codes.view(vocab, dim)
    if scale_ndim == 1 and stored_scale.ndim == 2 and stored_scale.shape[1] == 1:
        stored_scale = stored_scale.squeeze(-1)

    if fmt == "pack-quantized" or weight_param_name == "weight_packed":
        if pack_fn is None:
            pack_fn = _pack_int32_fallback
        # compressed-tensors pack_to_int32 adds (1 << (num_bits - 1)) for signed int8 codes;
        # for unsigned asymmetric [0..q_max], shift down by offset first so pack_to_int32 stores raw unsigned codes.
        to_pack = codes_2d if symmetric else (codes_2d.to(torch.int16) - (1 << (num_bits - 1))).to(torch.int8)
        packed = pack_fn(to_pack, num_bits)
        out: dict[str, torch.Tensor] = {
            "weight_packed": packed,
            "weight_scale": stored_scale,
            "weight_shape": torch.tensor([vocab, dim], dtype=torch.int64),
        }
        if zp_tensor is not None:
            zp_signed = (zp_tensor.to(torch.int16) - (1 << (num_bits - 1))).to(torch.int8)
            out["weight_zero_point"] = pack_fn(zp_signed, num_bits, packed_dim=0)
        return out, deq

    out = {weight_param_name: codes_2d, "weight_scale": stored_scale}
    if zp_tensor is not None:
        out["weight_zero_point"] = zp_tensor
    return out, deq


def _pack_int32_fallback(value: torch.Tensor, num_bits: int, packed_dim: int = 1) -> torch.Tensor:
    """CPU reference matching ``compressed_tensors`` ``pack_to_int32`` (``32 // num_bits`` codes per int32)."""
    if value.dtype is not torch.int8:
        raise ValueError("value must be int8")
    offset = 1 << (num_bits - 1)
    unsigned = (value.to(torch.int64) + offset) & ((1 << num_bits) - 1)
    factor = 32 // num_bits
    if packed_dim == 0:
        unsigned = unsigned.transpose(0, 1)
    rows, cols = unsigned.shape
    pad_len = (-cols) % factor
    if pad_len:
        unsigned = F.pad(unsigned, (0, pad_len))
    grouped = unsigned.view(rows, -1, factor)
    shifts = torch.arange(factor, device=value.device, dtype=torch.int64) * num_bits
    words = (grouped << shifts).sum(dim=2)
    packed = torch.where(words >= (1 << 31), words - (1 << 32), words).to(torch.int32)
    if packed_dim == 0:
        packed = packed.transpose(0, 1).contiguous()
    return packed


def filter_screen_requests(requests: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Select the exact 390 frozen seed-0 behavioral screen prompts (150 dev_math + 240 mmlu_pro_non_math)."""
    out = [
        dict(row)
        for row in requests
        if str(row["id"]).startswith(tuple(f"{suite}::" for suite in SCREEN_SUITES))
    ]
    counts = {s: sum(1 for r in out if str(r["id"]).startswith(f"{s}::")) for s in SCREEN_SUITES}
    if counts != EXPECTED_SCREEN_COUNTS:
        raise ValueError(f"expected {EXPECTED_SCREEN_COUNTS} screen prompts, got {counts}")
    return out


def latency_prompts(requests: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """First prompt of each of the 4 suites (4 deterministic prompts for concurrency-1 latency)."""
    chosen: list[dict[str, Any]] = []
    for suite in packed_probe.SUITES:
        rows = [dict(row) for row in requests if str(row["id"]).startswith(f"{suite}::")]
        if rows:
            chosen.append(rows[0])
    return chosen[:LATENCY_PROMPTS_COUNT]


def evaluate_int8_gates(report: Mapping[str, Any]) -> dict[str, Any]:
    """Check the four Stage 2 (Job 2 INT4) entry gates from Job 1's report."""
    stage0 = report.get("stage0") or {}
    stage1 = report.get("stage1") or {}
    served_bf16 = (stage1.get("served") or {}).get("stock_bf16") or {}
    served_ple = (stage1.get("served") or {}).get("ple_quant") or {}
    parity = served_ple.get("parity_against_stock_bf16") or {}
    bf16_gib = served_bf16.get("weights_gib")
    ple_gib = served_ple.get("weights_gib")
    vram_drop = (bf16_gib - ple_gib) if (bf16_gib is not None and ple_gib is not None) else None
    g1_vram = bool(
        served_ple.get("returncode") == 0
        and stage1.get("ple_kept_quantized_in_vram")
        and vram_drop is not None
        and vram_drop >= MIN_RESIDENT_DROP_GIB["int8"]
    )
    top1 = parity.get("top1_agreement")
    g2_parity = bool(top1 is not None and top1 >= MIN_PARITY_TOP1 and not parity.get("has_non_finite"))
    screen_summary = stage1.get("behavioral_screen") or {}
    g3_screen_ran = bool(screen_summary.get("passed"))
    g4_int4_supported = bool(stage0.get("best_int4_scheme"))
    return {
        "gate1_resident_vram_drop_ge_2gib": g1_vram,
        "resident_vram_drop_gib": round(vram_drop, 4) if vram_drop is not None else None,
        "gate2_parity_top1_ge_97pct": g2_parity,
        "parity_top1": top1,
        "gate3_behavioral_screen_completed": g3_screen_ran,
        "gate4_stage0_int4_supported": g4_int4_supported,
        "ready_for_job2_pending_score_review": bool(g1_vram and g2_parity and g3_screen_ran and g4_int4_supported),
    }


# ---------------------------------------------------------------------------
# Stage 0: live vLLM 0.32 embedding quantization inspection (inside GPU job)
# ---------------------------------------------------------------------------


def _source_snippet(path: Path, start_line: int, end_line: int) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    lo = max(1, start_line)
    hi = min(len(lines), end_line)
    return "\n".join(f"{idx:5d}| {lines[idx - 1]}" for idx in range(lo, hi + 1))


def _dtype_from_str(name: str) -> torch.dtype:
    table = {
        "torch.bfloat16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "torch.float16": torch.float16,
        "float16": torch.float16,
        "torch.float32": torch.float32,
        "float32": torch.float32,
        "torch.int8": torch.int8,
        "int8": torch.int8,
        "torch.uint8": torch.uint8,
        "uint8": torch.uint8,
        "torch.int32": torch.int32,
        "int32": torch.int32,
        "torch.int64": torch.int64,
        "int64": torch.int64,
        "torch.float8_e4m3fn": torch.float8_e4m3fn,
        "float8_e4m3fn": torch.float8_e4m3fn,
    }
    if name not in table:
        raise ValueError(f"unknown dtype {name!r}")
    return table[name]


def inspect_stage0(args: argparse.Namespace) -> int:
    """Inspect vLLM 0.32 compressed-tensors embedding code + run synthetic GPU verification of schemes."""
    import compressed_tensors  # noqa: PLC0415
    import vllm  # noqa: PLC0415
    from vllm.config import VllmConfig, set_current_vllm_config  # noqa: PLC0415
    from vllm.distributed.parallel_state import (  # noqa: PLC0415
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.linear import ColumnParallelLinear  # noqa: PLC0415
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: PLC0415
        CompressedTensorsConfig,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (  # noqa: PLC0415
        UnquantizedEmbeddingMethod,
        VocabParallelEmbedding,
    )

    vllm_root = Path(vllm.__file__).resolve().parent
    ct_file = vllm_root / "model_executor" / "layers" / "quantization" / "compressed_tensors" / "compressed_tensors.py"
    gemma4_file = vllm_root / "model_executor" / "models" / "gemma4.py"
    gemma4_mm_file = vllm_root / "model_executor" / "models" / "gemma4_mm.py"

    dump_lines: list[str] = [
        f"vllm=={vllm.__version__}  compressed_tensors=={compressed_tensors.__version__}  torch=={torch.__version__}",
        f"cuda_available={torch.cuda.is_available()}  device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}",
        "",
        "=== 1. CompressedTensorsConfig (compressed_tensors.py lines 155-320) ===",
        _source_snippet(ct_file, 155, 320),
    ]

    # Discover every file under vllm/.../compressed_tensors/ that defines embedding methods/schemes.
    ct_dir = ct_file.parent
    dump_lines.append("\n=== 2. Files under vllm compressed_tensors/ ===")
    for py in sorted(ct_dir.rglob("*.py")):
        rel = py.relative_to(vllm_root)
        text = py.read_text(encoding="utf-8", errors="replace")
        if re.search(r"Embedding|def embedding\b|VocabParallel", text):
            dump_lines.append(f"\n--- {rel} ---")
            dump_lines.append(_source_snippet(py, 1, min(400, len(text.splitlines()))))

    dump_lines.append("\n=== 3. gemma4.py around embed_tokens_per_layer & hf_to_vllm_mapper ===")
    if gemma4_file.exists():
        g4_lines = gemma4_file.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(g4_lines, 1):
            if any(tok in line for tok in ("embed_tokens_per_layer", "hf_to_vllm_mapper", "def load_weights")):
                dump_lines.append(f"\n--- gemma4.py around line {idx} ---")
                dump_lines.append(_source_snippet(gemma4_file, idx - 5, idx + 35))
    if gemma4_mm_file.exists():
        g4mm_lines = gemma4_mm_file.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(g4mm_lines, 1):
            if "hf_to_vllm_mapper" in line:
                dump_lines.append(f"\n--- gemma4_mm.py around line {idx} ---")
                dump_lines.append(_source_snippet(gemma4_mm_file, idx - 3, idx + 30))

    # Flush static source code dump BEFORE initializing GPU/distributed state so it is always preserved.
    Path(args.txt_out).write_text("\n".join(dump_lines) + "\n", encoding="utf-8")

    # Initialize single-rank vLLM config + parallel state so we can instantiate real VocabParallelEmbedding on GPU.
    dist_file = Path(tempfile.mkdtemp(prefix="vllm_stage0_")) / "dist_init"
    vllm_cfg = VllmConfig()
    probe_results: list[dict[str, Any]] = []
    seen_method_classes: dict[str, type] = {}

    with set_current_vllm_config(vllm_cfg):
        init_distributed_environment(
            world_size=1, rank=0, distributed_init_method=f"file://{dist_file}", local_rank=0, backend="nccl"
        )
        initialize_model_parallel(tensor_model_parallel_size=1)
        try:
            pack_fn = None
            try:
                pack_fn = packed_probe._packer()[0]
            except Exception:
                pack_fn = _pack_int32_fallback

            modules = json.loads(MODULE_MANIFEST.read_text(encoding="utf-8"))["modules"]
            ignore = ple_only_ignore_list(modules)
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

            torch.manual_seed(0)
            synth_w = (torch.randn((256, 256), dtype=torch.float32, device=device) * 0.05).to(torch.bfloat16)
            synth_bf16_bytes = synth_w.numel() * synth_w.element_size()
            probe_ids = torch.tensor([0, 7, 63, 127, 255], dtype=torch.long, device=device)

            dump_lines.append("\n=== 4. Live GPU Synthetic Scheme Probes ===")
            for scheme in STAGE0_SCHEME_CANDIDATES:
                entry: dict[str, Any] = {
                    "name": scheme["name"],
                    "family": scheme["family"],
                    "format": scheme["format"],
                    "weights": scheme["weights"],
                    "accepted": False,
                    "keeps_quantized_in_vram": False,
                    "numerical_passed": False,
                    "isolation_passed": False,
                    "attempts": [],
                }
                for target_label, targets in PLE_TARGET_VARIANTS:
                    attempt: dict[str, Any] = {"target_label": target_label, "targets": targets}
                    try:
                        qcfg_dict = build_ple_quantization_config(scheme, ignore, targets=targets)
                        qcfg = CompressedTensorsConfig.from_config(qcfg_dict)

                        # Test PLE layer
                        ple_layer = VocabParallelEmbedding(
                            num_embeddings=256,
                            embedding_dim=256,
                            params_dtype=torch.bfloat16,
                            quant_config=qcfg,
                            prefix="language_model.model.embed_tokens_per_layer",
                        ).to(device)
                        qm = ple_layer.quant_method
                        qm_name = type(qm).__name__
                        attempt["quant_method"] = qm_name
                        seen_method_classes[qm_name] = type(qm)

                        if isinstance(qm, UnquantizedEmbeddingMethod):
                            attempt["status"] = "fell_back_to_unquantized"
                            entry["attempts"].append(attempt)
                            continue

                        # Isolation checks: embed_tokens and a decoder linear must stay unquantized!
                        emb_layer = VocabParallelEmbedding(
                            num_embeddings=256,
                            embedding_dim=256,
                            params_dtype=torch.bfloat16,
                            quant_config=qcfg,
                            prefix="language_model.model.embed_tokens",
                        )
                        lin_layer = ColumnParallelLinear(
                            input_size=256,
                            output_size=256,
                            bias=False,
                            params_dtype=torch.bfloat16,
                            quant_config=qcfg,
                            prefix="language_model.model.layers.0.mlp.gate_up_proj",
                        )
                        emb_qm = type(emb_layer.quant_method).__name__
                        lin_qm = type(lin_layer.quant_method).__name__
                        attempt["embed_tokens_quant_method"] = emb_qm
                        attempt["decoder_linear_quant_method"] = lin_qm
                        isolation_ok = (emb_qm == "UnquantizedEmbeddingMethod") and ("Unquantized" in lin_qm)
                        attempt["isolation_passed"] = isolation_ok

                        # Record parameters created by create_weights BEFORE loading.
                        params_before = {
                            k: {"shape": list(p.shape), "dtype": str(p.dtype), "bytes": int(p.numel() * p.element_size())}
                            for k, p in ple_layer.named_parameters()
                        }
                        attempt["params_before_load"] = params_before

                        # Determine expected scale dtype/ndim and weight param name from created params.
                        scale_param = dict(ple_layer.named_parameters()).get("weight_scale")
                        scale_dtype = scale_param.dtype if scale_param is not None else torch.bfloat16
                        scale_ndim = scale_param.ndim if scale_param is not None else 2
                        w_param_name = "weight_packed" if "weight_packed" in params_before else "weight"

                        quant_tensors, ref_deq = quantize_embedding_tensor(
                            synth_w,
                            scheme,
                            scale_dtype=scale_dtype,
                            scale_ndim=scale_ndim,
                            pack_fn=pack_fn,
                            weight_param_name=w_param_name,
                        )
                        # Load tensors through each parameter's own weight_loader (just like vLLM's model loader!).
                        named_params = dict(ple_layer.named_parameters())
                        for pname, qtensor in quant_tensors.items():
                            if pname not in named_params:
                                raise KeyError(f"quantized tensor {pname!r} not in layer params {sorted(named_params)}")
                            param = named_params[pname]
                            loader = getattr(param, "weight_loader", None)
                            if callable(loader):
                                loader(param, qtensor.to(param.device))
                            else:
                                with torch.no_grad():
                                    param.copy_(qtensor.to(param.device))

                        qm.process_weights_after_loading(ple_layer)

                        # Inspect GPU params & buffers AFTER process_weights_after_loading!
                        after_tensors: dict[str, dict[str, Any]] = {}
                        total_after_bytes = 0
                        for k, p in list(ple_layer.named_parameters()) + list(ple_layer.named_buffers()):
                            nbytes = int(p.numel() * p.element_size())
                            after_tensors[k] = {
                                "shape": list(p.shape),
                                "dtype": str(p.dtype),
                                "device": str(p.device),
                                "bytes": nbytes,
                            }
                            total_after_bytes += nbytes
                        attempt["tensors_after_process"] = after_tensors
                        attempt["total_after_bytes"] = total_after_bytes
                        attempt["bf16_reference_bytes"] = synth_bf16_bytes
                        attempt["compression_ratio_vs_bf16"] = round(synth_bf16_bytes / max(total_after_bytes, 1), 3)
                        keeps_quant = total_after_bytes < int(0.75 * synth_bf16_bytes)
                        attempt["keeps_quantized_in_vram"] = keeps_quant

                        # Numerical forward check against reference dequantized F.embedding!
                        with torch.inference_mode():
                            out = ple_layer(probe_ids)
                        expected_out = F.embedding(probe_ids, ref_deq)
                        finite = bool(torch.isfinite(out).all())
                        max_diff = float((out.float() - expected_out.float()).abs().max()) if finite else float("inf")
                        mean_diff = float((out.float() - expected_out.float()).abs().mean()) if finite else float("inf")
                        orig_out = F.embedding(probe_ids, synth_w)
                        orig_mean_diff = float((out.float() - orig_out.float()).abs().mean()) if finite else float("inf")
                        orig_cos = float(
                            F.cosine_similarity(out.float().flatten().unsqueeze(0), orig_out.float().flatten().unsqueeze(0))
                        ) if finite else 0.0
                        num_ok = bool(finite and max_diff < MAX_SYNTHETIC_EMBED_DIFF and orig_cos > 0.98)
                        attempt["forward_check"] = {
                            "finite": finite,
                            "max_abs_diff_vs_ref_deq": max_diff,
                            "mean_abs_diff_vs_ref_deq": mean_diff,
                            "mean_abs_diff_vs_bf16": orig_mean_diff,
                            "cosine_vs_bf16": orig_cos,
                            "passed": num_ok,
                        }
                        attempt["status"] = "ok"
                        attempt["scale_dtype"] = str(scale_dtype)
                        attempt["scale_ndim"] = scale_ndim
                        attempt["weight_param_name"] = w_param_name
                        entry["attempts"].append(attempt)

                        if keeps_quant and num_ok and isolation_ok:
                            entry["accepted"] = True
                            entry["keeps_quantized_in_vram"] = True
                            entry["numerical_passed"] = True
                            entry["isolation_passed"] = True
                            entry["winning_attempt"] = attempt
                            break
                    except Exception as err:
                        attempt["status"] = "error"
                        attempt["error"] = f"{type(err).__name__}: {err}"
                        attempt["traceback"] = traceback.format_exc()[-1200:]
                        entry["attempts"].append(attempt)

                probe_results.append(entry)
                dump_lines.append(
                    f"SCHEME {entry['name']} (family={entry['family']}, fmt={entry['format']}): "
                    f"accepted={entry['accepted']} keeps_quant={entry['keeps_quantized_in_vram']} "
                    f"num_ok={entry['numerical_passed']} iso_ok={entry['isolation_passed']}"
                )
                for att in entry["attempts"]:
                    dump_lines.append(f"  target={att['target_label']}: status={att.get('status')} qm={att.get('quant_method')} err={att.get('error')}")
                    if att.get("tensors_after_process"):
                        dump_lines.append(f"    after={att['tensors_after_process']} ratio={att.get('compression_ratio_vs_bf16')}x")
                    if att.get("forward_check"):
                        dump_lines.append(f"    fwd={att['forward_check']}")
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()

    # Dump full source of every discovered embedding quant method class!
    dump_lines.append("\n=== 5. Discovered Embedding QuantMethod Class Sources ===")
    for cname, cls in sorted(seen_method_classes.items()):
        try:
            src = inspect.getsource(cls)
            src_file = inspect.getsourcefile(cls)
            dump_lines.append(f"\n--- class {cname} ({src_file}) ---\n{src}")
        except Exception as err:
            dump_lines.append(f"\n--- class {cname}: source unavailable ({err!r}) ---")

    best_int8 = next((r for r in probe_results if r["family"] == "int8" and r["accepted"]), None)
    best_int4 = next((r for r in probe_results if r["family"] == "int4" and r["accepted"]), None)
    summary = {
        "vllm_version": vllm.__version__,
        "compressed_tensors_version": compressed_tensors.__version__,
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "best_int8_scheme": best_int8,
        "best_int4_scheme": best_int4,
        "any_quantized_vram_supported": bool(best_int8 or best_int4),
        "verdict": (
            "SUPPORTED_IN_UNMODIFIED_VLLM_0_32"
            if (best_int8 or best_int4)
            else "NOT_SUPPORTED_IN_UNMODIFIED_VLLM_0_32"
        ),
        "probes": probe_results,
    }
    Path(args.txt_out).write_text("\n".join(dump_lines) + "\n", encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "verdict": summary["verdict"],
                "best_int8": best_int8["name"] if best_int8 else None,
                "best_int4": best_int4["name"] if best_int4 else None,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Stage 1/2 Packing: quantize ONLY embed_tokens_per_layer.weight
# ---------------------------------------------------------------------------


def _tensor_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def pack_ple(args: argparse.Namespace) -> int:
    """Pack ONLY ``model.language_model.embed_tokens_per_layer.weight`` into ``args.out_dir``."""
    started = time.monotonic()
    scheme_spec = json.loads(Path(args.scheme_json).read_text(encoding="utf-8"))
    winning = scheme_spec["winning_attempt"]
    scale_dtype = _dtype_from_str(winning["scale_dtype"])
    scale_ndim = int(winning["scale_ndim"])
    w_param_name = str(winning["weight_param_name"])
    targets = list(winning["targets"])

    pack_fn = None
    try:
        pack_fn = packed_probe._packer()[0]
    except Exception:
        pack_fn = _pack_int32_fallback

    stock_dir = Path(args.stock_dir)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    modules = json.loads(MODULE_MANIFEST.read_text(encoding="utf-8"))["modules"]
    decoder_keys = {f"{m['path']}.weight" for m in modules if m["quantized"]}
    ignore = ple_only_ignore_list(modules)
    qcfg = build_ple_quantization_config(scheme_spec, ignore, targets=targets)

    # Locate safetensors shards in stock_dir (handles both single-file and sharded checkpoints).
    index_path = stock_dir / "model.safetensors.index.json"
    st_files = sorted(stock_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"no .safetensors files in {stock_dir}")

    ple_shard: Optional[Path] = None
    for st_file in st_files:
        with safe_open(str(st_file), framework="pt") as handle:
            if PLE_WEIGHT_KEY in handle.keys():
                ple_shard = st_file
                break
    if ple_shard is None:
        raise KeyError(f"{PLE_WEIGHT_KEY} not found in any shard of {stock_dir}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Quantize PLE in row chunks on GPU to keep peak memory small and fast.
    with safe_open(str(ple_shard), framework="pt") as handle:
        ple_slice = handle.get_slice(PLE_WEIGHT_KEY)
        vocab, dim = tuple(ple_slice.get_shape())
        stock_ple_bytes = vocab * dim * 2  # BF16
        # Accumulate chunked quantized tensors on CPU
        accum: dict[str, list[torch.Tensor]] = {}
        sq_err_sum = 0.0
        sq_ref_sum = 0.0
        max_abs_err = 0.0
        # Special case for tensor-wise FP8: compute global amax first.
        is_tensor_strategy = str(scheme_spec["weights"].get("strategy")) == "tensor"
        if is_tensor_strategy:
            full_ple = handle.get_tensor(PLE_WEIGHT_KEY).to(device)
            qtensors, deq = quantize_embedding_tensor(
                full_ple, scheme_spec, scale_dtype=scale_dtype, scale_ndim=scale_ndim,
                pack_fn=pack_fn, weight_param_name=w_param_name,
            )
            diff = (deq.float() - full_ple.float())
            sq_err_sum = float(diff.square().sum())
            sq_ref_sum = float(full_ple.float().square().sum())
            max_abs_err = float(diff.abs().max())
            ple_quant_tensors = {k: v.cpu() for k, v in qtensors.items()}
            del full_ple, deq, diff
        else:
            for start in range(0, vocab, PACK_CHUNK_ROWS):
                end = min(vocab, start + PACK_CHUNK_ROWS)
                chunk = ple_slice[start:end, :].to(device)
                qtensors, deq = quantize_embedding_tensor(
                    chunk, scheme_spec, scale_dtype=scale_dtype, scale_ndim=scale_ndim,
                    pack_fn=pack_fn, weight_param_name=w_param_name,
                )
                diff = deq.float() - chunk.float()
                sq_err_sum += float(diff.square().sum())
                sq_ref_sum += float(chunk.float().square().sum())
                max_abs_err = max(max_abs_err, float(diff.abs().max()))
                for suffix, tensor in qtensors.items():
                    if suffix == "weight_shape":
                        continue
                    accum.setdefault(suffix, []).append(tensor.cpu())
                del chunk, deq, diff
            ple_quant_tensors = {suffix: torch.cat(parts, dim=0) for suffix, parts in accum.items()}
            if "weight_packed" in ple_quant_tensors:
                ple_quant_tensors["weight_shape"] = torch.tensor([vocab, dim], dtype=torch.int64)

    ple_weight_bytes = int(
        ple_quant_tensors[w_param_name].numel() * ple_quant_tensors[w_param_name].element_size()
    )
    ple_meta_bytes = sum(
        int(t.numel() * t.element_size()) for k, t in ple_quant_tensors.items() if k != w_param_name
    )
    ple_total_bytes = ple_weight_bytes + ple_meta_bytes

    # Record stock digests for embed_tokens & all 258 decoder linears, and copy/rewrite shards cleanly.
    stock_embed_sha: Optional[str] = None
    stock_decoder_digests: dict[str, str] = {}
    has_lm_head_stock = False
    new_weight_map: dict[str, str] = {}
    total_written_bytes = 0

    for st_file in st_files:
        if st_file != ple_shard:
            # Hardlink (or copy) untouched shard directly — 0 bytes altered!
            target_shard = out_dir / st_file.name
            try:
                os.link(st_file, target_shard)
            except OSError:
                shutil.copy2(st_file, target_shard)
            with safe_open(str(st_file), framework="pt") as handle:
                for k in handle.keys():
                    new_weight_map[k] = st_file.name
                    if k == EMBED_TOKENS_KEY:
                        stock_embed_sha = _tensor_sha256(handle.get_tensor(k))
                    elif k == "lm_head.weight":
                        has_lm_head_stock = True
                    elif k in decoder_keys:
                        stock_decoder_digests[k] = _tensor_sha256(handle.get_tensor(k))
            total_written_bytes += target_shard.stat().st_size
        else:
            tensors_out: dict[str, torch.Tensor] = {}
            with safe_open(str(st_file), framework="pt") as handle:
                for k in handle.keys():
                    if k == PLE_WEIGHT_KEY:
                        continue
                    t = handle.get_tensor(k)
                    tensors_out[k] = t
                    new_weight_map[k] = st_file.name
                    if k == EMBED_TOKENS_KEY:
                        stock_embed_sha = _tensor_sha256(t)
                    elif k == "lm_head.weight":
                        has_lm_head_stock = True
                    elif k in decoder_keys:
                        stock_decoder_digests[k] = _tensor_sha256(t)
            for suffix, qtensor in ple_quant_tensors.items():
                full_key = f"{PLE_MODULE_PATH}.{suffix}"
                tensors_out[full_key] = qtensor
                new_weight_map[full_key] = st_file.name
            target_shard = out_dir / st_file.name
            save_file(tensors_out, str(target_shard), metadata={"format": "pt"})
            total_written_bytes += target_shard.stat().st_size
            del tensors_out

    # Write updated index if original was sharded.
    if index_path.exists():
        orig_index = json.loads(index_path.read_text(encoding="utf-8"))
        updated_index = {
            "metadata": {**(orig_index.get("metadata") or {}), "total_size": total_written_bytes},
            "weight_map": new_weight_map,
        }
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(updated_index, indent=2) + "\n", encoding="utf-8"
        )

    # Copy auxiliary files and write config.json with quantization_config.
    for aux in stock_dir.iterdir():
        if aux.is_file() and not aux.name.endswith(".safetensors") and aux.name not in (
            "config.json", "model.safetensors.index.json"
        ):
            shutil.copy2(aux, out_dir / aux.name)
    config = json.loads((stock_dir / "config.json").read_text(encoding="utf-8"))
    config_out = {**config, "quantization_config": qcfg}
    (out_dir / "config.json").write_text(json.dumps(config_out, indent=2) + "\n", encoding="utf-8")

    # Independent read-back verification: 0 bytes changed on embed_tokens & all 258 decoder linears, tie preserved!
    out_embed_sha: Optional[str] = None
    out_decoder_digests: dict[str, str] = {}
    has_lm_head_out = False
    for st_file in sorted(out_dir.glob("*.safetensors")):
        with safe_open(str(st_file), framework="pt") as handle:
            for k in handle.keys():
                if k == EMBED_TOKENS_KEY:
                    out_embed_sha = _tensor_sha256(handle.get_tensor(k))
                elif k == "lm_head.weight":
                    has_lm_head_out = True
                elif k in decoder_keys:
                    out_decoder_digests[k] = _tensor_sha256(handle.get_tensor(k))

    embed_tie_ok = (stock_embed_sha is not None and out_embed_sha == stock_embed_sha and not has_lm_head_stock and not has_lm_head_out)
    decoder_unchanged = (len(out_decoder_digests) == len(stock_decoder_digests) == 258 and out_decoder_digests == stock_decoder_digests)
    if not embed_tie_ok or not decoder_unchanged:
        raise RuntimeError(
            f"isolation invariant violated: embed_tie_ok={embed_tie_ok}, decoder_unchanged={decoder_unchanged}"
        )

    stock_total_bytes = sum(f.stat().st_size for f in st_files)
    report = {
        "scheme_name": scheme_spec["name"],
        "format": scheme_spec["format"],
        "weights_config": scheme_spec["weights"],
        "targets": targets,
        "ignore_entries": len(ignore),
        "out_dir": str(out_dir),
        "ple_shape": [vocab, dim],
        "ple_tensors_written": {
            f"{PLE_MODULE_PATH}.{k}": {
                "shape": list(v.shape),
                "dtype": str(v.dtype),
                "bytes": int(v.numel() * v.element_size()),
            }
            for k, v in ple_quant_tensors.items()
        },
        "stock_ple_bytes": stock_ple_bytes,
        "serialized_ple_weight_bytes": ple_weight_bytes,
        "serialized_ple_metadata_bytes": ple_meta_bytes,
        "serialized_ple_total_bytes": ple_total_bytes,
        "serialized_ple_savings_bytes": stock_ple_bytes - ple_total_bytes,
        "serialized_ple_savings_gib": round((stock_ple_bytes - ple_total_bytes) / (2**30), 4),
        "effective_ple_bpw": round(ple_total_bytes * 8.0 / (vocab * dim), 4),
        "stock_checkpoint_bytes": stock_total_bytes,
        "packed_checkpoint_bytes": total_written_bytes,
        "ple_rel_rmse": round(math.sqrt(sq_err_sum / max(sq_ref_sum, 1e-30)), 6),
        "ple_max_abs_err": round(max_abs_err, 6),
        "embed_tokens_sha256": out_embed_sha,
        "embed_tokens_unchanged": embed_tie_ok,
        "lm_head_tie_preserved": not has_lm_head_out,
        "decoder_linears_unchanged_count": len(out_decoder_digests),
        "decoder_linears_all_unchanged": decoder_unchanged,
        "seconds": round(time.monotonic() - started, 1),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "scheme": report["scheme_name"],
                "ple_savings_gib": report["serialized_ple_savings_gib"],
                "effective_ple_bpw": report["effective_ple_bpw"],
                "ple_rel_rmse": report["ple_rel_rmse"],
                "embed_tokens_unchanged": report["embed_tokens_unchanged"],
                "decoder_linears_all_unchanged": report["decoder_linears_all_unchanged"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# GPU load, resident memory inspection, parity, latency & throughput
# ---------------------------------------------------------------------------


def _inspect_loaded_vllm_model(model: torch.nn.Module) -> dict[str, Any]:
    """Callable run inside vLLM's GPU worker via ``LLM.apply_model`` to inspect live GPU weights & VRAM."""
    info: dict[str, Any] = {
        "torch_cuda_memory_allocated_bytes": int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else None,
        "torch_cuda_memory_reserved_bytes": int(torch.cuda.memory_reserved()) if torch.cuda.is_available() else None,
        "torch_cuda_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
        "ple_module": None,
        "embed_tokens_module": None,
        "sample_decoder_linear": None,
    }
    for name, mod in model.named_modules():
        if name.endswith("embed_tokens_per_layer"):
            tensors = {}
            total_bytes = 0
            for pname, p in list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False)):
                nb = int(p.numel() * p.element_size())
                tensors[pname] = {"shape": list(p.shape), "dtype": str(p.dtype), "device": str(p.device), "bytes": nb}
                total_bytes += nb
            info["ple_module"] = {
                "module_path": name,
                "class": type(mod).__name__,
                "quant_method": type(getattr(mod, "quant_method", None)).__name__,
                "tensors": tensors,
                "total_gpu_bytes": total_bytes,
                "total_gpu_gib": round(total_bytes / (2**30), 4),
            }
        elif name.endswith("embed_tokens") and not name.endswith("embed_tokens_per_layer"):
            tensors = {
                pname: {"shape": list(p.shape), "dtype": str(p.dtype), "bytes": int(p.numel() * p.element_size())}
                for pname, p in mod.named_parameters(recurse=False)
            }
            info["embed_tokens_module"] = {
                "module_path": name,
                "class": type(mod).__name__,
                "quant_method": type(getattr(mod, "quant_method", None)).__name__,
                "tensors": tensors,
            }
        elif info["sample_decoder_linear"] is None and name.endswith("layers.0.mlp.gate_up_proj"):
            tensors = {
                pname: {"shape": list(p.shape), "dtype": str(p.dtype), "bytes": int(p.numel() * p.element_size())}
                for pname, p in mod.named_parameters(recurse=False)
            }
            info["sample_decoder_linear"] = {
                "module_path": name,
                "class": type(mod).__name__,
                "quant_method": type(getattr(mod, "quant_method", None)).__name__,
                "tensors": tensors,
            }
    return info


def serve_probe(args: argparse.Namespace) -> int:
    """Load one model in unmodified vLLM 0.32; inspect live GPU PLE tensors, parity, latency & throughput."""
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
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
    if args.revision:
        llm_kwargs["revision"] = args.revision
    llm = LLM(**llm_kwargs)
    load_seconds = time.monotonic() - started

    gpu_inspect: Any = None
    gpu_inspect_error: Optional[str] = None
    try:
        raw_inspect = llm.apply_model(_inspect_loaded_vllm_model)
        gpu_inspect = raw_inspect[0] if isinstance(raw_inspect, list) and raw_inspect else raw_inspect
    except Exception as err:
        gpu_inspect_error = f"{type(err).__name__}: {err}"

    memory = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    tokenizer = llm.get_tokenizer()

    def encode_row(row: Mapping[str, Any]) -> dict[str, Any]:
        return {"prompt_token_ids": tokenizer.encode(row["prompt"], add_special_tokens=False)}

    # 1. Exact 8-prompt logprob parity (identical to packed_probe.py)
    greedy = SamplingParams(
        temperature=0.0,
        max_tokens=packed_probe.PARITY_NEW_TOKENS,
        logprobs=packed_probe.TOP_LOGPROBS,
        prompt_logprobs=packed_probe.TOP_LOGPROBS,
    )
    parity = []
    has_non_finite = False
    for row, output in zip(prompts["parity"], llm.generate([encode_row(r) for r in prompts["parity"]], greedy)):
        completion = output.outputs[0]
        p_lp = [packed_probe._logprob_table(entry) for entry in (output.prompt_logprobs or [])[1:]]
        g_lp = [packed_probe._logprob_table(entry) for entry in (completion.logprobs or [])]
        for table in p_lp + g_lp:
            if any(not math.isfinite(val) for val in table.values()):
                has_non_finite = True
        parity.append(
            {
                "id": row["id"],
                "prompt_logprobs": p_lp,
                "greedy_token_ids": list(completion.token_ids),
                "greedy_logprobs": g_lp,
            }
        )

    # 2. Single-request decode latency (concurrency = 1, 4 prompts, greedy max_tokens=256)
    lat_params = SamplingParams(temperature=0.0, max_tokens=LATENCY_MAX_TOKENS, skip_special_tokens=False)
    lat_records = []
    for row in prompts["latency"]:
        t0 = time.monotonic()
        outs = llm.generate([encode_row(row)], lat_params)
        dt = time.monotonic() - t0
        ntok = len(outs[0].outputs[0].token_ids)
        lat_records.append(
            {
                "id": row["id"],
                "tokens": ntok,
                "seconds": round(dt, 4),
                "ms_per_token": round(1000.0 * dt / ntok, 3) if ntok > 0 else None,
            }
        )
    valid_ms = [r["ms_per_token"] for r in lat_records if r["ms_per_token"] is not None]
    latency_summary = {
        "prompts": len(lat_records),
        "max_tokens": LATENCY_MAX_TOKENS,
        "concurrency": 1,
        "median_ms_per_token": round(statistics.median(valid_ms), 3) if valid_ms else None,
        "mean_ms_per_token": round(statistics.fmean(valid_ms), 3) if valid_ms else None,
        "records": lat_records,
    }

    # 3. Controlled 32-prompt x 1,024-token throughput (identical to packed_probe.py)
    sampled = [
        SamplingParams(**packed_probe.SAMPLING, max_tokens=packed_probe.THROUGHPUT_MAX_TOKENS, seed=int(row["seed"]))
        for row in prompts["throughput"]
    ]
    t0 = time.monotonic()
    outputs = llm.generate([encode_row(r) for r in prompts["throughput"]], sampled)
    seconds = time.monotonic() - t0
    generated = sum(len(output.outputs[0].token_ids) for output in outputs)
    result = {
        "model": str(args.model),
        "revision": args.revision,
        "load_seconds": round(load_seconds, 2),
        "nvidia_smi_used_total_mib": memory,
        "gpu_inspect": gpu_inspect,
        "gpu_inspect_error": gpu_inspect_error,
        "has_non_finite_logprob": has_non_finite,
        "parity": parity,
        "single_request_latency": latency_summary,
        "throughput": {
            "prompts": len(outputs),
            "max_tokens": packed_probe.THROUGHPUT_MAX_TOKENS,
            "completion_tokens": generated,
            "seconds": round(seconds, 3),
            "tokens_per_second": round(generated / seconds, 2) if seconds > 0 else None,
        },
    }
    Path(args.out).write_text(json.dumps(result) + "\n", encoding="utf-8")
    return 0


def run_behavioral_screen(
    model_dir: Path,
    screen_requests: Path,
    sanity: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    concurrency: int = 96,
) -> dict[str, Any]:
    """Serve ``model_dir`` via ``vllm serve`` and answer all 390 frozen seed-0 dev_math + MMLU-Pro prompts."""
    if modal_eval._healthy():
        raise RuntimeError(f"a server already answers on port {modal_eval.VLLM_PORT}")
    started = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    server_log = out_dir / "completions_screen.server.log"
    out_jsonl = out_dir / "completions_screen.jsonl"
    summary: dict[str, Any] = {"model": str(model_dir), "passed": False}
    requests = [json.loads(ln) for ln in screen_requests.read_text(encoding="utf-8").splitlines() if ln.strip()]
    with open(server_log, "w", encoding="utf-8") as log:
        server = subprocess.Popen(modal_eval.vllm_serve_command(str(model_dir), None), stdout=log, stderr=subprocess.STDOUT)
        try:
            while not modal_eval._healthy():
                if server.poll() is not None:
                    summary["error"] = f"vllm serve exited with {server.returncode} before ready"
                    return summary
                if time.monotonic() - started > 600:
                    summary["error"] = "vllm serve not ready after 600 s"
                    return summary
                time.sleep(5)
            summary["server_ready_seconds"] = round(time.monotonic() - started, 1)
            checked = [modal_eval.answer(dict(req)) for req in sanity]
            summary["sanity"] = [{k: v for k, v in rec.items() if k != "token_ids"} for rec in checked]
            problems = modal_eval.sanity_problems(checked, list(sanity))
            if problems:
                summary["error"] = "; ".join(problems)
                return summary
            t0, done, tokens = time.monotonic(), 0, 0
            with ThreadPoolExecutor(max_workers=concurrency) as pool, open(
                out_jsonl, "w", encoding="utf-8", newline="\n"
            ) as handle:
                for rec in pool.map(modal_eval.answer, requests):
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done += 1
                    tokens += int(rec.get("num_tokens") or 0)
                    if done % 100 == 0 or done == len(requests):
                        dt = time.monotonic() - t0
                        print(f"[screen] {done}/{len(requests)} answered, {tokens:,} tok, {tokens / max(dt, 1e-3):,.0f} tok/s", flush=True)
            dt = time.monotonic() - t0
            records = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            failed = [r for r in records if "error" in r]
            answered = [r for r in records if "error" not in r]
            mismatches = sum(r["prompt_tokens_match"] is False for r in answered)
            summary.update(
                {
                    "requests": len(requests),
                    "generation_seconds": round(dt, 1),
                    "completion_tokens": tokens,
                    "tokens_per_second": round(tokens / dt, 1) if dt > 0 else None,
                    "failed_requests": len(failed),
                    "first_errors": [r["error"] for r in failed[:3]],
                    "truncated": sum(bool(r["truncated"]) for r in answered),
                    "prompt_token_mismatches": mismatches,
                    "passed": not failed and mismatches == 0 and len(answered) == len(requests),
                }
            )
            return summary
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
            (out_dir / "completions_screen.summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )


# ---------------------------------------------------------------------------
# In-job driver (Stage 0 -> Stage 1/2 Pack -> Serve Compare -> Behavioral Screen)
# ---------------------------------------------------------------------------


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
        **packed_probe.log_facts(text),
    }


def run_job(args: argparse.Namespace) -> int:
    """End-to-end GPU driver for #21C2 (mode='int8' for Job 1, mode='int4' for gated Job 2)."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    started = time.monotonic()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    mode = str(plan["mode"])
    work = Path(WORK_DIR)
    out = Path(args.out_dir)
    publish_dir = Path(args.publish_dir)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    publish_dir.mkdir(parents=True, exist_ok=True)
    me = [sys.executable, "-u", str(Path(__file__).resolve())]
    report: dict[str, Any] = {
        "mode": mode,
        "model": plan["model"],
        "revision": plan["revision"],
        "started_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stage0": None,
        "stage1": {},
        "verdict": None,
        "tmp_cleaned": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "ple_gpu_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        sub_name = f"{mode}_screen" if plan.get("screen_only") else mode
        mode_pub = publish_dir / sub_name
        mode_pub.mkdir(parents=True, exist_ok=True)
        for item in out.iterdir():
            if item.is_file():
                shutil.copy2(item, mode_pub / item.name)
                if item.name in ("embedding_code_inspect.txt", "ple_gpu_report.json") and not plan.get("screen_only"):
                    shutil.copy2(item, publish_dir / item.name)

    try:
        # Stage 0: inspect exact pinned vLLM 0.32 embedding quantization code + live synthetic GPU verification.
        inspect_txt = out / "embedding_code_inspect.txt"
        inspect_json = out / "stage0_inspect.json"
        s0_child = _child(
            [*me, "inspect-stage0", "--txt-out", str(inspect_txt), "--json-out", str(inspect_json)],
            out / "stage0.log",
            INSPECT_TIMEOUT_SECONDS,
        )
        s0_data = json.loads(inspect_json.read_text(encoding="utf-8")) if inspect_json.exists() else {}
        report["stage0"] = {**s0_data, "child": s0_child}
        publish()

        selected_key = "best_int8_scheme" if mode == "int8" else "best_int4_scheme"
        selected_scheme = s0_data.get(selected_key)
        if s0_child["returncode"] != 0:
            report["verdict"] = "STAGE0_INSPECT_ERROR"
            print(f"Stage 0 failed with exit code {s0_child['returncode']}", flush=True)
            publish()
            return 1
        if not selected_scheme:
            report["verdict"] = (
                "NOT_SUPPORTED_IN_UNMODIFIED_VLLM_0_32"
                if mode == "int8"
                else "INT4_PLE_NOT_SUPPORTED_IN_UNMODIFIED_VLLM_0_32"
            )
            print(f"Stage 0 stopped early: {report['verdict']}", flush=True)
            publish()
            return 0

        # Prepare prompt bundles (parity 8, latency 4, throughput 32)
        all_reqs = [
            json.loads(ln) for ln in Path(plan["requests"]).read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        probe_bundle = packed_probe.probe_prompts(all_reqs)
        probe_bundle["latency"] = latency_prompts(all_reqs)
        prompts_file = out / "prompts_probe.json"
        prompts_file.write_text(json.dumps(probe_bundle) + "\n", encoding="utf-8")

        # Download stock model snapshot once into /tmp/hf (never uploaded to bucket).
        t0 = time.monotonic()
        stock_dir = Path(snapshot_download(repo_id=plan["model"], revision=plan["revision"]))
        report["stage1"]["stock_download_seconds"] = round(time.monotonic() - t0, 1)

        # Pack ONLY embed_tokens_per_layer.weight into /tmp/ple_21c2/stock_ple_<mode>
        scheme_file = out / "selected_scheme.json"
        scheme_file.write_text(json.dumps(selected_scheme, indent=2) + "\n", encoding="utf-8")
        packed_dir = work / f"stock_ple_{mode}"
        pack_json = out / "pack_ple.json"
        pack_child = _child(
            [
                *me, "pack-ple", "--stock-dir", str(stock_dir), "--scheme-json", str(scheme_file),
                "--out-dir", str(packed_dir), "--out", str(pack_json),
            ],
            out / "pack_ple.log",
            PACK_TIMEOUT_SECONDS,
        )
        pack_data = json.loads(pack_json.read_text(encoding="utf-8")) if pack_json.exists() else {}
        report["stage1"]["pack"] = {**pack_data, "child": pack_child}
        publish()
        if pack_child["returncode"] != 0:
            report["verdict"] = "PACK_FAILED"
            return 1

        if plan.get("screen_only"):
            screen_res = run_behavioral_screen(
                packed_dir,
                Path(plan["screen_requests"]),
                plan.get("sanity") or [],
                out,
                concurrency=int(plan.get("concurrency", 96)),
            )
            report["stage1"]["behavioral_screen"] = screen_res
            report["verdict"] = "PASSED_PRE_SCORE_REVIEW" if screen_res.get("passed") else "BEHAVIORAL_SCREEN_FAILED"
            publish()
            return 0

        # Serve stock BF16 baseline (same container & config) + packed PLE model in clean subprocesses.
        served: dict[str, Any] = {}
        report["stage1"]["served"] = served

        bf16_rec_path = out / "stock_bf16.json"
        bf16_child = _child(
            [*me, "serve-probe", "--model", str(stock_dir), "--prompts", str(prompts_file), "--out", str(bf16_rec_path)],
            out / "stock_bf16.log",
            SERVE_PROBE_TIMEOUT_SECONDS,
        )
        bf16_body = json.loads(bf16_rec_path.read_text(encoding="utf-8")) if bf16_rec_path.exists() else None
        served["stock_bf16"] = {**bf16_child, "served": bf16_body}
        publish()

        ple_rec_path = out / "ple_quant.json"
        ple_child = _child(
            [*me, "serve-probe", "--model", str(packed_dir), "--prompts", str(prompts_file), "--out", str(ple_rec_path)],
            out / "ple_quant.log",
            SERVE_PROBE_TIMEOUT_SECONDS,
        )
        ple_body = json.loads(ple_rec_path.read_text(encoding="utf-8")) if ple_rec_path.exists() else None
        ple_entry: dict[str, Any] = {**ple_child, "served": ple_body}

        if bf16_body and ple_body:
            parity_cmp = packed_probe.compare_logprobs(bf16_body["parity"], ple_body["parity"])
            parity_cmp["has_non_finite"] = bool(ple_body.get("has_non_finite_logprob"))
            ple_entry["parity_against_stock_bf16"] = parity_cmp
            # Verify whether live GPU PLE parameters actually stayed quantized!
            ple_mod = (ple_body.get("gpu_inspect") or {}).get("ple_module")
            bf16_mod = (bf16_body.get("gpu_inspect") or {}).get("ple_module")
            ple_gpu_bytes = ple_mod.get("total_gpu_bytes") if isinstance(ple_mod, dict) else None
            bf16_gpu_bytes = bf16_mod.get("total_gpu_bytes") if isinstance(bf16_mod, dict) else STOCK_PLE_BYTES
            report["stage1"]["ple_gpu_bytes_stock"] = bf16_gpu_bytes
            report["stage1"]["ple_gpu_bytes_quant"] = ple_gpu_bytes
            report["stage1"]["ple_kept_quantized_in_vram"] = bool(
                ple_gpu_bytes is not None and ple_gpu_bytes < int(0.75 * STOCK_PLE_BYTES)
            )
            if bf16_child.get("weights_gib") is not None and ple_child.get("weights_gib") is not None:
                vram_drop = round(bf16_child["weights_gib"] - ple_child["weights_gib"], 4)
                report["stage1"]["verified_resident_vram_delta_gib"] = vram_drop
                # Fallback proof if apply_model was unavailable in V1 MP mode: Model loading GiB drop >= threshold.
                if ple_gpu_bytes is None and vram_drop >= MIN_RESIDENT_DROP_GIB[mode]:
                    report["stage1"]["ple_kept_quantized_in_vram"] = True

        served["ple_quant"] = ple_entry
        publish()

        # Strip verbose per-token parity payloads from top-level summary JSON (full payloads stay in *.json files).
        for key in ("stock_bf16", "ple_quant"):
            body = served[key].get("served")
            if isinstance(body, dict) and isinstance(body.get("parity"), list):
                served[key]["served"] = {**body, "parity": f"{len(body['parity'])} records in {key}.json"}

        # Gate check before launching the ~6-min isolated behavioral screen (dev_math + MMLU-Pro, seed 0).
        parity_cmp = ple_entry.get("parity_against_stock_bf16") or {}
        top1 = parity_cmp.get("top1_agreement")
        vram_drop = report["stage1"].get("verified_resident_vram_delta_gib")
        min_parity = MIN_PARITY_TOP1 if mode == "int8" else 0.90
        passes_parity = bool(
            ple_child["returncode"] == 0
            and top1 is not None
            and top1 >= min_parity
            and not parity_cmp.get("has_non_finite")
        )
        passes_vram = bool(
            report["stage1"].get("ple_kept_quantized_in_vram")
            and vram_drop is not None
            and vram_drop >= MIN_RESIDENT_DROP_GIB[mode]
        )
        report["stage1"]["pre_screen_gates"] = {
            "passes_parity": passes_parity,
            "passes_vram": passes_vram,
            "top1_agreement": top1,
            "verified_resident_vram_delta_gib": vram_drop,
        }
        publish()

        if passes_parity and passes_vram and plan.get("screen_requests"):
            screen_res = run_behavioral_screen(
                packed_dir,
                Path(plan["screen_requests"]),
                plan.get("sanity") or [],
                out,
                concurrency=int(plan.get("concurrency", 96)),
            )
            report["stage1"]["behavioral_screen"] = screen_res
            report["verdict"] = "PASSED_PRE_SCORE_REVIEW" if screen_res.get("passed") else "BEHAVIORAL_SCREEN_FAILED"
        else:
            report["verdict"] = "VRAM_OR_PARITY_GATE_FAILED"

        if mode == "int8":
            report["int4_entry_gates"] = evaluate_int8_gates(report)
        publish()
        return 0
    except Exception as err:
        report["error"] = f"{type(err).__name__}: {err}"
        report["traceback"] = traceback.format_exc()[-2000:]
        report["verdict"] = "ERROR"
        return 1
    finally:
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        report["tmp_cleaned"] = not work.exists()
        report["ended_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        publish()


# ---------------------------------------------------------------------------
# Workstation submit & local scoring (strict + relaxed dev_math & MMLU-Pro)
# ---------------------------------------------------------------------------


def job_name(mode: str, *, screen_only: bool = False) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return f"edgethink-21c2-{mode}-screen" if screen_only else f"edgethink-21c2-{mode}"


def job_shell_command(mode: str, *, screen_only: bool = False) -> str:
    sub = f"{mode}_screen" if screen_only else mode
    source = f"{jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}/_inputs/{sub}"
    return (
        f"mkdir -p {jobs.REMOTE_REPO} {WORK_DIR}_io && "
        f"tar -xzf {source}/{jobs.CODE_ARCHIVE_NAME} -C {jobs.REMOTE_REPO} && "
        f"cp {source}/plan.json {source}/requests.jsonl {source}/screen_requests.jsonl {WORK_DIR}_io/ && "
        f"python3 -u {jobs.REMOTE_REPO}/scripts/edgethink/ple_probe_21c2.py run "
        f"--plan {WORK_DIR}_io/plan.json --out-dir {WORK_DIR}_out --publish-dir {jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}"
    )


def job_command(
    *, bucket: str, mode: str, timeout: str = DEFAULT_TIMEOUT, submit: bool = False, screen_only: bool = False
) -> list[str]:
    limit = jobs.parse_duration(timeout)
    if limit > MAX_TIMEOUT_MINUTES * 60:
        raise ValueError(f"--timeout {timeout} exceeds the {MAX_TIMEOUT_MINUTES}m cap for #21C2")
    return [
        "hf", "jobs", "run", "--detach" if submit else "--dry-run",
        "--name", job_name(mode, screen_only=screen_only),
        "--flavor", FLAVOR,
        "--timeout", timeout,
        "--secrets", "HF_TOKEN",
        "-e", "HF_HOME=/tmp/hf",
        "-v", f"{jobs.bucket_uri(bucket)}:{jobs.OUTPUT_MOUNT}",
        jobs.VLLM_IMAGE,
        "--",
        "bash", "-lc", job_shell_command(mode, screen_only=screen_only),
    ]


def submit_job(args: argparse.Namespace, run_cli: jobs.Runner = jobs.run_cli) -> int:
    jobs.check_bucket(args.bucket)
    requests_path = vllm_jobs.require_uploadable(args.requests)
    sanity = json.loads(vllm_jobs.require_uploadable(args.sanity).read_text(encoding="utf-8"))
    all_reqs = [json.loads(ln) for ln in requests_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    screen_reqs = filter_screen_requests(all_reqs)
    screen_only = bool(getattr(args, "screen_only", False))
    command = job_command(
        bucket=args.bucket, mode=args.mode, timeout=args.timeout, submit=args.submit, screen_only=screen_only
    )
    ceiling = jobs.parse_duration(args.timeout) * vllm_jobs.DOLLARS_PER_HOUR[FLAVOR] / 3600
    print(
        f"#21C2 ({args.mode}): job {job_name(args.mode, screen_only=screen_only)}, {FLAVOR} <= {args.timeout} (${ceiling:.2f} max)",
        flush=True,
    )
    if not args.submit:
        print("# Dry run: nothing uploaded or submitted.")
        print(shlex.join(command))
        return 0
    if shutil.which("hf") is None:
        raise SystemExit("the `hf` CLI is not on PATH")
    dirty = jobs.tracked_changes()
    if dirty:
        raise SystemExit(f"{len(dirty)} tracked file(s) differ from HEAD: {dirty[:5]}")
    listed = subprocess.run(
        ["git", "ls-files", "--error-unmatch", *JOB_FILES], cwd=REPO_ROOT, capture_output=True
    )
    if listed.returncode != 0:
        raise SystemExit(f"commit all required job files first: {JOB_FILES}")
    record = jobs.require_private_bucket(args.bucket, run_cli)
    print(f"bucket {record.get('id', args.bucket)}: private", flush=True)
    sub_tag = f"{args.mode}_screen" if screen_only else args.mode
    stage = args.stage_dir / f"21c2_{sub_tag}"
    stage.mkdir(parents=True, exist_ok=True)
    archive = stage / jobs.CODE_ARCHIVE_NAME
    packed = jobs.build_checkout_archive(archive)
    screen_file = stage / "screen_requests.jsonl"
    with open(screen_file, "w", encoding="utf-8", newline="\n") as handle:
        for row in screen_reqs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    plan = {
        "mode": args.mode,
        "screen_only": screen_only,
        "model": jobs.MODEL_ID,
        "revision": jobs.MODEL_REVISION,
        "requests": f"{WORK_DIR}_io/requests.jsonl",
        "screen_requests": f"{WORK_DIR}_io/screen_requests.jsonl",
        "sanity": sanity,
        "concurrency": int(args.concurrency),
    }
    plan_file = stage / "plan.json"
    plan_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
    for local, name in (
        (archive, jobs.CODE_ARCHIVE_NAME),
        (requests_path, "requests.jsonl"),
        (screen_file, "screen_requests.jsonl"),
        (plan_file, "plan.json"),
    ):
        dest = jobs.bucket_uri(args.bucket, f"{REMOTE_ROOT}/_inputs/{sub_tag}/{name}")
        res = run_cli(["hf", "buckets", "cp", str(local), dest])
        if res.returncode != 0:
            raise SystemExit(f"upload to {dest} failed: {res.stderr.strip()[:300]}")
        print(f"uploaded {dest}", flush=True)
    job_id = jobs.submit_job(command, run_cli)
    print(f"job {job_id} submitted ({job_name(args.mode, screen_only=screen_only)}); cancel: hf jobs cancel {job_id}", flush=True)
    return 0


def score_screen_completions(
    completions_jsonl: Path,
    suites_dir: Path,
) -> dict[str, Any]:
    """Score the 390-prompt isolated PLE behavioral screen (dev_math strict/relaxed + tpc, MMLU-Pro)."""
    import grpo_pilot  # noqa: PLC0415
    import unboxed_answer_audit as unboxed  # noqa: PLC0415
    from evaluation import (  # noqa: PLC0415
        active_math_grader_backend,
        require_locked_math_grader,
        score_dev_math,
        score_mmlu_pro,
    )
    from evaluation.parsing import compute_degenerate_loop_rate  # noqa: PLC0415

    require_locked_math_grader()
    raw = [json.loads(ln) for ln in completions_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    math_raw: list[dict[str, Any]] = []
    mmlu_raw: list[dict[str, Any]] = []
    for rec in raw:
        cat, _, item_id = str(rec["id"]).partition("::")
        cleaned = {**rec, "id": item_id}
        if cat == "dev_math":
            math_raw.append(cleaned)
        elif cat == "mmlu_pro_non_math":
            mmlu_raw.append(cleaned)

    math_items = [
        json.loads(ln) for ln in (suites_dir / "dev_math.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    mmlu_items = [
        json.loads(ln)
        for ln in (suites_dir / "mmlu_pro_non_math.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    math_by_id = {str(r["id"]): r for r in math_raw}
    mmlu_by_id = {str(r["id"]): r for r in mmlu_raw}
    ordered_math_comp = [math_by_id[str(it["id"])] for it in math_items]
    ordered_mmlu_comp = [mmlu_by_id[str(it["id"])] for it in mmlu_items]

    math_report = score_dev_math(math_items, ordered_math_comp)
    mmlu_report = score_mmlu_pro(mmlu_items, ordered_mmlu_comp)

    math_suite_map = {str(it["id"]): it for it in math_items}
    n_math = len(math_report["items"])
    strict_ok = relaxed_ok = boxed_ok = trunc_cnt = a1024 = a2048 = a4096 = 0
    total_tok = 0
    tok_strict_ok: list[int] = []
    tok_strict_err: list[int] = []
    for item in math_report["items"]:
        iid = str(item["id"])
        rec = math_by_id[iid]
        tok = int(rec["num_tokens"])
        total_tok += tok
        ok_s = bool(item["correct"])
        vf = bool(item["valid_format"])
        tr = bool(rec["truncated"])
        ok_r = ok_s
        if not ok_s and not vf and not tr:
            ok_r = unboxed.relaxed_match(str(rec["text"]), str(math_suite_map[iid]["answer"])) is not None
        strict_ok += int(ok_s)
        relaxed_ok += int(ok_r)
        boxed_ok += int(vf)
        trunc_cnt += int(tr)
        a1024 += int(ok_s and tok <= 1024)
        a2048 += int(ok_s and tok <= 2048)
        a4096 += int(ok_s and tok <= 4096)
        (tok_strict_ok if ok_s else tok_strict_err).append(tok)

    mmlu_stem = [it for it in mmlu_report["items"] if it.get("subject") in STEM_SUBJECTS]
    mmlu_non_stem = [it for it in mmlu_report["items"] if it.get("subject") not in STEM_SUBJECTS]
    loop = compute_degenerate_loop_rate([r.get("token_ids") or [] for r in raw])
    stutters = sum(grpo_pilot.opens_thought_twice(str(r.get("text") or "")) for r in raw)
    collapsed = sum(grpo_pilot.is_collapsed(str(r.get("text") or "")) for r in raw)
    dup_headers = sum(MODEL_TURN_HEADER in str(r.get("text") or "") for r in raw)

    return {
        "math_grader_backend": active_math_grader_backend(),
        "completions_checked": len(raw),
        "dev_math": {
            "n": n_math,
            "strict_accuracy": strict_ok / n_math,
            "strict_correct": strict_ok,
            "relaxed_accuracy": relaxed_ok / n_math,
            "relaxed_correct": relaxed_ok,
            "A1024": a1024 / n_math,
            "A2048": a2048 / n_math,
            "A4096": a4096 / n_math,
            "boxed_valid_rate": boxed_ok / n_math,
            "truncation_rate": trunc_cnt / n_math,
            "total_tokens": total_tok,
            "mean_tokens": total_tok / n_math,
            "mean_tokens_correct": sum(tok_strict_ok) / len(tok_strict_ok) if tok_strict_ok else None,
            "mean_tokens_incorrect": sum(tok_strict_err) / len(tok_strict_err) if tok_strict_err else None,
            "pooled_tokens_per_correct_strict": total_tok / strict_ok if strict_ok else float("inf"),
            "pooled_tokens_per_correct_relaxed": total_tok / relaxed_ok if relaxed_ok else float("inf"),
        },
        "mmlu_pro_non_math": {
            "n": len(mmlu_report["items"]),
            "accuracy": mmlu_report["accuracy"],
            "stem_accuracy": sum(bool(it["correct"]) for it in mmlu_stem) / len(mmlu_stem) if mmlu_stem else None,
            "non_stem_accuracy": (
                sum(bool(it["correct"]) for it in mmlu_non_stem) / len(mmlu_non_stem) if mmlu_non_stem else None
            ),
            "letter_valid_rate": mmlu_report["valid_format_rate"],
        },
        "health": {
            "stutters": stutters,
            "collapsed": collapsed,
            "degenerate_loop_rate": loop["degenerate_loop_rate"],
            "duplicate_model_header_rows": dup_headers,
        },
        "reference_bf16_rtx_seed0": {
            "dev_math_strict": 0.547,
            "dev_math_relaxed": 0.627,
            "A2048": 0.207,
            "boxed_valid_rate": 0.833,
            "pooled_tokens_per_correct_strict": 5911.0,
            "mmlu_pro_accuracy": 0.683,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser("submit")
    sub.add_argument("--bucket", required=True)
    sub.add_argument("--mode", choices=MODES, default="int8")
    sub.add_argument("--requests", type=Path, required=True)
    sub.add_argument("--sanity", type=Path, required=True)
    sub.add_argument("--timeout", default=DEFAULT_TIMEOUT)
    sub.add_argument("--concurrency", type=int, default=96)
    sub.add_argument("--screen-only", action="store_true")
    sub.add_argument("--submit", action="store_true")
    sub.add_argument("--stage-dir", type=Path, default=jobs.DEFAULT_STAGE)

    run_cmd = commands.add_parser("run")
    run_cmd.add_argument("--plan", type=Path, required=True)
    run_cmd.add_argument("--out-dir", type=Path, required=True)
    run_cmd.add_argument("--publish-dir", type=Path, required=True)

    ins = commands.add_parser("inspect-stage0")
    ins.add_argument("--txt-out", type=Path, required=True)
    ins.add_argument("--json-out", type=Path, required=True)

    pck = commands.add_parser("pack-ple")
    pck.add_argument("--stock-dir", type=Path, required=True)
    pck.add_argument("--scheme-json", type=Path, required=True)
    pck.add_argument("--out-dir", type=Path, required=True)
    pck.add_argument("--out", type=Path, required=True)

    srv = commands.add_parser("serve-probe")
    srv.add_argument("--model", type=Path, required=True)
    srv.add_argument("--revision", default=None)
    srv.add_argument("--prompts", type=Path, required=True)
    srv.add_argument("--out", type=Path, required=True)

    scr = commands.add_parser("score")
    scr.add_argument("--completions", type=Path, required=True)
    scr.add_argument("--suites-dir", type=Path, required=True)
    scr.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "submit":
        return submit_job(args)
    if args.command == "run":
        return run_job(args)
    if args.command == "inspect-stage0":
        return inspect_stage0(args)
    if args.command == "pack-ple":
        return pack_ple(args)
    if args.command == "serve-probe":
        return serve_probe(args)
    if args.command == "score":
        scored = score_screen_completions(args.completions, args.suites_dir)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(scored, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(scored, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
