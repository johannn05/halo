"""Prompt #21C3: combined decoder + PLE quantization deployment verification in unmodified vLLM 0.32.

    python scripts/edgethink/combined_deploy_21c3.py submit-job1 --bucket johannn05/edgethink-runs \
        --requests artifacts/generation/retention/requests.jsonl \
        --sanity artifacts/generation/retention/sanity.json
    python scripts/edgethink/combined_deploy_21c3.py submit-job2 --bucket johannn05/edgethink-runs \
        --requests artifacts/generation/retention/requests.jsonl \
        --sanity artifacts/generation/retention/sanity.json
    python scripts/edgethink/combined_deploy_21c3.py submit-mixed --bucket johannn05/edgethink-runs \
        --requests artifacts/generation/retention/requests.jsonl

Verifies inside unmodified ``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` (zero pip installs,
zero vLLM patches, zero custom kernels, zero multi-GB checkpoints uploaded to bucket):
  - Priority 1 (Job 1): Arm B-350 Marlin + INT8 PLE (full 710-prompt Seed-0 eval + live EngineCore RPC)
    -> gated Arm B-350 Marlin + INT4 PLE (live EngineCore RPC + Seed-0 eval).
  - Priority 3B (Job 1 if time remains, else bounded 12m job): Arm B-350 mixed W3/W4 (g=64) Humming retry.
  - Priority 2 (Job 2): 5c_nosmooth Humming + INT8 PLE -> gated 5c_nosmooth Humming + INT4 PLE (+ 390-prompt screen).
  - Priority 3C (Job 2 if time remains, else bounded 12m job): 5d_signed8 cheap 390-prompt Seed-0 behavioral screen.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import math
import os
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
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
import humming_int3_probe_21c1 as c1  # noqa: E402
import modal_train_eval as modal_eval  # noqa: E402
import packed_probe  # noqa: E402
import ple_probe_21c2 as ple  # noqa: E402
import w3_rep_screen as rep  # noqa: E402
from quantization import fixed_clip  # noqa: E402
from quantization.fixed_clip import bf16_bytes_sha256  # noqa: E402
from quantization.ste import SCALE_CLAMP_MIN, snap_weight  # noqa: E402
from quantization.w3_representations import verify_on_grid  # noqa: E402

MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"
B1_QUANTIZER_REL = "configs/edgethink/exploratory/pilot_b1_w4_attn_down_act.json"
CLIP_FACTORS_BUCKET = "calibration/act_full/stock_w4_attn_down_act.clip_factors.safetensors"
ARM_B_MASTER_BUCKET = "tmp_21c3/arm_b_step350_master"
ARM_B_SNAPPED_BUCKET = "checkpoints/sft_21a_b1_shortest_natural_step350"
B1_MASTER_BUCKET = "tmp_21c3/b1_step600_master"
B1_MOMENTS_BUCKET = "rep_screen_20b/stage1/activation_moments_b1_600.safetensors"

# Verified Wave 1 parity references on the exact same 8 prompts, image, and rtx-pro-6000 GPU.
REF_ARM_B_SNAPPED_PARITY = "deploy_21c1/job1/arm_b_snapped_bf16.json"
REF_ARM_B_MARLIN_PARITY = "deploy_21c1/job1/arm_b_marlin.json"
REF_5C_SNAPPED_PARITY = "deploy_21c1/job2/test3_5c_nosmooth_snapped_bf16.json"
REF_5C_HUMMING_PARITY = "deploy_21c1/job2/test3_5c_nosmooth_packed_humming.json"

EXPECTED_EMBED_TOKENS_SHA256 = "0d41d67b6c68cbf4e5858b1e680c1679879cbbc336a9d6251da578819e4d9721"
EXPECTED_5C_NOSMOOTH_SHA256 = "94f76a882bc337856975df3169cd2c74acd11bcdc356a66779a74b05c679096b"
EXPECTED_5D_SIGNED8_SHA256 = "b6bfa107427251fb35cb9a376b4213dd60df920dfb64f697eaf733cb7817d58f"

# Reference BF16-PLE resident weights measured in #21C1 on rtx-pro-6000 (vllm-0.32.0-1.3.0).
REF_ARM_B_MARLIN_WEIGHTS_GIB = 10.07
REF_5C_HUMMING_WEIGHTS_GIB = 9.76
REF_STOCK_BF16_WEIGHTS_GIB = 15.36

REMOTE_ROOT = "deploy_21c3"
WORK_DIR = "/tmp/21c3"
FLAVOR = "rtx-pro-6000"
JOB1_NAME = "edgethink-21c3-armb-ple"
JOB1_MAX_TIMEOUT_MIN = 32
JOB2_NAME = "edgethink-21c3-5c-ple"
JOB2_MAX_TIMEOUT_MIN = 28
JOB_MIXED_NAME = "edgethink-21c3-mixed-w3w4"
JOB_MIXED_MAX_TIMEOUT_MIN = 12
JOB_SIGNED8_NAME = "edgethink-21c3-signed8-screen"
JOB_SIGNED8_MAX_TIMEOUT_MIN = 12
JOB_INT4_EVAL_NAME = "edgethink-21c3-armb-int4-eval"
JOB_INT4_EVAL_MAX_TIMEOUT_MIN = 16

# HF bucket high-water guard: current 66.48 GB + one 15.9 GB master <= 82.5 GB (out of 97.1 GB).
MAX_BUCKET_BYTES_WITH_ONE_MASTER = int(83.0 * 1e9)
PACK_TIMEOUT_SECONDS = 480
SERVE_PROBE_TIMEOUT_SECONDS = 480
WARMUP_MAX_TOKENS = 32
INT8_MIN_VRAM_DROP_GIB = 2.0
INT4_MIN_VRAM_DROP_GIB = 3.0
INT8_MIN_PARITY_TOP1 = 0.97
INT4_MIN_PARITY_TOP1 = 0.90

CONFIG_NAMES = (
    "arm_b_marlin_ple_int8",
    "arm_b_marlin_ple_int4",
    "5c_humming_ple_int8",
    "5c_humming_ple_int4",
    "arm_b_mixed_w3w4_humming",
    "5d_signed8_humming",
)

PLE_SCHEME_SPECS: dict[str, dict[str, Any]] = {
    "int8": {
        "name": "int8_pack_g128",
        "format": "pack-quantized",
        "weights": {
            "actorder": None,
            "block_structure": None,
            "dynamic": False,
            "group_size": 128,
            "num_bits": 8,
            "observer": "minmax",
            "observer_kwargs": {},
            "scale_dtype": None,
            "strategy": "group",
            "symmetric": True,
            "type": "int",
            "zp_dtype": None,
        },
    },
    "int4": {
        "name": "int4_pack_g128",
        "format": "pack-quantized",
        "weights": {
            "actorder": None,
            "block_structure": None,
            "dynamic": False,
            "group_size": 128,
            "num_bits": 4,
            "observer": "minmax",
            "observer_kwargs": {},
            "scale_dtype": None,
            "strategy": "group",
            "symmetric": True,
            "type": "int",
            "zp_dtype": None,
        },
    },
}

JOB_FILES = (
    "scripts/edgethink/combined_deploy_21c3.py",
    "scripts/edgethink/humming_int3_probe_21c1.py",
    "scripts/edgethink/ple_probe_21c2.py",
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
# Pure CPU helpers (combined ignore list, quantization_config, accounting, RPC)
# ---------------------------------------------------------------------------


def _path_variants(path: str) -> set[str]:
    """Every prefix variant vLLM or the safetensors checkpoint may assign to a module path."""
    bare = path.removeprefix("model.")
    variants = {path, bare}
    if bare.startswith("language_model."):
        variants.add("language_model.model." + bare.removeprefix("language_model."))
    if path == "lm_head":
        variants |= {"model.lm_head", "language_model.lm_head"}
    return variants


def combined_ignore_list(modules: Sequence[Mapping[str, Any]]) -> list[str]:
    """Build ``ignore`` for combined decoder + PLE quantization.

    Keeps ``embed_tokens``, ``lm_head``, all vision/audio tower linears, all norms, and all
    ``per_layer_model_projection`` / per-layer gates ignored, while strictly EXCLUDING:
      - all 258 quantized decoder linears (and fused ``qkv_proj`` / ``gate_up_proj`` variants), and
      - ``model.language_model.embed_tokens_per_layer`` (all prefix variants).
    """
    names: set[str] = set()
    decoder_variants: set[str] = set()
    for module in modules:
        path = str(module["path"])
        cls = str(module["class_name"])
        if module["quantized"]:
            decoder_variants |= _path_variants(path)
            continue
        if path == ple.PLE_MODULE_PATH:
            continue
        if cls in ("Linear", "Gemma4TextScaledWordEmbedding") or "Norm" in cls:
            names |= _path_variants(path)

    for idx in range(ple.NUM_DECODER_LAYERS):
        for suffix in (f"layers.{idx}.self_attn.qkv_proj", f"layers.{idx}.mlp.gate_up_proj"):
            decoder_variants |= {
                f"model.language_model.{suffix}",
                f"language_model.{suffix}",
                f"language_model.model.{suffix}",
            }

    ple_variants = _path_variants(ple.PLE_MODULE_PATH)
    names -= decoder_variants
    names -= ple_variants
    return sorted(names)


def _decoder_group_weights(decoder_mode: str) -> dict[str, Any]:
    if decoder_mode == "arm_b_marlin":
        return packed_probe._weights(packed_probe.CONTAINER_BITS, 64)
    if decoder_mode == "5c_humming":
        return {
            "actorder": None,
            "block_structure": None,
            "dynamic": False,
            "group_size": 32,
            "num_bits": 3,
            "observer": "memoryless_minmax",
            "observer_kwargs": {},
            "scale_dtype": None,
            "strategy": "group",
            "symmetric": False,
            "type": "int",
            "zp_dtype": None,
        }
    raise ValueError(f"unsupported decoder_mode {decoder_mode!r}")


def build_combined_quantization_config(
    config_name: str,
    modules: Sequence[Mapping[str, Any]],
    *,
    b1_spec: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build exact unmodified vLLM 0.32 ``compressed-tensors`` ``quantization_config`` for any #21C3 config."""
    if config_name not in CONFIG_NAMES:
        raise ValueError(f"unknown config_name {config_name!r}, expected one of {list(CONFIG_NAMES)}")

    decoder_paths = [str(m["path"]) for m in modules if m["quantized"]]
    if config_name == "arm_b_mixed_w3w4_humming":
        if b1_spec is None:
            b1_spec = fixed_clip.load_exploratory_quantizer(REPO_ROOT / B1_QUANTIZER_REL)
        return packed_probe.quantization_config("native_w3_w4", b1_spec, decoder_paths, packed_probe.ignore_list(modules))

    if config_name == "5d_signed8_humming":
        return c1.quantization_config_uniform_w3(packed_probe.ignore_list(modules), group_size=32, symmetric=True)

    decoder_mode, ple_mode = {
        "arm_b_marlin_ple_int8": ("arm_b_marlin", "int8"),
        "arm_b_marlin_ple_int4": ("arm_b_marlin", "int4"),
        "5c_humming_ple_int8": ("5c_humming", "int8"),
        "5c_humming_ple_int4": ("5c_humming", "int4"),
    }[config_name]
    ignore = combined_ignore_list(modules)
    ple_scheme = PLE_SCHEME_SPECS[ple_mode]
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": _decoder_group_weights(decoder_mode),
                "input_activations": None,
                "output_activations": None,
                "format": "pack-quantized",
            },
            "group_1": {
                "targets": [r"re:.*embed_tokens_per_layer$"],
                "weights": dict(ple_scheme["weights"]),
                "input_activations": None,
                "output_activations": None,
                "format": "pack-quantized",
            },
        },
        "ignore": ignore,
        "kv_cache_scheme": None,
        "global_compression_ratio": None,
    }


def audit_combined_tensor_keys(
    tensor_keys: Sequence[str],
    decoder_paths: Sequence[str],
    *,
    expect_decoder_zp: bool,
    expect_ple_packed: bool,
) -> dict[str, Any]:
    """Verify exact serialized tensor-key accounting before serving."""
    key_set = set(tensor_keys)
    decoder_packed_ok = 0
    decoder_raw_present = 0
    decoder_zp_present = 0
    for path in decoder_paths:
        if f"{path}.weight" in key_set:
            decoder_raw_present += 1
        has_core = (
            f"{path}.weight_packed" in key_set
            and f"{path}.weight_scale" in key_set
            and f"{path}.weight_shape" in key_set
        )
        has_zp = f"{path}.weight_zero_point" in key_set
        if has_zp:
            decoder_zp_present += 1
        if has_core and (has_zp == expect_decoder_zp):
            decoder_packed_ok += 1

    ple_packed = (
        f"{ple.PLE_MODULE_PATH}.weight_packed" in key_set
        and f"{ple.PLE_MODULE_PATH}.weight_scale" in key_set
        and f"{ple.PLE_MODULE_PATH}.weight_shape" in key_set
        and ple.PLE_WEIGHT_KEY not in key_set
    )
    ple_bf16 = ple.PLE_WEIGHT_KEY in key_set and f"{ple.PLE_MODULE_PATH}.weight_packed" not in key_set
    ple_ok = ple_packed if expect_ple_packed else ple_bf16

    embed_tokens_raw = ple.EMBED_TOKENS_KEY in key_set and f"{ple.EMBED_TOKENS_KEY}_packed" not in key_set
    lm_head_absent = "lm_head.weight" not in key_set and "model.lm_head.weight" not in key_set

    passed = (
        decoder_packed_ok == len(decoder_paths)
        and decoder_raw_present == 0
        and decoder_zp_present == (len(decoder_paths) if expect_decoder_zp else 0)
        and ple_ok
        and embed_tokens_raw
        and lm_head_absent
    )
    return {
        "passed": passed,
        "decoder_layers_expected": len(decoder_paths),
        "decoder_layers_packed_ok": decoder_packed_ok,
        "decoder_raw_weights_present": decoder_raw_present,
        "decoder_zero_points_present": decoder_zp_present,
        "expect_decoder_zp": expect_decoder_zp,
        "expect_ple_packed": expect_ple_packed,
        "ple_packed_ok": ple_packed,
        "ple_bf16_ok": ple_bf16,
        "embed_tokens_raw_present": embed_tokens_raw,
        "lm_head_tie_preserved": lm_head_absent,
    }


def _module_tensor_summary(mod: torch.nn.Module) -> tuple[dict[str, dict[str, Any]], int]:
    tensors: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for pname, p in list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False)):
        nb = int(p.numel() * p.element_size())
        tensors[pname] = {
            "shape": list(p.shape),
            "dtype": str(p.dtype),
            "device": str(p.device),
            "bytes": nb,
        }
        total_bytes += nb
    return tensors, total_bytes


def inspect_loaded_vllm_model(model: torch.nn.Module) -> dict[str, Any]:
    """Top-level serializable RPC executed inside vLLM EngineCore via ``LLM.apply_model``.

    Must remain a module-level function (never a closure) so ``vllm-0.32.0-1.3.0`` serializes it cleanly.
    """
    info: dict[str, Any] = {
        "torch_cuda_memory_allocated_bytes": int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else None,
        "torch_cuda_memory_reserved_bytes": int(torch.cuda.memory_reserved()) if torch.cuda.is_available() else None,
        "torch_cuda_max_memory_allocated_bytes": (
            int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
        ),
        "torch_cuda_memory_allocated_gib": (
            round(torch.cuda.memory_allocated() / (2**30), 4) if torch.cuda.is_available() else None
        ),
        "torch_cuda_max_memory_allocated_gib": (
            round(torch.cuda.max_memory_allocated() / (2**30), 4) if torch.cuda.is_available() else None
        ),
        "ple_module": None,
        "embed_tokens_module": None,
        "decoder_linears": {},
        "non_decoder_linears": {},
        "linear_kernel_histogram": {},
    }

    decoder_suffixes = {
        "gate_up_proj": "language_model.model.layers.0.mlp.gate_up_proj",
        "down_proj": "language_model.model.layers.0.mlp.down_proj",
        "qkv_proj": "language_model.model.layers.0.self_attn.qkv_proj",
        "o_proj": "language_model.model.layers.0.self_attn.o_proj",
    }
    non_decoder_suffixes = {
        "per_layer_model_projection": "language_model.model.per_layer_model_projection",
        "per_layer_input_gate": "language_model.model.layers.0.per_layer_input_gate",
        "per_layer_projection": "language_model.model.layers.0.per_layer_projection",
    }

    for name, mod in model.named_modules():
        qm = getattr(mod, "quant_method", None)
        qm_name = type(qm).__name__ if qm is not None else None
        scheme = getattr(mod, "scheme", None)
        scheme_name = type(scheme).__name__ if scheme is not None else None
        kernel = getattr(scheme, "kernel", None) if scheme is not None else None
        kernel_name = type(kernel).__name__ if kernel is not None else None

        if qm is not None and "Linear" in type(mod).__name__:
            hist_key = f"{qm_name}:{kernel_name or 'none'}"
            info["linear_kernel_histogram"][hist_key] = info["linear_kernel_histogram"].get(hist_key, 0) + 1

        if name.endswith("embed_tokens_per_layer"):
            tensors, total_bytes = _module_tensor_summary(mod)
            has_bf16_weight = any(k == "weight" and "bfloat16" in v["dtype"] for k, v in tensors.items())
            info["ple_module"] = {
                "module_path": name,
                "class": type(mod).__name__,
                "quant_method": qm_name,
                "tensors": tensors,
                "total_gpu_bytes": total_bytes,
                "total_gpu_gib": round(total_bytes / (2**30), 4),
                "has_bf16_weight": has_bf16_weight,
            }
        elif name.endswith("embed_tokens") and not name.endswith("embed_tokens_per_layer"):
            tensors, total_bytes = _module_tensor_summary(mod)
            info["embed_tokens_module"] = {
                "module_path": name,
                "class": type(mod).__name__,
                "quant_method": qm_name,
                "tensors": tensors,
                "total_gpu_bytes": total_bytes,
                "total_gpu_gib": round(total_bytes / (2**30), 4),
            }
        else:
            for label, suffix in decoder_suffixes.items():
                if label not in info["decoder_linears"] and name.endswith(suffix):
                    tensors, total_bytes = _module_tensor_summary(mod)
                    info["decoder_linears"][label] = {
                        "module_path": name,
                        "class": type(mod).__name__,
                        "quant_method": qm_name,
                        "scheme": scheme_name,
                        "kernel": kernel_name,
                        "tensors": tensors,
                        "total_gpu_bytes": total_bytes,
                    }
            for label, suffix in non_decoder_suffixes.items():
                if label not in info["non_decoder_linears"] and name.endswith(suffix):
                    tensors, total_bytes = _module_tensor_summary(mod)
                    info["non_decoder_linears"][label] = {
                        "module_path": name,
                        "class": type(mod).__name__,
                        "quant_method": qm_name,
                        "kernel": kernel_name,
                        "total_gpu_bytes": total_bytes,
                    }
            if "sample_vision_linear" not in info["non_decoder_linears"] and "vision_tower" in name and "Linear" in type(mod).__name__:
                info["non_decoder_linears"]["sample_vision_linear"] = {
                    "module_path": name,
                    "class": type(mod).__name__,
                    "quant_method": qm_name,
                    "kernel": kernel_name,
                }
            if "sample_audio_linear" not in info["non_decoder_linears"] and "audio_tower" in name and "Linear" in type(mod).__name__:
                info["non_decoder_linears"]["sample_audio_linear"] = {
                    "module_path": name,
                    "class": type(mod).__name__,
                    "quant_method": qm_name,
                    "kernel": kernel_name,
                }
    return info


def inspect_cuda_peak_memory(model: torch.nn.Module) -> dict[str, Any]:
    """Top-level serializable RPC to read post-generation peak CUDA memory from EngineCore."""
    del model
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    return {
        "cuda_available": True,
        "torch_cuda_memory_allocated_bytes": int(torch.cuda.memory_allocated()),
        "torch_cuda_memory_reserved_bytes": int(torch.cuda.memory_reserved()),
        "torch_cuda_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "torch_cuda_memory_allocated_gib": round(torch.cuda.memory_allocated() / (2**30), 4),
        "torch_cuda_max_memory_allocated_gib": round(torch.cuda.max_memory_allocated() / (2**30), 4),
    }


def evaluate_combined_dispatch_and_gates(
    served_entry: Mapping[str, Any],
    *,
    expected_decoder_kernel: str,
    expect_ple_quantized: bool,
    baseline_weights_gib: float,
    min_vram_drop_gib: float,
    min_parity_top1: float,
    parity_key: str,
) -> dict[str, Any]:
    """Check strict GPU dispatch, resident weight drop, and logprob parity gates."""
    rc_ok = served_entry.get("returncode") == 0
    body = served_entry.get("served") or {}
    gpu = body.get("gpu_inspect") or {}
    rpc_ok = bool(gpu) and body.get("gpu_inspect_error") is None

    ple_mod = gpu.get("ple_module") or {}
    emb_mod = gpu.get("embed_tokens_module") or {}
    dec = gpu.get("decoder_linears") or {}
    non_dec = gpu.get("non_decoder_linears") or {}

    if expect_ple_quantized:
        ple_ok = (
            ple_mod.get("quant_method") == "CompressedTensorsEmbeddingWNA16Int"
            and ple_mod.get("has_bf16_weight") is False
            and (ple_mod.get("total_gpu_bytes") or ple.STOCK_PLE_BYTES) < int(0.75 * ple.STOCK_PLE_BYTES)
        )
    else:
        ple_ok = ple_mod.get("quant_method") == "UnquantizedEmbeddingMethod"

    emb_ok = emb_mod.get("quant_method") == "UnquantizedEmbeddingMethod"
    gate_up_ok = (dec.get("gate_up_proj") or {}).get("kernel") == expected_decoder_kernel
    down_ok = (dec.get("down_proj") or {}).get("kernel") == expected_decoder_kernel
    non_dec_ok = bool(non_dec) and all(
        (m.get("quant_method") == "UnquantizedLinearMethod" or m.get("quant_method") is None)
        for m in non_dec.values()
    )
    dispatch_ok = bool(rpc_ok and ple_ok and emb_ok and gate_up_ok and down_ok and non_dec_ok)

    weights_gib = served_entry.get("weights_gib")
    vram_drop = round(baseline_weights_gib - weights_gib, 4) if weights_gib is not None else None
    vram_ok = bool(vram_drop is not None and vram_drop >= min_vram_drop_gib)

    parity = served_entry.get(parity_key) or {}
    top1 = parity.get("top1_agreement")
    finite_ok = not bool(body.get("has_non_finite_logprob")) and not bool(parity.get("has_non_finite"))
    parity_ok = bool(top1 is not None and top1 >= min_parity_top1 and finite_ok)

    return {
        "passed": bool(rc_ok and dispatch_ok and vram_ok and parity_ok),
        "returncode_ok": rc_ok,
        "rpc_ok": rpc_ok,
        "ple_dispatch_ok": ple_ok,
        "embed_tokens_unquantized_ok": emb_ok,
        "decoder_kernel_ok": bool(gate_up_ok and down_ok),
        "non_decoder_unquantized_ok": non_dec_ok,
        "dispatch_ok": dispatch_ok,
        "weights_gib": weights_gib,
        "baseline_weights_gib": baseline_weights_gib,
        "vram_drop_gib": vram_drop,
        "vram_drop_ok": vram_ok,
        "parity_key": parity_key,
        "top1_agreement": top1,
        "finite_ok": finite_ok,
        "parity_ok": parity_ok,
    }


# ---------------------------------------------------------------------------
# Combined Packer (inside GPU job)
# ---------------------------------------------------------------------------


def _quantize_ple_from_safetensors(
    source_dir: Path,
    ple_mode: str,
    pack_fn: Any,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Quantize ``embed_tokens_per_layer.weight`` in GPU chunks to ``int8_pack_g128`` or ``int4_pack_g128``."""
    scheme = PLE_SCHEME_SPECS[ple_mode]
    st_files = sorted(source_dir.glob("*.safetensors"))
    ple_shard: Optional[Path] = None
    for st_file in st_files:
        with safe_open(str(st_file), framework="pt") as handle:
            if ple.PLE_WEIGHT_KEY in handle.keys():
                ple_shard = st_file
                break
    if ple_shard is None:
        raise KeyError(f"{ple.PLE_WEIGHT_KEY} not found in {source_dir}")

    accum: dict[str, list[torch.Tensor]] = {}
    sq_err_sum = 0.0
    sq_ref_sum = 0.0
    max_abs_err = 0.0
    with safe_open(str(ple_shard), framework="pt") as handle:
        ple_slice = handle.get_slice(ple.PLE_WEIGHT_KEY)
        vocab, dim = tuple(ple_slice.get_shape())
        for start in range(0, vocab, ple.PACK_CHUNK_ROWS):
            end = min(vocab, start + ple.PACK_CHUNK_ROWS)
            chunk = ple_slice[start:end, :].to(device)
            qtensors, deq = ple.quantize_embedding_tensor(
                chunk,
                scheme,
                scale_dtype=torch.bfloat16,
                scale_ndim=2,
                pack_fn=pack_fn,
                weight_param_name="weight_packed",
            )
            diff = deq.float() - chunk.float()
            sq_err_sum += float(diff.square().sum())
            sq_ref_sum += float(chunk.float().square().sum())
            max_abs_err = max(max_abs_err, float(diff.abs().max()))
            for suffix, tensor in qtensors.items():
                if suffix != "weight_shape":
                    accum.setdefault(suffix, []).append(tensor.cpu())
            del chunk, deq, diff

    ple_tensors = {suffix: torch.cat(parts, dim=0) for suffix, parts in accum.items()}
    ple_tensors["weight_shape"] = torch.tensor([vocab, dim], dtype=torch.int64)
    full_tensors = {f"{ple.PLE_MODULE_PATH}.{k}": v for k, v in ple_tensors.items()}

    weight_bytes = int(ple_tensors["weight_packed"].numel() * ple_tensors["weight_packed"].element_size())
    meta_bytes = sum(int(v.numel() * v.element_size()) for k, v in ple_tensors.items() if k != "weight_packed")
    total_bytes = weight_bytes + meta_bytes
    stock_bytes = vocab * dim * 2
    stats = {
        "scheme_name": scheme["name"],
        "ple_shape": [vocab, dim],
        "stock_ple_bytes": stock_bytes,
        "serialized_ple_weight_bytes": weight_bytes,
        "serialized_ple_metadata_bytes": meta_bytes,
        "serialized_ple_total_bytes": total_bytes,
        "serialized_ple_savings_gib": round((stock_bytes - total_bytes) / (2**30), 4),
        "effective_ple_bpw": round(total_bytes * 8.0 / (vocab * dim), 4),
        "ple_rel_rmse": round(math.sqrt(sq_err_sum / max(sq_ref_sum, 1e-30)), 6),
        "ple_max_abs_err": round(max_abs_err, 6),
    }
    return full_tensors, stats


def pack_combined_checkpoint(args: argparse.Namespace) -> int:
    """Pack any #21C3 checkpoint config into ``args.out_dir`` with full SHA & key-accounting assertions."""
    started = time.monotonic()
    config_name = str(args.config)
    if config_name not in CONFIG_NAMES:
        raise ValueError(f"unsupported config {config_name!r}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pack_to_int32, unpack_from_int32, ct_version = packed_probe._packer()
    modules = json.loads(MODULE_MANIFEST.read_text(encoding="utf-8"))["modules"]
    paths = [str(m["path"]) for m in modules if m["quantized"]]
    keys = [f"{p}.weight" for p in paths]
    decoder_set = set(keys)

    master_dir = Path(args.master)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs_verified: dict[str, Any] = {"config": config_name, "compressed_tensors": ct_version}
    packed_decoder: dict[str, torch.Tensor] = {}
    decoder_digests: dict[str, bytes] = {}
    b1_spec: Optional[dict[str, Any]] = None
    checks: dict[str, Any] = {
        "layers": len(paths),
        "on_grid": 0,
        "snap_equals_export": 0,
        "dequantizes_exact": 0,
        "max_dequant_abs_diff": 0.0,
        "params": 0,
        "scales": 0,
        "zero_point_elems": 0,
        "code_bits": 0,
        "packed_word_bits": 0,
    }

    is_arm_b = config_name in ("arm_b_marlin_ple_int8", "arm_b_marlin_ple_int4", "arm_b_mixed_w3w4_humming")
    is_5c = config_name in ("5c_humming_ple_int8", "5c_humming_ple_int4")
    is_5d = config_name == "5d_signed8_humming"
    ple_mode: Optional[str] = (
        "int8" if config_name.endswith("_ple_int8") else ("int4" if config_name.endswith("_ple_int4") else None)
    )

    if is_arm_b:
        snapped_dir = Path(args.snapped)
        clip_file = Path(args.clip_factors)
        inputs_verified["arm_b_master_sha256"] = c1.verify_sha256(
            master_dir / "model.safetensors", c1.EXPECTED_ARM_B_MASTER_SHA256, "Arm B-350 master"
        )
        inputs_verified["arm_b_snapped_file_sha256"] = c1.verify_sha256(
            snapped_dir / "model.safetensors", c1.EXPECTED_ARM_B_SNAPPED_FILE_SHA256, "Arm B-350 snapped export"
        )
        inputs_verified["clip_factors_sha256"] = c1.verify_sha256(
            clip_file, c1.EXPECTED_CLIP_FACTORS_SHA256, "B1 clip factors"
        )
        b1_spec = fixed_clip.load_exploratory_quantizer(args.exploratory_quantizer)
        b1_spec["clip_factors"]["file"] = str(clip_file)
        group_size = int(b1_spec["group_size"])
        assert group_size == 64, f"expected B1 group_size=64, got {group_size}"

        with contextlib.ExitStack() as stack:
            masters = fixed_clip_health.open_weights(stack, master_dir, keys)
            exported = fixed_clip_health.open_weights(stack, snapped_dir, keys)
            policies = b1_spec["scale_policy_by_kind"]
            fixed_paths = [p for p in paths if policies[p.rsplit(".", 1)[-1]] == fixed_clip.SCALE_POLICIES[1]]
            shapes = {
                p: (
                    masters[f"{p}.weight"].get_slice(f"{p}.weight").get_shape()[0],
                    masters[f"{p}.weight"].get_slice(f"{p}.weight").get_shape()[1] // group_size,
                )
                for p in fixed_paths
            }
            indices, binding = fixed_clip.verify_clip_factors(b1_spec, shapes)
            table = torch.tensor(binding["factors"], dtype=torch.float32, device=device)

            for path, key in zip(paths, keys):
                bits = packed_probe.layer_bits("native_w3_w4", b1_spec, path)
                factors = table[indices[path].to(device=device, dtype=torch.int64)] if path in indices else None
                master_w = masters[key].get_tensor(key).to(device)
                export_w = exported[key].get_tensor(key).to(device)
                snap = snap_weight(master_w, bits, group_size, SCALE_CLAMP_MIN, factors, True)
                decoder_digests[key] = bf16_bytes_sha256(export_w)
                checks["on_grid"] += 1
                checks["snap_equals_export"] += int(packed_probe._equal_bytes(snap.snapped_weight, export_w))
                scales = snap.scales.to(torch.bfloat16)

                if config_name == "arm_b_mixed_w3w4_humming" and bits == 3:
                    u3 = c1.encode_signed_int3(snap.codes).cpu()
                    wp = c1.pack_dense_int3(u3, packed_dim=1)
                    exact, _, max_diff = c1._verify_dense_int3_dequant(
                        wp, scales.cpu(), export_w.cpu(), group_size=group_size
                    )
                    checks["dequantizes_exact"] += int(exact)
                    checks["max_dequant_abs_diff"] = max(checks["max_dequant_abs_diff"], max_diff)
                else:
                    word = pack_to_int32(snap.codes, packed_probe.CONTAINER_BITS)
                    back = unpack_from_int32(word, packed_probe.CONTAINER_BITS, torch.Size(snap.codes.shape)).to(device)
                    deq = back.to(torch.bfloat16) * scales.repeat_interleave(group_size, dim=1)
                    exact = packed_probe._equal_bytes(deq, export_w)
                    checks["dequantizes_exact"] += int(exact)
                    checks["max_dequant_abs_diff"] = max(
                        checks["max_dequant_abs_diff"], float((deq.float() - export_w.float()).abs().max().item())
                    )
                    wp = word.cpu()

                checks["params"] += snap.codes.numel()
                checks["scales"] += scales.numel()
                checks["code_bits"] += bits * snap.codes.numel()
                checks["packed_word_bits"] += wp.numel() * 32 + scales.numel() * 16
                packed_decoder[f"{path}.weight_packed"] = wp
                packed_decoder[f"{path}.weight_scale"] = scales.cpu()
                packed_decoder[f"{path}.weight_shape"] = torch.tensor(list(snap.codes.shape), dtype=torch.int64)

        decoder_sha = c1.named_digest_sha256(decoder_digests)
        if decoder_sha != c1.EXPECTED_ARM_B_DECODER_SHA256:
            raise RuntimeError(f"Arm B decoder SHA mismatch: {decoder_sha} != {c1.EXPECTED_ARM_B_DECODER_SHA256}")
        if checks["snap_equals_export"] != 258 or checks["dequantizes_exact"] != 258:
            raise RuntimeError(f"Arm B pack parity failed: {checks}")
        non_decoder_source = snapped_dir
    else:
        assert is_5c or is_5d
        moments_path = Path(args.moments)
        inputs_verified["b1_master_sha256"] = c1.verify_sha256(
            master_dir / "model.safetensors", c1.EXPECTED_B1_MASTER_SHA256, "B1-600 master"
        )
        inputs_verified["b1_moments_sha256"] = c1.verify_sha256(
            moments_path, c1.EXPECTED_B1_MOMENTS_SHA256, "B1 activation moments"
        )
        ch_weights = c1.load_channel_weights(moments_path, paths)
        src = rep.TensorSource(master_dir)
        group_size = 32
        snap_kind = "affine8_int3_iter" if is_5c else "signed8_iter"
        for path, key in zip(paths, keys):
            w = src.get(key).to(device)
            gs = rep.snap_uniform(w, snap_kind, ch_weights[path].to(device))
            verify_on_grid(gs)
            checks["on_grid"] += 1
            checks["snap_equals_export"] += 1
            snapped_cpu = gs.snapped_weight.cpu()
            decoder_digests[key] = bf16_bytes_sha256(snapped_cpu)
            scales = gs.scales.to(torch.bfloat16).cpu()
            if is_5c:
                u3 = gs.codes.to(torch.uint8).cpu()
                zp_u3 = gs.offsets.to(torch.uint8).cpu()
                wp = c1.pack_dense_int3(u3, packed_dim=1)
                zpp: Optional[torch.Tensor] = c1.pack_dense_int3(zp_u3, packed_dim=0)
            else:
                u3 = c1.encode_signed_int3(gs.codes).cpu()
                wp = c1.pack_dense_int3(u3, packed_dim=1)
                zpp = None
            exact, _, max_diff = c1._verify_dense_int3_dequant(
                wp, scales, snapped_cpu, group_size=group_size, zero_point_packed=zpp
            )
            checks["dequantizes_exact"] += int(exact)
            checks["max_dequant_abs_diff"] = max(checks["max_dequant_abs_diff"], max_diff)
            checks["params"] += snapped_cpu.numel()
            checks["scales"] += scales.numel()
            checks["code_bits"] += 3 * snapped_cpu.numel()
            zp_bits = zpp.numel() * 32 if zpp is not None else 0
            if zpp is not None:
                checks["zero_point_elems"] += scales.numel()
            checks["packed_word_bits"] += wp.numel() * 32 + scales.numel() * 16 + zp_bits
            packed_decoder[f"{path}.weight_packed"] = wp
            packed_decoder[f"{path}.weight_scale"] = scales
            packed_decoder[f"{path}.weight_shape"] = torch.tensor(list(snapped_cpu.shape), dtype=torch.int64)
            if zpp is not None:
                packed_decoder[f"{path}.weight_zero_point"] = zpp

        decoder_sha = c1.named_digest_sha256(decoder_digests)
        expected_sha = EXPECTED_5C_NOSMOOTH_SHA256 if is_5c else EXPECTED_5D_SIGNED8_SHA256
        if decoder_sha != expected_sha:
            raise RuntimeError(f"{config_name} decoder SHA mismatch: {decoder_sha} != {expected_sha}")
        if checks["dequantizes_exact"] != 258:
            raise RuntimeError(f"{config_name} dense INT3 pack parity failed: {checks}")
        non_decoder_source = master_dir

    # Optional PLE quantization (Priority 1 & Priority 2)
    ple_tensors: dict[str, torch.Tensor] = {}
    ple_stats: Optional[dict[str, Any]] = None
    if ple_mode is not None:
        ple_tensors, ple_stats = _quantize_ple_from_safetensors(non_decoder_source, ple_mode, pack_to_int32, device)

    # Gather all untouched non-decoder tensors (and exclude raw PLE weight if quantized)
    skip_keys = set(decoder_set)
    if ple_mode is not None:
        skip_keys.add(ple.PLE_WEIGHT_KEY)

    rest: dict[str, torch.Tensor] = {}
    embed_tokens_sha: Optional[str] = None
    for st_file in sorted(non_decoder_source.glob("*.safetensors")):
        with safe_open(str(st_file), framework="pt") as handle:
            for k in handle.keys():
                if k in skip_keys:
                    continue
                t = handle.get_tensor(k)
                rest[k] = t
                if k == ple.EMBED_TOKENS_KEY:
                    embed_tokens_sha = ple._tensor_sha256(t)

    if embed_tokens_sha != EXPECTED_EMBED_TOKENS_SHA256:
        raise RuntimeError(f"embed_tokens SHA mismatch: {embed_tokens_sha} != {EXPECTED_EMBED_TOKENS_SHA256}")

    all_tensors = {**rest, **packed_decoder, **ple_tensors}
    key_audit = audit_combined_tensor_keys(
        list(all_tensors.keys()),
        paths,
        expect_decoder_zp=is_5c,
        expect_ple_packed=(ple_mode is not None),
    )
    if not key_audit["passed"]:
        raise RuntimeError(f"combined tensor-key audit failed: {key_audit}")

    save_file(all_tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    for aux in non_decoder_source.iterdir():
        if aux.is_file() and not aux.name.endswith(".safetensors") and aux.name != "config.json":
            shutil.copy2(aux, out_dir / aux.name)

    base_config = json.loads((non_decoder_source / "config.json").read_text(encoding="utf-8"))
    qcfg = build_combined_quantization_config(config_name, modules, b1_spec=b1_spec)
    (out_dir / "config.json").write_text(
        json.dumps({**base_config, "quantization_config": qcfg}, indent=2) + "\n", encoding="utf-8"
    )

    decoder_weight_bytes = sum(
        t.numel() * t.element_size() for k, t in packed_decoder.items() if k.endswith(".weight_packed")
    )
    decoder_meta_bytes = sum(
        t.numel() * t.element_size() for k, t in packed_decoder.items() if not k.endswith(".weight_packed")
    )
    nominal_bpw = (checks["code_bits"] + checks["scales"] * 16 + checks["zero_point_elems"] * 3) / checks["params"]
    physical_bpw = checks["packed_word_bits"] / checks["params"]
    serialized_bytes = (out_dir / "model.safetensors").stat().st_size

    report = {
        "config": config_name,
        "inputs_verified": inputs_verified,
        "served_decoder_linear_sha256": decoder_sha,
        "embed_tokens_sha256": embed_tokens_sha,
        "embed_tokens_unchanged": True,
        "checks": checks,
        "key_audit": key_audit,
        "numerical_decoder_bpw": nominal_bpw,
        "physical_decoder_bpw": physical_bpw,
        "decoder_packed_weight_bytes": decoder_weight_bytes,
        "decoder_metadata_bytes": decoder_meta_bytes,
        "ple_stats": ple_stats,
        "serialized_checkpoint_bytes": serialized_bytes,
        "serialized_checkpoint_gib": round(serialized_bytes / (2**30), 4),
        "quantization_config_summary": {
            "format": qcfg["format"],
            "groups": {k: {"targets": v["targets"], "weights": v["weights"]} for k, v in qcfg["config_groups"].items()},
            "ignore_count": len(qcfg["ignore"]),
        },
        "out_dir": str(out_dir),
        "seconds": round(time.monotonic() - started, 1),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "config": config_name,
                "decoder_sha": decoder_sha[:16],
                "serialized_gib": report["serialized_checkpoint_gib"],
                "physical_decoder_bpw": round(physical_bpw, 5),
                "ple_bpw": ple_stats["effective_ple_bpw"] if ple_stats else 16.0,
                "key_audit_passed": key_audit["passed"],
                "seconds": report["seconds"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Serve Probe (live EngineCore RPC + parity + warmed-up c=1 latency + 32p tp)
# ---------------------------------------------------------------------------


def serve_probe(args: argparse.Namespace) -> int:
    """Load packed model in unmodified vLLM 0.32; inspect live GPU tensors, parity, warmed-up c=1 latency & 32p tp."""
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    started = time.monotonic()
    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        max_model_len=packed_probe.MAX_MODEL_LEN,
        gpu_memory_utilization=packed_probe.GPU_MEMORY_UTILIZATION,
        seed=0,
        enable_prefix_caching=False,
    )
    load_seconds = time.monotonic() - started

    gpu_inspect: Any = None
    gpu_inspect_error: Optional[str] = None
    try:
        raw_inspect = llm.apply_model(inspect_loaded_vllm_model)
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

    # 1. Exact 8-prompt logprob parity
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

    # 2. Untimed warmup prompt before c=1 decode latency to exclude Triton/CUDA JIT compile spike!
    warmup_params = SamplingParams(temperature=0.0, max_tokens=WARMUP_MAX_TOKENS, skip_special_tokens=False)
    t_warm = time.monotonic()
    _ = llm.generate([encode_row(prompts["latency"][0])], warmup_params)
    warmup_seconds = round(time.monotonic() - t_warm, 4)

    # 3. Warmed-up single-request decode latency (c=1, 4 prompts, greedy max_tokens=256)
    lat_params = SamplingParams(temperature=0.0, max_tokens=ple.LATENCY_MAX_TOKENS, skip_special_tokens=False)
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
        "warmed_up": True,
        "warmup_seconds": warmup_seconds,
        "prompts": len(lat_records),
        "max_tokens": ple.LATENCY_MAX_TOKENS,
        "concurrency": 1,
        "median_ms_per_token": round(statistics.median(valid_ms), 3) if valid_ms else None,
        "mean_ms_per_token": round(statistics.fmean(valid_ms), 3) if valid_ms else None,
        "records": lat_records,
    }

    # 4. Controlled 32-prompt x 1,024-token throughput
    sampled = [
        SamplingParams(**packed_probe.SAMPLING, max_tokens=packed_probe.THROUGHPUT_MAX_TOKENS, seed=int(row["seed"]))
        for row in prompts["throughput"]
    ]
    t0 = time.monotonic()
    outputs = llm.generate([encode_row(r) for r in prompts["throughput"]], sampled)
    seconds = time.monotonic() - t0
    generated = sum(len(output.outputs[0].token_ids) for output in outputs)

    post_gen_cuda: Any = None
    try:
        raw_peak = llm.apply_model(inspect_cuda_peak_memory)
        post_gen_cuda = raw_peak[0] if isinstance(raw_peak, list) and raw_peak else raw_peak
    except Exception:
        post_gen_cuda = None

    result = {
        "model": str(args.model),
        "load_seconds": round(load_seconds, 2),
        "nvidia_smi_used_total_mib": memory,
        "gpu_inspect": gpu_inspect,
        "gpu_inspect_error": gpu_inspect_error,
        "post_gen_cuda": post_gen_cuda,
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


def run_vllm_eval(
    model_dir: Path,
    requests_jsonl: Path,
    sanity: Sequence[Mapping[str, Any]],
    out_dir: Path,
    tag: str,
    *,
    concurrency: int = 96,
) -> dict[str, Any]:
    """Serve ``model_dir`` via unmodified ``vllm serve`` and answer all requests in ``requests_jsonl``."""
    if modal_eval._healthy():
        raise RuntimeError(f"a server already answers on port {modal_eval.VLLM_PORT}")
    started = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    server_log = out_dir / f"{tag}.server.log"
    out_jsonl = out_dir / f"{tag}.completions.jsonl"
    summary: dict[str, Any] = {"tag": tag, "model": str(model_dir), "passed": False}
    requests = [json.loads(ln) for ln in requests_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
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
                        print(f"[{tag}] {done}/{len(requests)} answered, {tokens:,} tok, {tokens / max(dt, 1e-3):,.0f} tok/s", flush=True)
            dt = time.monotonic() - t0
            records = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            failed = [r for r in records if "error" in r]
            answered = [r for r in records if "error" not in r]
            mismatches = sum(r["prompt_tokens_match"] is False for r in answered)
            empty_count = sum(not str(r.get("text") or "").strip() for r in answered)
            summary.update(
                {
                    "requests": len(requests),
                    "generation_seconds": round(dt, 1),
                    "completion_tokens": tokens,
                    "tokens_per_second": round(tokens / dt, 1) if dt > 0 else None,
                    "failed_requests": len(failed),
                    "first_errors": [r["error"] for r in failed[:3]],
                    "empty_completions": empty_count,
                    "truncated": sum(bool(r["truncated"]) for r in answered),
                    "prompt_token_mismatches": mismatches,
                    "completions_file": out_jsonl.name,
                    "passed": not failed and mismatches == 0 and empty_count == 0 and len(answered) == len(requests),
                }
            )
            return summary
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=15)
            time.sleep(3)
            (out_dir / f"{tag}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# In-Job Drivers (Job 1, Job 2, Bounded Mixed Retry, Bounded 5d Screen, Int4 Eval)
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
        **c1.log_facts(text),
    }


def _load_parity_ref(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    parity = data.get("parity")
    if not isinstance(parity, list) or len(parity) != 8:
        raise ValueError(f"expected 8 parity records in {path}, got {type(parity)}")
    return parity


def _compare_against_refs(
    body: Optional[Mapping[str, Any]],
    refs: Mapping[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not body or not isinstance(body.get("parity"), list):
        return out
    for key, ref_records in refs.items():
        cmp = packed_probe.compare_logprobs(ref_records, body["parity"])
        cmp["has_non_finite"] = bool(body.get("has_non_finite_logprob"))
        out[key] = cmp
    return out


def _compact_served_entry(entry: dict[str, Any], tag: str) -> dict[str, Any]:
    body = entry.get("served")
    if isinstance(body, dict) and isinstance(body.get("parity"), list):
        entry = {**entry, "served": {**body, "parity": f"{len(body['parity'])} records in {tag}.json"}}
    return entry


def _publish_dir(out: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for item in out.iterdir():
        if item.is_file():
            shutil.copy2(item, dest / item.name)


def _prepare_prompts_bundle(requests_path: Path, out: Path) -> Path:
    all_reqs = [json.loads(ln) for ln in requests_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bundle = packed_probe.probe_prompts(all_reqs)
    bundle["latency"] = ple.latency_prompts(all_reqs)
    prompts_file = out / "prompts_probe.json"
    prompts_file.write_text(json.dumps(bundle) + "\n", encoding="utf-8")
    return prompts_file


def run_job1(args: argparse.Namespace) -> int:
    """Job 1: Priority 1 (Arm B-350 Marlin + INT8 PLE -> gated INT4 PLE) + optional Priority 3B (mixed W3/W4 g=64)."""
    started = time.monotonic()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    budget_seconds = int(plan.get("budget_seconds") or (JOB1_MAX_TIMEOUT_MIN * 60))
    work = Path(WORK_DIR)
    out = Path(args.out_dir)
    publish_dir = Path(args.publish_dir) / str(plan.get("publish_subdir") or "job1")
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    me = [sys.executable, "-u", str(Path(__file__).resolve())]

    report: dict[str, Any] = {
        "job": "job1_arm_b_marlin_ple",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "budget_seconds": budget_seconds,
        "configs": {},
        "gates": {},
        "verdicts": {},
        "tmp_cleaned": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "job1_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        _publish_dir(out, publish_dir)

    def remaining() -> float:
        return budget_seconds - (time.monotonic() - started)

    try:
        prompts_file = _prepare_prompts_bundle(Path(plan["requests"]), out)
        refs = {
            "parity_against_arm_b_snapped_bf16": _load_parity_ref(Path(plan["ref_arm_b_snapped_parity"])),
            "parity_against_arm_b_marlin_bf16_ple": _load_parity_ref(Path(plan["ref_arm_b_marlin_parity"])),
        }

        # Copy Arm B-350 snapped + master to fast local /tmp NVMe once for all Job 1 packs
        t_cp = time.monotonic()
        master_local = work / "arm_b_master"
        snapped_local = work / "arm_b_snapped"
        shutil.copytree(plan["arm_b_master"], master_local)
        shutil.copytree(plan["arm_b_snapped"], snapped_local)
        report["local_stage_seconds"] = round(time.monotonic() - t_cp, 1)
        publish()

        # --- Config 1: Arm B-350 Marlin + INT8 PLE ---
        c1_dir = work / "arm_b_marlin_ple_int8"
        c1_pack_json = out / "arm_b_marlin_ple_int8_pack.json"
        c1_pack_child = _child(
            [
                *me, "pack", "--config", "arm_b_marlin_ple_int8",
                "--master", str(master_local), "--snapped", str(snapped_local),
                "--clip-factors", plan["clip_factors"],
                "--exploratory-quantizer", str(REPO_ROOT / B1_QUANTIZER_REL),
                "--out-dir", str(c1_dir), "--out", str(c1_pack_json),
            ],
            out / "arm_b_marlin_ple_int8_pack.log",
            PACK_TIMEOUT_SECONDS,
        )
        c1_pack = json.loads(c1_pack_json.read_text(encoding="utf-8")) if c1_pack_json.exists() else {}
        c1_rec: dict[str, Any] = {"pack": {**c1_pack, "child": c1_pack_child}, "serve_probe": None, "eval_710": None}
        report["configs"]["arm_b_marlin_ple_int8"] = c1_rec
        publish()
        if c1_pack_child["returncode"] != 0:
            report["verdicts"]["arm_b_marlin_ple_int8"] = "PACK_FAILED"
            return 1

        if plan.get("skip_int8_probe"):
            c1_gate = {"passed": True, "skipped_already_verified_in_job1a": True}
            report["gates"]["arm_b_marlin_ple_int8_probe"] = c1_gate
            publish()
        else:
            c1_srv_json = out / "arm_b_marlin_ple_int8.json"
            c1_srv_child = _child(
                [*me, "serve-probe", "--model", str(c1_dir), "--prompts", str(prompts_file), "--out", str(c1_srv_json)],
                out / "arm_b_marlin_ple_int8.log",
                SERVE_PROBE_TIMEOUT_SECONDS,
            )
            c1_srv_body = json.loads(c1_srv_json.read_text(encoding="utf-8")) if c1_srv_json.exists() else None
            c1_srv = {**c1_srv_child, "served": c1_srv_body, **_compare_against_refs(c1_srv_body, refs)}
            c1_gate = evaluate_combined_dispatch_and_gates(
                c1_srv,
                expected_decoder_kernel="MarlinLinearKernel",
                expect_ple_quantized=True,
                baseline_weights_gib=REF_ARM_B_MARLIN_WEIGHTS_GIB,
                min_vram_drop_gib=INT8_MIN_VRAM_DROP_GIB,
                min_parity_top1=INT8_MIN_PARITY_TOP1,
                parity_key="parity_against_arm_b_marlin_bf16_ple",
            )
            c1_gate["parity_vs_snapped_top1"] = (c1_srv.get("parity_against_arm_b_snapped_bf16") or {}).get("top1_agreement")
            c1_gate["parity_vs_snapped_ok"] = bool(
                (c1_gate["parity_vs_snapped_top1"] or 0.0) >= INT8_MIN_PARITY_TOP1
            )
            c1_gate["passed"] = bool(c1_gate["passed"] and c1_gate["parity_vs_snapped_ok"])
            c1_rec["serve_probe"] = _compact_served_entry(c1_srv, "arm_b_marlin_ple_int8")
            report["gates"]["arm_b_marlin_ple_int8_probe"] = c1_gate
            publish()

        int8_eval_ok = False
        if c1_gate["passed"]:
            eval_res = run_vllm_eval(
                c1_dir,
                Path(plan["requests"]),
                plan.get("sanity") or [],
                out,
                "arm_b_marlin_ple_int8_seed0_710",
                concurrency=int(plan.get("concurrency", 96)),
            )
            c1_rec["eval_710"] = eval_res
            int8_eval_ok = bool(eval_res.get("passed"))
            report["verdicts"]["arm_b_marlin_ple_int8"] = (
                "VERIFIED_COMBINED_MARLIN_PLE_INT8" if int8_eval_ok else "EVAL_FAILED"
            )
        else:
            report["verdicts"]["arm_b_marlin_ple_int8"] = "GATE_FAILED"
        shutil.rmtree(c1_dir, ignore_errors=True)
        c1_rec["tmp_dir_deleted"] = not c1_dir.exists()
        publish()

        # --- Config 2: Arm B-350 Marlin + INT4 PLE (STRICTLY GATED on Config 1!) ---
        if c1_gate["passed"] and int8_eval_ok:
            c2_dir = work / "arm_b_marlin_ple_int4"
            c2_pack_json = out / "arm_b_marlin_ple_int4_pack.json"
            c2_pack_child = _child(
                [
                    *me, "pack", "--config", "arm_b_marlin_ple_int4",
                    "--master", str(master_local), "--snapped", str(snapped_local),
                    "--clip-factors", plan["clip_factors"],
                    "--exploratory-quantizer", str(REPO_ROOT / B1_QUANTIZER_REL),
                    "--out-dir", str(c2_dir), "--out", str(c2_pack_json),
                ],
                out / "arm_b_marlin_ple_int4_pack.log",
                PACK_TIMEOUT_SECONDS,
            )
            c2_pack = json.loads(c2_pack_json.read_text(encoding="utf-8")) if c2_pack_json.exists() else {}
            c2_rec: dict[str, Any] = {"pack": {**c2_pack, "child": c2_pack_child}, "serve_probe": None, "eval": None}
            report["configs"]["arm_b_marlin_ple_int4"] = c2_rec
            publish()
            if c2_pack_child["returncode"] == 0:
                c2_srv_json = out / "arm_b_marlin_ple_int4.json"
                c2_srv_child = _child(
                    [*me, "serve-probe", "--model", str(c2_dir), "--prompts", str(prompts_file), "--out", str(c2_srv_json)],
                    out / "arm_b_marlin_ple_int4.log",
                    SERVE_PROBE_TIMEOUT_SECONDS,
                )
                c2_srv_body = json.loads(c2_srv_json.read_text(encoding="utf-8")) if c2_srv_json.exists() else None
                c2_srv = {**c2_srv_child, "served": c2_srv_body, **_compare_against_refs(c2_srv_body, refs)}
                c2_gate = evaluate_combined_dispatch_and_gates(
                    c2_srv,
                    expected_decoder_kernel="MarlinLinearKernel",
                    expect_ple_quantized=True,
                    baseline_weights_gib=REF_ARM_B_MARLIN_WEIGHTS_GIB,
                    min_vram_drop_gib=INT4_MIN_VRAM_DROP_GIB,
                    min_parity_top1=INT4_MIN_PARITY_TOP1,
                    parity_key="parity_against_arm_b_marlin_bf16_ple",
                )
                c2_rec["serve_probe"] = _compact_served_entry(c2_srv, "arm_b_marlin_ple_int4")
                report["gates"]["arm_b_marlin_ple_int4_probe"] = c2_gate
                publish()

                rem = remaining()
                report["remaining_seconds_before_int4_eval"] = round(rem, 1)
                if c2_gate["passed"]:
                    if rem >= 600:
                        eval_res2 = run_vllm_eval(
                            c2_dir,
                            Path(plan["requests"]),
                            plan.get("sanity") or [],
                            out,
                            "arm_b_marlin_ple_int4_seed0_710",
                            concurrency=int(plan.get("concurrency", 96)),
                        )
                        c2_rec["eval"] = {"mode": "full_710", **eval_res2}
                        report["verdicts"]["arm_b_marlin_ple_int4"] = (
                            "VERIFIED_COMBINED_MARLIN_PLE_INT4" if eval_res2.get("passed") else "EVAL_FAILED"
                        )
                    elif rem >= 420:
                        eval_res2 = run_vllm_eval(
                            c2_dir,
                            Path(plan["screen_requests"]),
                            plan.get("sanity") or [],
                            out,
                            "arm_b_marlin_ple_int4_seed0_390",
                            concurrency=int(plan.get("concurrency", 96)),
                        )
                        c2_rec["eval"] = {"mode": "screen_390", **eval_res2}
                        report["verdicts"]["arm_b_marlin_ple_int4"] = (
                            "VERIFIED_COMBINED_MARLIN_PLE_INT4_SCREEN390" if eval_res2.get("passed") else "EVAL_FAILED"
                        )
                    else:
                        c2_rec["eval"] = {"mode": "deferred", "remaining_seconds": round(rem, 1)}
                        report["verdicts"]["arm_b_marlin_ple_int4"] = "PROBE_VERIFIED_EVAL_DEFERRED"
                else:
                    report["verdicts"]["arm_b_marlin_ple_int4"] = "GATE_FAILED"
            else:
                report["verdicts"]["arm_b_marlin_ple_int4"] = "PACK_FAILED"
            shutil.rmtree(c2_dir, ignore_errors=True)
            c2_rec["tmp_dir_deleted"] = not c2_dir.exists()
            publish()
        else:
            report["verdicts"]["arm_b_marlin_ple_int4"] = "SKIPPED_INT8_GATE_NOT_PASSED"

        # --- Priority 3B: Optional Arm B-350 mixed W3/W4 (g=64) Humming retry if >= 9 min remain ---
        rem_3b = remaining()
        report["remaining_seconds_before_mixed_w3w4"] = round(rem_3b, 1)
        if plan.get("skip_mixed_w3w4"):
            report["verdicts"]["arm_b_mixed_w3w4_humming"] = "SKIPPED_ALREADY_RAN_IN_JOB1A"
        elif rem_3b >= 540:
            _run_mixed_w3w4_step(
                me=me,
                master_local=master_local,
                snapped_local=snapped_local,
                clip_factors=plan["clip_factors"],
                prompts_file=prompts_file,
                refs=refs,
                work=work,
                out=out,
                report=report,
                publish=publish,
            )
        else:
            report["verdicts"]["arm_b_mixed_w3w4_humming"] = f"DEFERRED_TO_BOUNDED_12M_JOB (remaining={rem_3b:.1f}s)"
        publish()
        return 0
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


def _run_mixed_w3w4_step(
    *,
    me: list[str],
    master_local: Path,
    snapped_local: Path,
    clip_factors: str,
    prompts_file: Path,
    refs: Mapping[str, list[dict[str, Any]]],
    work: Path,
    out: Path,
    report: dict[str, Any],
    publish: Any,
) -> None:
    """Pack Arm B-350 mixed W3/W4 (g=64) and test unmodified vLLM 0.32 load/dispatch cleanly."""
    mx_dir = work / "arm_b_mixed_w3w4_humming"
    mx_pack_json = out / "arm_b_mixed_w3w4_pack.json"
    mx_pack_child = _child(
        [
            *me, "pack", "--config", "arm_b_mixed_w3w4_humming",
            "--master", str(master_local), "--snapped", str(snapped_local),
            "--clip-factors", clip_factors,
            "--exploratory-quantizer", str(REPO_ROOT / B1_QUANTIZER_REL),
            "--out-dir", str(mx_dir), "--out", str(mx_pack_json),
        ],
        out / "arm_b_mixed_w3w4_pack.log",
        PACK_TIMEOUT_SECONDS,
    )
    mx_pack = json.loads(mx_pack_json.read_text(encoding="utf-8")) if mx_pack_json.exists() else {}
    mx_rec: dict[str, Any] = {"pack": {**mx_pack, "child": mx_pack_child}, "serve_probe": None}
    report["configs"]["arm_b_mixed_w3w4_humming"] = mx_rec
    publish()
    try:
        if mx_pack_child["returncode"] != 0:
            report["verdicts"]["arm_b_mixed_w3w4_humming"] = "FAILED_AT_PACKING"
            return
        mx_srv_json = out / "arm_b_mixed_w3w4_humming.json"
        mx_srv_child = _child(
            [*me, "serve-probe", "--model", str(mx_dir), "--prompts", str(prompts_file), "--out", str(mx_srv_json)],
            out / "arm_b_mixed_w3w4_humming.log",
            SERVE_PROBE_TIMEOUT_SECONDS,
        )
        mx_srv_body = json.loads(mx_srv_json.read_text(encoding="utf-8")) if mx_srv_json.exists() else None
        mx_srv = {**mx_srv_child, "served": mx_srv_body, **_compare_against_refs(mx_srv_body, refs)}
        mx_rec["serve_probe"] = _compact_served_entry(mx_srv, "arm_b_mixed_w3w4_humming")
        if mx_srv_child["returncode"] != 0:
            report["verdicts"]["arm_b_mixed_w3w4_humming"] = "REFUSED_BY_UNMODIFIED_VLLM"
        else:
            p_snap = (mx_srv.get("parity_against_arm_b_snapped_bf16") or {}).get("top1_agreement") or 0.0
            finite = not bool((mx_srv_body or {}).get("has_non_finite_logprob"))
            report["verdicts"]["arm_b_mixed_w3w4_humming"] = (
                "VERIFIED_MIXED_W3W4" if (finite and p_snap >= 0.95) else "LOADED_PARITY_BELOW_THRESHOLD"
            )
    finally:
        shutil.rmtree(mx_dir, ignore_errors=True)
        mx_rec["tmp_dir_deleted"] = not mx_dir.exists()
        publish()


def run_mixed_job(args: argparse.Namespace) -> int:
    """Dedicated bounded 12m HF job for Priority 3B (Arm B-350 mixed W3/W4 g=64 Humming retry)."""
    started = time.monotonic()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    work = Path(WORK_DIR)
    out = Path(args.out_dir)
    publish_dir = Path(args.publish_dir) / "mixed_w3w4"
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    me = [sys.executable, "-u", str(Path(__file__).resolve())]
    report: dict[str, Any] = {
        "job": "job_mixed_w3w4_arm_b",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "configs": {},
        "verdicts": {},
        "tmp_cleaned": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "mixed_w3w4_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        _publish_dir(out, publish_dir)

    try:
        prompts_file = _prepare_prompts_bundle(Path(plan["requests"]), out)
        refs = {
            "parity_against_arm_b_snapped_bf16": _load_parity_ref(Path(plan["ref_arm_b_snapped_parity"])),
            "parity_against_arm_b_marlin_bf16_ple": _load_parity_ref(Path(plan["ref_arm_b_marlin_parity"])),
        }
        master_local = work / "arm_b_master"
        snapped_local = work / "arm_b_snapped"
        shutil.copytree(plan["arm_b_master"], master_local)
        shutil.copytree(plan["arm_b_snapped"], snapped_local)
        _run_mixed_w3w4_step(
            me=me,
            master_local=master_local,
            snapped_local=snapped_local,
            clip_factors=plan["clip_factors"],
            prompts_file=prompts_file,
            refs=refs,
            work=work,
            out=out,
            report=report,
            publish=publish,
        )
        return 0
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


def run_job2(args: argparse.Namespace) -> int:
    """Job 2: Priority 2 (5c_nosmooth Humming + INT8 PLE -> gated INT4 PLE + 390p screen) + Priority 3C (5d_signed8)."""
    started = time.monotonic()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    budget_seconds = int(plan.get("budget_seconds") or (JOB2_MAX_TIMEOUT_MIN * 60))
    work = Path(WORK_DIR)
    out = Path(args.out_dir)
    publish_dir = Path(args.publish_dir) / "job2"
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    me = [sys.executable, "-u", str(Path(__file__).resolve())]

    report: dict[str, Any] = {
        "job": "job2_5c_humming_ple_and_5d_screen",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "budget_seconds": budget_seconds,
        "configs": {},
        "gates": {},
        "verdicts": {},
        "tmp_cleaned": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "job2_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        _publish_dir(out, publish_dir)

    def remaining() -> float:
        return budget_seconds - (time.monotonic() - started)

    try:
        prompts_file = _prepare_prompts_bundle(Path(plan["requests"]), out)
        refs = {
            "parity_against_5c_snapped_bf16": _load_parity_ref(Path(plan["ref_5c_snapped_parity"])),
            "parity_against_5c_humming_bf16_ple": _load_parity_ref(Path(plan["ref_5c_humming_parity"])),
        }

        t_cp = time.monotonic()
        b1_local = work / "b1_master"
        shutil.copytree(plan["b1_master"], b1_local)
        report["local_stage_seconds"] = round(time.monotonic() - t_cp, 1)
        publish()

        # --- Config 3: 5c_nosmooth Humming + INT8 PLE ---
        c3_dir = work / "5c_humming_ple_int8"
        c3_pack_json = out / "5c_humming_ple_int8_pack.json"
        c3_pack_child = _child(
            [
                *me, "pack", "--config", "5c_humming_ple_int8",
                "--master", str(b1_local), "--moments", plan["b1_moments"],
                "--out-dir", str(c3_dir), "--out", str(c3_pack_json),
            ],
            out / "5c_humming_ple_int8_pack.log",
            PACK_TIMEOUT_SECONDS,
        )
        c3_pack = json.loads(c3_pack_json.read_text(encoding="utf-8")) if c3_pack_json.exists() else {}
        c3_rec: dict[str, Any] = {"pack": {**c3_pack, "child": c3_pack_child}, "serve_probe": None, "screen_390": None}
        report["configs"]["5c_humming_ple_int8"] = c3_rec
        publish()
        if c3_pack_child["returncode"] != 0:
            report["verdicts"]["5c_humming_ple_int8"] = "PACK_FAILED"
            return 1

        c3_srv_json = out / "5c_humming_ple_int8.json"
        c3_srv_child = _child(
            [*me, "serve-probe", "--model", str(c3_dir), "--prompts", str(prompts_file), "--out", str(c3_srv_json)],
            out / "5c_humming_ple_int8.log",
            SERVE_PROBE_TIMEOUT_SECONDS,
        )
        c3_srv_body = json.loads(c3_srv_json.read_text(encoding="utf-8")) if c3_srv_json.exists() else None
        c3_srv = {**c3_srv_child, "served": c3_srv_body, **_compare_against_refs(c3_srv_body, refs)}
        c3_gate = evaluate_combined_dispatch_and_gates(
            c3_srv,
            expected_decoder_kernel="HummingLinearKernel",
            expect_ple_quantized=True,
            baseline_weights_gib=REF_5C_HUMMING_WEIGHTS_GIB,
            min_vram_drop_gib=INT8_MIN_VRAM_DROP_GIB,
            min_parity_top1=INT8_MIN_PARITY_TOP1,
            parity_key="parity_against_5c_humming_bf16_ple",
        )
        c3_gate["parity_vs_snapped_top1"] = (c3_srv.get("parity_against_5c_snapped_bf16") or {}).get("top1_agreement")
        c3_gate["parity_vs_snapped_ok"] = bool((c3_gate["parity_vs_snapped_top1"] or 0.0) >= INT8_MIN_PARITY_TOP1)
        c3_gate["passed"] = bool(c3_gate["passed"] and c3_gate["parity_vs_snapped_ok"])
        c3_rec["serve_probe"] = _compact_served_entry(c3_srv, "5c_humming_ple_int8")
        report["gates"]["5c_humming_ple_int8_probe"] = c3_gate
        report["verdicts"]["5c_humming_ple_int8"] = (
            "VERIFIED_COMBINED_HUMMING_PLE_INT8" if c3_gate["passed"] else "GATE_FAILED"
        )
        shutil.rmtree(c3_dir, ignore_errors=True)
        c3_rec["tmp_dir_deleted"] = not c3_dir.exists()
        publish()

        # --- Config 4: 5c_nosmooth Humming + INT4 PLE (STRICTLY GATED on Config 3!) ---
        if c3_gate["passed"]:
            c4_dir = work / "5c_humming_ple_int4"
            c4_pack_json = out / "5c_humming_ple_int4_pack.json"
            c4_pack_child = _child(
                [
                    *me, "pack", "--config", "5c_humming_ple_int4",
                    "--master", str(b1_local), "--moments", plan["b1_moments"],
                    "--out-dir", str(c4_dir), "--out", str(c4_pack_json),
                ],
                out / "5c_humming_ple_int4_pack.log",
                PACK_TIMEOUT_SECONDS,
            )
            c4_pack = json.loads(c4_pack_json.read_text(encoding="utf-8")) if c4_pack_json.exists() else {}
            c4_rec: dict[str, Any] = {"pack": {**c4_pack, "child": c4_pack_child}, "serve_probe": None, "screen_390": None}
            report["configs"]["5c_humming_ple_int4"] = c4_rec
            publish()
            if c4_pack_child["returncode"] == 0:
                c4_srv_json = out / "5c_humming_ple_int4.json"
                c4_srv_child = _child(
                    [*me, "serve-probe", "--model", str(c4_dir), "--prompts", str(prompts_file), "--out", str(c4_srv_json)],
                    out / "5c_humming_ple_int4.log",
                    SERVE_PROBE_TIMEOUT_SECONDS,
                )
                c4_srv_body = json.loads(c4_srv_json.read_text(encoding="utf-8")) if c4_srv_json.exists() else None
                c4_srv = {**c4_srv_child, "served": c4_srv_body, **_compare_against_refs(c4_srv_body, refs)}
                c4_gate = evaluate_combined_dispatch_and_gates(
                    c4_srv,
                    expected_decoder_kernel="HummingLinearKernel",
                    expect_ple_quantized=True,
                    baseline_weights_gib=REF_5C_HUMMING_WEIGHTS_GIB,
                    min_vram_drop_gib=INT4_MIN_VRAM_DROP_GIB,
                    min_parity_top1=INT4_MIN_PARITY_TOP1,
                    parity_key="parity_against_5c_humming_bf16_ple",
                )
                c4_rec["serve_probe"] = _compact_served_entry(c4_srv, "5c_humming_ple_int4")
                report["gates"]["5c_humming_ple_int4_probe"] = c4_gate
                report["verdicts"]["5c_humming_ple_int4"] = (
                    "VERIFIED_COMBINED_HUMMING_PLE_INT4" if c4_gate["passed"] else "GATE_FAILED"
                )
                publish()

                # Run quick 390-prompt Seed-0 sanity screen on Config 4 while already packed in /tmp if time permits!
                rem_c4 = remaining()
                report["remaining_seconds_before_5c_screen"] = round(rem_c4, 1)
                if c4_gate["passed"] and rem_c4 >= 450:
                    scr4 = run_vllm_eval(
                        c4_dir,
                        Path(plan["screen_requests"]),
                        plan.get("sanity") or [],
                        out,
                        "5c_humming_ple_int4_seed0_390",
                        concurrency=int(plan.get("concurrency", 96)),
                    )
                    c4_rec["screen_390"] = scr4
                    publish()
            else:
                report["verdicts"]["5c_humming_ple_int4"] = "PACK_FAILED"
            shutil.rmtree(c4_dir, ignore_errors=True)
            c4_rec["tmp_dir_deleted"] = not c4_dir.exists()
            publish()
        else:
            report["verdicts"]["5c_humming_ple_int4"] = "SKIPPED_INT8_GATE_NOT_PASSED"

        # --- Priority 3C: Cheap 5d_signed8 Seed-0 390-prompt screen if >= 9 min remain ---
        rem_3c = remaining()
        report["remaining_seconds_before_5d_screen"] = round(rem_3c, 1)
        if rem_3c >= 540:
            _run_5d_signed8_screen_step(
                me=me,
                b1_local=b1_local,
                b1_moments=plan["b1_moments"],
                screen_requests=Path(plan["screen_requests"]),
                sanity=plan.get("sanity") or [],
                concurrency=int(plan.get("concurrency", 96)),
                work=work,
                out=out,
                report=report,
                publish=publish,
            )
        else:
            report["verdicts"]["5d_signed8_screen"] = f"DEFERRED_TO_BOUNDED_12M_JOB (remaining={rem_3c:.1f}s)"
        publish()
        return 0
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


def _run_5d_signed8_screen_step(
    *,
    me: list[str],
    b1_local: Path,
    b1_moments: str,
    screen_requests: Path,
    sanity: Sequence[Mapping[str, Any]],
    concurrency: int,
    work: Path,
    out: Path,
    report: dict[str, Any],
    publish: Any,
) -> None:
    d_dir = work / "5d_signed8_humming"
    d_pack_json = out / "5d_signed8_humming_pack.json"
    d_pack_child = _child(
        [
            *me, "pack", "--config", "5d_signed8_humming",
            "--master", str(b1_local), "--moments", b1_moments,
            "--out-dir", str(d_dir), "--out", str(d_pack_json),
        ],
        out / "5d_signed8_humming_pack.log",
        PACK_TIMEOUT_SECONDS,
    )
    d_pack = json.loads(d_pack_json.read_text(encoding="utf-8")) if d_pack_json.exists() else {}
    d_rec: dict[str, Any] = {"pack": {**d_pack, "child": d_pack_child}, "screen_390": None}
    report["configs"]["5d_signed8_humming"] = d_rec
    publish()
    try:
        if d_pack_child["returncode"] != 0:
            report["verdicts"]["5d_signed8_screen"] = "PACK_FAILED"
            return
        scr = run_vllm_eval(
            d_dir,
            screen_requests,
            sanity,
            out,
            "5d_signed8_humming_seed0_390",
            concurrency=concurrency,
        )
        d_rec["screen_390"] = scr
        report["verdicts"]["5d_signed8_screen"] = "COMPLETED_SCREEN_390" if scr.get("passed") else "SCREEN_FAILED"
    finally:
        shutil.rmtree(d_dir, ignore_errors=True)
        d_rec["tmp_dir_deleted"] = not d_dir.exists()
        publish()


def run_signed8_job(args: argparse.Namespace) -> int:
    """Dedicated bounded 12m job for Priority 3C (5d_signed8 390-prompt Seed-0 screen)."""
    started = time.monotonic()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    work = Path(WORK_DIR)
    out = Path(args.out_dir)
    publish_dir = Path(args.publish_dir) / "signed8_screen"
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    me = [sys.executable, "-u", str(Path(__file__).resolve())]
    report: dict[str, Any] = {
        "job": "job_5d_signed8_screen",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "configs": {},
        "verdicts": {},
        "tmp_cleaned": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "signed8_screen_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        _publish_dir(out, publish_dir)

    try:
        b1_local = work / "b1_master"
        shutil.copytree(plan["b1_master"], b1_local)
        _run_5d_signed8_screen_step(
            me=me,
            b1_local=b1_local,
            b1_moments=plan["b1_moments"],
            screen_requests=Path(plan["screen_requests"]),
            sanity=plan.get("sanity") or [],
            concurrency=int(plan.get("concurrency", 96)),
            work=work,
            out=out,
            report=report,
            publish=publish,
        )
        return 0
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


def run_int4_eval_job(args: argparse.Namespace) -> int:
    """Optional bounded 16m job to run full 710-prompt Seed-0 eval on Arm B-350 Marlin + INT4 PLE if deferred."""
    started = time.monotonic()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    work = Path(WORK_DIR)
    out = Path(args.out_dir)
    publish_dir = Path(args.publish_dir) / "armb_int4_eval"
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    me = [sys.executable, "-u", str(Path(__file__).resolve())]
    report: dict[str, Any] = {
        "job": "job_arm_b_marlin_ple_int4_eval710",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tmp_cleaned": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "armb_int4_eval_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        _publish_dir(out, publish_dir)

    try:
        master_local = work / "arm_b_master"
        snapped_local = work / "arm_b_snapped"
        shutil.copytree(plan["arm_b_master"], master_local)
        shutil.copytree(plan["arm_b_snapped"], snapped_local)
        c2_dir = work / "arm_b_marlin_ple_int4"
        c2_pack_json = out / "arm_b_marlin_ple_int4_pack.json"
        pack_child = _child(
            [
                *me, "pack", "--config", "arm_b_marlin_ple_int4",
                "--master", str(master_local), "--snapped", str(snapped_local),
                "--clip-factors", plan["clip_factors"],
                "--exploratory-quantizer", str(REPO_ROOT / B1_QUANTIZER_REL),
                "--out-dir", str(c2_dir), "--out", str(c2_pack_json),
            ],
            out / "arm_b_marlin_ple_int4_pack.log",
            PACK_TIMEOUT_SECONDS,
        )
        report["pack"] = pack_child
        publish()
        if pack_child["returncode"] != 0:
            return 1
        report["eval_710"] = run_vllm_eval(
            c2_dir,
            Path(plan["requests"]),
            plan.get("sanity") or [],
            out,
            "arm_b_marlin_ple_int4_seed0_710",
            concurrency=int(plan.get("concurrency", 96)),
        )
        publish()
        return 0 if report["eval_710"].get("passed") else 1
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
# Workstation Job Submission Helpers (strict caps & bucket headroom guards)
# ---------------------------------------------------------------------------


def _shell_cmd(sub_tag: str, run_subcommand: str, *, include_screen: bool = True) -> str:
    source = f"{jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}/_inputs/{sub_tag}"
    copy_files = f"{source}/plan.json {source}/requests.jsonl"
    if include_screen:
        copy_files += f" {source}/screen_requests.jsonl"
    return (
        f"mkdir -p {jobs.REMOTE_REPO} {WORK_DIR}_io && "
        f"tar -xzf {source}/{jobs.CODE_ARCHIVE_NAME} -C {jobs.REMOTE_REPO} && "
        f"cp {copy_files} {WORK_DIR}_io/ && "
        f"python3 -u {jobs.REMOTE_REPO}/scripts/edgethink/combined_deploy_21c3.py {run_subcommand} "
        f"--plan {WORK_DIR}_io/plan.json --out-dir {WORK_DIR}_out --publish-dir {jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}"
    )


def build_hf_job_command(
    *,
    bucket: str,
    name: str,
    sub_tag: str,
    run_subcommand: str,
    timeout: str,
    max_timeout_min: int,
    submit: bool = False,
    include_screen: bool = True,
) -> list[str]:
    if jobs.parse_duration(timeout) > max_timeout_min * 60:
        raise ValueError(f"--timeout {timeout} exceeds cap of {max_timeout_min}m for {name}")
    return [
        "hf", "jobs", "run", "--detach" if submit else "--dry-run",
        "--name", name,
        "--flavor", FLAVOR,
        "--timeout", timeout,
        "--secrets", "HF_TOKEN",
        "-e", "HF_HOME=/tmp/hf",
        "-e", "VLLM_ALLOW_INSECURE_SERIALIZATION=1",
        "-v", f"{jobs.bucket_uri(bucket)}:{jobs.OUTPUT_MOUNT}",
        jobs.VLLM_IMAGE,
        "--",
        "bash", "-lc", _shell_cmd(sub_tag, run_subcommand, include_screen=include_screen),
    ]


def _upload_and_submit(
    *,
    bucket: str,
    name: str,
    sub_tag: str,
    run_subcommand: str,
    timeout: str,
    max_timeout_min: int,
    requests_path: Path,
    plan: dict[str, Any],
    stage_dir: Path,
    submit: bool,
    include_screen: bool,
    run_cli: jobs.Runner = jobs.run_cli,
) -> int:
    jobs.check_bucket(bucket)
    requests_path = vllm_jobs.require_uploadable(requests_path)
    command = build_hf_job_command(
        bucket=bucket,
        name=name,
        sub_tag=sub_tag,
        run_subcommand=run_subcommand,
        timeout=timeout,
        max_timeout_min=max_timeout_min,
        submit=submit,
        include_screen=include_screen,
    )
    ceiling = jobs.parse_duration(timeout) * vllm_jobs.DOLLARS_PER_HOUR[FLAVOR] / 3600
    print(f"#21C3 ({name}): {FLAVOR} <= {timeout} (${ceiling:.2f} max)", flush=True)
    if not submit:
        print("# Dry run: nothing uploaded or submitted.")
        print(shlex.join(command))
        return 0
    if shutil.which("hf") is None:
        raise SystemExit("the `hf` CLI is not on PATH")
    dirty = jobs.tracked_changes()
    if dirty:
        raise SystemExit(f"{len(dirty)} tracked file(s) differ from HEAD: {dirty[:5]}")
    listed = subprocess.run(["git", "ls-files", "--error-unmatch", *JOB_FILES], cwd=REPO_ROOT, capture_output=True)
    if listed.returncode != 0:
        raise SystemExit(f"commit all required job files first: {JOB_FILES}")
    record = jobs.require_private_bucket(bucket, run_cli)
    size = int(record.get("size") or 0)
    print(f"bucket {record.get('id', bucket)}: private ({size / 1e9:.2f} GB)", flush=True)
    if size > MAX_BUCKET_BYTES_WITH_ONE_MASTER:
        raise SystemExit(
            f"bucket size {size / 1e9:.2f} GB exceeds 83.0 GB single-master guard! Clean tmp_21c3/ first."
        )

    stage = stage_dir / f"21c3_{sub_tag}"
    stage.mkdir(parents=True, exist_ok=True)
    archive = stage / jobs.CODE_ARCHIVE_NAME
    jobs.build_checkout_archive(archive)
    uploads: list[tuple[Path, str]] = [
        (archive, jobs.CODE_ARCHIVE_NAME),
        (requests_path, "requests.jsonl"),
    ]
    if include_screen:
        all_reqs = [json.loads(ln) for ln in requests_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        screen_reqs = ple.filter_screen_requests(all_reqs)
        screen_file = stage / "screen_requests.jsonl"
        with open(screen_file, "w", encoding="utf-8", newline="\n") as handle:
            for row in screen_reqs:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        uploads.append((screen_file, "screen_requests.jsonl"))
    plan_file = stage / "plan.json"
    plan_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
    uploads.append((plan_file, "plan.json"))

    for local, fname in uploads:
        dest = jobs.bucket_uri(bucket, f"{REMOTE_ROOT}/_inputs/{sub_tag}/{fname}")
        res = run_cli(["hf", "buckets", "cp", str(local), dest])
        if res.returncode != 0:
            raise SystemExit(f"upload to {dest} failed: {res.stderr.strip()[:300]}")
        print(f"uploaded {dest}", flush=True)

    job_id = jobs.submit_job(command, run_cli)
    print(f"job {job_id} submitted ({name}); cancel: hf jobs cancel {job_id}", flush=True)
    return 0


def submit_job1(args: argparse.Namespace) -> int:
    sanity = json.loads(vllm_jobs.require_uploadable(args.sanity).read_text(encoding="utf-8"))
    mount = jobs.OUTPUT_MOUNT
    skip_int8_probe = bool(getattr(args, "skip_int8_probe", False))
    skip_mixed = bool(getattr(args, "skip_mixed_w3w4", False))
    sub_tag = "job1b" if skip_int8_probe else "job1"
    job_name = f"{JOB1_NAME}-eval" if skip_int8_probe else JOB1_NAME
    plan = {
        "arm_b_master": f"{mount}/{ARM_B_MASTER_BUCKET}",
        "arm_b_snapped": f"{mount}/{ARM_B_SNAPPED_BUCKET}",
        "clip_factors": f"{mount}/{CLIP_FACTORS_BUCKET}",
        "ref_arm_b_snapped_parity": f"{mount}/{REF_ARM_B_SNAPPED_PARITY}",
        "ref_arm_b_marlin_parity": f"{mount}/{REF_ARM_B_MARLIN_PARITY}",
        "requests": f"{WORK_DIR}_io/requests.jsonl",
        "screen_requests": f"{WORK_DIR}_io/screen_requests.jsonl",
        "sanity": sanity,
        "concurrency": int(args.concurrency),
        "budget_seconds": jobs.parse_duration(args.timeout),
        "skip_int8_probe": skip_int8_probe,
        "skip_mixed_w3w4": skip_mixed,
        "publish_subdir": sub_tag,
    }
    return _upload_and_submit(
        bucket=args.bucket,
        name=job_name,
        sub_tag=sub_tag,
        run_subcommand="run-job1",
        timeout=args.timeout,
        max_timeout_min=JOB1_MAX_TIMEOUT_MIN,
        requests_path=args.requests,
        plan=plan,
        stage_dir=args.stage_dir,
        submit=args.submit,
        include_screen=True,
    )


def submit_mixed(args: argparse.Namespace) -> int:
    mount = jobs.OUTPUT_MOUNT
    plan = {
        "arm_b_master": f"{mount}/{ARM_B_MASTER_BUCKET}",
        "arm_b_snapped": f"{mount}/{ARM_B_SNAPPED_BUCKET}",
        "clip_factors": f"{mount}/{CLIP_FACTORS_BUCKET}",
        "ref_arm_b_snapped_parity": f"{mount}/{REF_ARM_B_SNAPPED_PARITY}",
        "ref_arm_b_marlin_parity": f"{mount}/{REF_ARM_B_MARLIN_PARITY}",
        "requests": f"{WORK_DIR}_io/requests.jsonl",
        "budget_seconds": jobs.parse_duration(args.timeout),
    }
    return _upload_and_submit(
        bucket=args.bucket,
        name=JOB_MIXED_NAME,
        sub_tag="mixed_w3w4",
        run_subcommand="run-mixed",
        timeout=args.timeout,
        max_timeout_min=JOB_MIXED_MAX_TIMEOUT_MIN,
        requests_path=args.requests,
        plan=plan,
        stage_dir=args.stage_dir,
        submit=args.submit,
        include_screen=False,
    )


def submit_job2(args: argparse.Namespace) -> int:
    sanity = json.loads(vllm_jobs.require_uploadable(args.sanity).read_text(encoding="utf-8"))
    mount = jobs.OUTPUT_MOUNT
    plan = {
        "b1_master": f"{mount}/{B1_MASTER_BUCKET}",
        "b1_moments": f"{mount}/{B1_MOMENTS_BUCKET}",
        "ref_5c_snapped_parity": f"{mount}/{REF_5C_SNAPPED_PARITY}",
        "ref_5c_humming_parity": f"{mount}/{REF_5C_HUMMING_PARITY}",
        "requests": f"{WORK_DIR}_io/requests.jsonl",
        "screen_requests": f"{WORK_DIR}_io/screen_requests.jsonl",
        "sanity": sanity,
        "concurrency": int(args.concurrency),
        "budget_seconds": jobs.parse_duration(args.timeout),
    }
    return _upload_and_submit(
        bucket=args.bucket,
        name=JOB2_NAME,
        sub_tag="job2",
        run_subcommand="run-job2",
        timeout=args.timeout,
        max_timeout_min=JOB2_MAX_TIMEOUT_MIN,
        requests_path=args.requests,
        plan=plan,
        stage_dir=args.stage_dir,
        submit=args.submit,
        include_screen=True,
    )


def submit_signed8(args: argparse.Namespace) -> int:
    sanity = json.loads(vllm_jobs.require_uploadable(args.sanity).read_text(encoding="utf-8"))
    mount = jobs.OUTPUT_MOUNT
    plan = {
        "b1_master": f"{mount}/{B1_MASTER_BUCKET}",
        "b1_moments": f"{mount}/{B1_MOMENTS_BUCKET}",
        "requests": f"{WORK_DIR}_io/requests.jsonl",
        "screen_requests": f"{WORK_DIR}_io/screen_requests.jsonl",
        "sanity": sanity,
        "concurrency": int(args.concurrency),
        "budget_seconds": jobs.parse_duration(args.timeout),
    }
    return _upload_and_submit(
        bucket=args.bucket,
        name=JOB_SIGNED8_NAME,
        sub_tag="signed8_screen",
        run_subcommand="run-signed8",
        timeout=args.timeout,
        max_timeout_min=JOB_SIGNED8_MAX_TIMEOUT_MIN,
        requests_path=args.requests,
        plan=plan,
        stage_dir=args.stage_dir,
        submit=args.submit,
        include_screen=True,
    )


def submit_int4_eval(args: argparse.Namespace) -> int:
    sanity = json.loads(vllm_jobs.require_uploadable(args.sanity).read_text(encoding="utf-8"))
    mount = jobs.OUTPUT_MOUNT
    plan = {
        "arm_b_master": f"{mount}/{ARM_B_MASTER_BUCKET}",
        "arm_b_snapped": f"{mount}/{ARM_B_SNAPPED_BUCKET}",
        "clip_factors": f"{mount}/{CLIP_FACTORS_BUCKET}",
        "requests": f"{WORK_DIR}_io/requests.jsonl",
        "sanity": sanity,
        "concurrency": int(args.concurrency),
        "budget_seconds": jobs.parse_duration(args.timeout),
    }
    return _upload_and_submit(
        bucket=args.bucket,
        name=JOB_INT4_EVAL_NAME,
        sub_tag="armb_int4_eval",
        run_subcommand="run-int4-eval",
        timeout=args.timeout,
        max_timeout_min=JOB_INT4_EVAL_MAX_TIMEOUT_MIN,
        requests_path=args.requests,
        plan=plan,
        stage_dir=args.stage_dir,
        submit=args.submit,
        include_screen=False,
    )


# ---------------------------------------------------------------------------
# Local 710-Prompt Full Scoring (with strict & relaxed tpc + paired bootstrap)
# ---------------------------------------------------------------------------


def score_full710(completions_jsonl: Path, eval_dir: Path, label: str, out_json: Path) -> dict[str, Any]:
    """Score a 710-prompt Seed-0 completions file against locked Arm B-350 / B1-600 / BF16 anchors."""
    import run_retention_eval as ret  # noqa: PLC0415
    import smpo_21d_data as s21d  # noqa: PLC0415
    import w3_asym_confirm_21b1 as confirm  # noqa: PLC0415
    from evaluation import require_locked_math_grader  # noqa: PLC0415
    from evaluation.generation import GenerationSettings, StoredBackend  # noqa: PLC0415

    require_locked_math_grader()
    eval_dir.mkdir(parents=True, exist_ok=True)
    target_jsonl = eval_dir / "completions.jsonl"
    if completions_jsonl.resolve() != target_jsonl.resolve():
        shutil.copy2(completions_jsonl, target_jsonl)
    suites = ret.load_suites(ret.DEFAULT_SUITES_DIR)
    if not (eval_dir / "reports.json").is_file():
        ret.run_retention_eval(
            StoredBackend(target_jsonl),
            suites,
            GenerationSettings(seed=0),
            eval_dir,
            label=label,
        )
    cand = [s21d.enrich_seed_record(confirm.score_single_seed_dir(eval_dir))]
    arm_b_s0 = [s21d.enrich_seed_record(confirm.score_single_seed_dir(REPO_ROOT / "artifacts/sft_21a_eval/shortest_s0"))]
    b1_s0 = [s21d.enrich_seed_record(confirm.score_single_seed_dir(REPO_ROOT / "artifacts/gate4_pilots/pilot_b1_step600"))]
    bf16_s0 = [s21d.enrich_seed_record(confirm.score_single_seed_dir(REPO_ROOT / "artifacts/gate4_pilots/bf16_rtx_seed0"))]

    payload = {
        "label": label,
        "candidate": s21d.aggregate_seeds_21d(cand),
        "anchors": {
            "arm_b_350_seed0": s21d.aggregate_seeds_21d(arm_b_s0),
            "b1_600_seed0": s21d.aggregate_seeds_21d(b1_s0),
            "bf16_rtx_seed0": s21d.aggregate_seeds_21d(bf16_s0),
        },
        "contrasts": {
            "candidate_minus_arm_b_seed0": s21d.paired_contrast_21d(cand, arm_b_s0),
            "candidate_minus_b1_seed0": s21d.paired_contrast_21d(cand, b1_s0),
            "candidate_minus_bf16_rtx_seed0": s21d.paired_contrast_21d(cand, bf16_s0),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    for cmd_name, default_to, needs_sanity in (
        ("submit-job1", "32m", True),
        ("submit-job2", "28m", True),
        ("submit-mixed", "12m", False),
        ("submit-signed8", "12m", True),
        ("submit-int4-eval", "16m", True),
    ):
        sub = commands.add_parser(cmd_name)
        sub.add_argument("--bucket", required=True)
        sub.add_argument("--requests", type=Path, required=True)
        if needs_sanity:
            sub.add_argument("--sanity", type=Path, required=True)
            sub.add_argument("--concurrency", type=int, default=96)
        sub.add_argument("--timeout", default=default_to)
        if cmd_name == "submit-job1":
            sub.add_argument("--skip-int8-probe", action="store_true")
            sub.add_argument("--skip-mixed-w3w4", action="store_true")
        sub.add_argument("--submit", action="store_true")
        sub.add_argument("--stage-dir", type=Path, default=jobs.DEFAULT_STAGE)

    for run_name in ("run-job1", "run-job2", "run-mixed", "run-signed8", "run-int4-eval"):
        rc = commands.add_parser(run_name)
        rc.add_argument("--plan", type=Path, required=True)
        rc.add_argument("--out-dir", type=Path, required=True)
        rc.add_argument("--publish-dir", type=Path, required=True)

    pk = commands.add_parser("pack")
    pk.add_argument("--config", required=True, choices=CONFIG_NAMES)
    pk.add_argument("--master", type=Path, required=True)
    pk.add_argument("--snapped", type=Path, default=None)
    pk.add_argument("--clip-factors", type=Path, default=None)
    pk.add_argument("--exploratory-quantizer", type=Path, default=None)
    pk.add_argument("--moments", type=Path, default=None)
    pk.add_argument("--out-dir", type=Path, required=True)
    pk.add_argument("--out", type=Path, required=True)

    sp = commands.add_parser("serve-probe")
    sp.add_argument("--model", type=Path, required=True)
    sp.add_argument("--prompts", type=Path, required=True)
    sp.add_argument("--out", type=Path, required=True)

    s7 = commands.add_parser("score-710")
    s7.add_argument("--completions", type=Path, required=True)
    s7.add_argument("--eval-dir", type=Path, required=True)
    s7.add_argument("--label", required=True)
    s7.add_argument("--out", type=Path, required=True)

    s3 = commands.add_parser("score-390")
    s3.add_argument("--completions", type=Path, required=True)
    s3.add_argument("--suites-dir", type=Path, default=REPO_ROOT / "artifacts/retention_suites")
    s3.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "submit-job1":
        return submit_job1(args)
    if args.command == "submit-job2":
        return submit_job2(args)
    if args.command == "submit-mixed":
        return submit_mixed(args)
    if args.command == "submit-signed8":
        return submit_signed8(args)
    if args.command == "submit-int4-eval":
        return submit_int4_eval(args)
    if args.command == "run-job1":
        return run_job1(args)
    if args.command == "run-job2":
        return run_job2(args)
    if args.command == "run-mixed":
        return run_mixed_job(args)
    if args.command == "run-signed8":
        return run_signed8_job(args)
    if args.command == "run-int4-eval":
        return run_int4_eval_job(args)
    if args.command == "pack":
        return pack_combined_checkpoint(args)
    if args.command == "serve-probe":
        return serve_probe(args)
    if args.command == "score-710":
        res = score_full710(args.completions, args.eval_dir, args.label, args.out)
        print(
            json.dumps(
                {
                    "label": args.label,
                    "mean": res["candidate"]["mean"],
                    "pooled_tpc_strict": res["candidate"]["pooled_tokens_per_correct"],
                    "pooled_tpc_relaxed": res["candidate"]["pooled_tokens_per_correct_relaxed"],
                },
                indent=2,
                default=str,
            )
        )
        return 0
    if args.command == "score-390":
        res = ple.score_screen_completions(args.completions, args.suites_dir)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
