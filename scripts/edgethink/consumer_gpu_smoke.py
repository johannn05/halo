"""Self-contained physical consumer GPU deployment smoke harness (RTX 5070 / RTX 5060).

Zero repository imports: copy this single file onto a clean public container
(``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0``) with zero private credentials,
training artifacts, trajectories, or sealed evaluation data.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "edgethink.consumer_gpu_smoke.v2"
EXPECTED_CONTAINER_CUDA = "13.0.2"
EXPECTED_VLLM_VERSION = "0.32.0"
MIN_DRIVER_MAJOR_FOR_CUDA13 = 580
RECOMMENDED_DRIVER_MAJOR = 595
DEFAULT_OUT_DIR = "/tmp/edgethink_consumer_gpu_out"
DEFAULT_WORK_DIR = "/tmp/edgethink_consumer_gpu_work"
DEFAULT_MAX_WALL_MINUTES = 55.0
PROBE_TIMEOUT_SECONDS = 600
MIN_RESERVE_SECONDS = 90.0
RELIABILITY_REQUEST_COUNT = 32
GREEDY_MAX_TOKENS = 128
GREEDY_TOP_LOGPROBS = 5
ARCHIVED_PARITY_MAX_TOKENS = 16
ARCHIVED_PARITY_TOP_LOGPROBS = 20
NEAR_CTX_GEN_TOKENS = 64
TEXT_ONLY_MM_LIMITS: dict[str, int] = {"image": 0, "video": 0, "audio": 0}
RTX5070_CORE_KV_CACHE_BYTES = 2_684_354_560  # 2.5 GiB conservative explicit KV ceiling
RTX5070_EXPAND_KV_CACHE_BYTES = 3_221_225_472  # 3.0 GiB explicit KV ceiling for 4096/8192 expansion
RTX5060_STRETCH_KV_CACHE_BYTES = 536_870_912  # 0.5 GiB conservative explicit KV ceiling for 8 GB stretch

EXECUTION_STAGE_ORDER: tuple[str, ...] = (
    "1_container_and_gpu_startup_preflight",
    "2_h3_cold_boot_ctx2048_c1",
    "3_h3_expected_kernels_and_zero_cpu_offload",
    "4_h3_archived_sm120_sm100_reference_greedy_parity",
    "5_h3_32_request_reliability_ctx2048_c1",
    "6_matched_google_w4_and_stock_bf16_comparisons",
    "7_h3_larger_context_ctx4096_and_ctx8192_c4_expansion",
    "8_optional_rtx5060_stretch_only_if_time_remains",
)

# Refuse running on third-party rental hosts if private credentials are present in environment.
FORBIDDEN_SECRET_ENV_VARS: tuple[str, ...] = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_HUB_TOKEN",
    "BASETEN_API_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "VAST_API_KEY",
)

# Public, non-gated pinned model revisions verified anonymously on Hugging Face Hub.
PINNED_PUBLIC_MODELS: dict[str, dict[str, Any]] = {
    "h3_qat_4": {
        "label": "H3-QAT-4 (EdgeThink Flagship)",
        "repo_id": "johannn05/edgethink-gemma4-e4b-h3-qat-4",
        "revision": "eaad65b60fe31dfd12a1c01374808e6a6cc85571",
        "safetensors_file": "model.safetensors",
        "expected_bytes": 5_914_469_108,
        "expected_sha256": "83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3",
        "expected_kernels": ("HummingLinearKernel", "MarlinLinearKernel"),
        "expected_ple_quant_method": "CompressedTensorsEmbeddingWNA16Int",
        "expected_humming_layers": 42,
        "expected_marlin_layers_exact": 126,
        "expected_marlin_layers_min": 126,
    },
    "google_w4_qat": {
        "label": "Google Official W4 QAT",
        "repo_id": "google/gemma-4-E4B-it-qat-w4a16-ct",
        "revision": "6cd26aaa2357fb2bad8c51699a7558a4d1a965bb",
        "safetensors_file": "model.safetensors",
        "expected_bytes": 11_513_861_828,
        "expected_sha256": "19d89d2a4b3e401a3eae75ec08ab112810421a036c91d8c8226b686be7fe0c5d",
        "expected_kernels": ("MarlinLinearKernel",),
        "expected_ple_quant_method": "UnquantizedEmbeddingMethod",
        "expected_humming_layers": 0,
        "expected_marlin_layers_exact": None,
        "expected_marlin_layers_min": 168,
    },
    "stock_bf16": {
        "label": "Stock Gemma-4-E4B-it BF16",
        "repo_id": "google/gemma-4-E4B-it",
        "revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        "safetensors_file": "model.safetensors",
        "expected_bytes": 15_992_595_884,
        "expected_sha256": "cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503",
        "expected_kernels": (),
        "expected_ple_quant_method": "UnquantizedEmbeddingMethod",
        "expected_humming_layers": 0,
        "expected_marlin_layers_exact": 0,
        "expected_marlin_layers_min": 0,
    },
}

# Original non-sealed demonstration prompts strictly disjoint from all sealed/dev benchmarks.
DEMO_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "demo_arith_01",
        "category": "arithmetic",
        "prompt": "Compute 37 * 24 - 189 step by step and give the final integer.",
    },
    {
        "id": "demo_alg_02",
        "category": "algebra",
        "prompt": "Solve for x: 5x - 17 = 2x + 19. Show two concise steps and state x.",
    },
    {
        "id": "demo_phys_03",
        "category": "physics",
        "prompt": "A cyclist rides 18 km in 45 minutes. What is the average speed in meters per second?",
    },
    {
        "id": "demo_code_04",
        "category": "coding",
        "prompt": "Write a concise Python function `is_palindrome(text: str) -> bool` ignoring spaces and case.",
    },
    {
        "id": "demo_logic_05",
        "category": "reasoning",
        "prompt": "A wooden cube of side 3 cm is painted red on all faces and cut into 27 unit cubes. How many unit cubes have exactly two painted faces?",
    },
    {
        "id": "demo_sys_06",
        "category": "systems",
        "prompt": "In two sentences, explain why quantized weights reduce memory bandwidth pressure during single-request LLM decoding.",
    },
    {
        "id": "demo_fmt_07",
        "category": "instruction",
        "prompt": "List exactly three benefits of local on-device inference as a numbered list from 1 to 3, keeping each item under 12 words.",
    },
    {
        "id": "demo_chem_08",
        "category": "chemistry",
        "prompt": "How many moles of oxygen gas (O2) are required to completely burn 4 moles of methane (CH4) to CO2 and H2O?",
    },
)

NEAR_CONTEXT_SENTENCE = (
    "Local quantized language model deployment on consumer GPUs balances resident weight memory, "
    "key-value cache capacity, prefill activation headroom, and numerical determinism. "
)

LOG_PATTERNS: dict[str, re.Pattern[str]] = {
    "kernel": re.compile(
        r"[A-Za-z0-9_]*(?:Humming|Marlin|Machete|Exllama|Conch|Allspark|Cutlass|Bitblas)[A-Za-z0-9_]*Kernel"
    ),
    "model_loading_gib": re.compile(r"Model loading took\s+([\d.]+)\s+GiB"),
    "available_kv_gib": re.compile(
        r"(?:Available KV cache memory|Current kv cache memory in use is)\s*:?\s*([\d.]+)\s+GiB",
        re.IGNORECASE,
    ),
    "kv_cache_tokens": re.compile(r"GPU KV cache size:\s*([\d,]+)\s+tokens"),
    "max_concurrency": re.compile(r"Maximum concurrency for\s*([\d,]+)\s*tokens per request:\s*([\d.]+)x"),
    "vllm_consumed_gib": re.compile(r"Actual usage is\s+([\d.]+)\s+GiB for consumed memory"),
    "vllm_peak_activation_gib": re.compile(r"([\d.]+)\s+GiB for peak activation"),
    "vllm_cudagraph_gib": re.compile(r"([\d.]+)\s+GiB for CUDAGraph memory"),
    "vllm_version": re.compile(r"Initializing a V\d+ LLM engine \(v([^)]+)\)"),
}

OOM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"CUDA out of memory", re.IGNORECASE),
    re.compile(r"OutOfMemoryError", re.IGNORECASE),
    re.compile(r"No available memory for the cache blocks", re.IGNORECASE),
    re.compile(r"Free memory on device .* is less than desired GPU memory utilization", re.IGNORECASE),
    re.compile(r"Failed to allocate .* memory", re.IGNORECASE),
    re.compile(r"torch\.AcceleratorError.*out of memory", re.IGNORECASE),
    re.compile(r"CUBLAS_STATUS_ALLOC_FAILED", re.IGNORECASE),
)

KERNEL_OR_ARCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"no kernel image is available", re.IGNORECASE),
    re.compile(r"invalid device function", re.IGNORECASE),
    re.compile(r"illegal instruction", re.IGNORECASE),
    re.compile(r"unsupported.*compute capability", re.IGNORECASE),
    re.compile(r"Humming.*(?:not supported|failed|error)", re.IGNORECASE),
    re.compile(r"Marlin.*(?:not supported|failed|error)", re.IGNORECASE),
)

INFRA_OR_DRIVER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"CUDA driver version is insufficient", re.IGNORECASE),
    re.compile(r"forward compatibility was attempted on non supported HW", re.IGNORECASE),
    re.compile(r"Failed to initialize NVML", re.IGNORECASE),
    re.compile(r"ConnectionError|HTTPError|Temporary failure in name resolution", re.IGNORECASE),
)


@dataclasses.dataclass(frozen=True)
class PhaseConfig:
    """Single isolated vLLM subprocess probe specification."""

    tag: str
    max_model_len: int
    concurrency: int
    max_num_seqs: int
    max_num_batched_tokens: int
    gpu_memory_utilization: float
    enforce_eager: bool
    cudagraph_capture_sizes: tuple[int, ...]
    text_only_mm_limits: bool = True
    kv_cache_memory_bytes: int | None = None
    run_greedy_parity: bool = True
    run_near_context_check: bool = True
    reliability_requests: int = 0
    is_minimal_viable_attempt: bool = False


def build_phase_plan(profile: str, arm: str) -> dict[str, Any]:
    """Return primary, conditional expansion, and fallback MVC phases for ``profile`` and ``arm``."""
    if profile not in ("rtx5070", "rtx5060_stretch"):
        raise ValueError(f"unsupported profile: {profile!r}")
    if arm not in PINNED_PUBLIC_MODELS:
        raise ValueError(f"unsupported arm: {arm!r}")

    if profile == "rtx5070":
        # Priority order (symmetric text-only + conservative 2.5 GiB KV + 0-CPU-offload across ALL 3 arms):
        #   Stages 2-5 (H3 core): ctx2048_c1 with kernels + 0-offload + archived SM120/SM100 parity + 32-req reliability.
        #   Stage 6 (baselines): matched google_w4_qat and stock_bf16 at ctx2048_c1 (+ 1 MVC attempt if OOM).
        #   Stage 7 (H3 expansion): ctx4096_c1 and ctx8192_c4 (3.0 GiB KV) ONLY after Stages 2-6 finish cleanly.
        primary_2048 = PhaseConfig(
            tag="ctx2048_c1_rel32" if arm == "h3_qat_4" else "ctx2048_c1",
            max_model_len=2048,
            concurrency=1,
            max_num_seqs=1,
            max_num_batched_tokens=1024,
            gpu_memory_utilization=0.90,
            enforce_eager=False,
            cudagraph_capture_sizes=(1,),
            text_only_mm_limits=True,
            kv_cache_memory_bytes=RTX5070_CORE_KV_CACHE_BYTES,
            run_greedy_parity=True,
            run_near_context_check=True,
            reliability_requests=RELIABILITY_REQUEST_COUNT if arm == "h3_qat_4" else 0,
        )
        expand_4096 = PhaseConfig(
            tag="ctx4096_c1",
            max_model_len=4096,
            concurrency=1,
            max_num_seqs=1,
            max_num_batched_tokens=1024,
            gpu_memory_utilization=0.90,
            enforce_eager=False,
            cudagraph_capture_sizes=(1,),
            text_only_mm_limits=True,
            kv_cache_memory_bytes=RTX5070_EXPAND_KV_CACHE_BYTES,
            run_greedy_parity=True,
            run_near_context_check=True,
            reliability_requests=0,
        )
        expand_8192_c4 = PhaseConfig(
            tag="ctx8192_c4",
            max_model_len=8192,
            concurrency=4,
            max_num_seqs=4,
            max_num_batched_tokens=1024,
            gpu_memory_utilization=0.90,
            enforce_eager=False,
            cudagraph_capture_sizes=(1, 2, 4),
            text_only_mm_limits=True,
            kv_cache_memory_bytes=RTX5070_EXPAND_KV_CACHE_BYTES,
            run_greedy_parity=False,
            run_near_context_check=True,
            reliability_requests=0,
        )
        # One minimal viable configuration attempt if matched ctx2048_c1 OOMs (strictly zero CPU offload).
        mvc = PhaseConfig(
            tag="mvc_ctx1024_eager_c1",
            max_model_len=1024,
            concurrency=1,
            max_num_seqs=1,
            max_num_batched_tokens=512,
            gpu_memory_utilization=0.95,
            enforce_eager=True,
            cudagraph_capture_sizes=(),
            text_only_mm_limits=True,
            kv_cache_memory_bytes=RTX5060_STRETCH_KV_CACHE_BYTES,
            run_greedy_parity=True,
            run_near_context_check=False,
            reliability_requests=RELIABILITY_REQUEST_COUNT if arm == "h3_qat_4" else 0,
            is_minimal_viable_attempt=True,
        )
        return {
            "primary_phases": [primary_2048],
            "expansion_phases": [expand_4096, expand_8192_c4] if arm == "h3_qat_4" else [expand_4096],
            "minimal_viable_attempt": mvc,
        }

    # Stage 8 conditional RTX 5060 8 GB stretch profile (one clean attempt, <= 45 min, before Fri 8 PM EST):
    # text-only, eager execution, concurrency 1, conservative 0.5 GiB KV allocation, 1024-2048 context, zero CPU offload.
    primary_2048_8g = PhaseConfig(
        tag="ctx2048_eager_c1_kv0p5g_8g" if arm == "h3_qat_4" else "ctx2048_eager_c1_8g",
        max_model_len=2048,
        concurrency=1,
        max_num_seqs=1,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.92,
        enforce_eager=True,
        cudagraph_capture_sizes=(),
        text_only_mm_limits=True,
        kv_cache_memory_bytes=RTX5060_STRETCH_KV_CACHE_BYTES,
        run_greedy_parity=True,
        run_near_context_check=True,
        reliability_requests=RELIABILITY_REQUEST_COUNT if arm == "h3_qat_4" else 0,
    )
    mvc_1024_8g = PhaseConfig(
        tag="mvc_ctx1024_eager_c1_kv0p5g_8g",
        max_model_len=1024,
        concurrency=1,
        max_num_seqs=1,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.95,
        enforce_eager=True,
        cudagraph_capture_sizes=(),
        text_only_mm_limits=True,
        kv_cache_memory_bytes=RTX5060_STRETCH_KV_CACHE_BYTES,
        run_greedy_parity=True,
        run_near_context_check=False,
        reliability_requests=RELIABILITY_REQUEST_COUNT if arm == "h3_qat_4" else 0,
        is_minimal_viable_attempt=True,
    )
    return {
        "primary_phases": [primary_2048_8g],
        "expansion_phases": [],
        "minimal_viable_attempt": mvc_1024_8g,
    }


def check_environment_hygiene(env: Mapping[str, str] | None = None) -> list[str]:
    """Return any forbidden private credential env vars currently set with non-empty values."""
    source = os.environ if env is None else env
    return [k for k in FORBIDDEN_SECRET_ENV_VARS if str(source.get(k, "")).strip()]


def parse_driver_major(driver_version: str | None) -> int | None:
    """Extract the major branch integer from an NVIDIA driver string like ``595.71.05``."""
    if not driver_version:
        return None
    m = re.match(r"\s*(\d+)\.", driver_version)
    return int(m.group(1)) if m else None


def classify_physical_gpu(
    gpu_name: str | None,
    total_vram_mib: int | None,
    compute_capability: Sequence[int] | None,
) -> dict[str, Any]:
    """Classify physical GPU identity and prevent mislabeling datacenter proxies as consumer cards."""
    name = (gpu_name or "").strip()
    cc = tuple(int(x) for x in compute_capability) if compute_capability else None
    sm_str = f"sm_{cc[0]}{cc[1]}" if cc and len(cc) == 2 else None
    is_sm120 = cc == (12, 0)
    is_rtx_5070 = bool(re.search(r"\bRTX\s+5070\b", name, re.IGNORECASE)) and not re.search(
        r"\b5070\s+Ti\b", name, re.IGNORECASE
    )
    is_rtx_5060 = bool(re.search(r"\bRTX\s+5060\b", name, re.IGNORECASE)) and not re.search(
        r"\b5060\s+Ti\b", name, re.IGNORECASE
    )
    vram_matches_12gb = total_vram_mib is not None and 11_500 <= total_vram_mib <= 13_000
    vram_matches_8gb = total_vram_mib is not None and 7_500 <= total_vram_mib <= 8_600

    if is_rtx_5070 and vram_matches_12gb:
        tier = "physical_rtx_5070_12gb"
        hardware_mode = "physical_consumer_gpu"
    elif is_rtx_5060 and vram_matches_8gb:
        tier = "physical_rtx_5060_8gb"
        hardware_mode = "physical_consumer_gpu"
    elif total_vram_mib is not None and total_vram_mib <= 13_000:
        tier = "other_consumer_vram_gpu"
        hardware_mode = "physical_consumer_gpu"
    else:
        tier = "non_consumer_or_larger_gpu"
        hardware_mode = "non_consumer_gpu"

    return {
        "gpu_name": name or None,
        "total_vram_mib": total_vram_mib,
        "total_vram_gib": round(total_vram_mib / 1024.0, 3) if total_vram_mib is not None else None,
        "compute_capability": list(cc) if cc else None,
        "sm_arch": sm_str,
        "is_sm120": is_sm120,
        "tier": tier,
        "hardware_mode": hardware_mode,
    }


def parse_vllm_log_facts(log_text: str) -> dict[str, Any]:
    """Parse active kernels, weights GiB, KV cache size, concurrency, and genuine OOM signals."""
    kernels = sorted(set(LOG_PATTERNS["kernel"].findall(log_text)))
    facts: dict[str, Any] = {"kernels_named": kernels}
    for key in (
        "model_loading_gib",
        "available_kv_gib",
        "vllm_consumed_gib",
        "vllm_peak_activation_gib",
        "vllm_cudagraph_gib",
    ):
        found = LOG_PATTERNS[key].findall(log_text)
        facts[key] = float(found[-1]) if found else None

    kv_tok = LOG_PATTERNS["kv_cache_tokens"].findall(log_text)
    facts["kv_cache_tokens"] = int(kv_tok[-1].replace(",", "")) if kv_tok else None

    conc = LOG_PATTERNS["max_concurrency"].findall(log_text)
    facts["max_concurrency"] = (
        {"tokens_per_request": int(conc[-1][0].replace(",", "")), "requests": float(conc[-1][1])} if conc else None
    )

    ver = LOG_PATTERNS["vllm_version"].findall(log_text)
    facts["vllm_log_version"] = ver[-1] if ver else None

    oom_lines = [
        ln.strip()
        for ln in log_text.splitlines()
        if any(pat.search(ln) for pat in OOM_PATTERNS)
    ]
    error_lines = [
        ln.strip()
        for ln in log_text.splitlines()
        if re.search(r"(ERROR|Exception|OutOfMemory|ValueError|RuntimeError|AssertionError|Traceback)", ln)
    ]
    facts["oom_detected"] = bool(oom_lines)
    facts["oom_lines"] = oom_lines[-10:]
    facts["error_lines"] = error_lines[-15:]
    return facts


def verify_expected_kernels(
    arm: str,
    log_facts: Mapping[str, Any],
    gpu_inspect: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Verify expected quantization kernels and zero CPU offloading for ``arm``."""
    spec = PINNED_PUBLIC_MODELS[arm]
    log_kernels = set(log_facts.get("kernels_named") or [])
    expected_kernels = set(spec["expected_kernels"])
    log_kernels_ok = expected_kernels.issubset(log_kernels)

    hist = (gpu_inspect or {}).get("linear_kernel_histogram") or {}
    humming_count = int(hist.get("CompressedTensorsLinearMethod:HummingLinearKernel", 0))
    marlin_count = int(hist.get("CompressedTensorsLinearMethod:MarlinLinearKernel", 0))
    ple_method = ((gpu_inspect or {}).get("ple_module") or {}).get("quant_method")
    cpu_params = (gpu_inspect or {}).get("cpu_param_count")
    meta_params = (gpu_inspect or {}).get("meta_param_count")
    zero_cpu_offload_runtime = (cpu_params == 0 and meta_params == 0) if (cpu_params is not None) else None

    if gpu_inspect:
        humming_ok = humming_count == spec["expected_humming_layers"]
        if spec["expected_marlin_layers_exact"] is not None:
            marlin_ok = marlin_count == spec["expected_marlin_layers_exact"]
        else:
            marlin_ok = marlin_count >= spec["expected_marlin_layers_min"]
        ple_ok = ple_method == spec["expected_ple_quant_method"]
        # For stock BF16, confirm zero quantized linear kernels loaded.
        if arm == "stock_bf16":
            expected_active_ok = humming_count == 0 and marlin_count == 0 and ple_ok and not log_kernels
        else:
            expected_active_ok = bool(log_kernels_ok and humming_ok and marlin_ok and ple_ok)
    else:
        expected_active_ok = (not log_kernels) if arm == "stock_bf16" else log_kernels_ok

    return {
        "expected_kernels": sorted(expected_kernels),
        "log_kernels_seen": sorted(log_kernels),
        "log_kernels_ok": log_kernels_ok,
        "humming_layer_count": humming_count if gpu_inspect else None,
        "marlin_layer_count": marlin_count if gpu_inspect else None,
        "ple_quant_method": ple_method,
        "zero_cpu_offload_runtime_verified": zero_cpu_offload_runtime,
        "expected_kernels_verified": expected_active_ok,
    }


def compare_greedy_parity(
    ref_records: Sequence[Mapping[str, Any]],
    cand_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare greedy token IDs and top-k logprobs across two runs (determinism or cross-context/GPU)."""
    ref_by_id = {str(r["id"]): r for r in ref_records}
    cand_by_id = {str(r["id"]): r for r in cand_records}
    common_ids = sorted(set(ref_by_id) & set(cand_by_id))
    if not common_ids:
        return {"prompts_compared": 0, "exact_continuation_matches": 0, "error": "no common prompt IDs"}

    same_cont = 0
    total_tok_pos = 0
    exact_tok_matches = 0
    top1_total = 0
    top1_matches = 0
    lp_diffs: list[float] = []
    any_non_finite = False

    for pid in common_ids:
        r = ref_by_id[pid]
        c = cand_by_id[pid]
        r_ids = list(r.get("greedy_token_ids") or [])
        c_ids = list(c.get("greedy_token_ids") or [])
        if r_ids == c_ids:
            same_cont += 1
        n_pos = min(len(r_ids), len(c_ids))
        total_tok_pos += n_pos
        exact_tok_matches += sum(1 for a, b in zip(r_ids[:n_pos], c_ids[:n_pos]) if a == b)

        r_lps = r.get("greedy_logprobs") or []
        c_lps = c.get("greedy_logprobs") or []
        for r_step, c_step in zip(r_lps, c_lps):
            if not isinstance(r_step, Mapping) or not isinstance(c_step, Mapping):
                continue
            if r_step and c_step:
                r_top = max(r_step.items(), key=lambda kv: float(kv[1]))[0]
                c_top = max(c_step.items(), key=lambda kv: float(kv[1]))[0]
                top1_total += 1
                if str(r_top) == str(c_top):
                    top1_matches += 1
            for tok_k in set(r_step) & set(c_step):
                rv, cv = float(r_step[tok_k]), float(c_step[tok_k])
                if not (math.isfinite(rv) and math.isfinite(cv)):
                    any_non_finite = True
                    continue
                lp_diffs.append(abs(rv - cv))

    return {
        "prompts_compared": len(common_ids),
        "exact_continuation_matches": same_cont,
        "exact_continuation_rate": round(same_cont / len(common_ids), 4),
        "token_positions_compared": total_tok_pos,
        "token_position_match_rate": round(exact_tok_matches / total_tok_pos, 4) if total_tok_pos else None,
        "top1_positions_compared": top1_total,
        "top1_agreement": round(top1_matches / top1_total, 4) if top1_total else None,
        "logprob_pairs_compared": len(lp_diffs),
        "mean_abs_logprob_diff": round(sum(lp_diffs) / len(lp_diffs), 6) if lp_diffs else None,
        "max_abs_logprob_diff": round(max(lp_diffs), 6) if lp_diffs else None,
        "has_non_finite_logprob": any_non_finite,
    }


def compare_archived_reference_parity(
    ref_doc: Mapping[str, Any],
    observed_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare live greedy outputs against genuine archived SM120 (RTX PRO 6000) & SM100 (B200) outputs."""
    ref_prompts = {str(p["id"]): p for p in (ref_doc.get("prompts") or [])}
    obs_by_id = {str(r["id"]): r for r in observed_records}
    common_ids = [pid for pid in ref_prompts if pid in obs_by_id]
    if not common_ids:
        return {"prompts_compared": 0, "error": "no common prompt IDs with archived parity reference"}

    exact_prompt_matches = 0
    total_tokens = 0
    matched_tokens = 0
    prompt_len_mismatches = 0
    any_non_finite = False
    rtx_lp_diffs: list[float] = []
    b200_lp_diffs: list[float] = []
    per_prompt: list[dict[str, Any]] = []

    for pid in common_ids:
        ref_p = ref_prompts[pid]
        obs = obs_by_id[pid]
        ref_ids = [int(t) for t in ref_p["reference_greedy_token_ids"]]
        obs_ids = [int(t) for t in (obs.get("greedy_token_ids") or [])]
        same_ids = ref_ids == obs_ids
        if same_ids:
            exact_prompt_matches += 1
        n_pos = min(len(ref_ids), len(obs_ids))
        total_tokens += len(ref_ids)
        pos_hits = sum(1 for a, b in zip(ref_ids[:n_pos], obs_ids[:n_pos]) if a == b)
        matched_tokens += pos_hits
        exp_pt = ref_p.get("expected_prompt_tokens")
        obs_pt = obs.get("prompt_tokens")
        pt_ok = (obs_pt == exp_pt) if (exp_pt is not None and obs_pt is not None) else None
        if pt_ok is False:
            prompt_len_mismatches += 1
        if obs.get("has_non_finite_logprob"):
            any_non_finite = True

        obs_chosen_lps = obs.get("chosen_token_logprobs") or []
        rtx_ref_lps = ref_p.get("rtx_pro_6000_sm120_chosen_logprobs") or []
        b200_ref_lps = ref_p.get("b200_sm100_chosen_logprobs") or []
        p_rtx_diffs: list[float] = []
        p_b200_diffs: list[float] = []
        for idx in range(min(n_pos, len(obs_chosen_lps), len(rtx_ref_lps), len(b200_ref_lps))):
            if ref_ids[idx] != obs_ids[idx]:
                continue
            ov = obs_chosen_lps[idx]
            if ov is None or not math.isfinite(float(ov)):
                any_non_finite = True
                continue
            d_rtx = abs(float(ov) - float(rtx_ref_lps[idx]))
            d_b200 = abs(float(ov) - float(b200_ref_lps[idx]))
            p_rtx_diffs.append(d_rtx)
            p_b200_diffs.append(d_b200)
            rtx_lp_diffs.append(d_rtx)
            b200_lp_diffs.append(d_b200)

        per_prompt.append(
            {
                "id": pid,
                "prompt_tokens_match": pt_ok,
                "exact_16tok_match": same_ids,
                "matched_tokens": pos_hits,
                "total_tokens": len(ref_ids),
                "max_abs_lp_diff_vs_rtx_pro_6000": round(max(p_rtx_diffs), 6) if p_rtx_diffs else None,
                "max_abs_lp_diff_vs_b200": round(max(p_b200_diffs), 6) if p_b200_diffs else None,
            }
        )

    return {
        "reference_schema": ref_doc.get("schema"),
        "reference_sources": ["archived_rtx_pro_6000_sm120", "archived_modal_b200_sm100"],
        "is_genuine_archived_reference": True,
        "prompts_compared": len(common_ids),
        "exact_prompt_matches": exact_prompt_matches,
        "exact_prompt_match_rate": round(exact_prompt_matches / len(common_ids), 4),
        "token_positions_compared": total_tokens,
        "token_positions_matched": matched_tokens,
        "token_position_match_rate": round(matched_tokens / total_tokens, 4) if total_tokens else None,
        "prompt_token_length_mismatches": prompt_len_mismatches,
        "vs_rtx_pro_6000_sm120": {
            "matched_tokens_with_lp": len(rtx_lp_diffs),
            "mean_abs_chosen_logprob_diff": round(sum(rtx_lp_diffs) / len(rtx_lp_diffs), 6) if rtx_lp_diffs else None,
            "max_abs_chosen_logprob_diff": round(max(rtx_lp_diffs), 6) if rtx_lp_diffs else None,
        },
        "vs_modal_b200_sm100": {
            "matched_tokens_with_lp": len(b200_lp_diffs),
            "mean_abs_chosen_logprob_diff": round(sum(b200_lp_diffs) / len(b200_lp_diffs), 6) if b200_lp_diffs else None,
            "max_abs_chosen_logprob_diff": round(max(b200_lp_diffs), 6) if b200_lp_diffs else None,
        },
        "has_non_finite_logprob": any_non_finite,
        "per_prompt": per_prompt,
    }


def compact_log_text(log_text: str, *, head_lines: int = 80, tail_lines: int = 120) -> str:
    """Keep header, all kernel/memory/OOM lines, and tail verbatim while staying compact."""
    lines = log_text.splitlines()
    if len(lines) <= head_lines + tail_lines + 40:
        return log_text
    keep_idx: set[int] = set(range(head_lines)) | set(range(len(lines) - tail_lines, len(lines)))
    important_re = re.compile(
        r"(Humming|Marlin|Model loading took|KV cache|Maximum concurrency|Actual usage|"
        r"out of memory|OutOfMemory|ERROR|Traceback|ValueError|RuntimeError|quantization|CUDA)",
        re.IGNORECASE,
    )
    for idx, ln in enumerate(lines):
        if important_re.search(ln):
            keep_idx.add(idx)
    out: list[str] = []
    prev = -1
    for idx in sorted(keep_idx):
        if prev != -1 and idx > prev + 1:
            out.append(f"... [{idx - prev - 1} lines omitted for compact export] ...")
        out.append(lines[idx])
        prev = idx
    return "\n".join(out) + "\n"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _nvidia_smi_query(fields: Sequence[str], gpu_index: int = 0) -> list[str] | None:
    try:
        res = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits", "-i", str(gpu_index)],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if res.returncode != 0 or not res.stdout.strip():
        return None
    line = res.stdout.strip().splitlines()[0]
    return [part.strip() for part in line.split(",")]


def _nvidia_smi_cuda_version() -> str | None:
    try:
        res = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return None
    if res.returncode != 0:
        return None
    m = re.search(r"CUDA Version:\s*([\d.]+)", res.stdout)
    return m.group(1) if m else None


def _device_used_mib(gpu_index: int = 0) -> int | None:
    vals = _nvidia_smi_query(["memory.used"], gpu_index=gpu_index)
    if not vals:
        return None
    try:
        return int(float(vals[0]))
    except ValueError:
        return None


class PeakVramSampler:
    """High-frequency ``nvidia-smi`` VRAM peak sampler (creates zero extra CUDA context)."""

    def __init__(self, period: float = 0.1, gpu_index: int = 0) -> None:
        self.period = period
        self.gpu_index = gpu_index
        self.peak_mib = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "PeakVramSampler":
        initial = _device_used_mib(self.gpu_index)
        if initial is not None:
            self.peak_mib = max(self.peak_mib, initial)
            self.samples += 1
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)
        final = _device_used_mib(self.gpu_index)
        if final is not None:
            self.peak_mib = max(self.peak_mib, final)
            self.samples += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            val = _device_used_mib(self.gpu_index)
            if val is not None:
                self.peak_mib = max(self.peak_mib, val)
                self.samples += 1
            self._stop.wait(self.period)


def _read_linux_meminfo_gib() -> dict[str, float | None]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return {"system_ram_total_gib": None, "system_ram_available_gib": None}
    txt = meminfo.read_text(encoding="utf-8", errors="ignore")
    tot_m = re.search(r"^MemTotal:\s+(\d+)\s+kB", txt, re.MULTILINE)
    avail_m = re.search(r"^MemAvailable:\s+(\d+)\s+kB", txt, re.MULTILINE)
    return {
        "system_ram_total_gib": round(int(tot_m.group(1)) / (1024.0**2), 2) if tot_m else None,
        "system_ram_available_gib": round(int(avail_m.group(1)) / (1024.0**2), 2) if avail_m else None,
    }


def _existing_disk_anchor(path: Path) -> Path:
    cur = path
    for candidate in (cur, *cur.parents):
        if candidate.exists():
            return candidate
    return Path.cwd()


def collect_environment_preflight(work_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Inspect GPU identity, host driver, CUDA/PyTorch/vLLM versions, RAM, disk, and secret hygiene."""
    smi_fields = (
        "name",
        "memory.total",
        "memory.free",
        "memory.used",
        "driver_version",
        "pci.bus_id",
        "pcie.link.gen.max",
        "pcie.link.width.max",
        "clocks.max.mem",
    )
    smi_vals = _nvidia_smi_query(smi_fields)
    smi_map = dict(zip(smi_fields, smi_vals)) if smi_vals and len(smi_vals) == len(smi_fields) else {}
    total_mib = int(float(smi_map["memory.total"])) if smi_map.get("memory.total") else None
    free_mib = int(float(smi_map["memory.free"])) if smi_map.get("memory.free") else None
    used_mib = int(float(smi_map["memory.used"])) if smi_map.get("memory.used") else None
    driver_ver = smi_map.get("driver_version")
    driver_major = parse_driver_major(driver_ver)
    driver_cuda = _nvidia_smi_cuda_version()

    pkg_versions: dict[str, str | None] = {
        "python": sys.version.split()[0],
        "torch": None,
        "torch_cuda": None,
        "vllm": None,
        "compressed_tensors": None,
        "transformers": None,
        "flashinfer": None,
        "humming": None,
    }
    cc: tuple[int, int] | None = None
    torch_device_name: str | None = None
    try:
        import torch  # noqa: PLC0415

        pkg_versions["torch"] = getattr(torch, "__version__", None)
        pkg_versions["torch_cuda"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            cc = tuple(int(x) for x in torch.cuda.get_device_capability(0))
            torch_device_name = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass

    for mod_name, key in (
        ("vllm", "vllm"),
        ("compressed_tensors", "compressed_tensors"),
        ("transformers", "transformers"),
        ("flashinfer", "flashinfer"),
        ("humming", "humming"),
    ):
        try:
            mod = __import__(mod_name)
            pkg_versions[key] = getattr(mod, "__version__", "installed")
        except Exception:  # noqa: BLE001
            pass

    gpu_identity = classify_physical_gpu(smi_map.get("name") or torch_device_name, total_mib, cc)
    disk = shutil.disk_usage(_existing_disk_anchor(work_dir))
    out_disk = shutil.disk_usage(_existing_disk_anchor(out_dir))
    ram = _read_linux_meminfo_gib()
    leaked_secrets = check_environment_hygiene()

    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_identity": gpu_identity,
        "nvidia_smi": {
            "driver_version": driver_ver,
            "driver_major": driver_major,
            "driver_meets_cuda13_min_580": (driver_major >= MIN_DRIVER_MAJOR_FOR_CUDA13) if driver_major else None,
            "driver_meets_recommended_595": (driver_major >= RECOMMENDED_DRIVER_MAJOR) if driver_major else None,
            "driver_reported_cuda": driver_cuda,
            "memory_total_mib": total_mib,
            "memory_free_mib": free_mib,
            "memory_used_mib": used_mib,
            "pci_bus_id": smi_map.get("pci.bus_id"),
            "pcie_link_gen_max": smi_map.get("pcie.link.gen.max"),
            "pcie_link_width_max": smi_map.get("pcie.link.width.max"),
            "clocks_max_mem_mhz": smi_map.get("clocks.max.mem"),
        },
        "container_env": {
            "CUDA_VERSION": os.environ.get("CUDA_VERSION"),
            "NV_CUDA_CUDART_VERSION": os.environ.get("NV_CUDA_CUDART_VERSION"),
            "VLLM_ENABLE_CUDA_COMPATIBILITY": os.environ.get("VLLM_ENABLE_CUDA_COMPATIBILITY"),
            "TORCH_CUDA_ARCH_LIST": os.environ.get("TORCH_CUDA_ARCH_LIST"),
            "VLLM_USE_V2_MODEL_RUNNER": os.environ.get("VLLM_USE_V2_MODEL_RUNNER"),
            "VLLM_BUILD_COMMIT": os.environ.get("VLLM_BUILD_COMMIT"),
            "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        },
        "packages": pkg_versions,
        "host_resources": {
            **ram,
            "work_dir_free_gib": round(disk.free / (1024.0**3), 2),
            "work_dir_total_gib": round(disk.total / (1024.0**3), 2),
            "out_dir_free_gib": round(out_disk.free / (1024.0**3), 2),
        },
        "security_hygiene": {
            "leaked_secret_env_vars": leaked_secrets,
            "clean_environment": not leaked_secrets,
        },
    }


def inspect_loaded_vllm_model(model: Any) -> dict[str, Any]:
    """Top-level RPC for ``LLM.apply_model`` confirming active kernels and zero CPU offloading."""
    import torch  # noqa: PLC0415

    info: dict[str, Any] = {
        "torch_cuda_memory_allocated_mib": round(torch.cuda.memory_allocated() / (1024.0**2), 1)
        if torch.cuda.is_available()
        else None,
        "torch_cuda_memory_reserved_mib": round(torch.cuda.memory_reserved() / (1024.0**2), 1)
        if torch.cuda.is_available()
        else None,
        "torch_cuda_max_memory_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024.0**2), 1)
        if torch.cuda.is_available()
        else None,
        "ple_module": None,
        "linear_kernel_histogram": {},
        "cuda_param_count": 0,
        "cpu_param_count": 0,
        "cpu_param_bytes": 0,
        "meta_param_count": 0,
        "total_param_bytes": 0,
    }

    for _, param in model.named_parameters():
        nbytes = int(param.numel()) * int(param.element_size())
        info["total_param_bytes"] += nbytes
        dev_type = param.device.type
        if dev_type == "cuda":
            info["cuda_param_count"] += 1
        elif dev_type == "cpu":
            info["cpu_param_count"] += 1
            info["cpu_param_bytes"] += nbytes
        elif dev_type == "meta":
            info["meta_param_count"] += 1

    for name, mod in model.named_modules():
        qm = getattr(mod, "quant_method", None)
        qm_name = type(qm).__name__ if qm is not None else None
        scheme = getattr(mod, "scheme", None)
        kernel = getattr(scheme, "kernel", None) if scheme is not None else None
        kernel_name = type(kernel).__name__ if kernel is not None else None

        if qm is not None and "Linear" in type(mod).__name__:
            key = f"{qm_name}:{kernel_name or 'none'}"
            info["linear_kernel_histogram"][key] = info["linear_kernel_histogram"].get(key, 0) + 1

        if name.endswith("embed_tokens_per_layer"):
            tensors: dict[str, dict[str, Any]] = {}
            total_b = 0
            for pname, p in mod.named_parameters(recurse=False):
                nb = int(p.numel()) * int(p.element_size())
                total_b += nb
                tensors[pname] = {"shape": list(p.shape), "dtype": str(p.dtype), "device": str(p.device), "bytes": nb}
            info["ple_module"] = {
                "module_path": name,
                "quant_method": qm_name,
                "total_gpu_gib": round(total_b / (1024.0**3), 4),
                "has_bf16_weight": any("bfloat16" in t["dtype"] and k == "weight" for k, t in tensors.items()),
            }

    info["total_param_gib"] = round(info["total_param_bytes"] / (1024.0**3), 4)
    return info


def download_and_verify_public_model(arm: str, work_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Anonymously download pinned public revision and verify exact ``model.safetensors`` SHA-256."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    spec = PINNED_PUBLIC_MODELS[arm]
    model_dir = work_dir / "models" / arm
    model_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    snapshot_download(
        repo_id=spec["repo_id"],
        revision=spec["revision"],
        local_dir=str(model_dir),
        token=False,
    )
    dl_seconds = round(time.monotonic() - started, 2)
    st_path = model_dir / spec["safetensors_file"]
    if not st_path.is_file():
        raise FileNotFoundError(f"expected {st_path} missing after downloading {spec['repo_id']}@{spec['revision']}")

    got_bytes = st_path.stat().st_size
    got_sha = _sha256_file(st_path)
    bytes_ok = got_bytes == spec["expected_bytes"]
    sha_ok = got_sha == spec["expected_sha256"]
    if not (bytes_ok and sha_ok):
        raise RuntimeError(
            f"model integrity mismatch for {arm} ({spec['repo_id']}@{spec['revision']}): "
            f"bytes={got_bytes} (expected {spec['expected_bytes']}), "
            f"sha256={got_sha} (expected {spec['expected_sha256']})"
        )
    return model_dir, {
        "arm": arm,
        "repo_id": spec["repo_id"],
        "revision": spec["revision"],
        "anonymous_download": True,
        "download_seconds": dl_seconds,
        "safetensors_bytes": got_bytes,
        "safetensors_sha256": got_sha,
        "hash_verified": True,
    }


def _format_chat_prompt(tokenizer: Any, user_text: str) -> str:
    return str(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    )


def _build_near_context_prompt(tokenizer: Any, max_model_len: int) -> tuple[str, int]:
    """Construct an original synthetic prompt filling ``max_model_len - 256`` tokens."""
    target_prompt_tokens = max(256, max_model_len - 256)
    base_instruction = (
        "Read the technical notes below and reply with exactly one concise sentence summarizing the theme.\n\n"
    )
    repeats = max(4, target_prompt_tokens // 20)
    candidate_body = base_instruction + (NEAR_CONTEXT_SENTENCE * repeats)
    formatted = _format_chat_prompt(tokenizer, candidate_body)
    tok_ids = tokenizer.encode(formatted, add_special_tokens=False)
    while len(tok_ids) < target_prompt_tokens:
        repeats = int(repeats * 1.4) + 4
        candidate_body = base_instruction + (NEAR_CONTEXT_SENTENCE * repeats)
        formatted = _format_chat_prompt(tokenizer, candidate_body)
        tok_ids = tokenizer.encode(formatted, add_special_tokens=False)
    # Trim cleanly to target_prompt_tokens on token boundary.
    if len(tok_ids) > target_prompt_tokens:
        # Preserve chat prompt tail by shrinking repeats via binary search.
        lo, hi = 1, repeats
        best_formatted = formatted
        best_len = len(tok_ids)
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = _format_chat_prompt(tokenizer, base_instruction + (NEAR_CONTEXT_SENTENCE * mid))
            clen = len(tokenizer.encode(cand, add_special_tokens=False))
            if clen <= target_prompt_tokens:
                best_formatted, best_len = cand, clen
                lo = mid + 1
            else:
                hi = mid - 1
        return best_formatted, best_len
    return formatted, len(tok_ids)


def _extract_step_logprobs(raw_logprobs: Any) -> tuple[list[dict[str, float]], bool]:
    """Serialize vLLM greedy per-step top-k logprobs and detect any NaN/Inf values."""
    steps: list[dict[str, float]] = []
    has_non_finite = False
    if not raw_logprobs:
        return steps, False
    for step in raw_logprobs:
        if not step:
            steps.append({})
            continue
        entry: dict[str, float] = {}
        for tok_id, lp_obj in step.items():
            val = float(getattr(lp_obj, "logprob", lp_obj))
            if not math.isfinite(val):
                has_non_finite = True
            entry[str(tok_id)] = round(val, 6)
        steps.append(entry)
    return steps, has_non_finite


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return round(ordered[idx], 4)


def run_probe_subprocess(args: argparse.Namespace) -> int:
    """Child process: run one isolated vLLM engine config and capture exact VRAM, kernels, and metrics."""
    from vllm import EngineArgs, LLM, SamplingParams  # noqa: PLC0415

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cg_sizes = [int(x) for x in args.cudagraph_capture_sizes.split(",") if x.strip()] if args.cudagraph_capture_sizes else []

    engine_fields = {f.name for f in dataclasses.fields(EngineArgs)}
    llm_kwargs: dict[str, Any] = {
        "model": str(args.model_dir),
        "dtype": "bfloat16",
        "max_model_len": int(args.max_model_len),
        "max_num_seqs": int(args.max_num_seqs),
        "max_num_batched_tokens": int(args.max_num_batched_tokens),
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "seed": 0,
        "enable_prefix_caching": False,
        "enforce_eager": bool(args.enforce_eager),
    }
    cpu_offload_flag_enforced = False
    if "cpu_offload_gb" in engine_fields:
        llm_kwargs["cpu_offload_gb"] = 0
        cpu_offload_flag_enforced = True
    swap_space_flag_enforced = False
    if "swap_space" in engine_fields:
        llm_kwargs["swap_space"] = 0
        swap_space_flag_enforced = True
    text_only_mm_limits_enforced = False
    if args.text_only_mm_limits and "limit_mm_per_prompt" in engine_fields:
        llm_kwargs["limit_mm_per_prompt"] = dict(TEXT_ONLY_MM_LIMITS)
        text_only_mm_limits_enforced = True
    kv_cache_memory_bytes_enforced = None
    if args.kv_cache_memory_bytes and int(args.kv_cache_memory_bytes) > 0 and "kv_cache_memory_bytes" in engine_fields:
        llm_kwargs["kv_cache_memory_bytes"] = int(args.kv_cache_memory_bytes)
        kv_cache_memory_bytes_enforced = int(args.kv_cache_memory_bytes)
    if cg_sizes and (not args.enforce_eager) and "compilation_config" in engine_fields:
        llm_kwargs["compilation_config"] = {"cudagraph_capture_sizes": cg_sizes}

    record: dict[str, Any] = {
        "arm": args.arm,
        "tag": args.tag,
        "max_model_len": int(args.max_model_len),
        "concurrency": int(args.concurrency),
        "max_num_seqs": int(args.max_num_seqs),
        "max_num_batched_tokens": int(args.max_num_batched_tokens),
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "enforce_eager": bool(args.enforce_eager),
        "cudagraph_capture_sizes": cg_sizes,
        "text_only_mm_limits_requested": bool(args.text_only_mm_limits),
        "text_only_mm_limits_enforced": text_only_mm_limits_enforced,
        "limit_mm_per_prompt": dict(TEXT_ONLY_MM_LIMITS) if text_only_mm_limits_enforced else None,
        "kv_cache_memory_bytes_requested": int(args.kv_cache_memory_bytes) if args.kv_cache_memory_bytes else None,
        "kv_cache_memory_bytes_enforced": kv_cache_memory_bytes_enforced,
        "cpu_offload_gb_enforced_zero": cpu_offload_flag_enforced,
        "swap_space_gb_enforced_zero": swap_space_flag_enforced,
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "idle_used_mib": _device_used_mib(),
        "startup_succeeded": False,
    }
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    t_load = time.monotonic()
    try:
        with PeakVramSampler(period=0.1) as load_sampler:
            llm = LLM(**llm_kwargs)
    except Exception as exc:  # noqa: BLE001 - capture genuine startup OOM peak and exception
        record |= {
            "load_seconds": round(time.monotonic() - t_load, 2),
            "cold_start_peak_used_mib": load_sampler.peak_mib,
            "steady_state_used_mib": _device_used_mib(),
            "overall_peak_used_mib": load_sampler.peak_mib,
            "error": f"{type(exc).__name__}: {exc}"[:1500],
            "traceback_tail": traceback.format_exc()[-2000:],
        }
        out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        raise

    record |= {
        "startup_succeeded": True,
        "load_seconds": round(time.monotonic() - t_load, 2),
        "cold_start_peak_used_mib": load_sampler.peak_mib,
        "steady_state_used_mib": _device_used_mib(),
    }

    gpu_inspect = None
    gpu_inspect_error = None
    try:
        raw = llm.apply_model(inspect_loaded_vllm_model)
        gpu_inspect = raw[0] if isinstance(raw, list) and raw else raw
    except Exception as exc:  # noqa: BLE001
        gpu_inspect_error = f"{type(exc).__name__}: {exc}"[:600]
    record["gpu_inspect"] = gpu_inspect
    record["gpu_inspect_error"] = gpu_inspect_error

    tokenizer = llm.get_tokenizer()
    demo_formatted = [_format_chat_prompt(tokenizer, p["prompt"]) for p in DEMO_PROMPTS]

    # Warmup 1 short generation to exclude one-time Triton JIT from latency statistics.
    llm.generate(demo_formatted[:1], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
    record["post_warmup_steady_used_mib"] = _device_used_mib()

    peaks = [record["cold_start_peak_used_mib"] or 0, record["steady_state_used_mib"] or 0]

    # 0. Stage 4 (Primary): Genuine archived SM120 (RTX PRO 6000) & SM100 (Modal B200) greedy parity
    if args.archived_parity_ref and args.arm == "h3_qat_4":
        ref_doc = json.loads(Path(args.archived_parity_ref).read_text(encoding="utf-8"))
        ref_prompts = list(ref_doc.get("prompts") or [])
        arch_sp = SamplingParams(
            temperature=0.0,
            max_tokens=ARCHIVED_PARITY_MAX_TOKENS,
            logprobs=ARCHIVED_PARITY_TOP_LOGPROBS,
            seed=0,
        )
        arch_obs: list[dict[str, Any]] = []
        with PeakVramSampler(period=0.1) as arch_sampler:
            for p_row in ref_prompts:
                pt_ids = tokenizer.encode(str(p_row["prompt"]), add_special_tokens=False)
                out = llm.generate([{"prompt_token_ids": pt_ids}], arch_sp, use_tqdm=False)[0]
                comp = out.outputs[0]
                tok_ids = [int(t) for t in comp.token_ids]
                step_lps, non_fin = _extract_step_logprobs(comp.logprobs)
                chosen_lps = [
                    step_lps[i].get(str(tok_ids[i])) if i < len(step_lps) else None
                    for i in range(len(tok_ids))
                ]
                arch_obs.append(
                    {
                        "id": str(p_row["id"]),
                        "prompt_tokens": len(pt_ids),
                        "greedy_token_ids": tok_ids,
                        "chosen_token_logprobs": chosen_lps,
                        "has_non_finite_logprob": non_fin,
                    }
                )
        peaks.append(arch_sampler.peak_mib)
        record["archived_reference_greedy_parity"] = compare_archived_reference_parity(ref_doc, arch_obs)
        record["archived_reference_greedy_parity"]["peak_used_mib"] = arch_sampler.peak_mib
        out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    # 1. Single-request (c=1) throughput, latency, and secondary repeat determinism check.
    if args.run_greedy_parity:
        greedy_sp = SamplingParams(
            temperature=0.0,
            max_tokens=GREEDY_MAX_TOKENS,
            logprobs=GREEDY_TOP_LOGPROBS,
            seed=0,
        )
        run_sets: list[list[dict[str, Any]]] = []
        c1_latencies: list[float] = []
        c1_ms_per_tok: list[float] = []
        c1_ttfts: list[float] = []
        c1_total_tokens = 0
        c1_total_seconds = 0.0
        with PeakVramSampler(period=0.1) as c1_sampler:
            for pass_idx in range(2):
                pass_recs: list[dict[str, Any]] = []
                for p_meta, prompt_str in zip(DEMO_PROMPTS, demo_formatted):
                    t_req = time.perf_counter()
                    req_out = llm.generate([prompt_str], greedy_sp, use_tqdm=False)[0]
                    dt = time.perf_counter() - t_req
                    comp = req_out.outputs[0]
                    tok_ids = list(comp.token_ids)
                    step_lps, non_fin = _extract_step_logprobs(comp.logprobs)
                    if pass_idx == 0:
                        c1_latencies.append(dt)
                        c1_total_tokens += len(tok_ids)
                        c1_total_seconds += dt
                        if tok_ids:
                            c1_ms_per_tok.append(1000.0 * dt / len(tok_ids))
                        metrics = getattr(req_out, "metrics", None)
                        if metrics is not None:
                            arr = getattr(metrics, "arrival_time", None)
                            ftt = getattr(metrics, "first_token_time", None)
                            if arr is not None and ftt is not None and ftt >= arr:
                                c1_ttfts.append(float(ftt - arr))
                    pass_recs.append(
                        {
                            "id": p_meta["id"],
                            "token_count": len(tok_ids),
                            "token_ids_sha256": hashlib.sha256(json.dumps(tok_ids).encode("utf-8")).hexdigest(),
                            "greedy_token_ids": tok_ids,
                            "greedy_logprobs": step_lps,
                            "has_non_finite_logprob": non_fin,
                            "text_preview": (comp.text or "")[:160],
                        }
                    )
                run_sets.append(pass_recs)

        peaks.append(c1_sampler.peak_mib)
        repeat_parity = compare_greedy_parity(run_sets[0], run_sets[1])
        record["c1_benchmark"] = {
            "prompts": len(DEMO_PROMPTS),
            "completion_tokens": c1_total_tokens,
            "total_seconds": round(c1_total_seconds, 3),
            "tokens_per_second": round(c1_total_tokens / c1_total_seconds, 2) if c1_total_seconds > 0 else None,
            "median_ms_per_token": round(statistics.median(c1_ms_per_tok), 3) if c1_ms_per_tok else None,
            "latency_p50_s": _percentile(c1_latencies, 50),
            "latency_p95_s": _percentile(c1_latencies, 95),
            "ttft_p50_s": _percentile(c1_ttfts, 50) if c1_ttfts else None,
            "peak_used_mib": c1_sampler.peak_mib,
        }
        record["secondary_repeat_determinism"] = repeat_parity
        record["greedy_repeat_determinism"] = repeat_parity
        if args.parity_out:
            Path(args.parity_out).write_text(
                json.dumps(
                    {"arm": args.arm, "tag": args.tag, "max_model_len": int(args.max_model_len), "records": run_sets[0]},
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            record["parity_file"] = str(Path(args.parity_out).name)
        out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    # 2. Empirical near-context capacity check (prefill near max_model_len + 64 decode tokens).
    if args.run_near_context_check:
        near_prompt, near_tok_count = _build_near_context_prompt(tokenizer, int(args.max_model_len))
        try:
            with PeakVramSampler(period=0.1) as ctx_sampler:
                t_ctx = time.perf_counter()
                ctx_out = llm.generate(
                    [near_prompt],
                    SamplingParams(temperature=0.0, max_tokens=NEAR_CTX_GEN_TOKENS),
                    use_tqdm=False,
                )[0]
                ctx_elapsed = time.perf_counter() - t_ctx
            comp_n = len(ctx_out.outputs[0].token_ids)
            record["near_context_check"] = {
                "prompt_tokens": near_tok_count,
                "completion_tokens": comp_n,
                "total_tokens": near_tok_count + comp_n,
                "max_model_len": int(args.max_model_len),
                "elapsed_seconds": round(ctx_elapsed, 3),
                "peak_used_mib": ctx_sampler.peak_mib,
                "passed": comp_n > 0 and bool(ctx_out.outputs[0].text.strip()),
            }
            peaks.append(ctx_sampler.peak_mib)
        except Exception as exc:  # noqa: BLE001
            record["near_context_check"] = {
                "prompt_tokens": near_tok_count,
                "max_model_len": int(args.max_model_len),
                "passed": False,
                "oom": "out of memory" in str(exc).lower(),
                "error": f"{type(exc).__name__}: {exc}"[:600],
            }
        out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    # 3. Dedicated concurrency snapshot (when concurrency > 1) + up to 32-request reliability batch.
    if int(args.concurrency) > 1:
        conc_n = int(args.concurrency)
        conc_prompts = [demo_formatted[i % len(demo_formatted)] for i in range(conc_n)]
        conc_sp = SamplingParams(temperature=0.0, max_tokens=256, seed=0)
        with PeakVramSampler(period=0.1) as conc_sampler:
            t_conc = time.perf_counter()
            conc_outputs = llm.generate(conc_prompts, conc_sp, use_tqdm=False)
            conc_elapsed = time.perf_counter() - t_conc
        peaks.append(conc_sampler.peak_mib)
        conc_tokens = sum(len(o.outputs[0].token_ids) for o in conc_outputs)
        conc_completed = sum(1 for o in conc_outputs if o.outputs and len(o.outputs[0].token_ids) > 0)
        record["concurrent_batch_benchmark"] = {
            "concurrency": conc_n,
            "completed_requests": conc_completed,
            "completion_tokens": conc_tokens,
            "wall_seconds": round(conc_elapsed, 3),
            "tokens_per_second": round(conc_tokens / conc_elapsed, 2) if conc_elapsed > 0 else None,
            "peak_used_mib": conc_sampler.peak_mib,
        }

    if int(args.reliability_requests) > 0:
        n_req = int(args.reliability_requests)
        batch_prompts = [demo_formatted[i % len(demo_formatted)] for i in range(n_req)]
        rel_sp = SamplingParams(temperature=0.0, max_tokens=256, seed=0)
        with PeakVramSampler(period=0.1) as rel_sampler:
            t_rel = time.perf_counter()
            rel_outputs = llm.generate(batch_prompts, rel_sp, use_tqdm=False)
            rel_elapsed = time.perf_counter() - t_rel
        peaks.append(rel_sampler.peak_mib)
        comp_tokens = sum(len(o.outputs[0].token_ids) for o in rel_outputs)
        completed = sum(1 for o in rel_outputs if o.outputs and len(o.outputs[0].token_ids) > 0)
        empty_count = sum(1 for o in rel_outputs if not (o.outputs and (o.outputs[0].text or "").strip()))
        per_req_lats: list[float] = []
        for o in rel_outputs:
            m = getattr(o, "metrics", None)
            if m is not None:
                arr = getattr(m, "arrival_time", None)
                fin = getattr(m, "finished_time", None)
                if arr is not None and fin is not None and fin >= arr:
                    per_req_lats.append(float(fin - arr))
        record["reliability_batch"] = {
            "offered_requests": n_req,
            "concurrency_cap": int(args.max_num_seqs),
            "completed_requests": completed,
            "failed_requests": n_req - completed,
            "empty_outputs": empty_count,
            "completion_tokens": comp_tokens,
            "wall_seconds": round(rel_elapsed, 3),
            "tokens_per_second": round(comp_tokens / rel_elapsed, 2) if rel_elapsed > 0 else None,
            "latency_p50_s": _percentile(per_req_lats, 50),
            "latency_p95_s": _percentile(per_req_lats, 95),
            "peak_used_mib": rel_sampler.peak_mib,
            "passed": completed == n_req and empty_count == 0,
        }

    record["overall_peak_used_mib"] = max(peaks)
    record["overall_peak_used_gib"] = round(max(peaks) / 1024.0, 4)
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


def _launch_child_probe(
    *,
    arm: str,
    model_dir: Path,
    phase: PhaseConfig,
    out_dir: Path,
    timeout_s: int,
    archived_parity_ref: Path | None = None,
) -> dict[str, Any]:
    """Run one phase in an isolated child process so VRAM resets cleanly and OOM logs are preserved."""
    probe_json = out_dir / "raw" / f"{arm}__{phase.tag}.json"
    probe_log = out_dir / "logs" / f"{arm}__{phase.tag}.log"
    parity_json = out_dir / "raw" / f"{arm}__{phase.tag}__parity.json"
    probe_json.parent.mkdir(parents=True, exist_ok=True)
    probe_log.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "probe",
        "--arm",
        arm,
        "--tag",
        phase.tag,
        "--model-dir",
        str(model_dir),
        "--max-model-len",
        str(phase.max_model_len),
        "--concurrency",
        str(phase.concurrency),
        "--max-num-seqs",
        str(phase.max_num_seqs),
        "--max-num-batched-tokens",
        str(phase.max_num_batched_tokens),
        "--gpu-memory-utilization",
        str(phase.gpu_memory_utilization),
        "--reliability-requests",
        str(phase.reliability_requests),
        "--out",
        str(probe_json),
    ]
    if phase.enforce_eager:
        cmd.append("--enforce-eager")
    if phase.cudagraph_capture_sizes:
        cmd.extend(["--cudagraph-capture-sizes", ",".join(str(x) for x in phase.cudagraph_capture_sizes)])
    if phase.text_only_mm_limits:
        cmd.append("--text-only-mm-limits")
    if phase.kv_cache_memory_bytes:
        cmd.extend(["--kv-cache-memory-bytes", str(phase.kv_cache_memory_bytes)])
    if phase.run_greedy_parity:
        cmd.extend(["--run-greedy-parity", "--parity-out", str(parity_json)])
    if archived_parity_ref is not None and phase.run_greedy_parity and arm == "h3_qat_4":
        cmd.extend(["--archived-parity-ref", str(archived_parity_ref)])
    if phase.run_near_context_check:
        cmd.append("--run-near-context-check")

    env = {k: v for k, v in os.environ.items() if k not in FORBIDDEN_SECRET_ENV_VARS}
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    # Keep dev endpoints disabled on untrusted rental hosts.
    env["VLLM_SERVER_DEV_MODE"] = "0"

    t0 = time.monotonic()
    timed_out = False
    with open(probe_log, "w", encoding="utf-8") as log_fh:
        try:
            proc = subprocess.run(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True, env=env, timeout=timeout_s)
            rc = int(proc.returncode)
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = 124
    wall_s = round(time.monotonic() - t0, 2)

    raw_log = probe_log.read_text(encoding="utf-8", errors="replace") if probe_log.is_file() else ""
    facts = parse_vllm_log_facts(raw_log)
    body = json.loads(probe_json.read_text(encoding="utf-8")) if probe_json.is_file() else {}
    kernel_check = verify_expected_kernels(arm, facts, body.get("gpu_inspect"))

    combined_err = raw_log + "\n" + str(body.get("error", ""))
    if timed_out:
        status = "TIMEOUT"
    elif rc == 0 and body.get("startup_succeeded"):
        status = "COMPLETED"
    elif facts.get("oom_detected") or "out of memory" in str(body.get("error", "")).lower():
        status = "OOM_STARTUP" if not body.get("startup_succeeded") else "OOM_RUNTIME"
    elif any(p.search(combined_err) for p in KERNEL_OR_ARCH_PATTERNS):
        status = "KERNEL_OR_ARCH_ERROR"
    elif any(p.search(combined_err) for p in INFRA_OR_DRIVER_PATTERNS):
        status = "INFRA_OR_DRIVER_ERROR"
    else:
        status = "FAILED"

    return {
        "arm": arm,
        "tag": phase.tag,
        "is_minimal_viable_attempt": phase.is_minimal_viable_attempt,
        "status": status,
        "returncode": rc,
        "wall_seconds": wall_s,
        "log_facts": facts,
        "kernel_and_offload_verification": kernel_check,
        "telemetry": body,
        "parity_path": str(parity_json) if parity_json.is_file() else None,
        "log_file": str(probe_log.name),
    }


def render_markdown_summary(report: Mapping[str, Any]) -> str:
    """Render a compact, honest human-readable summary table for the export bundle."""
    env = report.get("environment") or {}
    gpu = env.get("gpu_identity") or {}
    smi = env.get("nvidia_smi") or {}
    lines = [
        "# Physical Consumer GPU Deployment Smoke Summary",
        "",
        f"- **GPU Identity:** `{gpu.get('gpu_name')}` (`{gpu.get('total_vram_mib')} MiB`, `{gpu.get('sm_arch')}`, mode=`{gpu.get('hardware_mode')}`)",
        f"- **Host Driver / CUDA:** driver `{smi.get('driver_version')}` (CUDA `{smi.get('driver_reported_cuda')}`), container CUDA `{(env.get('container_env') or {}).get('CUDA_VERSION')}`, vLLM `{(env.get('packages') or {}).get('vllm')}`, torch `{(env.get('packages') or {}).get('torch')}`",
        f"- **Profile:** `{report.get('profile')}` | **Elapsed:** `{report.get('elapsed_seconds')} s` | **Security Hygiene Clean:** `{((env.get('security_hygiene') or {}).get('clean_environment'))}`",
        "",
        "| Arm | Phase | Status | Cold Peak (MiB) | Steady (MiB) | Weights (GiB) | KV Tokens | c=1 tok/s (p50 s) | Rel-32 (tok/s) | Kernels / 0-Offload |",
        "|---|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    for arm_name, arm_data in (report.get("arms") or {}).items():
        for phase_tag, p in (arm_data.get("phases") or {}).items():
            tel = p.get("telemetry") or {}
            lf = p.get("log_facts") or {}
            kv = p.get("kernel_and_offload_verification") or {}
            c1 = tel.get("c1_benchmark") or {}
            rel = tel.get("reliability_batch") or {}
            c1_str = f"{c1.get('tokens_per_second')} ({c1.get('latency_p50_s')}s)" if c1 else "—"
            rel_str = (
                f"{rel.get('completed_requests')}/{rel.get('offered_requests')} ({rel.get('tokens_per_second')} tok/s)"
                if rel
                else "—"
            )
            kern_str = f"ok={kv.get('expected_kernels_verified')}, cpu0={kv.get('zero_cpu_offload_runtime_verified')}"
            lines.append(
                f"| `{arm_name}` | `{phase_tag}` | **{p.get('status')}** | "
                f"{tel.get('cold_start_peak_used_mib') or '—'} | {tel.get('steady_state_used_mib') or '—'} | "
                f"{lf.get('model_loading_gib') or '—'} | {lf.get('kv_cache_tokens') or '—'} | "
                f"{c1_str} | {rel_str} | {kern_str} |"
            )
    return "\n".join(lines) + "\n"


def export_compact_bundle(out_dir: Path, report: Mapping[str, Any]) -> Path:
    """Package compact aggregate JSON, markdown summary, parity reference, and trimmed logs into a tarball."""
    bundle_root = out_dir / "export_staging"
    if bundle_root.exists():
        shutil.rmtree(bundle_root)
    (bundle_root / "logs").mkdir(parents=True, exist_ok=True)

    (bundle_root / "aggregate_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (bundle_root / "summary.md").write_text(render_markdown_summary(report), encoding="utf-8")

    # Include compact logs (verbatim OOM errors + header + tail).
    logs_dir = out_dir / "logs"
    if logs_dir.is_dir():
        for lf in sorted(logs_dir.glob("*.log")):
            compact = compact_log_text(lf.read_text(encoding="utf-8", errors="replace"))
            (bundle_root / "logs" / lf.name).write_text(compact, encoding="utf-8")

    # Include H3-QAT-4 parity reference if generated.
    raw_dir = out_dir / "raw"
    if raw_dir.is_dir():
        for pf in sorted(raw_dir.glob("h3_qat_4__*__parity.json")):
            shutil.copy2(pf, bundle_root / pf.name)

    tar_path = out_dir / "export_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(bundle_root, arcname="consumer_gpu_smoke_export")
    return tar_path


def run_suite(args: argparse.Namespace) -> int:
    """Orchestrate physical consumer GPU verification in strict 8-step priority order."""
    out_dir = Path(args.out_dir).resolve()
    work_dir = Path(args.work_dir).resolve()

    leaked = check_environment_hygiene()
    if leaked and not args.allow_secret_env:
        raise RuntimeError(
            f"Refusing to run on third-party host with private credential env vars set: {leaked}. "
            "Unset all private tokens before execution."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    env_info = collect_environment_preflight(work_dir, out_dir)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in PINNED_PUBLIC_MODELS:
            raise ValueError(f"unknown arm {a!r}; choices: {sorted(PINNED_PUBLIC_MODELS)}")

    archived_parity_ref: Path | None = None
    if args.archived_parity_ref:
        archived_parity_ref = Path(args.archived_parity_ref).resolve()
        if not archived_parity_ref.is_file():
            raise FileNotFoundError(f"Archived parity reference JSON not found: {archived_parity_ref}")
    else:
        for cand in (
            Path(__file__).resolve().parent / "h3_qat_4_sm120_sm100_parity_reference.json",
            Path(__file__).resolve().parents[2] / "configs" / "edgethink" / "h3_qat_4_sm120_sm100_parity_reference.json",
        ):
            if cand.is_file():
                archived_parity_ref = cand
                break

    # Build strict priority-ordered stage schedule:
    #   Stage 2-5: H3-QAT-4 core (ctx2048_c1_rel32: cold boot, kernels/0-offload, archived parity, 32-req rel)
    #   Stage 6:   Matched baselines (google_w4_qat, stock_bf16) at ctx2048_c1 (+ 1 MVC on failure)
    #   Stage 7:   H3-QAT-4 expansion (ctx4096_c1, ctx8192_c4) ONLY after Stages 2-6 complete
    ordered_schedule: list[dict[str, Any]] = []
    if "h3_qat_4" in arms:
        h3_plan = build_phase_plan(args.profile, "h3_qat_4")
        ordered_schedule.append(
            {
                "stage": "stages_2_to_5_h3_core_ctx2048_c1_parity_rel32",
                "arm": "h3_qat_4",
                "phases": [dataclasses.asdict(p) for p in h3_plan["primary_phases"]],
                "minimal_viable_attempt": dataclasses.asdict(h3_plan["minimal_viable_attempt"]),
            }
        )
    for base_arm in arms:
        if base_arm == "h3_qat_4":
            continue
        b_plan = build_phase_plan(args.profile, base_arm)
        ordered_schedule.append(
            {
                "stage": f"stage_6_matched_baseline_{base_arm}",
                "arm": base_arm,
                "phases": [dataclasses.asdict(p) for p in b_plan["primary_phases"]],
                "minimal_viable_attempt": dataclasses.asdict(b_plan["minimal_viable_attempt"]),
            }
        )
    if "h3_qat_4" in arms:
        h3_plan = build_phase_plan(args.profile, "h3_qat_4")
        if h3_plan["expansion_phases"]:
            ordered_schedule.append(
                {
                    "stage": "stage_7_h3_larger_context_and_concurrency",
                    "arm": "h3_qat_4",
                    "phases": [dataclasses.asdict(p) for p in h3_plan["expansion_phases"]],
                    "minimal_viable_attempt": None,
                }
            )

    if args.dry_run:
        dry = {
            "schema": SCHEMA_VERSION,
            "mode": "dry_run",
            "profile": args.profile,
            "max_wall_minutes": args.max_wall_minutes,
            "archived_parity_ref_present": archived_parity_ref is not None,
            "archived_parity_ref_name": archived_parity_ref.name if archived_parity_ref else None,
            "execution_stage_order": list(EXECUTION_STAGE_ORDER),
            "ordered_schedule": ordered_schedule,
            "environment": env_info,
        }
        print(json.dumps(dry, indent=2), flush=True)
        return 0

    if not args.allow_non_sm120 and env_info["gpu_identity"]["is_sm120"] is False:
        raise RuntimeError(
            f"Expected SM120 Blackwell consumer GPU, got {env_info['gpu_identity']}. "
            "Pass --allow-non-sm120 only for non-SM120 reference runs."
        )

    ref_parity_records = None
    if args.reference_parity_json:
        ref_doc = json.loads(Path(args.reference_parity_json).read_text(encoding="utf-8"))
        ref_parity_records = ref_doc.get("records") if isinstance(ref_doc, Mapping) else ref_doc

    started = time.monotonic()
    deadline = started + float(args.max_wall_minutes) * 60.0
    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "profile": args.profile,
        "max_wall_minutes": float(args.max_wall_minutes),
        "execution_stage_order": list(EXECUTION_STAGE_ORDER),
        "archived_parity_ref_name": archived_parity_ref.name if archived_parity_ref else None,
        "environment": env_info,
        "arms": {},
        "cross_context_and_reference_parity": {},
        "budget_stopped": False,
    }

    h3_model_dir: Path | None = None
    h3_core_ok = False
    try:
        # --- STAGES 2-5: H3-QAT-4 Core (ctx2048_c1 + kernels/0-offload + archived parity + 32-req rel) ---
        if "h3_qat_4" in arms:
            arm_entry: dict[str, Any] = {"download": None, "phases": {}}
            report["arms"]["h3_qat_4"] = arm_entry
            h3_plan = build_phase_plan(args.profile, "h3_qat_4")
            h3_model_dir, arm_entry["download"] = download_and_verify_public_model("h3_qat_4", work_dir)
            core_phase = h3_plan["primary_phases"][0]
            rem = deadline - time.monotonic()
            if rem < MIN_RESERVE_SECONDS:
                report["budget_stopped"] = True
                arm_entry["phases"][core_phase.tag] = {"status": "SKIPPED_TIMEBOX"}
            else:
                res = _launch_child_probe(
                    arm="h3_qat_4",
                    model_dir=h3_model_dir,
                    phase=core_phase,
                    out_dir=out_dir,
                    timeout_s=min(PROBE_TIMEOUT_SECONDS, max(120, int(rem - 15))),
                    archived_parity_ref=archived_parity_ref,
                )
                arm_entry["phases"][core_phase.tag] = res
                h3_core_ok = res["status"] == "COMPLETED"
                if (not h3_core_ok) and h3_plan["minimal_viable_attempt"] is not None:
                    rem_mvc = deadline - time.monotonic()
                    if rem_mvc >= MIN_RESERVE_SECONDS:
                        mvc = h3_plan["minimal_viable_attempt"]
                        arm_entry["phases"][mvc.tag] = _launch_child_probe(
                            arm="h3_qat_4",
                            model_dir=h3_model_dir,
                            phase=mvc,
                            out_dir=out_dir,
                            timeout_s=min(PROBE_TIMEOUT_SECONDS, max(120, int(rem_mvc - 15))),
                            archived_parity_ref=archived_parity_ref,
                        )

        # --- STAGE 6: Matched Baselines (google_w4_qat, stock_bf16) at ctx2048_c1 (+ 1 MVC attempt) ---
        for base_arm in arms:
            if base_arm == "h3_qat_4":
                continue
            remaining_s = deadline - time.monotonic()
            if remaining_s < MIN_RESERVE_SECONDS:
                report["budget_stopped"] = True
                report["arms"][base_arm] = {"status": "SKIPPED_TIMEBOX", "remaining_seconds": round(remaining_s, 1)}
                break
            b_entry: dict[str, Any] = {"download": None, "phases": {}}
            report["arms"][base_arm] = b_entry
            b_dir: Path | None = None
            try:
                b_dir, b_entry["download"] = download_and_verify_public_model(base_arm, work_dir)
                b_plan = build_phase_plan(args.profile, base_arm)
                p0 = b_plan["primary_phases"][0]
                rem = deadline - time.monotonic()
                res0 = _launch_child_probe(
                    arm=base_arm,
                    model_dir=b_dir,
                    phase=p0,
                    out_dir=out_dir,
                    timeout_s=min(PROBE_TIMEOUT_SECONDS, max(120, int(rem - 15))),
                )
                b_entry["phases"][p0.tag] = res0
                if res0["status"] != "COMPLETED" and b_plan["minimal_viable_attempt"] is not None:
                    rem_m = deadline - time.monotonic()
                    if rem_m >= MIN_RESERVE_SECONDS:
                        mvc = b_plan["minimal_viable_attempt"]
                        b_entry["phases"][mvc.tag] = _launch_child_probe(
                            arm=base_arm,
                            model_dir=b_dir,
                            phase=mvc,
                            out_dir=out_dir,
                            timeout_s=min(PROBE_TIMEOUT_SECONDS, max(120, int(rem_m - 15))),
                        )
            finally:
                if args.cleanup_model_after_arm and b_dir is not None and b_dir.exists():
                    shutil.rmtree(b_dir, ignore_errors=True)

        # --- STAGE 7: H3-QAT-4 Larger Context & Concurrency (ctx4096_c1 -> ctx8192_c4) ---
        if "h3_qat_4" in arms and h3_core_ok and h3_model_dir is not None:
            h3_entry = report["arms"]["h3_qat_4"]
            h3_plan = build_phase_plan(args.profile, "h3_qat_4")
            for exp_phase in h3_plan["expansion_phases"]:
                rem = deadline - time.monotonic()
                if rem < MIN_RESERVE_SECONDS:
                    report["budget_stopped"] = True
                    h3_entry["phases"][exp_phase.tag] = {"status": "SKIPPED_TIMEBOX"}
                    break
                exp_res = _launch_child_probe(
                    arm="h3_qat_4",
                    model_dir=h3_model_dir,
                    phase=exp_phase,
                    out_dir=out_dir,
                    timeout_s=min(PROBE_TIMEOUT_SECONDS, max(120, int(rem - 15))),
                )
                h3_entry["phases"][exp_phase.tag] = exp_res
                if exp_res["status"] != "COMPLETED":
                    break

            # Cross-context greedy parity (ctx2048 vs ctx4096) and optional external reference parity.
            parity_files = [
                (tag, Path(p["parity_path"]))
                for tag, p in h3_entry["phases"].items()
                if p.get("parity_path") and Path(p["parity_path"]).is_file()
            ]
            if len(parity_files) >= 2:
                r0 = json.loads(parity_files[0][1].read_text(encoding="utf-8"))["records"]
                r1 = json.loads(parity_files[1][1].read_text(encoding="utf-8"))["records"]
                report["cross_context_and_reference_parity"][
                    f"h3_qat_4__{parity_files[0][0]}_vs_{parity_files[1][0]}"
                ] = compare_greedy_parity(r0, r1)
            if ref_parity_records and parity_files:
                r0 = json.loads(parity_files[0][1].read_text(encoding="utf-8"))["records"]
                report["cross_context_and_reference_parity"][
                    f"h3_qat_4__{parity_files[0][0]}_vs_reference"
                ] = compare_greedy_parity(ref_parity_records, r0)
    finally:
        if args.cleanup_model_after_arm and h3_model_dir is not None and h3_model_dir.exists():
            shutil.rmtree(h3_model_dir, ignore_errors=True)
        report["elapsed_seconds"] = round(time.monotonic() - started, 2)
        (out_dir / "aggregate_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "summary.md").write_text(render_markdown_summary(report), encoding="utf-8")
        tar_path = export_compact_bundle(out_dir, report)

    print(
        json.dumps(
            {
                "schema": SCHEMA_VERSION,
                "elapsed_seconds": report["elapsed_seconds"],
                "export_bundle": str(tar_path),
                "export_bundle_bytes": tar_path.stat().st_size,
                "arm_statuses": {
                    arm: {tag: p.get("status") for tag, p in (data.get("phases") or {}).items()}
                    for arm, data in report["arms"].items()
                },
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preflight", help="Inspect GPU identity, host driver, CUDA/vLLM stack, RAM, and disk.")
    p_pre.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    p_pre.add_argument("--out-dir", default=DEFAULT_OUT_DIR)

    p_run = sub.add_parser("run", help="Run staged consumer GPU verification across pinned public models.")
    p_run.add_argument("--profile", choices=("rtx5070", "rtx5060_stretch"), default="rtx5070")
    p_run.add_argument("--arms", default="h3_qat_4,google_w4_qat,stock_bf16")
    p_run.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    p_run.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p_run.add_argument("--max-wall-minutes", type=float, default=DEFAULT_MAX_WALL_MINUTES)
    p_run.add_argument("--archived-parity-ref", default=None, help="Sanitized archived SM120/SM100 parity reference JSON.")
    p_run.add_argument("--reference-parity-json", default=None)
    p_run.add_argument("--cleanup-model-after-arm", action=argparse.BooleanOptionalAction, default=True)
    p_run.add_argument("--allow-non-sm120", action="store_true", default=False)
    p_run.add_argument("--allow-secret-env", action="store_true", default=False)
    p_run.add_argument("--dry-run", action="store_true", default=False)

    p_probe = sub.add_parser("probe", help="Internal single-engine child probe.")
    p_probe.add_argument("--arm", required=True)
    p_probe.add_argument("--tag", required=True)
    p_probe.add_argument("--model-dir", required=True)
    p_probe.add_argument("--max-model-len", type=int, required=True)
    p_probe.add_argument("--concurrency", type=int, required=True)
    p_probe.add_argument("--max-num-seqs", type=int, required=True)
    p_probe.add_argument("--max-num-batched-tokens", type=int, required=True)
    p_probe.add_argument("--gpu-memory-utilization", type=float, required=True)
    p_probe.add_argument("--enforce-eager", action="store_true", default=False)
    p_probe.add_argument("--cudagraph-capture-sizes", default="")
    p_probe.add_argument("--text-only-mm-limits", action="store_true", default=False)
    p_probe.add_argument("--kv-cache-memory-bytes", type=int, default=0)
    p_probe.add_argument("--run-greedy-parity", action="store_true", default=False)
    p_probe.add_argument("--archived-parity-ref", default=None)
    p_probe.add_argument("--run-near-context-check", action="store_true", default=False)
    p_probe.add_argument("--reliability-requests", type=int, default=0)
    p_probe.add_argument("--parity-out", default=None)
    p_probe.add_argument("--out", required=True)

    p_cmp = sub.add_parser("compare-parity", help="Compare two saved greedy parity JSON files offline.")
    p_cmp.add_argument("--ref-json", required=True)
    p_cmp.add_argument("--cand-json", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "preflight":
        info = collect_environment_preflight(Path(args.work_dir), Path(args.out_dir))
        print(json.dumps(info, indent=2), flush=True)
        return 0
    if args.command == "run":
        return run_suite(args)
    if args.command == "probe":
        return run_probe_subprocess(args)
    if args.command == "compare-parity":
        ref_doc = json.loads(Path(args.ref_json).read_text(encoding="utf-8"))
        cand_doc = json.loads(Path(args.cand_json).read_text(encoding="utf-8"))
        res = compare_greedy_parity(
            ref_doc.get("records") if isinstance(ref_doc, Mapping) else ref_doc,
            cand_doc.get("records") if isinstance(cand_doc, Mapping) else cand_doc,
        )
        print(json.dumps(res, indent=2), flush=True)
        return 0
    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
