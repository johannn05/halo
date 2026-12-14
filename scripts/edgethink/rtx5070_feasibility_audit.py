"""CPU-only analytical bridge from 96 GB RTX PRO 6000 allocator-proxy logs to physical RTX 5070 (12 GB).

Grounded strictly in verified repository artifacts (zero GPU jobs, $0.00 spent):
  - artifacts/precision_audit/quasar/config.json (Gemma-4 E4B hybrid KV architecture)
  - logs/23f/p03_constrained_memory_comparison.json (P0.3 H3-QAT-4 vs Google W4 QAT)
  - artifacts/memory_demo_23f/strict_peak_run1/report.json (strict-peak 12 GiB & 8 GiB probes)
  - artifacts/conv_w4_23/bf16_master_diag/bf16_master_eval_report.json (Stock/Master BF16 15.20 GiB)

Complements (without overlapping or duplicating) consumer_gpu_smoke.py / CONSUMER_GPU_DEPLOYMENT_RUNBOOK.md
on the concurrent work-cpu-lockin branch.

Explicit Disclosure:
  physical_hardware_verified = False. Analytical VRAM projections and 96 GB allocator-proxy measurements
  NEVER constitute verified physical consumer-GPU execution until measured on real RTX 5070 silicon.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]

SCHEMA_VERSION = "edgethink.rtx5070_feasibility_bridge.v1"

# Hardware reference constants (published NVIDIA Blackwell specifications)
RTX_PRO_6000_SPECS = {
    "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Workstation/Server",
    "compute_capability": "sm_120 (120f)",
    "vram_mib": 97_884,  # 95.59 GiB reported by nvidia-smi in strict_peak_run1
    "memory_bandwidth_gbs": 1792.0,
}

RTX_5070_SPECS = {
    "gpu_name": "NVIDIA GeForce RTX 5070 (GB205, 12 GB GDDR7)",
    "compute_capability": "sm_120",
    "vram_mib": 12_227,  # Exact nvidia-smi physical VRAM reported on Vast.ai RTX 5070 hosts
    "nominal_vram_mib": 12_288,
    "memory_bandwidth_gbs": 672.0,
    "min_driver_branch": "580+ (recommended >= 595; CUDA 13.0.2 container, VLLM_ENABLE_CUDA_COMPATIBILITY=0)",
    "recommended_host_ram_gib": 32,
    "min_host_ram_gib": 28,
    "min_disk_free_gib": 60,
}

RTX_5060_SPECS = {
    "gpu_name": "NVIDIA GeForce RTX 5060 (GB206, 8 GB GDDR7, stretch target)",
    "compute_capability": "sm_120",
    "vram_mib": 8_151,  # Exact nvidia-smi physical VRAM reported on Vast.ai RTX 5060 hosts
    "nominal_vram_mib": 8_192,
    "memory_bandwidth_gbs": 448.0,
}


def compute_gemma4_kv_architecture(config: Mapping[str, Any]) -> dict[str, Any]:
    """Derive exact Gemma-4 E4B hybrid KV-cache layer & per-token byte counts from config.json."""
    tc = config.get("text_config", config)
    num_layers = int(tc["num_hidden_layers"])
    num_kv_shared = int(tc["num_kv_shared_layers"])
    kv_owning_layers = num_layers - num_kv_shared
    layer_types = list(tc["layer_types"])
    if len(layer_types) != num_layers:
        raise ValueError(f"layer_types length {len(layer_types)} != num_hidden_layers {num_layers}")

    owning_types = layer_types[:kv_owning_layers]
    full_owning = sum(1 for t in owning_types if t == "full_attention")
    sliding_owning = sum(1 for t in owning_types if t == "sliding_attention")
    total_full = sum(1 for t in layer_types if t == "full_attention")
    total_sliding = sum(1 for t in layer_types if t == "sliding_attention")

    num_kv_heads = int(tc["num_key_value_heads"])
    sliding_head_dim = int(tc["head_dim"])
    per_layer_cfg = tc.get("per_layer_config", {})
    global_head_dims = {int(v["head_dim"]) for v in per_layer_cfg.values() if "head_dim" in v}
    full_head_dim = max(global_head_dims) if global_head_dims else sliding_head_dim
    sliding_window = int(tc["sliding_window"])
    dtype_bytes = 2  # BF16 KV cache (kv_cache_dtype=auto)

    # K + V = 2 tensors
    full_bytes_per_token_per_layer = 2 * num_kv_heads * full_head_dim * dtype_bytes
    sliding_bytes_per_token_per_layer = 2 * num_kv_heads * sliding_head_dim * dtype_bytes
    full_bytes_per_token_total = full_owning * full_bytes_per_token_per_layer
    sliding_bytes_per_token_total = sliding_owning * sliding_bytes_per_token_per_layer
    sliding_window_cap_mib_per_req = (
        sliding_bytes_per_token_total * sliding_window
    ) / (1024.0**2)
    full_16k_mib_per_req = (full_bytes_per_token_total * 16_384) / (1024.0**2)

    return {
        "num_hidden_layers": num_layers,
        "total_full_attention_layers": total_full,
        "total_sliding_attention_layers": total_sliding,
        "num_kv_shared_layers": num_kv_shared,
        "kv_owning_layers": kv_owning_layers,
        "kv_owning_full_layers": full_owning,
        "kv_owning_sliding_layers": sliding_owning,
        "num_kv_heads": num_kv_heads,
        "sliding_head_dim": sliding_head_dim,
        "full_head_dim": full_head_dim,
        "sliding_window": sliding_window,
        "kv_dtype_bytes_bf16": dtype_bytes,
        "full_owning_bytes_per_token": full_bytes_per_token_total,
        "sliding_owning_bytes_per_token": sliding_bytes_per_token_total,
        "full_16k_kv_mib_per_request": round(full_16k_mib_per_req, 2),
        "sliding_window_cap_mib_per_request": round(sliding_window_cap_mib_per_req, 2),
        "dense_42_layer_full_16k_mib_reference": round(
            (num_layers * full_bytes_per_token_per_layer * 16_384) / (1024.0**2), 2
        ),
    }


def project_physical_vram_scenario(
    *,
    scenario_name: str,
    physical_vram_mib: int,
    os_display_reserve_mib: int,
    weights_mib: float,
    cuda_context_mib: float,
    kv_cache_mib: float,
    activation_warmup_mib: float,
    cudagraph_mib: float,
    allocator_slack_mib: float,
    mm_warmup_spike_mib: float,
    effective_kv_bytes_per_token: float,
    max_model_len: int,
) -> dict[str, Any]:
    """Compute conservative physical VRAM steady-state & load-peak budget with explicit margin."""
    usable_vram_mib = physical_vram_mib - os_display_reserve_mib
    steady_mib = weights_mib + cuda_context_mib + kv_cache_mib + cudagraph_mib + allocator_slack_mib
    peak_mib = steady_mib + activation_warmup_mib + mm_warmup_spike_mib
    margin_mib = usable_vram_mib - peak_mib
    kv_tokens_est = int((kv_cache_mib * 1024.0 * 1024.0) / effective_kv_bytes_per_token)
    max_conc = round(kv_tokens_est / max_model_len, 2)

    if margin_mib >= 1024.0:
        verdict = "FEASIBLE_WITH_SAFETY_MARGIN"
    elif margin_mib >= 256.0:
        verdict = "FEASIBLE_TIGHT_MARGIN"
    elif margin_mib >= 0.0:
        verdict = "MARGINAL_HIGH_OOM_RISK"
    else:
        verdict = "PROJECTED_OOM"

    return {
        "scenario": scenario_name,
        "unverified_projection": True,
        "requires_physical_hardware_execution": True,
        "physical_vram_mib": physical_vram_mib,
        "os_display_reserve_mib": os_display_reserve_mib,
        "usable_vram_mib": usable_vram_mib,
        "weights_mib": round(weights_mib, 1),
        "cuda_context_mib": round(cuda_context_mib, 1),
        "kv_cache_mib": round(kv_cache_mib, 1),
        "activation_warmup_mib": round(activation_warmup_mib, 1),
        "cudagraph_mib": round(cudagraph_mib, 1),
        "allocator_slack_mib": round(allocator_slack_mib, 1),
        "mm_warmup_spike_mib": round(mm_warmup_spike_mib, 1),
        "projected_steady_used_mib": round(steady_mib, 1),
        "projected_load_peak_mib": round(peak_mib, 1),
        "projected_margin_mib": round(margin_mib, 1),
        "estimated_kv_tokens": kv_tokens_est,
        "max_model_len": max_model_len,
        "estimated_max_concurrency": max_conc,
        "verdict": verdict,
    }


def build_feasibility_payload(
    repo_root: Path,
    artifacts_root: Path,
) -> dict[str, Any]:
    """Assemble the complete CPU-only RTX 5070 feasibility bridge payload from verified logs."""
    cfg_path = artifacts_root / "precision_audit" / "quasar" / "config.json"
    p03_path = repo_root / "logs" / "23f" / "p03_constrained_memory_comparison.json"
    strict_path = artifacts_root / "memory_demo_23f" / "strict_peak_run1" / "report.json"
    bf16_path = repo_root / "artifacts" / "conv_w4_23" / "bf16_master_diag" / "bf16_master_eval_report.json"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    p03 = json.loads(p03_path.read_text(encoding="utf-8"))
    strict_rep = json.loads(strict_path.read_text(encoding="utf-8"))
    bf16_rep = json.loads(bf16_path.read_text(encoding="utf-8"))

    kv_arch = compute_gemma4_kv_architecture(cfg)

    p12 = strict_rep["probes"]["strict_12gib_cudagraph"]
    p8 = strict_rep["probes"]["strict_8gib_cudagraph"]

    # Empirical effective bytes/token from strict_peak_run1
    emp_bytes_per_tok_16k = p12["kv_cache_memory_bytes"] / p12["kv_cache_tokens"]
    emp_bytes_per_tok_4k = p8["kv_cache_memory_bytes"] / p8["kv_cache_tokens"]

    # Measured H3-QAT-4 loaded weights and overheads on sm_120 (RTX PRO 6000)
    h3_weights_mib = round(float(p12["weights_gib"]) * 1024.0, 1)  # 5.62 GiB = 5754.9 MiB
    # Observed steady overhead in strict_12gib_cudagraph: 11695 - 5754.9 - 4096.0 = 1844.1 MiB
    # (includes CUDA driver/context ~492 MiB + mm encoder cache/buffers + cudagraph 92 MiB + PyTorch allocator slack)
    strict12_non_weight_non_kv_steady_mib = round(
        float(p12["loaded_used_mib"]) - h3_weights_mib - (p12["kv_cache_memory_bytes"] / (1024.0**2)),
        1,
    )
    strict12_load_spike_mib = float(p12["load_peak_used_mib"] - p12["loaded_used_mib"])  # 192 MiB
    strict8_load_spike_mib = float(p8["load_peak_used_mib"] - p8["loaded_used_mib"])  # 630 MiB

    # Conservative physical RTX 5070 (12,288 MiB) & RTX 5060 (8,192 MiB) scenarios
    # Baseline components calibrated directly against strict_12gib_cudagraph:
    #   weights = 5,755 MiB (5.62 GiB)
    #   CUDA context + vLLM runtime + FlashInfer/Triton workspace = 600 MiB (conservative vs 492 MiB logged)
    #   cudagraph ([1,2,4,8]) = 95 MiB (0.09 GiB logged)
    #   PyTorch expandable_segments allocator slack = 350 MiB
    #   text-only warmup activation (max_num_batched_tokens=1024, mm disabled) = 260 MiB
    #   multimodal video warmup spike (if NOT disabled, as seen in strict_8gib_cudagraph) = 630 MiB
    scenarios = [
        project_physical_vram_scenario(
            scenario_name="rtx5070_headless_as_tested_4gib_kv_with_mm_warmup",
            physical_vram_mib=RTX_5070_SPECS["vram_mib"],
            os_display_reserve_mib=150,
            weights_mib=h3_weights_mib,
            cuda_context_mib=600.0,
            kv_cache_mib=4096.0,
            activation_warmup_mib=260.0,
            cudagraph_mib=95.0,
            allocator_slack_mib=650.0,  # reflects non-disabled encoder buffers + slack (~1,844 total steady overhead)
            mm_warmup_spike_mib=strict12_load_spike_mib,
            effective_kv_bytes_per_token=emp_bytes_per_tok_16k,
            max_model_len=16_384,
        ),
        project_physical_vram_scenario(
            scenario_name="rtx5070_headless_recommended_3gib_kv_text_only",
            physical_vram_mib=RTX_5070_SPECS["vram_mib"],
            os_display_reserve_mib=150,
            weights_mib=h3_weights_mib,
            cuda_context_mib=600.0,
            kv_cache_mib=3072.0,
            activation_warmup_mib=260.0,
            cudagraph_mib=95.0,
            allocator_slack_mib=350.0,
            mm_warmup_spike_mib=0.0,
            effective_kv_bytes_per_token=emp_bytes_per_tok_16k,
            max_model_len=16_384,
        ),
        project_physical_vram_scenario(
            scenario_name="rtx5070_headless_conservative_2.5gib_kv_text_only",
            physical_vram_mib=RTX_5070_SPECS["vram_mib"],
            os_display_reserve_mib=150,
            weights_mib=h3_weights_mib,
            cuda_context_mib=600.0,
            kv_cache_mib=2560.0,
            activation_warmup_mib=260.0,
            cudagraph_mib=95.0,
            allocator_slack_mib=350.0,
            mm_warmup_spike_mib=0.0,
            effective_kv_bytes_per_token=emp_bytes_per_tok_16k,
            max_model_len=16_384,
        ),
        project_physical_vram_scenario(
            scenario_name="rtx5070_linux_desktop_xorg_2.5gib_kv_text_only",
            physical_vram_mib=RTX_5070_SPECS["vram_mib"],
            os_display_reserve_mib=750,
            weights_mib=h3_weights_mib,
            cuda_context_mib=600.0,
            kv_cache_mib=2560.0,
            activation_warmup_mib=260.0,
            cudagraph_mib=95.0,
            allocator_slack_mib=350.0,
            mm_warmup_spike_mib=0.0,
            effective_kv_bytes_per_token=emp_bytes_per_tok_16k,
            max_model_len=16_384,
        ),
        project_physical_vram_scenario(
            scenario_name="rtx5070_windows_wddm_wsl2_1.5gib_kv_text_only",
            physical_vram_mib=RTX_5070_SPECS["vram_mib"],
            os_display_reserve_mib=1400,
            weights_mib=h3_weights_mib,
            cuda_context_mib=600.0,
            kv_cache_mib=1536.0,
            activation_warmup_mib=260.0,
            cudagraph_mib=95.0,
            allocator_slack_mib=350.0,
            mm_warmup_spike_mib=0.0,
            effective_kv_bytes_per_token=emp_bytes_per_tok_16k,
            max_model_len=16_384,
        ),
        project_physical_vram_scenario(
            scenario_name="rtx5060_8gb_headless_stretch_0.5gib_kv_text_only_eager",
            physical_vram_mib=RTX_5060_SPECS["vram_mib"],
            os_display_reserve_mib=150,
            weights_mib=h3_weights_mib,
            cuda_context_mib=600.0,
            kv_cache_mib=512.0,
            activation_warmup_mib=260.0,
            cudagraph_mib=0.0,
            allocator_slack_mib=350.0,
            mm_warmup_spike_mib=0.0,
            effective_kv_bytes_per_token=emp_bytes_per_tok_4k,
            max_model_len=4_096,
        ),
        project_physical_vram_scenario(
            scenario_name="comparator_google_w4_qat_on_rtx5070_headless",
            physical_vram_mib=RTX_5070_SPECS["vram_mib"],
            os_display_reserve_mib=150,
            weights_mib=round(11.08 * 1024.0, 1),
            cuda_context_mib=600.0,
            kv_cache_mib=512.0,
            activation_warmup_mib=260.0,
            cudagraph_mib=0.0,
            allocator_slack_mib=350.0,
            mm_warmup_spike_mib=0.0,
            effective_kv_bytes_per_token=emp_bytes_per_tok_4k,
            max_model_len=4_096,
        ),
        project_physical_vram_scenario(
            scenario_name="comparator_stock_bf16_on_rtx5070_headless",
            physical_vram_mib=RTX_5070_SPECS["vram_mib"],
            os_display_reserve_mib=150,
            weights_mib=round(float(bf16_rep["vllm_bf16_audit"]["loaded_model_weights_gib"]) * 1024.0, 1),
            cuda_context_mib=600.0,
            kv_cache_mib=512.0,
            activation_warmup_mib=260.0,
            cudagraph_mib=0.0,
            allocator_slack_mib=350.0,
            mm_warmup_spike_mib=0.0,
            effective_kv_bytes_per_token=emp_bytes_per_tok_4k,
            max_model_len=4_096,
        ),
    ]

    # Memory-bandwidth scaling estimate (c=1 decode is largely memory-bandwidth bound)
    bw_ratio = RTX_PRO_6000_SPECS["memory_bandwidth_gbs"] / RTX_5070_SPECS["memory_bandwidth_gbs"]
    measured_c1_ms = float(p12["c1_ms_per_token"]["median"])
    # Analytical bracket: optimistic 0.80x BW scaling (if kernel/CPU overhead amortizes),
    # pure BW scaling 1.00x (2.67x slower), conservative 1.15x (smaller L2 cache: 48 MB vs 96 MB)
    proj_c1_ms_low = round(measured_c1_ms * bw_ratio * 0.80, 2)
    proj_c1_ms_mid = round(measured_c1_ms * bw_ratio, 2)
    proj_c1_ms_high = round(measured_c1_ms * bw_ratio * 1.15, 2)

    return {
        "schema": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "physical_hardware_verified": False,
        "hardware_disclosure": (
            "All empirical numbers below come from 96 GB NVIDIA RTX PRO 6000 (Blackwell sm_120) "
            "allocation-constrained proxy runs (vllm-0.32.0-1.3.0). Physical RTX 5070 (12 GB) and "
            "RTX 5060 (8 GB) figures are analytical engineering projections until measured on real silicon."
        ),
        "hardware_specs": {
            "measured_proxy": RTX_PRO_6000_SPECS,
            "target_rtx5070_12gb": RTX_5070_SPECS,
            "stretch_rtx5060_8gb": RTX_5060_SPECS,
        },
        "gemma4_e4b_kv_architecture": kv_arch,
        "empirical_allocator_proxy_measurements": {
            "source_files": [
                "logs/23f/p03_constrained_memory_comparison.json",
                "artifacts/memory_demo_23f/strict_peak_run1/report.json",
                "artifacts/conv_w4_23/bf16_master_diag/bf16_master_eval_report.json",
            ],
            "p03_h3_qat_4_12gib": p03["arms"][0],
            "p03_h3_qat_4_8gib": p03["arms"][1],
            "p03_google_w4_qat_12gib": p03["arms"][2],
            "strict_12gib_cudagraph": {
                "loaded_used_mib": p12["loaded_used_mib"],
                "load_peak_used_mib": p12["load_peak_used_mib"],
                "serving_peak_c32_mib": p12["offered_c32"]["peak_used_mib"],
                "within_12288_mib": p12["within_target_budget_mib"],
                "headroom_mib": p12["headroom_mib"],
                "weights_gib": p12["weights_gib"],
                "kv_cache_memory_bytes": p12["kv_cache_memory_bytes"],
                "kv_cache_tokens": p12["kv_cache_tokens"],
                "empirical_kv_bytes_per_token_at_16k": round(emp_bytes_per_tok_16k, 1),
                "max_concurrency_16k": p12["max_concurrency"]["requests"],
                "c1_median_ms_per_token": measured_c1_ms,
                "c32_completed": p12["offered_c32"]["completed_requests"],
                "kernels_named": p12["kernels_named"],
                "non_weight_non_kv_steady_overhead_mib": strict12_non_weight_non_kv_steady_mib,
                "startup_load_spike_above_steady_mib": strict12_load_spike_mib,
            },
            "strict_8gib_cudagraph": {
                "loaded_used_mib": p8["loaded_used_mib"],
                "load_peak_used_mib": p8["load_peak_used_mib"],
                "serving_peak_c32_mib": p8["offered_c32"]["peak_used_mib"],
                "within_8192_mib": p8["within_target_budget_mib"],
                "headroom_mib": p8["headroom_mib"],
                "kv_cache_tokens": p8["kv_cache_tokens"],
                "empirical_kv_bytes_per_token_at_4k": round(emp_bytes_per_tok_4k, 1),
                "max_concurrency_4k": p8["max_concurrency"]["requests"],
                "startup_load_spike_above_steady_mib": strict8_load_spike_mib,
                "root_cause_of_8gib_load_spike": (
                    "strict_8gib_cudagraph.log:34 ran multimodal video encoder warmup "
                    "('profiled with 1 video items of the maximum feature size', 25.2 s) because "
                    "--limit-mm-per-prompt '{\"image\":0,\"video\":0,\"audio\":0}' was not passed. "
                    "Steady serving peak (8,165 MiB) stayed below 8,192 MiB."
                ),
            },
        },
        "sm120_kernel_compatibility": {
            "proxy_and_target_isa_match": True,
            "flashinfer_cache_arch_observed_in_log": "120f (Blackwell sm_120)",
            "verified_kernels_on_sm120": [
                "HummingLinearKernel (asymmetric W3-affine g=64)",
                "MarlinLinearKernel (symmetric W4 g=64)",
                "CompressedTensorsEmbeddingWNA16Int (INT4 per-layer embeddings)",
                "AttentionBackendEnum.TRITON_ATTN (heterogeneous 256/512 head_dim)",
                "FlashInfer 0.7.0.post1 top-p/top-k sampler",
            ],
            "remaining_host_risks_requiring_physical_test": [
                "Host NVIDIA Linux driver >= 580 (recommended >= 595) native CUDA 13.0.2 compatibility with halo:vllm-0.32.0-1.3.0 (VLLM_ENABLE_CUDA_COMPATIBILITY=0)",
                "Hard physical 12,227 MiB (RTX 5070) / 8,151 MiB (RTX 5060) OOM boundary during torch.compile + CUDA graph warmup (soft cap on 96 GB hides transient spikes)",
                "Smaller L2 cache (48 MB vs 96 MB) and 2.67x lower GDDR7 bandwidth affecting actual tok/s and latency",
                "Host system RAM (>= 28 GB required, 32 GB recommended vs 228 GB proxy) and >= 60 GB disk during safetensors loading and torch.compile AOT caching",
            ],
        },
        "bandwidth_decode_projection_c1": {
            "unverified_projection": True,
            "requires_physical_hardware_execution": True,
            "proxy_bandwidth_gbs": RTX_PRO_6000_SPECS["memory_bandwidth_gbs"],
            "rtx5070_bandwidth_gbs": RTX_5070_SPECS["memory_bandwidth_gbs"],
            "bandwidth_ratio": round(bw_ratio, 3),
            "measured_proxy_c1_ms_per_token": measured_c1_ms,
            "measured_proxy_c1_tok_per_sec": round(1000.0 / measured_c1_ms, 1),
            "projected_rtx5070_c1_ms_per_token_range": [proj_c1_ms_low, proj_c1_ms_mid, proj_c1_ms_high],
            "projected_rtx5070_c1_tok_per_sec_range": [
                round(1000.0 / proj_c1_ms_high, 1),
                round(1000.0 / proj_c1_ms_mid, 1),
                round(1000.0 / proj_c1_ms_low, 1),
            ],
            "disclaimer": "Analytical bandwidth-scaling projection only; NOT a measured physical RTX 5070 speed.",
        },
        "physical_vram_scenarios": scenarios,
        "recommended_rtx5070_vllm_flags": {
            "kv_cache_memory_bytes": 3_221_225_472,  # 3.0 GiB headless (or 2.5 GiB conservative)
            "max_model_len": 16_384,
            "max_num_batched_tokens": 1024,
            "max_num_seqs": 8,
            "cudagraph_capture_sizes": [1, 2, 4, 8],
            "limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0},
            "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            "fallback_if_tight": "Drop kv_cache_memory_bytes to 2.5 GiB (2,684,354,560) or enable enforce_eager=True",
        },
    }


def render_markdown(payload: Mapping[str, Any]) -> str:
    """Render standalone engineering feasibility bridge report."""
    kv = payload["gemma4_e4b_kv_architecture"]
    emp = payload["empirical_allocator_proxy_measurements"]
    s12 = emp["strict_12gib_cudagraph"]
    s8 = emp["strict_8gib_cudagraph"]
    bw = payload["bandwidth_decode_projection_c1"]
    sm = payload["sm120_kernel_compatibility"]

    lines = [
        "# EdgeThink — Physical RTX 5070 (12 GB) Feasibility & Allocator-Proxy Bridge",
        "",
        f"> **Generated:** `{payload['generated_utc']}` (CPU-only, `$0.00` spent; schema `{payload['schema']}`).  ",
        f"> **Mandatory Hardware Disclosure (`physical_hardware_verified: {str(payload['physical_hardware_verified']).lower()}`):** {payload['hardware_disclosure']}  ",
        "> **Worktree Coordination Note:** This analytical bridge complements (and intentionally does NOT duplicate or overwrite) `scripts/edgethink/consumer_gpu_smoke.py` and `docs/CONSUMER_GPU_DEPLOYMENT_RUNBOOK.md` owned by the concurrent `work-cpu-lockin` branch.",
        "",
        "---",
        "",
        "## 1. Empirical Baseline: 96 GB RTX PRO 6000 (`sm_120`) Allocator-Proxy Results",
        "",
        "Grounded directly in `logs/23f/p03_constrained_memory_comparison.json` and `artifacts/memory_demo_23f/strict_peak_run1/report.json` (`vllm-0.32.0-1.3.0`):",
        "",
        "| Model & Profile | Disk / Loaded Weights | KV Budget & Capacity | Steady `nvidia-smi` | Load Peak `nvidia-smi` | Serving Peak (`c=32`) | Target Cap Status | Decode Speed (`c=1`) |",
        "|---|---:|---|---:|---:|---:|---|---:|",
        f"| **`H3-QAT-4` `strict_12gib_cudagraph`** | `5.51` / `5.62 GiB` | `4.00 GiB` (`{s12['kv_cache_tokens']:,}` tok, `{s12['max_concurrency_16k']:.2f}x` @ 16k) | `{s12['loaded_used_mib']:,} MiB` | **`{s12['load_peak_used_mib']:,} MiB`** | `{s12['serving_peak_c32_mib']:,} MiB` | **PASS** (`+{s12['headroom_mib']} MiB` under `12,288 MiB`) | `{s12['c1_median_ms_per_token']:.3f} ms/tok` |",
        f"| **`H3-QAT-4` `strict_8gib_cudagraph`** | `5.51` / `5.62 GiB` | `0.50 GiB` (`{s8['kv_cache_tokens']:,}` tok, `{s8['max_concurrency_4k']:.2f}x` @ 4k) | `{s8['loaded_used_mib']:,} MiB` | `{s8['load_peak_used_mib']:,} MiB` | `{s8['serving_peak_c32_mib']:,} MiB` | Load spike `+555 MiB` (steady `<= 8,192 MiB`) | `4.539 ms/tok` |",
        f"| **`H3-QAT-4` P0.3 `12 GiB` (`gpu_util`)** | `5.51` / `5.73 GiB` | `5.08 GiB` (`142,621` tok) | `12,369 MiB` | `12,777 MiB` | `12,477 MiB` | Overshot `+489 MiB` (`gpu_util` rounding) | `4.506 ms/tok` |",
        "| **`Google Official W4 QAT` P0.3 `12 GiB`** | `10.72` / `11.08 GiB` | `0` (failed) | `0` | `13,641 MiB` | — | **`OOM_STARTUP`** (`No available memory for cache blocks`) | — |",
        "| **`Stock BF16` (Option C / `#22F`)** | `14.89` / `15.20 GiB` | `0` (impossible) | — | `> 15,565 MiB` | — | **Structurally impossible on 12 GB** (`-3.5 GiB` weight deficit alone) | — |",
        "",
        f"**Key Forensic Finding on Startup Peak Spikes:** {s8['root_cause_of_8gib_load_spike']} Passing `--limit-mm-per-prompt '{{\"image\":0,\"video\":0,\"audio\":0}}'` eliminates this unnecessary `~630 MiB` startup spike for text-only reasoning deployments.",
        "",
        "---",
        "",
        "## 2. Exact Gemma-4 E4B Hybrid KV-Cache Architecture (`config.json` vs. Live vLLM)",
        "",
        f"- **Layer structure:** `{kv['num_hidden_layers']}` total layers (`{kv['total_sliding_attention_layers']}` sliding-window `W={kv['sliding_window']}` + `{kv['total_full_attention_layers']}` full-attention), with **`num_kv_shared_layers = {kv['num_kv_shared_layers']}`** so only **`{kv['kv_owning_layers']}` layers** store unique KV caches (`{kv['kv_owning_full_layers']}` full-attention layers at `head_dim={kv['full_head_dim']}` + `{kv['kv_owning_sliding_layers']}` sliding-attention layers at `head_dim={kv['sliding_head_dim']}`, `num_kv_heads={kv['num_kv_heads']}`, BF16).",
        f"- **Per-token KV cost:** `{kv['full_owning_bytes_per_token']:,} B/tok` across full-attention KV layers (`{kv['full_16k_kv_mib_per_request']:.1f} MiB` per 16k request) + `{kv['sliding_owning_bytes_per_token']:,} B/tok` across sliding layers capped at `W={kv['sliding_window']}` (`{kv['sliding_window_cap_mib_per_request']:.1f} MiB` per request), vs `{kv['dense_42_layer_full_16k_mib_reference']:.1f} MiB` for a hypothetical dense 42-layer model (~`9×` smaller KV footprint at 16k!).",
        f"- **Cross-check against live vLLM `0.32.0` (`strict_peak_run1`):** Empirical hybrid page allocation is **`{s12['empirical_kv_bytes_per_token_at_16k']:,.1f} B/tok`** at `max_model_len=16384` (`{s12['kv_cache_tokens']:,}` tokens in `4.0 GiB`, `11.47x` concurrency) and **`{s8['empirical_kv_bytes_per_token_at_4k']:,.1f} B/tok`** at `max_model_len=4096` (`{s8['kv_cache_tokens']:,}` tokens in `0.5 GiB`, `3.10x` concurrency).",
        "",
        "---",
        "",
        "## 3. UNVERIFIED Analytical Physical VRAM Projections (RTX 5070 `12,227 MiB` & RTX 5060 `8,151 MiB`)",
        "",
        "> **STRICTLY UNVERIFIED UNTIL PHYSICAL HARDWARE EXECUTION (`physical_hardware_verified: false`):** Every memory peak, margin, KV capacity, and verdict below is an analytical engineering projection from 96 GB RTX PRO 6000 logs — NOT a physical consumer-GPU measurement.",
        "",
        "| Scenario (UNVERIFIED Projection) | Physical / Usable MiB | Weights + Ctx + Graph + Slack | KV Cache MiB | Warmup / MM Spike | Projected Peak MiB *(unverified)* | Margin MiB *(unverified)* | Est. KV Tokens *(unverified)* | Analytical Verdict *(unverified)* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for sc in payload["physical_vram_scenarios"]:
        base_ov = sc["weights_mib"] + sc["cuda_context_mib"] + sc["cudagraph_mib"] + sc["allocator_slack_mib"]
        spike = sc["activation_warmup_mib"] + sc["mm_warmup_spike_mib"]
        lines.append(
            f"| `{sc['scenario']}` | `{sc['physical_vram_mib']:,}` / `{sc['usable_vram_mib']:,}` | "
            f"`{base_ov:,.0f}` | `{sc['kv_cache_mib']:,.0f}` | `{spike:,.0f}` | "
            f"**`{sc['projected_load_peak_mib']:,.0f}`** | **`{sc['projected_margin_mib']:+,.0f}`** | "
            f"`{sc['estimated_kv_tokens']:,}` (`{sc['estimated_max_concurrency']:.2f}x` @ `{sc['max_model_len']}`) | "
            f"`{sc['verdict']}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. `sm_120` Kernel Readiness, Bandwidth Projection & Mandatory Physical Checks",
        "",
        f"- **Blackwell `sm_120` ISA Parity (`proxy_and_target_isa_match: {str(sm['proxy_and_target_isa_match']).lower()}`):** Live logs (`strict_12gib_cudagraph.log:51`) confirm RTX PRO 6000 already runs FlashInfer `120f` (`sm_120`) alongside all 5 required kernels: " + "; ".join(f"`{k}`" for k in sm["verified_kernels_on_sm120"]) + ".",
        f"- **UNVERIFIED Memory-Bandwidth `c=1` Decode Projection (`physical_hardware_verified: false`):** RTX 5070's `{bw['rtx5070_bandwidth_gbs']:.0f} GB/s` GDDR7 is `{bw['bandwidth_ratio']:.2f}×` slower than RTX PRO 6000's `{bw['proxy_bandwidth_gbs']:.0f} GB/s`. Scaling the measured `{bw['measured_proxy_c1_ms_per_token']:.3f} ms/tok` (`{bw['measured_proxy_c1_tok_per_sec']:.1f} tok/s`) yields an **unverified analytical projection** of **`{bw['projected_rtx5070_c1_ms_per_token_range'][0]:.2f}–{bw['projected_rtx5070_c1_ms_per_token_range'][2]:.2f} ms/tok`** (midpoint `{bw['projected_rtx5070_c1_ms_per_token_range'][1]:.2f} ms/tok`, **`~{bw['projected_rtx5070_c1_tok_per_sec_range'][0]:.0f}–{bw['projected_rtx5070_c1_tok_per_sec_range'][2]:.0f} tok/s`**) on physical RTX 5070 — MUST NOT be reported as measured throughput until run on real silicon.",
        "- **Recommended Physical RTX 5070 Headless Launch Profile (for Priority 4 validation once authorized — apply text-only flags symmetrically across all 3 arms in `consumer_gpu_smoke.py`):**",
        f"  - `kv_cache_memory_bytes = 3_221_225_472` (`3.0 GiB`, `{payload['physical_vram_scenarios'][1]['projected_margin_mib']:+,.0f} MiB` unverified projected safety margin, `~{payload['physical_vram_scenarios'][1]['estimated_kv_tokens']:,}` KV tokens, `{payload['physical_vram_scenarios'][1]['estimated_max_concurrency']:.2f}×` @ 16k; drop to `2.5 GiB` = `2_684_354_560` for maximum headroom)",
        "  - `limit_mm_per_prompt={\"image\": 0, \"video\": 0, \"audio\": 0}` (eliminates the observed `~630 MiB` / `25 s` multimodal video warmup spike on text-only tasks)",
        "  - `max_model_len=16384` (or matched `2048`/`4096`/`8192` smoke ladder), `max_num_batched_tokens=1024`, `max_num_seqs=8`, `cudagraph_capture_sizes=[1, 2, 4, 8]` (or `[1]`/`[1, 2, 4]`), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`",
        "- **Why Physical Silicon Verification Remains Required:**",
    ])
    for risk in sm["remaining_host_risks_requiring_physical_test"]:
        lines.append(f"  - {risk}")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build CPU-only physical RTX 5070 feasibility & allocator bridge.")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument(
        "--artifacts-root",
        type=Path,
        default=REPO_ROOT / "artifacts",
        help="Path to artifacts/ holding precision_audit/ and memory_demo_23f/ (e.g. ../halo-private/artifacts).",
    )
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "logs" / "rtx5070_feasibility_audit.json")
    ap.add_argument(
        "--out-md", type=Path, default=REPO_ROOT / "docs" / "RTX_5070_FEASIBILITY_AND_ALLOCATOR_BRIDGE.md"
    )
    args = ap.parse_args(argv)

    payload = build_feasibility_payload(
        repo_root=args.repo_root.resolve(),
        artifacts_root=args.artifacts_root.resolve(),
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md = render_markdown(payload)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "out_json": str(args.out_json),
                "out_json_bytes": args.out_json.stat().st_size,
                "out_json_sha256": hashlib.sha256(args.out_json.read_bytes()).hexdigest(),
                "out_md": str(args.out_md),
                "out_md_bytes": args.out_md.stat().st_size,
                "scenarios": len(payload["physical_vram_scenarios"]),
                "physical_hardware_verified": payload["physical_hardware_verified"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
