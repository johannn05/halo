"""EdgeThink Constrained-Memory Serving comparison harness and telemetry scorer.

Strictly separates every memory, capacity, concurrency, and failure quantity across matched
serving workloads (identical prompts, generation budgets, concurrency sweep, admission policy):
1. ``serialized_checkpoint_bytes`` (disk ``model.safetensors``)
2. ``vllm_model_loading_gib`` (vLLM log ``Model loading took X GiB``)
3. ``vllm_available_kv_cache_gib`` & ``vllm_kv_cache_tokens``
4. ``nvidia_smi_loaded_used_mib`` (idle loaded VRAM after startup)
5. ``nvidia_smi_load_peak_used_mib`` (transient peak VRAM during model load)
6. ``nvidia_smi_serving_peak_used_mib`` (peak VRAM sampled during active serving)
7. ``offered_concurrency`` vs ``admitted_concurrency``, ``completed_requests``, ``failed_requests``,
   ``rejected_requests``, and explicit ``outcome_status`` (``COMPLETED``, ``OOM_STARTUP``,
   ``OOM_RUNTIME``, ``LOAD_FAILED``, ``BUDGET_EXCEEDED_ACTUAL_PEAK``)
8. ``theoretical_max_concurrency_at_len`` (``kv_cache_tokens / max_model_len``)

Epistemic / Hardware Guard:
- Never claims physical 8 GB or 12 GB consumer GPU fit from an allocation-constrained proxy run
  on a larger datacenter card (e.g., 96 GB RTX PRO 6000) or when actual sampled peak VRAM
  exceeds the stated target budget in MiB.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Mapping, Optional, Sequence

MODEL_LOAD_RE = re.compile(r"Model loading took\s+([0-9.]+)\s+GiB")
KV_CACHE_GIB_RE = re.compile(r"(?:Available KV cache memory|Current kv cache memory in use is)\s*:?\s*([0-9.]+)\s+GiB", re.IGNORECASE)
KV_TOKENS_RE = re.compile(r"GPU KV cache size:\s*([0-9,]+)\s+tokens")
OOM_PATTERNS = (
    re.compile(r"CUDA out of memory", re.IGNORECASE),
    re.compile(r"OutOfMemoryError", re.IGNORECASE),
    re.compile(r"No available memory for the cache blocks", re.IGNORECASE),
    re.compile(r"Free memory on device .* is less than desired GPU memory utilization", re.IGNORECASE),
)

VERIFIED_COMPARATORS: dict[str, dict[str, Any]] = {
    "h3_qat_4": {"label": "H3-QAT-4", "serialized_bytes": 5_914_469_108},
    "w4_4": {"label": "W4-4", "serialized_bytes": 6_095_091_300},
    "google_w4_qat": {"label": "Google W4 QAT", "serialized_bytes": 11_513_861_828},
    "stock_bf16": {"label": "Stock BF16", "serialized_bytes": 15_882_477_500},
    "arm_b_hybrid_int4": {"label": "Arm B Hybrid INT4", "serialized_bytes": 5_709_721_828},
    "g1_curated_v3_conditional": {"label": "Conditional G1 v3", "serialized_bytes": 5_914_469_108},
}


@dataclasses.dataclass(frozen=True)
class ServingRunTelemetry:
    model_id: str
    serialized_checkpoint_bytes: int
    hardware_mode: str  # "allocation_constrained_proxy" or "physical_target_gpu"
    card_total_gib: float
    target_budget_gib: float
    max_model_len: int
    max_num_seqs: int
    max_num_batched_tokens: int
    offered_concurrency: int
    completed_requests: int
    failed_requests: int
    rejected_requests: int
    vllm_model_loading_gib: Optional[float]
    vllm_available_kv_cache_gib: Optional[float]
    vllm_kv_cache_tokens: Optional[int]
    nvidia_smi_loaded_used_mib: Optional[int]
    nvidia_smi_load_peak_used_mib: Optional[int]
    nvidia_smi_serving_peak_used_mib: Optional[int]
    tokens_per_second: Optional[float]
    c1_median_ms_per_token: Optional[float]
    oom_detected_in_log: bool = False
    startup_succeeded: bool = True


def parse_vllm_memory_log(log_text: str) -> dict[str, Any]:
    """Parse load-reported model GiB, KV cache GiB/tokens, and OOM errors from a vLLM log."""
    m_load = MODEL_LOAD_RE.search(log_text)
    m_kv_gib = KV_CACHE_GIB_RE.search(log_text)
    m_kv_tok = KV_TOKENS_RE.search(log_text)
    oom_hits = [pat.pattern for pat in OOM_PATTERNS if pat.search(log_text)]
    return {
        "vllm_model_loading_gib": float(m_load.group(1)) if m_load else None,
        "vllm_available_kv_cache_gib": float(m_kv_gib.group(1)) if m_kv_gib else None,
        "vllm_kv_cache_tokens": int(m_kv_tok.group(1).replace(",", "")) if m_kv_tok else None,
        "oom_detected": len(oom_hits) > 0,
        "oom_patterns_matched": oom_hits,
    }


def evaluate_budget_compliance(run: ServingRunTelemetry) -> dict[str, Any]:
    """Classify serving outcome and enforce strict physical-VRAM & peak-memory honesty rules."""
    if run.hardware_mode not in ("allocation_constrained_proxy", "physical_target_gpu"):
        raise ValueError(f"invalid hardware_mode: {run.hardware_mode!r}")

    target_mib = run.target_budget_gib * 1024.0
    peaks = [
        v for v in (run.nvidia_smi_loaded_used_mib, run.nvidia_smi_load_peak_used_mib, run.nvidia_smi_serving_peak_used_mib)
        if v is not None
    ]
    actual_peak_mib = max(peaks) if peaks else None
    actual_peak_gib = round(actual_peak_mib / 1024.0, 4) if actual_peak_mib is not None else None
    within_target_mib = (actual_peak_mib <= target_mib) if actual_peak_mib is not None else False

    if not run.startup_succeeded:
        status = "OOM_STARTUP" if run.oom_detected_in_log else "LOAD_FAILED"
    elif run.oom_detected_in_log or run.failed_requests > 0:
        status = "OOM_RUNTIME" if run.oom_detected_in_log else "REQUEST_FAILURES"
    elif actual_peak_mib is not None and actual_peak_mib > target_mib:
        status = "BUDGET_EXCEEDED_ACTUAL_PEAK"
    else:
        status = "COMPLETED_WITHIN_BUDGET"

    theoretical_max_conc = (
        round(run.vllm_kv_cache_tokens / run.max_model_len, 2)
        if (run.vllm_kv_cache_tokens is not None and run.max_model_len > 0)
        else None
    )
    admitted_concurrency = min(run.offered_concurrency, run.max_num_seqs)

    # Strict hardware honesty rule: physical GPU fit requires BOTH actual physical target GPU AND peak <= budget
    claims_physical_gpu_fit = (
        run.hardware_mode == "physical_target_gpu"
        and status == "COMPLETED_WITHIN_BUDGET"
        and within_target_mib
    )

    return {
        "model_id": run.model_id,
        "outcome_status": status,
        "hardware_mode": run.hardware_mode,
        "claims_physical_gpu_fit": claims_physical_gpu_fit,
        "serialized_checkpoint_bytes": run.serialized_checkpoint_bytes,
        "serialized_checkpoint_gib": round(run.serialized_checkpoint_bytes / (1024.0 ** 3), 4),
        "target_budget_gib": run.target_budget_gib,
        "target_budget_mib": round(target_mib, 1),
        "vllm_model_loading_gib": run.vllm_model_loading_gib,
        "vllm_available_kv_cache_gib": run.vllm_available_kv_cache_gib,
        "vllm_kv_cache_tokens": run.vllm_kv_cache_tokens,
        "nvidia_smi_loaded_used_mib": run.nvidia_smi_loaded_used_mib,
        "nvidia_smi_load_peak_used_mib": run.nvidia_smi_load_peak_used_mib,
        "nvidia_smi_serving_peak_used_mib": run.nvidia_smi_serving_peak_used_mib,
        "actual_peak_used_mib": actual_peak_mib,
        "actual_peak_used_gib": actual_peak_gib,
        "within_target_budget_mib": within_target_mib,
        "offered_concurrency": run.offered_concurrency,
        "admitted_concurrency": admitted_concurrency,
        "theoretical_max_concurrency_at_len": theoretical_max_conc,
        "completed_requests": run.completed_requests,
        "failed_requests": run.failed_requests,
        "rejected_requests": run.rejected_requests,
        "tokens_per_second": run.tokens_per_second,
        "c1_median_ms_per_token": run.c1_median_ms_per_token,
    }


def compare_constrained_serving_arms(runs: Sequence[ServingRunTelemetry]) -> dict[str, Any]:
    """Compare multiple models evaluated under identical target budget, context length, and concurrency."""
    if not runs:
        raise ValueError("runs must be non-empty")
    budgets = {r.target_budget_gib for r in runs}
    lens = {r.max_model_len for r in runs}
    concs = {r.offered_concurrency for r in runs}
    if len(budgets) != 1 or len(lens) != 1 or len(concs) != 1:
        raise ValueError(
            "matched comparison requires identical target_budget_gib, max_model_len, and offered_concurrency "
            f"across all arms (got budgets={budgets}, lens={lens}, concs={concs})"
        )

    rows = [evaluate_budget_compliance(r) for r in runs]
    return {
        "target_budget_gib": next(iter(budgets)),
        "max_model_len": next(iter(lens)),
        "offered_concurrency": next(iter(concs)),
        "any_physical_target_gpu_verified": any(r["claims_physical_gpu_fit"] for r in rows),
        "arms": rows,
        "summary": {
            "completed_within_budget": [r["model_id"] for r in rows if r["outcome_status"] == "COMPLETED_WITHIN_BUDGET"],
            "completed_but_exceeded_actual_peak": [
                r["model_id"] for r in rows if r["outcome_status"] == "BUDGET_EXCEEDED_ACTUAL_PEAK"
            ],
            "failed_or_oom": [
                r["model_id"] for r in rows if r["outcome_status"] in ("OOM_STARTUP", "OOM_RUNTIME", "LOAD_FAILED", "REQUEST_FAILURES")
            ],
        },
    }


def from_memory_demo_report(
    model_id: str,
    serialized_bytes: int,
    probe_dict: Mapping[str, Any],
    *,
    hardware_mode: str = "allocation_constrained_proxy",
) -> ServingRunTelemetry:
    """Convert an existing ``memory_demo_23f`` probe dict into a strict ``ServingRunTelemetry`` record."""
    c32 = probe_dict.get("offered_c32") or {}
    c1 = probe_dict.get("c1_ms_per_token") or {}
    err_lines = probe_dict.get("error_lines") or []
    return ServingRunTelemetry(
        model_id=model_id,
        serialized_checkpoint_bytes=serialized_bytes,
        hardware_mode=hardware_mode,
        card_total_gib=float(probe_dict["card_total_gib"]),
        target_budget_gib=float(probe_dict["budget_gib"]),
        max_model_len=int(probe_dict["max_model_len"]),
        max_num_seqs=int(probe_dict["max_num_seqs"]),
        max_num_batched_tokens=int(probe_dict["max_num_batched_tokens"]),
        offered_concurrency=int(c32.get("requests", probe_dict["max_num_seqs"])),
        completed_requests=int(c32.get("requests", 0)) if probe_dict.get("finite_text") else 0,
        failed_requests=0 if probe_dict.get("finite_text") else int(c32.get("requests", 0)),
        rejected_requests=0,
        vllm_model_loading_gib=probe_dict.get("model_loading_gib", probe_dict.get("weights_gib")),
        vllm_available_kv_cache_gib=probe_dict.get("available_kv_gib", probe_dict.get("kv_cache_gib")),
        vllm_kv_cache_tokens=probe_dict.get("kv_cache_tokens"),
        nvidia_smi_loaded_used_mib=probe_dict.get("loaded_used_mib"),
        nvidia_smi_load_peak_used_mib=probe_dict.get("load_peak_used_mib"),
        nvidia_smi_serving_peak_used_mib=c32.get("peak_used_mib"),
        tokens_per_second=c32.get("tokens_per_second"),
        c1_median_ms_per_token=c1.get("median"),
        oom_detected_in_log=any("out of memory" in str(line).lower() for line in err_lines),
        startup_succeeded=probe_dict.get("returncode", 0) == 0,
    )
