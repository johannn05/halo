"""CPU unit tests for scripts/edgethink/constrained_memory_eval.py."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import constrained_memory_eval as cm  # noqa: E402


def test_parse_vllm_memory_log_extracts_load_kv_and_oom():
    ok_log = (
        "INFO [model_runner.py] Model loading took 5.73 GiB and 12.4 seconds\n"
        "INFO [gpu_worker.py] Current kv cache memory in use is 5.08 GiB.\n"
        "INFO [kv_cache_utils.py] GPU KV cache size: 142,621 tokens\n"
    )
    parsed = cm.parse_vllm_memory_log(ok_log)
    assert parsed["vllm_model_loading_gib"] == 5.73
    assert parsed["vllm_available_kv_cache_gib"] == 5.08
    assert parsed["vllm_kv_cache_tokens"] == 142621
    assert parsed["oom_detected"] is False

    oom_log = "ValueError: No available memory for the cache blocks. Try increasing gpu_memory_utilization."
    assert cm.parse_vllm_memory_log(oom_log)["oom_detected"] is True


def test_physical_gpu_honesty_guard_and_actual_peak_detection():
    # Proxy run on 96 GB card where 8 GiB target actually peaked at 8,703 MiB (8.50 GiB)
    h3_8g = cm.ServingRunTelemetry(
        model_id="h3_qat_4",
        serialized_checkpoint_bytes=5_914_469_108,
        hardware_mode="allocation_constrained_proxy",
        card_total_gib=95.59,
        target_budget_gib=8.0,
        max_model_len=4096,
        max_num_seqs=32,
        max_num_batched_tokens=4096,
        offered_concurrency=32,
        completed_requests=32,
        failed_requests=0,
        rejected_requests=0,
        vllm_model_loading_gib=5.73,
        vllm_available_kv_cache_gib=1.20,
        vllm_kv_cache_tokens=33000,
        nvidia_smi_loaded_used_mib=8295,
        nvidia_smi_load_peak_used_mib=8703,
        nvidia_smi_serving_peak_used_mib=8581,
        tokens_per_second=4075.2,
        c1_median_ms_per_token=4.372,
    )
    res_h3 = cm.evaluate_budget_compliance(h3_8g)
    assert res_h3["outcome_status"] == "BUDGET_EXCEEDED_ACTUAL_PEAK"
    assert res_h3["within_target_budget_mib"] is False
    assert res_h3["claims_physical_gpu_fit"] is False
    assert res_h3["actual_peak_used_mib"] == 8703

    # Google W4 QAT (11.32 GiB loaded) fails startup OOM at 8 GiB target
    gq_8g = cm.ServingRunTelemetry(
        model_id="google_w4_qat",
        serialized_checkpoint_bytes=11_513_861_828,
        hardware_mode="allocation_constrained_proxy",
        card_total_gib=95.59,
        target_budget_gib=8.0,
        max_model_len=4096,
        max_num_seqs=32,
        max_num_batched_tokens=4096,
        offered_concurrency=32,
        completed_requests=0,
        failed_requests=32,
        rejected_requests=32,
        vllm_model_loading_gib=None,
        vllm_available_kv_cache_gib=None,
        vllm_kv_cache_tokens=None,
        nvidia_smi_loaded_used_mib=None,
        nvidia_smi_load_peak_used_mib=None,
        nvidia_smi_serving_peak_used_mib=None,
        tokens_per_second=None,
        c1_median_ms_per_token=None,
        oom_detected_in_log=True,
        startup_succeeded=False,
    )
    comp = cm.compare_constrained_serving_arms([h3_8g, gq_8g])
    assert comp["any_physical_target_gpu_verified"] is False
    assert comp["summary"]["completed_but_exceeded_actual_peak"] == ["h3_qat_4"]
    assert comp["summary"]["failed_or_oom"] == ["google_w4_qat"]

    # True physical GPU fit succeeds ONLY when hardware_mode == physical_target_gpu AND peak <= target
    phys_16g = dataclasses.replace(h3_8g, hardware_mode="physical_target_gpu", card_total_gib=16.0, target_budget_gib=16.0)
    res_phys = cm.evaluate_budget_compliance(phys_16g)
    assert res_phys["outcome_status"] == "COMPLETED_WITHIN_BUDGET"
    assert res_phys["claims_physical_gpu_fit"] is True


@pytest.mark.skipif(
    not (REPO_ROOT / "artifacts" / "memory_demo_23f" / "h3qat4_run1" / "report.json").is_file(),
    reason="local memory_demo_23f artifact not present",
)
def test_real_memory_demo_artifact_never_claims_physical_8gb_fit():
    report = json.loads(
        (REPO_ROOT / "artifacts" / "memory_demo_23f" / "h3qat4_run1" / "report.json").read_text(encoding="utf-8")
    )
    tel_8 = cm.from_memory_demo_report("h3_qat_4", 5_914_469_108, report["probes"]["budget_8gib"])
    eval_8 = cm.evaluate_budget_compliance(tel_8)
    assert eval_8["actual_peak_used_mib"] == 8703
    assert eval_8["within_target_budget_mib"] is False
    assert eval_8["claims_physical_gpu_fit"] is False

    tel_12 = cm.from_memory_demo_report("h3_qat_4", 5_914_469_108, report["probes"]["budget_12gib"])
    eval_12 = cm.evaluate_budget_compliance(tel_12)
    assert eval_12["actual_peak_used_mib"] == 12777
    assert eval_12["vllm_model_loading_gib"] == 5.73
    assert eval_12["vllm_kv_cache_tokens"] == 142621
    assert eval_12["claims_physical_gpu_fit"] is False
