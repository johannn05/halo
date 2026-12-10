"""The allocation-constrained serving demo: budgets, log facts, the packed-file gate and the cost bound."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "edgethink"))

import hf_jobs_bundle as bundles  # noqa: E402
import memory_demo_23f as demo  # noqa: E402

CARD = 97_887 * 1024**2  # an RTX PRO 6000 as nvidia-smi reports it, in bytes

VLLM_LOG = """\
INFO [gpu_model_runner.py] Model loading took 5.97 GiB and 41.2 seconds
INFO [gpu_worker.py] Available KV cache memory: 3.41 GiB
INFO [kv_cache_utils.py] GPU KV cache size: 63,808 tokens
INFO [kv_cache_utils.py] Maximum concurrency for 16,384 tokens per request: 7.12x
INFO Using HummingLinearKernel for CompressedTensorsWNA16
"""


def test_utilization_is_the_budget_share_of_the_card():
    assert demo.utilization(12.0, CARD) == pytest.approx(12 * 1024 / 97_887)
    assert demo.utilization(8.0, CARD) < demo.utilization(12.0, CARD)


@pytest.mark.parametrize("budget", [0.0, -1.0, 200.0])
def test_utilization_refuses_a_budget_the_card_cannot_give(budget):
    with pytest.raises(ValueError):
        demo.utilization(budget, CARD)


def test_serving_facts_reads_weights_kv_and_admitted_concurrency():
    facts = demo.serving_facts(VLLM_LOG)
    assert facts["model_loading_gib"] == 5.97
    assert facts["available_kv_gib"] == 3.41
    assert facts["kv_cache_tokens"] == 63_808
    assert facts["max_concurrency"] == {"tokens_per_request": 16_384, "requests": 7.12}


def test_serving_facts_without_a_concurrency_line_says_none():
    assert demo.serving_facts("nothing here")["max_concurrency"] is None


def test_budgets_run_the_larger_first_and_fit_the_card():
    assert [b for b, _ in demo.BUDGETS] == sorted((b for b, _ in demo.BUDGETS), reverse=True)
    for budget, context in demo.BUDGETS:
        assert 0 < demo.utilization(budget, CARD) < 1 and context >= 4096


def test_job_worst_case_is_inside_the_cap():
    bundle = demo.job_bundle("h3qat4_run1")
    assert bundles.worst_case_dollars(bundle) <= demo.CAP_DOLLARS
    assert bundle.cap_dollars == demo.CAP_DOLLARS == 0.60
    bundles.require_within_cap(bundle, 0.0)
    with pytest.raises(ValueError):
        bundles.require_within_cap(bundle, demo.CAP_DOLLARS - bundles.worst_case_dollars(bundle) + 0.01)


def test_job_reads_the_post_wave_d_master_and_publishes_in_its_own_namespace():
    bundle = demo.job_bundle("h3qat4_run1")
    assert "/outputs/h3_qat_23/train" in bundle.shell
    assert bundle.remote == "memory_demo_23f/h3qat4_run1"
    assert f"--budget-seconds {demo.TIMEOUT_MINUTES * 60 - 60}" in bundle.shell


def test_job_refuses_an_unsafe_run_tag():
    with pytest.raises(ValueError):
        demo.job_bundle("../h3_qat_23")


def test_pack_gate_pins_the_served_file_and_decoder():
    assert demo.EXPECTED_MODEL_SHA256.startswith("83f8829e") and demo.EXPECTED_MODEL_SHA256.endswith("d0a3")
    assert demo.EXPECTED_DECODER_SHA256.startswith("441ddfb2") and demo.EXPECTED_DECODER_SHA256.endswith("7dfe")


def test_hub_comparator_bundle_stays_within_cap_and_pins_revision():
    bundle = demo.job_bundle(
        "google_w4_qat_run1",
        hub_model="google/gemma-4-E4B-it-qat-w4a16-ct",
        hub_revision="6cd26aaa2357fb2bad8c51699a7558a4d1a965bb",
    )
    assert bundles.worst_case_dollars(bundle) <= demo.CAP_DOLLARS
    assert "--hub-model google/gemma-4-E4B-it-qat-w4a16-ct" in bundle.shell
    assert "--hub-revision 6cd26aaa2357fb2bad8c51699a7558a4d1a965bb" in bundle.shell
    assert bundle.remote == "memory_demo_23f/google_w4_qat_run1"


def test_strict_peak_profile_bundle_respects_46c_cap_and_log_facts():
    b = demo.job_bundle("strict_peak_run1", strict_peak_profile=True)
    assert b.timeout_minutes == 10
    assert b.cap_dollars == 0.46
    assert bundles.worst_case_dollars(b) <= 0.46
    assert "--strict-peak-profile" in b.shell
    assert f"--hub-model {demo.H3_QAT_4_HUB_REPO}" in b.shell
    assert b.env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert len(demo.STRICT_PEAK_PROFILES) == 3
    extra_log = (
        VLLM_LOG
        + "INFO [gpu_worker.py:1034] Actual usage is 6.21 GiB for consumed memory (weights + non-torch), "
        "0.64 GiB for peak activation, and 0.07 GiB for CUDAGraph memory.\n"
    )
    facts = demo.serving_facts(extra_log)
    assert facts["vllm_consumed_gib"] == 6.21
    assert facts["vllm_peak_activation_gib"] == 0.64
    assert facts["vllm_cudagraph_gib"] == 0.07
