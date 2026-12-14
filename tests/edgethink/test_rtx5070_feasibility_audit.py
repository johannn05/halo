"""Regression tests for the CPU-only RTX 5070 feasibility & allocator-proxy bridge."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import rtx5070_feasibility_audit as feas  # noqa: E402


def test_gemma4_kv_architecture_math() -> None:
    layer_types = ["sliding_attention"] * 42
    for idx in (5, 11, 17, 23, 29, 35, 41):
        layer_types[idx] = "full_attention"
    cfg = {
        "text_config": {
            "num_hidden_layers": 42,
            "num_kv_shared_layers": 18,
            "layer_types": layer_types,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "per_layer_config": {"05": {"head_dim": 512}, "23": {"head_dim": 512}},
            "sliding_window": 512,
        }
    }
    kv = feas.compute_gemma4_kv_architecture(cfg)
    assert kv["kv_owning_layers"] == 24
    assert kv["kv_owning_full_layers"] == 4
    assert kv["kv_owning_sliding_layers"] == 20
    # 4 * 2(KV) * 2(heads) * 512 * 2(bf16) = 16,384 B/tok
    assert kv["full_owning_bytes_per_token"] == 16_384
    # 20 * 2(KV) * 2(heads) * 256 * 2(bf16) = 40,960 B/tok
    assert kv["sliding_owning_bytes_per_token"] == 40_960
    assert kv["full_16k_kv_mib_per_request"] == 256.0
    assert kv["sliding_window_cap_mib_per_request"] == 20.0


def test_physical_vram_scenario_verdicts() -> None:
    safe = feas.project_physical_vram_scenario(
        scenario_name="safe",
        physical_vram_mib=12288,
        os_display_reserve_mib=150,
        weights_mib=5755.0,
        cuda_context_mib=600.0,
        kv_cache_mib=3072.0,
        activation_warmup_mib=260.0,
        cudagraph_mib=95.0,
        allocator_slack_mib=350.0,
        mm_warmup_spike_mib=0.0,
        effective_kv_bytes_per_token=22864.0,
        max_model_len=16384,
    )
    assert safe["verdict"] == "FEASIBLE_WITH_SAFETY_MARGIN"
    assert safe["projected_margin_mib"] > 1500.0

    oom = feas.project_physical_vram_scenario(
        scenario_name="oom",
        physical_vram_mib=12288,
        os_display_reserve_mib=150,
        weights_mib=11346.0,
        cuda_context_mib=600.0,
        kv_cache_mib=512.0,
        activation_warmup_mib=260.0,
        cudagraph_mib=0.0,
        allocator_slack_mib=350.0,
        mm_warmup_spike_mib=0.0,
        effective_kv_bytes_per_token=42307.0,
        max_model_len=4096,
    )
    assert oom["verdict"] == "PROJECTED_OOM"
    assert oom["projected_margin_mib"] < 0.0


def test_generated_rtx5070_audit_invariants() -> None:
    out_json = REPO_ROOT / "logs" / "rtx5070_feasibility_audit.json"
    if not out_json.is_file():
        pytest.skip("rtx5070_feasibility_audit.json not yet generated")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["schema"] == feas.SCHEMA_VERSION
    assert data["physical_hardware_verified"] is False
    assert data["hardware_specs"]["target_rtx5070_12gb"]["vram_mib"] == 12_227
    assert data["hardware_specs"]["stretch_rtx5060_8gb"]["vram_mib"] == 8_151
    assert "580+" in data["hardware_specs"]["target_rtx5070_12gb"]["min_driver_branch"]
    assert data["bandwidth_decode_projection_c1"]["unverified_projection"] is True
    assert data["sm120_kernel_compatibility"]["proxy_and_target_isa_match"] is True
    for sc in data["physical_vram_scenarios"]:
        assert sc["unverified_projection"] is True
        assert sc["requires_physical_hardware_execution"] is True
    by_name = {s["scenario"]: s for s in data["physical_vram_scenarios"]}
    assert by_name["rtx5070_headless_recommended_3gib_kv_text_only"]["verdict"] == "FEASIBLE_WITH_SAFETY_MARGIN"
    assert by_name["comparator_google_w4_qat_on_rtx5070_headless"]["verdict"] == "PROJECTED_OOM"
    assert by_name["comparator_stock_bf16_on_rtx5070_headless"]["verdict"] == "PROJECTED_OOM"
