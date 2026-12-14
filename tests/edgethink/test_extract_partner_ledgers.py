"""Regression tests for strictly separated Modal and deduplicated Baseten partner ledgers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts/edgethink"))

import extract_partner_ledgers as epl


def test_modal_ledger_strict_separation_and_reconciliation() -> None:
    modal = epl.extract_modal_ledger(REPO_ROOT)
    sep = modal["strict_platform_separation"]
    assert sep["hf_jobs_included"] is False
    assert sep["vastai_included"] is False
    assert sep["baseten_included"] is False

    totals = modal["totals"]
    assert totals["h100_gpu_hours"] == 0.09
    assert totals["b200_gpu_hours"] == 0.12
    assert 28.5 <= totals["h200_gpu_hours"] <= 29.5
    assert round(totals["h100_gpu_hours"] + totals["h200_gpu_hours"] + totals["b200_gpu_hours"], 2) == totals["total_gpu_hours"]
    assert totals["modal_volumes_active"] == 2
    assert abs(totals["gross_reconstructed_from_exports_dec2_dec7_usd"] - totals["gross_workspace_billed_dec2_dec7_usd"]) <= 0.02
    assert totals["net_competition_grant_spend_dec2_dec7_usd"] == 152.19
    assert totals["net_competition_grant_spend_total_usd"] == 152.22
    assert totals["protected_reserves_untouched_usd"] == 39.00


def test_baseten_ledger_zero_double_counting_and_exact_totals() -> None:
    baseten = epl.extract_baseten_ledger(REPO_ROOT)
    sbx_runs = baseten["sandboxes"]["runs"]
    api_runs = baseten["model_apis"]["runs"]

    # Unique run IDs enforced
    sbx_ids = [r["run_id"] for r in sbx_runs]
    api_ids = [r["run_id"] for r in api_runs]
    assert len(sbx_ids) == len(set(sbx_ids))
    assert len(api_ids) == len(set(api_ids))

    # Required runs present
    for req in ("p01_pilot20", "w1_eval80", "b1", "b1r", "b3_final300", "s1_live_conditional", "s1r_live_conditional_paired", "v3a_validation"):
        assert req in sbx_ids
    assert "s6_pilot200" in api_ids

    # S1 uses authoritative true open-session spend ($0.06412), NOT logged + true ($0.10034)
    s1 = next(r for r in sbx_runs if r["run_id"] == "s1_live_conditional")
    assert s1["estimated_usd"] == 0.06412
    assert s1["logged_usd_before_idle_correction"] == 0.03622

    # Exact deduplicated Sandbox totals
    st = baseten["sandboxes"]["totals"]
    assert st["total_verifier_tool_calls"] == 25 + 134 + 493 + 706 + 4138 + 741 + 737 + 1134
    assert st["total_canary_probe_calls"] == 1 + 1 + 4 + 4
    assert st["total_live_calls_combined"] == 8118
    assert st["total_security_violations"] == 0
    assert abs(st["authoritative_spend_usd"] - st["spend_using_s1_active_logged_only_usd"] - 0.02790) < 1e-5

    # Exact deduplicated Model API totals
    at = baseten["model_apis"]["totals"]
    assert at["total_requests"] == 2 + 48 + 77 + 225 + 120 + 250
    assert at["total_http_200"] == 722
    assert at["s6_pilot_requests"] == 250
    assert at["s6_pilot_usd"] == 0.922147
    assert at["training_targets_from_baseten_apis"] == 0
    assert abs(at["total_cost_usd"] - 1.479042) < 1e-5


def test_markdown_and_json_roundtrip(tmp_path: Path) -> None:
    payload = epl.extract_all_partner_ledgers(REPO_ROOT)
    out = tmp_path / "partner_ledgers.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    reloaded = json.loads(out.read_text(encoding="utf-8"))
    assert reloaded["gold_or_prompts_exposed"] is False
    md = reloaded["markdown_tables"]
    assert "Modal-Only Compute Ledger" in md
    assert "Baseten Deduplicated Usage Ledger" in md
    assert "$152.22" in md
    assert "8,118" in md
    assert "722" in md
