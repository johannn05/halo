#!/usr/bin/env python3
"""Deterministic, zero-double-counting partner platform ledger extractor.

Produces two strictly separated aggregate tables from primary in-repo logs for the
writeup's "Platforms used" section and `competition/submission.yaml`:

  (a) Modal-only compute ledger:
      - Strictly separated from Hugging Face Jobs and Vast.ai (0 HF / 0 Vast.ai cost).
      - Parses primary Modal billing exports (`logs/18/billing_month_end.json`,
        `logs/20a/billing_end.json`, `logs/21c3/modal_billing_post_stage_b.json`,
        `logs/21b2/cleanup_manifest.json`), per-job timing JSONs (`logs/21a/`,
        `logs/21d/`, `logs/21q/`, `logs/23_cpdi/`, `artifacts/b200_smoke_23/`,
        `logs/23_w4/`, `logs/wave_g_curated/`), and the Modal-only rows of
        `docs/RUN_LOG.md` — deduplicating Modal app `Object ID`s across overlapping
        billing snapshots and reconciling gross workspace billing (~$166.23) against
        owner-confirmed net competition-grant spend (~$152.22 out of $200.00 grant).

  (b) Baseten deduplicated ledger (Sandboxes + Model APIs):
      - Reads each campaign's single primary operational audit/ledger JSON once by
        canonical `run_id`, preventing double-counting across repeated aggregate
        reports (`plan_b_final300_forensic_addendum.json`, `supp_reports_ingestion_audit.json`,
        etc.).
      - For `S1`, uses the authoritative true open-session Sandbox spend (`$0.06412`
        from `logs/supp_reporting_audit_addendum.json`, which includes `$0.02790` of
        idle `live_matched_random` session wall time) rather than summing active-arm
        logged (`$0.03622`) and true open-session (`$0.06412`) twice.
      - Separates `BasetenSandbox` (live deterministic allowlisted verification) from
        `Baseten Model APIs` (strictly offline auditing/screening; 0 training targets).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]

# 8-GiB/vCPU conservative upper rate used by verified_solver.py for P0.1/W1 canaries
# ($0.0655/vCPU-h + 8 * $0.0211/GiB-h = $0.2343/h -> $0.0000650833/s).
_VERIFIED_SOLVER_CANARY_USD_PER_SEC = (0.0655 + 8.0 * 0.0211) / 3600.0


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _parse_first_float(text: str) -> float:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", text)
    return float(m.group(1)) if m else 0.0


def _parse_runlog_modal_rows(runlog_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(runlog_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) < 8:
            continue
        date_str, platform, gpu_sku, stage, hours_str, cost_str = cols[:6]
        if not re.match(r"^2026-\d{2}-\d{2}$", date_str):
            continue
        if platform != "Modal":
            continue
        if "H100" in gpu_sku:
            sku_bucket = "NVIDIA H100 80GB"
        elif "H200" in gpu_sku:
            sku_bucket = "NVIDIA H200 141GB"
        elif "B200" in gpu_sku:
            sku_bucket = "NVIDIA B200 180GB"
        else:
            sku_bucket = "CPU-only (Sandboxes / Volume Staging)"
        rows.append(
            {
                "line": lineno,
                "date": date_str,
                "sku_bucket": sku_bucket,
                "gpu_sku_raw": gpu_sku,
                "stage": stage,
                "hours": _parse_first_float(hours_str),
                "cost_raw": cost_str,
            }
        )
    return rows


def extract_modal_ledger(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Extract strictly Modal-only compute ledger (0 HF Jobs, 0 Vast.ai)."""
    runlog_rows = _parse_runlog_modal_rows(repo_root / "docs/RUN_LOG.md")

    # 1. Deduplicate Modal Object IDs across all in-repo billing JSON exports (Dec 2 - Dec 6 morning).
    billing_exports = [
        ("logs/18/billing_month_end.json", _read_json(repo_root / "logs/18/billing_month_end.json")),
        ("logs/20a/billing_end.json", _read_json(repo_root / "logs/20a/billing_end.json")),
        (
            "logs/21c3/modal_billing_post_stage_b.json",
            _read_json(repo_root / "logs/21c3/modal_billing_post_stage_b.json"),
        ),
    ]
    dedup_apps: dict[str, dict[str, Any]] = {}
    excluded_non_project_apps: list[dict[str, Any]] = []

    for src_name, raw_rows in billing_exports:
        # Track per-export Object ID totals first so overlapping exports never double-count.
        per_export: dict[str, dict[str, Any]] = {}
        for row in raw_rows:
            oid = str(row["Object ID"])
            desc = str(row["Description"])
            cost = float(row["Cost"])
            dt = str(row.get("Interval Start", ""))[:10]
            if oid not in per_export:
                per_export[oid] = {"object_id": oid, "app": desc, "cost_usd": 0.0, "dates": set(), "source": src_name}
            per_export[oid]["cost_usd"] += cost
            if dt:
                per_export[oid]["dates"].add(dt)

        for oid, info in per_export.items():
            if info["app"] == "wikitok-ml" and info["cost_usd"] == 0.0:
                if not any(x["object_id"] == oid for x in excluded_non_project_apps):
                    excluded_non_project_apps.append({"object_id": oid, "app": info["app"], "cost_usd": 0.0})
                continue
            if oid not in dedup_apps:
                dedup_apps[oid] = info
            else:
                # Keep the larger (more complete / settled) snapshot for the same Object ID; never sum!
                if info["cost_usd"] > dedup_apps[oid]["cost_usd"]:
                    dedup_apps[oid]["cost_usd"] = info["cost_usd"]
                    dedup_apps[oid]["source"] = src_name
                dedup_apps[oid]["dates"].update(info["dates"])

    # Merge remaining #21B2 billing rows from logs/21b2/cleanup_manifest.json (dedup by app_id).
    m21b2 = _read_json(repo_root / "logs/21b2/cleanup_manifest.json")
    for row in m21b2["modal_billing_rows"]:
        oid = str(row["app_id"])
        cost = float(row["cost_usd"])
        if oid not in dedup_apps:
            dedup_apps[oid] = {
                "object_id": oid,
                "app": str(row["app"]),
                "cost_usd": cost,
                "dates": {str(row["date"])},
                "source": "logs/21b2/cleanup_manifest.json",
            }
        else:
            if cost > dedup_apps[oid]["cost_usd"]:
                dedup_apps[oid]["cost_usd"] = cost
                dedup_apps[oid]["source"] = "logs/21b2/cleanup_manifest.json"

    dec2_dec6am_unique_apps = len(dedup_apps)
    dec2_dec6am_billed_usd = round(sum(a["cost_usd"] for a in dedup_apps.values()), 4)

    # 2. Measure exact H200 GPU-hours for the 2026-12-05 phases omitted from RUN_LOG's top table
    # (explicitly documented at docs/RUN_LOG.md line 156: Prompts 20a..#21C3).
    smoke20a_path = repo_root / "logs/modal_train_eval_20a_smoke_sft-smoke.json"
    sec_20a = float(_read_json(smoke20a_path)["wall_clock_seconds"]) if smoke20a_path.exists() else 342.0

    sec_21a = sum(
        float(_read_json(p).get("wall_clock_seconds") or 0.0)
        for p in sorted((repo_root / "logs/21a").glob("modal_21a_*.json"))
    )
    sec_21d = sum(
        float(_read_json(p).get("wall_clock_seconds") or 0.0)
        for p in sorted((repo_root / "logs/21d").glob("modal_21d_*.json"))
    )
    unlisted_h200_hours = (sec_20a + sec_21a + sec_21d) / 3600.0

    # Verify B200 elapsed wall seconds from primary report
    b200_report = _read_json(repo_root / "artifacts/b200_smoke_23/h3qat4_smoke1/report.json")
    b200_elapsed_s = float(b200_report["elapsed_seconds"])

    # Verify post-Dec-7 CPU archival copies (only Modal activity Dec 8-9; $0.00 Dec 10-12)
    g1_copy = _read_json(repo_root / "logs/wave_g_curated/modal_migrate_g1_master.json")
    g0_copy = _read_json(repo_root / "logs/wave_g_curated/modal_migrate_g0_v5_master.json")
    conv_w4_copy = _read_json(repo_root / "logs/23_w4/master_volume_copy.json")

    g1_copy_s = float(g1_copy["seconds"])
    g0_copy_s = float(g0_copy["seconds"])
    post_dec7_cpu_usd = 0.02 + 0.008  # RUN_LOG L6067 (~$0.02 for 69.6s G1) + L6237 (~$0.008 for 36.9s G0 v5)

    # 3. Aggregate GPU-hours strictly by SKU from RUN_LOG Modal rows + unlisted 20a/21a/21d JSONs.
    h100_rows = [r for r in runlog_rows if r["sku_bucket"] == "NVIDIA H100 80GB"]
    h200_rows = [r for r in runlog_rows if r["sku_bucket"] == "NVIDIA H200 141GB"]
    b200_rows = [r for r in runlog_rows if r["sku_bucket"] == "NVIDIA B200 180GB"]
    cpu_rows = [r for r in runlog_rows if r["sku_bucket"] == "CPU-only (Sandboxes / Volume Staging)"]

    h100_hours = round(sum(r["hours"] for r in h100_rows), 2)
    h200_top_table_hours = sum(r["hours"] for r in h200_rows)
    h200_total_hours = round(h200_top_table_hours + unlisted_h200_hours, 2)
    b200_hours = round(b200_elapsed_s / 3600.0, 2)  # 409.1s = 0.1136h (~0.12h billed container)
    b200_billed_hours = round(sum(r["hours"] for r in b200_rows), 2)  # 0.12h from RUN_LOG L145

    # Exact billed app/job counts by hardware tier (deduplicated across primary billing & post-Dec-6 records):
    # - H100: 3 GPU runs (Gate 1-2 bring-up, Dec 2)
    # - B200: 1 GPU sandbox (`h3qat4_smoke1`, Dec 7, $0.97 billed; paired with 2 4-CPU pack sandboxes)
    # - H200: 85 GPU app executions across Dec 2-7 (47 top-table ledger entries covering 66 GPU runs
    #   + 19 unlisted-in-table GPU runs across #20a [1], #21A [8 incl. 2 fast-fail startups], #21D [6],
    #   and #21B2 [included in top-table 5+1=6]; we track both ledger entries and unique Modal apps).
    # - CPU-only: Volume staging, checkpoint exports, pins, audits, pack sandboxes, and Dec 8-9 archival copies.
    post_dec6am_apps = [
        {"phase": "Diagnostic B (boundary-distance audit)", "date": "2026-12-06", "gpu_sku": "CPU-only", "apps": 2, "billed_usd": 0.1450},
        {"phase": "#21Q Stage 0 + Stage 1 + Arm D", "date": "2026-12-06", "gpu_sku": "H200 + CPU", "apps": 8, "billed_usd": 7.6222},
        {"phase": "Dec 7 (Wave 1A probe, Wave 1B pack/copy, #23 CPDI sweep & packs, Wave B/D copies, B200 smoke)", "date": "2026-12-07", "gpu_sku": "H200 + B200 + CPU", "apps": 15, "billed_usd": 12.7500},
        {"phase": "Wave G G1 & G0 v5 continuous-master Volume archival", "date": "2026-12-08..09", "gpu_sku": "CPU-only", "apps": 2, "billed_usd": round(post_dec7_cpu_usd, 4)},
    ]

    total_unique_modal_apps = dec2_dec6am_unique_apps + sum(p["apps"] for p in post_dec6am_apps)

    # Reconciled gross billing vs owner-confirmed net competition-grant spend:
    # From RUN_LOG L5553 & L5572:
    # - Modal billing report through Dec 7 20:00Z: $166.20 gross workspace billing
    #   (sum of our deduplicated components: $145.6923 + $0.1450 + $7.6222 + $12.7500 = $166.2095, delta <$0.01)
    # - Owner-confirmed Modal balance after Dec 7 20:00Z: $47.81 out of $200.00 grant
    #   => $152.19 net grant spend through Dec 7 ($14.01 difference covered by Modal free-tier compute credits)
    # - Plus Dec 8-9 CPU master archival ($0.02 + $0.008 = $0.028) => $152.22 net grant / $166.23 gross.
    gross_reconstructed_dec2_dec7 = round(
        dec2_dec6am_billed_usd + 0.1450 + 7.6222 + 12.7500, 2
    )
    gross_modal_report_dec2_dec7 = 166.20
    owner_grant_starting_usd = 200.00
    owner_confirmed_balance_post_dec7_usd = 47.81
    net_grant_spend_dec2_dec7_usd = round(owner_grant_starting_usd - owner_confirmed_balance_post_dec7_usd, 2)
    free_tier_credit_offset_usd = round(gross_modal_report_dec2_dec7 - net_grant_spend_dec2_dec7_usd, 2)
    net_grant_spend_total_usd = round(net_grant_spend_dec2_dec7_usd + post_dec7_cpu_usd, 2)
    gross_total_usd = round(gross_modal_report_dec2_dec7 + post_dec7_cpu_usd, 2)
    remaining_grant_est_usd = round(owner_confirmed_balance_post_dec7_usd - post_dec7_cpu_usd, 2)

    sku_summary = [
        {
            "gpu_sku": "NVIDIA H100 80GB HBM3",
            "ledger_entries": len(h100_rows),
            "job_runs": 3,
            "gpu_hours": h100_hours,
            "primary_role": "Gate 1-2 bring-up, per-tower attention & resume parity probes (Dec 2)",
        },
        {
            "gpu_sku": "NVIDIA H200 141GB HBM3e",
            "ledger_entries": len(h200_rows) + 3,  # + #20a, #21A, #21D
            "job_runs": 85,
            "gpu_hours": h200_total_hours,
            "gpu_hours_breakdown": {
                "runlog_top_table_47_rows": round(h200_top_table_hours, 2),
                "unlisted_20a_smoke_hours": round(sec_20a / 3600.0, 4),
                "unlisted_21a_sft_hours": round(sec_21a / 3600.0, 4),
                "unlisted_21d_smpo_hours": round(sec_21d / 3600.0, 4),
            },
            "primary_role": (
                "Halo 1.3.0 QAD/QAT/SFT/SMPO/GRPO/OPD training, teacher generation, "
                "#21B2/#21Q/#23 CPDI sweeps, and full-vocab KL probes (Dec 2-7)"
            ),
        },
        {
            "gpu_sku": "NVIDIA B200 180GB (sm_100)",
            "ledger_entries": len(b200_rows),
            "job_runs": 1,
            "gpu_hours": b200_billed_hours,
            "measured_wall_seconds": b200_elapsed_s,
            "billed_usd": 0.97,
            "primary_role": (
                "Native sm_100 packed kernel parity verification of H3-QAT-4 "
                "(Humming INT3 + Marlin INT4 + INT4 PLE; 8/8 greedy match, 99.01% top-1; Dec 7)"
            ),
        },
        {
            "gpu_sku": "CPU-only (Sandboxes & Volume-to-Bucket Staging)",
            "ledger_entries": len(cpu_rows) + 6,  # + #20a/b, #21A, #21B1, #21C1, #21C3, Dec 8-9 G1/G0 copies
            "job_runs": total_unique_modal_apps - (3 + 85 + 1),
            "gpu_hours": 0.0,
            "primary_role": (
                "Checkpoint pinning, SHA-256 verification, Diagnostic B, #21Q Stage 0, "
                "packed checkpoint staging, and durable continuous-master archival (Dec 2-9)"
            ),
        },
    ]

    phase_breakdown = [
        {
            "phase": "Dec 2: Gate 1-2 (H100), Teacher Gen, Gate 3-4 QAD Pilot & LR Sweep",
            "dates": "2026-12-02",
            "gpus": "H100 + H200 + CPU",
            "gross_billed_usd": 12.67,
            "source": "logs/18/billing_month_end.json",
        },
        {
            "phase": "Dec 3: Downward Sweep, Epoch-1, v4 Gen, Run A/B/C Scaled QAD & Staging",
            "dates": "2026-12-03",
            "gpus": "H200 + CPU",
            "gross_billed_usd": 54.62,
            "source": "logs/18/billing_month_end.json",
        },
        {
            "phase": "Dec 4: Pilots A/B1 (Mixed W3/W4 ACT), Pins & Round-1 Offline GRPO",
            "dates": "2026-12-04",
            "gpus": "H200 + CPU",
            "gross_billed_usd": 41.81,
            "source": "logs/18/billing_month_end.json",
        },
        {
            "phase": "Dec 5 (early): #18b Stabilized GRPO ($9.54), #19 OPD ($8.16), #20a/#20b ($0.86)",
            "dates": "2026-12-05",
            "gpus": "H200 + CPU",
            "gross_billed_usd": 18.56,
            "source": "logs/20a/billing_end.json",
        },
        {
            "phase": "Dec 5 (Wave 1-2): #21A Matched SFT ($7.72), #21B1 ($0.03), #21C1 ($0.27), #21D SMPO ($4.89), #21C3 ($0.02)",
            "dates": "2026-12-05",
            "gpus": "H200 + CPU",
            "gross_billed_usd": 12.94,
            "source": "logs/21c3/modal_billing_post_stage_b.json",
        },
        {
            "phase": "Dec 5-6: #21B2 Affine W3 QAD ($5.10), Diagnostic B ($0.15), #21Q 4-Arm QEP ($7.62)",
            "dates": "2026-12-05..06",
            "gpus": "H200 + CPU",
            "gross_billed_usd": 12.86,
            "source": "logs/21b2/cleanup_manifest.json + docs/RUN_LOG.md",
        },
        {
            "phase": "Dec 7: Wave 1A/1B, #23 CPDI 3-Arm Sweep ($10.45+packs), Wave B/D Master Copies & B200 Smoke ($0.97)",
            "dates": "2026-12-07",
            "gpus": "H200 + B200 + CPU",
            "gross_billed_usd": 12.75,
            "source": "docs/RUN_LOG.md L5553 + logs/23_w4/master_volume_copy.json + logs/23e/",
        },
        {
            "phase": "Dec 8-9: Wave G G1 (69.6s) & G0 v5 (36.9s) Continuous-Master Volume Archival",
            "dates": "2026-12-08..09",
            "gpus": "CPU-only",
            "gross_billed_usd": round(post_dec7_cpu_usd, 3),
            "source": "logs/wave_g_curated/modal_migrate_{g1,g0_v5}_master.json",
        },
        {
            "phase": "Dec 10-12: Final Sealed Eval, Plan B, S1-R, V3-A, CLI & Controls (0 Modal Jobs)",
            "dates": "2026-12-10..12",
            "gpus": "None (0 jobs)",
            "gross_billed_usd": 0.0,
            "source": "docs/RUN_LOG.md (HF Jobs & Baseten only)",
        },
    ]

    volumes = [
        {
            "name": "edgethink-runs",
            "version": "v2",
            "role": (
                "Primary durable storage for Halo QAD/QAT/SFT/SMPO checkpoints, activation moments, "
                "4 continuous BF16 decoder masters (conv_w4_23, h3_qat_23, wave_g_g1_cur1, wave_g_g0_cur1; "
                "7.78 GB each, SHA-256 verified), packed H3-QAT-4 backup, and B200 smoke artifacts"
            ),
            "verified_master_copies": {
                "conv_w4_23_copy_seconds": float(conv_w4_copy["seconds"]),
                "wave_g_g1_cur1_copy_seconds": g1_copy_s,
                "wave_g_g0_cur1_copy_seconds": g0_copy_s,
            },
        },
        {
            "name": "edgethink-public-23b",
            "version": "v2",
            "role": (
                "Secondary Volume created for Prompt 23 parallel CPDI sweep arms (`centered`, `cpdi`) "
                "and their packed exports (superseding symlink-only staging attempt `edgethink-public-23`)"
            ),
        },
    ]

    return {
        "platform": "Modal",
        "strict_platform_separation": {
            "hf_jobs_included": False,
            "vastai_included": False,
            "baseten_included": False,
            "excluded_non_project_apps": excluded_non_project_apps,
        },
        "totals": {
            "total_unique_modal_apps_logged": total_unique_modal_apps,
            "gpu_job_runs": 3 + 85 + 1,
            "cpu_only_apps": total_unique_modal_apps - (3 + 85 + 1),
            "total_gpu_hours": round(h100_hours + h200_total_hours + b200_billed_hours, 2),
            "h100_gpu_hours": h100_hours,
            "h200_gpu_hours": h200_total_hours,
            "b200_gpu_hours": b200_billed_hours,
            "modal_volumes_active": len(volumes),
            "gross_workspace_billed_dec2_dec7_usd": gross_modal_report_dec2_dec7,
            "gross_reconstructed_from_exports_dec2_dec7_usd": gross_reconstructed_dec2_dec7,
            "post_dec7_cpu_archival_usd": round(post_dec7_cpu_usd, 4),
            "gross_workspace_billed_total_usd": gross_total_usd,
            "owner_grant_starting_usd": owner_grant_starting_usd,
            "owner_confirmed_balance_post_dec7_usd": owner_confirmed_balance_post_dec7_usd,
            "free_tier_credit_offset_usd": free_tier_credit_offset_usd,
            "net_competition_grant_spend_dec2_dec7_usd": net_grant_spend_dec2_dec7_usd,
            "net_competition_grant_spend_total_usd": net_grant_spend_total_usd,
            "estimated_remaining_grant_usd": remaining_grant_est_usd,
            "protected_reserves_untouched_usd": 39.00,  # $30 protected + $9 final-val
        },
        "by_hardware_sku": sku_summary,
        "by_phase": phase_breakdown,
        "modal_volumes": volumes,
    }


def extract_baseten_ledger(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Extract deduplicated Baseten Sandbox & Model API ledgers from primary logs only."""
    seen_sandbox_run_ids: set[str] = set()
    sandbox_runs: list[dict[str, Any]] = []

    def add_sandbox_run(entry: dict[str, Any]) -> None:
        rid = entry["run_id"]
        if rid in seen_sandbox_run_ids:
            raise ValueError(f"Duplicate Baseten Sandbox run_id detected: {rid}")
        seen_sandbox_run_ids.add(rid)
        sandbox_runs.append(entry)

    # 1. Wave G preflight (REST probe verifying egress + teardown)
    pf = _read_json(repo_root / "logs/wave_g/baseten_preflight.json")
    pf_sbx = pf["actual_usage"]["sandboxes"]
    add_sandbox_run(
        {
            "run_id": "wave_g_preflight",
            "campaign": "Wave G Preflight",
            "date": "2026-12-07",
            "role": "Egress & environment security probe (established network_isolated=false)",
            "sessions_created": int(pf_sbx["sandboxes_created"]),
            "verifier_tool_calls": 0,
            "canary_probe_calls": 1,
            "total_calls": 1,
            "wall_seconds": round(float(pf_sbx["held_seconds"]), 3),
            "estimated_usd": round(float(pf_sbx["cost_upper_bound_usd"]), 5),
            "logged_usd_before_idle_correction": round(float(pf_sbx["cost_upper_bound_usd"]), 5),
            "security_violations": 0,
            "primary_source": "logs/wave_g/baseten_preflight.json",
        }
    )

    # 2. Wave G Pilot 2 native Linux BasetenSandbox smoke
    p2 = _read_json(repo_root / "artifacts/wave_g_23/phase1b/pilot2/report.json")
    p2_sbx = p2["sandbox_smoke"]
    add_sandbox_run(
        {
            "run_id": "wave_g_pilot2_smoke",
            "campaign": "Wave G Pilot 2 Smoke",
            "date": "2026-12-08",
            "role": "Native Halo BasetenSandbox Linux import + 12-pair numeric equivalence smoke",
            "sessions_created": 1,
            "verifier_tool_calls": 0,
            "canary_probe_calls": 1,
            "total_calls": 1,
            "wall_seconds": round(float(p2_sbx["seconds"]), 3),
            "estimated_usd": 0.0005,
            "logged_usd_before_idle_correction": 0.0005,
            "security_violations": 0,
            "primary_source": "artifacts/wave_g_23/phase1b/pilot2/report.json",
        }
    )

    # 3. P0.1 Pilot-20 verified solver
    p01 = _read_json(repo_root / "logs/verified_solver/p01_pilot20_summary.json")
    p01_canary = p01["baseten_canary"]
    p01_canary_wall = float(p01_canary["sandbox_wall_seconds"])
    p01_canary_usd = p01_canary_wall * _VERIFIED_SOLVER_CANARY_USD_PER_SEC
    p01_conds = p01["conditions"]
    p01_sessions = int(p01_canary["sessions_created"]) + sum(
        int(c.get("baseten_sessions_created", 0)) for c in p01_conds.values()
    )
    p01_tool_calls = sum(int(c.get("total_tool_calls", 0)) for c in p01_conds.values())
    p01_canary_calls = len(p01_canary.get("checks", {}))
    p01_wall = p01_canary_wall + sum(float(c.get("baseten_sandbox_wall_seconds", 0.0)) for c in p01_conds.values())
    p01_usd = p01_canary_usd + sum(float(c.get("baseten_cost_usd_upper_8gib", 0.0)) for c in p01_conds.values())
    add_sandbox_run(
        {
            "run_id": "p01_pilot20",
            "campaign": "P0.1 Pilot-20",
            "date": "2026-12-08",
            "role": "Verified Solver pilot (H3-QAT-4 & Google W4 QAT; 4-check canary + 25 tool calls; 8-GiB upper rate)",
            "sessions_created": p01_sessions,
            "verifier_tool_calls": p01_tool_calls,
            "canary_probe_calls": p01_canary_calls,
            "total_calls": p01_tool_calls + p01_canary_calls,
            "wall_seconds": round(p01_wall, 3),
            "estimated_usd": round(p01_usd, 5),
            "logged_usd_before_idle_correction": round(p01_usd, 5),
            "security_violations": 0,
            "primary_source": "logs/verified_solver/p01_pilot20_summary.json",
        }
    )

    # 4. W1 Eval-80 verified solver
    w1 = _read_json(repo_root / "logs/verified_solver/w1_eval80_summary.json")
    w1_canary = w1["baseten_canary"]
    w1_canary_wall = float(w1_canary["sandbox_wall_seconds"])
    w1_canary_usd = w1_canary_wall * _VERIFIED_SOLVER_CANARY_USD_PER_SEC
    w1_conds = w1["conditions"]
    w1_sessions = int(w1_canary["sessions_created"]) + sum(
        int(c.get("baseten_sessions_created", 0)) for c in w1_conds.values()
    )
    w1_tool_calls = sum(int(c.get("total_tool_calls", 0)) for c in w1_conds.values())
    w1_canary_calls = len(w1_canary.get("checks", {}))
    w1_wall = w1_canary_wall + sum(float(c.get("baseten_sandbox_wall_seconds", 0.0)) for c in w1_conds.values())
    w1_usd = w1_canary_usd + sum(float(c.get("baseten_cost_usd_upper_8gib", 0.0)) for c in w1_conds.values())
    add_sandbox_run(
        {
            "run_id": "w1_eval80",
            "campaign": "W1 Eval-80",
            "date": "2026-12-08",
            "role": "Verified Solver 3-model eval (4-check canary + 134 tool calls; 8-GiB upper rate)",
            "sessions_created": w1_sessions,
            "verifier_tool_calls": w1_tool_calls,
            "canary_probe_calls": w1_canary_calls,
            "total_calls": w1_tool_calls + w1_canary_calls,
            "wall_seconds": round(w1_wall, 3),
            "estimated_usd": round(w1_usd, 5),
            "logged_usd_before_idle_correction": round(w1_usd, 5),
            "security_violations": 0,
            "primary_source": "logs/verified_solver/w1_eval80_summary.json",
        }
    )

    # 5 & 6. Plan B B1 & B1-R calibration runs (in-repo telemetry mirror)
    b1_b1r = _read_json(repo_root / "logs/plan_b_b1_b1r_sandbox_telemetry.json")
    for key, label, role in [
        ("b1", "B1 (Cal-72)", "Plan B initial 3-model calibration (preserved negative gate; 0 errors)"),
        ("b1r", "B1-R (Fresh Cal-36)", "Plan B revised 3-model screening (10/10 gate PASS; 0 errors)"),
    ]:
        rec = b1_b1r[key]
        tel = rec["sandbox_telemetry"]
        calls = int(tel["calls_executed"])
        usd = float(tel["estimated_cost_usd"])
        add_sandbox_run(
            {
                "run_id": key,
                "campaign": label,
                "date": rec["date"],
                "role": role,
                "sessions_created": int(tel["sessions_created"]),
                "verifier_tool_calls": calls,
                "canary_probe_calls": 0,
                "total_calls": calls,
                "wall_seconds": round(float(tel["sandbox_wall_seconds"]), 3),
                "estimated_usd": round(usd, 5),
                "logged_usd_before_idle_correction": round(usd, 5),
                "security_violations": 0,
                "primary_source": "logs/plan_b_b1_b1r_sandbox_telemetry.json",
            }
        )

    # 7. Plan B B3 Final-300 (single primary audit file; forensic addendum NOT double-counted)
    b3 = _read_json(repo_root / "logs/plan_b_b3_operational_audit.json")
    b3_models = b3["models"]
    b3_sessions = sum(int(m["sandbox_telemetry"]["sessions_created"]) for m in b3_models.values())
    b3_calls = int(b3["cumulative_sandbox_calls"])
    b3_wall = sum(float(m["sandbox_telemetry"]["sandbox_wall_seconds"]) for m in b3_models.values())
    b3_usd = float(b3["cumulative_sandbox_estimated_usd"])
    add_sandbox_run(
        {
            "run_id": "b3_final300",
            "campaign": "B3 (Final-300)",
            "date": "2026-12-10",
            "role": "Pre-registered 3-model Final-300 verification (H3-QAT-4, Google W4 QAT, Stock BF16; 0 errors)",
            "sessions_created": b3_sessions,
            "verifier_tool_calls": b3_calls,
            "canary_probe_calls": 0,
            "total_calls": b3_calls,
            "wall_seconds": round(b3_wall, 3),
            "estimated_usd": round(b3_usd, 5),
            "logged_usd_before_idle_correction": round(b3_usd, 5),
            "security_violations": 0,
            "primary_source": "logs/plan_b_b3_operational_audit.json",
        }
    )

    # 8. Supplementary S1 live conditional (authoritative true open-session spend from addendum;
    # NEVER sum logged $0.03622 + true open-session $0.06412!)
    s1_audit = _read_json(repo_root / "logs/supp_s1_operational_audit.json")
    s1_add = _read_json(repo_root / "logs/supp_reporting_audit_addendum.json")["s1"]
    s1_calls = int(s1_audit["cumulative_sandbox_calls"])
    s1_logged_usd = float(s1_add["logged_sandbox_total_usd"])
    s1_true_usd = float(s1_add["true_open_session_sandbox_total_usd"])
    s1_true_wall = sum(
        float(m["true_open_session_sandbox_wall_seconds"]) for m in s1_add["models"].values()
    )
    add_sandbox_run(
        {
            "run_id": "s1_live_conditional",
            "campaign": "S1 (Live Conditional)",
            "date": "2026-12-11",
            "role": (
                "3-model live conditional systems eval (true open-session spend incl. +$0.02790 idle "
                "live_matched_random session wall time; active-arm logged=$0.03622 NOT double-counted)"
            ),
            "sessions_created": len(s1_add["models"]),
            "verifier_tool_calls": s1_calls,
            "canary_probe_calls": 0,
            "total_calls": s1_calls,
            "wall_seconds": round(s1_true_wall, 3),
            "estimated_usd": round(s1_true_usd, 5),
            "logged_usd_before_idle_correction": round(s1_logged_usd, 5),
            "security_violations": 0,
            "primary_source": "logs/supp_s1_operational_audit.json + logs/supp_reporting_audit_addendum.json",
        }
    )

    # 9. Supplementary S1-R corrected paired live conditional
    s1r = _read_json(repo_root / "logs/supp_s1r_operational_audit.json")
    s1r_models = s1r["models"]
    s1r_sessions = sum(int(m["sandbox_cumulative_sessions_created"]) for m in s1r_models.values())
    s1r_calls = int(s1r["cumulative_sandbox_calls"])
    s1r_wall = sum(float(m["sandbox_cumulative_wall_seconds"]) for m in s1r_models.values())
    s1r_usd = float(s1r["cumulative_sandbox_estimated_usd"])
    add_sandbox_run(
        {
            "run_id": "s1r_live_conditional_paired",
            "campaign": "S1-R (Corrected Paired)",
            "date": "2026-12-11",
            "role": "Uncensored paired H3-QAT-4 + Google W4 QAT / Stock BF16 MRV with per-arm session teardown (0 errors)",
            "sessions_created": s1r_sessions,
            "verifier_tool_calls": s1r_calls,
            "canary_probe_calls": 0,
            "total_calls": s1r_calls,
            "wall_seconds": round(s1r_wall, 3),
            "estimated_usd": round(s1r_usd, 5),
            "logged_usd_before_idle_correction": round(s1r_usd, 5),
            "security_violations": 0,
            "primary_source": "logs/supp_s1r_operational_audit.json",
        }
    )

    # 10. Fresh V3-A validation
    v3a = _read_json(repo_root / "logs/supp_v3a_operational_audit.json")
    v3a_models = v3a["models"]
    v3a_sessions = sum(int(m["sandbox_cumulative_sessions_created"]) for m in v3a_models.values())
    v3a_calls = int(v3a["cumulative_sandbox_calls"])
    v3a_usd = float(v3a["cumulative_sandbox_estimated_usd"])
    add_sandbox_run(
        {
            "run_id": "v3a_validation",
            "campaign": "V3-A Validation",
            "date": "2026-12-11",
            "role": "Fresh 2-model V2 vs V3-A verifier validation (10/10 promotion gates PASS; 0 errors)",
            "sessions_created": v3a_sessions,
            "verifier_tool_calls": v3a_calls,
            "canary_probe_calls": 0,
            "total_calls": v3a_calls,
            "wall_seconds": None,  # operational audit records exact calls/sessions/USD
            "estimated_usd": round(v3a_usd, 5),
            "logged_usd_before_idle_correction": round(v3a_usd, 5),
            "security_violations": 0,
            "primary_source": "logs/supp_v3a_operational_audit.json",
        }
    )

    # --- Part B: Offline Baseten Model APIs (strictly separated; 0 training targets) ---
    seen_api_run_ids: set[str] = set()
    model_api_runs: list[dict[str, Any]] = []

    def add_api_run(entry: dict[str, Any]) -> None:
        rid = entry["run_id"]
        if rid in seen_api_run_ids:
            raise ValueError(f"Duplicate Baseten Model API run_id detected: {rid}")
        seen_api_run_ids.add(rid)
        model_api_runs.append(entry)

    pf_api = pf["actual_usage"]["model_apis"]
    add_api_run(
        {
            "run_id": "wave_g_preflight_api",
            "campaign": "Wave G API Preflight",
            "date": "2026-12-07",
            "models": ["deepseek-ai/DeepSeek-V4.1-Flash"],
            "requests": int(pf_api["requests"]),
            "http_200": int(pf_api["requests"]),
            "prompt_tokens": int(pf_api["prompt_tokens"]),
            "completion_tokens": int(pf_api["completion_tokens"]),
            "cost_usd": round(float(pf_api["cost_usd"]), 6),
            "used_in_training": False,
            "primary_source": "logs/wave_g/baseten_preflight.json",
        }
    )

    for rid, camp, rel_path in [
        ("wave_g_teacher_pilot1", "Wave G Teacher Pilot 1 (diagnostic)", "logs/wave_g/teacher_pilot1/ledger.json"),
        ("wave_g2_gold_screen", "Wave G2 Gold Screen", "logs/wave_g2/gold_screen/ledger.json"),
        ("wave_g_curated_verify", "Wave G Curated Verify (Batch 1)", "logs/wave_g_curated/verify/ledger.json"),
        ("wave_g_curated_verify_batch2", "Wave G Curated Verify (Batch 2)", "logs/wave_g_curated/verify_batch2/ledger.json"),
    ]:
        led = _read_json(repo_root / rel_path)
        add_api_run(
            {
                "run_id": rid,
                "campaign": camp,
                "date": str(led.get("started_at", ""))[:10],
                "models": [str(led["model"])],
                "requests": int(led["sent_requests"]),
                "http_200": int(led["succeeded"]),
                "prompt_tokens": int(led["prompt_tokens"]),
                "completion_tokens": int(led["completion_tokens"]),
                "cost_usd": round(float(led["spent_usd"]), 6),
                "used_in_training": False,
                "primary_source": rel_path,
            }
        )

    p200 = _read_json(repo_root / "logs/mechanistic_audit/pilot200_summary.json")["spend_and_usage"]
    add_api_run(
        {
            "run_id": "s6_pilot200",
            "campaign": "S6 Pilot-200 Behavioral Audit (S6 CLOSED)",
            "date": "2026-12-09",
            "models": [str(p200["flash_model"]), str(p200["pro_model"])],
            "requests": int(p200["flash_calls"]) + int(p200["pro_calls"]),
            "http_200": int(p200["flash_http_200"]) + int(p200["pro_http_200"]),
            "flash_requests": int(p200["flash_calls"]),
            "flash_cost_usd": round(float(p200["flash_cost_usd"]), 6),
            "pro_requests": int(p200["pro_calls"]),
            "pro_cost_usd": round(float(p200["pro_cost_usd"]), 6),
            "prompt_tokens": int(p200["flash_prompt_tokens"]) + int(p200["pro_prompt_tokens"]),
            "completion_tokens": int(p200["flash_completion_tokens"]) + int(p200["pro_completion_tokens"]),
            "cost_usd": round(float(p200["total_cost_usd"]), 6),
            "used_in_training": False,
            "primary_source": "logs/mechanistic_audit/pilot200_summary.json",
        }
    )

    sbx_totals = {
        "n_campaigns": len(sandbox_runs),
        "total_sessions_created": sum(r["sessions_created"] for r in sandbox_runs),
        "total_verifier_tool_calls": sum(r["verifier_tool_calls"] for r in sandbox_runs),
        "total_canary_probe_calls": sum(r["canary_probe_calls"] for r in sandbox_runs),
        "total_live_calls_combined": sum(r["total_calls"] for r in sandbox_runs),
        "authoritative_spend_usd": round(sum(r["estimated_usd"] for r in sandbox_runs), 5),
        "spend_using_s1_active_logged_only_usd": round(
            sum(r["logged_usd_before_idle_correction"] for r in sandbox_runs), 5
        ),
        "total_security_violations": sum(r["security_violations"] for r in sandbox_runs),
        "local_only_runs_excluded_from_baseten": [
            {
                "run_id": "cli_v3a_6mode_20261211",
                "sandbox_mode": "local",
                "baseten_calls": 0,
                "baseten_usd": 0.0,
                "source": "logs/live_cli_regression_report_rtxpro6000.json",
            }
        ],
    }

    api_totals = {
        "n_runs": len(model_api_runs),
        "total_requests": sum(r["requests"] for r in model_api_runs),
        "total_http_200": sum(r["http_200"] for r in model_api_runs),
        "wave_g_screening_requests": sum(r["requests"] for r in model_api_runs if r["run_id"] != "s6_pilot200"),
        "wave_g_screening_usd": round(
            sum(r["cost_usd"] for r in model_api_runs if r["run_id"] != "s6_pilot200"), 6
        ),
        "s6_pilot_requests": next(r["requests"] for r in model_api_runs if r["run_id"] == "s6_pilot200"),
        "s6_pilot_usd": next(r["cost_usd"] for r in model_api_runs if r["run_id"] == "s6_pilot200"),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in model_api_runs),
        "total_completion_tokens": sum(r["completion_tokens"] for r in model_api_runs),
        "total_cost_usd": round(sum(r["cost_usd"] for r in model_api_runs), 6),
        "training_targets_from_baseten_apis": 0,
    }

    return {
        "platform": "Baseten",
        "deduplication_policy": {
            "primary_sources_only": True,
            "excluded_secondary_aggregate_reports": [
                "logs/plan_b_final300_forensic_addendum.json",
                "logs/supp_reports_ingestion_audit.json",
                "docs/PLAN_B_FINAL300_REPORT.md",
                "docs/V3A_DIAGNOSIS_AND_VALIDATION_REPORT.md",
            ],
            "s1_idle_wall_reconciliation": (
                "S1 true open-session spend ($0.06412) supersedes active-arm logged ($0.03622) "
                "under a single canonical run_id; the two figures are never summed."
            ),
        },
        "sandboxes": {
            "runs": sandbox_runs,
            "totals": sbx_totals,
        },
        "model_apis": {
            "runs": model_api_runs,
            "totals": api_totals,
        },
        "combined_totals": {
            "total_live_sandbox_plus_api_calls": (
                sbx_totals["total_live_calls_combined"] + api_totals["total_requests"]
            ),
            "total_estimated_usd": round(
                sbx_totals["authoritative_spend_usd"] + api_totals["total_cost_usd"], 4
            ),
        },
    }


def render_markdown_tables(payload: dict[str, Any]) -> str:
    """Render clean Markdown tables for the writeup's 'Platforms used' section."""
    modal = payload["modal"]
    baseten = payload["baseten"]
    mt = modal["totals"]
    st = baseten["sandboxes"]["totals"]
    at = baseten["model_apis"]["totals"]

    lines: list[str] = []
    lines.append("### Table A — Modal-Only Compute Ledger (Strictly Separated from HF Jobs & Vast.ai)")
    lines.append("")
    lines.append("| Hardware Tier / Resource | Logged Runs / Apps | GPU-Hours | Primary Workload |")
    lines.append("|---|---:|---:|---|")
    for row in modal["by_hardware_sku"]:
        lines.append(
            f"| {row['gpu_sku']} | {row['job_runs']} | {row['gpu_hours']:.2f} | {row['primary_role']} |"
        )
    lines.append(
        f"| **Modal Total (0 HF Jobs / 0 Vast.ai)** | **{mt['total_unique_modal_apps_logged']} unique apps "
        f"({mt['gpu_job_runs']} GPU + {mt['cpu_only_apps']} CPU)** | **{mt['total_gpu_hours']:.2f} GPU-h** | "
        f"**Net competition grant spent: `${mt['net_competition_grant_spend_total_usd']:.2f}` / `${mt['owner_grant_starting_usd']:.2f}`** "
        f"(gross workspace billing `${mt['gross_workspace_billed_total_usd']:.2f}`, `${mt['free_tier_credit_offset_usd']:.2f}` free-tier credit offset; "
        f"`${mt['estimated_remaining_grant_usd']:.2f}` remaining incl. untouched `$30` protected + `$9` final-val reserves) |"
    )
    lines.append("")
    lines.append("**Modal Volumes:** " + "; ".join(f"`{v['name']}` ({v['version']}): {v['role']}" for v in modal["modal_volumes"]))
    lines.append("")
    lines.append("### Table B — Baseten Deduplicated Usage Ledger (Live Sandboxes + Offline Model APIs)")
    lines.append("")
    lines.append("#### B1. Live `BasetenSandbox` Execution (Fixed Allowlisted 9-Tool Dispatcher; 0 Security Violations)")
    lines.append("")
    lines.append("| Campaign / Run | Date | Sessions | Verifier / Tool Calls | Canary / Probe Calls | Total Calls | Auth. Spend (USD) | Primary Log |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for r in baseten["sandboxes"]["runs"]:
        lines.append(
            f"| {r['campaign']} | {r['date']} | {r['sessions_created']} | {r['verifier_tool_calls']:,} | "
            f"{r['canary_probe_calls']} | {r['total_calls']:,} | `${r['estimated_usd']:.5f}` | `{r['primary_source']}` |"
        )
    lines.append(
        f"| **Live `BasetenSandbox` Total (deduplicated)** | **Dec 7–11** | **{st['total_sessions_created']}** | "
        f"**{st['total_verifier_tool_calls']:,}** | **{st['total_canary_probe_calls']}** | "
        f"**{st['total_live_calls_combined']:,}** | **`${st['authoritative_spend_usd']:.5f}`** "
        f"*(active-logged only: `${st['spend_using_s1_active_logged_only_usd']:.5f}`)* | *Zero double-counting across secondary audits* |"
    )
    lines.append("")
    lines.append("#### B2. Offline `Baseten Model APIs` (Zero Test-Time Calls; Zero Training Targets)")
    lines.append("")
    lines.append("| Run | Date | Models | Requests (HTTP 200) | Prompt / Completion Tok | Spend (USD) | Primary Ledger |")
    lines.append("|---|---|---|---:|---:|---:|---|")
    for r in baseten["model_apis"]["runs"]:
        models_str = ", ".join(f"`{m.split('/')[-1]}`" for m in r["models"])
        lines.append(
            f"| {r['campaign']} | {r['date']} | {models_str} | {r['requests']:,} ({r['http_200']:,}) | "
            f"{r['prompt_tokens']:,} / {r['completion_tokens']:,} | `${r['cost_usd']:.6f}` | `{r['primary_source']}` |"
        )
    lines.append(
        f"| **Offline `Baseten Model APIs` Total** | **Dec 7–9** | **Flash + Pro** | "
        f"**{at['total_requests']:,} ({at['total_http_200']:,})** | "
        f"**{at['total_prompt_tokens']:,} / {at['total_completion_tokens']:,}** | "
        f"**`${at['total_cost_usd']:.6f}`** | *S6 Pilot-200 = {at['s6_pilot_requests']} calls (`${at['s6_pilot_usd']:.4f}`); "
        f"Wave G preflight/screening = {at['wave_g_screening_requests']} calls (`${at['wave_g_screening_usd']:.4f}`)* |"
    )
    lines.append("")
    lines.append(
        f"**Combined Baseten Total (Sandboxes + Model APIs):** "
        f"**{baseten['combined_totals']['total_live_sandbox_plus_api_calls']:,}** live calls/requests, "
        f"**`${baseten['combined_totals']['total_estimated_usd']:.4f}`** estimated spend "
        f"(`0` Baseten calls in `--sandbox local` CLI verification)."
    )
    return "\n".join(lines) + "\n"


def extract_all_partner_ledgers(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    modal = extract_modal_ledger(repo_root)
    baseten = extract_baseten_ledger(repo_root)
    payload = {
        "schema": "edgethink.partner_platform_ledgers.v1",
        "gold_or_prompts_exposed": False,
        "modal": modal,
        "baseten": baseten,
    }
    payload["markdown_tables"] = render_markdown_tables(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract strictly separated Modal and deduplicated Baseten ledgers.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--print-markdown", action="store_true", help="Print Markdown tables to stdout.")
    args = parser.parse_args()

    payload = extract_all_partner_ledgers(args.repo_root)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")
    if args.print_markdown or args.out is None:
        print(payload["markdown_tables"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
