"""CPU tests for wave_g_confirm_eval.py (bundles, caps, seed-1 pool, clustered stats, locked gates)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import hf_jobs_bundle as bundles  # noqa: E402
import wave_g_confirm_eval as confirm  # noqa: E402


def test_bundles_respect_175_workstream_cap():
    g0 = confirm.g0_confirm_bundle(
        f710_seed1_sha256="a" * 64,
        f710_seed2_sha256="b" * 64,
        val_items_sha256="c" * 64,
        val_seed1_sha256="d" * 64,
        sanity_sha256="e" * 64,
    )
    h3 = confirm.incumbent_val_seed1_bundle(
        val_items_sha256="c" * 64,
        val_seed1_sha256="d" * 64,
        sanity_sha256="e" * 64,
    )
    combined_worst = bundles.worst_case_dollars(g0) + bundles.worst_case_dollars(h3)
    assert combined_worst <= confirm.WORKSTREAM_CAP_DOLLARS
    assert confirm.G0_PACKED_SHA256 in g0.shell
    assert confirm.H3_PACKED_SHA256 in h3.shell
    assert "run-g0-job" in g0.shell
    assert "run-val-job" in h3.shell


def test_verify_val_seed1_pool_checks_exact_seed_stride():
    items = [{"id": f"v2/{i:03d}", "stratum": "math" if i < 80 else "stem"} for i in range(160)]
    reqs = [
        {"id": f"v2/{i:03d}", "max_tokens": 6144 if i < 80 else 4096, "seed": 9_400_000 + i}
        for i in range(160)
    ]
    assert confirm.verify_val_seed1_pool(items, reqs) == {"math": 80, "stem": 80}
    reqs[0]["seed"] = 9_300_000
    with pytest.raises(ValueError, match="seed"):
        confirm.verify_val_seed1_pool(items, reqs)


def test_cluster_paired_stats_and_locked_gates():
    ids = [f"p{i}" for i in range(40)]
    g0 = [{i: 1 if int(i[1:]) < 24 else 0 for i in ids} for _ in range(2)]
    h3 = [{i: 1 if int(i[1:]) < 20 else 0 for i in ids} for _ in range(2)]
    st = confirm._cluster_paired_stats(g0, h3, ids, resamples=500)
    assert st["diff_pp"] == 10.0
    assert st["ci95_pp"][0] > 0.0
    assert st["n_problems"] == 40 and st["n_item_seeds"] == 80

    f710_ok = {
        "dev_math_strict": {"g0_acc_pct": 56.5, "per_seed_g0_pct": [54.67, 57.33, 57.33], "diff_pp": 0.06},
        "dev_math_relaxed": {"g0_acc_pct": 56.8, "per_seed_g0_pct": [54.67, 58.0, 57.73], "diff_pp": 0.13},
        "mmlu_pro_non_math": {"g0_acc_pct": 64.5, "diff_pp": -0.08},
        "mmlu_pro_stem": {"g0_acc_pct": 63.0, "diff_pp": -0.5},
        "ifeval": {"g0_acc_pct": 82.0, "per_seed_g0_pct": [79.38, 83.12, 83.5], "diff_pp": -1.13},
        "bfcl_tool_use": {"g0_acc_pct": 88.5, "diff_pp": -0.25},
    }
    eff_ok = {"g0_dm_relaxed_tpc": 6500.0, "g0_dm_truncation_pct": 8.5}
    val_pass = {
        "overall": {"diff_pp": 4.0, "ci95_pp": [0.5, 7.5], "per_seed_diff_pp": [4.38, 3.62]},
        "math": {"diff_pp": 5.0},
        "stem": {"diff_pp": 3.0},
    }
    res_pass = confirm.evaluate_locked_confirmation_gates(f710_ok, val_pass, eff_ok)
    assert res_pass["passed_all_locked_gates"] is True
    assert res_pass["recommendation"] == "RECOMMEND_G0_V5_CANDIDATE_FOR_OWNER_PROMOTION"

    # Inconclusive CI crossing 0 with dev_math gain < +1.00 pp must retain H3-QAT-4
    val_inc = {
        "overall": {"diff_pp": 3.5, "ci95_pp": [-0.8, 7.8], "per_seed_diff_pp": [4.38, 2.62]},
        "math": {"diff_pp": 4.0},
        "stem": {"diff_pp": 3.0},
    }
    res_inc = confirm.evaluate_locked_confirmation_gates(f710_ok, val_inc, eff_ok)
    assert res_inc["passed_all_locked_gates"] is False
    assert res_inc["recommendation"] == "RETAIN_H3_QAT_4_FLAGSHIP"

    # Seed-1 reversal must retain H3-QAT-4 even if pooled mean >= 2.5pp
    val_rev = {
        "overall": {"diff_pp": 3.0, "ci95_pp": [0.1, 5.9], "per_seed_diff_pp": [6.5, -0.5]},
        "math": {"diff_pp": 3.0},
        "stem": {"diff_pp": 3.0},
    }
    res_rev = confirm.evaluate_locked_confirmation_gates(f710_ok, val_rev, eff_ok)
    assert res_rev["gate_c_capability"]["val160_positive_both_seeds"] is False
    assert res_rev["passed_all_locked_gates"] is False
