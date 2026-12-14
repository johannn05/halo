"""Prompt 21B Phase B1 unit tests: exact 5c/5c_nosmooth/5d_signed8 specs, hash gate, bpw accounting,
cleanup-in-finally guarantee, HF job builder bounds, and paired multi-seed ratio bootstrap."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "edgethink"))
sys.path.insert(0, str(REPO))

import hf_jobs_probe_sync as jobs  # noqa: E402
import hf_jobs_vllm as vllm_jobs  # noqa: E402
import w3_asym_confirm_21b1 as confirm  # noqa: E402
import w3_rep_screen as rep  # noqa: E402


def test_candidate_specs_and_honest_bpw_accounting():
    modules = json.loads(rep.MODULE_MANIFEST.read_text(encoding="utf-8"))["modules"]
    s5c = confirm.spec_5c()
    s5c_ns = confirm.spec_5c_nosmooth()
    s5d = confirm.spec_5d_signed8()

    assert s5c["representation"] == "affine8_int3_iter" and s5c["smoothing"] is True and s5c["moments"] == "b1"
    assert s5c_ns["representation"] == "affine8_int3_iter" and s5c_ns["smoothing"] is False and s5c_ns["moments"] == "b1"
    assert s5d["representation"] == "signed8_iter" and s5d["smoothing"] is False and s5d["moments"] == "b1"
    assert s5c["base"] == s5c_ns["base"] == s5d["base"] == "b1_600"

    bpw_5c = rep.candidate_bpw(s5c, modules)
    bpw_5c_ns = rep.candidate_bpw(s5c_ns, modules)
    bpw_5d = rep.candidate_bpw(s5d, modules)
    assert bpw_5c["packed_bpw"] == pytest.approx(3.59375)
    assert bpw_5c_ns["packed_bpw"] == pytest.approx(3.59375)
    assert bpw_5d["packed_bpw"] == pytest.approx(3.500)
    assert bpw_5c["numerical_bpw"] == pytest.approx(3.0)
    assert bpw_5c["simulated_storage_bpw"] == 16
    assert "not verified" in bpw_5c["physical_storage"]
    assert confirm.PRECISION_DISCLOSURE["nominal_metadata_adjusted_bpw"] == pytest.approx(3.59375)


def test_5c_hash_gate_accepts_exact_20b_digest_and_rejects_drift():
    confirm.verify_5c_digest(confirm.EXPECTED_5C_SERVED_SHA256, 258)
    with pytest.raises(ValueError, match="SHA-256 mismatch|sha256 mismatch"):
        confirm.verify_5c_digest("0" * 64, 258)
    with pytest.raises(ValueError, match="layers_on_grid"):
        confirm.verify_5c_digest(confirm.EXPECTED_5C_SERVED_SHA256, 257)


def test_hf_job_command_respects_budget_timeout_and_isolation():
    cmd = confirm.job_command(bucket="johannn05/edgethink-runs", submit=False)
    assert "--dry-run" in cmd and "--detach" not in cmd
    assert "--namespace" not in cmd
    assert cmd[cmd.index("--name") + 1] == "edgethink-21b1-confirm"
    assert cmd[cmd.index("--flavor") + 1] == "rtx-pro-6000"
    assert cmd[cmd.index("--timeout") + 1] == "38m"
    secs = jobs.parse_duration(cmd[cmd.index("--timeout") + 1])
    assert secs * vllm_jobs.DOLLARS_PER_HOUR["rtx-pro-6000"] / 3600 < 2.00

    cmd_sub = confirm.job_command(bucket="johannn05/edgethink-runs", submit=True)
    assert "--detach" in cmd_sub and "--dry-run" not in cmd_sub
    assert "w3_asym_confirm_21b1.py run --plan" in cmd_sub[-1]


def test_serve_three_seeds_cleans_tmp_even_on_prep_or_serve_failure(tmp_path):
    cand_dir = tmp_path / "confirm_21b1" / "5c"
    cand_dir.mkdir(parents=True)
    (cand_dir / "model.safetensors").write_bytes(b"fake")
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    (src_dir / "dummy").write_bytes(b"x")
    plan = confirm.build_plan()
    plan["candidate_dir"] = str(cand_dir)

    # Case 1: prep fails -> must not serve, must still delete cand_dir & src_dir.
    called_serve = []
    res = confirm.serve_three_seeds(
        plan,
        output_mount=tmp_path / "out",
        work=tmp_path / "work",
        source_root=src_dir,
        run_prep=lambda _: 1,
        serve_fn=lambda *a: called_serve.append(True) or {},
    )
    assert not res["passed"] and not called_serve and res["tmp_cleaned"] is True
    assert not cand_dir.exists() and not src_dir.exists()

    # Case 2: serve raises -> must still delete cand_dir in finally.
    cand_dir.mkdir(parents=True)
    (cand_dir / "model.safetensors").write_bytes(b"fake")

    def boom(*_args):
        raise RuntimeError("simulated server crash")

    res2 = confirm.serve_three_seeds(
        plan,
        output_mount=tmp_path / "out",
        work=tmp_path / "work2",
        source_root=src_dir,
        run_prep=lambda _: 0,
        serve_fn=boom,
    )
    assert not res2["passed"] and "simulated server crash" in res2["error"]
    assert res2["tmp_cleaned"] is True and not cand_dir.exists()


def test_paired_ratio_bootstrap_recomputes_pooled_tokens_per_correct_inside_resamples():
    # 10 problems; Arm is 50% accurate at 1000 tok/item -> 2000 tok/correct.
    # Base is 50% accurate at 2000 tok/item -> 4000 tok/correct (delta = -2000, rel = -50%).
    ids = [f"p{i}" for i in range(10)]
    arm_seed = {i: {"strict": idx < 5, "tokens": 1000} for idx, i in enumerate(ids)}
    base_seed = {i: {"strict": idx < 5, "tokens": 2000} for idx, i in enumerate(ids)}
    res = confirm.paired_bootstrap_tokens_per_correct([arm_seed, arm_seed, arm_seed], [base_seed], draws=500, seed=7)
    assert res["seeds"] == [3, 1]
    assert res["arm_pooled"] == pytest.approx(2000.0)
    assert res["base_pooled"] == pytest.approx(4000.0)
    assert res["difference"] == pytest.approx(-2000.0)
    assert res["relative"] == pytest.approx(-0.5)
    assert res["ci95"][0] <= res["difference"] <= res["ci95"][1]
    assert res["relative_ci95"][0] == pytest.approx(-0.5) and res["relative_ci95"][1] == pytest.approx(-0.5)

    # Paired rate bootstrap handles 3-seed vs 1-seed and detects deterministic +0.2 difference.
    arm_r = [{i: float(idx < 7) for idx, i in enumerate(ids)}] * 3
    base_r = [{i: float(idx < 5) for idx, i in enumerate(ids)}]
    rate = confirm.paired_bootstrap_rate(arm_r, base_r, draws=500, seed=7)
    assert rate["difference"] == pytest.approx(0.2)
    assert rate["arm_gt_base"] == 2 and rate["base_gt_arm"] == 0
    assert rate["ci95"][0] >= 0.0
