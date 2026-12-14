"""CPU unit tests for EAC scientific follow-up, confounder decomposition, and storage-safe deploy hook."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import eac_offline_audit as eac  # noqa: E402
import eac_scientific_followup as ef  # noqa: E402
import h3_affine_23 as wave_c  # noqa: E402


def _traj(iid: str, seed: int, n_tok: int, correct: bool, *, truncated: bool = False, boxed: bool = True) -> eac.TrajectoryRecord:
    return eac.TrajectoryRecord(
        item_id=iid, model_key="m", seed=seed, domain="dev_math", subject="math",
        prompt_tokens=100, num_tokens=n_tok, truncated=truncated, text="x",
        token_ids=list(range(n_tok)), gold_free_norm="42", gold_free_raw="42",
        gold_free_source="boxed" if boxed else "unboxed_closing",
        has_boxed=boxed, compliant=not truncated, thought_closed=not truncated,
        degenerate_loop=False, rep_8gram_ratio=0.0, strict_correct=correct and boxed, relaxed_correct=correct,
    )


def test_within_problem_brevity_subset_separates_truncation_confounder() -> None:
    # 10 items where wrong trajectories are truncated (8192) and 10 clean items where shorter is STILL right
    trajs = {}
    for i in range(10):
        trajs[f"trunc_{i}"] = [_traj(f"trunc_{i}", 0, 1200, True), _traj(f"trunc_{i}", 1, 8192, False, truncated=True), _traj(f"trunc_{i}", 2, 8192, False, truncated=True)]
        trajs[f"clean_{i}"] = [_traj(f"clean_{i}", 0, 1000, True), _traj(f"clean_{i}", 1, 2500, False), _traj(f"clean_{i}", 2, 3000, False)]

    all_res = ef.within_problem_brevity_subset(trajs)
    clean_res = ef.within_problem_brevity_subset(trajs, filter_fn=lambda ts, _: all(not t.truncated for t in ts))
    assert all_res["discordant_n"] == 20 and all_res["within_problem_shortest_lift_pp"] > 60.0
    assert clean_res["discordant_n"] == 10 and clean_res["within_problem_shortest_lift_pp"] > 60.0
    assert clean_res["mean_tok_correct_minus_wrong"] < -1000.0


def test_conditional_fixed_effects_logit_recovers_negative_length_signal() -> None:
    trajs = {}
    for i in range(16):
        trajs[f"p_{i}"] = [
            _traj(f"p_{i}", 0, 900 + 20 * i, True),
            _traj(f"p_{i}", 1, 2800 + 30 * i, False),
            _traj(f"p_{i}", 2, 3200 + 40 * i, False),
        ]
    reg = ef.conditional_within_problem_regression(trajs)
    assert reg["discordant_problems"] == 16
    assert reg["coefficients"]["log_tokens"]["coef"] < 0.0
    assert reg["coefficients"]["log_tokens"]["significant_nonzero"] is True


def test_remove_verified_archived_bucket_master_fails_closed_on_bad_sha(monkeypatch) -> None:
    good_sha = "a" * 64
    bad_sha = "b" * 64
    rec: dict = {}
    assert wave_c.remove_verified_archived_bucket_master(f"u/b:path/m.safetensors:{good_sha}", bad_sha, rec) is False
    assert rec["removed"] is False and "sha" in rec["error"]

    # Invalid format fails closed
    rec2: dict = {}
    assert wave_c.remove_verified_archived_bucket_master("malformed_spec", good_sha, rec2) is False
    assert rec2["removed"] is False

    # Matching SHA calls `hf buckets rm -y`
    calls = []
    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        m = MagicMock()
        m.returncode = 0
        return m

    monkeypatch.setattr(wave_c.subprocess, "run", fake_run)
    rec3: dict = {}
    assert wave_c.remove_verified_archived_bucket_master(f"u/b:wave_g_23/g0_cur1/train/decoder_master.safetensors:{good_sha}", good_sha, rec3) is True
    assert rec3["removed"] is True and rec3["method"] == "hf_cli"
    assert calls == [["hf", "buckets", "rm", "-y", "hf://buckets/u/b/wave_g_23/g0_cur1/train/decoder_master.safetensors"]]
