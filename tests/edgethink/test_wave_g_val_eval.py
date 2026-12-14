"""CPU tests for the Wave G validation_160_v2 evaluation planner and transfer-gate scorer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave_g_val_eval as val_eval  # noqa: E402


def _synthetic_pool():
    items, requests = [], []
    for i in range(160):
        stratum = "math" if i < 80 else "stem"
        domain = "math" if i < 80 else ("chemistry" if i < 121 else ("physics" if i < 156 else "engineering"))
        items.append({"id": f"v2/{i:03d}", "stratum": stratum, "domain": domain, "answer_type": "math", "gold": "42"})
        requests.append({
            "id": f"v2/{i:03d}",
            "max_tokens": 6144 if stratum == "math" else 4096,
            "prompt": f"Solve {i}",
            "prompt_tokens": 20,
            "seed": val_eval.SEED_BASE + i,
            "thinking": True,
        })
    return items, requests


def test_require_validation_pool_validates_counts_caps_and_seeds():
    items, requests = _synthetic_pool()
    strata = val_eval.require_validation_pool(items, requests)
    assert strata == {"math": 80, "stem": 80}

    bad_seed = [dict(r) for r in requests]
    bad_seed[5]["seed"] = 123
    with pytest.raises(ValueError, match="seed"):
        val_eval.require_validation_pool(items, bad_seed)

    bad_cap = [dict(r) for r in requests]
    bad_cap[0]["max_tokens"] = 4096
    with pytest.raises(ValueError, match="max_tokens"):
        val_eval.require_validation_pool(items, bad_cap)


def test_job_bundle_builds_for_incumbent_and_g1_and_enforces_cap():
    tag_inc, train_inc, pub_inc = val_eval.resolve_target(arm="incumbent")
    assert tag_inc == "h3_qat_4_incumbent"
    assert train_inc.endswith("h3_qat_23/train")
    b_inc = val_eval.job_bundle(
        tag=tag_inc,
        train_remote=train_inc,
        publish_remote=pub_inc,
        requests_sha256="a" * 64,
        items_sha256="b" * 64,
    )
    assert b_inc.flavor == "rtx-pro-6000"
    assert b_inc.cap_dollars == 0.75
    assert val_eval.worst_case_dollars(b_inc.timeout_minutes) <= b_inc.cap_dollars

    tag_g1, train_g1, pub_g1 = val_eval.resolve_target(
        recipe=REPO_ROOT / "configs" / "edgethink" / "wave_g_g1_curated.yaml"
    )
    assert tag_g1 == "g1_cur1"
    assert train_g1 == "wave_g_23/g1_cur1/train"
    assert pub_g1 == "wave_g_23/g1_cur1/validation_160_v2"

    with pytest.raises(ValueError, match="exceeds cap"):
        val_eval.job_bundle(
            tag=tag_inc,
            train_remote=train_inc,
            publish_remote=pub_inc,
            requests_sha256="a" * 64,
            items_sha256="b" * 64,
            timeout_minutes=20,
            cap_dollars=0.75,
        )


def test_transfer_gate_evaluates_overall_stratum_and_g0_rules():
    inc = {"correct": 90, "failed_requests": 0, "by_stratum": {"math": {"n": 80, "correct": 45}, "stem": {"n": 80, "correct": 45}}}
    cand_pass = {"correct": 93, "failed_requests": 0, "by_stratum": {"math": {"n": 80, "correct": 44}, "stem": {"n": 80, "correct": 49}}}
    g0_ok = {"correct": 92, "failed_requests": 0, "by_stratum": {"math": {"n": 80, "correct": 46}, "stem": {"n": 80, "correct": 46}}}
    g0_better = {"correct": 95, "failed_requests": 0, "by_stratum": {"math": {"n": 80, "correct": 47}, "stem": {"n": 80, "correct": 48}}}

    res = val_eval.evaluate_transfer_gate(inc, cand_pass, g0=g0_ok)
    assert res["passed"] is True
    assert res["overall_diff_vs_incumbent"] == 3
    assert res["overall_diff_vs_g0"] == 1

    # Fails if G0 beats candidate
    assert val_eval.evaluate_transfer_gate(inc, cand_pass, g0=g0_better)["passed"] is False

    # Fails if one stratum drops by 3 even when overall gains +3
    cand_drop = {"correct": 93, "failed_requests": 0, "by_stratum": {"math": {"n": 80, "correct": 42}, "stem": {"n": 80, "correct": 51}}}
    assert val_eval.evaluate_transfer_gate(inc, cand_drop)["passed"] is False


@pytest.mark.skipif(not val_eval.DEFAULT_ITEMS.is_file(), reason="local validation_160_v2 not present")
def test_local_validation_160_v2_dry_run_plan_succeeds(capsys):
    rc = val_eval.main(["plan", "--arm", "incumbent", "--spent-dollars", "0.0"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["submitted"] is False
    assert out["strata"] == {"math": 80, "stem": 80}
    assert out["worst_case_dollars"] <= 0.75
    assert f"--expected-decoder-sha256 {val_eval.INCUMBENT_DECODER_SHA256}" in out["command"]
    assert f"--expected-model-sha256 {val_eval.INCUMBENT_MODEL_SHA256}" in out["command"]

    rc_g1 = val_eval.main([
        "plan", "--recipe", "configs/edgethink/wave_g_g1_curated.yaml", "--spent-dollars", "0.0"
    ])
    assert rc_g1 == 0
    out_g1 = json.loads(capsys.readouterr().out)
    assert out_g1["submitted"] is False
    assert out_g1["target_tag"] == "g1_cur1"
    assert "--expected-decoder-sha256" not in out_g1["command"]
    assert "--expected-model-sha256" not in out_g1["command"]


def test_job_bundle_packed_repo_requires_sha256_and_propagates_flags():
    with pytest.raises(ValueError, match="expected-model-sha256"):
        val_eval.job_bundle(
            tag="g0_cur1",
            train_remote="wave_g_23/g0_cur1/train",
            publish_remote="wave_g_23/g0_cur1/validation_160_v2",
            requests_sha256="a" * 64,
            items_sha256="b" * 64,
            packed_repo_id="johannn05/edgethink-g0-cur1-packed",
        )
    bundle = val_eval.job_bundle(
        tag="g0_cur1",
        train_remote="wave_g_23/g0_cur1/train",
        publish_remote="wave_g_23/g0_cur1/validation_160_v2",
        requests_sha256="a" * 64,
        items_sha256="b" * 64,
        packed_repo_id="johannn05/edgethink-g0-cur1-packed",
        expected_model_sha256="c" * 64,
    )
    assert "--packed-repo-id johannn05/edgethink-g0-cur1-packed" in bundle.shell
    assert f"--expected-model-sha256 {'c' * 64}" in bundle.shell

