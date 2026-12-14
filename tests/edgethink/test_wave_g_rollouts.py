"""Wave G Phase 1 rollouts: routing, attempt rows, registered limits and the cap."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "edgethink"))

import hf_jobs_bundle as bundles  # noqa: E402
import wave_g_rollouts as rollouts  # noqa: E402


def _g(correct, complete=True, extracted="1"):
    return {"correct": correct, "complete": complete, "extracted": extracted}


@pytest.mark.parametrize(
    ("attempts", "decision"),
    [
        ([_g(True), _g(True)], "done"),
        ([_g(True), _g(False, extracted="2")], "expand"),
        ([_g(False, complete=False, extracted=None), _g(False, extracted="2")], "expand"),
        ([_g(False, extracted="2"), _g(False, extracted="3")], "expand"),
        ([_g(False, extracted=None), _g(False, extracted="3")], "expand"),
        ([_g(False, extracted="2"), _g(False, extracted="2")], "teacher"),
    ],
)
def test_route_follows_the_registered_rule(attempts, decision):
    assert rollouts.route(attempts) == decision


def test_attempt_rows_give_each_attempt_its_own_id_and_seed():
    rows = rollouts.attempt_rows({"id": "q1", "seed": 7, "max_tokens": 4096, "prompt": "p"}, range(2, 4))
    assert [r["id"] for r in rows] == ["q1#a2", "q1#a3"]
    assert [r["seed"] for r in rows] == [7 + 2 * rollouts.SEED_STRIDE, 7 + 3 * rollouts.SEED_STRIDE]
    assert all(r["question_id"] == "q1" and r["max_tokens"] == 4096 and r["prompt"] == "p" for r in rows)


def _pool(n_stem=2, n_math=2):
    items = [{"id": f"s{i}", "stratum": "stem"} for i in range(n_stem)] + [
        {"id": f"m{i}", "stratum": "math"} for i in range(n_math)
    ]
    requests = [{"id": it["id"], "max_tokens": rollouts.MAX_TOKENS[it["stratum"]]} for it in items]
    return items, requests


def test_require_pool_counts_strata_and_refuses_mismatches():
    items, requests = _pool()
    assert rollouts.require_pool(items, requests) == {"stem": 2, "math": 2}
    with pytest.raises(ValueError):
        rollouts.require_pool(items, requests[:-1])
    bad = [dict(requests[0], max_tokens=8192), *requests[1:]]
    with pytest.raises(ValueError, match="max_tokens"):
        rollouts.require_pool(items, bad)


def test_require_pool_refuses_more_than_the_registered_questions():
    items, requests = _pool(n_stem=rollouts.LIMITS["questions"] + 1, n_math=0)
    with pytest.raises(ValueError, match="registered"):
        rollouts.require_pool(items, requests)


def test_diagnostic_takes_math_with_four_wrong_attempts_first_by_id_up_to_the_limit():
    items = {f"m{i:02d}": {"stratum": "math"} for i in range(25)} | {"s0": {"stratum": "stem"}}
    graded = {qid: [_g(False)] * 4 for qid in items}
    graded["m00"] = [_g(False)] * 3 + [_g(True)]
    graded["m01"] = [_g(False)] * 2
    chosen = rollouts.diagnostic_questions(items, graded)
    assert len(chosen) == rollouts.LIMITS["diagnostic_questions"]
    assert chosen[0] == "m02" and "s0" not in chosen and "m00" not in chosen and "m01" not in chosen


def test_max_generated_tokens_are_the_registered_bound():
    bound = rollouts.max_generated_tokens({"stem": 90, "math": 90})
    assert bound["round1"] == 90 * 2 * 4096 + 90 * 2 * 6144
    assert bound["round2"] == bound["round1"]
    assert bound["diagnostic"] == 20 * 4 * 6144
    assert bound["total"] == bound["round1"] * 2 + bound["diagnostic"]


def test_job_worst_case_is_inside_the_phase_cap():
    assert rollouts.require_hard_cap(rollouts.LIMITS["timeout_minutes"]) <= rollouts.HF_CAP_DOLLARS
    with pytest.raises(ValueError):
        rollouts.require_hard_cap(rollouts.LIMITS["timeout_minutes"], spent_dollars=0.25)


def test_job_bundle_writes_to_its_own_namespace_with_both_hashes():
    bundle = rollouts.job_bundle("a" * 64, "b" * 64, "pilot1")
    assert bundle.remote == "wave_g_23/phase1/pilot1"
    assert "--requests-sha256 " + "a" * 64 in bundle.shell and "--items-sha256 " + "b" * 64 in bundle.shell
    assert bundles.worst_case_dollars(bundle) <= rollouts.HF_CAP_DOLLARS
    with pytest.raises(ValueError):
        rollouts.job_bundle("a" * 64, "b" * 64, "../x")


def test_fallback_repository_is_the_registered_private_one():
    assert rollouts.FALLBACK_REPO == "johannn05/edgethink-h3-qat-4-fallback"


def test_sha256sums_hash_every_file(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"abc")
    assert rollouts.sha256sums(tmp_path) == {
        "a.txt": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    }


def test_an_ungradable_attempt_routes_to_expansion_not_a_crash(monkeypatch):
    import wave_g_verify

    def broken(item, text):
        raise RuntimeError("grader stack missing")

    monkeypatch.setattr(wave_g_verify, "verify_answer", broken)
    graded = rollouts.grade_attempt({"id": "q", "stratum": "math"}, {"text": "x", "truncated": False})
    assert graded["correct"] is False and graded["extracted"] is None and "grader error" in graded["reason"]
    assert rollouts.route([graded, graded]) == "expand"


def test_pilot2_profile_is_inside_its_own_cap_and_namespace_with_the_sandbox_secret_by_name():
    profile = rollouts.PROFILES["pilot2"]
    assert profile.cap_dollars == 1.00 and not profile.upload_fallback and profile.sandbox_smoke
    bundle = rollouts.job_bundle("a" * 64, "b" * 64, "pilot2", "pilot2")
    assert bundle.remote == "wave_g_23/phase1b/pilot2" and "--profile pilot2" in bundle.shell
    assert bundles.worst_case_dollars(bundle) <= 1.00
    command = bundles.job_command(bundle, "user/bucket")
    assert command.count("--secrets") == 2 and "BASETEN_API_KEY" in command and "HF_TOKEN" in command
    assert not any("=" in part and "BASETEN" in part for part in command)


def test_pilot1_profile_is_unchanged():
    profile = rollouts.PROFILES["pilot1"]
    assert profile.cap_dollars == 1.80 and profile.remote_root == "wave_g_23/phase1" and profile.upload_fallback
    assert dict(profile.limits) == {"questions": 180, "round1_attempts": 2, "round2_attempts": 2,
                                    "diagnostic_questions": 20, "diagnostic_attempts": 4, "timeout_minutes": 35,
                                    "shutdown_buffer_seconds": 120}
    command = bundles.job_command(rollouts.job_bundle("a" * 64, "b" * 64, "pilot1"), "user/bucket")
    assert command.count("--secrets") == 1


def test_sandbox_program_compares_numbers_as_data():
    namespace: dict = {}
    import io
    import contextlib
    import json as _json
    stdin = io.StringIO(_json.dumps([[1.0, 1.005, 0.01], [2.0, 1.0, 0.01]]))
    out = io.StringIO()
    old = sys.stdin
    sys.stdin = stdin
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(rollouts.SANDBOX_VERIFIER, "verifier", "exec"), namespace)  # the fixed trusted program
    finally:
        sys.stdin = old
    assert _json.loads(out.getvalue()) == [True, False]
