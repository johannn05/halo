"""CPU tests of Google's W4 QAT comparator: the official file served unchanged on the H3-QAT-4 seed-0 protocol."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import deploy_bench_22f as bench  # noqa: E402
import h3_affine_23 as wave_c  # noqa: E402
from tests.edgethink.test_deploy_bench_22f import _run_plan  # noqa: E402

pytestmark = pytest.mark.cpu
TARGET = "google_qat_w4a16"
SEED0_SHA256 = "138ca5da059a5c8d07c610a4488ab3b941a560e0e32e626f2106da8c08702eb7"


def test_target_is_the_pinned_hub_release_with_nothing_packed_or_requantized():
    target = bench.TARGETS[TARGET]
    assert target == bench.Target(hub="google_qat")
    assert target.decoder is None and target.ple is None
    assert bench.GOOGLE_QAT_ID == "google/gemma-4-E4B-it-qat-w4a16-ct"
    assert bench.GOOGLE_QAT_REVISION == "6cd26aaa2357fb2bad8c51699a7558a4d1a965bb"
    plan = bench.build_plan("google_qat", bench.job_steps("google_qat"), [], "30m")
    assert plan["sources"]["google_qat"] == {
        "repo_id": "google/gemma-4-E4B-it-qat-w4a16-ct", "revision": "6cd26aaa2357fb2bad8c51699a7558a4d1a965bb",
    }  # fmt: skip
    assert all(step["packed"] is None and not step["parity"] and step["parity_refs"] == [] for step in plan["steps"])
    assert TARGET not in wave_c.TARGETS and TARGET not in wave_c.QAT_TARGETS


def test_jobs_mirror_the_h3_qat_seed0_protocol_and_stay_under_the_cap():
    full, serving = bench.JOBS["google_qat"], bench.JOBS["google_qat_bench"]
    assert full.steps == (bench.Step(TARGET, probe=True, evals=("seed0",), bench="plain"),)
    assert serving.steps == (bench.Step(TARGET, probe=True, bench="plain"),)
    for spec in (full, serving):
        assert spec.optional and not spec.staged and spec.expected_minutes < spec.timeout_minutes
        assert spec.steps[0].bench_concurrency == (1, 32) == bench.SERVING_CONCURRENCIES
        assert bench.cost_ceiling(spec.timeout_minutes) <= bench.GOOGLE_QAT_CAP_DOLLARS == 1.50
    assert not {row["job"] for row in bench.job_table("user/bucket")} & set(bench.GOOGLE_QAT_JOBS)
    plan = bench.build_plan("google_qat", full.steps, [], "30m")
    assert plan["concurrency"] == 96 and plan["budget_seconds"] == 1800
    assert plan["requests"] == {"seed0": "/tmp/22f_io/requests_seed0.jsonl"}
    assert plan["serving"]["plain"] == "/tmp/22f_io/serving_requests.jsonl"


def test_the_job_uploads_the_frozen_seed0_queue_and_serving_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    real_req_manifest = bench.LOG_DIR / bench.REQUESTS_MANIFEST
    real_srv_manifest = bench.LOG_DIR / bench.SERVING_MANIFEST
    if real_req_manifest.is_file() and real_srv_manifest.is_file():
        files = bench.frozen_inputs(["seed0"])
        assert bench.c1.file_sha256(files["requests_seed0.jsonl"]) == SEED0_SHA256
        manifest = json.loads(real_srv_manifest.read_text(encoding="utf-8"))
        assert bench.c1.file_sha256(files["serving_requests.jsonl"]) == manifest["prompt_set"]["plain"]["sha256"]
        return

    # Clean-clone public-safe synthetic fixture exercising the exact frozen_inputs() manifest & SHA-256 checks
    log_dir = tmp_path / "logs_22f"
    log_dir.mkdir(parents=True)
    req_file = tmp_path / "requests_seed0.jsonl"
    req_file.write_text('{"id":"dev_math::synth-0","prompt":"Compute 3+4.","seed":0}\n', encoding="utf-8")
    plain_srv = tmp_path / "serving_plain.jsonl"
    plain_srv.write_text('{"id":"dev_math::synth-0","prompt":"Compute 3+4.","seed":0}\n', encoding="utf-8")
    conc_srv = tmp_path / "serving_concise.jsonl"
    conc_srv.write_text('{"id":"dev_math::synth-0","prompt":"Compute 3+4 concisely.","seed":0}\n', encoding="utf-8")
    req_sha = bench.c1.file_sha256(req_file)
    plain_sha = bench.c1.file_sha256(plain_srv)
    conc_sha = bench.c1.file_sha256(conc_srv)
    (log_dir / bench.REQUESTS_MANIFEST).write_text(
        json.dumps({"seeds": {"0": {"path": str(req_file), "sha256": req_sha}}}),
        encoding="utf-8",
    )
    (log_dir / bench.SERVING_MANIFEST).write_text(
        json.dumps(
            {
                "prompt_set": {
                    "plain": {"path": str(plain_srv), "sha256": plain_sha},
                    "concise": {"path": str(conc_srv), "sha256": conc_sha},
                }
            }
        ),
        encoding="utf-8",
    )
    files = bench.frozen_inputs(["seed0"], log_dir=log_dir)
    assert bench.c1.file_sha256(files["requests_seed0.jsonl"]) == req_sha
    assert bench.c1.file_sha256(files["serving_requests.jsonl"]) == plain_sha


def test_job_command_runs_the_unmodified_image_on_the_same_flavor_under_its_cap():
    command = bench.build_hf_job_command(bucket="user/bucket", job="google_qat", timeout="30m")
    assert command[command.index("--flavor") + 1] == "rtx-pro-6000"
    assert command[command.index("--") - 1] == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
    assert "--publish-dir /outputs/deploy_22f/google_qat" in command[-1]
    with pytest.raises(ValueError, match="over the 30m cap"):
        bench.build_hf_job_command(bucket="user/bucket", job="google_qat", timeout="31m")
    with pytest.raises(ValueError, match="over the 20m cap"):
        bench.build_hf_job_command(bucket="user/bucket", job="google_qat_bench", timeout="21m")


@pytest.mark.parametrize(
    ("job", "evals"), [("google_qat", [("eval", f"{TARGET}_seed0", 96)]), ("google_qat_bench", [])]
)
def test_run_job_downloads_probes_and_serves_the_release_without_packing(tmp_path, monkeypatch, job, evals):
    plan = bench.build_plan(job, bench.job_steps(job), [], f"{bench.JOBS[job].timeout_minutes}m")
    code, report, parts = _run_plan(tmp_path, monkeypatch, plan)
    assert code == 0 and report["steps"][0]["verdict"] == "COMPLETED"
    assert parts == [
        ("source", "google_qat"), ("probe", "combined_deploy_21c3.py"), *evals, ("bench", f"{TARGET}_plain", (1, 32)),
    ]  # fmt: skip
    gate = report["steps"][0]["gate"]
    assert gate["passed"] and gate["inspect_only"] and gate["weights_gib"] == 7.2


def test_seeds12_job_evaluates_the_other_frozen_seeds_without_probe_or_bench_under_the_cap():
    spec = bench.JOBS["google_qat_seeds12"]
    assert spec.steps == (bench.Step(TARGET, probe=False, evals=("seed1", "seed2")),)
    assert spec.optional and spec.expected_minutes < spec.timeout_minutes
    assert bench.cost_ceiling(spec.timeout_minutes) <= 1.06
    plan = bench.build_plan("google_qat_seeds12", spec.steps, [], f"{spec.timeout_minutes}m")
    assert set(plan["requests"]) == {"seed0", "seed1", "seed2"}
    assert "google_qat_seeds12" in bench.GOOGLE_QAT_JOBS
