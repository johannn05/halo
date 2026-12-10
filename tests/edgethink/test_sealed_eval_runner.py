"""CPU unit tests for scripts/edgethink/sealed_eval_runner.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.edgethink import sealed_eval_runner as ser


def test_dry_run_reconciles_reserve_without_reading_sealed(capsys):
    rc = ser.main(["--arm", "all", "--dry-run"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "dry_run_zero_cost_zero_sealed_access"
    assert set(report["selected_arms"].keys()) == {"h3_qat_4", "stock_bf16", "google_w4_qat", "trained_w4_4"}
    rec = report["budget_reconciliation"]
    assert rec["reserve_usd"] == 16.0
    assert rec["cap_fits_reserve"] is True
    assert rec["cap_total_usd"] <= 16.0
    assert rec["expected_total_usd"] < rec["conservative_total_usd"] <= rec["cap_total_usd"]
    assert rec["shortfall_usd"] == 0.0
    # Verify tight retry margin warning is surfaced explicitly
    assert any("TIGHT_RETRY_MARGIN" in w for w in rec["warnings"])
    # Verify W4-4 is bucket_master_repack with pinned master and packed hashes
    w4 = report["selected_arms"]["trained_w4_4"]
    assert w4["source_kind"] == "bucket_master_repack"
    assert w4["expected_master_sha256"].startswith("acb4226f")
    assert w4["expected_safetensors_sha256"].startswith("370075de")


def test_reconcile_flags_shortfall_when_reserve_insufficient():
    rec = ser.reconcile_sealed_eval_budget(["h3_qat_4", "stock_bf16", "google_w4_qat", "trained_w4_4"], reserve_usd=10.0)
    assert rec["cap_fits_reserve"] is False
    assert rec["shortfall_usd"] > 0.0
    assert any("SHORTFALL" in w for w in rec["warnings"])


def test_load_sealed_refuses_without_sealed_ok(tmp_path):
    with pytest.raises(RuntimeError, match="requires explicit --sealed-ok"):
        ser.load_sealed_suites(sealed_ok=False, local_sealed_dir=tmp_path)


def test_checkpoint_digest_verification_passes_and_fails_loud(tmp_path):
    payload = b"edgethink-test-weights"
    st = tmp_path / "model.safetensors"
    st.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    arm = ser.SealedModelArm(
        arm_id="test_arm",
        display_name="Test",
        source_kind="hf_hub",
        repo_id="x/y",
        revision=None,
        expected_safetensors_sha256=digest,
        expected_safetensors_bytes=len(payload),
        expected_served_decoder_sha256=None,
        bucket_master_subpath=None,
        expected_master_sha256=None,
        repack_config=None,
        measured_cold_startup_min=1.0,
        expected_tok_per_s=1000.0,
        conservative_tok_per_s=900.0,
        expected_mean_tok=1000.0,
        conservative_mean_tok=1200.0,
        timeout_minutes=10,
        execution_order=1,
    )
    ok = ser.verify_checkpoint_digest(tmp_path, arm)
    assert ok["verified"] is True
    assert ok["model_safetensors_sha256"] == digest

    st.write_bytes(b"corrupted-different-size")
    with pytest.raises(ValueError, match="size"):
        ser.verify_checkpoint_digest(tmp_path, arm)


def test_run_arm_strict_and_relaxed_scoring_and_bootstrap():
    items = [
        {"id": "math500:1", "suite": "math500", "problem": "Compute 2+2.", "answer": "4"},
        {"id": "aime_2024:1", "suite": "aime_2024", "problem": "Compute 3+4.", "answer": "7"},
    ]

    def fake_post(url: str, body: dict) -> dict:
        assert url.endswith("/v1/completions")
        assert body["temperature"] == 1.0
        assert body["top_p"] == 0.95
        assert body["top_k"] == 64
        assert body["skip_special_tokens"] is False
        assert body["add_special_tokens"] is False
        if "2+2" in body["prompt"]:
            txt = "<|channel>thought\n2+2=4.<channel|>The answer is \\boxed{4}.<turn|>"
        else:
            # Unboxed correct answer -> strict False, relaxed True
            txt = "<|channel>thought\n3+4=7.<channel|>Therefore, the answer is 7.<turn|>"
        return {
            "choices": [{"text": txt, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 18},
        }

    arm = ser.SEALED_MODEL_ARMS["h3_qat_4"]
    rows = ser.run_arm_against_vllm(
        arm=arm,
        base_url="http://127.0.0.1:8000",
        served_model_name="h3_qat_4",
        items=items,
        seeds=[0, 1],
        max_tokens=6144,
        concurrency=2,
        post_fn=fake_post,
    )
    assert len(rows) == 4
    summary = ser.summarize_sealed_rows(rows)
    assert summary["overall_590"]["strict_correct"] == 2
    assert summary["overall_590"]["relaxed_correct"] == 4
    assert summary["overall_590"]["strict_accuracy"] == 0.5
    assert summary["overall_590"]["relaxed_accuracy"] == 1.0
    assert "math500" in summary["by_suite"]
    assert "aime_2024_2026_combined" in summary["by_suite"]

    # Paired bootstrap against all-wrong baseline
    base_rows = [{**r, "strict_correct": False, "relaxed_correct": False} for r in rows]
    boot = ser.paired_prompt_bootstrap(rows, base_rows, "strict_correct", n_resamples=500, seed=0)
    assert boot["delta_pp"] == 50.0
    assert boot["n_prompts"] == 2


def test_aggregate_completed_arms_holm_and_yaml_snippet(tmp_path):
    """Verify --aggregate-dir SHA check, Holm-Bonferroni correction, and Section 3 YAML generation."""
    import yaml

    def _write_arm(arm_id: str, math_ok: list[bool], aime_ok: list[bool]) -> None:
        adir = tmp_path / arm_id
        adir.mkdir()
        rows = []
        for s in (0, 1, 2):
            for idx, ok in enumerate(math_ok):
                rows.append({
                    "id": f"math500:{idx}",
                    "suite": "math500",
                    "arm_id": arm_id,
                    "seed": s,
                    "num_tokens": 500,
                    "strict_correct": ok,
                    "relaxed_correct": ok,
                    "valid_format": True,
                    "truncated": False,
                })
            for idx, ok in enumerate(aime_ok):
                rows.append({
                    "id": f"aime_2024:{idx}",
                    "suite": "aime_2024",
                    "arm_id": arm_id,
                    "seed": s,
                    "num_tokens": 800,
                    "strict_correct": ok,
                    "relaxed_correct": True,
                    "valid_format": True,
                    "truncated": False,
                })
        cpath = adir / "completions.jsonl"
        cpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        summ = {
            "arm_id": arm_id,
            "completions_sha256": ser.sha256_file(cpath),
            "digest_verification": {"verified": True},
        }
        (adir / "summary.json").write_text(json.dumps(summ), encoding="utf-8")

    _write_arm("h3_qat_4", [True, True, True, True, False], [True, True, False])
    _write_arm("stock_bf16", [True, True, False, False, False], [True, False, False])
    _write_arm("google_w4_qat", [True, False, False, False, False], [False, False, False])

    # Confirm Holm monotonicity helper directly
    adj = ser.holm_bonferroni_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == {"a": 0.03, "c": 0.06, "b": 0.06}

    agg = ser.aggregate_completed_arms(tmp_path, n_resamples=400, seed=0, write_outputs=True)
    assert agg["arms_present"] == ["h3_qat_4", "stock_bf16", "google_w4_qat"]
    assert agg["arms_missing"] == ["trained_w4_4"]
    assert "h3_qat_4_vs_stock_bf16::overall_590" in agg["paired_contrasts_strict_holm"]
    c_main = agg["paired_contrasts_strict_holm"]["h3_qat_4_vs_stock_bf16::overall_590"]
    assert c_main["delta_pp"] > 0
    assert c_main["p_holm"] >= c_main["p_two_sided"]

    # YAML snippet must parse cleanly and match submission.yaml Section 3 keys
    parsed = yaml.safe_load((tmp_path / "submission_result_snippet.yaml").read_text(encoding="utf-8"))
    assert "result" in parsed
    assert parsed["result"]["repeats"] == 3
    assert parsed["result"]["value"] > parsed["result"]["baseline"]
    assert len(parsed["result"]["points"]) >= 3

    # Tampered completions.jsonl must fail loud!
    (tmp_path / "h3_qat_4" / "completions.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ser.aggregate_completed_arms(tmp_path, n_resamples=100, write_outputs=False)


def test_stage_w4_4_uses_exact_overlay_source_and_deploy_bench_cli_flags(tmp_path):
    """Verify W4-4 repack calls overlay_source(train_dir, work_dir) and deploy_bench_22f pack --out-dir --out."""
    bucket = tmp_path / "bucket"
    train_dir = bucket / "conv_w4_23" / "train"
    train_dir.mkdir(parents=True)
    master_bytes = b"dummy-w4-4-master"
    master_file = train_dir / "decoder_master.safetensors"
    master_file.write_bytes(master_bytes)
    master_sha = hashlib.sha256(master_bytes).hexdigest()

    packed_bytes = b"dummy-w4-4-packed"
    packed_sha = hashlib.sha256(packed_bytes).hexdigest()
    served_sha = "ef0cd7f83ebb8d39079aeac6f13f9ac845f2c4df0b630a5735b5a9044a5256ad"

    test_arm = ser.SealedModelArm(
        arm_id="trained_w4_4",
        display_name="W4-4 Test",
        source_kind="bucket_master_repack",
        repo_id="google/gemma-4-E4B-it",
        revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        expected_safetensors_sha256=packed_sha,
        expected_safetensors_bytes=len(packed_bytes),
        expected_served_decoder_sha256=served_sha,
        bucket_master_subpath="conv_w4_23/train/decoder_master.safetensors",
        expected_master_sha256=master_sha,
        repack_config="conv_w4_marlin_ple_int4",
        measured_cold_startup_min=5.0,
        expected_tok_per_s=2200.0,
        conservative_tok_per_s=1850.0,
        expected_mean_tok=2600.0,
        conservative_mean_tok=3600.0,
        timeout_minutes=75,
        execution_order=4,
    )

    seen_calls: dict[str, object] = {}

    def fake_overlay(tdir: Path, wdir: Path) -> tuple[Path, dict]:
        seen_calls["overlay"] = (tdir, wdir)
        src = wdir / "source"
        src.mkdir(parents=True, exist_ok=True)
        return src, {"passed": True, "final_snap_sha256": served_sha}

    def fake_run(cmd: list[str], check: bool = False) -> None:
        assert check is True
        seen_calls["cmd"] = cmd
        out_dir_idx = cmd.index("--out-dir")
        out_json_idx = cmd.index("--out")
        pdir = Path(cmd[out_dir_idx + 1])
        pjson = Path(cmd[out_json_idx + 1])
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "model.safetensors").write_bytes(packed_bytes)
        pjson.write_text(json.dumps({"served_decoder_linear_sha256": served_sha}), encoding="utf-8")

    work = tmp_path / "work"
    result_dir = ser.stage_w4_4_packed_checkpoint(
        bucket_mount=bucket,
        work_dir=work,
        arm=test_arm,
        overlay_fn=fake_overlay,
        run_fn=fake_run,
    )
    assert result_dir == work / "w4_4_packed"
    assert seen_calls["overlay"] == (train_dir, work)
    cmd = seen_calls["cmd"]
    assert isinstance(cmd, list)
    assert "pack" in cmd and "--config" in cmd and "conv_w4_marlin_ple_int4" in cmd
    assert "--out-dir" in cmd and "--out" in cmd
    # Temporary BF16 overlay source must be cleaned up to save disk space!
    assert not (work / "source").exists()


def test_run_arm_sanitizes_request_errors_without_leaking_prompt_or_answer(capsys):
    secret_prompt = "SECRET_SEALED_PROMPT_XYZ_999"
    secret_answer = "SECRET_SEALED_ANSWER_888"
    items = [{"id": "math500:0", "suite": "math500", "problem": secret_prompt, "answer": secret_answer}]

    def failing_post(url: str, body: dict) -> dict:
        raise TimeoutError(f"backend failed on {body['prompt']} expected {secret_answer}")

    rows = ser.run_arm_against_vllm(
        arm=ser.SEALED_MODEL_ARMS["h3_qat_4"],
        base_url="http://127.0.0.1:8000",
        served_model_name="h3_qat_4",
        items=items,
        seeds=[0],
        concurrency=1,
        post_fn=failing_post,
    )
    out = capsys.readouterr().out
    assert secret_prompt not in out
    assert secret_answer not in out
    assert len(rows) == 1
    assert rows[0]["finish_reason"] == "request_error"
    assert rows[0]["request_error_type"] == "TimeoutError"
    row_json = json.dumps(rows[0])
    assert secret_prompt not in row_json
    assert secret_answer not in row_json


def test_build_hf_job_command_enforces_attempts_1_and_publish_dir():
    plan = ser.build_hf_job_command_for_arm("trained_w4_4", submit=True)
    argv = plan["hf_jobs_argv"]
    assert argv[:4] == ["hf", "jobs", "run", "--detach"]
    assert "--attempts" in argv and argv[argv.index("--attempts") + 1] == "1"
    assert "--secrets" in argv and argv[argv.index("--secrets") + 1] == "HF_TOKEN"
    assert "-v" in argv and argv[argv.index("-v") + 1] == "hf://buckets/johannn05/edgethink-runs:/outputs"
    assert "--" in argv
    assert "--publish-dir /outputs/sealed_eval_final_20261210" in plan["inner_command"]
    assert "--out-dir /tmp/edgethink_sealed_eval" in plan["inner_command"]


def test_normalize_row_preserves_raw_problem_for_prompt_set_sha256_parity():
    raw_text = "Find $x$ such that $x + 1 = 3$.\n"
    norm = ser._normalize_row("aime_2024", {"problem_idx": 0, "problem": raw_text, "answer": 2}, 0)
    assert norm["id"] == "aime_2024:0"
    assert norm["problem"] == raw_text.strip()
    assert norm["_raw_problem"] == raw_text
    assert ser._prompt_set_sha256([norm["_raw_problem"]]) == ser._prompt_set_sha256([raw_text])
    assert ser._prompt_set_sha256([norm["_raw_problem"]]) != ser._prompt_set_sha256([norm["problem"]])


