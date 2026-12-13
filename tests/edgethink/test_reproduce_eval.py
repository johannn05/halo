"""CPU unit tests for scripts/edgethink/reproduce_eval.py and run_repro_eval_smoke.py."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import reproduce_eval as repro  # noqa: E402


def _make_mock_vllm_server():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            elif self.path == "/v1/models":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"data": [{"id": "mock-edgethink"}]}).encode("utf-8"))
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_text = body["messages"][-1]["content"]
            ans = "4" if "2+2" in user_text else "99"
            reply = {
                "choices": [{
                    "message": {
                        "reasoning": "Simple check.",
                        "content": f"Therefore, \\boxed{{{ans}}}.",
                    },
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 25, "completion_tokens": 12},
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode("utf-8"))

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_out_dir_and_report_to_and_sealed_guards(tmp_path):
    # Refuse outputs inside repo checkout tree
    with pytest.raises(ValueError, match="inside the repository tree"):
        repro.validate_out_dir(REPO_ROOT / "tmp_bad_out")

    # Allow outputs outside repo tree (tmp_path)
    assert repro.validate_out_dir(tmp_path / "eval_out") == (tmp_path / "eval_out").resolve()

    # Refuse sealed reference/ directory
    with pytest.raises(ValueError, match="sealed directory"):
        repro.validate_eval_file(REPO_ROOT / "reference" / "datasets" / "splits" / "dev_math.jsonl")

    # Refuse non-none --report_to
    eval_file = tmp_path / "e.jsonl"
    eval_file.write_text(json.dumps({"id": "m1", "problem": "Compute 2+2.", "answer": "4"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="--report_to must be 'none'"):
        repro.main([
            "--model", "dummy",
            "--eval-file", str(eval_file),
            "--out-dir", str(tmp_path / "out"),
            "--report_to", "wandb",
        ])


def test_external_vllm_server_url_mode_end_to_end(tmp_path, monkeypatch):
    server, url = _make_mock_vllm_server()
    try:
        eval_file = tmp_path / "eval.jsonl"
        rows = [
            {"id": "q1", "problem": "What is 2+2?", "answer": "4", "answer_type": "math"},
            {"id": "q2", "problem": "What is 3+3?", "answer": "6", "answer_type": "math"},
        ]
        eval_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        out_dir = tmp_path / "ext_out"
        monkeypatch.setenv("VLLM_SERVER_URL", url)
        rc = repro.main([
            "--model", "google/gemma-4-E4B-it",
            "--eval-file", str(eval_file),
            "--out-dir", str(out_dir),
            "--seed", "0",
            "--report_to=none",
        ])
        assert rc == 0
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["report_to"] == "none"
        res = summary["results"]["model"]
        assert res["server_mode"] == "external_vllm_server_url"
        assert res["served_model_name"] == "mock-edgethink"
        assert res["n_gradable"] == 2
        assert res["strict_correct"] == 1
        assert res["strict_accuracy"] == 0.5
        assert (out_dir / "predictions_model.jsonl").is_file()
    finally:
        server.shutdown()


def test_local_vllm_serve_orchestration_and_teardown(tmp_path):
    server, url = _make_mock_vllm_server()
    port = server.server_address[1]
    started_cmds: list[list[str]] = []
    stopped: list[bool] = []

    class _FakeProc:
        def poll(self):
            return None

    def _fake_start(model, *, revision, port, served_model_name, max_model_len, gpu_memory_utilization, log_path, reasoning_parser):
        started_cmds.append(
            repro.build_local_vllm_serve_command(
                model,
                revision=revision,
                port=port,
                served_model_name=served_model_name,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                reasoning_parser=reasoning_parser,
            )
        )
        return _FakeProc()

    def _fake_stop(proc):
        if proc is not None:
            stopped.append(True)

    try:
        items = [{"id": "q1", "problem": "What is 2+2?", "answer": "4", "answer_type": "math"}]
        out_dir = tmp_path / "local_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        res = repro.evaluate_one_model(
            label="trained",
            model="dummy/model",
            revision=None,
            items=items,
            out_dir=out_dir,
            server_url=None,
            served_model_name="edgethink-local",
            port=port,
            max_model_len=16384,
            gpu_memory_utilization=0.85,
            seed=0,
            max_tokens=512,
            concurrency=1,
            reasoning_parser="gemma4",
            start_server_fn=_fake_start,
            stop_server_fn=_fake_stop,
        )
        assert res["server_mode"] == "local_vllm_serve"
        assert res["strict_correct"] == 1
        assert len(started_cmds) == 1
        assert "--reasoning-parser" in started_cmds[0] and "gemma4" in started_cmds[0]
        assert stopped == [True]
    finally:
        server.shutdown()


def test_smoke_bundle_respects_cap():
    import hf_jobs_bundle as bundles  # noqa: PLC0415
    import run_repro_eval_smoke as rsmoke  # noqa: PLC0415

    b = rsmoke.job_bundle("repro_smoke_run1", "d" * 64)
    assert b.flavor == "rtx-pro-6000"
    assert b.timeout_minutes == 12
    assert b.cap_dollars == 0.60
    assert bundles.worst_case_dollars(b) <= 0.60


def test_grade_response_handles_unparsed_gemma4_channel_tags():
    v = repro.grade_response(
        {"id": "m1", "answer": "42", "answer_type": "math"},
        "<|channel>thought\nCompute 6*7=42.<channel|>Final answer: \\boxed{42}<turn|>",
    )
    assert v["gradable"] is True and v["correct"] is True and v["extracted"] == "42"


def test_print_launch_spec_math590_public_1seed_and_3seed_and_smoke60(capsys):
    rc = repro.main(["--suite", "math590_public", "--print-launch-spec", "--report_to=none"])
    assert rc == 0
    spec = json.loads(capsys.readouterr().out)
    assert spec["suite"] == "math590_public"
    assert spec["suite_role"] == "primary_590_public_math"
    assert spec["container_image"] == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
    assert spec["hardware_requirements"]["gpu_type"] == "RTX 6000 PRO"
    assert spec["hardware_requirements"]["anonymous_no_credentials"] is True
    assert spec["pinned_models"]["base"]["revision"] == "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
    assert spec["pinned_models"]["trained"]["revision"] == "eaad65b60fe31dfd12a1c01374808e6a6cc85571"
    assert spec["decoding_and_template"]["seeds"] == [0]
    assert spec["decoding_and_template"]["concurrency"] == 64
    assert spec["decoding_and_template"]["endpoint_mode"] == "completions"
    assert spec["estimated_runtime_minutes_rtx_pro_6000"]["within_30min_competition_budget"] is True
    assert set(spec["eval_datasets"].keys()) == {"math500", "aime_2024", "aime_2025", "aime_2026"}
    assert sum(d["n_items"] for d in spec["eval_datasets"].values()) == 590
    assert "--seeds 0,1,2" in spec["one_command_optional_3seed"]
    assert "vllm" in spec["vllm_serve_commands"]["base"][0]

    # Secondary 60-item smoke check retained
    rc2 = repro.main(["--suite", "smoke_math_60", "--print-launch-spec", "--report_to=none"])
    assert rc2 == 0
    spec60 = json.loads(capsys.readouterr().out)
    assert spec60["suite"] == "smoke_math_60"
    assert spec60["suite_role"] == "secondary_60_item_smoke_check"


def test_math590_completions_mode_canonical_template_multiseed_and_strict_relaxed_parity():
    class _FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
            assert tokenize is False and add_generation_prompt is True and enable_thinking is True
            return (
                "<bos><|turn>system\n<|think|>\n<turn|>\n"
                f"<|turn>user\n{messages[0]['content']}<turn|>\n<|turn>model\n"
            )

        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            return [1] * 16

    items = [
        {"id": "math500:0", "suite": "math500", "answer_type": "math", "problem": "Compute 2+2.", "answer": "4"},
        {"id": "aime_2024:0", "suite": "aime_2024", "answer_type": "math", "problem": "Compute 3+4.", "answer": "7"},
    ]
    seen_payloads: list[dict] = []

    def fake_post(url: str, body: dict) -> dict:
        assert url.endswith("/v1/completions")
        assert body["skip_special_tokens"] is False
        assert body["add_special_tokens"] is False
        assert body["prompt"].startswith("<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n")
        assert body["prompt"].endswith("<|turn>model\n")
        seen_payloads.append(body)
        if "2+2" in body["prompt"]:
            txt = "<|channel>thought\n2+2=4.<channel|>\\boxed{4}<turn|>"
        else:
            # Truncated/unboxed right answer: strict=False, relaxed=True
            txt = "<|channel>thought\n3+4=7.<channel|>Final answer is 7.<turn|>"
        return {
            "choices": [{"text": txt, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 16, "completion_tokens": 14},
        }

    res = repro.evaluate_against_server(
        base_url="http://127.0.0.1:8000",
        served_model_name="h3-qat-4",
        items=items,
        seeds=[0, 1, 2],
        max_tokens=6144,
        concurrency=2,
        endpoint_mode="completions",
        tokenizer=_FakeTokenizer(),
        post_fn=fake_post,
    )
    assert res["n_prompts"] == 2
    assert res["n_items"] == 6
    assert res["seeds"] == [0, 1, 2]
    assert res["strict_correct"] == 3
    assert res["strict_accuracy"] == 0.5
    assert res["relaxed_correct"] == 6
    assert res["relaxed_accuracy"] == 1.0
    assert set(res["by_suite"].keys()) == {"math500", "aime_2024", "aime_2024_2026_combined"}
    # Exact seed formula parity with sealed_eval_runner.py (pool.map preserves deterministic record order)
    assert [r["seed"] for r in res["records"]] == [0, 1, 1000003, 1000004, 2000006, 2000007]
    assert sorted(p["seed"] for p in seen_payloads) == [0, 1, 1000003, 1000004, 2000006, 2000007]

    # Mode compliance guard: truncated thought without <channel|> fails strict even if \boxed appears inside thought
    trunc_v = repro.grade_response(
        items[0],
        "<|channel>thought\nMaybe \\boxed{4} ...",
        require_mode_compliant=True,
    )
    assert trunc_v["correct"] is False
    assert trunc_v["mode_compliant"] is False


def test_parse_seeds_defaults_and_validation():
    assert repro.parse_seeds(None, None) == [0]
    assert repro.parse_seeds(None, 2) == [2]
    assert repro.parse_seeds("0,1,2", None) == [0, 1, 2]
    assert repro.parse_seeds(["0", "1", "2"], None) == [0, 1, 2]
    assert repro.parse_seeds(["0,1", "2"], None) == [0, 1, 2]
    with pytest.raises(ValueError, match="distinct"):
        repro.parse_seeds("0,0", None)
    with pytest.raises(ValueError, match="distinct"):
        repro.parse_seeds(["0", "0"], None)


def test_math500_public_pin_space_separated_seeds_prompt_guard_and_safe_numeric_sensitivity(capsys, monkeypatch):
    # CLI accepts space-separated --seeds 0 1 2 and math500_public pins live main SHA 6e4ed1a... (never unmerged PR 2cd6fe92)
    rc = repro.main(["--suite", "math500_public", "--seeds", "0", "1", "2", "--print-launch-spec", "--report_to=none"])
    assert rc == 0
    spec = json.loads(capsys.readouterr().out)
    assert spec["suite"] == "math500_public"
    assert spec["decoding_and_template"]["seeds"] == [0, 1, 2]
    m5 = spec["eval_datasets"]["math500"]
    assert m5["revision"] == "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
    assert not m5["revision"].startswith("2cd6fe92")
    assert m5["expected_sha256"] == "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
    assert "does NOT silently claim exact equivalence" in spec["archived_sealed_equivalence_disclosure"]

    # Prompt formatting validator matches real Gemma-4 Hub chat_template.jinja (<|think|> in system turn, ends with <|turn>model\n)
    good = "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nSolve 2+2.<turn|>\n<|turn>model\n"
    repro.validate_canonical_math_prompt(good)
    with pytest.raises(ValueError, match="<bos>"):
        repro.validate_canonical_math_prompt("Solve 2+2.")
    with pytest.raises(ValueError, match="duplicate"):
        repro.validate_canonical_math_prompt("<bos><|turn>user\nA<turn|>\n<|turn>user\nB<turn|>\n<|turn>model\n")
    with pytest.raises(ValueError, match="<\\|think\\|>"):
        repro.validate_canonical_math_prompt("<bos><|turn>user\nSolve 2+2.<turn|>\n<|turn>model\n")
    with pytest.raises(ValueError, match="end with"):
        repro.validate_canonical_math_prompt("<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nSolve 2+2.<turn|>\n<|turn>model\n<|channel>thought\n")

    # Safe-numeric sensitivity is separately labeled while preserving frozen SymPy strict/relaxed untouched
    v_ok = repro.grade_response(
        {"id": "m1", "answer": "0.5", "answer_type": "math"},
        "<|channel>thought\n1/2=0.5<channel|>\\boxed{\\frac{1}{2}}<turn|>",
        require_mode_compliant=True,
    )
    assert v_ok["correct"] is True
    assert v_ok["safe_numeric_sensitivity_strict"] is True
    assert v_ok["safe_numeric_sensitivity_rescued_strict"] is False

    # Simulate frozen SymPy mismatch where AST safe-numeric parser agrees -> original frozen stays False, sensitivity True
    monkeypatch.setattr("evaluation.parsing.answers_match", lambda a, b: False)
    v_sens = repro.grade_response(
        {"id": "m2", "answer": "0.5", "answer_type": "math"},
        "<|channel>thought\nhalf<channel|>\\boxed{\\frac{1}{2}}<turn|>",
        require_mode_compliant=True,
    )
    assert v_sens["correct"] is False
    assert v_sens["safe_numeric_sensitivity_strict"] is True
    assert v_sens["safe_numeric_sensitivity_rescued_strict"] is True
    assert repro.safe_numeric_answers_match("__import__('os').system('id')", "1") is False


