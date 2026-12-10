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
