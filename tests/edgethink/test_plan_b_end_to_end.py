"""End-to-end CPU integration test of the Plan B campaign over a real localhost mock HTTP /v1/completions server.

Tests the exact wire protocol, thread-safe batched concurrency (c=4), incremental JSONL
resume, real two-stage P=3072 early-abort vs continuation, 9-tool blind verifier coverage,
per-model frozen policy SHA-256 gating, B1b alt-method prompt builder, B2->B3 K=1 reuse
without double-counting, and owner-isolated Final-300 root-vs-variant bootstrap scoring.

NOTE: This is a deterministic CPU integration test against a localhost mock server; it is
NOT live vLLM GPU verification.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from scripts.edgethink import edgethink_eval_suite as es
from scripts.edgethink import edgethink_live_runner as runner
from scripts.edgethink import plan_b_bundles as plan_b
from scripts.edgethink import plan_b_campaign as campaign
from scripts.edgethink import verified_solver as vs


class _MockVLLMServer:
    """Thread-safe localhost OpenAI /v1/completions server for deterministic E2E testing."""

    def __init__(self, gold_by_prompt_prefix: dict[str, dict[str, Any]]) -> None:
        self.gold_by_prefix = gold_by_prompt_prefix
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _lookup_item(self, prompt: str) -> dict[str, Any] | None:
        for pref, item in self.gold_by_prefix.items():
            if pref in prompt:
                return item
        return None

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                assert self.path == "/v1/completions"
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                # Assert frozen wire fields on every single HTTP request
                assert body["temperature"] == 1.0
                assert body["top_p"] == 0.95
                assert body["top_k"] == 64
                assert body["skip_special_tokens"] is False
                assert body["add_special_tokens"] is False

                with parent.lock:
                    parent.requests.append(body)

                prompt = str(body["prompt"])
                max_tok = int(body["max_tokens"])
                seed = int(body["seed"])
                item = parent._lookup_item(prompt)
                text, comp_toks, fin_reason, logprobs = parent._craft_reply(item, prompt, max_tok, seed)

                resp = {
                    "id": f"cmpl-mock-{seed}",
                    "object": "text_completion",
                    "choices": [
                        {
                            "index": 0,
                            "text": text,
                            "finish_reason": fin_reason,
                            "logprobs": {"token_logprobs": logprobs},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": max(20, len(prompt) // 4),
                        "completion_tokens": comp_toks,
                        "total_tokens": max(20, len(prompt) // 4) + comp_toks,
                    },
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        return Handler

    def _craft_reply(
        self,
        item: dict[str, Any] | None,
        prompt: str,
        max_tok: int,
        seed: int,
    ) -> tuple[str, int, str, list[float]]:
        if item is None:
            return "<|channel>thought\nDefault.<channel|>\\boxed{0}", 20, "stop", [-0.2] * 5

        dom = str(item["domain"])
        if dom in ("ifeval", "tool"):
            # Fail initial draft; pass cleanly on prompt-visible repair retry
            if "violated these explicit formatting/schema constraints" in prompt:
                return str(item["witness_response"]), 45, "stop", [-0.08] * 5
            return "broken uncompliant draft,,,", 18, "stop", [-0.45] * 5

        gold = str(item["gold"])
        # For two-stage P=3072 testing: CRT items trigger looping abort; Ohm's items trigger healthy continuation!
        if max_tok == 3072:
            if "Steady verified step" in prompt:
                return f"Finalizing.<channel|>\\boxed{{{gold}}}", 120, "stop", [-0.06] * 5
            if item["family"] == "cal_crt_triple":
                loop = "<|channel>thought\n" + ("wait actually mistake let me recheck wrong " * 35)
                return loop, 3072, "length", [-1.9] * 5
            if item["family"] == "cal_ohms_series_parallel":
                return "<|channel>thought\nSteady verified step 1. ", 3072, "length", [-0.05] * 5

        # Attempt 0 (seed=0) produces wrong answer on CRT so verifier / retry rescues it!
        if seed == 0 and item["family"] in ("cal_crt_triple", "fin_modular_power_sum"):
            wrong = str(int(gold) + 3)
            return f"<|channel>thought\nFast guess.<channel|>\\boxed{{{wrong}}}", 90, "stop", [-0.35] * 5
        return f"<|channel>thought\nDerived cleanly.<channel|>\\boxed{{{gold}}}", 110, "stop", [-0.09] * 5

    def __enter__(self) -> "_MockVLLMServer":
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


def test_plan_b_end_to_end_http_concurrency_resume_reuse_and_final300_isolation(tmp_path: Path):
    cal_full = es.generate_cal72(seed=2026120901)
    # Pick a crisp multi-domain slice of Cal-72 (2 math, 2 STEM, 2 IF, 2 tool = 8 items)
    cal_slice = (
        [it for it in cal_full if it["family"] == "cal_crt_triple"][:1]
        + [it for it in cal_full if it["family"] == "cal_quadrilateral_shoelace"][:1]
        + [it for it in cal_full if it["family"] == "cal_ohms_series_parallel"][:1]
        + [it for it in cal_full if it["family"] == "cal_calorimetry_mixing"][:1]
        + [it for it in cal_full if it["domain"] == "ifeval"][:2]
        + [it for it in cal_full if it["domain"] == "tool"][:2]
    )
    cal_blind = [es.make_blind_inference_item(it) for it in cal_slice]

    # Disposable owner-isolated Final-300 strictly inside tmp_path (NEVER in repo!)
    fin_full = es.generate_final300(seed=77777777)
    fin_slice = (
        [it for it in fin_full if it["family"] == "fin_modular_power_sum" and not it["is_robustness_variant"]][:2]
        + [it for it in fin_full if it["family"] == "fin_modular_power_sum" and it["is_robustness_variant"]][:1]
        + [it for it in fin_full if it["family"] == "fin_carnot_heat_engine" and not it["is_robustness_variant"]][:2]
        + [it for it in fin_full if it["domain"] == "ifeval"][:1]
        + [it for it in fin_full if it["domain"] == "tool"][:1]
    )
    fin_blind = [es.make_blind_inference_item(it) for it in fin_slice]

    # Check B1b deterministic 44 x 2 = 88 blind prompts on full Cal-72
    full_cal_blind = [es.make_blind_inference_item(it) for it in cal_full]
    b1b_prompts = campaign.build_b1b_altmethod_prompts(full_cal_blind)
    assert len(b1b_prompts) == 88
    for p in b1b_prompts:
        es.assert_inference_item_blind(p)

    # Start real localhost HTTP mock server covering both Cal-72 slice and Final-300 slice
    lookup = {str(it["prompt"])[:80]: it for it in (cal_slice + fin_slice)}
    executor = vs.LocalBoundedToolExecutor()
    try:
        with _MockVLLMServer(lookup) as srv:
            backend = runner.LiveVLLMCompletionBackend(base_url=srv.base_url, served_model_name="h3_qat_4")

            # --- Stage B1: concurrent (c=4) Cal-72 calibration + policy fitting ---
            b1_dir = tmp_path / "b1"
            b1_summary = campaign.run_b1_model_suite(
                arm_id="h3_qat_4",
                cal72_blind=cal_blind,
                backend=backend,
                executor=executor,
                out_dir=b1_dir,
                cal72_gold=cal_slice,
                concurrency=4,
                seed=0,
            )
            pol_path = b1_dir / "h3_qat_4" / "frozen_policy_h3_qat_4.json"
            assert pol_path.is_file()
            frozen_pol = campaign.load_and_verify_frozen_policy(
                pol_path, expected_sha256=b1_summary["policy_sha256"]
            )
            assert frozen_pol.calibration_source == "cal72_per_model_fit"

            # Verify real two-stage early-abort AND continuation both ran over HTTP!
            bal_recs = [
                json.loads(ln)
                for ln in (b1_dir / "h3_qat_4" / "records_balanced_verified.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            crt_rec = next(r for r in bal_recs if r["family"] == "cal_crt_triple")
            ohm_rec = next(r for r in bal_recs if r["family"] == "cal_ohms_series_parallel")
            assert crt_rec["early_abort_triggered"] is True
            assert ohm_rec["two_stage_continued"] is True

            # Verify tampered policy fails loud BEFORE Final-300 access!
            with pytest.raises(ValueError, match="SHA mismatch"):
                campaign.load_and_verify_frozen_policy(pol_path, expected_sha256="0" * 64)

            # --- Stage B2: Final-300 standalone (c=4) + incremental resume test ---
            b2_jsonl = tmp_path / "b2_records_h3_qat_4.jsonl"
            b2_recs, _ = runner.run_batch_mode(
                blind_items=fin_blind,
                mode="fast_standalone",
                backend=backend,
                policy=frozen_pol,
                concurrency=4,
                out_jsonl=b2_jsonl,
            )
            assert len(b2_recs) == len(fin_blind)

            # Re-run with --resume on already-completed file -> ZERO new HTTP calls!
            req_before_resume = len(srv.requests)
            b2_resumed, _ = runner.run_batch_mode(
                blind_items=fin_blind,
                mode="fast_standalone",
                backend=backend,
                policy=frozen_pol,
                concurrency=4,
                out_jsonl=b2_jsonl,
                resume=True,
            )
            assert len(srv.requests) == req_before_resume
            assert [r["id"] for r in b2_resumed] == [r["id"] for r in fin_blind]

            # --- Stage B3: Final-300 Core/Verified reusing B2 K=1 without double-counting ---
            reused_k1 = campaign._load_reused_pool(b2_jsonl)
            b3_dir = tmp_path / "b3"
            b3_meta = campaign.run_b3_model_suite(
                arm_id="h3_qat_4",
                final300_blind=fin_blind,
                policy=frozen_pol,
                backend=backend,
                executor=executor,
                reused_k1_by_id=reused_k1,
                out_dir=b3_dir,
                concurrency=4,
                seed=0,
            )
            assert b3_meta["blind_inference_only"] is True
            assert b3_meta["reused_k1_count"] == len(fin_blind)

            # Confirm B3 fast_verified actually reused attempt 0 from B2 AND rescued the wrong mod_pow item!
            fv_recs = [
                json.loads(ln)
                for ln in (b3_dir / "h3_qat_4" / "records_fast_verified.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            mp_rec = next(r for r in fv_recs if r["family"] == "fin_modular_power_sum")
            assert mp_rec["candidates"][0]["reused_from"] == "prior_compatible_pool"
            assert mp_rec["verifier_retry_triggered"] is True

            # Offline post-hoc grading strictly outside inference container + root-vs-variant separation!
            b2_report = runner.score_runner_outputs(
                full_items=fin_slice, run_records=b2_recs, measurement_mode="cpu_mock_test"
            )
            b3_report = runner.score_runner_outputs(
                full_items=fin_slice,
                run_records=fv_recs,
                standalone_k1_correct_by_id={r["id"]: r["strict_correct"] for r in b2_report["scored_rows"]},
                measurement_mode="cpu_mock_test",
                reused_trajectories_from="b2_records_h3_qat_4.jsonl",
            )
            assert b3_report["counts"]["n_primary_roots"] == 6
            assert b3_report["counts"]["n_linked_robustness_variants"] == 1
            assert b3_report["accuracy"]["rescued_vs_standalone_k1"] >= 3
            assert b3_report["accuracy"]["regressed_vs_standalone_k1"] == 0

            # Family-clustered paired bootstrap on primary roots only!
            boot = es.family_clustered_paired_bootstrap(
                b3_report["scored_rows"], b2_report["scored_rows"], n_resamples=300, seed=0
            )
            assert boot["primary_roots_only"] is True
            assert boot["n_items"] == 6
            assert boot["delta_pp"] > 0

    finally:
        executor.close()

    # Verify Plan B isolated B3 per-model bundles fit exact $8.10 cap!
    b3_bundles = plan_b.build_b3_per_model_bundles()
    assert set(b3_bundles.keys()) == {"h3_qat_4", "google_w4_qat", "stock_bf16"}
    assert round(sum(b.cap_dollars for b in b3_bundles.values()), 2) == 8.10
