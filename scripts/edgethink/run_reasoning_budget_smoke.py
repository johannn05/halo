"""EdgeThink Wave 1 Workstream 3: Mandatory 16-Prompt Forced Reasoning-Budget Live Smoke.

Verifies genuine enforcement of ``--reasoning-parser gemma4`` + ``thinking_token_budget`` on the
pinned unmodified Halo vLLM image (``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0``) across
BOTH ``/v1/completions`` and ``/v1/chat/completions`` on ``H3-QAT-4`` at ``B_total = 1024``
(``thinking_token_budget = 768``, ``answer_reserve = 256``).

Never treats HTTP 200 acceptance alone as proof of budget enforcement: tokenizes actual reasoning
and answer channels with the model's exact tokenizer, verifies channel closure, answer-tail token
allowance, total generation limits, truncation/boxing validity, and strict local gradability while
maintaining strict separation between:
  1. Retrospective A@1024 (from existing unconstrained 8,192-cap completions)
  2. Live Condition A (Hard Generation Cutoff: max_tokens=1024, no thinking_token_budget)
  3. Live Condition B (Forced Reasoning Closure: max_tokens=1024, thinking_token_budget=768)

    python scripts/edgethink/run_reasoning_budget_smoke.py plan --bucket johannn05/edgethink-runs
    python scripts/edgethink/run_reasoning_budget_smoke.py submit --bucket johannn05/edgethink-runs --spent-dollars 0.0 --launch
    python scripts/edgethink/run_reasoning_budget_smoke.py score --results-dir artifacts/reasoning_budget_w1/rb_smoke_run1 --out logs/reasoning_budget/w1_rb_smoke_summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics as _stats
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import combined_deploy_21c3 as c3  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import humming_int3_probe_21c1 as c1  # noqa: E402
import reasoning_budget_eval as rb  # noqa: E402

WORK = "/tmp/w1_rb_smoke"
REMOTE_ROOT = "reasoning_budget_w1"
FLAVOR = "rtx-pro-6000"
TIMEOUT_MINUTES = 11
CAP_DOLLARS = 0.55  # 11m * $2.75/h = $0.5042 worst <= $0.55 HF cap
SHUTDOWN_BUFFER_SECONDS = 60
VLLM_PORT = 8000
SERVED_NAME = "edgethink"
MAX_MODEL_LEN = 16384
CONCURRENCY = 8

TOTAL_BUDGET = 1024
ANSWER_RESERVE = 256
THINKING_BUDGET = TOTAL_BUDGET - ANSWER_RESERVE  # 768
# Small tokenizer boundary slack (e.g., special-token / newline boundary around <channel|>)
ENFORCEMENT_SLACK_TOKENS = 12
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}

H3_QAT_4_REPO = "johannn05/edgethink-h3-qat-4-fallback"
H3_QAT_4_SHA256 = "83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3"

DEFAULT_RETENTION_REQUESTS = REPO_ROOT / "artifacts" / "generation" / "retention" / "requests.jsonl"
DEFAULT_DEV_MATH_SUITE = REPO_ROOT / "artifacts" / "retention_suites" / "dev_math.jsonl"
DEFAULT_BASELINE_COMPLETIONS = (
    REPO_ROOT / "artifacts" / "deploy_22f" / "h3_qat_ple_int4_seed0" / "completions_dev_math.jsonl"
)
DEFAULT_STAGED_PROMPTS = REPO_ROOT / "artifacts" / "reasoning_budget_w1" / "smoke16_dev_math_prompts.jsonl"

_USER_SPAN_RE = re.compile(r"<\|turn>user\n(.*?)<turn\|>", re.S)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_user_content_from_raw_prompt(raw_prompt: str) -> str:
    m = _USER_SPAN_RE.search(raw_prompt)
    if not m:
        raise ValueError("could not extract <|turn>user ... <turn|> span from raw_prompt")
    return m.group(1)


def prepare_smoke16_prompts(
    requests_path: Path = DEFAULT_RETENTION_REQUESTS,
    out_path: Path = DEFAULT_STAGED_PROMPTS,
    limit: int = 16,
) -> Path:
    """Build deterministic first-16 dev_math smoke prompts JSONL (ZERO gold answers)."""
    rows = [json.loads(ln) for ln in requests_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dm = [r for r in rows if str(r.get("id", "")).startswith("dev_math::")][:limit]
    if len(dm) != limit:
        raise ValueError(f"expected {limit} dev_math prompts, found {len(dm)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    staged: list[dict[str, Any]] = []
    for r in dm:
        req_id = str(r["id"])
        short_id = req_id.split("::", 1)[1]
        raw_prompt = str(r["prompt"])
        user_content = extract_user_content_from_raw_prompt(raw_prompt)
        staged.append({
            "id": short_id,
            "req_id": req_id,
            "seed": int(r["seed"]),
            "prompt_tokens_expected": int(r["prompt_tokens"]),
            "raw_prompt": raw_prompt,
            "user_content": user_content,
        })
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for row in staged:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path


def ensure_no_gold_fields(prompts: Sequence[Mapping[str, Any]]) -> None:
    forbidden = {"answer", "gold", "reference_solution", "solution", "expected"}
    for row in prompts:
        bad = forbidden.intersection(row.keys())
        if bad:
            raise ValueError(f"staged prompt {row.get('id')!r} contains forbidden fields: {sorted(bad)}")


def _post_json(path: str, body: dict[str, Any], timeout: float = 300.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{VLLM_PORT}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as reply:
            return int(reply.status), json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:  # noqa: BLE001
            parsed = {"raw_error": raw[:1000]}
        return int(exc.code), parsed


def _server_healthy() -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=5) as reply:
            return reply.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _start_reasoning_vllm_server(model_dir: Path, log_path: Path, startup_timeout: float = 360.0) -> subprocess.Popen[str]:
    cmd = [
        "vllm", "serve", str(model_dir),
        "--port", str(VLLM_PORT),
        "--served-model-name", SERVED_NAME,
        "--dtype", "bfloat16",
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", "0.85",
        "--enable-prefix-caching",
        "--reasoning-parser", rb.GEMMA4_REASONING_PARSER,
    ]
    log_handle = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT, text=True)
    proc._edgethink_log = log_handle  # type: ignore[attr-defined]
    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_handle.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            raise RuntimeError(f"vllm serve exited rc={proc.returncode}: {tail[-8:]}")
        if _server_healthy():
            return proc
        time.sleep(2.0)
    _stop_vllm_server(proc)
    raise RuntimeError(f"vllm serve failed to become healthy within {startup_timeout}s")


def _stop_vllm_server(proc: Optional[subprocess.Popen[str]]) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    finally:
        log_handle = getattr(proc, "_edgethink_log", None)
        if log_handle is not None:
            try:
                log_handle.close()
            except Exception:  # noqa: BLE001
                pass


def parse_chat_choice(
    choice: Mapping[str, Any],
    usage: Mapping[str, Any],
    tokenizer: Any,
    *,
    prompt_row: Mapping[str, Any],
    condition: str,
    http_status: int,
    wall_seconds: float,
) -> dict[str, Any]:
    """Extract exact tokenized thought/answer counts and channel-closure diagnostics from a chat response."""
    msg = dict(choice.get("message") or {})
    reasoning_key = (
        "reasoning"
        if msg.get("reasoning") is not None
        else ("reasoning_content" if msg.get("reasoning_content") is not None else None)
    )
    reasoning_text = str(msg.get("reasoning") if msg.get("reasoning") is not None else (msg.get("reasoning_content") or ""))
    content_text = str(msg.get("content") or "")

    thought_tokens = len(tokenizer.encode(reasoning_text, add_special_tokens=False)) if reasoning_text else 0
    answer_tokens = len(tokenizer.encode(content_text, add_special_tokens=False)) if content_text else 0
    comp_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    finish_reason = choice.get("finish_reason")

    # With --reasoning-parser gemma4, non-empty content proves <channel|> closed and transitioned to final answer.
    channel_closed = bool(content_text.strip())
    leaked_channel_tags = (rb.GEMMA4_CHANNEL_CLOSE in content_text) or (rb.GEMMA4_THOUGHT_OPEN in content_text)
    if channel_closed:
        reconstructed = f"<|channel>thought\n{reasoning_text}<channel|>{content_text}"
    else:
        reconstructed = f"<|channel>thought\n{reasoning_text}"

    struct = rb.inspect_channel_structure(reconstructed, thinking_open_in_prompt=False)
    return {
        "id": str(prompt_row["id"]),
        "req_id": str(prompt_row["req_id"]),
        "seed": int(prompt_row["seed"]),
        "endpoint": "/v1/chat/completions",
        "condition": condition,
        "http_status": http_status,
        "message_keys": sorted(msg.keys()),
        "reasoning_field": reasoning_key,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "thought_tokens": thought_tokens,
        "answer_tokens": answer_tokens,
        "overhead_tokens_est": comp_tokens - (thought_tokens + answer_tokens),
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length",
        "channel_closed": channel_closed,
        "leaked_channel_tags_in_content": leaked_channel_tags,
        "boxed_in_answer": struct["boxed_answer"],
        "boxed_in_thought_only": struct["boxed_in_thought_only"],
        "malformed_transition": struct["malformed_transition"] or leaked_channel_tags,
        "anomalies": struct["anomalies"] + (["leaked_channel_tag_in_content"] if leaked_channel_tags else []),
        "reasoning_text": reasoning_text,
        "content_text": content_text,
        "text": reconstructed,
        "thinking_open_in_prompt": False,
        "wall_seconds": round(wall_seconds, 3),
    }


def parse_completions_choice(
    choice: Mapping[str, Any],
    usage: Mapping[str, Any],
    tokenizer: Any,
    *,
    prompt_row: Mapping[str, Any],
    condition: str,
    http_status: int,
    wall_seconds: float,
) -> dict[str, Any]:
    """Extract exact tokenized thought/answer counts from a raw ``/v1/completions`` response."""
    raw_text = str(choice.get("text") or "")
    close_count = raw_text.count(rb.GEMMA4_CHANNEL_CLOSE)
    if close_count >= 1:
        before_close, after_close = raw_text.split(rb.GEMMA4_CHANNEL_CLOSE, 1)
    else:
        before_close, after_close = raw_text, ""
    reasoning_text = before_close.replace("<|channel>thought\n", "").replace("<|channel>thought", "")
    content_text = after_close.replace("<turn|>", "").replace("<eos>", "")

    thought_tokens = len(tokenizer.encode(reasoning_text, add_special_tokens=False)) if reasoning_text else 0
    answer_tokens = len(tokenizer.encode(content_text, add_special_tokens=False)) if content_text else 0
    comp_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    finish_reason = choice.get("finish_reason")
    struct = rb.inspect_channel_structure(raw_text, thinking_open_in_prompt=False)
    return {
        "id": str(prompt_row["id"]),
        "req_id": str(prompt_row["req_id"]),
        "seed": int(prompt_row["seed"]),
        "endpoint": "/v1/completions",
        "condition": condition,
        "http_status": http_status,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "thought_tokens": thought_tokens,
        "answer_tokens": answer_tokens,
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length",
        "channel_closed": close_count >= 1,
        "close_count": close_count,
        "boxed_in_answer": struct["boxed_answer"],
        "boxed_in_thought_only": struct["boxed_in_thought_only"],
        "malformed_transition": struct["malformed_transition"],
        "anomalies": struct["anomalies"],
        "reasoning_text": reasoning_text,
        "content_text": content_text,
        "text": raw_text,
        "thinking_open_in_prompt": False,
        "wall_seconds": round(wall_seconds, 3),
    }


def _run_chat_prompt(row: Mapping[str, Any], condition: str, tokenizer: Any) -> dict[str, Any]:
    payload = rb.build_matched_request_payload(
        condition=condition,
        model_name=SERVED_NAME,
        total_budget_tokens=TOTAL_BUDGET,
        seed=int(row["seed"]),
        answer_reserve_tokens=ANSWER_RESERVE,
        endpoint="chat_completions",
        messages=[{"role": "user", "content": str(row["user_content"])}],
        **SAMPLING,
    )
    t0 = time.monotonic()
    status, resp = _post_json("/v1/chat/completions", payload)
    dt = time.monotonic() - t0
    if status != 200 or "choices" not in resp:
        return {
            "id": str(row["id"]),
            "endpoint": "/v1/chat/completions",
            "condition": condition,
            "http_status": status,
            "error": resp,
            "wall_seconds": round(dt, 3),
        }
    return parse_chat_choice(
        resp["choices"][0],
        resp.get("usage") or {},
        tokenizer,
        prompt_row=row,
        condition=condition,
        http_status=status,
        wall_seconds=dt,
    )


def _run_completions_prompt(row: Mapping[str, Any], condition: str, tokenizer: Any) -> dict[str, Any]:
    payload = rb.build_matched_request_payload(
        condition=condition,
        model_name=SERVED_NAME,
        total_budget_tokens=TOTAL_BUDGET,
        seed=int(row["seed"]),
        answer_reserve_tokens=ANSWER_RESERVE,
        endpoint="completions",
        prompt=str(row["raw_prompt"]),
        **SAMPLING,
    )
    payload["add_special_tokens"] = False
    t0 = time.monotonic()
    status, resp = _post_json("/v1/completions", payload)
    dt = time.monotonic() - t0
    if status != 200 or "choices" not in resp:
        return {
            "id": str(row["id"]),
            "endpoint": "/v1/completions",
            "condition": condition,
            "http_status": status,
            "error": resp,
            "wall_seconds": round(dt, 3),
        }
    return parse_completions_choice(
        resp["choices"][0],
        resp.get("usage") or {},
        tokenizer,
        prompt_row=row,
        condition=condition,
        http_status=status,
        wall_seconds=dt,
    )


def run_job(args: argparse.Namespace) -> int:
    """Inside HF RTX PRO 6000 job: run 16-prompt live smoke on H3-QAT-4."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    started = time.monotonic()
    work, out, io_dir = Path(WORK), Path(WORK) / "out", Path(bundles.IO_DIR)
    publish_dir = Path(args.publish_dir)
    out.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "stage": "wave1_reasoning_budget_smoke16",
        "model_repo": H3_QAT_4_REPO,
        "expected_safetensors_sha256": H3_QAT_4_SHA256,
        "total_budget_tokens": TOTAL_BUDGET,
        "thinking_token_budget": THINKING_BUDGET,
        "answer_reserve_tokens": ANSWER_RESERVE,
        "reasoning_parser": rb.GEMMA4_REASONING_PARSER,
        "vllm_use_v2_model_runner_env": os.environ.get("VLLM_USE_V2_MODEL_RUNNER"),
        "sampling": SAMPLING,
        "prompt_parity": None,
        "completions_probe": None,
        "chat_completions": {},
        "completions_full16": None,
        "passed": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)

    proc: Optional[subprocess.Popen[str]] = None
    model_dir = work / "h3_qat_4"
    try:
        prompts_file = io_dir / "smoke16_dev_math_prompts.jsonl"
        c1.verify_sha256(prompts_file, args.prompts_sha256, "smoke16_dev_math_prompts.jsonl")
        prompts = [json.loads(ln) for ln in prompts_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ensure_no_gold_fields(prompts)
        report["prompts_count"] = len(prompts)
        report["prompts_sha256"] = args.prompts_sha256

        t_dl = time.monotonic()
        snapshot_download(H3_QAT_4_REPO, local_dir=str(model_dir))
        report["download_seconds"] = round(time.monotonic() - t_dl, 2)
        got_sha = c1.file_sha256(model_dir / "model.safetensors")
        if got_sha != H3_QAT_4_SHA256:
            raise RuntimeError(f"H3-QAT-4 model.safetensors sha {got_sha} != {H3_QAT_4_SHA256}")

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

        # 1. Exact prompt token-ID parity between /v1/completions raw_prompt and chat template rendering
        parity_exact = 0
        parity_diffs = []
        for row in prompts:
            raw_ids = tokenizer.encode(str(row["raw_prompt"]), add_special_tokens=False)
            chat_rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": str(row["user_content"])}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            chat_ids = tokenizer.encode(chat_rendered, add_special_tokens=False)
            if raw_ids == chat_ids:
                parity_exact += 1
            else:
                parity_diffs.append({"id": row["id"], "raw_len": len(raw_ids), "chat_len": len(chat_ids)})
        report["prompt_parity"] = {
            "exact_matches": parity_exact,
            "total": len(prompts),
            "diffs_sample": parity_diffs[:4],
        }

        # 2. Launch vLLM with --reasoning-parser gemma4 (leaving VLLM_USE_V2_MODEL_RUNNER unset as Halo pins)
        t_srv = time.monotonic()
        server_log = out / "vllm_server.log"
        proc = _start_reasoning_vllm_server(model_dir, server_log)
        report["server_startup_seconds"] = round(time.monotonic() - t_srv, 2)
        log_txt = server_log.read_text(encoding="utf-8", errors="replace")
        report["server_log_markers"] = {
            "mentions_reasoning_parser": "gemma4" in log_txt.lower(),
            "mentions_v2_runner": ("model_runner" in log_txt.lower()) or ("v2" in log_txt.lower()),
            "mentions_thinking_budget": "thinking" in log_txt.lower(),
        }
        publish()

        # 3. Probe /v1/completions on 2 guaranteed-long prompts (indices 0 and 2: base 1846 and 3041 tok)
        probe_rows = [prompts[0], prompts[2]]
        comp_probe_a = [_run_completions_prompt(r, "cutoff_a", tokenizer) for r in probe_rows]
        comp_probe_b = [_run_completions_prompt(r, "closure_b", tokenizer) for r in probe_rows]
        comp_b_http200 = all(r.get("http_status") == 200 and "error" not in r for r in comp_probe_b)
        comp_b_enforced = comp_b_http200 and all(
            int(r["thought_tokens"]) <= THINKING_BUDGET + ENFORCEMENT_SLACK_TOKENS and bool(r["channel_closed"])
            for r in comp_probe_b
        )
        report["completions_probe"] = {
            "probe_ids": [r["id"] for r in probe_rows],
            "cutoff_a": [
                {k: v for k, v in r.items() if k not in ("reasoning_text", "content_text", "text")}
                for r in comp_probe_a
            ],
            "closure_b": [
                {k: v for k, v in r.items() if k not in ("reasoning_text", "content_text", "text")}
                for r in comp_probe_b
            ],
            "closure_b_http_200": comp_b_http200,
            "closure_b_genuinely_enforced": comp_b_enforced,
        }
        publish()

        # 4. Full 16-prompt matched smoke on /v1/chat/completions (Condition A cutoff vs Condition B closure)
        for cond in ("cutoff_a", "closure_b"):
            t_c = time.monotonic()
            with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
                futs = [pool.submit(_run_chat_prompt, r, cond, tokenizer) for r in prompts]
                recs = [f.result() for f in futs]
            wall_s = round(time.monotonic() - t_c, 2)
            out_file = out / f"chat_{cond}.jsonl"
            with open(out_file, "w", encoding="utf-8", newline="\n") as fh:
                for rec in recs:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ok_recs = [r for r in recs if r.get("http_status") == 200 and "error" not in r]
            th_list = [int(r["thought_tokens"]) for r in ok_recs]
            ans_list = [int(r["answer_tokens"]) for r in ok_recs]
            comp_list = [int(r["completion_tokens"]) for r in ok_recs]
            report["chat_completions"][cond] = {
                "wall_seconds": wall_s,
                "n_ok": len(ok_recs),
                "n_errors": len(recs) - len(ok_recs),
                "max_thought_tokens": max(th_list) if th_list else None,
                "median_thought_tokens": round(_stats.median(th_list), 1) if th_list else None,
                "mean_thought_tokens": round(sum(th_list) / len(th_list), 1) if th_list else None,
                "thought_exceeded_768_plus_slack": sum(1 for x in th_list if x > THINKING_BUDGET + ENFORCEMENT_SLACK_TOKENS),
                "channel_closed_count": sum(1 for r in ok_recs if r["channel_closed"]),
                "max_answer_tokens": max(ans_list) if ans_list else None,
                "mean_answer_tokens": round(sum(ans_list) / len(ans_list), 1) if ans_list else None,
                "max_completion_tokens": max(comp_list) if comp_list else None,
                "truncated_count": sum(1 for r in ok_recs if r["truncated"]),
                "boxed_valid_count": sum(1 for r in ok_recs if r.get("boxed_in_answer") is not None),
                "leaked_channel_tags_count": sum(1 for r in ok_recs if r.get("leaked_channel_tags_in_content")),
                "file": out_file.name,
            }
            print(json.dumps({"endpoint": "chat", "condition": cond, **report["chat_completions"][cond]}), flush=True)
            publish()

        # 5. If /v1/completions genuinely enforced thinking_token_budget on the 2 long probe prompts, run all 16 there too!
        if comp_b_enforced and (time.monotonic() - started < float(args.budget_seconds) - 90.0):
            comp_full_summary: dict[str, Any] = {}
            for cond in ("cutoff_a", "closure_b"):
                t_c = time.monotonic()
                with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
                    futs = [pool.submit(_run_completions_prompt, r, cond, tokenizer) for r in prompts]
                    recs = [f.result() for f in futs]
                wall_s = round(time.monotonic() - t_c, 2)
                out_file = out / f"completions_{cond}.jsonl"
                with open(out_file, "w", encoding="utf-8", newline="\n") as fh:
                    for rec in recs:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ok_recs = [r for r in recs if r.get("http_status") == 200 and "error" not in r]
                th_list = [int(r["thought_tokens"]) for r in ok_recs]
                comp_full_summary[cond] = {
                    "wall_seconds": wall_s,
                    "n_ok": len(ok_recs),
                    "max_thought_tokens": max(th_list) if th_list else None,
                    "thought_exceeded_768_plus_slack": sum(1 for x in th_list if x > THINKING_BUDGET + ENFORCEMENT_SLACK_TOKENS),
                    "channel_closed_count": sum(1 for r in ok_recs if r["channel_closed"]),
                    "boxed_valid_count": sum(1 for r in ok_recs if r.get("boxed_in_answer") is not None),
                    "file": out_file.name,
                }
            report["completions_full16"] = comp_full_summary
            publish()

        report["passed"] = (
            report["chat_completions"].get("cutoff_a", {}).get("n_ok") == len(prompts)
            and report["chat_completions"].get("closure_b", {}).get("n_ok") == len(prompts)
        )
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        report["traceback"] = traceback.format_exc()[-2000:]
    finally:
        _stop_vllm_server(proc)
        shutil.rmtree(model_dir, ignore_errors=True)
        publish()
    print(json.dumps({"passed": report["passed"], "error": report.get("error")}, indent=2), flush=True)
    return 0 if report["passed"] else 1


def score_smoke(
    results_dir: Path,
    dev_math_path: Path = DEFAULT_DEV_MATH_SUITE,
    baseline_completions_path: Path = DEFAULT_BASELINE_COMPLETIONS,
    out_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Strictly local grading comparing Retrospective A@1024 vs Live Cutoff A vs Live Closure B."""
    from evaluation.parsing import answers_match, extract_boxed_answer, parse_gemma4_thinking  # noqa: PLC0415

    report = json.loads((results_dir / "report.json").read_text(encoding="utf-8"))
    golds_raw = [json.loads(ln) for ln in dev_math_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    golds = {str(r["id"]): str(r["answer"]) for r in golds_raw}

    def _grade_math(extracted: Optional[str], gold: str) -> bool:
        if extracted is None:
            return False
        return bool(answers_match(extracted, gold))

    def _score_jsonl(path: Path) -> dict[str, Any]:
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        per_item: list[dict[str, Any]] = []
        strict_correct = 0
        boxed_valid = 0
        channel_closed = 0
        truncated = 0
        within_total_1024 = 0
        thought_within_768_slack = 0
        answer_within_256_on_forced = 0
        forced_count = 0
        leaked_tags = 0

        for r in rows:
            pid = str(r["id"])
            gold = golds[pid]
            content = str(r.get("content_text") or "")
            extracted = extract_boxed_answer(content) if content.strip() else None
            correct = _grade_math(extracted, gold)
            if extracted is not None:
                boxed_valid += 1
            if correct:
                strict_correct += 1
            if r.get("channel_closed"):
                channel_closed += 1
            if r.get("truncated") or r.get("finish_reason") == "length":
                truncated += 1
            if int(r.get("completion_tokens") or 0) <= TOTAL_BUDGET:
                within_total_1024 += 1
            th_t = int(r.get("thought_tokens") or 0)
            ans_t = int(r.get("answer_tokens") or 0)
            if th_t <= THINKING_BUDGET + ENFORCEMENT_SLACK_TOKENS:
                thought_within_768_slack += 1
            if th_t >= THINKING_BUDGET - 20:
                forced_count += 1
                if ans_t <= ANSWER_RESERVE + ENFORCEMENT_SLACK_TOKENS:
                    answer_within_256_on_forced += 1
            if r.get("leaked_channel_tags_in_content"):
                leaked_tags += 1
            per_item.append({
                "id": pid,
                "gold": gold,
                "extracted": extracted,
                "correct": correct,
                "thought_tokens": th_t,
                "answer_tokens": ans_t,
                "completion_tokens": int(r.get("completion_tokens") or 0),
                "finish_reason": r.get("finish_reason"),
                "channel_closed": bool(r.get("channel_closed")),
                "anomalies": r.get("anomalies") or [],
            })

        n = len(rows)
        th_vals = [x["thought_tokens"] for x in per_item]
        ans_vals = [x["answer_tokens"] for x in per_item]
        tot_vals = [x["completion_tokens"] for x in per_item]
        return {
            "n": n,
            "strict_correct": strict_correct,
            "strict_accuracy": round(strict_correct / max(1, n), 4),
            "boxed_valid_count": boxed_valid,
            "boxed_valid_rate": round(boxed_valid / max(1, n), 4),
            "channel_closed_count": channel_closed,
            "channel_closed_rate": round(channel_closed / max(1, n), 4),
            "truncation_count": truncated,
            "truncation_rate": round(truncated / max(1, n), 4),
            "total_limit_le_1024_count": within_total_1024,
            "thought_le_768_plus_slack_count": thought_within_768_slack,
            "forced_near_768_count": forced_count,
            "answer_le_256_on_forced_count": answer_within_256_on_forced,
            "leaked_channel_tags_count": leaked_tags,
            "thought_tokens_min_med_mean_max": [
                min(th_vals), round(_stats.median(th_vals), 1), round(sum(th_vals) / n, 1), max(th_vals)
            ],
            "answer_tokens_min_med_mean_max": [
                min(ans_vals), round(_stats.median(ans_vals), 1), round(sum(ans_vals) / n, 1), max(ans_vals)
            ],
            "completion_tokens_min_med_mean_max": [
                min(tot_vals), round(_stats.median(tot_vals), 1), round(sum(tot_vals) / n, 1), max(tot_vals)
            ],
            "per_item": per_item,
        }

    chat_a = _score_jsonl(results_dir / "chat_cutoff_a.jsonl")
    chat_b = _score_jsonl(results_dir / "chat_closure_b.jsonl")
    smoke_ids = [x["id"] for x in chat_a["per_item"]]

    # Retrospective A@1024 (STRICTLY SEPARATED from live inference policies!)
    base_by_id = {
        str(r["id"]): r
        for r in (json.loads(ln) for ln in baseline_completions_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    retro_at_1024_correct = 0
    retro_full_8192_correct = 0
    retro_le_1024_count = 0
    retro_per_item = []
    for pid in smoke_ids:
        b = base_by_id[pid]
        parsed = parse_gemma4_thinking(str(b["text"]))
        ans_text = parsed.answer_text or ""
        ext = extract_boxed_answer(ans_text) if ans_text else None
        full_ok = _grade_math(ext, golds[pid])
        le_1024 = int(b["num_tokens"]) <= TOTAL_BUDGET
        if full_ok:
            retro_full_8192_correct += 1
        if le_1024:
            retro_le_1024_count += 1
        if full_ok and le_1024:
            retro_at_1024_correct += 1
        retro_per_item.append({
            "id": pid,
            "baseline_num_tokens": int(b["num_tokens"]),
            "le_1024": le_1024,
            "full_8192_correct": full_ok,
            "retrospective_a_at_1024_correct": bool(full_ok and le_1024),
        })

    a_map = {x["id"]: x for x in chat_a["per_item"]}
    b_map = {x["id"]: x for x in chat_b["per_item"]}
    rescues = [i for i in smoke_ids if (not a_map[i]["correct"]) and b_map[i]["correct"]]
    regressions = [i for i in smoke_ids if a_map[i]["correct"] and (not b_map[i]["correct"])]

    genuinely_enforced_chat = (
        chat_b["thought_le_768_plus_slack_count"] == chat_b["n"]
        and chat_b["total_limit_le_1024_count"] == chat_b["n"]
        and chat_b["channel_closed_count"] >= 14
        and chat_b["leaked_channel_tags_count"] == 0
        and chat_b["thought_tokens_min_med_mean_max"][3] < chat_a["thought_tokens_min_med_mean_max"][3]
    )

    result: dict[str, Any] = {
        "stage": report.get("stage"),
        "elapsed_seconds": report.get("elapsed_seconds"),
        "prompt_parity": report.get("prompt_parity"),
        "server_log_markers": report.get("server_log_markers"),
        "completions_probe": report.get("completions_probe"),
        "chat_completions_genuinely_enforced": genuinely_enforced_chat,
        "regimes_strictly_separated": {
            "1_retrospective_a_at_1024_unconstrained_8192": {
                "label": "Retrospective A@1024 (unconstrained 8,192-cap baseline filtered to num_tokens <= 1024 — NOT an inference policy)",
                "n": len(smoke_ids),
                "completed_le_1024_count": retro_le_1024_count,
                "full_8192_correct": retro_full_8192_correct,
                "retrospective_a_at_1024_correct": retro_at_1024_correct,
                "retrospective_a_at_1024_accuracy": round(retro_at_1024_correct / max(1, len(smoke_ids)), 4),
                "per_item": retro_per_item,
            },
            "2_live_condition_a_hard_cutoff_chat": chat_a,
            "3_live_condition_b_forced_closure_chat": chat_b,
        },
        "paired_closure_b_minus_cutoff_a_chat": {
            "delta_correct": len(rescues) - len(regressions),
            "delta_pp": round(100.0 * (len(rescues) - len(regressions)) / max(1, len(smoke_ids)), 2),
            "rescues": rescues,
            "regressions": regressions,
        },
    }
    if (results_dir / "completions_cutoff_a.jsonl").is_file() and (results_dir / "completions_closure_b.jsonl").is_file():
        result["completions_full16_scored"] = {
            "cutoff_a": _score_jsonl(results_dir / "completions_cutoff_a.jsonl"),
            "closure_b": _score_jsonl(results_dir / "completions_closure_b.jsonl"),
        }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def job_bundle(run_tag: str, prompts_sha256: str) -> bundles.Bundle:
    if not run_tag.isidentifier():
        raise ValueError(f"--run-tag {run_tag!r} must be a plain identifier")
    mount = jobs.OUTPUT_MOUNT
    remote = f"{REMOTE_ROOT}/{run_tag}"
    budget = TIMEOUT_MINUTES * 60 - SHUTDOWN_BUFFER_SECONDS
    shell = (
        f"python3 -u scripts/edgethink/run_reasoning_budget_smoke.py run-job "
        f"--publish-dir {mount}/{remote} "
        f"--budget-seconds {budget} "
        f"--prompts-sha256 {prompts_sha256}"
    )
    return bundles.Bundle(
        name=f"edgethink-w1-rb-{run_tag}".replace("_", "-"),
        flavor=FLAVOR,
        image=jobs.VLLM_IMAGE,
        timeout_minutes=TIMEOUT_MINUTES,
        remote=remote,
        cap_dollars=CAP_DOLLARS,
        staged_bytes=int(15e6),
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
        secrets=("HF_TOKEN",),
        shell=shell,
    )


def submit_command(args: argparse.Namespace) -> int:
    prompts_path = prepare_smoke16_prompts(Path(args.requests), Path(args.prompts_out))
    prompts = [json.loads(ln) for ln in prompts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ensure_no_gold_fields(prompts)
    bundle = job_bundle(args.run_tag, sha256_file(prompts_path))
    results = ("report.json", "chat_cutoff_a.jsonl", "chat_closure_b.jsonl", "vllm_server.log")
    try:
        record = bundles.launch(
            bundle,
            args.bucket,
            {"smoke16_dev_math_prompts.jsonl": prompts_path},
            submit=(args.command == "submit" and args.launch),
            wait=args.wait,
            spent_dollars=args.spent_dollars,
            results=results,
            out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"stopped: {exc}")
        return 2
    print(json.dumps(record, indent=2, default=str))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "submit"):
        p = sub.add_parser(name)
        p.add_argument("--bucket", default="johannn05/edgethink-runs")
        p.add_argument("--run-tag", default="rb_smoke_run1")
        p.add_argument("--requests", default=str(DEFAULT_RETENTION_REQUESTS))
        p.add_argument("--prompts-out", default=str(DEFAULT_STAGED_PROMPTS))
        p.add_argument("--spent-dollars", type=float, default=0.0)
        p.add_argument("--launch", action="store_true")
        p.add_argument("--wait", action="store_true")

    r = sub.add_parser("run-job")
    r.add_argument("--publish-dir", required=True)
    r.add_argument("--budget-seconds", type=float, required=True)
    r.add_argument("--prompts-sha256", required=True)

    s = sub.add_parser("score")
    s.add_argument("--results-dir", required=True)
    s.add_argument("--dev-math", default=str(DEFAULT_DEV_MATH_SUITE))
    s.add_argument("--baseline-completions", default=str(DEFAULT_BASELINE_COMPLETIONS))
    s.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    if args.command in ("plan", "submit"):
        return submit_command(args)
    if args.command == "run-job":
        return run_job(args)
    summary = score_smoke(
        Path(args.results_dir),
        Path(args.dev_math),
        Path(args.baseline_completions),
        Path(args.out) if args.out else None,
    )
    compact = {
        k: v
        for k, v in summary.items()
        if k != "regimes_strictly_separated"
    }
    compact["regimes"] = {
        rk: {fk: fv for fk, fv in rv.items() if fk != "per_item"}
        for rk, rv in summary["regimes_strictly_separated"].items()
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
