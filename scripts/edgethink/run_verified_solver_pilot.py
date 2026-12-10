"""EdgeThink P0.1: Real Baseten Verified Solver Pilot Runner & Local Scorer.

Executes the frozen 20-task development pilot (``artifacts/verified_solver/pilot_20_tasks.jsonl``,
strictly disjoint from the 80-task independent evaluation set and containing ZERO hidden golds)
on one HF ``rtx-pro-6000`` (``vllm-0.32.0-1.3.0``) using REAL model-driven multi-turn calls
against native Linux ``BasetenSandbox`` (fixed trusted JSON-dispatch runner — never model code).

Four matched conditions:
1. ``h3_qat_4__no_tools``       (johannn05/edgethink-h3-qat-4-fallback, no tools)
2. ``h3_qat_4__with_tools``     (johannn05/edgethink-h3-qat-4-fallback + 5 bounded Baseten tools)
3. ``google_w4_qat__no_tools``  (google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa, no tools)
4. ``google_w4_qat__with_tools``(google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa + 5 bounded Baseten tools)

    python scripts/edgethink/run_verified_solver_pilot.py plan --bucket johannn05/edgethink-runs
    python scripts/edgethink/run_verified_solver_pilot.py submit --bucket johannn05/edgethink-runs --spent-dollars 0.0 --launch --wait
    python scripts/edgethink/run_verified_solver_pilot.py score --results-dir artifacts/verified_solver_23f/pilot20_run1 --out logs/verified_solver/p01_pilot20_summary.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import shutil
import statistics as _stats
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import combined_deploy_21c3 as c3  # noqa: E402
import deploy_bench_22f as bench  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import humming_int3_probe_21c1 as c1  # noqa: E402
import modal_train_eval as mte  # noqa: E402
import verified_solver as vs  # noqa: E402

WORK = "/tmp/p01_solver_pilot"
REMOTE_ROOT = "verified_solver_23f"
FLAVOR = "rtx-pro-6000"
TIMEOUT_MINUTES = 26
CAP_DOLLARS = 1.25  # 26m * $2.75/h = $1.1917 worst <= $1.25 HF cap
SHUTDOWN_BUFFER_SECONDS = 90
VLLM_PORT = 8000
SERVED_NAME = "edgethink"
MAX_MODEL_LEN = 16384
CONCURRENCY = 4
MAX_TOOL_CALLS_PER_TASK = 4
PER_CALL_TIMEOUT_SECONDS = 10.0
TOKEN_BUDGETS = {"stem": 4096, "math": 6144}
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
TEMPLATE_PATH = REPO_ROOT / "configs" / "edgethink" / "gemma4_edgethink_train.jinja"
DEFAULT_TASKS = REPO_ROOT / "artifacts" / "verified_solver" / "pilot_20_tasks.jsonl"
DEFAULT_HIDDEN_ITEMS = REPO_ROOT / "artifacts" / "verified_solver" / "pilot_20_hidden_items.jsonl"
EVAL80_TASKS = REPO_ROOT / "artifacts" / "verified_solver" / "eval_80_tasks.jsonl"
EVAL80_HIDDEN_ITEMS = REPO_ROOT / "artifacts" / "verified_solver" / "eval_80_hidden_items.jsonl"
STOCK_BF16_ID = "google/gemma-4-E4B-it"
STOCK_BF16_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"

# Conservative Baseten Sandbox pricing upper bound (8 GiB/vCPU max allocation per wave_g_baseten_preflight.py)
BASETEN_VCPU_USD_PER_HOUR = 0.0655
BASETEN_GIB_USD_PER_HOUR = 0.0211
BASETEN_CONSERVATIVE_GIB = 8.0

TOOL_SYSTEM_INSTRUCTION = (
    "You have access to deterministic computational tools (arithmetic, unit_conversion, "
    "solve_equation, matrix_ops, statistics). Call a tool whenever exact numerical calculation, "
    "unit conversion, equation solving, matrix algebra, or statistics helps verify your work; "
    "you may solve directly if no tool is needed. For arithmetic, pass a single numerical expression "
    "only (no assignments, newlines, semicolons, or print statements); sin/cos/tan take RADIANS "
    "(use pi/180 or sind/cosd/tand for degrees). You may make at most 4 tool calls per problem. "
    "Put your final answer in \\boxed{} (for multiple-choice questions, put only the single option letter)."
)

OPENAI_TOOL_SPECS: list[dict[str, Any]] = [
    {"type": "function", "function": schema} for schema in vs.TOOL_SCHEMAS.values()
]

ALL_MODEL_ARMS: dict[str, dict[str, Any]] = {
    "h3_qat_4": {
        "id": "h3_qat_4",
        "label": "H3-QAT-4 (Fixed-Affine QAT + INT4 PLE)",
        "repo_id": "johannn05/edgethink-h3-qat-4-fallback",
        "revision": None,
        "expected_safetensors_sha256": "83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3",
    },
    "google_w4_qat": {
        "id": "google_w4_qat",
        "label": "Google Official W4 QAT (W4A16 Marlin)",
        "repo_id": bench.GOOGLE_QAT_ID,
        "revision": bench.GOOGLE_QAT_REVISION,
        "expected_safetensors_sha256": None,
    },
    "stock_bf16": {
        "id": "stock_bf16",
        "label": "Stock BF16 (google/gemma-4-E4B-it)",
        "repo_id": STOCK_BF16_ID,
        "revision": STOCK_BF16_REVISION,
        "expected_safetensors_sha256": None,
    },
}

MODEL_ARMS: tuple[dict[str, Any], ...] = (
    ALL_MODEL_ARMS["h3_qat_4"],
    ALL_MODEL_ARMS["google_w4_qat"],
)

SUITE_SPECS: dict[str, dict[str, Any]] = {
    "pilot20": {
        "stage": "p01_verified_solver_pilot20",
        "arms": ("h3_qat_4", "google_w4_qat"),
        "default_tasks": DEFAULT_TASKS,
        "default_hidden": DEFAULT_HIDDEN_ITEMS,
        "tasks_bundle_name": "pilot_20_tasks.jsonl",
        "timeout_minutes": 26,
        "cap_dollars": 1.25,
        "concurrency": 4,
    },
    "eval80": {
        "stage": "wave1_verified_solver_eval80",
        "arms": ("h3_qat_4", "google_w4_qat", "stock_bf16"),
        "default_tasks": EVAL80_TASKS,
        "default_hidden": EVAL80_HIDDEN_ITEMS,
        "tasks_bundle_name": "eval_80_tasks.jsonl",
        "timeout_minutes": 45,  # 45m * $2.75/h = $2.0625 worst <= $2.10 HF cap
        "cap_dollars": 2.10,
        "concurrency": 16,
    },
}

CONDITIONS: tuple[str, ...] = (
    "h3_qat_4__no_tools",
    "h3_qat_4__with_tools",
    "google_w4_qat__no_tools",
    "google_w4_qat__with_tools",
)


def suite_conditions(suite: str) -> tuple[str, ...]:
    arms = SUITE_SPECS[suite]["arms"]
    return tuple(f"{m}__{s}" for m in arms for s in ("no_tools", "with_tools"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_no_gold_fields(tasks: Sequence[Mapping[str, Any]]) -> None:
    """Fail loud if any uploaded task file accidentally carries gold answers or reference solutions."""
    forbidden = {"gold", "gold_unit", "reference_solution", "answer", "expected", "solution"}
    for row in tasks:
        bad = forbidden.intersection(row.keys())
        if bad:
            raise ValueError(f"task {row.get('id')!r} contains forbidden hidden fields: {sorted(bad)}")


def build_user_prompt(problem: str, answer_type: str = "") -> str:
    """Shared user-prompt formatting applied identically across ``no_tools`` and ``with_tools``."""
    text = problem.strip()
    if "\\boxed{" not in text:
        if str(answer_type).lower() == "mcq":
            text = f"{text}\n\nPut only the single option letter (A, B, C, or D) in \\boxed{{}}."
        else:
            text = f"{text}\n\nPut your final answer in \\boxed{{}}."
    return text


def format_gemma4_arg(val: Any) -> str:
    """Serialize a Python value into Gemma-4's native chat-template argument format."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, str):
        return f'<|"|>{val}<|"|>'
    if isinstance(val, Mapping):
        parts = [f"{k}:{format_gemma4_arg(v)}" for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))]
        return "{" + ",".join(parts) + "}"
    if isinstance(val, (list, tuple)):
        return "[" + ",".join(format_gemma4_arg(x) for x in val) + "]"
    return str(val)


def format_gemma4_tool_response(result: vs.ToolResult, *, duplicate_cached: bool = False) -> str:
    """Render a ToolResult in Gemma-4's native ``<|tool_response>response:name{...}<tool_response|>`` wire syntax."""
    body: dict[str, Any] = (
        {"ok": True, "output": result.output}
        if result.ok
        else {"error": result.error_message, "error_class": result.error_class, "ok": False}
    )
    if duplicate_cached:
        body["duplicate_cached"] = True
        body["note"] = "Identical call already computed above; use this result and provide your final answer in \\boxed{}."
    return f"<|tool_response>response:{result.tool}{format_gemma4_arg(body)}<tool_response|>"


def render_task_prompt(
    tokenizer: Any,
    task: Mapping[str, Any],
    template_text: str,
    *,
    with_tools: bool,
) -> str:
    """Render the exact initial prompt using Gemma-4's pinned template (thinking enabled)."""
    user_text = build_user_prompt(str(task["problem"]), answer_type=str(task.get("answer_type") or ""))
    if with_tools:
        messages = [
            {"role": "system", "content": TOOL_SYSTEM_INSTRUCTION},
            {"role": "user", "content": user_text},
        ]
        tools = OPENAI_TOOL_SPECS
    else:
        messages = [{"role": "user", "content": user_text}]
        tools = None
    return str(
        tokenizer.apply_chat_template(
            messages,
            tools=tools,
            chat_template=template_text,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    )


def _post_completions(body: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{VLLM_PORT}/v1/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as reply:
        return json.loads(reply.read().decode("utf-8"))


def _server_healthy() -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=5) as reply:
            return reply.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _start_vllm_server(model_dir: Path, log_path: Path, startup_timeout: float = 420.0) -> subprocess.Popen[str]:
    cmd = [
        "vllm", "serve", str(model_dir),
        "--port", str(VLLM_PORT),
        "--served-model-name", SERVED_NAME,
        "--dtype", "bfloat16",
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", "0.85",
        "--enable-prefix-caching",
    ]
    log_handle = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT, text=True)
    proc._edgethink_log = log_handle  # type: ignore[attr-defined]
    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_handle.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            raise RuntimeError(f"vllm serve exited rc={proc.returncode}: {tail[-5:]}")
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


def run_baseten_live_canary(executor: vs.BasetenBoundedToolExecutor) -> dict[str, Any]:
    """Prove native Linux BasetenSandbox executes the fixed trusted runner on multiple tools."""
    t0 = time.monotonic()
    r1 = executor.execute(vs.ToolCall("arithmetic", {"expression": "exp(15000 / (8.314 * 298))"}))
    r2 = executor.execute(vs.ToolCall("unit_conversion", {"value": 25.0, "from_unit": "C", "to_unit": "K"}))
    r3 = executor.execute(vs.ToolCall("matrix_ops", {"op": "det", "a": [[3, 8], [4, 6]]}))
    r4 = executor.execute(vs.ToolCall("arithmetic", {"expression": "__import__('os').system('id')"}))
    passed = (
        r1.ok and math.isclose(float(r1.output["result"]), 425.95, rel_tol=1e-3)
        and r2.ok and math.isclose(float(r2.output["value"]), 298.15, rel_tol=1e-9)
        and r3.ok and math.isclose(float(r3.output["result"]), -14.0, rel_tol=1e-9)
        and (not r4.ok) and r4.error_class in ("disallowed_operation", "validation_error")
    )
    return {
        "passed": passed,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "backend": executor.backend_name,
        "network_isolated": executor.network_isolated,
        "sessions_created": executor.sessions_created,
        "checks": {
            "arithmetic": dataclasses.asdict(r1),
            "unit_conversion": dataclasses.asdict(r2),
            "matrix_ops": dataclasses.asdict(r3),
            "security_refusal": dataclasses.asdict(r4),
        },
    }


def solve_single_task(
    *,
    task: Mapping[str, Any],
    model_id: str,
    condition: str,
    with_tools: bool,
    initial_prompt: str,
    executor: Optional[vs.BasetenBoundedToolExecutor],
    exec_lock: Optional[threading.Lock],
    post_fn: Any = _post_completions,
) -> dict[str, Any]:
    """Run one task under matched token budget (single-turn for no_tools, native multi-turn for with_tools)."""
    started = time.monotonic()
    stratum = str(task["stratum"])
    budget = int(TOKEN_BUDGETS[stratum])
    seed = int(task["seed"])

    transcript = initial_prompt
    generated_tokens = 0
    prompt_tokens_initial: Optional[int] = None
    prompt_tokens_total = 0
    request_seconds_total = 0.0
    sandbox_call_seconds_total = 0.0
    turns: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    executed_calls_count = 0
    duplicate_cached_calls = 0
    seen_calls: dict[tuple[str, str], vs.ToolResult] = {}
    assistant_chunks: list[str] = []
    grading_chunks: list[str] = []
    error_text: Optional[str] = None
    hit_token_budget = False
    pre_tool_tokens_first_call: Optional[int] = None
    first_call_wall_seconds: Optional[float] = None
    injected_thought_open = False

    max_turns = (MAX_TOOL_CALLS_PER_TASK + 3) if with_tools else 1
    for turn_idx in range(max_turns):
        remaining = budget - generated_tokens
        if remaining <= 0:
            hit_token_budget = True
            break
        body: dict[str, Any] = {
            "model": SERVED_NAME,
            "prompt": transcript,
            "max_tokens": remaining,
            "seed": seed + turn_idx,
            "skip_special_tokens": False,
            "add_special_tokens": False,
            **SAMPLING,
        }
        # Stop right after native Gemma-4 tool call closing tag while execution slots remain
        if with_tools and executed_calls_count < MAX_TOOL_CALLS_PER_TASK:
            body["stop"] = ["<tool_call|>"]
            body["include_stop_str_in_output"] = True

        t_req = time.monotonic()
        try:
            payload = post_fn(body)
        except Exception as exc:  # noqa: BLE001
            error_text = f"{type(exc).__name__}: {exc}"[:400]
            break
        req_s = round(time.monotonic() - t_req, 3)
        request_seconds_total += req_s

        choice = payload["choices"][0]
        usage = payload.get("usage") or {}
        if usage.get("prompt_tokens") is not None:
            pt = int(usage["prompt_tokens"])
            prompt_tokens_total += pt
            if prompt_tokens_initial is None:
                prompt_tokens_initial = pt
        comp_toks = int(usage.get("completion_tokens") or 0)
        chunk = str(choice.get("text") or "")
        finish_reason = choice.get("finish_reason")
        stop_reason = choice.get("stop_reason")

        generated_tokens += comp_toks
        transcript += chunk
        assistant_chunks.append(chunk)
        grading_chunks.append(("<|channel>thought\n" + chunk) if injected_thought_open else chunk)
        injected_thought_open = False
        turns.append({
            "turn_idx": turn_idx,
            "raw_text": chunk,
            "prompt_tokens": int(usage["prompt_tokens"]) if usage.get("prompt_tokens") is not None else None,
            "completion_tokens": comp_toks,
            "finish_reason": finish_reason,
            "stop_reason": stop_reason,
            "request_seconds": req_s,
        })

        if finish_reason == "length" or generated_tokens >= budget:
            hit_token_budget = True
            break

        if not with_tools:
            break

        has_call_tag = "<|tool_call>" in chunk or stop_reason == "<tool_call|>"
        if not has_call_tag:
            break

        if pre_tool_tokens_first_call is None:
            pre_tool_tokens_first_call = generated_tokens
            first_call_wall_seconds = round(time.monotonic() - started, 3)

        parsed_call, parse_err = vs.parse_bounded_tool_call(chunk)
        is_duplicate_cached = False
        if parse_err is not None or parsed_call is None:
            res = vs.ToolResult(
                False, "schema_error", "unknown", error_message=parse_err or "unparsed_tool_call"
            )
            executed_calls_count += 1
            tool_calls.append({
                "turn_idx": turn_idx,
                "after_chunk_idx": len(assistant_chunks),
                "raw_call": chunk[-300:],
                "call": None,
                "duplicate_cached": False,
                "result": dataclasses.asdict(res),
            })
        else:
            cache_key = (parsed_call.tool, json.dumps(parsed_call.arguments, sort_keys=True, ensure_ascii=False))
            if cache_key in seen_calls:
                # Duplicate call deduplication: return cached output without re-invoking sandbox or burning call slot
                is_duplicate_cached = True
                duplicate_cached_calls += 1
                cached_res = seen_calls[cache_key]
                res = dataclasses.replace(cached_res, elapsed_seconds=0.0, sandbox_cpu_seconds=0.0)
                tool_calls.append({
                    "turn_idx": turn_idx,
                    "after_chunk_idx": len(assistant_chunks),
                    "raw_call": parsed_call.raw_call,
                    "call": dataclasses.asdict(parsed_call),
                    "duplicate_cached": True,
                    "result": dataclasses.asdict(res),
                })
            elif executed_calls_count >= MAX_TOOL_CALLS_PER_TASK:
                res = vs.ToolResult(
                    False,
                    "budget_exceeded",
                    parsed_call.tool,
                    error_message=f"Tool call limit ({MAX_TOOL_CALLS_PER_TASK}) reached; provide final answer in \\boxed{{}}.",
                )
                tool_calls.append({
                    "turn_idx": turn_idx,
                    "after_chunk_idx": len(assistant_chunks),
                    "raw_call": parsed_call.raw_call,
                    "call": dataclasses.asdict(parsed_call),
                    "duplicate_cached": False,
                    "result": dataclasses.asdict(res),
                })
            else:
                assert executor is not None
                if exec_lock is not None:
                    with exec_lock:
                        res = executor.execute(parsed_call)
                else:
                    res = executor.execute(parsed_call)
                executed_calls_count += 1
                seen_calls[cache_key] = res
                sandbox_call_seconds_total += float(res.elapsed_seconds)
                tool_calls.append({
                    "turn_idx": turn_idx,
                    "after_chunk_idx": len(assistant_chunks),
                    "raw_call": parsed_call.raw_call,
                    "call": dataclasses.asdict(parsed_call),
                    "duplicate_cached": False,
                    "result": dataclasses.asdict(res),
                })

        # Append exact native Gemma-4 tool response and re-open thought channel for continuation
        wire_resp = format_gemma4_tool_response(res, duplicate_cached=is_duplicate_cached)
        transcript += wire_resp + "<|channel>thought\n"
        injected_thought_open = True
        turns[-1]["appended_tool_response"] = wire_resp

    # Annotate whether each successful tool call's output appears in subsequent model turns
    for rec in tool_calls:
        later_text = "\n".join(assistant_chunks[rec["after_chunk_idx"]:])
        res_obj = vs.ToolResult(**rec["result"])
        rec["output_used"] = vs.result_used_in_text(res_obj, later_text)

    # Assemble clean assistant text for grading with balanced <|channel>thought...<channel|> pairs
    final_assistant_text = "\n".join(grading_chunks)
    if final_assistant_text.endswith("<turn|>"):
        final_assistant_text = final_assistant_text[: -len("<turn|>")]

    return {
        "id": str(task["id"]),
        "domain": str(task["domain"]),
        "stratum": stratum,
        "answer_type": str(task["answer_type"]),
        "seed": seed,
        "token_budget": budget,
        "model_id": model_id,
        "condition": condition,
        "with_tools": with_tools,
        "prompt_tokens_initial": prompt_tokens_initial,
        "prompt_tokens_total": prompt_tokens_total,
        "generated_tokens": generated_tokens,
        "pre_tool_tokens_first_call": pre_tool_tokens_first_call,
        "first_call_wall_seconds": first_call_wall_seconds,
        "duplicate_cached_calls": duplicate_cached_calls,
        "hit_token_budget": hit_token_budget,
        "turns": turns,
        "tool_calls": tool_calls,
        "final_assistant_text": final_assistant_text,
        "request_seconds_total": round(request_seconds_total, 3),
        "sandbox_call_seconds_total": round(sandbox_call_seconds_total, 3),
        "wall_seconds": round(time.monotonic() - started, 3),
        "error": error_text,
        "executor_backend": executor.backend_name if (with_tools and executor is not None) else "none",
        "executor_network_isolated": executor.network_isolated if (with_tools and executor is not None) else None,
    }


def run_job(args: argparse.Namespace) -> int:
    """Inside HF RTX PRO 6000 job: run all matched suite conditions with REAL native Linux BasetenSandbox."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    suite = getattr(args, "suite", "pilot20")
    spec = SUITE_SPECS[suite]
    arms = tuple(ALL_MODEL_ARMS[mid] for mid in spec["arms"])
    expected_conditions = suite_conditions(suite)
    concurrency = int(spec["concurrency"])

    started = time.monotonic()
    work, out, io_dir = Path(WORK), Path(WORK) / "out", Path(bundles.IO_DIR)
    publish_dir = Path(args.publish_dir)
    out.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "stage": spec["stage"],
        "suite": suite,
        "budget_seconds": args.budget_seconds,
        "sampling": SAMPLING,
        "token_budgets": TOKEN_BUDGETS,
        "max_tool_calls_per_task": MAX_TOOL_CALLS_PER_TASK,
        "per_call_timeout_seconds": PER_CALL_TIMEOUT_SECONDS,
        "concurrency": concurrency,
        "scaffolding_features": [
            "explicit_radians_degrees_guidance",
            "single_expression_arithmetic_docs",
            "duplicate_call_deduplication",
            "shared_mcq_letter_boxing",
            "clean_final_turn_grading",
        ],
        "baseten_canary": None,
        "conditions": {},
        "passed": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)

    try:
        tasks_bundle_name = str(spec["tasks_bundle_name"])
        tasks_file = io_dir / tasks_bundle_name
        c1.verify_sha256(tasks_file, args.tasks_sha256, tasks_bundle_name)
        tasks = [json.loads(ln) for ln in tasks_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ensure_no_gold_fields(tasks)
        report["tasks_count"] = len(tasks)
        report["tasks_sha256"] = args.tasks_sha256
        template_text = TEMPLATE_PATH.read_text(encoding="utf-8")

        # 1. Verify live BasetenSandbox before loading any model
        canary_exec = vs.BasetenBoundedToolExecutor(
            bounds={"per_call_timeout_seconds": PER_CALL_TIMEOUT_SECONDS, "max_tool_calls_per_task": MAX_TOOL_CALLS_PER_TASK},
            cpu=1,
            memory_gib=1.0,
            idle_ttl="2m",
        )
        try:
            canary = run_baseten_live_canary(canary_exec)
            canary["sandbox_wall_seconds"] = canary_exec.current_sandbox_wall_seconds()
        finally:
            canary_exec.close()
        canary["sandbox_wall_seconds_final"] = round(canary_exec.sandbox_wall_seconds, 3)
        report["baseten_canary"] = canary
        publish()
        if not canary["passed"]:
            raise RuntimeError(f"live BasetenSandbox canary failed: {canary}")

        # 2. Run model arms sequentially (load each model once, serve no_tools then with_tools)
        for arm in arms:
            if time.monotonic() - started > float(args.budget_seconds) - 90.0:
                raise RuntimeError(f"stopping before arm {arm['id']} due to time budget safety margin")
            mid = arm["id"]
            model_dir = work / f"model_{mid}"
            proc: Optional[subprocess.Popen[str]] = None
            try:
                t_dl = time.monotonic()
                snapshot_download(arm["repo_id"], revision=arm["revision"], local_dir=str(model_dir))
                dl_seconds = round(time.monotonic() - t_dl, 2)
                if arm["expected_safetensors_sha256"]:
                    got_sha = c1.file_sha256(model_dir / "model.safetensors")
                    if got_sha != arm["expected_safetensors_sha256"]:
                        raise RuntimeError(f"{mid}: model.safetensors sha {got_sha} != {arm['expected_safetensors_sha256']}")

                tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
                t_srv = time.monotonic()
                proc = _start_vllm_server(model_dir, out / f"{mid}_server.log")
                srv_startup_s = round(time.monotonic() - t_srv, 2)

                for with_tools in (False, True):
                    cond = f"{mid}__{'with_tools' if with_tools else 'no_tools'}"
                    prompts_by_id = {
                        str(t["id"]): render_task_prompt(tokenizer, t, template_text, with_tools=with_tools)
                        for t in tasks
                    }
                    executor: Optional[vs.BasetenBoundedToolExecutor] = None
                    exec_lock: Optional[threading.Lock] = None
                    if with_tools:
                        executor = vs.BasetenBoundedToolExecutor(
                            bounds={
                                "per_call_timeout_seconds": PER_CALL_TIMEOUT_SECONDS,
                                "max_tool_calls_per_task": MAX_TOOL_CALLS_PER_TASK,
                            },
                            cpu=1,
                            memory_gib=1.0,
                            idle_ttl="5m",
                        )
                        exec_lock = threading.Lock()

                    cond_started = time.monotonic()
                    try:
                        with ThreadPoolExecutor(max_workers=concurrency) as pool:
                            futs = [
                                pool.submit(
                                    solve_single_task,
                                    task=t,
                                    model_id=mid,
                                    condition=cond,
                                    with_tools=with_tools,
                                    initial_prompt=prompts_by_id[str(t["id"])],
                                    executor=executor,
                                    exec_lock=exec_lock,
                                )
                                for t in tasks
                            ]
                            traces = [f.result() for f in futs]
                    finally:
                        if executor is not None:
                            executor.close()
                    cond_wall_s = round(time.monotonic() - cond_started, 2)

                    trace_path = out / f"{cond}.traces.jsonl"
                    with open(trace_path, "w", encoding="utf-8", newline="\n") as fh:
                        for tr in traces:
                            fh.write(json.dumps(tr, ensure_ascii=False) + "\n")

                    total_calls = sum(len(tr["tool_calls"]) for tr in traces)
                    ok_calls = sum(1 for tr in traces for c in tr["tool_calls"] if c["result"]["ok"])
                    dup_calls = sum(int(tr.get("duplicate_cached_calls") or 0) for tr in traces)
                    report["conditions"][cond] = {
                        "model_id": mid,
                        "with_tools": with_tools,
                        "download_seconds": dl_seconds,
                        "server_startup_seconds": srv_startup_s,
                        "condition_wall_gpu_seconds": cond_wall_s,
                        "tasks_completed": len(traces),
                        "request_errors": sum(1 for tr in traces if tr["error"]),
                        "total_prompt_tokens_initial": sum(int(tr.get("prompt_tokens_initial") or 0) for tr in traces),
                        "total_prompt_tokens_sum": sum(int(tr.get("prompt_tokens_total") or 0) for tr in traces),
                        "total_generated_tokens": sum(int(tr["generated_tokens"]) for tr in traces),
                        "total_tool_calls": total_calls,
                        "duplicate_cached_calls": dup_calls,
                        "ok_tool_calls": ok_calls,
                        "baseten_sessions_created": executor.sessions_created if executor is not None else 0,
                        "baseten_calls_executed": executor.calls_executed if executor is not None else 0,
                        "baseten_sandbox_wall_seconds": round(executor.sandbox_wall_seconds, 3) if executor is not None else 0.0,
                        "traces_file": trace_path.name,
                    }
                    print(json.dumps({"condition": cond, **report["conditions"][cond]}), flush=True)
                    publish()
            finally:
                _stop_vllm_server(proc)
                shutil.rmtree(model_dir, ignore_errors=True)

        report["passed"] = all(c in report["conditions"] for c in expected_conditions)
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        report["traceback"] = traceback.format_exc()[-2000:]
    finally:
        publish()
    print(json.dumps({"passed": report["passed"], "error": report.get("error")}, indent=2), flush=True)
    return 0 if report["passed"] else 1


def classify_failure_category(
    trace: Mapping[str, Any],
    *,
    no_tool_correct: Optional[bool] = None,
) -> str:
    """Assign primary failure category from the 8-category P0.1 taxonomy."""
    if trace.get("error"):
        return "infrastructure"
    calls = list(trace.get("tool_calls") or [])
    if any(c["result"].get("error_class") in ("sandbox_infra_error", "timeout") for c in calls):
        return "infrastructure"
    if trace.get("hit_token_budget"):
        if calls and (trace.get("pre_tool_tokens_first_call") or 0) > 0.5 * int(trace["token_budget"]):
            return "excessive_pre_tool_reasoning"
        return "budget_exhaustion"
    if trace.get("with_tools"):
        if not calls:
            return "tool_selection"
        if any(c["result"].get("error_class") in ("unknown_tool", "disallowed_operation") for c in calls):
            return "tool_selection"
        if any(c["result"].get("error_class") in ("schema_error", "validation_error") for c in calls):
            return "arguments"
        if any(c["result"].get("ok") and not c.get("output_used") for c in calls):
            return "result_interpretation"
        if (trace.get("pre_tool_tokens_first_call") or 0) > 0.6 * int(trace["token_budget"]):
            return "excessive_pre_tool_reasoning"
        # Tool executed ok and output was referenced, yet final answer wrong -> problem formulation or final reasoning
        return "final_reasoning"
    return "problem_formulation"


def extract_gradable_final_turn(trace: Mapping[str, Any]) -> str:
    """Return the final assistant turn in single-channel Gemma-4 format for ``verify_answer_v2``.

    Multi-turn tool traces inject ``<|channel>thought\\n`` before each continuation turn, so passing
    concatenated multi-turn text directly into ``verify_answer_v2`` leaves nested ``<|channel>`` tags
    after the first ``<channel|>``. Grading the final turn (prefixed with ``<|channel>thought\\n``
    when ``len(turns) > 1`` and stripped of trailing ``<turn|>`` / ``<eos>``) gives exact parity
    with single-turn ``no_tools`` completions while keeping full raw multi-turn traces intact.
    """
    turns = trace.get("turns") or []
    if not turns:
        text = str(trace.get("final_assistant_text") or "")
    else:
        last_raw = str(turns[-1].get("raw_text") or "")
        if len(turns) > 1 and not last_raw.startswith("<|channel>thought"):
            text = "<|channel>thought\n" + last_raw
        else:
            text = last_raw
    for suffix in ("<turn|>", "<eos>"):
        while text.endswith(suffix):
            text = text[: -len(suffix)]
    return text


def _wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _paired_bootstrap_diff_pp_ci(
    a_vals: Sequence[int],
    b_vals: Sequence[int],
    *,
    n_resamples: int = 5000,
    seed: int = 20261208,
) -> tuple[float, float]:
    """95% percentile bootstrap CI (in percentage points) for mean(b - a) over paired binary outcomes."""
    n = len(a_vals)
    if n == 0:
        return (0.0, 0.0)
    diffs = [int(b) - int(a) for a, b in zip(a_vals, b_vals)]
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        tot = 0
        for _j in range(n):
            tot += diffs[rng.randrange(n)]
        samples.append(100.0 * tot / n)
    samples.sort()
    lo = samples[int(0.025 * n_resamples)]
    hi = samples[min(n_resamples - 1, int(0.975 * n_resamples))]
    return (round(lo, 2), round(hi, 2))


def score_pilot(
    results_dir: Path,
    hidden_items_path: Path = DEFAULT_HIDDEN_ITEMS,
    out_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Grade all present conditions strictly locally using ``wave_g_verify.verify_answer_v2``."""
    import wave_g_verify as verify  # noqa: PLC0415

    hidden_items = [
        json.loads(ln) for ln in hidden_items_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    items_by_id = {str(it["id"]): it for it in hidden_items}
    run_report = json.loads((results_dir / "report.json").read_text(encoding="utf-8"))

    all_candidate_conds = tuple(f"{m}__{s}" for m in ALL_MODEL_ARMS for s in ("no_tools", "with_tools"))
    per_cond_traces: dict[str, list[dict[str, Any]]] = {}
    per_cond_verdicts: dict[str, dict[str, dict[str, Any]]] = {}
    for cond in all_candidate_conds:
        p = results_dir / f"{cond}.traces.jsonl"
        if not p.is_file():
            continue
        traces = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        per_cond_traces[cond] = traces
        verdicts: dict[str, dict[str, Any]] = {}
        for tr in traces:
            item = items_by_id[str(tr["id"])]
            gradable = extract_gradable_final_turn(tr)
            v = verify.verify_answer_v2(item, gradable)
            verdicts[str(tr["id"])] = {
                "correct": bool(v.get("correct")),
                "extracted": v.get("extracted"),
                "reason": v.get("reason"),
                "gold": item.get("gold"),
            }
        per_cond_verdicts[cond] = verdicts

    condition_summaries: dict[str, Any] = {}
    pair_comparisons: dict[str, Any] = {}
    present_arms = [arm for arm in ALL_MODEL_ARMS.values() if f"{arm['id']}__no_tools" in per_cond_traces or f"{arm['id']}__with_tools" in per_cond_traces]
    for arm in present_arms:
        mid = arm["id"]
        no_cond = f"{mid}__no_tools"
        wt_cond = f"{mid}__with_tools"
        no_ok_map = {tid: v["correct"] for tid, v in per_cond_verdicts.get(no_cond, {}).items()}

        for cond in (no_cond, wt_cond):
            if cond not in per_cond_traces:
                continue
            traces = per_cond_traces[cond]
            verdicts = per_cond_verdicts[cond]
            meta = run_report["conditions"].get(cond, {})
            n = len(traces)
            correct = sum(1 for tr in traces if verdicts[str(tr["id"])]["correct"])
            total_toks = sum(int(tr["generated_tokens"]) for tr in traces)
            total_prompt_init = sum(int(tr.get("prompt_tokens_initial") or 0) for tr in traces)
            total_prompt_sum = sum(
                int(tr["prompt_tokens_total"])
                if tr.get("prompt_tokens_total") is not None
                else int(tr.get("prompt_tokens_initial") or 0)
                for tr in traces
            )
            wall_gpu_s = float(meta.get("condition_wall_gpu_seconds") or 0.0)
            req_s_sum = sum(float(tr.get("request_seconds_total") or 0.0) for tr in traces)
            sb_wall_s = float(meta.get("baseten_sandbox_wall_seconds") or 0.0)
            sb_calls_s = sum(float(tr.get("sandbox_call_seconds_total") or 0.0) for tr in traces)

            gpu_cost = wall_gpu_s * vs.HF_RTX_PRO_6000_USD_PER_HOUR / 3600.0
            sb_cost_upper = sb_wall_s * (BASETEN_VCPU_USD_PER_HOUR + BASETEN_CONSERVATIVE_GIB * BASETEN_GIB_USD_PER_HOUR) / 3600.0
            total_cost = gpu_cost + sb_cost_upper

            total_calls = 0
            valid_calls = 0
            ok_calls = 0
            used_calls = 0
            dup_cached_calls = 0
            unnecessary_vs_no_tool = 0
            unused_ok_calls = 0
            missed_opportunities = 0
            err_counts: Counter[str] = Counter()
            tool_counts: Counter[str] = Counter()
            failure_taxonomy: Counter[str] = Counter()
            per_task_rows = []
            by_domain: dict[str, dict[str, int]] = {}
            by_stratum: dict[str, dict[str, int]] = {}
            by_answer_type: dict[str, dict[str, int]] = {}
            first_call_lats: list[float] = []
            pre_tool_toks_list: list[int] = []

            for tr in traces:
                tid = str(tr["id"])
                v = verdicts[tid]
                dom = str(tr["domain"])
                st = str(tr["stratum"])
                at = str(tr.get("answer_type") or "")
                by_domain.setdefault(dom, {"n": 0, "correct": 0})["n"] += 1
                by_stratum.setdefault(st, {"n": 0, "correct": 0})["n"] += 1
                by_answer_type.setdefault(at, {"n": 0, "correct": 0})["n"] += 1
                if v["correct"]:
                    by_domain[dom]["correct"] += 1
                    by_stratum[st]["correct"] += 1
                    by_answer_type[at]["correct"] += 1

                if tr.get("first_call_wall_seconds") is not None:
                    first_call_lats.append(float(tr["first_call_wall_seconds"]))
                if tr.get("pre_tool_tokens_first_call") is not None:
                    pre_tool_toks_list.append(int(tr["pre_tool_tokens_first_call"]))
                dup_cached_calls += int(tr.get("duplicate_cached_calls") or 0)

                calls = list(tr.get("tool_calls") or [])
                if tr["with_tools"] and (not v["correct"]) and len(calls) == 0:
                    missed_opportunities += 1
                for c in calls:
                    total_calls += 1
                    res = c["result"]
                    ecls = str(res["error_class"])
                    err_counts[ecls] += 1
                    if c.get("call"):
                        tool_counts[str(c["call"]["tool"])] += 1
                    if ecls not in ("unknown_tool", "schema_error", "disallowed_operation", "budget_exceeded"):
                        valid_calls += 1
                    if res.get("ok"):
                        ok_calls += 1
                        if c.get("output_used"):
                            used_calls += 1
                        else:
                            unused_ok_calls += 1
                    if tr["with_tools"] and no_ok_map.get(tid, False):
                        unnecessary_vs_no_tool += 1

                fcat = None if v["correct"] else classify_failure_category(tr, no_tool_correct=no_ok_map.get(tid))
                if fcat is not None:
                    failure_taxonomy[fcat] += 1
                per_task_rows.append({
                    "id": tid,
                    "domain": dom,
                    "stratum": st,
                    "answer_type": at,
                    "correct": v["correct"],
                    "extracted": v["extracted"],
                    "gold": v["gold"],
                    "reason": v["reason"],
                    "prompt_tokens_initial": tr.get("prompt_tokens_initial"),
                    "prompt_tokens_total": tr.get("prompt_tokens_total"),
                    "generated_tokens": tr["generated_tokens"],
                    "pre_tool_tokens_first_call": tr.get("pre_tool_tokens_first_call"),
                    "first_call_wall_seconds": tr.get("first_call_wall_seconds"),
                    "wall_seconds": tr["wall_seconds"],
                    "sandbox_call_seconds_total": tr.get("sandbox_call_seconds_total", 0.0),
                    "hit_token_budget": tr["hit_token_budget"],
                    "n_tool_calls": len(calls),
                    "n_ok_tool_calls": sum(1 for c in calls if c["result"].get("ok")),
                    "duplicate_cached_calls": int(tr.get("duplicate_cached_calls") or 0),
                    "tools_called": [c["call"]["tool"] for c in calls if c.get("call")],
                    "call_error_classes": [c["result"]["error_class"] for c in calls],
                    "failure_category": fcat,
                })

            lats = sorted(float(tr["wall_seconds"]) for tr in traces)
            p90 = lats[min(len(lats) - 1, int(math.ceil(0.90 * len(lats))) - 1)]
            tasks_using_tools = sum(1 for tr in traces if tr.get("tool_calls"))
            acc_ci = _wilson_ci_95(correct, n)
            condition_summaries[cond] = {
                "model_id": mid,
                "with_tools": bool(traces[0]["with_tools"]),
                "n_tasks": n,
                "correct": correct,
                "accuracy": round(correct / max(1, n), 4),
                "accuracy_wilson_95ci": list(acc_ci),
                "by_stratum": by_stratum,
                "by_domain": by_domain,
                "by_answer_type": by_answer_type,
                "total_prompt_tokens_initial": total_prompt_init,
                "mean_prompt_tokens_initial": round(total_prompt_init / max(1, n), 1),
                "total_prompt_tokens_sum": total_prompt_sum,
                "mean_prompt_tokens_sum": round(total_prompt_sum / max(1, n), 1),
                "total_generated_tokens": total_toks,
                "mean_generated_tokens": round(total_toks / max(1, n), 1),
                "tokens_per_correct": round(total_toks / correct, 1) if correct else None,
                "total_io_tokens_per_correct": round((total_prompt_sum + total_toks) / correct, 1) if correct else None,
                "condition_wall_gpu_seconds": round(wall_gpu_s, 2),
                "gpu_seconds_per_correct_wall": round(wall_gpu_s / correct, 2) if correct else None,
                "request_seconds_sum": round(req_s_sum, 2),
                "mean_latency_seconds": round(sum(lats) / max(1, len(lats)), 2),
                "median_latency_seconds": round(_stats.median(lats), 2),
                "p90_latency_seconds": round(p90, 2),
                "median_first_call_latency_seconds": round(_stats.median(first_call_lats), 2) if first_call_lats else None,
                "mean_first_call_latency_seconds": round(sum(first_call_lats) / len(first_call_lats), 2) if first_call_lats else None,
                "median_pre_tool_tokens_first_call": round(_stats.median(pre_tool_toks_list), 1) if pre_tool_toks_list else None,
                "mean_pre_tool_tokens_first_call": round(sum(pre_tool_toks_list) / len(pre_tool_toks_list), 1) if pre_tool_toks_list else None,
                "baseten_sessions_created": meta.get("baseten_sessions_created", 0),
                "baseten_sandbox_wall_seconds": round(sb_wall_s, 2),
                "baseten_calls_seconds_sum": round(sb_calls_s, 2),
                "mean_sandbox_overhead_seconds_per_tool_task": round(sb_calls_s / tasks_using_tools, 3) if tasks_using_tools else 0.0,
                "gpu_cost_usd": round(gpu_cost, 5),
                "baseten_cost_usd_upper_8gib": round(sb_cost_upper, 6),
                "total_provider_cost_usd": round(total_cost, 5),
                "provider_cost_per_correct_usd": round(total_cost / correct, 5) if correct else None,
                "total_tool_calls": total_calls,
                "duplicate_cached_calls": dup_cached_calls,
                "tasks_using_tools": tasks_using_tools,
                "unique_tools_used_count": len(tool_counts),
                "tool_call_validity_rate": round(valid_calls / total_calls, 4) if total_calls else None,
                "execution_success_rate": round(ok_calls / total_calls, 4) if total_calls else None,
                "returned_result_use_rate": round(used_calls / ok_calls, 4) if ok_calls else None,
                "unnecessary_calls_on_no_tool_correct": unnecessary_vs_no_tool,
                "unused_successful_calls": unused_ok_calls,
                "missed_opportunities": missed_opportunities,
                "tools_called_counts": dict(tool_counts),
                "call_error_classes": dict(err_counts),
                "failure_taxonomy": dict(failure_taxonomy),
                "per_task": per_task_rows,
            }

        if no_cond in per_cond_verdicts and wt_cond in per_cond_verdicts:
            wt_by_id = {str(tr["id"]): tr for tr in per_cond_traces[wt_cond]}
            ids = sorted(set(per_cond_verdicts[no_cond]) & set(per_cond_verdicts[wt_cond]))
            a_vals = [1 if per_cond_verdicts[no_cond][i]["correct"] else 0 for i in ids]
            b_vals = [1 if per_cond_verdicts[wt_cond][i]["correct"] else 0 for i in ids]
            rescues = [i for i in ids if (not per_cond_verdicts[no_cond][i]["correct"]) and per_cond_verdicts[wt_cond][i]["correct"]]
            regressions = [i for i in ids if per_cond_verdicts[no_cond][i]["correct"] and (not per_cond_verdicts[wt_cond][i]["correct"])]
            rescues_direct = [i for i in rescues if len(wt_by_id[i].get("tool_calls") or []) > 0]
            rescues_direct_ok = [
                i for i in rescues_direct if any(c["result"].get("ok") for c in (wt_by_id[i].get("tool_calls") or []))
            ]
            rescues_zero = [i for i in rescues if len(wt_by_id[i].get("tool_calls") or []) == 0]
            regressions_with_calls = [i for i in regressions if len(wt_by_id[i].get("tool_calls") or []) > 0]
            regressions_zero = [i for i in regressions if len(wt_by_id[i].get("tool_calls") or []) == 0]
            both_ok = [i for i in ids if per_cond_verdicts[no_cond][i]["correct"] and per_cond_verdicts[wt_cond][i]["correct"]]
            both_wrong = [i for i in ids if (not per_cond_verdicts[no_cond][i]["correct"]) and (not per_cond_verdicts[wt_cond][i]["correct"])]
            ci_lo, ci_hi = _paired_bootstrap_diff_pp_ci(a_vals, b_vals)
            pair_comparisons[mid] = {
                "n_paired": len(ids),
                "no_tools_correct": len(both_ok) + len(regressions),
                "with_tools_correct": len(both_ok) + len(rescues),
                "delta_correct": len(rescues) - len(regressions),
                "delta_pp": round(100.0 * (len(rescues) - len(regressions)) / max(1, len(ids)), 2),
                "delta_pp_bootstrap_95ci": [ci_lo, ci_hi],
                "rescues": rescues,
                "rescues_direct_tool_assisted": rescues_direct,
                "rescues_direct_tool_ok": rescues_direct_ok,
                "rescues_zero_tool_calls": rescues_zero,
                "regressions": regressions,
                "regressions_with_tool_calls": regressions_with_calls,
                "regressions_zero_tool_calls": regressions_zero,
                "net_direct_tool_delta_correct": len(rescues_direct) - len(regressions_with_calls),
                "both_correct": len(both_ok),
                "both_wrong": len(both_wrong),
            }

    # Cross-model paired contrasts (within no_tools and within with_tools)
    cross_model_comparisons: dict[str, Any] = {}
    arm_ids = [arm["id"] for arm in present_arms]
    for mode in ("no_tools", "with_tools"):
        for idx_a in range(len(arm_ids)):
            for idx_b in range(idx_a + 1, len(arm_ids)):
                m_a, m_b = arm_ids[idx_a], arm_ids[idx_b]
                c_a, c_b = f"{m_a}__{mode}", f"{m_b}__{mode}"
                if c_a not in per_cond_verdicts or c_b not in per_cond_verdicts:
                    continue
                ids = sorted(set(per_cond_verdicts[c_a]) & set(per_cond_verdicts[c_b]))
                a_vals = [1 if per_cond_verdicts[c_a][i]["correct"] else 0 for i in ids]
                b_vals = [1 if per_cond_verdicts[c_b][i]["correct"] else 0 for i in ids]
                ci_lo, ci_hi = _paired_bootstrap_diff_pp_ci(b_vals, a_vals)  # a - b
                key = f"{m_a}_minus_{m_b}__{mode}"
                cross_model_comparisons[key] = {
                    "n_paired": len(ids),
                    f"{m_a}_correct": sum(a_vals),
                    f"{m_b}_correct": sum(b_vals),
                    "delta_correct_a_minus_b": sum(a_vals) - sum(b_vals),
                    "delta_pp_a_minus_b": round(100.0 * (sum(a_vals) - sum(b_vals)) / max(1, len(ids)), 2),
                    "delta_pp_bootstrap_95ci": [ci_lo, ci_hi],
                }

    summary = {
        "suite": run_report.get("suite", "pilot20"),
        "baseten_canary": run_report.get("baseten_canary"),
        "elapsed_seconds": run_report.get("elapsed_seconds"),
        "conditions": condition_summaries,
        "paired_with_vs_without_tools": pair_comparisons,
        "cross_model_paired_comparisons": cross_model_comparisons,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def job_bundle(run_tag: str, tasks_sha256: str, *, suite: str = "pilot20") -> bundles.Bundle:
    if not run_tag.isidentifier():
        raise ValueError(f"--run-tag {run_tag!r} must be a plain identifier")
    spec = SUITE_SPECS[suite]
    timeout_minutes = int(spec["timeout_minutes"])
    cap_dollars = float(spec["cap_dollars"])
    mount = jobs.OUTPUT_MOUNT
    remote = f"{REMOTE_ROOT}/{run_tag}"
    budget = timeout_minutes * 60 - SHUTDOWN_BUFFER_SECONDS
    shell = (
        f"python3 -u scripts/edgethink/run_verified_solver_pilot.py run-job "
        f"--suite {suite} "
        f"--publish-dir {mount}/{remote} "
        f"--budget-seconds {budget} "
        f"--tasks-sha256 {tasks_sha256}"
    )
    prefix = "edgethink-w1-solver" if suite == "eval80" else "edgethink-p01-solver"
    return bundles.Bundle(
        name=f"{prefix}-{run_tag}".replace("_", "-"),
        flavor=FLAVOR,
        image=jobs.VLLM_IMAGE,
        timeout_minutes=timeout_minutes,
        remote=remote,
        cap_dollars=cap_dollars,
        staged_bytes=int(15e6),
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
        secrets=("HF_TOKEN", "BASETEN_API_KEY"),
        shell=shell,
    )


def submit_command(args: argparse.Namespace) -> int:
    suite = args.suite
    spec = SUITE_SPECS[suite]
    tasks_path = Path(args.tasks) if args.tasks else Path(spec["default_tasks"])
    tasks = [json.loads(ln) for ln in tasks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ensure_no_gold_fields(tasks)
    bundle = job_bundle(args.run_tag, sha256_file(tasks_path), suite=suite)
    conds = suite_conditions(suite)
    results = ("report.json", *(f"{c}.traces.jsonl" for c in conds))
    try:
        record = bundles.launch(
            bundle,
            args.bucket,
            {str(spec["tasks_bundle_name"]): tasks_path},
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
        p.add_argument("--suite", choices=sorted(SUITE_SPECS), default="pilot20")
        p.add_argument("--bucket", default="johannn05/edgethink-runs")
        p.add_argument("--run-tag", default="pilot20_run1")
        p.add_argument("--tasks", default=None)
        p.add_argument("--spent-dollars", type=float, default=0.0)
        p.add_argument("--launch", action="store_true")
        p.add_argument("--wait", action="store_true")

    r = sub.add_parser("run-job")
    r.add_argument("--suite", choices=sorted(SUITE_SPECS), default="pilot20")
    r.add_argument("--publish-dir", required=True)
    r.add_argument("--budget-seconds", type=float, required=True)
    r.add_argument("--tasks-sha256", required=True)

    s = sub.add_parser("score")
    s.add_argument("--suite", choices=sorted(SUITE_SPECS), default="pilot20")
    s.add_argument("--results-dir", required=True)
    s.add_argument("--hidden-items", default=None)
    s.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    if args.command in ("plan", "submit"):
        return submit_command(args)
    if args.command == "run-job":
        return run_job(args)
    hidden = Path(args.hidden_items) if args.hidden_items else Path(SUITE_SPECS[args.suite]["default_hidden"])
    summary = score_pilot(
        Path(args.results_dir),
        hidden,
        Path(args.out) if args.out else None,
    )
    compact = {
        "suite": summary.get("suite"),
        "baseten_canary_passed": (summary.get("baseten_canary") or {}).get("passed"),
        "paired_with_vs_without_tools": summary["paired_with_vs_without_tools"],
        "cross_model_paired_comparisons": summary.get("cross_model_paired_comparisons"),
        "conditions": {
            k: {fk: fv for fk, fv in v.items() if fk != "per_task"}
            for k, v in summary["conditions"].items()
        },
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
