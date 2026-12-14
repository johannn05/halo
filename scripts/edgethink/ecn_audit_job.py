"""Inside a Hugging Face job: serve the open-weights ECN auditor with vLLM and answer an audit request file.

    python3 -u scripts/edgethink/ecn_audit_job.py --requests requests.jsonl --out responses.jsonl

Standard library only, so it runs under the vLLM image's ``python3``. The server is the image's own ``vllm serve``;
sampling is greedy and no grammar or guided decoding is used, so a reply is whatever text the auditor wrote. With
``--fallback-model`` a primary that cannot be served, or answers no request, is replaced once by the fallback.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

AUDITOR_MODEL = "openai/gpt-oss-120b"
AUDITOR_REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
AUDITOR_LICENSE = "apache-2.0"
FALLBACK_MODEL = "Qwen/Qwen3-32B"
FALLBACK_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
FALLBACK_LICENSE = "apache-2.0"
SERVED_NAME = "ecn-auditor"
PORT = 8000
MAX_MODEL_LEN = 32768
GPU_MEMORY_UTILIZATION = "0.92"
READY_TIMEOUT_SECONDS = 1500
# The primary's download and load are boxed when a fallback stands behind it, so a model the image cannot serve
# does not use up the job.
PRIMARY_READY_SECONDS = 600
# Qwen3 thinks inside <think> tags; the parser keeps them out of ``content``, which must be the JSON reply alone.
SERVE_ARGUMENTS = {FALLBACK_MODEL: ("--reasoning-parser", "qwen3")}
REQUEST_TIMEOUT_SECONDS = 1800.0
CONCURRENCY = 48
# Frozen with the gate: the pilot and the scaled pass must run the auditor the same way.
SAMPLING = {"temperature": 0.0, "seed": 20261207, "max_tokens": 6144, "reasoning_effort": "medium"}


def serve_command(model: str, revision: str) -> list[str]:
    return [
        "vllm", "serve", model, "--revision", revision,
        "--port", str(PORT),
        "--served-model-name", SERVED_NAME,
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", GPU_MEMORY_UTILIZATION,
        *SERVE_ARGUMENTS.get(model, ()),
    ]  # fmt: skip


def chat_body(request: Mapping[str, Any]) -> dict[str, Any]:
    """The ``/v1/chat/completions`` body of one audit request."""
    return {"model": SERVED_NAME, "messages": list(request["messages"]), **SAMPLING}


def response_record(request: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
    """What is kept of one reply: the final text, the finish reason and the usage. Reasoning text is dropped."""
    choice = (payload.get("choices") or [{}])[0]
    usage = payload.get("usage") or {}
    return {
        "id": request["id"],
        "content": (choice.get("message") or {}).get("content"),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def _healthy() -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as reply:
            return reply.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _ask(request: Mapping[str, Any]) -> dict[str, Any]:
    call = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(chat_body(request)).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(call, timeout=REQUEST_TIMEOUT_SECONDS) as reply:
            return response_record(request, json.loads(reply.read().decode("utf-8")))
    except Exception as error:  # noqa: BLE001 - a failed request is an abstention, not a lost job
        return {"id": request["id"], "content": None, "error": f"{type(error).__name__}: {error}"[:500]}


def _collect(requests: Sequence[Mapping[str, Any]], deadline: Optional[float]) -> list[dict[str, Any]]:
    """One record per request, in request order; a request unanswered at ``deadline`` gets an error record."""
    pool = ThreadPoolExecutor(max_workers=CONCURRENCY)
    futures = [pool.submit(_ask, request) for request in requests]
    records = []
    for request, future in zip(requests, futures, strict=True):
        try:
            records.append(future.result(None if deadline is None else max(0.0, deadline - time.monotonic())))
        except FutureTimeout:
            future.cancel()
            records.append({"id": request["id"], "content": None, "error": "not answered before the job's deadline"})
    pool.shutdown(wait=False, cancel_futures=True)
    return records


def serve_and_audit(
    requests_path: Path,
    out_path: Path,
    model: str,
    revision: str,
    log_path: Path,
    *,
    ready_timeout: float = READY_TIMEOUT_SECONDS,
    deadline: Optional[float] = None,
) -> dict[str, Any]:
    """Answer every request once and write one record per request, in request order.

    ``deadline`` is a ``time.monotonic`` value past which unanswered requests are written as failed, so a slow
    pass keeps what it has. Raises ``RuntimeError`` when the server exits early, is not ready within
    ``ready_timeout`` seconds, or answers no request at all; nothing is written then.
    """
    requests = [json.loads(line) for line in requests_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    started = time.monotonic()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        server = subprocess.Popen(serve_command(model, revision), stdout=log, stderr=subprocess.STDOUT)
        try:
            while not _healthy():
                if server.poll() is not None:
                    raise RuntimeError(f"vllm serve exited with {server.returncode} before it was ready")
                if time.monotonic() - started > ready_timeout:
                    raise RuntimeError(f"vllm serve was not ready after {ready_timeout:.0f} s")
                time.sleep(10)
            ready = time.monotonic() - started
            records = _collect(requests, deadline)
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
    if requests and all("error" in record for record in records):
        raise RuntimeError(f"no request was answered, e.g. {records[0]['error']}")
    with open(out_path, "w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "model": model,
        "revision": revision,
        "sampling": SAMPLING,
        "requests": len(requests),
        "failed_requests": sum("error" in record for record in records),
        "server_ready_seconds": round(ready, 1),
        "wall_seconds": round(time.monotonic() - started, 1),
        "prompt_tokens": sum(int(record.get("prompt_tokens") or 0) for record in records),
        "completion_tokens": sum(int(record.get("completion_tokens") or 0) for record in records),
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=AUDITOR_MODEL)
    parser.add_argument("--revision", default=AUDITOR_REVISION)
    parser.add_argument("--fallback-model", help="served once in place of a primary that fails technically")
    parser.add_argument("--fallback-revision")
    parser.add_argument("--deadline-minutes", type=float, help="from the start of this process; later requests fail")
    args = parser.parse_args(argv)
    if bool(args.fallback_model) != bool(args.fallback_revision):
        parser.error("--fallback-model and --fallback-revision go together")
    deadline = None if args.deadline_minutes is None else time.monotonic() + 60.0 * args.deadline_minutes
    log_path = args.out.with_suffix(".server.log")
    primary_failure = None
    try:
        summary = serve_and_audit(
            args.requests, args.out, args.model, args.revision, log_path, deadline=deadline,
            ready_timeout=PRIMARY_READY_SECONDS if args.fallback_model else READY_TIMEOUT_SECONDS,
        )  # fmt: skip
    except RuntimeError as error:
        print(f"auditor {args.model} failed: {error}", flush=True)
        if not args.fallback_model:
            return 1
        primary_failure = {"model": args.model, "revision": args.revision, "error": str(error)}
        try:
            summary = serve_and_audit(
                args.requests, args.out, args.fallback_model, args.fallback_revision,
                args.out.with_suffix(".fallback.server.log"), deadline=deadline,
                ready_timeout=READY_TIMEOUT_SECONDS,
            )  # fmt: skip
        except RuntimeError as fallback_error:
            print(f"auditor {args.fallback_model} failed: {fallback_error}", flush=True)
            return 1
    summary["primary_failure"] = primary_failure
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
