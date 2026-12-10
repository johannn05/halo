"""EdgeThink standalone evaluation reproduction harness for Halo 1.3.0 / vLLM 0.32.0.

Runs cleanly inside ``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` on a single GPU with:
- ZERO additional pip packages
- ZERO private credentials required for public models/datasets
- ZERO modifications to protected upstream Halo files
- Explicit ``--report_to=none`` support (no external logging or uploads)
- Strict output isolation outside the repository tree (defaults to ``/tmp/edgethink_eval_out``)
- Support for BOTH an existing external ``VLLM_SERVER_URL`` AND automatic local ``vllm serve``

Single-model evaluation (``finetune.eval_command``):
    python3 scripts/edgethink/reproduce_eval.py \\
        --model <HF_MODEL_REPO_OR_PATH> \\
        --eval-file <NON_SEALED_EVAL_JSONL> \\
        --out-dir /tmp/edgethink_eval_out \\
        --seed 0 --report_to=none

Side-by-side base vs trained reproduction (``run.command``):
    python3 scripts/edgethink/reproduce_eval.py \\
        --base-model google/gemma-4-E4B-it \\
        --trained-model <HF_MODEL_REPO_OR_PATH> \\
        --eval-file <NON_SEALED_EVAL_JSONL> \\
        --out-dir /tmp/edgethink_eval_out \\
        --seed 0 --report_to=none
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics as _stats
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

DEFAULT_OUT_DIR = "/tmp/edgethink_eval_out"
DEFAULT_PORT = 8000
DEFAULT_SERVED_NAME = "edgethink-eval"
DEFAULT_MAX_MODEL_LEN = 16384
DEFAULT_MAX_NUM_BATCHED_TOKENS = 16384
DEFAULT_MAX_TOKENS = 6144
DEFAULT_CONCURRENCY = 8
DEFAULT_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
_SEALED_DIR = (REPO_ROOT / "reference").resolve()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def validate_out_dir(out_dir: Path, *, repo_root: Path = REPO_ROOT) -> Path:
    """Refuse writing outputs inside the repository checkout tree."""
    resolved = out_dir.resolve()
    if _is_relative_to(resolved, repo_root):
        raise ValueError(
            f"--out-dir ({resolved}) lies inside the repository tree ({repo_root}); "
            f"write outputs outside the repo (e.g. /tmp/edgethink_eval_out)."
        )
    return resolved


def validate_eval_file(eval_file: Path) -> Path:
    """Refuse reading from the sealed ``reference/`` directory."""
    resolved = eval_file.resolve()
    if _is_relative_to(resolved, _SEALED_DIR):
        raise ValueError(f"--eval-file ({resolved}) must not reference sealed directory {_SEALED_DIR}")
    if not resolved.is_file():
        raise FileNotFoundError(f"eval file not found: {resolved}")
    return resolved


def load_eval_items(
    *,
    eval_file: Optional[Path] = None,
    eval_dataset: Optional[str] = None,
    eval_dataset_file: str = "dev_math.jsonl",
    eval_dataset_revision: Optional[str] = None,
    smoke_limit: Optional[int] = None,
    anonymous: bool = False,
) -> list[dict[str, Any]]:
    """Load non-sealed evaluation items from a local JSONL file or public HF dataset repo."""
    if eval_file is not None:
        path = validate_eval_file(eval_file)
    elif eval_dataset:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        dl_kwargs: dict[str, Any] = {
            "repo_id": eval_dataset,
            "filename": eval_dataset_file,
            "repo_type": "dataset",
            "revision": eval_dataset_revision,
        }
        if anonymous:
            dl_kwargs["token"] = False
        try:
            downloaded = hf_hub_download(**dl_kwargs)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if "401" in msg or "403" in msg or "gated" in msg.lower():
                raise RuntimeError(
                    f"HF Hub access refused for {eval_dataset!r} (anonymous={anonymous}). "
                    "Distinguish public ungated datasets (anonymous reproduction) from upstream gated "
                    "repositories requiring legitimate license acceptance and a read-only HF_TOKEN."
                ) from exc
            raise
        path = Path(downloaded)
    else:
        raise ValueError("either --eval-file or --eval-dataset must be provided")

    items = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if smoke_limit is not None:
        if smoke_limit <= 0:
            raise ValueError(f"--smoke-limit must be positive, got {smoke_limit}")
        items = items[:smoke_limit]
    if not items:
        raise ValueError(f"no evaluation items loaded from {path}")
    if any("problem_pointer" in it and not (it.get("problem") or it.get("question") or it.get("prompt")) for it in items):
        raise ValueError(
            f"{path} contains hash-verified pointer records without reconstructed prompt text; "
            "either evaluate a direct-text suite (e.g. eval/cal72_dev.jsonl or eval/style_controlled_math_60.jsonl) "
            "or reconstruct pointer rows first via scripts/edgethink/build_dataset_release_bundle.py."
        )
    return items


def build_user_prompt(item: Mapping[str, Any]) -> str:
    """Format an evaluation prompt consistently with Gemma-4's boxed final-answer convention."""
    text = str(item.get("problem") or item.get("question") or item.get("prompt") or "").strip()
    if not text:
        raise ValueError(f"item {item.get('id')!r} has empty problem/question/prompt")
    ans_type = str(item.get("answer_type") or "math").lower()
    if "\\boxed{" not in text:
        if ans_type == "mcq":
            text = f"{text}\n\nPut only the single option letter (A, B, C, or D) in \\boxed{{}}."
        else:
            text = f"{text}\n\nPut your final answer in \\boxed{{}}."
    return text


def grade_response(item: Mapping[str, Any], raw_content: str, reasoning_text: str = "") -> dict[str, Any]:
    """Deterministically grade a response locally using Halo/EdgeThink math & STEM graders."""
    from evaluation.parsing import answers_match, extract_boxed_answer, parse_gemma4_thinking  # noqa: PLC0415
    import unboxed_answer_audit as unboxed_audit  # noqa: PLC0415

    ans_type = str(item.get("answer_type") or "math").lower()
    gold = item.get("gold") if "gold" in item else item.get("answer")
    if gold is None:
        return {"gradable": False, "correct": None, "relaxed_correct": None, "extracted": None, "reason": "no_gold_in_item"}

    # Prefer explicit post-channel content; fall back to splitting Gemma-4 tags if server had no reasoning parser
    visible = raw_content or ""
    if "<channel|>" in visible:
        parsed = parse_gemma4_thinking(visible)
        visible = parsed.answer_text or ""
    visible = visible.replace("<turn|>", "").replace("<eos>", "").strip()

    canonical = (
        f"<|channel>thought\n{reasoning_text}<channel|>{visible}"
        if reasoning_text or "<|channel>" not in visible
        else visible
    )

    if ans_type == "math":
        extracted = extract_boxed_answer(visible) if visible else None
        strict_ok = bool(extracted is not None and answers_match(extracted, str(gold)))
        relaxed_hit = extracted if strict_ok else unboxed_audit.relaxed_match(canonical, str(gold))
        relaxed_ok = bool(strict_ok or relaxed_hit is not None)
        reason = (
            "sympy_math_match"
            if strict_ok
            else ("no_boxed_in_visible_answer" if extracted is None else "math_mismatch")
        )
        return {
            "gradable": True,
            "correct": strict_ok,
            "relaxed_correct": relaxed_ok,
            "extracted": extracted,
            "relaxed_extracted": relaxed_hit,
            "reason": reason,
        }

    # For non-math STEM / MCQ items, delegate to wave_g_verify.verify_answer_v2
    import wave_g_verify as verify  # noqa: PLC0415

    norm_item = {
        "id": str(item.get("id") or ""),
        "answer_type": ans_type,
        "gold": gold,
        "gold_unit": item.get("gold_unit"),
        "tolerance": item.get("tolerance", item.get("relative_tolerance")),
        "relative_tolerance": item.get("relative_tolerance"),
    }
    res = verify.verify_answer_v2(norm_item, canonical)
    ok = bool(res.get("correct"))
    return {
        "gradable": True,
        "correct": ok,
        "relaxed_correct": ok,
        "extracted": res.get("extracted"),
        "relaxed_extracted": res.get("extracted"),
        "reason": str(res.get("reason") or ""),
    }


def _http_get_json(url: str, timeout: float = 10.0) -> tuple[int, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as reply:
        raw = reply.read().decode("utf-8", errors="replace")
        try:
            return int(reply.status), json.loads(raw)
        except json.JSONDecodeError:
            return int(reply.status), raw


def _http_post_json(url: str, body: Mapping[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as reply:
        return json.loads(reply.read().decode("utf-8"))


def server_healthy(base_url: str) -> bool:
    url = base_url.rstrip("/")
    for endpoint in ("/health", "/v1/models"):
        try:
            status, _ = _http_get_json(f"{url}{endpoint}", timeout=5.0)
            if status == 200:
                return True
        except (urllib.error.URLError, OSError):
            continue
    return False


def discover_served_model_name(base_url: str, fallback: str) -> str:
    try:
        status, body = _http_get_json(f"{base_url.rstrip('/')}/v1/models", timeout=10.0)
        if status == 200 and isinstance(body, Mapping):
            data = body.get("data") or []
            if data and isinstance(data[0], Mapping) and data[0].get("id"):
                return str(data[0]["id"])
    except (urllib.error.URLError, OSError):
        pass
    return fallback


def build_local_vllm_serve_command(
    model: str,
    *,
    revision: Optional[str],
    port: int,
    served_model_name: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    max_num_batched_tokens: int = DEFAULT_MAX_NUM_BATCHED_TOKENS,
    reasoning_parser: Optional[str] = "gemma4",
) -> list[str]:
    cmd = [
        "vllm", "serve", model,
        "--port", str(port),
        "--served-model-name", served_model_name,
        "--dtype", "bfloat16",
        "--max-model-len", str(max_model_len),
        "--max-num-batched-tokens", str(max_num_batched_tokens),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--enable-prefix-caching",
    ]
    if revision:
        cmd.extend(["--revision", revision])
    if reasoning_parser:
        cmd.extend(["--reasoning-parser", reasoning_parser])
    return cmd


def start_local_vllm_server(
    model: str,
    *,
    revision: Optional[str],
    port: int,
    served_model_name: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    log_path: Path,
    startup_timeout: float = 420.0,
    max_num_batched_tokens: int = DEFAULT_MAX_NUM_BATCHED_TOKENS,
    reasoning_parser: Optional[str] = "gemma4",
    anonymous: bool = False,
) -> subprocess.Popen[str]:
    cmd = build_local_vllm_serve_command(
        model,
        revision=revision,
        port=port,
        served_model_name=served_model_name,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_batched_tokens=max_num_batched_tokens,
        reasoning_parser=reasoning_parser,
    )
    env = dict(os.environ)
    if anonymous:
        for secret_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
            env.pop(secret_key, None)
    env.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT, text=True, env=env)
    proc._edgethink_log = log_handle  # type: ignore[attr-defined]
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_handle.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            tail_txt = "\n".join(tail)
            if "401" in tail_txt or "403" in tail_txt or "gated" in tail_txt.lower():
                raise RuntimeError(
                    f"local vllm serve failed due to HF Hub auth/gating (anonymous={anonymous}): {tail[-6:]}"
                )
            raise RuntimeError(f"local vllm serve exited rc={proc.returncode}: {tail[-6:]}")
        if server_healthy(base_url):
            return proc
        time.sleep(2.0)
    stop_local_vllm_server(proc)
    raise RuntimeError(f"local vllm serve did not become healthy within {startup_timeout}s")


def stop_local_vllm_server(proc: Optional[subprocess.Popen[str]]) -> None:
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


def evaluate_against_server(
    *,
    base_url: str,
    served_model_name: str,
    items: Sequence[Mapping[str, Any]],
    seed: int,
    max_tokens: int,
    concurrency: int,
    enable_thinking: bool = True,
    post_fn: Callable[[str, Mapping[str, Any]], dict[str, Any]] = _http_post_json,
) -> dict[str, Any]:
    """Evaluate all items concurrently against an OpenAI-compatible vLLM endpoint."""
    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"
    t0 = time.monotonic()

    def _one(idx_item: tuple[int, Mapping[str, Any]]) -> dict[str, Any]:
        idx, item = idx_item
        prompt_text = build_user_prompt(item)
        payload: dict[str, Any] = {
            "model": served_model_name,
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": int(max_tokens),
            "seed": int(seed) + idx,
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
            **DEFAULT_SAMPLING,
        }
        t_req = time.monotonic()
        resp = post_fn(endpoint, payload)
        req_s = round(time.monotonic() - t_req, 3)
        choice = resp["choices"][0]
        msg = choice.get("message") or {}
        usage = resp.get("usage") or {}
        reasoning_text = str(msg.get("reasoning") if msg.get("reasoning") is not None else (msg.get("reasoning_content") or ""))
        content_text = str(msg.get("content") or "")
        verdict = grade_response(item, content_text, reasoning_text=reasoning_text)
        return {
            "id": str(item.get("id") or f"item-{idx}"),
            "seed": int(seed) + idx,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "finish_reason": choice.get("finish_reason"),
            "truncated": choice.get("finish_reason") == "length",
            "wall_seconds": req_s,
            "reasoning_chars": len(reasoning_text),
            "content_text": content_text,
            "verdict": verdict,
        }

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        records = list(pool.map(_one, enumerate(items)))

    elapsed = round(time.monotonic() - t0, 2)
    gradable = [r for r in records if r["verdict"]["gradable"]]
    correct = sum(1 for r in gradable if r["verdict"]["correct"])
    relaxed_correct = sum(1 for r in gradable if r["verdict"].get("relaxed_correct"))
    boxed_valid = sum(1 for r in gradable if r["verdict"].get("extracted") is not None)
    truncated = sum(1 for r in records if r["truncated"])
    total_comp = sum(r["completion_tokens"] for r in records)
    lats = [r["wall_seconds"] for r in records]
    return {
        "n_items": len(records),
        "n_gradable": len(gradable),
        "strict_correct": correct,
        "strict_accuracy": round(correct / len(gradable), 4) if gradable else None,
        "relaxed_correct": relaxed_correct,
        "relaxed_accuracy": round(relaxed_correct / len(gradable), 4) if gradable else None,
        "valid_format_rate": round(boxed_valid / len(gradable), 4) if gradable else None,
        "tokens_per_correct_strict": round(total_comp / correct, 2) if correct else None,
        "tokens_per_correct_relaxed": round(total_comp / relaxed_correct, 2) if relaxed_correct else None,
        "truncation_count": truncated,
        "truncation_rate": round(truncated / max(1, len(records)), 4),
        "total_completion_tokens": total_comp,
        "mean_completion_tokens": round(total_comp / max(1, len(records)), 1),
        "median_latency_seconds": round(_stats.median(lats), 3) if lats else None,
        "wall_seconds": elapsed,
        "records": records,
    }


def evaluate_one_model(
    *,
    label: str,
    model: str,
    revision: Optional[str],
    items: Sequence[Mapping[str, Any]],
    out_dir: Path,
    server_url: Optional[str],
    served_model_name: Optional[str],
    port: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    seed: int,
    max_tokens: int,
    concurrency: int,
    reasoning_parser: Optional[str],
    max_num_batched_tokens: int = DEFAULT_MAX_NUM_BATCHED_TOKENS,
    anonymous: bool = False,
    start_server_fn: Callable[..., subprocess.Popen[str]] = start_local_vllm_server,
    stop_server_fn: Callable[[Optional[subprocess.Popen[str]]], None] = stop_local_vllm_server,
    post_fn: Callable[[str, Mapping[str, Any]], dict[str, Any]] = _http_post_json,
) -> dict[str, Any]:
    """Run evaluation on one model via external ``VLLM_SERVER_URL`` or automatic local ``vllm serve``."""
    proc: Optional[subprocess.Popen[str]] = None
    startup_seconds = 0.0
    if server_url:
        mode = "external_vllm_server_url"
        base_url = server_url.rstrip("/")
        if not server_healthy(base_url):
            raise RuntimeError(f"external VLLM_SERVER_URL {base_url!r} did not pass /health or /v1/models check")
        resolved_name = served_model_name or discover_served_model_name(base_url, model)
    else:
        mode = "local_vllm_serve"
        base_url = f"http://127.0.0.1:{port}"
        resolved_name = served_model_name or DEFAULT_SERVED_NAME
        t_srv = time.monotonic()
        srv_kwargs: dict[str, Any] = {
            "revision": revision,
            "port": port,
            "served_model_name": resolved_name,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "log_path": out_dir / f"vllm_{label}.log",
            "reasoning_parser": reasoning_parser,
        }
        if start_server_fn is start_local_vllm_server:
            srv_kwargs["max_num_batched_tokens"] = max_num_batched_tokens
            srv_kwargs["anonymous"] = anonymous
        proc = start_server_fn(model, **srv_kwargs)
        startup_seconds = round(time.monotonic() - t_srv, 2)

    try:
        res = evaluate_against_server(
            base_url=base_url,
            served_model_name=resolved_name,
            items=items,
            seed=seed,
            max_tokens=max_tokens,
            concurrency=concurrency,
            post_fn=post_fn,
        )
    finally:
        stop_server_fn(proc)

    preds_path = out_dir / f"predictions_{label}.jsonl"
    with open(preds_path, "w", encoding="utf-8", newline="\n") as fh:
        for rec in res["records"]:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {k: v for k, v in res.items() if k != "records"}
    summary |= {
        "label": label,
        "model": model,
        "revision": revision,
        "server_mode": mode,
        "server_url": base_url,
        "served_model_name": resolved_name,
        "server_startup_seconds": startup_seconds,
        "predictions_file": str(preds_path),
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EdgeThink standalone evaluation reproduction harness.")
    p.add_argument("--model", default=None, help="Single model Hub ID or local path (finetune.eval_command mode).")
    p.add_argument("--revision", default=None, help="Optional Hub revision for --model.")
    p.add_argument("--base-model", default=None, help="Base model Hub ID or local path (side-by-side mode).")
    p.add_argument("--base-revision", default=None, help="Optional Hub revision for --base-model.")
    p.add_argument("--trained-model", default=None, help="Trained model Hub ID or local path (side-by-side mode).")
    p.add_argument("--trained-revision", default=None, help="Optional Hub revision for --trained-model.")
    p.add_argument("--eval-file", default=None, help="Path to local non-sealed evaluation JSONL.")
    p.add_argument("--eval-dataset", default=None, help="Public HF dataset repo ID holding the eval JSONL.")
    p.add_argument("--eval-dataset-file", default="dev_math.jsonl", help="Filename inside --eval-dataset.")
    p.add_argument("--eval-dataset-revision", default=None, help="Optional revision for --eval-dataset.")
    p.add_argument("--smoke-limit", type=int, default=None, help="Optional cap on number of eval items (smoke mode).")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory strictly OUTSIDE the repository tree.")
    p.add_argument("--server-url", default=None, help="External vLLM base URL (defaults to VLLM_SERVER_URL env var).")
    p.add_argument("--served-model-name", default=None, help="Override served model name sent in OpenAI requests.")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help="Local vllm serve port when VLLM_SERVER_URL is unset.")
    p.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    p.add_argument("--max-num-batched-tokens", type=int, default=DEFAULT_MAX_NUM_BATCHED_TOKENS)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reasoning-parser", default="gemma4", help="vLLM reasoning parser (empty string to disable).")
    p.add_argument("--anonymous", action="store_true", help="Force token=False and unset HF auth tokens for clean unauthenticated repro.")
    p.add_argument("--report_to", default="none", help="Logging integration; must be 'none' (no external uploads).")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if str(args.report_to).lower() != "none":
        raise ValueError(f"--report_to must be 'none' for credential-free reproduction, got {args.report_to!r}")

    out_dir = validate_out_dir(Path(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    server_url = args.server_url or os.environ.get("VLLM_SERVER_URL") or None
    reasoning_parser = args.reasoning_parser or None

    paired = bool(args.base_model or args.trained_model)
    if paired and args.model:
        raise ValueError("pass either --model OR (--base-model and --trained-model), not both")
    if paired:
        if not (args.base_model and args.trained_model):
            raise ValueError("side-by-side mode requires both --base-model and --trained-model")
        if server_url:
            raise ValueError("external VLLM_SERVER_URL serves one model; use single --model mode or unset VLLM_SERVER_URL")
        targets = [
            ("base", args.base_model, args.base_revision),
            ("trained", args.trained_model, args.trained_revision),
        ]
    else:
        if not args.model:
            raise ValueError("pass --model <id-or-path> or --base-model/--trained-model")
        targets = [("model", args.model, args.revision)]

    items = load_eval_items(
        eval_file=Path(args.eval_file) if args.eval_file else None,
        eval_dataset=args.eval_dataset,
        eval_dataset_file=args.eval_dataset_file,
        eval_dataset_revision=args.eval_dataset_revision,
        smoke_limit=args.smoke_limit,
        anonymous=bool(args.anonymous),
    )

    started = time.monotonic()
    results: dict[str, Any] = {}
    for label, model_ref, rev in targets:
        results[label] = evaluate_one_model(
            label=label,
            model=model_ref,
            revision=rev,
            items=items,
            out_dir=out_dir,
            server_url=server_url,
            served_model_name=args.served_model_name,
            port=args.port,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            seed=args.seed,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            reasoning_parser=reasoning_parser,
            max_num_batched_tokens=args.max_num_batched_tokens,
            anonymous=bool(args.anonymous),
        )

    summary: dict[str, Any] = {
        "schema": "edgethink.reproduce_eval.v1",
        "report_to": "none",
        "anonymous": bool(args.anonymous),
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "sampling": DEFAULT_SAMPLING,
        "eval_source": str(args.eval_file or args.eval_dataset),
        "n_items": len(items),
        "out_dir": str(out_dir),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "results": results,
    }
    if paired and results["base"]["strict_accuracy"] is not None and results["trained"]["strict_accuracy"] is not None:
        summary["delta_trained_minus_base_pp"] = round(
            (results["trained"]["strict_accuracy"] - results["base"]["strict_accuracy"]) * 100.0, 2
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
