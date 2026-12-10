"""EdgeThink Reasoning-Budget Closure evaluation harness (Condition A cutoff vs Condition B closure).

Compares two matched inference policies at IDENTICAL total generation token budgets ``B_total``:
- **Condition A (Hard Total-Token Cutoff):** ``max_tokens = B_total``, no ``thinking_token_budget``.
- **Condition B (Explicit Reasoning-Budget Closure):** ``max_tokens = B_total``,
  ``thinking_token_budget = B_total - answer_reserve_tokens`` (forcing Gemma-4's single ``<channel|>``
  close token via vLLM 0.32.0 Model Runner V2 patches + ``--reasoning-parser gemma4``).

Native Support Status (halo:vllm-0.32.0-1.3.0):
- Verified in docs/code: ``--reasoning-parser gemma4`` + ``thinking_token_budget`` on
  ``/v1/chat/completions`` (``halo/environments/rollouts/engine_wire.py::_thinking_cap_fields``,
  ``docker/vllm/patches/vllm_reasoning_forced_end_patch.py``).
- Unverified without GPU: whether ``/v1/completions`` accepts ``thinking_token_budget``; a mandatory
  16-prompt live smoke gate ($0.40 on H3-QAT-4 at B=1,024) verifies this and falls back to
  ``/v1/chat/completions`` with the pinned Gemma-4 template if ``/v1/completions`` returns HTTP 400.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Optional, Sequence

GEMMA4_REASONING_PARSER = "gemma4"
GEMMA4_THOUGHT_OPEN = "<|channel>thought"
GEMMA4_CHANNEL_CLOSE = "<channel|>"
GEMMA4_CHANNEL_CLOSE_TOKEN_ID = 101

DEFAULT_TOTAL_BUDGETS = (1024, 2048, 4096)
DEFAULT_ANSWER_RESERVE_TOKENS = 256
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def build_reasoning_serve_command(
    model_dir: str,
    *,
    port: int = 8000,
    max_model_len: int = 16384,
    max_num_batched_tokens: int = 16384,
    gpu_memory_utilization: float = 0.85,
    enable_reasoning_parser: bool = True,
) -> list[str]:
    """Construct the native vLLM 0.32.0 serve command with optional ``--reasoning-parser gemma4``."""
    cmd = [
        "vllm", "serve", str(model_dir),
        "--port", str(port),
        "--dtype", "bfloat16",
        "--max-model-len", str(max_model_len),
        "--max-num-batched-tokens", str(max_num_batched_tokens),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
    ]
    if enable_reasoning_parser:
        cmd.extend(["--reasoning-parser", GEMMA4_REASONING_PARSER])
    return cmd


def build_matched_request_payload(
    *,
    condition: str,
    model_name: str,
    total_budget_tokens: int,
    seed: int,
    answer_reserve_tokens: int = DEFAULT_ANSWER_RESERVE_TOKENS,
    endpoint: str = "chat_completions",
    prompt: Optional[str] = None,
    messages: Optional[Sequence[Mapping[str, Any]]] = None,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
) -> dict[str, Any]:
    """Build matched Condition A (hard cutoff) or Condition B (explicit closure) request payloads.

    Both conditions receive the EXACT same ``max_tokens = total_budget_tokens`` and sampling parameters.
    Condition B adds ``thinking_token_budget = total_budget_tokens - answer_reserve_tokens``.
    """
    if condition not in ("cutoff_a", "closure_b"):
        raise ValueError(f"condition must be 'cutoff_a' or 'closure_b', got {condition!r}")
    if total_budget_tokens < 64:
        raise ValueError(f"total_budget_tokens must be >= 64, got {total_budget_tokens}")
    if condition == "closure_b" and not (0 < answer_reserve_tokens < total_budget_tokens):
        raise ValueError(
            f"answer_reserve_tokens ({answer_reserve_tokens}) must lie strictly in (0, {total_budget_tokens})"
        )

    payload: dict[str, Any] = {
        "model": model_name,
        "max_tokens": int(total_budget_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "seed": int(seed),
    }
    if endpoint == "chat_completions":
        if not messages:
            raise ValueError("messages required for /v1/chat/completions endpoint")
        payload["messages"] = [dict(m) for m in messages]
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    elif endpoint == "completions":
        if not prompt:
            raise ValueError("prompt required for /v1/completions endpoint")
        payload["prompt"] = prompt
        payload["skip_special_tokens"] = False
    else:
        raise ValueError(f"unsupported endpoint {endpoint!r}")

    if condition == "closure_b":
        payload["thinking_token_budget"] = int(total_budget_tokens - answer_reserve_tokens)
    return payload


def inspect_channel_structure(text: str, *, thinking_open_in_prompt: bool = True) -> dict[str, Any]:
    """Audit Gemma-4 ``<|channel>thought`` / ``<channel|>`` transitions and boxed placement.

    Detects:
    - unclosed thought channels (zero ``<channel|>`` when thinking was opened)
    - duplicate/nested thought openers or multiple ``<channel|>`` closures
    - empty visible answer after closure
    - boxed answer trapped inside thought vs emitted in visible answer channel
    """
    open_count = text.count(GEMMA4_THOUGHT_OPEN)
    close_count = text.count(GEMMA4_CHANNEL_CLOSE)
    effective_opens = open_count + (1 if thinking_open_in_prompt and open_count == 0 else 0)

    anomalies: list[str] = []
    if open_count > 1:
        anomalies.append("duplicate_thought_open")
    if close_count == 0:
        anomalies.append("unclosed_thought_channel")
    elif close_count > 1:
        anomalies.append("multiple_channel_close")

    if close_count >= 1:
        thought_part, answer_part = text.split(GEMMA4_CHANNEL_CLOSE, 1)
    else:
        thought_part, answer_part = text, ""

    thought_part = thought_part.replace(GEMMA4_THOUGHT_OPEN, "").strip()
    answer_part = answer_part.replace("<turn|>", "").strip()

    if close_count >= 1 and not answer_part:
        anomalies.append("empty_answer_after_closure")

    boxed_in_answer = _BOXED_RE.findall(answer_part)
    boxed_in_thought = _BOXED_RE.findall(thought_part)
    if not boxed_in_answer and boxed_in_thought:
        anomalies.append("boxed_only_in_thought")

    return {
        "effective_opens": effective_opens,
        "close_count": close_count,
        "thought_closed": close_count >= 1,
        "malformed_transition": len(anomalies) > 0,
        "anomalies": anomalies,
        "thought_chars": len(thought_part),
        "answer_chars": len(answer_part),
        "boxed_answer": boxed_in_answer[-1].strip() if boxed_in_answer else None,
        "boxed_in_thought_only": bool(boxed_in_thought and not boxed_in_answer),
    }


def _default_strict_grader(extracted: Optional[str], gold: str) -> bool:
    if extracted is None:
        return False
    e, g = extracted.strip(), str(gold).strip()
    if e == g:
        return True
    try:
        return abs(float(e) - float(g)) <= 1e-6 * max(abs(float(g)), 1.0)
    except ValueError:
        return False


def score_budget_condition(
    records: Sequence[Mapping[str, Any]],
    golds: Mapping[str, str],
    *,
    grader: Callable[[Optional[str], str], bool] = _default_strict_grader,
) -> dict[str, Any]:
    """Score one condition (A cutoff or B closure) at a single total token budget."""
    n = len(records)
    if n == 0:
        raise ValueError("records must be non-empty")

    strict_correct = 0
    boxed_valid = 0
    truncated = 0
    unclosed = 0
    malformed = 0
    empty_after_close = 0
    total_tokens = 0
    thought_tokens = 0
    answer_tokens = 0

    for rec in records:
        pid = str(rec["id"])
        if pid not in golds:
            raise ValueError(f"missing gold for prompt {pid!r}")
        info = inspect_channel_structure(
            str(rec.get("text", "")),
            thinking_open_in_prompt=bool(rec.get("thinking_open_in_prompt", True)),
        )
        if info["boxed_answer"] is not None:
            boxed_valid += 1
            if grader(info["boxed_answer"], golds[pid]):
                strict_correct += 1
        if rec.get("truncated") or rec.get("finish_reason") == "length":
            truncated += 1
        if not info["thought_closed"]:
            unclosed += 1
        if info["malformed_transition"]:
            malformed += 1
        if "empty_answer_after_closure" in info["anomalies"]:
            empty_after_close += 1

        tot_t = int(rec.get("completion_tokens", 0))
        th_t = int(rec.get("thought_tokens", 0))
        ans_t = int(rec.get("answer_tokens", max(0, tot_t - th_t)))
        total_tokens += tot_t
        thought_tokens += th_t
        answer_tokens += ans_t

    return {
        "n": n,
        "strict_correct": strict_correct,
        "strict_accuracy": round(strict_correct / n, 5),
        "boxed_valid_rate": round(boxed_valid / n, 5),
        "truncation_rate": round(truncated / n, 5),
        "unclosed_thought_rate": round(unclosed / n, 5),
        "malformed_transition_rate": round(malformed / n, 5),
        "empty_answer_after_closure_rate": round(empty_after_close / n, 5),
        "mean_total_tokens": round(total_tokens / n, 2),
        "mean_thought_tokens": round(thought_tokens / n, 2),
        "mean_answer_tokens": round(answer_tokens / n, 2),
        "tokens_per_strict_correct": round(total_tokens / strict_correct, 2) if strict_correct else None,
    }


def compare_cutoff_vs_closure(
    cutoff_a_records: Sequence[Mapping[str, Any]],
    closure_b_records: Sequence[Mapping[str, Any]],
    golds: Mapping[str, str],
    *,
    total_budget_tokens: int,
    answer_reserve_tokens: int = DEFAULT_ANSWER_RESERVE_TOKENS,
    grader: Callable[[Optional[str], str], bool] = _default_strict_grader,
) -> dict[str, Any]:
    """Compare matched Condition A (cutoff) vs Condition B (closure) on the exact same prompts."""
    ids_a = [str(r["id"]) for r in cutoff_a_records]
    ids_b = [str(r["id"]) for r in closure_b_records]
    if set(ids_a) != set(ids_b) or len(ids_a) != len(ids_b):
        raise ValueError("Condition A and Condition B must evaluate the exact same prompt set")

    a = score_budget_condition(cutoff_a_records, golds, grader=grader)
    b = score_budget_condition(closure_b_records, golds, grader=grader)
    return {
        "total_budget_tokens": int(total_budget_tokens),
        "thinking_budget_tokens_b": int(total_budget_tokens - answer_reserve_tokens),
        "answer_reserve_tokens_b": int(answer_reserve_tokens),
        "condition_a_hard_cutoff": a,
        "condition_b_explicit_closure": b,
        "delta_b_minus_a": {
            "strict_accuracy_pp": round((b["strict_accuracy"] - a["strict_accuracy"]) * 100.0, 3),
            "boxed_valid_pp": round((b["boxed_valid_rate"] - a["boxed_valid_rate"]) * 100.0, 3),
            "truncation_pp": round((b["truncation_rate"] - a["truncation_rate"]) * 100.0, 3),
            "unclosed_thought_pp": round((b["unclosed_thought_rate"] - a["unclosed_thought_rate"]) * 100.0, 3),
            "malformed_transition_pp": round((b["malformed_transition_rate"] - a["malformed_transition_rate"]) * 100.0, 3),
            "mean_total_tokens": round(b["mean_total_tokens"] - a["mean_total_tokens"], 2),
        },
    }
