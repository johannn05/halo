"""Live EdgeThink Core & Verified test-time runner (Plan B stages B1-B4).

Implements two strictly own-model systems (ZERO test-time cloud LLM critic, cloud solver,
cascade, or arbitrary model-authored Python):
1. ``EdgeThink Core``: own-model reasoning + lightweight frozen CPU controller policy.
2. ``EdgeThink Verified``: exact ``EdgeThink Core`` + selective trusted deterministic
   9-tool ``BasetenSandbox`` dispatcher (``verified_solver._BASETEN_FIXED_RUNNER``).

Operating modes & ablations:
- ``fast_standalone``: single-shot K=1 (seed=0), zero retries, zero structural validation/tools.
- ``fast_core``: K=1 + prompt-visible IF/tool structural validation with max 1 repair retry.
- ``fast_verified``: fast_core + blind 9-tool deterministic check + max 1 retry if falsified.
- ``balanced_core``: adaptive K=1->2->3 with REAL live two-stage P=3072 early-abort/cancellation,
  recoverability routing, and calibrated CPU selector (majority / shortest_valid / confidence_weighted).
- ``balanced_verified``: reuses balanced_core candidates + selective 9-tool disagreement elimination.
- ``deep_core``: nested up to K=5 own-model candidates + disagreement-focused own-model self-critique.
- ``deep_verified``: reuses deep_core candidates + blind 9-tool elimination before self-critique.
- Ablations: ``matched_random``, ``uniform_k2``, ``uniform_k3``, ``uniform_k5``.

Two-stage live cancellation & KV-cache continuation semantics (unmodified Halo vLLM 0.32.0):
- Stage 1a sends ``/v1/completions`` with ``max_tokens=P`` (3072) and ``logprobs=1``.
- Completions finishing within P tokens finish in one call with zero continuation overhead.
- Completions hitting ``finish_reason=="length"`` at P are scored on CPU (<2 ms) from prefix
  features + mean token logprob:
    * CONTINUE: Stage 1b sends ``prompt + stage1a_text`` with ``add_special_tokens=False`` and
      ``max_tokens=max_total - P``, reusing the P-token KV cache under ``--enable-prefix-caching``
      (explicitly logging continuation prefill tokens & latency).
    * ABORT (real cancellation): Stage 1b is NEVER issued; discarded Stage 1a tokens/GPU-seconds
      are billed in full, and conditional fresh retries (K=2, then K=3 if needed) launch immediately.
- CPU mock tests validate wire payloads, branching, blindness, and accounting; CPU tests are NOT
  live vLLM GPU verification.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import constrained_memory_eval as cme  # noqa: E402
import edgethink_eval_suite as eval_suite  # noqa: E402
import reproduce_eval as repro  # noqa: E402
import verified_solver as vs  # noqa: E402
from evaluation.general_retention import (  # noqa: E402
    check_ifeval_instruction,
    parse_gemma4_tool_calls,
    split_thinking_response,
)
from evaluation.parsing import (  # noqa: E402
    answers_match,
    compute_degenerate_loop_rate,
    detect_ngram_repetition,
    extract_boxed_answer,
    normalize_math_answer,
    parse_gemma4_thinking,
)

DEFAULT_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
DEFAULT_CHECKPOINT_P = 3072
DEFAULT_MAX_TOKENS = 6144
RTX_PRO_6000_USD_PER_HOUR = 2.75

ALL_MODES = (
    "fast_standalone",
    "fast_core",
    "fast_verified",
    "balanced_core",
    "balanced_verified",
    "deep_core_no_critique",
    "deep_verified_no_critique",
    "deep_core",
    "deep_verified",
    "deep_core_critique_exp",
    "deep_verified_critique_exp",
    "matched_random",
    "uniform_k2",
    "uniform_k3",
    "uniform_k5",
)

VERIFIER_SCOPE_FINAL = "final_answer_sufficient"
VERIFIER_SCOPE_PARTIAL = "partial_check_only"

TWO_STAGE_DOCUMENTATION = {
    "mechanism": "two_stage_max_tokens_checkpoint_with_vllm_prefix_caching",
    "stage_1a": "/v1/completions max_tokens=P (default 3072), logprobs=1, skip_special_tokens=False, add_special_tokens=False",
    "stage_1b_continue": "/v1/completions prompt=orig_prompt+stage1a_text, max_tokens=max_tokens-P; reuses P-token KV cache under --enable-prefix-caching",
    "stage_1b_abort": "Real cancellation: Stage 1b is never issued; Stage 1a tokens/GPU-seconds are charged as discarded_aborted_tokens; fresh attempts launch immediately",
    "prefill_accounting": "Tracks prefill_tokens_initial and prefill_tokens_continuation separately (exact billed token count, not hidden)",
    "cpu_tests_are_not_live_vllm_verification": True,
}


# ---------------------------------------------------------------------------
# Data Structures & Backends (Live vLLM + Deterministic CPU Mock)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class CompletionReply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    mean_logprob: Optional[float]
    wall_seconds: float
    gpu_seconds: float


class CompletionBackend(Protocol):
    backend_kind: str  # "live_vllm_gpu" | "cpu_mock_test"

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int,
        seed: int,
        logprobs: Optional[int] = 1,
    ) -> CompletionReply: ...


class LiveVLLMCompletionBackend:
    """Real OpenAI-compatible ``/v1/completions`` client against unmodified Halo vLLM 0.32.0."""

    backend_kind = "live_vllm_gpu"

    def __init__(
        self,
        *,
        base_url: str,
        served_model_name: str,
        sampling: Optional[Mapping[str, Any]] = None,
        timeout: float = 900.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.served_model_name = served_model_name
        self.sampling = {**DEFAULT_SAMPLING, **(dict(sampling) if sampling else {})}
        self.timeout = float(timeout)

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int,
        seed: int,
        logprobs: Optional[int] = 1,
    ) -> CompletionReply:
        url = f"{self.base_url}/v1/completions"
        payload: dict[str, Any] = {
            "model": self.served_model_name,
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": float(self.sampling["temperature"]),
            "top_p": float(self.sampling["top_p"]),
            "top_k": int(self.sampling["top_k"]),
            "seed": int(seed),
            "skip_special_tokens": False,
            "add_special_tokens": False,
        }
        if logprobs is not None:
            payload["logprobs"] = int(logprobs)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        elapsed = round(time.monotonic() - t0, 4)
        choice = body["choices"][0]
        usage = body.get("usage") or {}
        mean_lp: Optional[float] = None
        lp_block = choice.get("logprobs")
        if isinstance(lp_block, Mapping) and isinstance(lp_block.get("token_logprobs"), list):
            vals = [float(x) for x in lp_block["token_logprobs"] if isinstance(x, (int, float)) and math.isfinite(float(x))]
            if vals:
                mean_lp = round(sum(vals) / len(vals), 5)
        return CompletionReply(
            text=str(choice.get("text") or ""),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            mean_logprob=mean_lp,
            wall_seconds=elapsed,
            gpu_seconds=elapsed,
        )


class MockCompletionBackend:
    """Deterministic scripted CPU backend for unit testing (explicitly tagged ``cpu_mock_test``)."""

    backend_kind = "cpu_mock_test"

    def __init__(self, responder: Callable[[str, int, int], CompletionReply]) -> None:
        self._responder = responder
        self.call_log: list[dict[str, Any]] = []

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int,
        seed: int,
        logprobs: Optional[int] = 1,
    ) -> CompletionReply:
        self.call_log.append({"prompt_len": len(prompt), "max_tokens": max_tokens, "seed": seed, "logprobs": logprobs})
        return self._responder(prompt, max_tokens, seed)


@dataclasses.dataclass
class CandidateTrace:
    attempt_idx: int
    seed: int
    text: str
    completion_tokens: int
    prompt_tokens_initial: int
    prompt_tokens_continuation: int
    finish_reason: str
    truncated: bool
    aborted_early: bool
    discarded_tokens: int
    two_stage_continued: bool
    mean_logprob: Optional[float]
    wall_seconds: float
    gpu_seconds: float
    extracted_key: Optional[str]
    valid_format: bool
    reused_from: Optional[str] = None
    verifier_status: Optional[str] = None  # None | "confirmed" | "falsified" | "unverifiable" | "error"
    verifier_scope: Optional[str] = None   # None | "final_answer_sufficient" | "partial_check_only"
    verifier_details: Optional[dict[str, Any]] = None


def is_sufficient_final_confirmation(candidate: CandidateTrace) -> bool:
    """True ONLY when deterministic verification confirmed the full final answer (NEVER on partial checks!)."""
    return (candidate.verifier_status == "confirmed") and (candidate.verifier_scope == VERIFIER_SCOPE_FINAL)


# ---------------------------------------------------------------------------
# Lightweight CPU Prefix Feature Extractor & Frozen Per-Model Policy
# ---------------------------------------------------------------------------

_BACKTRACK_RE = re.compile(r"(?i)\b(wait|actually|hold on|let me recheck|mistake|wrong|oops|hmm)\b")


def extract_prefix_signals(text: str, *, num_tokens: int, mean_logprob: Optional[float]) -> dict[str, float]:
    """Extract gold-free prefix features (<2 ms on CPU) for recoverability routing."""
    words = text.split()
    rep8 = detect_ngram_repetition(words, n=8, min_repeats=2).repeated_ngram_ratio if len(words) >= 8 else 0.0
    rep6 = detect_ngram_repetition(words, n=6, min_repeats=2).repeated_ngram_ratio if len(words) >= 6 else 0.0
    deg = compute_degenerate_loop_rate([words]).get("degenerate_loop_rate", 0.0) if words else 0.0
    backtracks = len(_BACKTRACK_RE.findall(text))
    ktok = max(num_tokens / 1000.0, 0.1)
    parsed = parse_gemma4_thinking(text)
    has_boxed = bool(parsed.answer_text and extract_boxed_answer(parsed.answer_text))
    return {
        "log_tokens": math.log(max(num_tokens, 1)),
        "rep_6gram_ratio": float(rep6),
        "rep_8gram_ratio": float(rep8),
        "deg_loop": float(deg),
        "backtrack_per_ktok": float(backtracks / ktok),
        "thought_closed": 1.0 if parsed.has_thought_end else 0.0,
        "has_boxed": 1.0 if has_boxed else 0.0,
        "neg_mean_logprob": float(-(mean_logprob if mean_logprob is not None else -0.5)),
    }


_LEGACY_POLICY_KEYS = frozenset(
    {
        "model_id",
        "checkpoint_p",
        "abort_score_threshold",
        "escalate_to_k2_on_long_or_unboxed",
        "escalate_to_k3_on_disagreement",
        "selector",
        "feature_weights",
        "calibration_source",
    }
)


@dataclasses.dataclass
class ControllerPolicy:
    """Frozen per-model lightweight CPU controller policy (separate from immutable model weights)."""

    model_id: str
    checkpoint_p: int = DEFAULT_CHECKPOINT_P
    abort_score_threshold: float = 0.55
    escalate_to_k2_on_long_or_unboxed: bool = True
    escalate_to_k3_on_disagreement: bool = True
    selector: str = "shortest_valid"  # "majority" | "shortest_valid" | "confidence_weighted"
    feature_weights: dict[str, float] = dataclasses.field(
        default_factory=lambda: {
            "intercept": -1.2,
            "rep_8gram_ratio": 2.8,
            "rep_6gram_ratio": 1.5,
            "deg_loop": 1.2,
            "backtrack_per_ktok": 0.25,
            "thought_closed": -2.5,
            "has_boxed": -3.0,
            "neg_mean_logprob": 1.4,
        }
    )
    calibration_source: str = "default_uncalibrated"
    # Optional B1-R v2 policy fields (None preserves exact original B1 policy SHA-256 hashes!)
    enable_self_critique: Optional[bool] = None
    critique_max_tokens: Optional[int] = None
    balanced_verify_mode: Optional[str] = None  # None/"verify_c0_and_active" | "disagreement_only"
    use_two_stage_p3072: Optional[bool] = None  # False = primary revised Balanced (single completed c0); True/None = legacy P3072 control

    def score_abort_risk(self, signals: Mapping[str, float]) -> float:
        z = float(self.feature_weights.get("intercept", 0.0))
        for k, w in self.feature_weights.items():
            if k == "intercept":
                continue
            z += float(w) * float(signals.get(k, 0.0))
        z = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def to_canonical_dict(self) -> dict[str, Any]:
        raw = dataclasses.asdict(self)
        return {k: v for k, v in raw.items() if k in _LEGACY_POLICY_KEYS or v is not None}

    def policy_sha256(self) -> str:
        blob = json.dumps(self.to_canonical_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()


def _estimate_checkpoint_prefix_text(text: str, *, completion_tokens: int, checkpoint_p: int) -> str:
    """Approximate the Stage-1a prefix text at ``checkpoint_p`` tokens for offline threshold calibration."""
    if completion_tokens <= checkpoint_p or not text:
        return text
    frac = max(0.05, min(1.0, float(checkpoint_p) / float(completion_tokens)))
    return text[: max(1, int(len(text) * frac))]


def fit_per_model_policy(
    *,
    model_id: str,
    cal_items: Sequence[Mapping[str, Any]],
    cal_traces_by_id: Mapping[str, Sequence[CandidateTrace]],
    checkpoint_p: int = DEFAULT_CHECKPOINT_P,
    calibration_source: str = "cal72_per_model_fit",
    b1r_v2: bool = False,
) -> ControllerPolicy:
    """Fit fair per-model selector and early-abort threshold strictly on calibration traces."""
    # 1. Select best CPU selector among (majority, shortest_valid, confidence_weighted) on reasoning items
    best_sel = "shortest_valid"
    best_acc = -1.0
    reasoning_items = [it for it in cal_items if it["domain"] in ("math", "stem")]
    for sel in ("majority", "shortest_valid", "confidence_weighted"):
        hits = 0
        for it in reasoning_items:
            cands = cal_traces_by_id.get(str(it["id"]), [])
            if not cands:
                continue
            chosen, _meta = select_candidate(cands, domain=str(it["domain"]), strategy=sel)
            if eval_suite.grade_suite_item(it, chosen.text)["strict_correct"]:
                hits += 1
        acc = hits / max(len(reasoning_items), 1)
        if acc > best_acc:
            best_acc = acc
            best_sel = sel

    # 2. Calibrate abort threshold over long (>=P) attempt-0 traces using Stage-1a prefix approximation
    base_pol = ControllerPolicy(model_id=model_id, checkpoint_p=checkpoint_p, selector=best_sel)
    long_scores: list[tuple[float, bool]] = []
    for it in reasoning_items:
        cands = cal_traces_by_id.get(str(it["id"]), [])
        if not cands:
            continue
        c0 = cands[0]
        if c0.completion_tokens >= checkpoint_p:
            pref_text = (
                _estimate_checkpoint_prefix_text(c0.text, completion_tokens=c0.completion_tokens, checkpoint_p=checkpoint_p)
                if b1r_v2
                else c0.text
            )
            sig = extract_prefix_signals(
                pref_text,
                num_tokens=min(c0.completion_tokens, checkpoint_p) if b1r_v2 else c0.completion_tokens,
                mean_logprob=c0.mean_logprob,
            )
            ok0 = bool(eval_suite.grade_suite_item(it, c0.text)["strict_correct"])
            long_scores.append((base_pol.score_abort_risk(sig), ok0))

    eta_grid = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75) if b1r_v2 else (0.35, 0.45, 0.55, 0.65, 0.75)
    best_eta = 0.55
    if long_scores:
        best_val = -1e9
        for eta in eta_grid:
            # Reward aborting wrong long traces, penalize aborting correct long traces
            val = sum((1.0 if not ok else -1.5) for sc, ok in long_scores if sc > eta)
            if val > best_val:
                best_val = val
                best_eta = eta

    return ControllerPolicy(
        model_id=model_id,
        checkpoint_p=checkpoint_p,
        abort_score_threshold=best_eta,
        selector=best_sel,
        calibration_source=calibration_source,
        enable_self_critique=False if b1r_v2 else None,
        critique_max_tokens=2560 if b1r_v2 else None,
        balanced_verify_mode="verify_c0_and_active" if b1r_v2 else None,
        use_two_stage_p3072=False if b1r_v2 else None,
    )


# ---------------------------------------------------------------------------
# Candidate Extraction, Equivalence Clustering & Selectors
# ---------------------------------------------------------------------------


def extract_candidate_key(text: str, domain: str) -> tuple[Optional[str], bool]:
    """Extract normalized comparable answer key and structural format validity (gold-free!)."""
    if domain in ("math", "stem"):
        parsed = parse_gemma4_thinking(text)
        boxed = extract_boxed_answer(parsed.answer_text) if (parsed.compliant and parsed.answer_text) else None
        if boxed is None:
            return None, False
        return normalize_math_answer(boxed), True
    if domain == "tool":
        mode = split_thinking_response(text, True)
        p = parse_gemma4_tool_calls(mode.response)
        if p.malformed or not mode.mode_compliant:
            return None, False
        canon = json.dumps(
            sorted((c.name, json.dumps(c.arguments, sort_keys=True)) for c in p.calls),
            ensure_ascii=False,
        )
        return canon, (p.native_format if p.calls else True)
    # ifeval
    mode = split_thinking_response(text, True)
    return (mode.response[:120] if mode.response else None), bool(mode.mode_compliant)


def _keys_equivalent(k1: Optional[str], k2: Optional[str], domain: str) -> bool:
    if k1 is None or k2 is None:
        return False
    if k1 == k2:
        return True
    if domain == "math":
        return bool(answers_match(k1, k2))
    if domain == "stem":
        # Parse SymPy-normalized rational fractions (e.g., "3653/100" vs "73/2") cleanly as floats!
        a = _parse_numeric_candidate(k1)
        b = _parse_numeric_candidate(k2)
        if a is None or b is None:
            return False
        return abs(a - b) <= 0.01 * max(abs(b), 1e-9)
    return False


def select_candidate(
    candidates: Sequence[CandidateTrace],
    *,
    domain: str,
    strategy: str = "shortest_valid",
) -> tuple[CandidateTrace, dict[str, Any]]:
    """Select one candidate using ``majority``, ``shortest_valid``, or ``confidence_weighted``."""
    active = [c for c in candidates if not c.aborted_early and c.verifier_status != "falsified"]
    if not active:
        active = [c for c in candidates if not c.aborted_early] or list(candidates)

    clusters: list[list[CandidateTrace]] = []
    for c in active:
        placed = False
        if c.extracted_key is not None:
            for grp in clusters:
                if _keys_equivalent(c.extracted_key, grp[0].extracted_key, domain):
                    grp.append(c)
                    placed = True
                    break
        if not placed:
            clusters.append([c])

    def _valid_rep(grp: Sequence[CandidateTrace]) -> CandidateTrace:
        return min(
            grp,
            key=lambda c: (
                c.extracted_key is None,
                not c.valid_format,
                c.truncated,
                c.completion_tokens,
                c.attempt_idx,
            ),
        )

    def _cluster_score(grp: Sequence[CandidateTrace]) -> tuple[float, float, float, int]:
        has_ans = 1.0 if grp[0].extracted_key is not None else 0.0
        # Final-answer deterministic confirmation dominates unverified candidates;
        # partial checks may weight evidence softly (+0.35 vote equivalent) without ever terminating escalation!
        has_final_conf = 1.0 if any(is_sufficient_final_confirmation(c) for c in grp) else 0.0
        partial_bonus = 0.35 if any(c.verifier_status == "confirmed" and c.verifier_scope == VERIFIER_SCOPE_PARTIAL for c in grp) else 0.0
        if strategy == "confidence_weighted":
            weight = sum(math.exp(max(-5.0, min(0.0, c.mean_logprob if c.mean_logprob is not None else -0.5))) for c in grp) + partial_bonus
            return (has_ans, has_final_conf, weight, -min(c.completion_tokens for c in grp))
        if strategy == "shortest_valid":
            return (has_ans, has_final_conf, float(len(grp)) + partial_bonus, -min(c.completion_tokens for c in grp))
        # plain majority (tie-break by earliest attempt)
        return (has_ans, has_final_conf, float(len(grp)) + partial_bonus, -min(c.attempt_idx for c in grp))

    best_cluster = max(clusters, key=_cluster_score)
    chosen = _valid_rep(best_cluster)
    distinct_keys = len([g for g in clusters if g[0].extracted_key is not None])
    win_final = any(is_sufficient_final_confirmation(c) for c in best_cluster)
    win_partial = any(c.verifier_status == "confirmed" and c.verifier_scope == VERIFIER_SCOPE_PARTIAL for c in best_cluster)
    return chosen, {
        "strategy": strategy,
        "num_active": len(active),
        "num_clusters": len(clusters),
        "distinct_valid_answers": distinct_keys,
        "has_disagreement": distinct_keys > 1,
        "chosen_attempt_idx": chosen.attempt_idx,
        "winning_cluster_size": len(best_cluster),
        "winning_has_final_confirmation": win_final,
        "winning_has_partial_confirmation": win_partial,
    }


# ---------------------------------------------------------------------------
# Blind Prompt-Visible Structural Repair (IFEval & Tool Schema — Zero Gold!)
# ---------------------------------------------------------------------------


def check_prompt_visible_structure(blind_item: Mapping[str, Any], raw_text: str) -> list[str]:
    """Validate ONLY prompt-visible structural constraints (IF rules or declared tool schemas)."""
    eval_suite.assert_inference_item_blind(blind_item)
    domain = str(blind_item["domain"])
    violations: list[str] = []

    if domain == "ifeval":
        thinking = bool(blind_item.get("thinking", True))
        mode = split_thinking_response(raw_text, thinking)
        if not mode.mode_compliant:
            violations.append(
                "thinking_channel_mode_violation (must close <|channel>thought ... <channel|> cleanly)"
                if thinking
                else "thinking_off_violation (do not emit thought channel markers)"
            )
        for spec in blind_item.get("public_if_constraints") or []:
            if not check_ifeval_instruction(mode.response, spec):
                violations.append(f"unmet_instruction:{json.dumps(spec, sort_keys=True)}")
        return violations

    if domain == "tool":
        mode = split_thinking_response(raw_text, bool(blind_item.get("thinking", True)))
        if not mode.mode_compliant:
            violations.append("thinking_channel_mode_violation")
        parsed = parse_gemma4_tool_calls(mode.response)
        if parsed.malformed:
            violations.append("malformed_native_gemma4_tool_call_syntax")
        if parsed.used_json_fallback:
            violations.append("used_json_fallback_instead_of_native_gemma4_tool_call_tags")
        declared = {
            t["function"]["name"]: t["function"]["parameters"]
            for t in (blind_item.get("tools") or [])
            if isinstance(t, Mapping) and "function" in t
        }
        for call in parsed.calls:
            if call.name not in declared:
                violations.append(f"undeclared_tool:{call.name}")
                continue
            schema = declared[call.name]
            props = schema.get("properties") or {}
            req = schema.get("required") or []
            missing = [r for r in req if r not in call.arguments]
            extra = [k for k in call.arguments if k not in props]
            if missing:
                violations.append(f"missing_required_args:{call.name}:{missing}")
            if extra:
                violations.append(f"unexpected_args:{call.name}:{extra}")
            for arg_k, arg_v in call.arguments.items():
                pspec = props.get(arg_k) or {}
                enum_vals = pspec.get("enum")
                if enum_vals is not None and arg_v not in enum_vals:
                    violations.append(f"enum_mismatch:{call.name}.{arg_k}={arg_v!r}")
        return violations

    return violations


# ---------------------------------------------------------------------------
# Thread-Safe Tool Lock & Background nvidia-smi Peak VRAM Monitor
# ---------------------------------------------------------------------------


class _ThreadSafeToolExecutor:
    """Serializes concurrent worker threads against a single ToolExecutor / Sandbox session."""

    def __init__(self, inner: vs.ToolExecutor) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self.backend_name = getattr(inner, "backend_name", "wrapped")
        self.network_isolated = bool(getattr(inner, "network_isolated", False))

    def execute(self, call: vs.ToolCall) -> vs.ToolResult:
        with self._lock:
            return self._inner.execute(call)

    def close(self) -> None:
        with self._lock:
            self._inner.close()


class PeakVramMonitor:
    """Lightweight background ``nvidia-smi`` VRAM poller (no-op returning None on CPU-only hosts)."""

    def __init__(self, interval_seconds: float = 0.5) -> None:
        self.interval_seconds = max(0.1, float(interval_seconds))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples_mib: list[float] = []
        self.available: bool = shutil.which("nvidia-smi") is not None

    def _query_once(self) -> Optional[float]:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                text=True,
            )
            vals = [float(ln.strip()) for ln in out.splitlines() if ln.strip()]
            return max(vals) if vals else None
        except Exception:  # noqa: BLE001
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            v = self._query_once()
            if v is not None:
                self.samples_mib.append(v)
            self._stop.wait(self.interval_seconds)

    def start(self) -> None:
        if not self.available:
            return
        v0 = self._query_once()
        if v0 is not None:
            self.samples_mib.append(v0)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def peak_vram_mib(self) -> Optional[float]:
        return round(max(self.samples_mib), 1) if self.samples_mib else None

    @property
    def initial_vram_mib(self) -> Optional[float]:
        return round(self.samples_mib[0], 1) if self.samples_mib else None

    def __enter__(self) -> "PeakVramMonitor":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# Blind 9-Tool Deterministic Verification (Strictly Problem + Candidate ONLY!)
# ---------------------------------------------------------------------------

_CRT_CLAUSE_RE = re.compile(r"x\s*==\s*(\d+)\s*\(mod\s*(\d+)\)")
_MOD_POW_SUM_RE = re.compile(
    r"(?:Evaluate\s+\(?|dividing\s+)(\d+)\^(\d+)\s*\+\s*(\d+)\^(\d+)\)?\s*(?:mod|by)\s*(\d+)",
    re.IGNORECASE,
)
_PERM_FIXED_RE = re.compile(
    r"(?:permutations of (?:the set )?\{?1,\s*2,\s*\.\.\.,\s*|permutations of )(\d+)[^.\n]*?exactly\s+(\d+)\s+(?:fixed|elements)",
    re.IGNORECASE,
)
_OHMS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*V[^.\n]*?R1\s*=\s*(\d+(?:\.\d+)?)[^.\n]*?R2\s*=\s*(\d+(?:\.\d+)?)[^.\n]*?R3\s*=\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_IDEAL_GAS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*mol[^.\n]*?(\d+(?:\.\d+)?)\s*L[^.\n]*?(\d+(?:\.\d+)?)\s*degC",
    re.IGNORECASE,
)
_LIN_SYS_EQ_RE = re.compile(r"(-?\d+)x\s*\+\s*\((-?\d+)\)y\s*\+\s*\((-?\d+)\)z\s*=\s*(-?\d+)")
_PHI_DIV_RE = re.compile(r"N\s*=\s*(\d+)[\s\S]*?(?:phi\(N\)|totient)[\s\S]*?divisor", re.IGNORECASE)
_POLY_INT_1_RE = re.compile(r"int_\{(-?\d+)\}\^\{(-?\d+)\}\s*\(([^)]+)\)\s*dx", re.IGNORECASE)
_POLY_INT_2_RE = re.compile(
    r"definite integral of\s+P\(x\)\s*=\s*([^\n]+?)\s+from\s+x\s*=\s*(-?\d+)\s+to\s+x\s*=\s*(-?\d+)",
    re.IGNORECASE,
)
_TANGENT_1_RE = re.compile(
    r"(?:f\(x\)|curve\s+y)\s*=\s*([^\n.,]+)[.,][\s\S]*?tangent[\s\S]*?at\s+x\s*=\s*(-?\d+)",
    re.IGNORECASE,
)
_QUAD_CUBIC_SUM_RE = re.compile(
    r"roots of\s+(?:the quadratic\s+)?([^\n=]+?)\s*=\s*0[\s\S]*?(?:r_1\^3\s*\+\s*r_2\^3|u\^3\s*\+\s*v\^3)",
    re.IGNORECASE,
)
_QUAD_VERTS_RE = re.compile(r"quadrilateral with vertices\s+([^.]+)", re.IGNORECASE)
_VERTEX_PAIR_RE = re.compile(r"\((-?\d+)\s*,\s*(-?\d+)\)")
_TELESCOPE_RE = re.compile(
    r"sum_\{k=1\}\^\{(\d+)\}\s*1\s*/\s*\(\((\d+)k\s*\+\s*(\d+)\)\((\d+)k\s*\+\s*(\d+)\)\)",
    re.IGNORECASE,
)
_ARITH_GEOM_RE = re.compile(
    r"(?:sum_\{k=1\}\^\{(\d+)\}|over\s+k\s*=\s*1,\s*\.\.\.,\s*(\d+)\s+of)\s*\((-?\d+)k\s*\+\s*\((-?\d+)\)\)\s*\*\s*\(?(-?\d+)\)?\^k",
    re.IGNORECASE,
)
_PROJECTILE_RE = re.compile(
    r"speed\s+(\d+(?:\.\d+)?)\s*m/s[\s\S]*?angle of\s+(\d+(?:\.\d+)?)\s*degrees",
    re.IGNORECASE,
)
_DECAY_RE = re.compile(
    r"half-life\s+(\d+(?:\.\d+)?)\s*hours[\s\S]*?Starting from\s+(\d+(?:\.\d+)?)\s*g[\s\S]*?after\s+(\d+(?:\.\d+)?)\s*hours",
    re.IGNORECASE,
)
_CALORIMETRY_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*g of water\s*\(c\s*=\s*(\d+(?:\.\d+)?)[\s\S]*?degC\)\)\s*at\s*(\d+(?:\.\d+)?)\s*degC[\s\S]*?"
    r"(\d+(?:\.\d+)?)\s*g of ethanol\s*\(c\s*=\s*(\d+(?:\.\d+)?)[\s\S]*?degC\)\)\s*at\s*(\d+(?:\.\d+)?)\s*degC",
    re.IGNORECASE,
)
_ARRHENIUS_RE = re.compile(
    r"E_a\s*=\s*(\d+(?:\.\d+)?)\s*kJ/mol[\s\S]*?(?:from|between\s+T1\s*=)\s*(\d+(?:\.\d+)?)\s*degC\s*(?:to|and\s+T2\s*=)\s*(\d+(?:\.\d+)?)\s*degC",
    re.IGNORECASE,
)
_RC_1_RE = re.compile(
    r"V_0\s*=\s*(\d+(?:\.\d+)?)\s*V[\s\S]*?R\s*=\s*(\d+(?:\.\d+)?)\s*kohm[\s\S]*?C\s*=\s*(\d+(?:\.\d+)?)\s*uF[\s\S]*?t\s*=\s*(\d+(?:\.\d+)?)\s*ms",
    re.IGNORECASE,
)
_RC_2_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*uF\s*capacitor[\s\S]*?(\d+(?:\.\d+)?)\s*kohm[\s\S]*?(\d+(?:\.\d+)?)\s*V[\s\S]*?t\s*=\s*(\d+(?:\.\d+)?)\s*ms",
    re.IGNORECASE,
)
_STOICH_AL_CL2_RE = re.compile(
    r"2\s*Al\s*\+\s*3\s*Cl2\s*->\s*2\s*AlCl3[\s\S]*?(\d+(?:\.\d+)?)\s*g\s*(?:of\s+)?Al[\s\S]*?(\d+(?:\.\d+)?)\s*g\s*(?:of\s+)?Cl2",
    re.IGNORECASE,
)
_ELASTIC_1_RE = re.compile(
    r"m1\s*=\s*(\d+(?:\.\d+)?)\s*kg[\s\S]*?v1\s*=\s*(-?\d+(?:\.\d+)?)\s*m/s[\s\S]*?"
    r"m2\s*=\s*(\d+(?:\.\d+)?)\s*kg[\s\S]*?v2\s*=\s*(-?\d+(?:\.\d+)?)\s*m/s",
    re.IGNORECASE,
)
_ELASTIC_2_RE = re.compile(
    r"block 1 has mass\s+(\d+(?:\.\d+)?)\s*kg and initial velocity\s+(-?\d+(?:\.\d+)?)\s*m/s[\s\S]*?"
    r"block 2 has mass\s+(\d+(?:\.\d+)?)\s*kg and initial velocity\s+(-?\d+(?:\.\d+)?)\s*m/s",
    re.IGNORECASE,
)
_CARNOT_1_RE = re.compile(
    r"Q_H\s*=\s*(\d+(?:\.\d+)?)\s*kJ\s*at\s*T_H\s*=\s*(\d+(?:\.\d+)?)\s*degC[\s\S]*?T_C\s*=\s*(\d+(?:\.\d+)?)\s*degC",
    re.IGNORECASE,
)
_CARNOT_2_RE = re.compile(
    r"hot reservoir at\s*(\d+(?:\.\d+)?)\s*degC and a cold sink at\s*(\d+(?:\.\d+)?)\s*degC[\s\S]*?absorbs\s*(\d+(?:\.\d+)?)\s*kJ",
    re.IGNORECASE,
)
_PH_HCL_NAOH_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*mL of\s*(\d+(?:\.\d+)?)\s*M\s*(?:strong acid\s+)?HCl with\s*"
    r"(\d+(?:\.\d+)?)\s*mL of\s*(\d+(?:\.\d+)?)\s*M\s*(?:strong base\s+)?NaOH",
    re.IGNORECASE,
)
_DOPPLER_RE = re.compile(
    r"(?:f_0\s*=\s*|producing\s+)(\d+(?:\.\d+)?)\s*Hz[\s\S]*?(?:travels|moves)\s+at\s+(\d+(?:\.\d+)?)\s*m/s[\s\S]*?"
    r"moving at\s+(\d+(?:\.\d+)?)\s*m/s",
    re.IGNORECASE,
)
_BERNOULLI_1_RE = re.compile(
    r"d1\s*=\s*(\d+(?:\.\d+)?)\s*cm\s*\(v1\s*=\s*(\d+(?:\.\d+)?)\s*m/s,\s*P1\s*=\s*(\d+(?:\.\d+)?)\s*kPa\)\s*to\s*d2\s*=\s*(\d+(?:\.\d+)?)\s*cm",
    re.IGNORECASE,
)
_BERNOULLI_2_RE = re.compile(
    r"diameter\s+(\d+(?:\.\d+)?)\s*cm\s*to\s*(\d+(?:\.\d+)?)\s*cm[\s\S]*?speed is\s+(\d+(?:\.\d+)?)\s*m/s and pressure is\s+(\d+(?:\.\d+)?)\s*kPa",
    re.IGNORECASE,
)
_UNIT_CONV_RE = re.compile(
    r"\bconvert\s+(-?\d+(?:\.\d+)?)\s+([A-Za-zµ/0-9]+)\s+(?:to|into)\s+([A-Za-zµ/0-9]+)\b",
    re.IGNORECASE,
)
_STATS_SUMMARY_RE = re.compile(
    r"\b(mean|average|median|sample standard deviation|population standard deviation)\s+of\s+\[([0-9.,\s+\-]+)\]",
    re.IGNORECASE,
)


def _parse_univariate_poly(poly_str: str) -> Optional[list[float]]:
    """Parse a standard polynomial like '-3x^3 + 2x^2 - x + 5' into descending coefficients [c_d, ..., c_0]."""
    cleaned = poly_str.replace(" ", "").replace("−", "-")
    if not cleaned:
        return None
    term_re = re.compile(r"([+-]?)(?:(\d+(?:\.\d+)?)?\*?x(?:\^(\d+))?|(\d+(?:\.\d+)?))")
    pos = 0
    coeff_by_deg: dict[int, float] = {}
    while pos < len(cleaned):
        m = term_re.match(cleaned, pos)
        if not m or m.end() == pos:
            return None
        pos = m.end()
        sign = -1.0 if m.group(1) == "-" else 1.0
        if m.group(4) is not None:
            deg = 0
            val = sign * float(m.group(4))
        else:
            deg = int(m.group(3)) if m.group(3) is not None else 1
            mag = float(m.group(2)) if m.group(2) is not None else 1.0
            val = sign * mag
        coeff_by_deg[deg] = coeff_by_deg.get(deg, 0.0) + val
    if not coeff_by_deg:
        return None
    max_d = max(coeff_by_deg)
    if max_d > 12:
        return None
    return [coeff_by_deg.get(d, 0.0) for d in range(max_d, -1, -1)]


def _parse_numeric_candidate(key: Optional[str]) -> Optional[float]:
    if not key:
        return None
    cleaned = re.sub(r"[A-Za-z°%\\]+", "", key).strip()
    if "/" in cleaned and cleaned.count("/") == 1:
        try:
            n, d = cleaned.split("/")
            return float(n) / float(d)
        except (ValueError, ZeroDivisionError):
            return None
    try:
        v = float(cleaned)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _rel_or_abs_close(pred: float, ref: float, rel_tol: float = 0.01, abs_tol: float = 0.015) -> bool:
    return abs(pred - ref) <= max(abs_tol, rel_tol * max(abs(ref), 1.0))


def extract_blind_verification_call(
    blind_item: Mapping[str, Any],
    candidate: CandidateTrace,
) -> Optional[tuple[vs.ToolCall, Callable[[Any, float], bool]]]:
    """Construct a blind deterministic 9-tool check strictly from user prompt + candidate answer.

    Covers all 9 allowlisted tools in ``verified_solver.TOOL_SCHEMAS``:
    ``number_theory``, ``poly_calculus``, ``solve_equation``, ``matrix_ops``,
    ``combinatorics``, ``arithmetic``, ``verify_substitution``, ``unit_conversion``, ``statistics``.

    NEVER inspects gold answers, family names, generator seeds, or hidden metadata.
    Returns ``(ToolCall, check_fn(tool_output, candidate_float) -> bool)`` or ``None`` if unverifiable.
    """
    eval_suite.assert_inference_item_blind(blind_item)
    cand_val = _parse_numeric_candidate(candidate.extracted_key)
    if cand_val is None:
        return None
    prompt = str(blind_item.get("prompt") or "")

    # 1. CRT congruences -> number_theory(op="crt")
    crt_hits = _CRT_CLAUSE_RE.findall(prompt)
    if len(crt_hits) >= 2:
        rems = [int(r) for r, _ in crt_hits]
        mods = [int(m) for _, m in crt_hits]
        bound_m = re.search(r"strictly less than\s+(\d+)", prompt, re.IGNORECASE)
        bound = int(bound_m.group(1)) if bound_m else None

        def _chk_crt(out: Any, val: float) -> bool:
            iv = int(round(val))
            if abs(val - iv) > 1e-6:
                return False
            x0, period = int(out["solution"]), int(out["modulus"])
            if iv % period != x0:
                return False
            if bound is not None:
                return iv < bound and (iv + period) >= bound
            return True

        return vs.ToolCall("number_theory", {"op": "crt", "remainders": rems, "moduli": mods}), _chk_crt

    # 2. Modular power sum -> number_theory(op="mod_pow")
    mp = _MOD_POW_SUM_RE.search(prompt)
    if mp:
        a, e1, b, e2, m = (int(mp.group(i)) for i in range(1, 6))
        if m >= 2:
            return (
                vs.ToolCall("number_theory", {"op": "mod_pow", "a": a, "exp": e1, "mod": m}),
                lambda out, val, _b=b, _e2=e2, _m=m: (
                    abs(val - round(val)) < 1e-6
                    and 0 <= int(round(val)) < _m
                    and int(round(val)) == (int(out["result"]) + pow(_b, _e2, _m)) % _m
                ),
            )

    # 3. Euler totient + divisor count -> number_theory(op="prime_factorize")
    pd_m = _PHI_DIV_RE.search(prompt)
    if pd_m:
        n_val = int(pd_m.group(1))
        if 1 <= n_val <= 10**12:
            def _chk_phi_div(out: Any, val: float) -> bool:
                factors = {int(k): int(v) for k, v in (out.get("factors") or {}).items()}
                phi = 1
                for p_fac, exp_fac in factors.items():
                    phi *= (p_fac - 1) * (p_fac ** (exp_fac - 1))
                num_div = int(out["num_divisors"])
                return abs(val - (phi + num_div)) < 1e-4

            return vs.ToolCall("number_theory", {"op": "prime_factorize", "n": n_val}), _chk_phi_div

    # 4. Definite polynomial integral -> poly_calculus(op="integral")
    pi1 = _POLY_INT_1_RE.search(prompt)
    pi2 = _POLY_INT_2_RE.search(prompt) if not pi1 else None
    if pi1 or pi2:
        if pi1:
            a_lim, b_lim, poly_s = float(pi1.group(1)), float(pi1.group(2)), pi1.group(3)
        else:
            assert pi2 is not None
            poly_s, a_lim, b_lim = pi2.group(1), float(pi2.group(2)), float(pi2.group(3))
        coeffs = _parse_univariate_poly(poly_s)
        if coeffs:
            return (
                vs.ToolCall("poly_calculus", {"op": "integral", "coefficients": coeffs, "a": a_lim, "b": b_lim}),
                lambda out, val: abs(val - float(out["definite_integral"])) <= 1e-4 * max(abs(float(out["definite_integral"])), 1.0),
            )

    # 5. Polynomial tangent line y-intercept -> poly_calculus(op="derivative")
    if "y-intercept" in prompt.lower():
        tm = _TANGENT_1_RE.search(prompt)
        if tm:
            coeffs = _parse_univariate_poly(tm.group(1))
            x0 = float(tm.group(2))
            if coeffs:
                def _chk_tangent(out: Any, val: float, _coeffs: list[float] = coeffs, _x0: float = x0) -> bool:
                    slope = float(out["value_at_x"])
                    y0 = 0.0
                    for c in _coeffs:
                        y0 = y0 * _x0 + c
                    y_int = y0 - slope * _x0
                    return abs(val - y_int) <= 1e-4 * max(abs(y_int), 1.0)

                return vs.ToolCall("poly_calculus", {"op": "derivative", "coefficients": coeffs, "order": 1, "x": x0}), _chk_tangent

    # 6. Quadratic root cubic sum r1^3 + r2^3 -> solve_equation(kind="quadratic")
    qm = _QUAD_CUBIC_SUM_RE.search(prompt)
    if qm:
        coeffs = _parse_univariate_poly(qm.group(1))
        if coeffs and len(coeffs) == 3:
            def _chk_quad_cubic(out: Any, val: float) -> bool:
                if out.get("real_roots"):
                    roots = [complex(float(r), 0.0) for r in out["real_roots"]]
                    if len(roots) == 1:
                        roots = [roots[0], roots[0]]
                elif out.get("complex_roots"):
                    roots = [complex(str(r)) for r in out["complex_roots"]]
                else:
                    return False
                target = (roots[0] ** 3 + roots[1] ** 3).real
                return abs(val - target) <= 1e-4 * max(abs(target), 1.0)

            return vs.ToolCall("solve_equation", {"kind": "quadratic", "coefficients": coeffs}), _chk_quad_cubic

    # 7. 3x3 linear system -> solve_equation(kind="linear_system")
    eq_hits = _LIN_SYS_EQ_RE.findall(prompt)
    if len(eq_hits) == 3:
        mat = [[float(r[0]), float(r[1]), float(r[2])] for r in eq_hits]
        vec = [float(r[3]) for r in eq_hits]
        return (
            vs.ToolCall("solve_equation", {"kind": "linear_system", "matrix_a": mat, "vector_b": vec}),
            lambda out, val: abs(sum(float(x) for x in out["solution"]) - val) <= 1e-4 * max(abs(val), 1.0),
        )

    # 8. Simple quadrilateral area via diagonal determinant -> matrix_ops(op="det")
    qvm = _QUAD_VERTS_RE.search(prompt)
    if qvm:
        pts = [(float(x), float(y)) for x, y in _VERTEX_PAIR_RE.findall(qvm.group(1))]
        if len(pts) == 4:
            (x1, y1), (x2, y2), (x3, y3), (x4, y4) = pts
            diag_mat = [[x3 - x1, y3 - y1], [x4 - x2, y4 - y2]]
            return (
                vs.ToolCall("matrix_ops", {"op": "det", "a": diag_mat}),
                lambda out, val: abs(val - 0.5 * abs(float(out["result"]))) <= 1e-4 * max(abs(val), 1.0),
            )

    # 9. Permutations with k fixed points -> combinatorics(op="derangements")
    pm = _PERM_FIXED_RE.search(prompt)
    if pm:
        n_val, k_val = int(pm.group(1)), int(pm.group(2))
        if 0 <= k_val <= n_val <= 100:
            return (
                vs.ToolCall("combinatorics", {"op": "derangements", "n": n_val - k_val}),
                lambda out, val, _n=n_val, _k=k_val: abs(val - (math.comb(_n, _k) * int(out["result"]))) < 1e-3,
            )

    # 10. Telescoping rational sum -> arithmetic
    tel = _TELESCOPE_RE.search(prompt)
    if tel:
        n_t, a1, b1, a2, c2 = (int(tel.group(i)) for i in range(1, 6))
        if a1 == a2 and c2 == a1 + b1 and a1 > 0:
            expr = f"(1/{a1}) * (1/({a1}+{b1}) - 1/({a1}*({n_t}+1)+{b1}))"
            return (
                vs.ToolCall("arithmetic", {"expression": expr}),
                lambda out, val: abs(val - float(out["result"])) <= 1e-5 * max(abs(float(out["result"])), 1.0),
            )

    # 11. Arithmetico-geometric finite series -> arithmetic
    ag = _ARITH_GEOM_RE.search(prompt)
    if ag:
        n_ag = int(ag.group(1) or ag.group(2))
        a_ag, b_ag, r_ag = int(ag.group(3)), int(ag.group(4)), int(ag.group(5))
        if r_ag != 1 and 1 <= n_ag <= 100:
            expr = (
                f"({a_ag})*(({r_ag})*(1-({n_ag}+1)*({r_ag})**{n_ag}+{n_ag}*({r_ag})**({n_ag}+1))/((1-({r_ag}))**2))"
                f" + ({b_ag})*(({r_ag})*(({r_ag})**{n_ag}-1)/(({r_ag})-1))"
            )
            return (
                vs.ToolCall("arithmetic", {"expression": expr}),
                lambda out, val: abs(val - float(out["result"])) <= 1e-3 * max(abs(float(out["result"])), 1.0),
            )

    # 12. Series-parallel Ohm's law -> verify_substitution (1% relative tol matching STEM precision)
    ohm = _OHMS_RE.search(prompt)
    if ohm:
        v, r1, r2, r3 = (float(ohm.group(i)) for i in range(1, 5))
        return (
            vs.ToolCall(
                "verify_substitution",
                {
                    "equation": f"I * ({r1} + ({r2} * {r3}) / ({r2} + {r3})) == {v}",
                    "substitutions": {"I": cand_val},
                    "tolerance": 0.01,
                },
            ),
            lambda out, _val: bool(out.get("all_satisfied")),
        )

    # 13. Ideal gas law -> verify_substitution (1% relative tol matching STEM precision)
    gas = _IDEAL_GAS_RE.search(prompt)
    if gas:
        n_mol, v_l, t_c = (float(gas.group(i)) for i in range(1, 4))
        return (
            vs.ToolCall(
                "verify_substitution",
                {
                    "equation": f"P * {v_l} == {n_mol} * R * ({t_c} + 273.15)",
                    "substitutions": {"P": cand_val},
                    "tolerance": 0.01,
                },
            ),
            lambda out, _val: bool(out.get("all_satisfied")),
        )

    # 14. Projectile horizontal range -> arithmetic
    proj = _PROJECTILE_RE.search(prompt)
    if proj:
        v0, ang = float(proj.group(1)), float(proj.group(2))
        return (
            vs.ToolCall("arithmetic", {"expression": f"({v0}**2 * sind(2*{ang})) / 9.81"}),
            lambda out, val: _rel_or_abs_close(val, float(out["result"])),
        )

    # 15. First-order decay kinetics -> arithmetic
    dec = _DECAY_RE.search(prompt)
    if dec:
        t_half, n0, t_el = float(dec.group(1)), float(dec.group(2)), float(dec.group(3))
        return (
            vs.ToolCall("arithmetic", {"expression": f"{n0} * (0.5 ** ({t_el} / {t_half}))"}),
            lambda out, val: _rel_or_abs_close(val, float(out["result"])),
        )

    # 16. Calorimetry mixing -> verify_substitution (well-conditioned linear Tf residual, 1% rel tol)
    cal_m = _CALORIMETRY_RE.search(prompt)
    if cal_m:
        m1, c1, t1, m2, c2, t2 = (float(cal_m.group(i)) for i in range(1, 7))
        return (
            vs.ToolCall(
                "verify_substitution",
                {
                    "equation": f"Tf == ({m1} * {c1} * {t1} + {m2} * {c2} * {t2}) / ({m1} * {c1} + {m2} * {c2})",
                    "substitutions": {"Tf": cand_val},
                    "tolerance": 0.01,
                },
            ),
            lambda out, _val: bool(out.get("all_satisfied")),
        )

    # 17. Arrhenius rate constant ratio -> arithmetic
    arr = _ARRHENIUS_RE.search(prompt)
    if arr:
        ea, t1, t2 = float(arr.group(1)), float(arr.group(2)), float(arr.group(3))
        return (
            vs.ToolCall("arithmetic", {"expression": f"exp(-({ea}*1000/R)*(1/({t2}+273.15)-1/({t1}+273.15)))"}),
            lambda out, val: _rel_or_abs_close(val, float(out["result"])),
        )

    # 18. RC charging transient -> arithmetic
    rc1 = _RC_1_RE.search(prompt)
    rc2 = _RC_2_RE.search(prompt) if not rc1 else None
    if rc1 or rc2:
        if rc1:
            v_src, r_k, c_u, t_ms = (float(rc1.group(i)) for i in range(1, 5))
        else:
            assert rc2 is not None
            c_u, r_k, v_src, t_ms = (float(rc2.group(i)) for i in range(1, 5))
        return (
            vs.ToolCall("arithmetic", {"expression": f"{v_src} * (1 - exp(-{t_ms} / ({r_k} * {c_u})))"}),
            lambda out, val: _rel_or_abs_close(val, float(out["result"])),
        )

    # 19. Stoichiometry limiting reagent (2 Al + 3 Cl2 -> 2 AlCl3) -> arithmetic
    st_m = _STOICH_AL_CL2_RE.search(prompt)
    if st_m:
        m_al, m_cl2 = float(st_m.group(1)), float(st_m.group(2))
        return (
            vs.ToolCall("arithmetic", {"expression": f"min({m_al}/26.982, (2/3)*({m_cl2}/70.906)) * 133.341"}),
            lambda out, val: _rel_or_abs_close(val, float(out["result"])),
        )

    # 20. 1D perfectly elastic collision (final velocity of block 2 / m2) -> arithmetic
    el1 = _ELASTIC_1_RE.search(prompt)
    el2 = _ELASTIC_2_RE.search(prompt) if not el1 else None
    if el1 or el2:
        em = el1 or el2
        assert em is not None
        m1, v1, m2, v2 = (float(em.group(i)) for i in range(1, 5))
        return (
            vs.ToolCall("arithmetic", {"expression": f"(2*{m1}*{v1} + ({m2}-{m1})*{v2}) / ({m1}+{m2})"}),
            lambda out, val: _rel_or_abs_close(val, float(out["result"])),
        )

    # 21. Carnot heat engine work output -> verify_substitution
    cn1 = _CARNOT_1_RE.search(prompt)
    cn2 = _CARNOT_2_RE.search(prompt) if not cn1 else None
    if cn1 or cn2:
        if cn1:
            qh, th, tc = float(cn1.group(1)), float(cn1.group(2)), float(cn1.group(3))
        else:
            assert cn2 is not None
            th, tc, qh = float(cn2.group(1)), float(cn2.group(2)), float(cn2.group(3))
        return (
            vs.ToolCall(
                "verify_substitution",
                {
                    "equation": f"W == {qh} * (1 - ({tc} + 273.15) / ({th} + 273.15))",
                    "substitutions": {"W": cand_val},
                    "tolerance": 0.01,
                },
            ),
            lambda out, _val: bool(out.get("all_satisfied")),
        )

    # 22. Strong acid + strong base pH (HCl + NaOH) -> arithmetic
    phm = _PH_HCL_NAOH_RE.search(prompt)
    if phm:
        va, ma, vb, mb = (float(phm.group(i)) for i in range(1, 5))
        if va * ma > vb * mb:
            expr = f"-log10(({va}*{ma} - {vb}*{mb}) / ({va} + {vb}))"
        else:
            expr = f"14 + log10(({vb}*{mb} - {va}*{ma}) / ({va} + {vb}))"
        return (
            vs.ToolCall("arithmetic", {"expression": expr}),
            lambda out, val: _rel_or_abs_close(val, float(out["result"]), rel_tol=0.015, abs_tol=0.03),
        )

    # 23. Doppler wave acoustics -> arithmetic
    dop = _DOPPLER_RE.search(prompt)
    if dop:
        f0, vs_spd, vo_spd = float(dop.group(1)), float(dop.group(2)), float(dop.group(3))
        if vs_spd < 343.0:
            return (
                vs.ToolCall("arithmetic", {"expression": f"{f0} * (343 + {vo_spd}) / (343 - {vs_spd})"}),
                lambda out, val: _rel_or_abs_close(val, float(out["result"])),
            )

    # 24. Bernoulli horizontal pipe contraction -> verify_substitution
    bn1 = _BERNOULLI_1_RE.search(prompt)
    bn2 = _BERNOULLI_2_RE.search(prompt) if not bn1 else None
    if bn1 or bn2:
        if bn1:
            d1, v1, p1, d2 = (float(bn1.group(i)) for i in range(1, 5))
        else:
            assert bn2 is not None
            d1, d2, v1, p1 = (float(bn2.group(i)) for i in range(1, 5))
        return (
            vs.ToolCall(
                "verify_substitution",
                {
                    "equation": f"P2 == {p1} + 0.5 * ({v1}**2 - ({v1} * ({d1}/{d2})**2)**2)",
                    "substitutions": {"P2": cand_val},
                    "tolerance": 0.01,
                },
            ),
            lambda out, _val: bool(out.get("all_satisfied")),
        )

    # 25. Explicit dimensional unit conversion -> unit_conversion
    uc = _UNIT_CONV_RE.search(prompt)
    if uc:
        u_val, u1, u2 = float(uc.group(1)), uc.group(2), uc.group(3)
        known = set(vs._LINEAR_UNITS) | set(vs._TEMP_UNITS)
        if u1 in known and u2 in known:
            return (
                vs.ToolCall("unit_conversion", {"value": u_val, "from_unit": u1, "to_unit": u2}),
                lambda out, val: _rel_or_abs_close(val, float(out["value"])),
            )

    # 26. Explicit summary statistics -> statistics
    st_s = _STATS_SUMMARY_RE.search(prompt)
    if st_s:
        metric = st_s.group(1).lower()
        try:
            vec = [float(tok.strip()) for tok in st_s.group(2).split(",") if tok.strip()]
        except ValueError:
            vec = []
        if len(vec) >= 2:
            key_map = {
                "mean": "mean",
                "average": "mean",
                "median": "median",
                "sample standard deviation": "stdev_sample",
                "population standard deviation": "stdev_pop",
            }
            out_key = key_map[metric]
            return (
                vs.ToolCall("statistics", {"op": "summary", "x": vec}),
                lambda out, val, _k=out_key: out.get(_k) is not None and _rel_or_abs_close(val, float(out[_k])),
            )

    return None


def classify_verification_scope(blind_item: Mapping[str, Any], call: vs.ToolCall) -> str:
    """Explicitly separate sufficient final-answer verification from partial calculation/equation checks.

    A ``partial_check_only`` confirmation may weight evidence in candidate selection,
    but MUST NEVER early-stop reasoning escalation.
    """
    prompt = str(blind_item.get("prompt") or "")
    if call.tool == "number_theory" and call.arguments.get("op") == "crt":
        # Without an explicit upper-bound clause, CRT only verifies the congruence residue class (partial!)
        if not re.search(r"strictly less than\s+\d+", prompt, re.IGNORECASE):
            return VERIFIER_SCOPE_PARTIAL
        return VERIFIER_SCOPE_FINAL
    if call.tool in ("number_theory", "poly_calculus", "solve_equation", "matrix_ops", "combinatorics", "unit_conversion", "statistics"):
        return VERIFIER_SCOPE_FINAL
    if call.tool in ("arithmetic", "verify_substitution"):
        # Multi-part or sub-question prompts cannot be terminated by a single equation check
        if re.search(r"\b(then find|and also|part\s*\(?b\)?|sum of both)\b", prompt, re.IGNORECASE):
            return VERIFIER_SCOPE_PARTIAL
        return VERIFIER_SCOPE_FINAL
    return VERIFIER_SCOPE_PARTIAL


def extract_blind_verification_spec(
    blind_item: Mapping[str, Any],
    candidate: CandidateTrace,
) -> Optional[tuple[vs.ToolCall, Callable[[Any, float], bool], str]]:
    """Return ``(ToolCall, check_fn, verification_scope)`` separating final-answer vs. partial checks."""
    pair = extract_blind_verification_call(blind_item, candidate)
    if pair is None:
        return None
    call, check_fn = pair
    return call, check_fn, classify_verification_scope(blind_item, call)


# ---------------------------------------------------------------------------
# Core & Verified Execution Engine for One Item
# ---------------------------------------------------------------------------


def _render_base_prompt(blind_item: Mapping[str, Any], tokenizer: Optional[Any] = None) -> str:
    messages = blind_item["messages"]
    thinking = bool(blind_item.get("thinking", True))
    tools = blind_item.get("tools")
    if tokenizer is not None:
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": thinking}
        if tools:
            kwargs["tools"] = tools
        return str(tokenizer.apply_chat_template(messages, **kwargs))
    base = str(messages[0]["content"])
    if tools:
        base += "\n\nDeclared tools: " + json.dumps([t["function"] for t in tools], sort_keys=True)
    return base


def _generate_one_attempt(
    *,
    prompt: str,
    domain: str,
    attempt_idx: int,
    seed: int,
    max_tokens: int,
    backend: CompletionBackend,
    policy: Optional[ControllerPolicy] = None,
    enable_two_stage_abort: bool = False,
    force_abort_decision: Optional[bool] = None,
) -> CandidateTrace:
    """Run one generation attempt, optionally using real two-stage P=3072 early-abort."""
    if not enable_two_stage_abort or policy is None or policy.checkpoint_p >= max_tokens:
        rep = backend.complete(prompt, max_tokens=max_tokens, seed=seed, logprobs=1)
        key, vfmt = extract_candidate_key(rep.text, domain)
        return CandidateTrace(
            attempt_idx=attempt_idx,
            seed=seed,
            text=rep.text,
            completion_tokens=rep.completion_tokens,
            prompt_tokens_initial=rep.prompt_tokens,
            prompt_tokens_continuation=0,
            finish_reason=rep.finish_reason,
            truncated=rep.finish_reason == "length",
            aborted_early=False,
            discarded_tokens=0,
            two_stage_continued=False,
            mean_logprob=rep.mean_logprob,
            wall_seconds=rep.wall_seconds,
            gpu_seconds=rep.gpu_seconds,
            extracted_key=key,
            valid_format=vfmt,
        )

    # Stage 1a: generate up to checkpoint P tokens
    p_tok = int(policy.checkpoint_p)
    rep1 = backend.complete(prompt, max_tokens=p_tok, seed=seed, logprobs=1)
    if rep1.finish_reason != "length":
        key, vfmt = extract_candidate_key(rep1.text, domain)
        return CandidateTrace(
            attempt_idx=attempt_idx,
            seed=seed,
            text=rep1.text,
            completion_tokens=rep1.completion_tokens,
            prompt_tokens_initial=rep1.prompt_tokens,
            prompt_tokens_continuation=0,
            finish_reason=rep1.finish_reason,
            truncated=False,
            aborted_early=False,
            discarded_tokens=0,
            two_stage_continued=False,
            mean_logprob=rep1.mean_logprob,
            wall_seconds=rep1.wall_seconds,
            gpu_seconds=rep1.gpu_seconds,
            extracted_key=key,
            valid_format=vfmt,
        )

    # Checkpoint reached at P tokens: decide CONTINUE vs REAL EARLY-ABORT on CPU (<2 ms)
    signals = extract_prefix_signals(rep1.text, num_tokens=rep1.completion_tokens, mean_logprob=rep1.mean_logprob)
    should_abort = (
        bool(force_abort_decision)
        if force_abort_decision is not None
        else (policy.score_abort_risk(signals) > policy.abort_score_threshold)
    )
    if should_abort:
        # REAL CANCELLATION: Stage 1b is never issued!
        return CandidateTrace(
            attempt_idx=attempt_idx,
            seed=seed,
            text=rep1.text,
            completion_tokens=rep1.completion_tokens,
            prompt_tokens_initial=rep1.prompt_tokens,
            prompt_tokens_continuation=0,
            finish_reason="early_abort_p_checkpoint",
            truncated=True,
            aborted_early=True,
            discarded_tokens=rep1.completion_tokens,
            two_stage_continued=False,
            mean_logprob=rep1.mean_logprob,
            wall_seconds=rep1.wall_seconds,
            gpu_seconds=rep1.gpu_seconds,
            extracted_key=None,
            valid_format=False,
        )

    # Stage 1b: continue from prompt + Stage 1a prefix (reuses KV cache under --enable-prefix-caching)
    rem_tokens = max(1, max_tokens - p_tok)
    rep2 = backend.complete(prompt + rep1.text, max_tokens=rem_tokens, seed=seed, logprobs=1)
    full_text = rep1.text + rep2.text
    key, vfmt = extract_candidate_key(full_text, domain)
    mean_lp = rep1.mean_logprob
    if rep1.mean_logprob is not None and rep2.mean_logprob is not None and (rep1.completion_tokens + rep2.completion_tokens) > 0:
        mean_lp = round(
            (rep1.mean_logprob * rep1.completion_tokens + rep2.mean_logprob * rep2.completion_tokens)
            / (rep1.completion_tokens + rep2.completion_tokens),
            5,
        )
    return CandidateTrace(
        attempt_idx=attempt_idx,
        seed=seed,
        text=full_text,
        completion_tokens=rep1.completion_tokens + rep2.completion_tokens,
        prompt_tokens_initial=rep1.prompt_tokens,
        prompt_tokens_continuation=rep2.prompt_tokens,
        finish_reason=rep2.finish_reason,
        truncated=rep2.finish_reason == "length",
        aborted_early=False,
        discarded_tokens=0,
        two_stage_continued=True,
        mean_logprob=mean_lp,
        wall_seconds=round(rep1.wall_seconds + rep2.wall_seconds, 4),
        gpu_seconds=round(rep1.gpu_seconds + rep2.gpu_seconds, 4),
        extracted_key=key,
        valid_format=vfmt,
    )


_CRITIQUE_OPTION_RE = re.compile(r"(?i)\boption\s*#?\s*(\d+)\b")


def _parse_critique_choice(
    raw_text: str,
    clusters: Sequence[Sequence[CandidateTrace]],
    domain: str,
) -> tuple[Optional[CandidateTrace], Optional[str], Optional[int]]:
    """Parse concise candidate-ID ``\\boxed{Option k}`` or exact answer from critique output."""
    parsed = parse_gemma4_thinking(raw_text)
    ans_zone = parsed.answer_text if (parsed.compliant and parsed.answer_text) else ""
    boxed = extract_boxed_answer(ans_zone) if ans_zone else None

    # 1. Prefer explicit Option k inside \boxed{...} or final answer text (strictly after thought closes!)
    for snippet in (boxed, ans_zone):
        if not snippet:
            continue
        m = _CRITIQUE_OPTION_RE.search(snippet)
        if m:
            idx = int(m.group(1))
            if 1 <= idx <= len(clusters):
                rep = min(clusters[idx - 1], key=lambda x: (not x.valid_format, x.truncated, x.completion_tokens, x.attempt_idx))
                return rep, f"Option {idx}", idx

    # 2. Fallback: exact answer match against active candidate clusters
    crit_key, _ = extract_candidate_key(raw_text, domain)
    if crit_key is not None:
        for c_idx, grp in enumerate(clusters, start=1):
            if _keys_equivalent(grp[0].extracted_key, crit_key, domain):
                rep = min(grp, key=lambda x: (not x.valid_format, x.truncated, x.completion_tokens, x.attempt_idx))
                return rep, crit_key, c_idx
    return None, crit_key, None


def _run_own_model_self_critique(
    *,
    blind_item: Mapping[str, Any],
    candidates: Sequence[CandidateTrace],
    backend: CompletionBackend,
    seed: int,
    fallback_strategy: str = "majority",
    max_tokens: int = 2560,
    tokenizer: Optional[Any] = None,
) -> tuple[CandidateTrace, dict[str, Any]]:
    """Optional concise candidate-ID own-model self-critique (strictly SAME model weights, zero external LLM).

    Distinguishes ``tie_breaking`` vs ``majority_overruling`` on identical candidate pools,
    falls back to ``fallback_strategy`` on truncation/unparseable output, and bills 100% of
    critique tokens (including failed/truncated critiques).
    """
    eval_suite.assert_inference_item_blind(blind_item)
    domain = str(blind_item["domain"])
    active = [c for c in candidates if not c.aborted_early and c.verifier_status != "falsified" and c.extracted_key is not None]
    baseline_chosen, base_meta = select_candidate(candidates, domain=domain, strategy=fallback_strategy)
    if len(active) <= 1:
        return baseline_chosen, {
            "triggered": False,
            "critique_case": "unanimous_or_single",
            "overruled_baseline_selector": False,
            "critique_tokens": 0,
            "critique_prefill_tokens": 0,
            "critique_gpu_s": 0.0,
            **base_meta,
        }

    # Cluster distinct surviving candidate answers with support counts (using fixed _keys_equivalent!)
    clusters: list[list[CandidateTrace]] = []
    for c in active:
        placed = False
        for grp in clusters:
            if _keys_equivalent(c.extracted_key, grp[0].extracted_key, domain):
                grp.append(c)
                placed = True
                break
        if not placed:
            clusters.append([c])
    if len(clusters) <= 1:
        return baseline_chosen, {
            "triggered": False,
            "critique_case": "unanimous_or_single",
            "overruled_baseline_selector": False,
            "critique_tokens": 0,
            "critique_prefill_tokens": 0,
            "critique_gpu_s": 0.0,
            **base_meta,
        }

    # Sort clusters by support count descending, then shortest valid representative
    clusters.sort(key=lambda g: (-len(g), min(c.completion_tokens for c in g)))
    shown_clusters = clusters[:4]
    critique_case = "tie_breaking" if len(shown_clusters[0]) == len(shown_clusters[1]) else "majority_overruling"

    opts_txt = "\n".join(
        f"Option {i+1} (support: {len(grp)}/{len(active)} attempts, answer = {grp[0].extracted_key}): "
        f"{min(grp, key=lambda x: x.completion_tokens).text[-300:]}"
        for i, grp in enumerate(shown_clusters)
    )
    critique_user = (
        f"Problem:\n{blind_item['prompt']}\n\n"
        f"Candidate options from independent attempts:\n{opts_txt}\n\n"
        "Be concise: check which option avoids arithmetic or logic errors and output ONLY "
        "its option label in \\boxed{Option k} (e.g. \\boxed{Option 1})."
    )
    critique_prompt = _render_base_prompt(
        {"messages": [{"role": "user", "content": critique_user}], "thinking": True, "tools": None},
        tokenizer=tokenizer,
    )
    rep = backend.complete(critique_prompt, max_tokens=max_tokens, seed=seed, logprobs=1)
    chosen, crit_extracted, crit_opt_idx = _parse_critique_choice(rep.text, shown_clusters, domain)
    used_fallback = chosen is None
    if chosen is None:
        chosen = baseline_chosen
    overruled = chosen.attempt_idx != baseline_chosen.attempt_idx
    return chosen, {
        "triggered": True,
        "critique_case": critique_case,
        "fallback_strategy": fallback_strategy,
        "used_fallback_selector": used_fallback,
        "overruled_baseline_selector": overruled,
        "critique_truncated": rep.finish_reason == "length",
        "critique_tokens": rep.completion_tokens,
        "critique_failed_tokens": rep.completion_tokens if used_fallback else 0,
        "critique_prefill_tokens": rep.prompt_tokens,
        "critique_gpu_s": rep.gpu_seconds,
        "critique_wall_s": rep.wall_seconds,
        "critique_extracted": crit_extracted,
        "critique_option_idx": crit_opt_idx,
        "baseline_attempt_idx": baseline_chosen.attempt_idx,
        "chosen_attempt_idx": chosen.attempt_idx,
    }


def _verify_candidates_with_dispatcher(
    *,
    blind_item: Mapping[str, Any],
    candidates: list[CandidateTrace],
    executor: vs.ToolExecutor,
) -> dict[str, Any]:
    """Run blind deterministic 9-tool verification over candidates; record final-answer vs. partial scope."""
    eval_suite.assert_inference_item_blind(blind_item)
    calls = 0
    ok_calls = 0
    confirmed = 0
    confirmed_final = 0
    confirmed_partial = 0
    falsified = 0
    tool_counts: Counter[str] = Counter()
    overhead_s = 0.0
    sandbox_cpu_s = 0.0

    for c in candidates:
        if c.aborted_early or c.extracted_key is None:
            continue
        spec = extract_blind_verification_spec(blind_item, c)
        if spec is None:
            c.verifier_status = "unverifiable"
            c.verifier_scope = None
            continue
        call, check_fn, scope = spec
        calls += 1
        tool_counts[call.tool] += 1
        res = executor.execute(call)
        overhead_s += res.elapsed_seconds
        sandbox_cpu_s += res.sandbox_cpu_seconds
        if not res.ok:
            c.verifier_status = "error"
            c.verifier_scope = scope
            c.verifier_details = {"tool": call.tool, "scope": scope, "error_class": res.error_class, "error": res.error_message}
            continue
        ok_calls += 1
        cand_val = _parse_numeric_candidate(c.extracted_key)
        passed = bool(cand_val is not None and check_fn(res.output, cand_val))
        c.verifier_status = "confirmed" if passed else "falsified"
        c.verifier_scope = scope
        c.verifier_details = {"tool": call.tool, "scope": scope, "passed": passed, "output": res.output}
        if passed:
            confirmed += 1
            if scope == VERIFIER_SCOPE_FINAL:
                confirmed_final += 1
            else:
                confirmed_partial += 1
        else:
            falsified += 1

    return {
        "verifier_calls": calls,
        "verifier_exec_ok": ok_calls,
        "verifier_confirmed": confirmed,
        "verifier_confirmed_final": confirmed_final,
        "verifier_confirmed_partial": confirmed_partial,
        "verifier_falsified": falsified,
        "verifier_covered": calls > 0,
        "verifier_overhead_seconds": round(overhead_s, 4),
        "sandbox_cpu_seconds": round(sandbox_cpu_s, 4),
        "tool_counts": dict(tool_counts),
    }


def run_item_mode(
    *,
    blind_item: Mapping[str, Any],
    mode: str,
    backend: CompletionBackend,
    policy: ControllerPolicy,
    executor: Optional[vs.ToolExecutor] = None,
    reused_pool: Optional[Sequence[CandidateTrace]] = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    base_seed: int = 0,
    random_abort_rate: float = 0.20,
    random_escalate_rate: Optional[float] = None,
    reuse_two_stage_c0: bool = False,
    tokenizer: Optional[Any] = None,
) -> dict[str, Any]:
    """Execute one blind evaluation item under the specified EdgeThink mode/ablation."""
    eval_suite.assert_inference_item_blind(blind_item)
    if mode not in ALL_MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {ALL_MODES}")

    domain = str(blind_item["domain"])
    prompt = _render_base_prompt(blind_item, tokenizer=tokenizer)
    t_item_start = time.monotonic()

    # Reuse compatible prior trajectories (same item/seeds) without double-counting evidence!
    reused_by_idx: dict[int, CandidateTrace] = {}
    if reused_pool:
        for tr in reused_pool:
            # Clear prior verifier status & scope on reuse so Core/Verified pools never bleed status across modes
            reused_by_idx[tr.attempt_idx] = dataclasses.replace(
                tr,
                reused_from="prior_compatible_pool",
                verifier_status=None,
                verifier_scope=None,
                verifier_details=None,
            )

    candidates: list[CandidateTrace] = []
    retry_tokens = 0
    retry_prefill = 0
    retry_gpu_s = 0.0
    structural_retry_triggered = False
    verifier_retry_triggered = False
    critique_meta: dict[str, Any] = {"triggered": False, "critique_tokens": 0, "critique_prefill_tokens": 0, "critique_gpu_s": 0.0}
    verifier_meta: dict[str, Any] = {
        "verifier_calls": 0,
        "verifier_exec_ok": 0,
        "verifier_confirmed": 0,
        "verifier_confirmed_final": 0,
        "verifier_confirmed_partial": 0,
        "verifier_falsified": 0,
        "verifier_covered": False,
        "verifier_overhead_seconds": 0.0,
        "sandbox_cpu_seconds": 0.0,
        "tool_counts": {},
    }

    def _merge_verifier_meta(dst: dict[str, Any], src: Mapping[str, Any]) -> None:
        dst["verifier_calls"] += int(src.get("verifier_calls", 0))
        dst["verifier_exec_ok"] += int(src.get("verifier_exec_ok", 0))
        dst["verifier_confirmed"] += int(src.get("verifier_confirmed", 0))
        dst["verifier_confirmed_final"] += int(src.get("verifier_confirmed_final", 0))
        dst["verifier_confirmed_partial"] += int(src.get("verifier_confirmed_partial", 0))
        dst["verifier_falsified"] += int(src.get("verifier_falsified", 0))
        dst["verifier_covered"] = bool(dst["verifier_covered"] or src.get("verifier_covered"))
        dst["verifier_overhead_seconds"] = round(float(dst["verifier_overhead_seconds"]) + float(src.get("verifier_overhead_seconds", 0.0)), 4)
        dst["sandbox_cpu_seconds"] = round(float(dst["sandbox_cpu_seconds"]) + float(src.get("sandbox_cpu_seconds", 0.0)), 4)
        tc = Counter(dst.get("tool_counts") or {})
        tc.update(src.get("tool_counts") or {})
        dst["tool_counts"] = dict(tc)

    def _get_or_gen(attempt_idx: int, *, two_stage: bool = False, force_abort: Optional[bool] = None) -> CandidateTrace:
        if attempt_idx in reused_by_idx and (not two_stage or (attempt_idx == 0 and reuse_two_stage_c0)):
            return reused_by_idx[attempt_idx]
        return _generate_one_attempt(
            prompt=prompt,
            domain=domain,
            attempt_idx=attempt_idx,
            seed=base_seed + attempt_idx * 1009,
            max_tokens=max_tokens,
            backend=backend,
            policy=policy,
            enable_two_stage_abort=two_stage,
            force_abort_decision=force_abort,
        )

    # --- Dispatch by Mode ---
    if mode == "fast_standalone":
        candidates.append(_get_or_gen(0))
        chosen = candidates[0]
        sel_meta = {"strategy": "standalone_k1", "has_disagreement": False, "distinct_valid_answers": int(chosen.extracted_key is not None)}

    elif mode in ("fast_core", "fast_verified"):
        c0 = _get_or_gen(0)
        candidates.append(c0)
        chosen = c0
        # 1-retry prompt-visible structural repair for IF / tool tasks ONLY
        if domain in ("ifeval", "tool"):
            viols = check_prompt_visible_structure(blind_item, c0.text)
            if viols:
                structural_retry_triggered = True
                repair_user = (
                    f"{blind_item['prompt']}\n\nYour previous draft violated these explicit formatting/schema constraints: "
                    f"{'; '.join(viols)}. Produce a corrected response satisfying every constraint."
                )
                repair_prompt = _render_base_prompt(
                    {
                        "messages": [{"role": "user", "content": repair_user}],
                        "thinking": bool(blind_item.get("thinking", True)),
                        "tools": blind_item.get("tools"),
                    },
                    tokenizer=tokenizer,
                )
                rep = backend.complete(repair_prompt, max_tokens=min(max_tokens, 2048), seed=base_seed + 777, logprobs=1)
                retry_tokens += rep.completion_tokens
                retry_prefill += rep.prompt_tokens
                retry_gpu_s += rep.gpu_seconds
                k_rep, v_rep = extract_candidate_key(rep.text, domain)
                c_rep = CandidateTrace(
                    attempt_idx=1, seed=base_seed + 777, text=rep.text, completion_tokens=rep.completion_tokens,
                    prompt_tokens_initial=rep.prompt_tokens, prompt_tokens_continuation=0,
                    finish_reason=rep.finish_reason, truncated=rep.finish_reason == "length",
                    aborted_early=False, discarded_tokens=0, two_stage_continued=False,
                    mean_logprob=rep.mean_logprob, wall_seconds=rep.wall_seconds, gpu_seconds=rep.gpu_seconds,
                    extracted_key=k_rep, valid_format=v_rep,
                )
                candidates.append(c_rep)
                chosen = c_rep
        if mode == "fast_verified" and domain in ("math", "stem") and executor is not None:
            verifier_meta = _verify_candidates_with_dispatcher(blind_item=blind_item, candidates=candidates, executor=executor)
            if chosen.verifier_status == "falsified":
                verifier_retry_triggered = True
                repair_user = (
                    f"{blind_item['prompt']}\n\nAn independent deterministic check falsified the candidate value "
                    f"{chosen.extracted_key}. Re-derive carefully and put the corrected answer in \\boxed{{}}."
                )
                repair_prompt = _render_base_prompt(
                    {"messages": [{"role": "user", "content": repair_user}], "thinking": True, "tools": None},
                    tokenizer=tokenizer,
                )
                rep = backend.complete(repair_prompt, max_tokens=max_tokens, seed=base_seed + 888, logprobs=1)
                retry_tokens += rep.completion_tokens
                retry_prefill += rep.prompt_tokens
                retry_gpu_s += rep.gpu_seconds
                k_rep, v_rep = extract_candidate_key(rep.text, domain)
                c_rep = CandidateTrace(
                    attempt_idx=1, seed=base_seed + 888, text=rep.text, completion_tokens=rep.completion_tokens,
                    prompt_tokens_initial=rep.prompt_tokens, prompt_tokens_continuation=0,
                    finish_reason=rep.finish_reason, truncated=rep.finish_reason == "length",
                    aborted_early=False, discarded_tokens=0, two_stage_continued=False,
                    mean_logprob=rep.mean_logprob, wall_seconds=rep.wall_seconds, gpu_seconds=rep.gpu_seconds,
                    extracted_key=k_rep, valid_format=v_rep,
                )
                candidates.append(c_rep)
                chosen = c_rep
        sel_meta = {"strategy": mode, "has_disagreement": False, "distinct_valid_answers": int(chosen.extracted_key is not None)}

    elif mode in ("balanced_core", "balanced_verified", "matched_random"):
        if domain in ("ifeval", "tool"):
            # On IF/tool tasks, Balanced inherits Fast structural validation + 1 retry
            return run_item_mode(
                blind_item=blind_item,
                mode="fast_core",
                backend=backend,
                policy=policy,
                executor=None,
                reused_pool=reused_pool,
                max_tokens=max_tokens,
                base_seed=base_seed,
                tokenizer=tokenizer,
            )
        rng_m = random.Random(f"matched_random:{blind_item['id']}:{base_seed}")
        # Primary B1-R/B3 Balanced retires two-stage P3072 (starts from one completed c0);
        # legacy P3072 remains opt-in (use_two_stage_p3072 is None or True) strictly as negative-result control!
        use_two_stage = (policy.use_two_stage_p3072 is not False)
        force_abort = (rng_m.random() < random_abort_rate) if (mode == "matched_random" and use_two_stage) else None
        c0 = _get_or_gen(0, two_stage=use_two_stage, force_abort=force_abort)
        candidates.append(c0)

        long_c0_escalate = (
            policy.escalate_to_k2_on_long_or_unboxed
            and c0.completion_tokens >= int(policy.checkpoint_p * 1.15)
            and (c0.two_stage_continued if use_two_stage else True)
        )
        ver_mode = policy.balanced_verify_mode or "verify_c0_and_active"

        if mode == "balanced_verified" and executor is not None and ver_mode == "verify_c0_and_active":
            # Verify c0 first on exact shared balanced_core c0:
            # - Early-stop at K=1 ONLY on sufficient final-answer confirmation (NEVER on partial checks!)
            # - Escalate if falsified, invalid, truncated, long, or partial-only with core escalation trigger
            _merge_verifier_meta(verifier_meta, _verify_candidates_with_dispatcher(blind_item=blind_item, candidates=[c0], executor=executor))
            if not is_sufficient_final_confirmation(c0):
                need_k2_v = (
                    (c0.verifier_status == "falsified")
                    or c0.aborted_early
                    or c0.truncated
                    or (not c0.valid_format)
                    or long_c0_escalate
                )
                if need_k2_v:
                    c1 = _get_or_gen(1)
                    candidates.append(c1)
                    _merge_verifier_meta(verifier_meta, _verify_candidates_with_dispatcher(blind_item=blind_item, candidates=[c1], executor=executor))
                    if not is_sufficient_final_confirmation(c1):
                        disagree = (
                            (c0.verifier_status == "falsified")
                            or c0.aborted_early
                            or (not c1.valid_format)
                            or (
                                c0.extracted_key is not None
                                and c1.extracted_key is not None
                                and not _keys_equivalent(c0.extracted_key, c1.extracted_key, domain)
                            )
                        )
                        if policy.escalate_to_k3_on_disagreement and disagree:
                            c2 = _get_or_gen(2)
                            candidates.append(c2)
                            _merge_verifier_meta(verifier_meta, _verify_candidates_with_dispatcher(blind_item=blind_item, candidates=[c2], executor=executor))
        else:
            esc_p = random_abort_rate if random_escalate_rate is None else float(random_escalate_rate)
            if mode == "matched_random" and not use_two_stage:
                # Purely random compute-matched escalation without peeking at c0 length/truncation/format
                need_k2 = rng_m.random() < esc_p
            else:
                need_k2 = c0.aborted_early or c0.truncated or (not c0.valid_format) or long_c0_escalate or (
                    mode == "matched_random" and rng_m.random() < esc_p
                )
            if need_k2:
                c1 = _get_or_gen(1)
                candidates.append(c1)
                # Conditional K=3 if attempt 0 was aborted, attempt 1 failed/truncated, or valid answers disagree
                disagree = (
                    c0.aborted_early
                    or (not c1.valid_format)
                    or (c0.extracted_key is not None and c1.extracted_key is not None and not _keys_equivalent(c0.extracted_key, c1.extracted_key, domain))
                )
                if policy.escalate_to_k3_on_disagreement and disagree:
                    candidates.append(_get_or_gen(2))

            if mode == "balanced_verified" and executor is not None:
                # Legacy disagreement-only gating (preserved for B1 backward-compat ablations)
                valid_keys = [c.extracted_key for c in candidates if not c.aborted_early and c.extracted_key is not None]
                uniq_keys: list[str] = []
                for vk in valid_keys:
                    if not any(_keys_equivalent(vk, uk, domain) for uk in uniq_keys):
                        uniq_keys.append(vk)
                if len(uniq_keys) > 1:
                    verifier_meta = _verify_candidates_with_dispatcher(blind_item=blind_item, candidates=candidates, executor=executor)
        chosen, sel_meta = select_candidate(candidates, domain=domain, strategy=policy.selector)

    elif mode in (
        "deep_core_no_critique",
        "deep_verified_no_critique",
        "deep_core",
        "deep_verified",
        "deep_core_critique_exp",
        "deep_verified_critique_exp",
    ):
        if domain in ("ifeval", "tool"):
            return run_item_mode(
                blind_item=blind_item,
                mode="fast_core",
                backend=backend,
                policy=policy,
                executor=None,
                reused_pool=reused_pool,
                max_tokens=max_tokens,
                base_seed=base_seed,
                tokenizer=tokenizer,
            )
        for k_i in range(5):
            candidates.append(_get_or_gen(k_i))
        if mode in ("deep_verified", "deep_verified_no_critique", "deep_verified_critique_exp") and executor is not None:
            verifier_meta = _verify_candidates_with_dispatcher(blind_item=blind_item, candidates=candidates, executor=executor)
        run_critique = (
            mode in ("deep_core_critique_exp", "deep_verified_critique_exp")
            or (mode in ("deep_core", "deep_verified") and (policy.enable_self_critique is not False))
        )
        if run_critique:
            # Optional concise candidate-ID own-model self-critique using policy.selector fallback
            chosen, critique_meta = _run_own_model_self_critique(
                blind_item=blind_item,
                candidates=candidates,
                backend=backend,
                seed=base_seed + 5555,
                fallback_strategy=policy.selector,
                max_tokens=int(policy.critique_max_tokens or 2560),
                tokenizer=tokenizer,
            )
            sel_meta = critique_meta
        else:
            chosen, sel_meta = select_candidate(candidates, domain=domain, strategy=policy.selector)

    else:  # uniform_k2, uniform_k3, uniform_k5
        k_num = int(mode.split("_k", 1)[1])
        for k_i in range(k_num):
            candidates.append(_get_or_gen(k_i))
        chosen, sel_meta = select_candidate(candidates, domain=domain, strategy=policy.selector)

    # Full 100% token & resource billing (kept + discarded + prefill + continuation + retries + critique)
    gen_kept = sum(c.completion_tokens for c in candidates if not c.aborted_early)
    gen_discarded = sum(c.discarded_tokens for c in candidates if c.aborted_early)
    prefill_init = sum(c.prompt_tokens_initial for c in candidates) + retry_prefill + int(critique_meta.get("critique_prefill_tokens", 0))
    prefill_cont = sum(c.prompt_tokens_continuation for c in candidates)
    crit_toks = int(critique_meta.get("critique_tokens", 0))
    total_gen_tokens = gen_kept + gen_discarded + retry_tokens + crit_toks
    gpu_s = sum(c.gpu_seconds for c in candidates) + retry_gpu_s + float(critique_meta.get("critique_gpu_s", 0.0))
    wall_s = round(time.monotonic() - t_item_start, 4)

    return {
        "id": str(blind_item["id"]),
        "domain": domain,
        "family": str(blind_item["family"]),
        "root_id": str(blind_item["root_id"]),
        "is_robustness_variant": bool(blind_item.get("is_robustness_variant", False)),
        "mode": mode,
        "chosen_text": chosen.text,
        "chosen_key": chosen.extracted_key,
        "chosen_attempt_idx": chosen.attempt_idx,
        "num_candidates_generated": len(candidates),
        "early_abort_triggered": any(c.aborted_early for c in candidates),
        "two_stage_continued": any(c.two_stage_continued for c in candidates),
        "structural_retry_triggered": structural_retry_triggered,
        "verifier_retry_triggered": verifier_retry_triggered,
        "self_critique_triggered": bool(critique_meta.get("triggered")),
        "selection_meta": sel_meta,
        "verifier_meta": verifier_meta,
        "tokens": {
            "generated_kept": gen_kept,
            "discarded_aborted": gen_discarded,
            "prefill_initial": prefill_init,
            "prefill_continuation": prefill_cont,
            "retry_tokens": retry_tokens,
            "self_critique_tokens": crit_toks,
            "total_generated_billed": total_gen_tokens,
        },
        "gpu_seconds": round(gpu_s, 4),
        "wall_seconds": wall_s,
        "sandbox_cpu_seconds": float(verifier_meta["sandbox_cpu_seconds"]),
        "candidates": [dataclasses.asdict(c) for c in candidates],
    }


def run_batch_mode(
    *,
    blind_items: Sequence[Mapping[str, Any]],
    mode: str,
    backend: CompletionBackend,
    policy: ControllerPolicy,
    executor: Optional[vs.ToolExecutor] = None,
    reused_by_id: Optional[Mapping[str, Sequence[CandidateTrace]]] = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    base_seed: int = 0,
    random_abort_rate: float = 0.20,
    random_escalate_rate: Optional[float] = None,
    reuse_two_stage_c0: bool = False,
    tokenizer: Optional[Any] = None,
    concurrency: int = 16,
    out_jsonl: Optional[Path] = None,
    resume: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    """Run all blind items concurrently (batched vLLM throughput) with thread-safe sandbox lock & resume."""
    for it in blind_items:
        eval_suite.assert_inference_item_blind(it)

    completed_by_id: dict[str, dict[str, Any]] = {}
    if resume and out_jsonl is not None and out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if "id" in rec:
                    completed_by_id[str(rec["id"])] = rec

    pending_items = [it for it in blind_items if str(it["id"]) not in completed_by_id]
    safe_exec: Optional[vs.ToolExecutor] = (
        _ThreadSafeToolExecutor(executor) if (executor is not None and concurrency > 1) else executor
    )

    write_lock = threading.Lock()
    fh = None
    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        mode_flag = "a" if (resume and out_jsonl.is_file()) else "w"
        fh = out_jsonl.open(mode_flag, encoding="utf-8")

    t0 = time.monotonic()
    try:
        def _worker(it: Mapping[str, Any]) -> dict[str, Any]:
            rec = run_item_mode(
                blind_item=it,
                mode=mode,
                backend=backend,
                policy=policy,
                executor=safe_exec,
                reused_pool=reused_by_id.get(str(it["id"])) if reused_by_id else None,
                max_tokens=max_tokens,
                base_seed=base_seed,
                random_abort_rate=random_abort_rate,
                random_escalate_rate=random_escalate_rate,
                reuse_two_stage_c0=reuse_two_stage_c0,
                tokenizer=tokenizer,
            )
            if fh is not None:
                with write_lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
            return rec

        workers = max(1, int(concurrency))
        if workers == 1 or len(pending_items) <= 1:
            for it in pending_items:
                rec = _worker(it)
                completed_by_id[str(rec["id"])] = rec
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_worker, it) for it in pending_items]
                for fut in as_completed(futs):
                    rec = fut.result()
                    completed_by_id[str(rec["id"])] = rec
    finally:
        if fh is not None:
            fh.close()

    elapsed = round(time.monotonic() - t0, 4)
    ordered = [completed_by_id[str(it["id"])] for it in blind_items]
    if out_jsonl is not None:
        # Canonicalize JSONL in original blind_items order once batch completes
        out_jsonl.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n",
            encoding="utf-8",
        )
    return ordered, elapsed


# ---------------------------------------------------------------------------
# Post-Hoc Hidden Evaluation, Nested pass@k, Selector Headroom & Telemetry
# ---------------------------------------------------------------------------


def score_runner_outputs(
    *,
    full_items: Sequence[Mapping[str, Any]],
    run_records: Sequence[Mapping[str, Any]],
    standalone_k1_correct_by_id: Optional[Mapping[str, bool]] = None,
    measurement_mode: str = "cpu_mock_test",
    memory_mode: str = "cpu_mock",
    peak_vram_mib: Optional[float] = None,
    billed_wall_seconds: Optional[float] = None,
    reused_trajectories_from: Optional[str] = None,
) -> dict[str, Any]:
    """Post-hoc hidden grading & complete resource/Pareto/headroom telemetry."""
    item_by_id = {str(it["id"]): it for it in full_items}
    scored_rows: list[dict[str, Any]] = []
    rescued = 0
    regressed = 0
    nested_pass: dict[int, list[int]] = {1: [], 2: [], 3: [], 5: []}
    selector_acc_by_strategy: dict[str, list[int]] = {"majority": [], "shortest_valid": [], "confidence_weighted": []}

    tot_tok = Counter()
    tot_gpu_s = 0.0
    tot_sbx_s = 0.0
    tot_ver_overhead_s = 0.0
    tot_ver_calls = 0
    tot_ver_ok = 0
    ver_covered_items = 0
    ver_tool_counts: Counter[str] = Counter()
    latencies: list[float] = []
    diversity_counts: list[int] = []

    for rec in run_records:
        iid = str(rec["id"])
        item = item_by_id[iid]
        grade = eval_suite.grade_suite_item(item, str(rec["chosen_text"]))
        strict_ok = bool(grade["strict_correct"])
        relaxed_ok = bool(grade["relaxed_correct"])

        if standalone_k1_correct_by_id is not None and iid in standalone_k1_correct_by_id:
            base_ok = bool(standalone_k1_correct_by_id[iid])
            if (not base_ok) and strict_ok:
                rescued += 1
            elif base_ok and (not strict_ok):
                regressed += 1

        # Nested pass@1/2/3/5 and selector bake-off over candidate pool
        cands_raw = rec.get("candidates") or []
        cands_ok = [bool(eval_suite.grade_suite_item(item, str(c["text"]))["strict_correct"]) for c in cands_raw]
        for k in (1, 2, 3, 5):
            if len(cands_ok) >= k:
                nested_pass[k].append(1 if any(cands_ok[:k]) else 0)
        if len(cands_raw) >= 2:
            cand_objs = [CandidateTrace(**c) for c in cands_raw]
            for sname in selector_acc_by_strategy:
                ch, _ = select_candidate(cand_objs, domain=str(item["domain"]), strategy=sname)
                selector_acc_by_strategy[sname].append(1 if eval_suite.grade_suite_item(item, ch.text)["strict_correct"] else 0)

        distinct_ans = len({c.get("extracted_key") for c in cands_raw if c.get("extracted_key") is not None})
        diversity_counts.append(distinct_ans)

        for tk, tv in (rec.get("tokens") or {}).items():
            tot_tok[tk] += int(tv)
        tot_gpu_s += float(rec.get("gpu_seconds", 0.0))
        tot_sbx_s += float(rec.get("sandbox_cpu_seconds", 0.0))
        vm = rec.get("verifier_meta") or {}
        tot_ver_overhead_s += float(vm.get("verifier_overhead_seconds", 0.0))
        tot_ver_calls += int(vm.get("verifier_calls", 0))
        tot_ver_ok += int(vm.get("verifier_exec_ok", 0))
        if vm.get("verifier_covered"):
            ver_covered_items += 1
        for tname, tcnt in (vm.get("tool_counts") or {}).items():
            ver_tool_counts[tname] += int(tcnt)
        latencies.append(float(rec.get("wall_seconds", 0.0)))

        scored_rows.append(
            {
                "id": iid,
                "domain": item["domain"],
                "family": item["family"],
                "root_id": item["root_id"],
                "is_robustness_variant": bool(item.get("is_robustness_variant", False)),
                "strict_correct": strict_ok,
                "relaxed_correct": relaxed_ok,
                "valid_format": bool(grade["valid_format"]),
            }
        )

    n = len(scored_rows)
    roots = [r for r in scored_rows if not r["is_robustness_variant"]]
    variants = [r for r in scored_rows if r["is_robustness_variant"]]
    strict_acc = sum(1 for r in scored_rows if r["strict_correct"]) / max(n, 1)
    relaxed_acc = sum(1 for r in scored_rows if r["relaxed_correct"]) / max(n, 1)
    root_strict_acc = sum(1 for r in roots if r["strict_correct"]) / max(len(roots), 1)

    nested_summary = {
        f"pass_at_{k}": (round(sum(v) / len(v), 5) if v else None)
        for k, v in nested_pass.items()
    }
    selector_summary = {
        s: (round(sum(v) / len(v), 5) if v else None)
        for s, v in selector_acc_by_strategy.items()
    }
    best_pass = nested_summary["pass_at_5"] or nested_summary["pass_at_3"] or nested_summary["pass_at_2"] or nested_summary["pass_at_1"]
    oracle_headroom_pp = round((best_pass - strict_acc) * 100.0, 2) if best_pass is not None else None

    wall_billed = float(billed_wall_seconds) if billed_wall_seconds is not None else tot_gpu_s
    gpu_usd = wall_billed / 3600.0 * RTX_PRO_6000_USD_PER_HOUR
    sbx_usd = tot_sbx_s * (vs.BASETEN_SANDBOX_USD_PER_VCPU_HOUR + vs.BASETEN_SANDBOX_USD_PER_GIB_HOUR) / 3600.0
    lat_sorted = sorted(latencies)
    p90 = lat_sorted[min(len(lat_sorted) - 1, int(math.ceil(0.90 * len(lat_sorted))) - 1)] if lat_sorted else 0.0

    return {
        "schema": "edgethink.live_runner_report.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "measurement_mode": measurement_mode,
            "memory_mode": memory_mode,
            "reused_trajectories_from": reused_trajectories_from,
            "double_counting_prevented": True,
            "two_stage_generation_doc": TWO_STAGE_DOCUMENTATION,
            "epistemic_disclosure": eval_suite.EPISTEMIC_DISCLOSURE,
        },
        "counts": {
            "n_total": n,
            "n_primary_roots": len(roots),
            "n_linked_robustness_variants": len(variants),
            "distinct_families": len({r["family"] for r in scored_rows}),
        },
        "accuracy": {
            "strict_accuracy_all": round(strict_acc, 5),
            "relaxed_accuracy_all": round(relaxed_acc, 5),
            "strict_accuracy_primary_roots": round(root_strict_acc, 5),
            "strict_accuracy_robustness_variants": (
                round(sum(1 for r in variants if r["strict_correct"]) / len(variants), 5) if variants else None
            ),
            "rescued_vs_standalone_k1": rescued,
            "regressed_vs_standalone_k1": regressed,
            "net_rescued_vs_standalone_k1": rescued - regressed,
        },
        "nested_ceilings_and_selectors": {
            **nested_summary,
            "selectors": selector_summary,
            "actual_selector_accuracy": round(strict_acc, 5),
            "oracle_selection_headroom_pp": oracle_headroom_pp,
            "mean_distinct_candidate_answers": round(sum(diversity_counts) / max(len(diversity_counts), 1), 3),
        },
        "tokens_and_compute": {
            **dict(tot_tok),
            "gpu_seconds": round(tot_gpu_s, 3),
            "billed_wall_seconds": round(wall_billed, 3),
            "gpu_cost_usd": round(gpu_usd, 6),
            "sandbox_cost_usd": round(sbx_usd, 6),
            "total_cost_usd": round(gpu_usd + sbx_usd, 6),
            "throughput_tok_per_s": round(tot_tok["total_generated_billed"] / max(wall_billed, 1e-6), 2),
            "throughput_per_request_tok_per_s": round(tot_tok["total_generated_billed"] / max(tot_gpu_s, 1e-6), 2),
            "median_latency_seconds": round(float(statistics.median(lat_sorted)), 4) if lat_sorted else None,
            "p90_latency_seconds": round(p90, 4),
            "peak_vram_mib": peak_vram_mib,
        },
        "verifier": {
            "calls": tot_ver_calls,
            "exec_ok": tot_ver_ok,
            "exec_success_rate": round(tot_ver_ok / tot_ver_calls, 4) if tot_ver_calls else None,
            "coverage_rate": round(ver_covered_items / max(n, 1), 4),
            "overhead_seconds": round(tot_ver_overhead_s, 4),
            "sandbox_cpu_seconds": round(tot_sbx_s, 4),
            "tool_counts": dict(ver_tool_counts),
        },
        "scored_rows": scored_rows,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Live EdgeThink Core & Verified runner (B1-B4).")
    p.add_argument("--blind-items", type=Path, required=True, help="Blind inference JSONL (zero gold fields).")
    p.add_argument("--mode", choices=ALL_MODES, default="balanced_core")
    p.add_argument("--model", required=True, help="HF model ID or local packed checkpoint.")
    p.add_argument("--revision", default=None)
    p.add_argument("--policy-json", type=Path, default=None, help="Frozen per-model ControllerPolicy JSON.")
    p.add_argument("--server-url", default=None, help="Already-running vLLM base URL (else launches local vllm serve).")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--concurrency", type=int, default=16, help="Concurrent vLLM request workers (default 16 for batched throughput).")
    p.add_argument("--resume", action="store_true", help="Resume from existing records_<mode>.jsonl if interrupted.")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--use-baseten-sandbox", action="store_true", help="Use real BasetenBoundedToolExecutor for Verified modes.")
    p.add_argument("--reused-records", type=Path, default=None, help="Optional compatible prior run JSONL to reuse K=1 traces.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "edgethink_live_runner")
    p.add_argument("--dry-run", action="store_true", help="Validate blind input & policy without launching GPU/sandbox.")
    args = p.parse_args(argv)

    blind_items = [json.loads(ln) for ln in args.blind_items.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for it in blind_items:
        eval_suite.assert_inference_item_blind(it)

    if args.policy_json and args.policy_json.is_file():
        raw_pol = json.loads(args.policy_json.read_text(encoding="utf-8"))
        policy = ControllerPolicy(**{k: v for k, v in raw_pol.items() if k != "policy_sha256"})
    else:
        policy = ControllerPolicy(model_id=args.model)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_validated",
                    "blind_items_count": len(blind_items),
                    "blindness_verified": True,
                    "mode": args.mode,
                    "model": args.model,
                    "concurrency": args.concurrency,
                    "gpu_memory_utilization": args.gpu_memory_utilization,
                    "policy_sha256": policy.policy_sha256(),
                    "two_stage_generation_doc": TWO_STAGE_DOCUMENTATION,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    out_dir = repro.validate_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reused_by_id: dict[str, list[CandidateTrace]] = {}
    if args.reused_records and args.reused_records.is_file():
        for ln in args.reused_records.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                reused_by_id[str(r["id"])] = [CandidateTrace(**c) for c in (r.get("candidates") or [])]

    proc = None
    executor: Optional[vs.ToolExecutor] = None
    vllm_log_path = out_dir / f"vllm_{args.mode}.log"
    vram_mon = PeakVramMonitor(interval_seconds=0.5)
    try:
        if args.mode.endswith("_verified"):
            executor = vs.BasetenBoundedToolExecutor(idle_ttl="5m") if args.use_baseten_sandbox else vs.LocalBoundedToolExecutor()

        vram_mon.start()
        if args.server_url:
            base_url = args.server_url.rstrip("/")
            served_name = repro.discover_served_model_name(base_url, args.model)
        else:
            served_name = "edgethink-live"
            base_url = f"http://127.0.0.1:{args.port}"
            proc = repro.start_local_vllm_server(
                args.model,
                revision=args.revision,
                port=args.port,
                served_model_name=served_name,
                max_model_len=16384,
                max_num_batched_tokens=16384,
                gpu_memory_utilization=args.gpu_memory_utilization,
                log_path=vllm_log_path,
                reasoning_parser=None,
            )

        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        backend = LiveVLLMCompletionBackend(base_url=base_url, served_model_name=served_name)
        out_jsonl = out_dir / f"records_{args.mode}.jsonl"
        records, elapsed = run_batch_mode(
            blind_items=blind_items,
            mode=args.mode,
            backend=backend,
            policy=policy,
            executor=executor,
            reused_by_id=reused_by_id,
            max_tokens=args.max_tokens,
            base_seed=args.seed,
            tokenizer=tok,
            concurrency=args.concurrency,
            out_jsonl=out_jsonl,
            resume=args.resume,
        )
        vram_mon.stop()
        vllm_mem = (
            cme.parse_vllm_memory_log(vllm_log_path.read_text(encoding="utf-8", errors="replace"))
            if vllm_log_path.is_file()
            else None
        )
        memory_mode = (
            "allocator_proxy_96gib_rtx_pro_6000"
            if args.gpu_memory_utilization < 0.25
            else "full_card_96gib_rtx_pro_6000"
        )
        meta = {
            "mode": args.mode,
            "model": args.model,
            "concurrency": args.concurrency,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "memory_mode": memory_mode,
            "policy_sha256": policy.policy_sha256(),
            "n_items": len(records),
            "billed_wall_seconds": round(elapsed, 2),
            "peak_vram_mib": vram_mon.peak_vram_mib,
            "initial_vram_mib": vram_mon.initial_vram_mib,
            "vllm_memory_telemetry": vllm_mem,
            "records_file": str(out_jsonl),
        }
        (out_dir / f"run_meta_{args.mode}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(meta, indent=2), flush=True)
        return 0
    finally:
        vram_mon.stop()
        if executor is not None:
            executor.close()
        repro.stop_local_vllm_server(proc)


if __name__ == "__main__":
    raise SystemExit(main())
