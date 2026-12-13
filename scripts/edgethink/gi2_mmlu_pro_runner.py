"""GI-2 Multi-Discipline MMLU-Pro Live-Logprob Runner & Offline Scorer (14 Disciplines, K=3 Pool).

Standalone module dedicated to GI-2 so frozen Final-300 code (``edgethink_live_runner.py``,
``plan_b_campaign.py``, ``plan_b_report.py``) remains byte-for-byte untouched.

Key design guarantees:
- Strictly blind inference: refuses any item containing gold/answer/reference fields.
- Native ``/v1/completions`` with ``logprobs=20`` (vLLM 0.32.0 default ``max_logprobs=20``).
- Extracts option-letter probability mass at the aligned decision token after ``<channel|>``,
  handling surface variants (``"C"``, ``" C"``, ``"(C"``, ``"C)"``, ``"**C"``) without ever
  matching multi-letter words (e.g. ``"Choice"``).
- Fail-loud missing confidence: sets ``confidence_valid=False`` and ``p_opt_chosen=None``
  whenever parsing or alignment fails (ZERO silent ``-0.5`` substitution).
- Compact storage (~0.11 KB/trace of confidence metadata; NEVER dumps full 20-token
  logprobs across thousands of thinking tokens).
- Default CLI mode is ``--dry-run`` ($0.00 spent; zero GPU jobs launched).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import constrained_memory_eval as cme  # noqa: E402
import reproduce_eval as repro  # noqa: E402
import sealed_eval_runner as sealed  # noqa: E402
from evaluation.general_retention import (  # noqa: E402
    MMLU_PRO_OPTION_LETTERS,
    _ANSWER_COLON,
    _ANSWER_IS,
    _BARE_LETTER,
    _BOXED_LETTER,
    extract_option_letter,
    split_thinking_response,
)
from evaluation.parsing import THOUGHT_END  # noqa: E402

GI2_MODELS = ("h3_qat_4", "google_w4_qat", "stock_bf16", "trained_w4_8")
GI2_SEEDS = (0, 1009, 2018)

TRAINED_W4_8_SPEC: dict[str, Any] = {
    "arm_id": "trained_w4_8",
    "display_name": "Trained W4-8 (conv_w4_marlin_ple_int8)",
    "source_kind": "bucket_master_repack",
    "base_repo_id": "google/gemma-4-E4B-it",
    "base_revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
    "bucket_master_subpath": "conv_w4_23/train/decoder_master.safetensors",
    "expected_master_sha256": "acb4226fb2416cbc4b5748367d495876765b3a37fb28c3cda50af6d7b18c9b55",
    "repack_config": "stock_w4_marlin_ple_int8",
    "expected_served_decoder_sha256": "ef0cd7f83ebb8d39079aeac6f13f9ac845f2c4df0b630a5735b5a9044a5256ad",
    "expected_embed_tokens_sha256": "0d41d67b6c68cbf4e5858b1e680c1679879cbbc336a9d6251da578819e4d9721",
    "expected_safetensors_bytes": 7504377444,
    "expected_ple_scheme": "int8_pack_g128",
}
DEFAULT_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
DEFAULT_MAX_TOKENS = 6144
DEFAULT_LOGPROBS = 20
DEFAULT_ADAPTIVE_TAU_P = 0.75
DEFAULT_ADAPTIVE_TAU_MARGIN = 0.35
DEFAULT_LENGTH_ROUTING_THRESHOLD = 1024  # Prespecified pure-length comparator (NOT probability confidence)
MIN_VALID_OPTION_MASS = 0.05
NATURAL_MMLU_PRO_TEST_COUNTS: dict[str, int] = {
    "biology": 717,
    "business": 789,
    "chemistry": 1132,
    "computer science": 410,
    "economics": 844,
    "engineering": 969,
    "health": 818,
    "history": 381,
    "law": 1101,
    "math": 1351,
    "other": 924,
    "philosophy": 499,
    "physics": 1299,
    "psychology": 798,
}

QUANT_STEM_5 = frozenset({"chemistry", "computer science", "economics", "engineering", "physics"})
REMAINING_2 = frozenset({"biology", "business"})
FACTUAL_NON_STEM_6 = frozenset({"health", "history", "law", "other", "philosophy", "psychology"})
MATH_1 = frozenset({"math"})

FORBIDDEN_BLIND_KEYS = frozenset(
    {"answer", "gold", "gold_answer", "answer_index", "cot_content", "reference_solution", "solution", "target"}
)

# Exact single-letter option surface token matcher (strips whitespace, parens, bold asterisks, punctuation).
_OPT_TOKEN_SURFACE = re.compile(r"^[\s(*`'\"\[\{]*([A-J])[\s)*`'\"\]\}.,:;!?]*$")


def assert_gi2_item_blind(item: Mapping[str, Any]) -> None:
    """Refuse any MMLU-Pro item leaking gold/answer fields into the inference environment."""
    leaked = sorted(set(item.keys()) & FORBIDDEN_BLIND_KEYS)
    if leaked:
        raise ValueError(f"GI-2 blindness violation on item {item.get('id')!r}: forbidden keys {leaked}")
    if not item.get("id") or not item.get("prompt"):
        raise ValueError(f"GI-2 item missing required id/prompt: {item.get('id')!r}")
    n_opts = int(item.get("n_options") or item.get("num_options") or len(item.get("options") or ()))
    if not (2 <= n_opts <= 10):
        raise ValueError(f"GI-2 item {item.get('id')!r} invalid n_options={n_opts}")


@dataclasses.dataclass
class LogprobCompletionReply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    wall_seconds: float
    tokens: list[str]
    token_logprobs: list[Optional[float]]
    top_logprobs: list[Optional[dict[str, float]]]
    text_offset: list[int]


class LogprobBackend(Protocol):
    backend_kind: str

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int,
        seed: int,
        logprobs: int = DEFAULT_LOGPROBS,
    ) -> LogprobCompletionReply: ...


class LiveLogprobVLLMBackend:
    """Native OpenAI-compatible ``/v1/completions`` client requesting ``logprobs=20``."""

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
        logprobs: int = DEFAULT_LOGPROBS,
    ) -> LogprobCompletionReply:
        url = f"{self.base_url}/v1/completions"
        payload: dict[str, Any] = {
            "model": self.served_model_name,
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": float(self.sampling["temperature"]),
            "top_p": float(self.sampling["top_p"]),
            "top_k": int(self.sampling["top_k"]),
            "seed": int(seed),
            "logprobs": int(logprobs),
            "skip_special_tokens": False,
            "add_special_tokens": False,
        }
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
        lp = choice.get("logprobs") or {}
        return LogprobCompletionReply(
            text=str(choice.get("text") or ""),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            wall_seconds=elapsed,
            tokens=list(lp.get("tokens") or []),
            token_logprobs=list(lp.get("token_logprobs") or []),
            top_logprobs=list(lp.get("top_logprobs") or []),
            text_offset=list(lp.get("text_offset") or []),
        )


def _find_extracted_letter_span(answer_text: str, num_options: int) -> tuple[Optional[str], Optional[tuple[int, int]]]:
    """Return ``(letter, (start_char, end_char))`` inside ``answer_text`` matching frozen ``extract_option_letter``."""
    letter = extract_option_letter(answer_text, num_options)
    if letter is None:
        return None, None
    # Locate exact span using the same priority order as evaluation.general_retention.extract_option_letter
    stripped = answer_text.strip()
    lead_ws = len(answer_text) - len(answer_text.lstrip())
    m = _BARE_LETTER.match(stripped)
    if m and m.group(1) == letter:
        return letter, (lead_ws + m.start(1), lead_ws + m.end(1))
    for pat in (_ANSWER_IS, _ANSWER_COLON, _BOXED_LETTER):
        matches = list(pat.finditer(stripped))
        if matches:
            last = matches[-1]
            if last.group(1) == letter:
                return letter, (lead_ws + last.start(1), lead_ws + last.end(1))
            break
    return letter, None


def _token_spans_in_completion(
    text: str,
    tokens: Sequence[str],
    text_offset: Sequence[int],
    prompt_len: int,
) -> tuple[list[tuple[int, int]], str]:
    """Map each token index to ``(start_in_completion, end_in_completion)`` char offsets and report offset mode."""
    if not tokens:
        return [], "empty"
    if len(text_offset) == len(tokens):
        first = int(text_offset[0])
        if prompt_len > 0 and first >= prompt_len:
            base, mode_lbl = prompt_len, "prompt_based"
        else:
            base, mode_lbl = 0, "completion_zero_based"
        rel = [int(o) - base for o in text_offset]
        if rel[0] >= 0 and all(rel[i] <= rel[i + 1] for i in range(len(rel) - 1)):
            spans: list[tuple[int, int]] = []
            for i, s in enumerate(rel):
                e = rel[i + 1] if (i + 1 < len(rel)) else max(s + len(tokens[i]), len(text))
                spans.append((s, e))
            return spans, mode_lbl
    spans = []
    pos = 0
    for tok in tokens:
        nxt = pos + len(tok)
        spans.append((pos, nxt))
        pos = nxt
    return spans, "cumulative_token_length_fallback"


def extract_option_confidence(
    reply: LogprobCompletionReply,
    *,
    num_options: int,
    prompt_len: int,
    thinking: bool = True,
) -> dict[str, Any]:
    """Extract fail-loud option-letter confidence metrics from a ``logprobs=20`` completion."""
    valid_letters = MMLU_PRO_OPTION_LETTERS[:num_options]
    mode = split_thinking_response(reply.text, thinking=thinking)
    letter, local_span = (
        _find_extracted_letter_span(mode.response, num_options) if (mode.mode_compliant and mode.response) else (None, None)
    )

    # Sequence-level and post-<channel|> answer-span mean token logprobs
    all_lps = [float(x) for x in reply.token_logprobs if isinstance(x, (int, float)) and math.isfinite(float(x))]
    seq_mean_lp = round(sum(all_lps) / len(all_lps), 5) if all_lps else None

    spans, text_offset_mode = _token_spans_in_completion(reply.text, reply.tokens, reply.text_offset, prompt_len)
    answer_start_char: Optional[int] = None
    if thinking:
        idx = reply.text.find(THOUGHT_END)
        if idx >= 0:
            answer_start_char = idx + len(THOUGHT_END)
    else:
        answer_start_char = 0

    answer_span_mean_lp: Optional[float] = None
    if answer_start_char is not None and spans and len(reply.token_logprobs) == len(spans):
        ans_lps = [
            float(lp)
            for (s, _e), lp in zip(spans, reply.token_logprobs)
            if s >= answer_start_char and isinstance(lp, (int, float)) and math.isfinite(float(lp))
        ]
        if ans_lps:
            answer_span_mean_lp = round(sum(ans_lps) / len(ans_lps), 5)

    # Align decision token position
    decision_pos: Optional[int] = None
    if letter is not None and local_span is not None and answer_start_char is not None and spans:
        # Find mode.response exact offset inside reply.text[answer_start_char:]
        ans_rel = reply.text.find(mode.response or "", answer_start_char)
        if ans_rel >= 0:
            target_char = ans_rel + local_span[0]
            for i, (s, e) in enumerate(spans):
                if s <= target_char < e:
                    decision_pos = i
                    break

    # Aggregate probability mass across single-letter surface variants in top_logprobs[decision_pos]
    confidence_valid = False
    missing_reason: Optional[str] = None
    p_opt_chosen: Optional[float] = None
    p_opt_raw: Optional[float] = None
    opt_margin: Optional[float] = None
    opt_entropy: Optional[float] = None
    option_probs_norm: Optional[dict[str, float]] = None
    decision_top_lp_compact: Optional[dict[str, float]] = None

    if not mode.mode_compliant:
        missing_reason = "mode_non_compliant"
    elif letter is None:
        missing_reason = "option_letter_unparseable"
    elif decision_pos is None or decision_pos >= len(reply.top_logprobs) or not reply.top_logprobs[decision_pos]:
        missing_reason = "decision_token_logprobs_unavailable"
    else:
        top_map = reply.top_logprobs[decision_pos]
        assert isinstance(top_map, Mapping)
        mass_by_letter: dict[str, float] = {L: 0.0 for L in valid_letters}
        for tok_str, lp_val in top_map.items():
            if not isinstance(lp_val, (int, float)) or not math.isfinite(float(lp_val)):
                continue
            m_surf = _OPT_TOKEN_SURFACE.match(str(tok_str))
            if m_surf:
                L = m_surf.group(1)
                if L in mass_by_letter:
                    mass_by_letter[L] += math.exp(float(lp_val))
        total_valid_mass = sum(mass_by_letter.values())
        if total_valid_mass < MIN_VALID_OPTION_MASS:
            missing_reason = f"low_valid_option_mass_{total_valid_mass:.4f}"
        else:
            norm = {L: mass_by_letter[L] / total_valid_mass for L in valid_letters}
            p_chosen = norm[letter]
            others = [v for k, v in norm.items() if k != letter]
            second = max(others) if others else 0.0
            ent = -sum(p * math.log(p) for p in norm.values() if p > 1e-12)
            confidence_valid = True
            p_opt_chosen = round(p_chosen, 5)
            p_opt_raw = round(mass_by_letter[letter], 5)
            opt_margin = round(p_chosen - second, 5)
            opt_entropy = round(ent, 5)
            option_probs_norm = {L: round(v, 5) for L, v in norm.items() if v >= 1e-4}
            # Store compact top-20 decision token dict only (never full thinking logprobs!)
            decision_top_lp_compact = {
                str(k): round(float(v), 4)
                for k, v in list(top_map.items())[:20]
                if isinstance(v, (int, float)) and math.isfinite(float(v))
            }

    decision_token_str = (
        reply.tokens[decision_pos]
        if (decision_pos is not None and 0 <= decision_pos < len(reply.tokens))
        else None
    )
    return {
        "mode_compliant": bool(mode.mode_compliant),
        "extracted_letter": letter,
        "confidence_valid": confidence_valid,
        "missing_confidence_reason": missing_reason,
        "p_opt_chosen": p_opt_chosen,
        "p_opt_raw": p_opt_raw,
        "opt_margin": opt_margin,
        "opt_entropy": opt_entropy,
        "answer_span_mean_lp": answer_span_mean_lp,
        "seq_mean_lp": seq_mean_lp,
        "decision_token_pos": decision_pos,
        "decision_token_str": decision_token_str,
        "text_offset_mode": text_offset_mode,
        "option_probs_norm": option_probs_norm,
        "decision_top_logprobs": decision_top_lp_compact,
    }


def _select_majority_shortest(cands: Sequence[Mapping[str, Any]]) -> Optional[str]:
    valid = [c for c in cands if c.get("extracted_letter") is not None]
    if not valid:
        return None
    counts = Counter(str(c["extracted_letter"]) for c in valid)
    top_n = max(counts.values())
    tied = [L for L, cnt in counts.items() if cnt == top_n]
    if len(tied) == 1:
        return tied[0]
    best_tok = {
        L: min(int(c.get("completion_tokens") or 10**9) for c in valid if str(c["extracted_letter"]) == L)
        for L in tied
    }
    return min(tied, key=lambda L: (best_tok[L], tied.index(L)))


def _select_shortest_valid(cands: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """Select the valid extracted option letter with minimum completion_tokens (deterministic first tie-break)."""
    valid = [(idx, c) for idx, c in enumerate(cands) if c.get("extracted_letter") is not None]
    if not valid:
        return None
    _idx, best = min(valid, key=lambda pair: (int(pair[1].get("completion_tokens") or 10**9), pair[0]))
    return str(best["extracted_letter"])


def _adaptive_length_k_and_pick(
    cands: Sequence[Mapping[str, Any]],
    *,
    length_threshold_tokens: int = DEFAULT_LENGTH_ROUTING_THRESHOLD,
) -> tuple[int, Optional[str], int]:
    """Prespecified pure-length routing comparator (explicitly NOT probability confidence)."""
    c0 = cands[0]
    esc_c1 = (
        (c0.get("extracted_letter") is None)
        or bool(c0.get("truncated"))
        or (int(c0.get("completion_tokens") or 0) >= int(length_threshold_tokens))
    )
    if not esc_c1 or len(cands) < 2:
        return 1, c0.get("extracted_letter"), int(c0.get("completion_tokens") or 0)
    c1 = cands[1]
    agree = (c0.get("extracted_letter") is not None) and (c0.get("extracted_letter") == c1.get("extracted_letter"))
    if agree or len(cands) < 3:
        used = cands[:2]
        toks = sum(int(c.get("completion_tokens") or 0) for c in used)
        return 2, _select_majority_shortest(used), toks
    used = cands[:3]
    toks = sum(int(c.get("completion_tokens") or 0) for c in used)
    return 3, _select_majority_shortest(used), toks


def _select_confidence_weighted(cands: Sequence[Mapping[str, Any]], *, temperature: float = 1.0) -> Optional[str]:
    """Prespecified confidence-weighted vote: sums ``p_opt_chosen`` (fallback ``exp(answer_span_mean_lp)``) per letter."""
    scores: dict[str, float] = defaultdict(float)
    first_seen: dict[str, int] = {}
    for idx, c in enumerate(cands):
        L = c.get("extracted_letter")
        if L is None:
            continue
        L_s = str(L)
        if L_s not in first_seen:
            first_seen[L_s] = idx
        if c.get("confidence_valid") and c.get("p_opt_chosen") is not None:
            p = max(1e-6, min(1.0 - 1e-6, float(c["p_opt_chosen"])))
            if abs(temperature - 1.0) > 1e-6:
                logit = math.log(p / (1.0 - p)) / max(0.05, float(temperature))
                w = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
            else:
                w = p
        elif c.get("answer_span_mean_lp") is not None:
            w = math.exp(max(-20.0, min(0.0, float(c["answer_span_mean_lp"]))))
        else:
            w = 0.0  # Fail-loud missing confidence gets zero extra tie-break weight
        scores[L_s] += w
    if not scores:
        return None
    return max(scores.keys(), key=lambda L: (scores[L], -first_seen[L]))


def _adaptive_core_k_and_pick(
    cands: Sequence[Mapping[str, Any]],
    *,
    tau_p: float = DEFAULT_ADAPTIVE_TAU_P,
    tau_margin: float = DEFAULT_ADAPTIVE_TAU_MARGIN,
) -> tuple[int, Optional[str], int]:
    """Prespecified GI-2 Adaptive Core escalation over nested K=3 pool (zero gold peeking)."""
    c0 = cands[0]
    esc_c1 = (
        (not c0.get("confidence_valid"))
        or bool(c0.get("truncated"))
        or (c0.get("p_opt_chosen") is None)
        or (float(c0["p_opt_chosen"]) < tau_p)
        or (c0.get("opt_margin") is not None and float(c0["opt_margin"]) < tau_margin)
    )
    if not esc_c1 or len(cands) < 2:
        return 1, c0.get("extracted_letter"), int(c0.get("completion_tokens") or 0)
    c1 = cands[1]
    agree = (c0.get("extracted_letter") is not None) and (c0.get("extracted_letter") == c1.get("extracted_letter"))
    if agree or len(cands) < 3:
        used = cands[:2]
        toks = sum(int(c.get("completion_tokens") or 0) for c in used)
        return 2, _select_confidence_weighted(used), toks
    used = cands[:3]
    toks = sum(int(c.get("completion_tokens") or 0) for c in used)
    return 3, _select_confidence_weighted(used), toks


def compute_ece_and_brier(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and Brier score on confidence-valid items."""
    if not probs:
        return {"n": 0, "ece": None, "brier": None}
    n = len(probs)
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == hi)]
        if not idxs:
            continue
        conf = sum(probs[i] for i in idxs) / len(idxs)
        acc = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)
    return {"n": n, "ece": round(ece, 4), "brier": round(brier, 4)}


def run_gi2_full_k3_pool(
    *,
    blind_items: Sequence[Mapping[str, Any]],
    backend: LogprobBackend,
    tokenizer: Optional[Any] = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    seeds: Sequence[int] = GI2_SEEDS,
    logprobs: int = DEFAULT_LOGPROBS,
    concurrency: int = 32,
    out_jsonl: Optional[Path] = None,
) -> tuple[list[dict[str, Any]], float]:
    """Collect full K=3 nested pool with compact ``logprobs=20`` option confidences (100% blind)."""
    for it in blind_items:
        assert_gi2_item_blind(it)

    def _format_prompt(item: Mapping[str, Any]) -> str:
        msgs = item.get("messages") or [{"role": "user", "content": str(item["prompt"])}]
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            return str(
                tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=bool(item.get("thinking", True)),
                )
            )
        return str(item["prompt"])

    def _run_one(item: Mapping[str, Any]) -> dict[str, Any]:
        prompt_str = _format_prompt(item)
        n_opts = int(item.get("n_options") or item.get("num_options") or len(item.get("options") or ()))
        thinking = bool(item.get("thinking", True))
        cands: list[dict[str, Any]] = []
        for idx, sd in enumerate(seeds):
            rep = backend.complete(prompt_str, max_tokens=max_tokens, seed=int(sd), logprobs=logprobs)
            conf = extract_option_confidence(rep, num_options=n_opts, prompt_len=len(prompt_str), thinking=thinking)
            cands.append(
                {
                    "attempt_idx": idx,
                    "seed": int(sd),
                    "text": rep.text,
                    "prompt_tokens": rep.prompt_tokens,
                    "completion_tokens": rep.completion_tokens,
                    "finish_reason": rep.finish_reason,
                    "truncated": rep.finish_reason == "length",
                    "wall_seconds": rep.wall_seconds,
                    **conf,
                }
            )
        return {
            "id": str(item["id"]),
            "category": str(item.get("category") or "unknown").strip().casefold(),
            "num_options": n_opts,
            "candidates": cands,
        }

    t0 = time.monotonic()
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futs = [pool.submit(_run_one, it) for it in blind_items]
        for fut in as_completed(futs):
            records.append(fut.result())
    id_order = {str(it["id"]): i for i, it in enumerate(blind_items)}
    records.sort(key=lambda r: id_order[str(r["id"])])
    dt = round(time.monotonic() - t0, 2)
    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return records, dt


def score_gi2_pool(
    *,
    gold_items: Sequence[Mapping[str, Any]],
    pool_records: Sequence[Mapping[str, Any]],
    tau_p: float = DEFAULT_ADAPTIVE_TAU_P,
    tau_margin: float = DEFAULT_ADAPTIVE_TAU_MARGIN,
    length_threshold_tokens: int = DEFAULT_LENGTH_ROUTING_THRESHOLD,
    n_random_seeds: int = 500,
    n_bootstrap: int = 2000,
    rng_seed: int = 20261211,
) -> dict[str, Any]:
    """Score GI-2 full K=3 pool offline in owner environment across all comparators, domain groups, and weighting."""
    gold_by_id = {str(it["id"]): it for it in gold_items}
    rec_by_id = {str(r["id"]): r for r in pool_records}
    ids = [str(it["id"]) for it in gold_items]
    if set(ids) != set(rec_by_id):
        raise ValueError("gold_items and pool_records ID sets do not match")

    per_item: list[dict[str, Any]] = []
    k1_probs: list[float] = []
    k1_labels: list[int] = []
    missing_conf_k1 = 0
    missing_conf_reasons: Counter[str] = Counter()

    for iid in ids:
        g = gold_by_id[iid]
        gold_ans = str(g["answer"]).strip().upper()
        cat = str(g["category"]).strip().casefold()
        cands = rec_by_id[iid]["candidates"]
        c0 = cands[0]
        k1_pick = c0.get("extracted_letter")
        k3_maj_pick = _select_majority_shortest(cands[:3])
        k3_short_pick = _select_shortest_valid(cands[:3])
        k3_conf_pick = _select_confidence_weighted(cands[:3])
        adap_k, adap_pick, adap_toks = _adaptive_core_k_and_pick(cands, tau_p=tau_p, tau_margin=tau_margin)
        len_k, len_pick, len_toks = _adaptive_length_k_and_pick(cands, length_threshold_tokens=length_threshold_tokens)
        k1_ok = int(k1_pick == gold_ans)
        if c0.get("confidence_valid") and c0.get("p_opt_chosen") is not None:
            k1_probs.append(float(c0["p_opt_chosen"]))
            k1_labels.append(k1_ok)
        else:
            missing_conf_k1 += 1
            missing_conf_reasons[str(c0.get("missing_confidence_reason") or "unknown")] += 1
        oracle_ok = int(any(c.get("extracted_letter") == gold_ans for c in cands[:3]))
        k1_toks = int(c0.get("completion_tokens") or 0)
        k2_toks = sum(int(c.get("completion_tokens") or 0) for c in cands[:2])
        k3_toks = sum(int(c.get("completion_tokens") or 0) for c in cands[:3])
        per_item.append(
            {
                "id": iid,
                "category": cat,
                "k1_ok": k1_ok,
                "k3_maj_ok": int(k3_maj_pick == gold_ans),
                "k3_short_ok": int(k3_short_pick == gold_ans),
                "k3_conf_ok": int(k3_conf_pick == gold_ans),
                "adap_ok": int(adap_pick == gold_ans),
                "adap_k": adap_k,
                "adap_toks": adap_toks,
                "len_ok": int(len_pick == gold_ans),
                "len_k": len_k,
                "len_toks": len_toks,
                "oracle_ok": oracle_ok,
                "k1_toks": k1_toks,
                "k2_toks": k2_toks,
                "k3_toks": k3_toks,
                "k2_pick_ok": int(_select_confidence_weighted(cands[:2]) == gold_ans),
            }
        )

    n = len(per_item)
    target_k_extra = sum(r["adap_k"] - 1 for r in per_item)
    target_toks = sum(r["adap_toks"] for r in per_item)

    # 500-seed K-matched AND token-matched random null over identical K=3 pool
    rng = random.Random(rng_seed)
    k_null_accs: list[float] = []
    tok_null_accs: list[float] = []
    tok_null_budgets: list[int] = []
    idx_all = list(range(n))
    for _ in range(n_random_seeds):
        ks = [1] * n
        rem = target_k_extra
        order = idx_all[:]
        rng.shuffle(order)
        for i in order:
            if rem <= 0:
                break
            add = min(2, rem)
            ks[i] += add
            rem -= add
        k_hits = sum(
            per_item[i]["k1_ok"] if ks[i] == 1 else (per_item[i]["k2_pick_ok"] if ks[i] == 2 else per_item[i]["k3_conf_ok"])
            for i in idx_all
        )
        k_null_accs.append(k_hits / n)

        order2 = idx_all[:]
        rng.shuffle(order2)
        spent = sum(r["k1_toks"] for r in per_item)
        hits = sum(r["k1_ok"] for r in per_item)
        for i in order2:
            delta_tok = per_item[i]["k3_toks"] - per_item[i]["k1_toks"]
            if spent + delta_tok <= target_toks + 1500:
                spent += delta_tok
                hits += per_item[i]["k3_conf_ok"] - per_item[i]["k1_ok"]
        tok_null_accs.append(hits / n)
        tok_null_budgets.append(spent)

    k_null_sorted = sorted(k_null_accs)
    tok_null_sorted = sorted(tok_null_accs)

    def _rr(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
        resc = sum(1 for r in rows if r[key] == 1 and r["k1_ok"] == 0)
        regr = sum(1 for r in rows if r[key] == 0 and r["k1_ok"] == 1)
        return {"rescued": resc, "regressed": regr, "net": resc - regr}

    def _summarize_group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        m = len(rows)
        if m == 0:
            return {"n": 0}
        k1 = sum(r["k1_ok"] for r in rows) / m
        k3m = sum(r["k3_maj_ok"] for r in rows) / m
        k3s = sum(r["k3_short_ok"] for r in rows) / m
        k3c = sum(r["k3_conf_ok"] for r in rows) / m
        adp = sum(r["adap_ok"] for r in rows) / m
        lnr = sum(r["len_ok"] for r in rows) / m
        orc = sum(r["oracle_ok"] for r in rows) / m
        inc_hr = orc - k1
        b_rng = random.Random(rng_seed + m)
        paired_diffs: list[float] = []
        for _ in range(n_bootstrap):
            s = 0
            for _k in range(m):
                j = b_rng.randrange(m)
                s += rows[j]["adap_ok"] - rows[j]["k1_ok"]
            paired_diffs.append(s / m)
        paired_diffs.sort()
        ci_lo = paired_diffs[int(0.025 * len(paired_diffs))]
        ci_hi = paired_diffs[min(len(paired_diffs) - 1, int(0.975 * len(paired_diffs)))]
        return {
            "n": m,
            "k1_standalone": round(k1, 4),
            "k3_majority": round(k3m, 4),
            "k3_shortest_valid": round(k3s, 4),
            "k3_confidence": round(k3c, 4),
            "adaptive_core": round(adp, 4),
            "adaptive_length_routing": round(lnr, 4),
            "oracle_pass_at_3": round(orc, 4),
            "total_oracle_headroom_pp": round(100.0 * inc_hr, 2),
            "remaining_headroom_above_k3_maj_pp": round(100.0 * (orc - k3m), 2),
            "adaptive_pct_of_incremental_headroom_recovered": round(100.0 * (adp - k1) / inc_hr, 2) if inc_hr > 1e-9 else 0.0,
            "adaptive_minus_k1_pp": round(100.0 * (adp - k1), 2),
            "adaptive_minus_k1_ci95_pp": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
            "mean_adaptive_k": round(sum(r["adap_k"] for r in rows) / m, 3),
            "mean_length_routing_k": round(sum(r["len_k"] for r in rows) / m, 3),
            "rescues_and_regressions_vs_k1": {
                "k3_majority": _rr(rows, "k3_maj_ok"),
                "k3_shortest_valid": _rr(rows, "k3_short_ok"),
                "k3_confidence": _rr(rows, "k3_conf_ok"),
                "adaptive_core": _rr(rows, "adap_ok"),
                "adaptive_length_routing": _rr(rows, "len_ok"),
            },
            "generated_tokens": {
                "k1_standalone": sum(r["k1_toks"] for r in rows),
                "adaptive_core": sum(r["adap_toks"] for r in rows),
                "adaptive_length_routing": sum(r["len_toks"] for r in rows),
                "uniform_k3": sum(r["k3_toks"] for r in rows),
            },
        }

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in per_item:
        by_cat[r["category"]].append(r)

    present_cats = [c for c in by_cat if c in NATURAL_MMLU_PRO_TEST_COUNTS]
    nat_tot = sum(NATURAL_MMLU_PRO_TEST_COUNTS[c] for c in present_cats)
    natural_reweighted: dict[str, Any] = {"present_disciplines": len(present_cats), "natural_test_total_weight": nat_tot}
    if nat_tot > 0:
        for metric_key, out_name in (
            ("k1_ok", "k1_standalone"),
            ("k3_maj_ok", "k3_majority"),
            ("k3_short_ok", "k3_shortest_valid"),
            ("k3_conf_ok", "k3_confidence"),
            ("adap_ok", "adaptive_core"),
            ("len_ok", "adaptive_length_routing"),
            ("oracle_ok", "oracle_pass_at_3"),
        ):
            w_acc = sum(
                (NATURAL_MMLU_PRO_TEST_COUNTS[c] / nat_tot) * (sum(r[metric_key] for r in by_cat[c]) / len(by_cat[c]))
                for c in present_cats
            )
            natural_reweighted[out_name] = round(w_acc, 4)

    groups = {
        "balanced_14_overall": _summarize_group(per_item),
        "natural_distribution_reweighted_overall": natural_reweighted,
        "non_math_13": _summarize_group([r for r in per_item if r["category"] not in MATH_1]),
        "quant_stem_5": _summarize_group([r for r in per_item if r["category"] in QUANT_STEM_5]),
        "factual_non_stem_6": _summarize_group([r for r in per_item if r["category"] in FACTUAL_NON_STEM_6]),
        "remaining_2": _summarize_group([r for r in per_item if r["category"] in REMAINING_2]),
        "math_1": _summarize_group([r for r in per_item if r["category"] in MATH_1]),
    }

    return {
        "schema": "edgethink.gi2_mmlu_pro_report.v2",
        "n_items": n,
        "balanced_vs_natural_disclosure": (
            "The 700-item holdout uses balanced 50/discipline quotas (1/14 each), NOT the natural full MMLU-Pro "
            "subject distribution; both balanced_14_overall and natural_distribution_reweighted_overall are reported."
        ),
        "missing_confidence_k1_count": missing_conf_k1,
        "missing_confidence_k1_rate": round(missing_conf_k1 / n, 4),
        "missing_confidence_k1_reasons": dict(missing_conf_reasons),
        "k1_calibration": compute_ece_and_brier(k1_probs, k1_labels),
        "primary_groups": groups,
        "exploratory_by_discipline": {k: _summarize_group(v) for k, v in sorted(by_cat.items())},
        "matched_random_500seed": {
            "n_simulations": n_random_seeds,
            "allocation_variability_note": (
                "500-seed matched-random simulations characterize allocation variability on one dataset; "
                "they are NOT 500 independent experimental datasets."
            ),
            "k_matched_mean": round(sum(k_null_sorted) / len(k_null_sorted), 4),
            "k_matched_p05_p95": [round(k_null_sorted[int(0.05 * len(k_null_sorted))], 4), round(k_null_sorted[int(0.95 * len(k_null_sorted))], 4)],
            "tok_matched_mean": round(sum(tok_null_sorted) / len(tok_null_sorted), 4),
            "tok_matched_p05_p95": [round(tok_null_sorted[int(0.05 * len(tok_null_sorted))], 4), round(tok_null_sorted[int(0.95 * len(tok_null_sorted))], 4)],
            "target_adaptive_tokens": target_toks,
            "tok_matched_tolerance_tokens": 1500,
            "tok_matched_realized_budget_mean": round(sum(tok_null_budgets) / len(tok_null_budgets), 1),
        },
    }


def _exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts ``(b, c)``."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def stage_trained_w4_8_packed_checkpoint(
    *,
    bucket_mount: Path,
    work_dir: Path,
    overlay_fn: Optional[Callable[[Path, Path], tuple[Path, dict[str, Any]]]] = None,
    run_fn: Callable[..., Any] = subprocess.run,
) -> tuple[Path, dict[str, Any]]:
    """Materialize Trained W4-8 (symmetric W4 g=64 Marlin + INT8 PLE) strictly in ephemeral /tmp.

    Reproduces the exact historical ``conv_w4_23/deploy`` recipe (``stock_w4_marlin_ple_int8`` on
    Stage-1 master ``acb4226f...``), verifies ``served_decoder_linear_sha256``, ``embed_tokens_sha256``,
    ``int8_pack_g128`` PLE stats, and exact serialized byte size before serving, and deletes temporary
    BF16 stock/overlay copies before vLLM starts so zero weight bytes are ever uploaded.
    """
    spec = TRAINED_W4_8_SPEC
    master_src = bucket_mount / spec["bucket_master_subpath"]
    if not master_src.is_file():
        raise FileNotFoundError(f"Trained W4-8 continuous decoder master not found at {master_src}")
    master_sha = sealed.sha256_file(master_src)
    if master_sha != spec["expected_master_sha256"]:
        raise ValueError(
            f"Trained W4-8 master SHA-256 {master_sha} != expected {spec['expected_master_sha256']}"
        )

    packed_dir = work_dir / "trained_w4_8_packed"
    pack_json = work_dir / "trained_w4_8_pack.json"
    if packed_dir.exists():
        shutil.rmtree(packed_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if overlay_fn is None:
        import conventional_w4_23 as conv_w4  # noqa: PLC0415

        overlay_fn = conv_w4.overlay_source

    t_pack = time.monotonic()
    source_dir, _trained = overlay_fn(master_src.parent, work_dir)
    try:
        pack_cmd = [
            sys.executable,
            "-u",
            str(SCRIPTS_DIR / "deploy_bench_22f.py"),
            "pack",
            "--config",
            spec["repack_config"],
            "--source",
            str(source_dir),
            "--out-dir",
            str(packed_dir),
            "--out",
            str(pack_json),
        ]
        run_fn(pack_cmd, check=True)
    finally:
        shutil.rmtree(source_dir, ignore_errors=True)
        shutil.rmtree(work_dir / "stock", ignore_errors=True)

    if not pack_json.is_file():
        raise FileNotFoundError(f"trained_w4_8: packer did not produce {pack_json}")
    pack_meta = json.loads(pack_json.read_text(encoding="utf-8"))
    served_sha = pack_meta.get("served_decoder_linear_sha256")
    if served_sha != spec["expected_served_decoder_sha256"]:
        raise ValueError(
            f"trained_w4_8: served_decoder_linear_sha256 {served_sha} != expected {spec['expected_served_decoder_sha256']}"
        )
    embed_sha = pack_meta.get("embed_tokens_sha256")
    if embed_sha != spec["expected_embed_tokens_sha256"]:
        raise ValueError(
            f"trained_w4_8: embed_tokens_sha256 {embed_sha} != expected {spec['expected_embed_tokens_sha256']}"
        )
    if not (pack_meta.get("key_audit") or {}).get("passed", False):
        raise ValueError("trained_w4_8: pack key_audit did not pass")
    ple_scheme = (pack_meta.get("ple_stats") or {}).get("scheme_name")
    if ple_scheme != spec["expected_ple_scheme"]:
        raise ValueError(f"trained_w4_8: ple scheme {ple_scheme!r} != expected {spec['expected_ple_scheme']!r}")
    packed_st = packed_dir / "model.safetensors"
    if not packed_st.is_file():
        raise FileNotFoundError(f"trained_w4_8: expected packed weights at {packed_st}")
    packed_bytes = packed_st.stat().st_size
    if packed_bytes != spec["expected_safetensors_bytes"]:
        raise ValueError(
            f"trained_w4_8: model.safetensors size {packed_bytes} != expected {spec['expected_safetensors_bytes']}"
        )

    digest_info = {
        "arm_id": "trained_w4_8",
        "display_name": spec["display_name"],
        "verified": True,
        "repack_config": spec["repack_config"],
        "master_sha256": master_sha,
        "served_decoder_linear_sha256": served_sha,
        "embed_tokens_sha256": embed_sha,
        "model_safetensors_bytes": packed_bytes,
        "model_safetensors_sha256": sealed.sha256_file(packed_st),
        "serialized_checkpoint_gib": pack_meta.get("serialized_checkpoint_gib"),
        "numerical_decoder_bpw": pack_meta.get("numerical_decoder_bpw"),
        "physical_decoder_bpw": pack_meta.get("physical_decoder_bpw"),
        "ple_stats": pack_meta.get("ple_stats"),
        "pack_wall_seconds": round(time.monotonic() - t_pack, 2),
        "ephemeral_tmp_only_zero_hf_upload": True,
    }
    return packed_dir, digest_info


def score_gi2_paired_k1(
    *,
    gold_items: Sequence[Mapping[str, Any]],
    cand_records: Sequence[Mapping[str, Any]],
    ref_records: Sequence[Mapping[str, Any]],
    cand_label: str = "trained_w4_8",
    ref_label: str = "h3_qat_4",
    n_bootstrap: int = 10_000,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Owner-side item-by-item paired K=1 (c0, seed=0) McNemar + bootstrap 95% CI contrast on GI-2 MMLU-Pro-700."""
    gold_by_id = {str(it["id"]): it for it in gold_items}
    cand_by_id = {str(r["id"]): r for r in cand_records}
    ref_by_id = {str(r["id"]): r for r in ref_records}
    ids = [str(it["id"]) for it in gold_items]
    if set(ids) != set(cand_by_id):
        raise ValueError(f"{cand_label} pool IDs do not match gold_items IDs")
    if set(ids) != set(ref_by_id):
        raise ValueError(f"{ref_label} pool IDs do not match gold_items IDs")

    per_item: list[dict[str, Any]] = []
    cand_probs: list[float] = []
    cand_labels: list[int] = []
    cand_missing_conf = 0
    cand_trunc = 0
    cand_toks_total = 0
    ref_toks_total = 0

    for iid in ids:
        g = gold_by_id[iid]
        gold_ans = str(g["answer"]).strip().upper()
        cat = str(g["category"]).strip().casefold()
        c_cands = cand_by_id[iid]["candidates"]
        r_cands = ref_by_id[iid]["candidates"]
        if not c_cands or not r_cands:
            raise ValueError(f"item {iid!r} missing candidates")
        c0 = c_cands[0]
        r0 = r_cands[0]
        if int(c0.get("seed", 0)) != int(r0.get("seed", 0)):
            raise ValueError(
                f"item {iid!r} seed mismatch on c0: {cand_label} seed={c0.get('seed')} vs {ref_label} seed={r0.get('seed')}"
            )
        c_ok = int(c0.get("extracted_letter") == gold_ans)
        r_ok = int(r0.get("extracted_letter") == gold_ans)
        if c0.get("confidence_valid") and c0.get("p_opt_chosen") is not None:
            cand_probs.append(float(c0["p_opt_chosen"]))
            cand_labels.append(c_ok)
        else:
            cand_missing_conf += 1
        if c0.get("truncated"):
            cand_trunc += 1
        c_toks = int(c0.get("completion_tokens") or 0)
        r_toks = int(r0.get("completion_tokens") or 0)
        cand_toks_total += c_toks
        ref_toks_total += r_toks
        per_item.append(
            {
                "id": iid,
                "category": cat,
                "cand_ok": c_ok,
                "ref_ok": r_ok,
                "cand_toks": c_toks,
                "ref_toks": r_toks,
            }
        )

    def _paired_summary(rows: Sequence[Mapping[str, Any]], *, salt: int = 0) -> dict[str, Any]:
        m = len(rows)
        if m == 0:
            return {"n": 0}
        cand_n = sum(int(r["cand_ok"]) for r in rows)
        ref_n = sum(int(r["ref_ok"]) for r in rows)
        b_cand_wins = sum(1 for r in rows if r["cand_ok"] == 1 and r["ref_ok"] == 0)
        c_ref_wins = sum(1 for r in rows if r["cand_ok"] == 0 and r["ref_ok"] == 1)
        both_ok = sum(1 for r in rows if r["cand_ok"] == 1 and r["ref_ok"] == 1)
        both_wrong = sum(1 for r in rows if r["cand_ok"] == 0 and r["ref_ok"] == 0)
        diffs = [float(r["cand_ok"] - r["ref_ok"]) for r in rows]
        obs_pp = 100.0 * sum(diffs) / m
        rng = random.Random(rng_seed + salt)
        draws: list[float] = []
        ge0 = le0 = 0
        for _ in range(n_bootstrap):
            s = 0.0
            for _j in range(m):
                s += diffs[rng.randrange(m)]
            val = 100.0 * s / m
            draws.append(val)
            if val >= 0.0:
                ge0 += 1
            if val <= 0.0:
                le0 += 1
        draws.sort()
        ci_lo = draws[int(0.025 * (n_bootstrap - 1))]
        ci_hi = draws[int(0.975 * (n_bootstrap - 1))]
        p_emp = min(1.0, 2.0 * (min(ge0, le0) + 1) / (n_bootstrap + 1))
        return {
            "n": m,
            f"{cand_label}_k1_correct": cand_n,
            f"{cand_label}_k1_accuracy": round(cand_n / m, 5),
            f"{ref_label}_k1_correct": ref_n,
            f"{ref_label}_k1_accuracy": round(ref_n / m, 5),
            "delta_cand_minus_ref_pp": round(obs_pp, 2),
            "bootstrap_ci95_pp": [round(ci_lo, 2), round(ci_hi, 2)],
            "bootstrap_p_two_sided_plus_one": round(p_emp, 5),
            "mcnemar_exact_two_sided_p": _exact_mcnemar_two_sided(b_cand_wins, c_ref_wins),
            "contingency": {
                "both_correct": both_ok,
                "cand_only_correct": b_cand_wins,
                "ref_only_correct": c_ref_wins,
                "both_wrong": both_wrong,
                "net_cand_minus_ref_items": b_cand_wins - c_ref_wins,
            },
            "mean_tokens": {
                cand_label: round(sum(int(r["cand_toks"]) for r in rows) / m, 1),
                ref_label: round(sum(int(r["ref_toks"]) for r in rows) / m, 1),
            },
        }

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in per_item:
        by_cat[r["category"]].append(r)

    present_cats = [c for c in sorted(by_cat) if c in NATURAL_MMLU_PRO_TEST_COUNTS]
    nat_tot = sum(NATURAL_MMLU_PRO_TEST_COUNTS[c] for c in present_cats)
    natural_reweighted: dict[str, Any] = {
        "present_disciplines": len(present_cats),
        "natural_test_total_weight": nat_tot,
    }
    if nat_tot > 0:
        w_cand = sum(
            (NATURAL_MMLU_PRO_TEST_COUNTS[c] / nat_tot) * (sum(r["cand_ok"] for r in by_cat[c]) / len(by_cat[c]))
            for c in present_cats
        )
        w_ref = sum(
            (NATURAL_MMLU_PRO_TEST_COUNTS[c] / nat_tot) * (sum(r["ref_ok"] for r in by_cat[c]) / len(by_cat[c]))
            for c in present_cats
        )
        # Stratified paired bootstrap over natural-distribution weights
        nat_rng = random.Random(rng_seed + 9991)
        nat_draws: list[float] = []
        for _ in range(n_bootstrap):
            d_sum = 0.0
            for c in present_cats:
                rows_c = by_cat[c]
                mc = len(rows_c)
                wc = NATURAL_MMLU_PRO_TEST_COUNTS[c] / nat_tot
                sc = 0
                for _k in range(mc):
                    j = nat_rng.randrange(mc)
                    sc += rows_c[j]["cand_ok"] - rows_c[j]["ref_ok"]
                d_sum += wc * (sc / mc)
            nat_draws.append(100.0 * d_sum)
        nat_draws.sort()
        natural_reweighted.update(
            {
                f"{cand_label}_k1_accuracy": round(w_cand, 5),
                f"{ref_label}_k1_accuracy": round(w_ref, 5),
                "delta_cand_minus_ref_pp": round(100.0 * (w_cand - w_ref), 2),
                "stratified_bootstrap_ci95_pp": [
                    round(nat_draws[int(0.025 * (n_bootstrap - 1))], 2),
                    round(nat_draws[int(0.975 * (n_bootstrap - 1))], 2),
                ],
            }
        )

    groups = {
        "balanced_14_overall": _paired_summary(per_item, salt=1),
        "natural_distribution_reweighted_overall": natural_reweighted,
        "non_math_13": _paired_summary([r for r in per_item if r["category"] not in MATH_1], salt=2),
        "quant_stem_5": _paired_summary([r for r in per_item if r["category"] in QUANT_STEM_5], salt=3),
        "factual_non_stem_6": _paired_summary([r for r in per_item if r["category"] in FACTUAL_NON_STEM_6], salt=4),
        "remaining_2": _paired_summary([r for r in per_item if r["category"] in REMAINING_2], salt=5),
        "math_1": _paired_summary([r for r in per_item if r["category"] in MATH_1], salt=6),
    }

    return {
        "schema": "edgethink.gi2_mmlu_pro_paired_k1.v1",
        "cand_label": cand_label,
        "ref_label": ref_label,
        "compared_attempt_idx": 0,
        "compared_seed": int(cand_by_id[ids[0]]["candidates"][0].get("seed", 0)),
        "n_items": len(ids),
        "n_bootstrap": n_bootstrap,
        "flagship_auto_switch": False,
        "frozen_flagship": "h3_qat_4",
        "cand_k1_operational": {
            "missing_confidence_count": cand_missing_conf,
            "missing_confidence_rate": round(cand_missing_conf / len(ids), 4),
            "truncation_count": cand_trunc,
            "truncation_rate": round(cand_trunc / len(ids), 4),
            "total_completion_tokens": cand_toks_total,
            "mean_completion_tokens": round(cand_toks_total / len(ids), 1),
            "k1_calibration": compute_ece_and_brier(cand_probs, cand_labels),
        },
        "ref_k1_total_completion_tokens": ref_toks_total,
        "primary_groups": groups,
        "exploratory_by_discipline": {
            cat: _paired_summary(rows_c, salt=100 + idx) for idx, (cat, rows_c) in enumerate(sorted(by_cat.items()))
        },
    }


def _parse_gi2_seeds(raw: Optional[str]) -> tuple[int, ...]:
    if not raw:
        return GI2_SEEDS
    parsed = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    if not parsed or len(set(parsed)) != len(parsed):
        raise ValueError("--seeds must be distinct comma-separated integers, e.g. '0' or '0,1009,2018'")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GI-2 MMLU-Pro live-logprob runner & scorer (default --dry-run).")
    sub = p.add_subparsers(dest="cmd", required=True)
    prun = sub.add_parser("run", help="Dry-run or run GI-2 live-logprob collection (default K=3; pass --seeds 0 for K=1).")
    prun.add_argument("--model", choices=GI2_MODELS, required=True)
    prun.add_argument("--blind-items", type=Path, required=True)
    prun.add_argument("--seeds", default=None, help="Comma-separated seeds (default: 0,1009,2018; use '0' for K=1).")
    prun.add_argument("--logprobs", type=int, default=DEFAULT_LOGPROBS)
    prun.add_argument("--concurrency", type=int, default=32)
    prun.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    prun.add_argument("--port", type=int, default=8000)
    prun.add_argument("--bucket-mount", type=Path, default=Path("/outputs"), help="Mounted HF bucket root for ephemeral repack models.")
    prun.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "edgethink_gi2")
    prun.add_argument("--publish-dir", type=Path, default=None)
    prun.add_argument("--dry-run", action="store_true", default=True)
    prun.add_argument("--execute", action="store_true", help="Actually launch local vLLM server inside authorized GPU job.")

    pscore = sub.add_parser("score", help="Score completed GI-2 K=3 pool offline in owner environment.")
    pscore.add_argument("--gold-items", type=Path, required=True)
    pscore.add_argument("--pool-jsonl", type=Path, required=True)
    pscore.add_argument("--out-json", type=Path, required=True)

    ppaired = sub.add_parser(
        "score-paired",
        help="Owner-only: item-by-item paired K=1 McNemar + bootstrap 95% CI contrast (e.g. Trained W4-8 vs H3-QAT-4).",
    )
    ppaired.add_argument("--gold-items", type=Path, required=True)
    ppaired.add_argument("--cand-pool", type=Path, required=True)
    ppaired.add_argument("--cand-label", default="trained_w4_8")
    ppaired.add_argument("--ref-pool", type=Path, required=True)
    ppaired.add_argument("--ref-label", default="h3_qat_4")
    ppaired.add_argument("--n-bootstrap", type=int, default=10_000)
    ppaired.add_argument("--out-json", type=Path, required=True)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "score":
        gold = [json.loads(ln) for ln in args.gold_items.read_text(encoding="utf-8").splitlines() if ln.strip()]
        recs = [json.loads(ln) for ln in args.pool_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rep = score_gi2_pool(gold_items=gold, pool_records=recs)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep["primary_groups"], indent=2), flush=True)
        return 0
    if args.cmd == "score-paired":
        gold = [json.loads(ln) for ln in args.gold_items.read_text(encoding="utf-8").splitlines() if ln.strip()]
        cand_recs = [json.loads(ln) for ln in args.cand_pool.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ref_recs = [json.loads(ln) for ln in args.ref_pool.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rep = score_gi2_paired_k1(
            gold_items=gold,
            cand_records=cand_recs,
            ref_records=ref_recs,
            cand_label=str(args.cand_label),
            ref_label=str(args.ref_label),
            n_bootstrap=int(args.n_bootstrap),
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep["primary_groups"], indent=2), flush=True)
        return 0

    seeds = _parse_gi2_seeds(args.seeds)
    blind = [json.loads(ln) for ln in args.blind_items.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for it in blind:
        assert_gi2_item_blind(it)

    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "dry_run_validated",
                    "model": args.model,
                    "n_items": len(blind),
                    "seeds": list(seeds),
                    "k_samples": len(seeds),
                    "logprobs": args.logprobs,
                    "blindness_verified": True,
                    "zero_gpu_launched": True,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    out_dir = repro.validate_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ephemeral_staging = Path(tempfile.gettempdir()) / f"edgethink_ephemeral_gi2_{args.model}_{os.getpid()}"
    vllm_log = out_dir / f"vllm_gi2_{args.model}.log"
    proc = None
    try:
        if args.model == "trained_w4_8":
            snap, digest_info = stage_trained_w4_8_packed_checkpoint(
                bucket_mount=args.bucket_mount,
                work_dir=ephemeral_staging,
            )
        else:
            arm = sealed.SEALED_MODEL_ARMS[args.model]
            snap = Path(snapshot_download(repo_id=arm.repo_id, revision=arm.revision))
            digest_info = sealed.verify_checkpoint_digest(snap, arm)
        t_srv = time.monotonic()
        proc = repro.start_local_vllm_server(
            str(snap),
            revision=None,
            port=args.port,
            served_model_name=args.model,
            max_model_len=16384,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=0.85,
            log_path=vllm_log,
            startup_timeout=600.0,
            reasoning_parser=None,
        )
        startup_s = round(time.monotonic() - t_srv, 2)
        tok = AutoTokenizer.from_pretrained(str(snap))
        backend = LiveLogprobVLLMBackend(base_url=f"http://127.0.0.1:{args.port}", served_model_name=args.model)
        out_jsonl = out_dir / f"gi2_k{len(seeds)}_{args.model}.jsonl"
        recs, dt = run_gi2_full_k3_pool(
            blind_items=blind,
            backend=backend,
            tokenizer=tok,
            max_tokens=args.max_tokens,
            seeds=seeds,
            logprobs=args.logprobs,
            concurrency=args.concurrency,
            out_jsonl=out_jsonl,
        )
        vllm_mem = cme.parse_vllm_memory_log(vllm_log.read_text(encoding="utf-8", errors="replace")) if vllm_log.is_file() else None
        kernel_check = sealed.inspect_vllm_log_kernels(vllm_log)
        meta = {
            "model": args.model,
            "n_items": len(recs),
            "seeds": list(seeds),
            "k_samples": len(seeds),
            "startup_seconds": startup_s,
            "wall_seconds": dt,
            "completions_file": out_jsonl.name,
            "completions_bytes": out_jsonl.stat().st_size,
            "completions_sha256": sealed.sha256_file(out_jsonl),
            "blind_items_sha256": sealed.sha256_file(args.blind_items),
            "digest_verification": digest_info,
            "vllm_kernel_check": kernel_check,
            "vllm_memory_telemetry": vllm_mem,
            "blind_inference_only": True,
            "zero_weights_uploaded": True,
        }
        (out_dir / f"gi2_meta_{args.model}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        if args.publish_dir is not None:
            args.publish_dir.mkdir(parents=True, exist_ok=True)
            for src in out_dir.rglob("*"):
                if src.is_file() and src.suffix != ".safetensors":
                    dst = args.publish_dir / src.relative_to(out_dir)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
        print(json.dumps(meta, indent=2), flush=True)
    finally:
        repro.stop_local_vllm_server(proc)
        shutil.rmtree(ephemeral_staging, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
