"""S4 Advanced Mathematics Holdout K=5 Live-Logprob Runner & Frozen Offline Scorer.

Standalone module dedicated to S4 (zero edits to frozen Final-300 code).
Key guarantees:
- Strictly blind inference: refuses any item containing gold/answer/solution fields.
- Native `/v1/completions` with `logprobs=20` at `max_tokens=8192`, `temp=1.0, top_p=0.95, top_k=64`, `K=5`.
- Persists compact boxed-span & answer-span confidence summaries only (~10-14 MB/model; never raw 8k top-20 arrays).
- Separates exact `actual_batch_wall_seconds` from `summed_request_service_seconds_not_gpu_alloc`.
- Frozen offline owner scorer distinguishes strict boxed accuracy from relaxed unboxed accuracy (formatting vs
  genuine mathematical reasoning), evaluates standalone, frozen Core, K=3/K=5 consensus, shortest-valid,
  confidence-weighted, adaptive confidence routing, 500-seed K/token-matched random controls, and fixed-population
  oracle headroom (`pass@1`, `pass@3`, `pass@5`) with paired bootstrap 95% CIs and Holm-Bonferroni adjustment.
- Default CLI mode is `--dry-run` ($0.00 spent; zero GPU launched).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import constrained_memory_eval as cme  # noqa: E402
import gi2_mmlu_pro_runner as gi2  # noqa: E402
import reproduce_eval as repro  # noqa: E402
import sealed_eval_runner as sealed  # noqa: E402
import unboxed_answer_audit as unboxed_audit  # noqa: E402
from evaluation.parsing import (  # noqa: E402
    THOUGHT_END,
    answers_match,
    extract_boxed_answer,
    parse_gemma4_thinking,
    require_locked_math_grader,
)

S4_MODELS = ("h3_qat_4", "google_w4_qat", "stock_bf16")
S4_SEEDS = (0, 1009, 2018, 3027, 4036)
S4_MAX_TOKENS = 8192
S4_LOGPROBS = 20
S4_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
FROZEN_CORE_LONG_THRESHOLD = 3532  # Exact frozen B1-R v2 length escalation threshold
DEFAULT_CONF_LP_THRESHOLD = -0.25  # Prespecified boxed-span mean logprob escalation threshold (~p < 0.78)
RTX_USD_PER_HR = 2.75

FORBIDDEN_BLIND_KEYS = frozenset(
    {"answer", "gold", "gold_answer", "solution", "reference_solution", "target"}
)


def assert_s4_item_blind(item: Mapping[str, Any]) -> None:
    leaked = sorted(set(item.keys()) & FORBIDDEN_BLIND_KEYS)
    if leaked:
        raise ValueError(f"S4 blindness violation on item {item.get('id')!r}: forbidden keys {leaked}")
    if not item.get("id") or not item.get("prompt"):
        raise ValueError(f"S4 item missing required id/prompt: {item.get('id')!r}")


def _find_last_boxed_char_span(text: str, start_char: int) -> Optional[tuple[int, int]]:
    """Find character span (inner_start, inner_end) of the last ``\\boxed{...}`` at/after start_char."""
    idx = text.rfind("\\boxed{", start_char)
    if idx < 0:
        return None
    brace_start = idx + len("\\boxed{")
    depth = 1
    i = brace_start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return (brace_start, i)
        i += 1
    return None


def extract_math_confidence_summary(
    reply: gi2.LogprobCompletionReply,
    *,
    prompt_len: int,
) -> dict[str, Any]:
    """Extract compact boxed-span & answer-span logprob summary from one math completion (fail-loud)."""
    parsed = parse_gemma4_thinking(reply.text)
    boxed = extract_boxed_answer(parsed.answer_text) if (parsed.compliant and parsed.answer_text) else None
    valid_format = bool(parsed.compliant and boxed is not None and str(boxed).strip() != "")

    all_lps = [float(x) for x in reply.token_logprobs if isinstance(x, (int, float)) and math.isfinite(float(x))]
    seq_mean_lp = round(sum(all_lps) / len(all_lps), 5) if all_lps else None

    spans, text_offset_mode = gi2._token_spans_in_completion(reply.text, reply.tokens, reply.text_offset, prompt_len)
    thought_end_idx = reply.text.find(THOUGHT_END)
    answer_start_char = (thought_end_idx + len(THOUGHT_END)) if thought_end_idx >= 0 else None

    answer_span_mean_lp: Optional[float] = None
    boxed_span_mean_lp: Optional[float] = None
    boxed_span_min_lp: Optional[float] = None
    boxed_token_count = 0
    missing_reason: Optional[str] = None

    if not parsed.compliant:
        missing_reason = "mode_non_compliant"
    elif not valid_format:
        missing_reason = "no_valid_boxed_answer"
    elif not spans or len(spans) != len(reply.token_logprobs) or answer_start_char is None:
        missing_reason = "token_logprobs_unavailable"
    else:
        ans_lps = [
            float(lp)
            for (s, _e), lp in zip(spans, reply.token_logprobs)
            if s >= answer_start_char and isinstance(lp, (int, float)) and math.isfinite(float(lp))
        ]
        if ans_lps:
            answer_span_mean_lp = round(sum(ans_lps) / len(ans_lps), 5)
        bspan = _find_last_boxed_char_span(reply.text, answer_start_char)
        if bspan is None:
            missing_reason = "boxed_span_not_aligned"
        else:
            bs, be = bspan
            b_lps = [
                float(lp)
                for (s, e), lp in zip(spans, reply.token_logprobs)
                if e > bs and s < be and isinstance(lp, (int, float)) and math.isfinite(float(lp))
            ]
            if not b_lps:
                missing_reason = "boxed_tokens_empty"
            else:
                boxed_token_count = len(b_lps)
                boxed_span_mean_lp = round(sum(b_lps) / len(b_lps), 5)
                boxed_span_min_lp = round(min(b_lps), 5)

    confidence_valid = boxed_span_mean_lp is not None
    return {
        "mode_compliant": bool(parsed.compliant),
        "valid_format": valid_format,
        "extracted_boxed": boxed,
        "confidence_valid": confidence_valid,
        "missing_confidence_reason": missing_reason,
        "boxed_span_mean_lp": boxed_span_mean_lp,
        "boxed_span_min_lp": boxed_span_min_lp,
        "boxed_token_count": boxed_token_count,
        "answer_span_mean_lp": answer_span_mean_lp,
        "seq_mean_lp": seq_mean_lp,
        "text_offset_mode": text_offset_mode,
    }


def run_s4_full_k5_pool(
    *,
    blind_items: Sequence[Mapping[str, Any]],
    backend: gi2.LogprobBackend,
    tokenizer: Optional[Any] = None,
    max_tokens: int = S4_MAX_TOKENS,
    seeds: Sequence[int] = S4_SEEDS,
    logprobs: int = S4_LOGPROBS,
    concurrency: int = 32,
    out_jsonl: Optional[Path] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect full K=5 blind pool with compact boxed/answer logprob summaries and clean timing separation."""
    for it in blind_items:
        assert_s4_item_blind(it)

    def _format_prompt(item: Mapping[str, Any]) -> str:
        msgs = item.get("messages") or [{"role": "user", "content": str(item["prompt"])}]
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            return str(
                tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
            )
        return str(item["prompt"])

    def _run_one(item: Mapping[str, Any]) -> dict[str, Any]:
        prompt_str = _format_prompt(item)
        cands: list[dict[str, Any]] = []
        for idx, sd in enumerate(seeds):
            rep = backend.complete(prompt_str, max_tokens=max_tokens, seed=int(sd), logprobs=logprobs)
            conf = extract_math_confidence_summary(rep, prompt_len=len(prompt_str))
            cands.append(
                {
                    "attempt_idx": idx,
                    "seed": int(sd),
                    "text": rep.text,
                    "prompt_tokens": rep.prompt_tokens,
                    "completion_tokens": rep.completion_tokens,
                    "finish_reason": rep.finish_reason,
                    "truncated": rep.finish_reason == "length",
                    "request_wall_seconds": rep.wall_seconds,
                    **conf,
                }
            )
        return {
            "id": str(item["id"]),
            "source_subset": str(item.get("source_subset") or "unknown"),
            "subdomain": str(item.get("subdomain") or "unknown"),
            "difficulty": item.get("difficulty"),
            "difficulty_tier": str(item.get("difficulty_tier") or "unknown"),
            "answer_type": str(item.get("answer_type") or "exact_sympy"),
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
    actual_batch_wall = round(time.monotonic() - t0, 3)

    summed_req_s = round(
        sum(float(c["request_wall_seconds"]) for r in records for c in r["candidates"]), 3
    )
    tot_gen_toks = sum(int(c["completion_tokens"]) for r in records for c in r["candidates"])
    tot_pre_toks = sum(int(c["prompt_tokens"]) for r in records for c in r["candidates"])
    timing = {
        "actual_batch_wall_seconds": actual_batch_wall,
        "summed_request_service_seconds_not_gpu_alloc": summed_req_s,
        "effective_concurrency_ratio": round(summed_req_s / max(actual_batch_wall, 1e-6), 2),
        "total_generated_tokens_k5_pool": tot_gen_toks,
        "total_prefill_tokens_k5_pool": tot_pre_toks,
        "effective_gen_tok_per_s": round(tot_gen_toks / max(actual_batch_wall, 1e-6), 1),
        "measured_batch_gpu_usd": round(actual_batch_wall * RTX_USD_PER_HR / 3600.0, 5),
        "accounting_invariant": (
            "measured_batch_gpu_usd uses actual_batch_wall_seconds; "
            "summed_request_service_seconds_not_gpu_alloc is reported separately and NEVER multiplied by GPU hourly rate."
        ),
    }

    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return records, timing


def _grade_candidate(cand: Mapping[str, Any], gold_item: Mapping[str, Any]) -> tuple[bool, bool, bool]:
    """Return (strict_exact_ok, strict_with_tqa_float_tol_ok, relaxed_ok)."""
    gold = str(gold_item["gold_answer"]).strip()
    atype = str(gold_item.get("answer_type") or "exact_sympy")
    text = str(cand.get("text") or "")
    boxed = cand.get("extracted_boxed")
    valid = bool(cand.get("valid_format") and boxed is not None)

    strict_exact = bool(valid and answers_match(str(boxed), gold))
    strict_tol = strict_exact
    if (not strict_tol) and valid and atype == "theoremqa_float":
        try:
            g_val = float(gold)
            b_clean = re.sub(r"[^\d.eE+-]", "", str(boxed).replace(",", ""))
            b_val = float(b_clean)
            if math.isfinite(b_val) and (abs(b_val - g_val) <= max(1e-2, 1e-2 * abs(g_val))):
                strict_tol = True
        except Exception:
            pass

    relaxed_ok = strict_tol or (unboxed_audit.relaxed_match(text, gold) is not None)
    return strict_exact, strict_tol, relaxed_ok


def _canonical_ans_key(cand: Mapping[str, Any]) -> Optional[str]:
    if not cand.get("valid_format") or not cand.get("extracted_boxed"):
        return None
    return re.sub(r"\s+", "", str(cand["extracted_boxed"]).strip())


def _select_majority_shortest(cands: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    valid = [(i, c, _canonical_ans_key(c)) for i, c in enumerate(cands) if _canonical_ans_key(c) is not None]
    if not valid:
        return cands[0]
    # Cluster syntactically/mathematically equivalent boxed answers deterministically
    clusters: list[list[tuple[int, Mapping[str, Any]]]] = []
    reps: list[str] = []
    for idx, c, key in valid:
        placed = False
        for ci, rep in enumerate(reps):
            if key == rep or answers_match(str(c["extracted_boxed"]), rep):
                clusters[ci].append((idx, c))
                placed = True
                break
        if not placed:
            reps.append(str(c["extracted_boxed"]))
            clusters.append([(idx, c)])
    best_cluster = max(
        clusters,
        key=lambda cl: (
            len(cl),
            -min(int(c.get("completion_tokens") or 10**9) for _i, c in cl),
            -min(i for i, _c in cl),
        ),
    )
    return min(best_cluster, key=lambda pair: (int(pair[1].get("completion_tokens") or 10**9), pair[0]))[1]


def _select_shortest_valid(cands: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    valid = [(i, c) for i, c in enumerate(cands) if _canonical_ans_key(c) is not None]
    if not valid:
        return cands[0]
    return min(valid, key=lambda pair: (int(pair[1].get("completion_tokens") or 10**9), pair[0]))[1]


def _select_confidence_weighted(cands: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    valid = [(i, c) for i, c in enumerate(cands) if _canonical_ans_key(c) is not None]
    if not valid:
        return cands[0]
    clusters: list[list[tuple[int, Mapping[str, Any]]]] = []
    reps: list[str] = []
    for idx, c in valid:
        placed = False
        for ci, rep in enumerate(reps):
            if answers_match(str(c["extracted_boxed"]), rep):
                clusters[ci].append((idx, c))
                placed = True
                break
        if not placed:
            reps.append(str(c["extracted_boxed"]))
            clusters.append([(idx, c)])

    def _cand_weight(c: Mapping[str, Any]) -> float:
        if c.get("confidence_valid") and c.get("boxed_span_mean_lp") is not None:
            return math.exp(max(-20.0, min(0.0, float(c["boxed_span_mean_lp"]))))
        return 0.0  # Fail-loud missing confidence gets zero weight

    best_cluster = max(
        clusters,
        key=lambda cl: (
            sum(_cand_weight(c) for _i, c in cl),
            len(cl),
            -min(i for i, _c in cl),
        ),
    )
    return max(best_cluster, key=lambda pair: (_cand_weight(pair[1]), -pair[0]))[1]


def _frozen_core_k_and_pick(cands: Sequence[Mapping[str, Any]]) -> tuple[int, Mapping[str, Any], int]:
    """Exact frozen B1-R v2 Balanced Core routing over nested K=5 math pool."""
    c0 = cands[0]
    esc_c1 = (
        bool(c0.get("truncated"))
        or (not bool(c0.get("valid_format")))
        or int(c0.get("completion_tokens") or 0) >= FROZEN_CORE_LONG_THRESHOLD
    )
    if not esc_c1 or len(cands) < 2:
        return 1, c0, int(c0.get("completion_tokens") or 0)
    c1 = cands[1]
    k0, k1 = _canonical_ans_key(c0), _canonical_ans_key(c1)
    agree = (k0 is not None and k1 is not None) and (k0 == k1 or answers_match(str(c0["extracted_boxed"]), str(c1["extracted_boxed"])))
    if agree or len(cands) < 3:
        used = cands[:2]
        return 2, _select_majority_shortest(used), sum(int(c.get("completion_tokens") or 0) for c in used)
    used = cands[:3]
    return 3, _select_majority_shortest(used), sum(int(c.get("completion_tokens") or 0) for c in used)


def _adaptive_conf_k_and_pick(
    cands: Sequence[Mapping[str, Any]],
    *,
    lp_threshold: float = DEFAULT_CONF_LP_THRESHOLD,
) -> tuple[int, Mapping[str, Any], int]:
    """Prespecified confidence-based adaptive routing over K=5 math pool (zero gold peeking)."""
    c0 = cands[0]
    low_conf = (
        (not bool(c0.get("valid_format")))
        or bool(c0.get("truncated"))
        or (not bool(c0.get("confidence_valid")))
        or float(c0["boxed_span_mean_lp"]) < lp_threshold
    )
    if not low_conf or len(cands) < 2:
        return 1, c0, int(c0.get("completion_tokens") or 0)
    c1 = cands[1]
    k0, k1 = _canonical_ans_key(c0), _canonical_ans_key(c1)
    if k0 is not None and k1 is not None and answers_match(str(c0["extracted_boxed"]), str(c1["extracted_boxed"])):
        used = cands[:2]
        return 2, _select_confidence_weighted(used), sum(int(c.get("completion_tokens") or 0) for c in used)
    used = cands[: min(5, len(cands))]
    return len(used), _select_confidence_weighted(used), sum(int(c.get("completion_tokens") or 0) for c in used)


def score_s4_pool(
    *,
    gold_items: Sequence[Mapping[str, Any]],
    pool_records: Sequence[Mapping[str, Any]],
    n_random_seeds: int = 500,
    n_bootstrap: int = 5000,
    rng_seed: int = 20261212,
) -> dict[str, Any]:
    """Frozen owner-side S4 offline scorer separating strict math reasoning from formatting & reporting all controls."""
    require_locked_math_grader()
    gold_by_id = {str(g["id"]): g for g in gold_items}
    rec_by_id = {str(r["id"]): r for r in pool_records}
    ids = [str(g["id"]) for g in gold_items]
    if set(ids) != set(rec_by_id):
        raise ValueError("gold_items and pool_records ID sets do not match")

    rows: list[dict[str, Any]] = []
    for iid in ids:
        g = gold_by_id[iid]
        cands = rec_by_id[iid]["candidates"]
        c0 = cands[0]
        core_k, core_pick, core_toks = _frozen_core_k_and_pick(cands)
        conf_k, conf_pick, conf_toks = _adaptive_conf_k_and_pick(cands)
        k2_pick = _select_majority_shortest(cands[:2])
        k3_pick = _select_majority_shortest(cands[:3])
        k5_maj_pick = _select_majority_shortest(cands[:5])
        k5_short_pick = _select_shortest_valid(cands[:5])
        k5_conf_pick = _select_confidence_weighted(cands[:5])

        c_grades = [_grade_candidate(c, g) for c in cands[:5]]
        p1_s, p1_t, p1_r = c_grades[0]
        p3_s = any(x[1] for x in c_grades[:3])
        p5_s = any(x[1] for x in c_grades[:5])
        p5_r = any(x[2] for x in c_grades[:5])

        def _g(pick: Mapping[str, Any]) -> tuple[int, int, int]:
            se, st, rx = _grade_candidate(pick, g)
            return int(se), int(st), int(rx)

        k1_se, k1_st, k1_rx = int(p1_s), int(p1_t), int(p1_r)
        core_se, core_st, core_rx = _g(core_pick)
        conf_se, conf_st, conf_rx = _g(conf_pick)
        k2_se, k2_st, k2_rx = _g(k2_pick)
        k3_se, k3_st, k3_rx = _g(k3_pick)
        k5m_se, k5m_st, k5m_rx = _g(k5_maj_pick)
        k5s_se, k5s_st, k5s_rx = _g(k5_short_pick)
        k5c_se, k5c_st, k5c_rx = _g(k5_conf_pick)

        rows.append(
            {
                "id": iid,
                "source_subset": str(g["source_subset"]),
                "difficulty_tier": str(g["difficulty_tier"]),
                "c0_valid_format": int(bool(c0.get("valid_format"))),
                "c0_truncated": int(bool(c0.get("truncated"))),
                "c0_confidence_valid": int(bool(c0.get("confidence_valid"))),
                "k1_exact": k1_se,
                "k1_strict": k1_st,
                "k1_relaxed": k1_rx,
                "k1_format_loss": int(k1_rx == 1 and k1_st == 0),
                "core_strict": core_st,
                "core_relaxed": core_rx,
                "core_k": core_k,
                "core_toks": core_toks,
                "conf_strict": conf_st,
                "conf_relaxed": conf_rx,
                "conf_k": conf_k,
                "conf_toks": conf_toks,
                "k2_strict": k2_st,
                "k3_strict": k3_st,
                "k3_relaxed": k3_rx,
                "k5_maj_strict": k5m_st,
                "k5_maj_relaxed": k5m_rx,
                "k5_short_strict": k5s_st,
                "k5_conf_strict": k5c_st,
                "k5_conf_relaxed": k5c_rx,
                "oracle_p3_strict": int(p3_s),
                "oracle_p5_strict": int(p5_s),
                "oracle_p5_relaxed": int(p5_r),
                "k1_toks": int(c0.get("completion_tokens") or 0),
                "k3_toks": sum(int(c.get("completion_tokens") or 0) for c in cands[:3]),
                "k5_toks": sum(int(c.get("completion_tokens") or 0) for c in cands[:5]),
            }
        )

    def _rr(sub: Sequence[Mapping[str, Any]], key: str, base_key: str = "k1_strict") -> dict[str, int]:
        resc = sum(1 for r in sub if r[key] == 1 and r[base_key] == 0)
        regr = sum(1 for r in sub if r[key] == 0 and r[base_key] == 1)
        return {"rescued": resc, "regressed": regr, "net": resc - regr}

    def _paired_boot(sub: Sequence[Mapping[str, Any]], k_a: str, k_b: str, seed_off: int) -> dict[str, Any]:
        m = len(sub)
        if m == 0:
            return {"delta_pp": 0.0, "ci95_pp": [0.0, 0.0], "p_emp": 1.0}
        obs = (sum(r[k_a] - r[k_b] for r in sub)) / m
        brng = random.Random(rng_seed + seed_off)
        diffs: list[float] = []
        ge0 = 0
        le0 = 0
        for _ in range(n_bootstrap):
            s = 0
            for _j in range(m):
                it = sub[brng.randrange(m)]
                s += it[k_a] - it[k_b]
            d = s / m
            diffs.append(d)
            if d >= 0.0:
                ge0 += 1
            if d <= 0.0:
                le0 += 1
        diffs.sort()
        lo = diffs[int(0.025 * len(diffs))]
        hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
        p_emp = min(1.0, 2.0 * (min(ge0, le0) + 1) / (n_bootstrap + 1))
        return {
            "delta_pp": round(100.0 * obs, 2),
            "ci95_pp": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
            "p_emp": round(p_emp, 4),
        }

    def _summarize(sub: Sequence[Mapping[str, Any]], tag: int) -> dict[str, Any]:
        m = len(sub)
        if m == 0:
            return {"n": 0}
        k1s = sum(r["k1_strict"] for r in sub) / m
        k1r = sum(r["k1_relaxed"] for r in sub) / m
        cors = sum(r["core_strict"] for r in sub) / m
        confs = sum(r["conf_strict"] for r in sub) / m
        k3s = sum(r["k3_strict"] for r in sub) / m
        k5m = sum(r["k5_maj_strict"] for r in sub) / m
        k5mr = sum(r["k5_maj_relaxed"] for r in sub) / m
        k5sh = sum(r["k5_short_strict"] for r in sub) / m
        k5cf = sum(r["k5_conf_strict"] for r in sub) / m
        op3 = sum(r["oracle_p3_strict"] for r in sub) / m
        op5 = sum(r["oracle_p5_strict"] for r in sub) / m
        op5r = sum(r["oracle_p5_relaxed"] for r in sub) / m
        inc_hr = op5 - k1s
        return {
            "n": m,
            "standalone_k1_strict": round(k1s, 4),
            "standalone_k1_exact_no_tqa_tol": round(sum(r["k1_exact"] for r in sub) / m, 4),
            "standalone_k1_relaxed": round(k1r, 4),
            "standalone_format_gap_pp": round(100.0 * (k1r - k1s), 2),
            "c0_valid_format_rate": round(sum(r["c0_valid_format"] for r in sub) / m, 4),
            "c0_truncated_rate": round(sum(r["c0_truncated"] for r in sub) / m, 4),
            "c0_confidence_valid_rate": round(sum(r["c0_confidence_valid"] for r in sub) / m, 4),
            "frozen_balanced_core_strict": round(cors, 4),
            "adaptive_confidence_strict": round(confs, 4),
            "uniform_k3_majority_strict": round(k3s, 4),
            "uniform_k5_majority_strict": round(k5m, 4),
            "uniform_k5_majority_relaxed": round(k5mr, 4),
            "uniform_k5_shortest_valid_strict": round(k5sh, 4),
            "uniform_k5_confidence_strict": round(k5cf, 4),
            "oracle_pass_at_3_strict": round(op3, 4),
            "oracle_pass_at_5_strict": round(op5, 4),
            "oracle_pass_at_5_relaxed": round(op5r, 4),
            "total_oracle_headroom_strict_pp": round(100.0 * inc_hr, 2),
            "genuine_reasoning_gain_k5_relaxed_minus_k1_relaxed_pp": round(100.0 * (k5mr - k1r), 2),
            "pct_incremental_headroom_recovered": {
                "frozen_balanced_core": round(100.0 * (cors - k1s) / inc_hr, 2) if inc_hr > 1e-9 else 0.0,
                "adaptive_confidence": round(100.0 * (confs - k1s) / inc_hr, 2) if inc_hr > 1e-9 else 0.0,
                "uniform_k5_majority": round(100.0 * (k5m - k1s) / inc_hr, 2) if inc_hr > 1e-9 else 0.0,
                "uniform_k5_confidence": round(100.0 * (k5cf - k1s) / inc_hr, 2) if inc_hr > 1e-9 else 0.0,
            },
            "rescues_and_regressions_vs_k1_strict": {
                "frozen_balanced_core": _rr(sub, "core_strict"),
                "adaptive_confidence": _rr(sub, "conf_strict"),
                "uniform_k3_majority": _rr(sub, "k3_strict"),
                "uniform_k5_majority": _rr(sub, "k5_maj_strict"),
                "uniform_k5_confidence": _rr(sub, "k5_conf_strict"),
            },
            "mean_k": {
                "frozen_balanced_core": round(sum(r["core_k"] for r in sub) / m, 3),
                "adaptive_confidence": round(sum(r["conf_k"] for r in sub) / m, 3),
            },
            "unique_generated_tokens": {
                "standalone_k1": sum(r["k1_toks"] for r in sub),
                "frozen_balanced_core": sum(r["core_toks"] for r in sub),
                "adaptive_confidence": sum(r["conf_toks"] for r in sub),
                "uniform_k3": sum(r["k3_toks"] for r in sub),
                "uniform_k5": sum(r["k5_toks"] for r in sub),
            },
            "paired_bootstrap_contrasts_vs_k1": {
                "frozen_balanced_core_strict": _paired_boot(sub, "core_strict", "k1_strict", tag + 1),
                "uniform_k5_majority_strict": _paired_boot(sub, "k5_maj_strict", "k1_strict", tag + 2),
                "uniform_k5_majority_relaxed": _paired_boot(sub, "k5_maj_relaxed", "k1_relaxed", tag + 3),
                "uniform_k5_confidence_strict": _paired_boot(sub, "k5_conf_strict", "k1_strict", tag + 4),
            },
        }

    # 500-seed K-matched & token-matched random null for frozen_balanced_core over n=200
    n = len(rows)
    target_core_extra_k = sum(r["core_k"] - 1 for r in rows)
    target_core_toks = sum(r["core_toks"] for r in rows)
    rng = random.Random(rng_seed)
    k_null: list[float] = []
    tok_null: list[float] = []
    tok_budgets: list[int] = []
    idxs = list(range(n))
    for _ in range(n_random_seeds):
        ks = [1] * n
        rem = target_core_extra_k
        ord1 = idxs[:]
        rng.shuffle(ord1)
        for i in ord1:
            if rem <= 0:
                break
            add = min(2, rem)
            ks[i] += add
            rem -= add
        hits = sum(rows[i]["k1_strict"] if ks[i] == 1 else (rows[i]["k2_strict"] if ks[i] == 2 else rows[i]["k3_strict"]) for i in idxs)
        k_null.append(hits / n)

        ord2 = idxs[:]
        rng.shuffle(ord2)
        spent = sum(r["k1_toks"] for r in rows)
        h2 = sum(r["k1_strict"] for r in rows)
        for i in ord2:
            dt = rows[i]["k3_toks"] - rows[i]["k1_toks"]
            if spent + dt <= target_core_toks + 3000:
                spent += dt
                h2 += rows[i]["k3_strict"] - rows[i]["k1_strict"]
        tok_null.append(h2 / n)
        tok_budgets.append(spent)
    k_null.sort()
    tok_null.sort()

    # Holm-Bonferroni adjustment over 4 primary contrasts on full 200
    ov = _summarize(rows, 100)
    p_items = sorted(ov["paired_bootstrap_contrasts_vs_k1"].items(), key=lambda kv: kv[1]["p_emp"])
    m_c = len(p_items)
    running_max = 0.0
    for rank, (cname, cdict) in enumerate(p_items):
        adj = min(1.0, cdict["p_emp"] * (m_c - rank))
        running_max = max(running_max, adj)
        cdict["p_holm"] = round(running_max, 4)

    return {
        "schema": "edgethink.s4_advmath_200_report.v1",
        "n_items": n,
        "verifier_applicability_note": (
            "The frozen 9-tool Final-300 BasetenSandbox verifier parses closed synthetic prompt templates only "
            "and is not applicable to open-ended Olympiad/AIME/TheoremQA math without arbitrary code execution "
            "(strictly prohibited). S4 therefore evaluates standalone, frozen Core, consensus, confidence, and oracle."
        ),
        "bootstrap_note": (
            f"Paired item-level bootstrap (B={n_bootstrap}, finite tail floor 2/(B+1)={2/(n_bootstrap+1):.4f}) "
            "with Holm-Bonferroni adjustment across 4 primary contrasts. Failure to reject is NEVER equivalence."
        ),
        "overall_200": ov,
        "by_subset": {
            sub: _summarize([r for r in rows if r["source_subset"] == sub], 200 + 20 * idx)
            for idx, sub in enumerate(("omni_math", "aime_pre2024", "theoremqa_math"))
        },
        "omni_by_difficulty_tier": {
            tier: _summarize([r for r in rows if r["source_subset"] == "omni_math" and r["difficulty_tier"] == tier], 400 + 20 * idx)
            for idx, tier in enumerate(("medium_hard_5_6", "hard_7_9"))
        },
        "matched_random_500seed_for_frozen_core": {
            "n_simulations": n_random_seeds,
            "allocation_variability_note": "500-seed matched-random characterizes allocation variability on one dataset, not 500 independent datasets.",
            "k_matched_mean": round(sum(k_null) / len(k_null), 4),
            "k_matched_p05_p95": [round(k_null[int(0.05 * len(k_null))], 4), round(k_null[int(0.95 * len(k_null))], 4)],
            "tok_matched_mean": round(sum(tok_null) / len(tok_null), 4),
            "tok_matched_p05_p95": [round(tok_null[int(0.05 * len(tok_null))], 4), round(tok_null[int(0.95 * len(tok_null))], 4)],
            "target_core_tokens": target_core_toks,
            "tok_matched_realized_budget_mean": round(sum(tok_budgets) / len(tok_budgets), 1),
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="S4 Advanced Mathematics K=5 live-logprob runner & scorer (default --dry-run).")
    sub = p.add_subparsers(dest="cmd", required=True)
    prun = sub.add_parser("run")
    prun.add_argument("--model", choices=S4_MODELS, required=True)
    prun.add_argument("--blind-items", type=Path, required=True)
    prun.add_argument("--logprobs", type=int, default=S4_LOGPROBS)
    prun.add_argument("--max-tokens", type=int, default=S4_MAX_TOKENS)
    prun.add_argument("--concurrency", type=int, default=32)
    prun.add_argument("--port", type=int, default=8000)
    prun.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "edgethink_s4")
    prun.add_argument("--publish-dir", type=Path, default=None)
    prun.add_argument("--execute", action="store_true")

    pscore = sub.add_parser("score")
    pscore.add_argument("--gold-items", type=Path, required=True)
    pscore.add_argument("--pool-jsonl", type=Path, required=True)
    pscore.add_argument("--out-json", type=Path, required=True)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "score":
        gold = [json.loads(ln) for ln in args.gold_items.read_text(encoding="utf-8").splitlines() if ln.strip()]
        recs = [json.loads(ln) for ln in args.pool_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rep = score_s4_pool(gold_items=gold, pool_records=recs)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep["overall_200"], indent=2), flush=True)
        return 0

    blind = [json.loads(ln) for ln in args.blind_items.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for it in blind:
        assert_s4_item_blind(it)

    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "dry_run_validated",
                    "model": args.model,
                    "n_items": len(blind),
                    "k_pool": len(S4_SEEDS),
                    "max_tokens": args.max_tokens,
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
    arm = sealed.SEALED_MODEL_ARMS[args.model]
    snap = Path(snapshot_download(repo_id=arm.repo_id, revision=arm.revision))
    digest_info = sealed.verify_checkpoint_digest(snap, arm)
    vllm_log = out_dir / f"vllm_s4_{args.model}.log"
    proc = None
    try:
        t_s0 = time.monotonic()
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
        cold_startup_s = round(time.monotonic() - t_s0, 2)
        tok = AutoTokenizer.from_pretrained(str(snap))
        backend = gi2.LiveLogprobVLLMBackend(base_url=f"http://127.0.0.1:{args.port}", served_model_name=args.model)
        recs, timing = run_s4_full_k5_pool(
            blind_items=blind,
            backend=backend,
            tokenizer=tok,
            max_tokens=args.max_tokens,
            logprobs=args.logprobs,
            concurrency=args.concurrency,
            out_jsonl=out_dir / f"s4_k5_{args.model}.jsonl",
        )
        vllm_mem = cme.parse_vllm_memory_log(vllm_log.read_text(encoding="utf-8", errors="replace")) if vllm_log.is_file() else None
        meta = {
            "schema": "edgethink.s4_advmath_run_meta.v1",
            "model": args.model,
            "n_items": len(recs),
            "k_pool": len(S4_SEEDS),
            "max_tokens": args.max_tokens,
            "cold_startup_seconds": cold_startup_s,
            "timing": timing,
            "digest_verification": digest_info,
            "vllm_memory_telemetry": vllm_mem,
            "blind_inference_only": True,
        }
        (out_dir / f"s4_meta_{args.model}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
