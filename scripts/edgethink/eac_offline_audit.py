"""Offline EdgeThink Adaptive Compute (EAC) feasibility audit ($0 CPU-only).

Evaluates whether test-time compute allocation (consensus, length-based tie-breaking,
length/loop-gated escalation, recoverability-aware retry and early-abort, and selective
controller-level verification) recovers accuracy on compressed Gemma 4 E4B checkpoints
within comparable real-world GPU-second budgets.

All selection, voting, prefix feature extraction, and disagreement classification run
strictly WITHOUT access to gold answers. Thresholds and recoverability models are fit
exclusively on grouped problem-level calibration folds shared across all models to
prevent any problem leakage across folds or models.

All compute-frontier numbers derived from archived 3-seed rollouts are explicitly
labeled ``OFFLINE_SIMULATION`` and charge every generated token, every aborted prefix
token, and every repeated prompt prefill across parallel or sequential branches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import unboxed_answer_audit as unboxed  # noqa: E402
from evaluation.gemma4_tokenizer import LocalGemma4Tokenizer  # noqa: E402
from evaluation.general_retention import extract_option_letter, score_dev_math, score_mmlu_pro  # noqa: E402
from evaluation.parsing import (  # noqa: E402
    DEGENERATE_LOOP_RULES,
    THOUGHT_END,
    THOUGHT_START,
    _thought_candidates,
    answers_match,
    detect_ngram_repetition,
    extract_boxed_answer,
    normalize_math_answer,
    parse_gemma4_thinking,
    require_locked_math_grader,
)

DEPLOY_22F_DIR = REPO_ROOT / "artifacts" / "deploy_22f"
RETENTION_SUITES_DIR = REPO_ROOT / "artifacts" / "retention_suites"
RETENTION_REQUESTS_FILE = REPO_ROOT / "artifacts" / "generation" / "retention" / "requests.jsonl"

PRIMARY_MODELS: tuple[dict[str, Any], ...] = (
    {
        "key": "stock_bf16",
        "label": "Stock BF16",
        "seed_dirs": ("stock_bf16_seed0", "stock_bf16_seed1", "stock_bf16_seed2"),
        "serving_file": "logs/22f/scores/stock_bf16_plain.serving_scored.json",
        "serialized_gib": 14.90,
        "loaded_gib": 15.65,
        "primary": True,
    },
    {
        "key": "google_w4_qat",
        "label": "Google Official W4 QAT",
        "seed_dirs": ("google_qat_w4a16_seed0", "google_qat_w4a16_seed1", "google_qat_w4a16_seed2"),
        "serving_file": "logs/23f/scores/google_qat_w4a16_plain.serving_scored.json",
        "serialized_gib": 7.62,
        "loaded_gib": 8.05,
        "primary": True,
    },
    {
        "key": "h3_affine_4",
        "label": "H3-Affine-4 (Pre-Wave-D)",
        "seed_dirs": (
            "conv_w4_h3_affine_ple_int4_seed0",
            "conv_w4_h3_affine_ple_int4_seed1",
            "conv_w4_h3_affine_ple_int4_seed2",
        ),
        "serving_file": "logs/23c/scores/conv_w4_h3_affine_ple_int4_plain.serving_scored.json",
        "serialized_gib": 5.51,
        "loaded_gib": 5.97,
        "primary": True,
    },
    {
        "key": "h3_qat_4",
        "label": "H3-QAT-4 (EdgeThink Flagship Fallback)",
        "seed_dirs": ("h3_qat_ple_int4_seed0", "h3_qat_ple_int4_seed1", "h3_qat_ple_int4_seed2"),
        "serving_file": "logs/23d/scores/h3_qat_ple_int4_plain.serving_scored.json",
        "serialized_gib": 5.51,
        "loaded_gib": 5.97,
        "primary": True,
    },
)

BONUS_MODELS: tuple[dict[str, Any], ...] = (
    {
        "key": "w4_4",
        "label": "Trained W4-4 (Marlin Control)",
        "seed_dirs": ("conv_w4_marlin_ple_int4_seed0", "conv_w4_marlin_ple_int4_seed1", "conv_w4_marlin_ple_int4_seed2"),
        "serving_file": "logs/23_w4/scores/conv_w4_marlin_ple_int4_plain.serving_scored.json",
        "serialized_gib": 5.83,
        "loaded_gib": 6.29,
        "primary": False,
    },
    {
        "key": "h3_qat_8",
        "label": "H3-QAT-8 (INT8 PLE)",
        "seed_dirs": ("h3_qat_ple_int8_seed0", "h3_qat_ple_int8_seed1", "h3_qat_ple_int8_seed2"),
        "serving_file": None,
        "serialized_gib": 6.66,
        "loaded_gib": 7.12,
        "primary": False,
    },
    {
        "key": "stock_w4_ptq_8",
        "label": "Stock W4 PTQ-8",
        "seed_dirs": (
            "stock_w4_marlin_ple_int8_seed0",
            "stock_w4_marlin_ple_int8_seed1",
            "stock_w4_marlin_ple_int8_seed2",
        ),
        "serving_file": "logs/22f/scores/stock_w4_marlin_ple_int8_plain.serving_scored.json",
        "serialized_gib": 7.00,
        "loaded_gib": 7.46,
        "primary": False,
    },
)

PREFIX_BUDGETS: tuple[int, ...] = (256, 512, 1024, 2048, 3072)
ROTATIONS: tuple[tuple[int, int, int], ...] = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
STEM_BROAD: frozenset[str] = frozenset({"biology", "chemistry", "computer science", "engineering", "physics"})
STEM_PHYSICAL: frozenset[str] = frozenset({"chemistry", "engineering", "physics"})
RTX_PRO_6000_USD_PER_HOUR = 2.75
NUM_CV_FOLDS = 5
BOOTSTRAP_RESAMPLES = 4000

_BACKTRACK_RE = re.compile(
    r"\b(?:wait|actually|hold on|mistake|error|recheck|let me check|let me re-?evaluate|"
    r"hmm|oops|wrong|instead|let's try|on second thought|no,\s+that|contradiction)\b",
    re.IGNORECASE,
)
_EQUATION_LINE_RE = re.compile(r"[^=\n]{1,60}=[^=\n]{1,60}")
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[+-]?\d+(?:\.\d+)?(?:/\d+)?(?![A-Za-z0-9_])")
_OPTION_MENTION_RE = re.compile(r"\b(?:option|choice|answer)\s*(?:is|:)?\s*\(?([A-J])\)?", re.IGNORECASE)

# Gold-free constraint verification patterns (problem statement only)
_EQUATION_SOLVE_RE = re.compile(
    r"(?:solve\s+(?:for|the\s+equation|the\s+system)|find\s+(?:all\s+)?(?:real\s+|positive\s+|integer\s+)?(?:values?\s+of|solutions?\s+to|roots?\s+of)|"
    r"satisf(?:y|ies|ying)\s+(?:the\s+equation|the\s+system)|what\s+value\s+of\s+[a-z]\b|"
    r"\\equiv|mod\s*\d+|system\s+of\s+equations)",
    re.IGNORECASE,
)
_EXPLICIT_EQ_SYMBOL_RE = re.compile(r"[a-zA-Z0-9\)\}]\s*=\s*[a-zA-Z0-9\-\(\{\\]")
_NUMERICAL_SPEC_RE = re.compile(
    r"(?:determinant|eigenvalue|matrix|inverse\s+of|dot\s+product|cross\s+product|"
    r"mean|median|variance|standard\s+deviation|probability|expected\s+value|"
    r"convert|meters?|kilometers?|grams?|kilograms?|joules?|watts?|kelvin|celsius|moles?|molarity|"
    r"gcd|lcm|remainder\s+when|divided\s+by|sum\s+of\s+the\s+(?:first|series)|product\s+of|binomial|choose)",
    re.IGNORECASE,
)
_PROOF_GEOM_RE = re.compile(
    r"(?:triangle|circle|polygon|quadrilateral|tangent|chord|inscribed|circumscribed|angle|perpendicular|"
    r"parallel|tetrahedron|sphere|cone|cylinder|plane|vertex|vertices|graph|coloring|game|strategy|grid)",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_serving_telemetry(path: Optional[Path]) -> Optional[dict[str, Any]]:
    if path is None or not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    trials = data.get("trials", [])
    c1 = [t for t in trials if int(t.get("concurrency", 0)) == 1]
    c32 = [t for t in trials if int(t.get("concurrency", 0)) == 32]
    if not c1 or not c32:
        return None
    return {
        "source_file": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "tag": data.get("tag"),
        "c1_tps": float(np.mean([t["tokens_per_second"] for t in c1])),
        "c1_ms_per_tok": float(np.mean([t["decode_ms_per_token"]["mean"] for t in c1])),
        "c1_ttft_s": float(np.mean([t["ttft_seconds"]["mean"] for t in c1])),
        "c32_tps": float(np.mean([t["tokens_per_second"] for t in c32])),
        "c32_ttft_s": float(np.mean([t["ttft_seconds"]["mean"] for t in c32])),
        "requests_sha256": data.get("requests_sha256"),
    }


def fast_ngram_stats(tokens: Sequence[int], n: int, min_repeats: int = 2) -> tuple[bool, float]:
    """Fast exact equivalent of detect_ngram_repetition's (has_repetition_loop, repeated_ngram_ratio)."""
    total = len(tokens) - n + 1
    if total <= 0:
        return False, 0.0
    t = tuple(tokens)
    counts = Counter(t[i : i + n] for i in range(total))
    ratio = 1.0 - len(counts) / total
    has_loop = any(c >= min_repeats for c in counts.values())
    return has_loop, ratio


def is_degenerate_loop(tokens: Sequence[int]) -> bool:
    for n, min_repeats in DEGENERATE_LOOP_RULES:
        has_loop, _ = fast_ngram_stats(tokens, n=n, min_repeats=min_repeats)
        if has_loop:
            return True
    return False


def extract_gold_free_math_answer(raw_text: str, truncated: bool) -> dict[str, Any]:
    """Extract normalized math answer strictly WITHOUT gold-answer access."""
    parsed = parse_gemma4_thinking(raw_text)
    boxed = extract_boxed_answer(parsed.answer_text) if (parsed.compliant and parsed.answer_text) else None
    if boxed is not None:
        return {
            "raw": boxed,
            "norm": normalize_math_answer(boxed),
            "source": "boxed",
            "has_boxed": True,
            "compliant": bool(parsed.compliant),
            "thought_closed": bool(parsed.has_thought_end),
        }
    if not truncated and parsed.answer_text:
        cands = unboxed.relaxed_candidates(raw_text)
        if cands:
            # Deterministic gold-free pick: prefer the last concise math/post-equals candidate
            chosen = cands[-1]
            for c in reversed(cands):
                if len(c) <= 48 and not c.lower().startswith(("therefore", "thus", "so ", "the ")):
                    chosen = c
                    break
            return {
                "raw": chosen,
                "norm": normalize_math_answer(chosen),
                "source": "unboxed_closing",
                "has_boxed": False,
                "compliant": bool(parsed.compliant),
                "thought_closed": bool(parsed.has_thought_end),
            }
    return {
        "raw": None,
        "norm": None,
        "source": "none",
        "has_boxed": False,
        "compliant": bool(parsed.compliant),
        "thought_closed": bool(parsed.has_thought_end),
    }


def extract_gold_free_mmlu_answer(raw_text: str, num_options: int) -> dict[str, Any]:
    """Extract MMLU-Pro option letter strictly WITHOUT gold-answer access."""
    parsed = parse_gemma4_thinking(raw_text)
    letter = extract_option_letter(parsed.answer_text if parsed.compliant else None, num_options)
    return {
        "raw": letter,
        "norm": letter,
        "source": "option_letter" if letter is not None else "none",
        "has_boxed": letter is not None,
        "compliant": bool(parsed.compliant),
        "thought_closed": bool(parsed.has_thought_end),
    }


def answers_equivalent_gold_free(a: Optional[str], b: Optional[str], domain: str) -> bool:
    if a is None or b is None:
        return False
    if a == b:
        return True
    if domain == "dev_math":
        return bool(answers_match(a, b, symbolic=True))
    return False


@dataclass
class TrajectoryRecord:
    item_id: str
    model_key: str
    seed: int
    domain: str
    subject: str
    prompt_tokens: int
    num_tokens: int
    truncated: bool
    text: str
    token_ids: list[int]
    gold_free_norm: Optional[str]
    gold_free_raw: Optional[str]
    gold_free_source: str
    has_boxed: bool
    compliant: bool
    thought_closed: bool
    degenerate_loop: bool
    rep_8gram_ratio: float
    strict_correct: bool
    relaxed_correct: bool


def trajectory_quality_key(t: TrajectoryRecord) -> tuple[int, int, int, int]:
    """Lower is better: prefer complete valid non-looping shortest trajectory (gold-free!)."""
    has_answer = 0 if t.gold_free_norm is not None else 1
    is_boxed_or_letter = 0 if t.has_boxed else 1
    bad_health = 0 if (not t.truncated and not t.degenerate_loop and t.thought_closed) else 1
    return (has_answer, bad_health, is_boxed_or_letter, t.num_tokens)


def select_shortest_complete_non_looping(trajs: Sequence[TrajectoryRecord]) -> int:
    return min(range(len(trajs)), key=lambda i: trajectory_quality_key(trajs[i]))


def cluster_votes_gold_free(trajs: Sequence[TrajectoryRecord], domain: str) -> list[list[int]]:
    """Group trajectory indices whose gold-free normalized answers are equivalent."""
    clusters: list[list[int]] = []
    reps: list[str] = []
    for idx, t in enumerate(trajs):
        if t.gold_free_norm is None:
            continue
        placed = False
        for c_idx, rep in enumerate(reps):
            if answers_equivalent_gold_free(t.gold_free_norm, rep, domain):
                clusters[c_idx].append(idx)
                placed = True
                break
        if not placed:
            clusters.append([idx])
            reps.append(t.gold_free_norm)
    return clusters


def select_majority(trajs: Sequence[TrajectoryRecord], domain: str, *, length_tiebreak: bool) -> int:
    clusters = cluster_votes_gold_free(trajs, domain)
    if not clusters:
        return select_shortest_complete_non_looping(trajs) if length_tiebreak else 0
    max_votes = max(len(c) for c in clusters)
    top_clusters = [c for c in clusters if len(c) == max_votes]
    if len(top_clusters) == 1:
        winning = top_clusters[0]
        if length_tiebreak:
            return min(winning, key=lambda i: trajectory_quality_key(trajs[i]))
        return winning[0]
    # Tie between clusters
    if length_tiebreak:
        tied_indices = [idx for c in top_clusters for idx in c]
        return min(tied_indices, key=lambda i: trajectory_quality_key(trajs[i]))
    return top_clusters[0][0]


def extract_prefix_features(
    traj: TrajectoryRecord,
    prefix_tokens: int,
    tokenizer: LocalGemma4Tokenizer,
    *,
    full_completion: bool = False,
) -> dict[str, float]:
    """Extract strictly prefix-only (or completion-time if full_completion=True) features without gold access."""
    ids = traj.token_ids if full_completion else traj.token_ids[:prefix_tokens]
    n_tok = len(ids)
    text = traj.text if full_completion else tokenizer.decode(ids, skip_special_tokens=False)

    _, rep6_ratio = fast_ngram_stats(ids, n=6, min_repeats=2)
    _, rep8_ratio = fast_ngram_stats(ids, n=8, min_repeats=2)
    deg_loop = 1.0 if is_degenerate_loop(ids) else 0.0

    bt_hits = len(_BACKTRACK_RE.findall(text))
    bt_per_ktok = bt_hits / max(0.1, n_tok / 1000.0)

    thought_closed = 1.0 if THOUGHT_END in text else 0.0
    parsed = parse_gemma4_thinking(text)
    has_boxed = 1.0 if (parsed.answer_text and extract_boxed_answer(parsed.answer_text) is not None) else 0.0

    # Candidate instability strictly within the observed prefix
    if traj.domain == "dev_math":
        lo = text.find(THOUGHT_START)
        lo = lo + len(THOUGHT_START) if lo != -1 else 0
        hi = text.find(THOUGHT_END, lo)
        cands = _thought_candidates(text, lo, len(text) if hi == -1 else hi)
        cand_norms = [normalize_math_answer(c) for _, c in cands if c and len(c) <= 40]
    else:
        cand_norms = [m.group(1).upper() for m in _OPTION_MENTION_RE.finditer(text)]

    unique_cands = len(set(cand_norms))
    cand_switches = sum(1 for a, b in zip(cand_norms, cand_norms[1:]) if a != b)
    eq_count = len(_EQUATION_LINE_RE.findall(text))
    nums = _NUMBER_TOKEN_RE.findall(text)
    num_unique_ratio = (len(set(nums)) / len(nums)) if nums else 0.0

    feats = {
        "log_tokens": math.log1p(n_tok),
        "rep_6gram_ratio": float(rep6_ratio),
        "rep_8gram_ratio": float(rep8_ratio),
        "deg_loop": deg_loop,
        "backtrack_count": float(bt_hits),
        "backtrack_per_ktok": float(bt_per_ktok),
        "unique_candidates": float(unique_cands),
        "candidate_switches": float(cand_switches),
        "eq_per_ktok": float(eq_count / max(0.1, n_tok / 1000.0)),
        "num_unique_ratio": float(num_unique_ratio),
        "thought_closed": thought_closed,
        "has_boxed": has_boxed,
    }
    if full_completion:
        feats["truncated"] = 1.0 if traj.truncated else 0.0
        feats["missing_answer"] = 1.0 if traj.gold_free_norm is None else 0.0
        feats["unboxed_complete"] = 1.0 if (not traj.truncated and not traj.has_boxed) else 0.0
    return feats


# ---------------------------------------------------------------------------
# Pure NumPy metrics, grouped CV, logistic regression, and paired bootstrap
# ---------------------------------------------------------------------------


def grouped_fold_assignment(item_ids: Sequence[str], num_folds: int = NUM_CV_FOLDS) -> dict[str, int]:
    """Deterministic problem-level fold map shared across all models (zero problem leakage)."""
    unique_ids = sorted(set(item_ids))
    # Hash-sort so fold order is independent of dataset ordering/difficulty blocks
    ordered = sorted(unique_ids, key=lambda x: hashlib.sha256(f"eac-group-fold:{x}".encode("utf-8")).hexdigest())
    return {item_id: idx % num_folds for idx, item_id in enumerate(ordered)}


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Average ranks for ties
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    rank_sum_pos = ranks[y_sorted == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord)
    ranks = np.arange(1, len(y_ord) + 1, dtype=np.float64)
    precision = tp / ranks
    # Average precision over positive instances
    return float(precision[y_ord == 1].sum() / n_pos)


def compute_brier_and_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return float("nan"), float("nan")
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(y[mask]) - np.mean(p[mask])))
    return brier, float(ece)


def fit_l2_logistic(X: np.ndarray, y: np.ndarray, l2: float = 5.0, max_iter: int = 35) -> dict[str, Any]:
    """Deterministic L2-regularized logistic regression via IRLS / Newton-Raphson."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Xn = (X - mean) / std
    Xb = np.hstack([np.ones((n, 1), dtype=np.float64), Xn])

    pos_rate = float(np.clip(y.mean(), 1e-5, 1.0 - 1e-5))
    w = np.zeros(d + 1, dtype=np.float64)
    w[0] = math.log(pos_rate / (1.0 - pos_rate))
    reg = np.eye(d + 1, dtype=np.float64) * l2
    reg[0, 0] = 1e-6  # do not shrink intercept

    if y.sum() == 0 or y.sum() == n:
        return {"w": w, "mean": mean, "std": std}

    for _ in range(max_iter):
        z = np.clip(Xb @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        wt = np.clip(p * (1.0 - p), 1e-6, None)
        grad = Xb.T @ (p - y) + reg @ w
        hess = (Xb.T * wt) @ Xb + reg
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        w = w - step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return {"w": w, "mean": mean, "std": std}


def predict_l2_logistic(model: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    Xn = (X - model["mean"]) / model["std"]
    Xb = np.hstack([np.ones((len(X), 1), dtype=np.float64), Xn])
    z = np.clip(Xb @ model["w"], -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def paired_bootstrap_ci(
    vec_a: Sequence[float],
    vec_b: Optional[Sequence[float]] = None,
    *,
    num_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 20261209,
) -> dict[str, float]:
    """Paired per-problem bootstrap 95% CI for mean(A) or mean(A - B)."""
    a = np.asarray(vec_a, dtype=np.float64)
    diff = a if vec_b is None else a - np.asarray(vec_b, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_resamples, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(n)}


def exact_two_sided_sign_test_p(pos: int, neg: int) -> float:
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


# ---------------------------------------------------------------------------
# Selective Baseten verification classifier (strictly gold-free!)
# ---------------------------------------------------------------------------


def classify_disagreement_verifiability(problem_text: str, domain: str, candidate_answers: Sequence[str]) -> dict[str, Any]:
    """Classify whether a K=3 disagreement can be verified against problem constraints WITHOUT gold access.

    Explicitly separates verifying actual final answers against problem constraints
    from merely verifying intermediate arithmetic calculations.
    """
    text = problem_text or ""
    if domain != "dev_math":
        # MMLU-Pro STEM numerical/unit/stats problems vs conceptual MCQ
        if _NUMERICAL_SPEC_RE.search(text) and any(re.search(r"\d", text) for _ in [0]):
            return {
                "category": "answer_verifiable_numerical_spec",
                "verifies_final_answer": True,
                "suggested_ops": ["arithmetic", "unit_convert", "stats"],
                "fallback": "consensus_length_tiebreak",
            }
        return {
            "category": "unverifiable_conceptual_or_proof",
            "verifies_final_answer": False,
            "suggested_ops": [],
            "fallback": "consensus_length_tiebreak",
        }

    has_eq_prompt = bool(_EQUATION_SOLVE_RE.search(text))
    has_eq_sym = bool(_EXPLICIT_EQ_SYMBOL_RE.search(text))
    has_num_spec = bool(_NUMERICAL_SPEC_RE.search(text))
    has_geom_proof = bool(_PROOF_GEOM_RE.search(text))

    # Pure scalar/numeric candidates check
    numeric_cands = sum(1 for c in candidate_answers if c and re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:/\d+)?", c))

    if has_eq_prompt and has_eq_sym and not has_geom_proof:
        return {
            "category": "answer_verifiable_equation_constraint",
            "verifies_final_answer": True,
            "suggested_ops": ["solve_equation", "arithmetic"],
            "fallback": "consensus_length_tiebreak",
        }
    if has_num_spec and not has_geom_proof:
        return {
            "category": "answer_verifiable_numerical_spec",
            "verifies_final_answer": True,
            "suggested_ops": ["arithmetic", "matrix_ops", "stats", "unit_convert"],
            "fallback": "consensus_length_tiebreak",
        }
    if numeric_cands >= 2 and has_eq_sym:
        return {
            "category": "calculation_checkable_only",
            "verifies_final_answer": False,
            "suggested_ops": ["arithmetic"],
            "fallback": "consensus_length_tiebreak",
        }
    return {
        "category": "unverifiable_conceptual_or_proof",
        "verifies_final_answer": False,
        "suggested_ops": [],
        "fallback": "consensus_length_tiebreak",
    }


# ---------------------------------------------------------------------------
# Data loading & canonical grading
# ---------------------------------------------------------------------------


def load_prompt_token_map() -> dict[str, int]:
    mapping: dict[str, int] = {}
    for row in read_jsonl(RETENTION_REQUESTS_FILE):
        raw_id = str(row["id"])
        item_id = raw_id.partition("::")[2] if "::" in raw_id else raw_id
        mapping[item_id] = int(row["prompt_tokens"])
    return mapping


def load_model_trajectories(
    spec: Mapping[str, Any],
    dev_math_items: Sequence[Mapping[str, Any]],
    mmlu_items: Sequence[Mapping[str, Any]],
    prompt_tokens_map: Mapping[str, int],
    tokenizer: LocalGemma4Tokenizer,
) -> tuple[dict[str, Any], dict[str, dict[str, list[TrajectoryRecord]]]]:
    """Load and canonically grade all 3 seeds for one model on dev_math and mmlu_pro_non_math."""
    dm_by_id = {str(x["id"]): x for x in dev_math_items}
    mm_by_id = {str(x["id"]): x for x in mmlu_items}
    dm_ids = [str(x["id"]) for x in dev_math_items]
    mm_ids = [str(x["id"]) for x in mmlu_items]

    inventory: dict[str, Any] = {
        "key": spec["key"],
        "label": spec["label"],
        "primary": bool(spec["primary"]),
        "serialized_gib": spec["serialized_gib"],
        "loaded_gib": spec["loaded_gib"],
        "serving": load_serving_telemetry(REPO_ROOT / spec["serving_file"]) if spec["serving_file"] else None,
        "seeds": [],
        "missing_telemetry": [
            "per_token_logprobs (not logged in #22F rollouts)",
            "token_entropy (not logged in #22F rollouts)",
            "per_request_live_wall_latency (only aggregate #22F serving trials available)",
        ],
    }

    by_domain: dict[str, dict[str, list[TrajectoryRecord]]] = {
        "dev_math": {item_id: [] for item_id in dm_ids},
        "mmlu_pro_non_math": {item_id: [] for item_id in mm_ids},
    }

    for seed_idx, dirname in enumerate(spec["seed_dirs"]):
        seed_dir = DEPLOY_22F_DIR / dirname
        dm_path = seed_dir / "completions_dev_math.jsonl"
        mm_path = seed_dir / "completions_mmlu_pro_non_math.jsonl"
        sum_path = seed_dir / "summary.json"
        if not dm_path.is_file() or not mm_path.is_file():
            raise FileNotFoundError(f"Missing completion files under {seed_dir}")

        summary = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.is_file() else {}
        dm_rows = read_jsonl(dm_path)
        mm_rows = read_jsonl(mm_path)
        dm_rec_by_id = {str(r["id"]): r for r in dm_rows}
        mm_rec_by_id = {str(r["id"]): r for r in mm_rows}
        if set(dm_rec_by_id) != set(dm_ids) or set(mm_rec_by_id) != set(mm_ids):
            raise ValueError(f"Prompt ID mismatch in {seed_dir}")

        inventory["seeds"].append(
            {
                "seed_idx": seed_idx,
                "dir": f"artifacts/deploy_22f/{dirname}",
                "settings": summary.get("settings"),
                "dev_math_count": len(dm_rows),
                "dev_math_sha256": sha256_file(dm_path),
                "mmlu_count": len(mm_rows),
                "mmlu_sha256": sha256_file(mm_path),
            }
        )

        # Canonical dev_math grading
        dm_items_in_order = [{**dm_by_id[i], "thinking": True} for i in dm_ids]
        dm_comps_in_order = [
            {"id": i, "text": str(dm_rec_by_id[i]["text"]), "num_tokens": int(dm_rec_by_id[i]["num_tokens"])}
            for i in dm_ids
        ]
        dm_report = score_dev_math(dm_items_in_order, dm_comps_in_order, enforce_size=False)
        for item_id, item, row in zip(dm_ids, dm_items_in_order, dm_report["items"], strict=True):
            rec = dm_rec_by_id[item_id]
            text = str(rec["text"])
            trunc = bool(rec["truncated"])
            strict = bool(row["correct"])
            unboxed_ans = not row["valid_format"] and not trunc
            relaxed = strict or (unboxed_ans and unboxed.relaxed_match(text, str(item["answer"])) is not None)
            tok_ids = tokenizer.encode(text, add_special_tokens=False)
            _, rep8_ratio = fast_ngram_stats(tok_ids, n=8, min_repeats=2)
            gf = extract_gold_free_math_answer(text, trunc)
            by_domain["dev_math"][item_id].append(
                TrajectoryRecord(
                    item_id=item_id,
                    model_key=spec["key"],
                    seed=seed_idx,
                    domain="dev_math",
                    subject="math",
                    prompt_tokens=int(prompt_tokens_map[item_id]),
                    num_tokens=int(rec["num_tokens"]),
                    truncated=trunc,
                    text=text,
                    token_ids=tok_ids,
                    gold_free_norm=gf["norm"],
                    gold_free_raw=gf["raw"],
                    gold_free_source=gf["source"],
                    has_boxed=gf["has_boxed"],
                    compliant=gf["compliant"],
                    thought_closed=gf["thought_closed"],
                    degenerate_loop=is_degenerate_loop(tok_ids),
                    rep_8gram_ratio=float(rep8_ratio),
                    strict_correct=strict,
                    relaxed_correct=relaxed,
                )
            )

        # Canonical MMLU-Pro grading
        mm_items_in_order = [mm_by_id[i] for i in mm_ids]
        mm_comps_in_order = [
            {"id": i, "text": str(mm_rec_by_id[i]["text"]), "num_tokens": int(mm_rec_by_id[i]["num_tokens"])}
            for i in mm_ids
        ]
        mm_report = score_mmlu_pro(mm_items_in_order, mm_comps_in_order, enforce_size=False)
        for item_id, item, row in zip(mm_ids, mm_items_in_order, mm_report["items"], strict=True):
            rec = mm_rec_by_id[item_id]
            text = str(rec["text"])
            trunc = bool(rec["truncated"])
            corr = bool(row["correct"])
            tok_ids = tokenizer.encode(text, add_special_tokens=False)
            _, rep8_ratio = fast_ngram_stats(tok_ids, n=8, min_repeats=2)
            gf = extract_gold_free_mmlu_answer(text, len(item["options"]))
            by_domain["mmlu_pro_non_math"][item_id].append(
                TrajectoryRecord(
                    item_id=item_id,
                    model_key=spec["key"],
                    seed=seed_idx,
                    domain="mmlu_pro_non_math",
                    subject=str(item["category"]).strip().casefold(),
                    prompt_tokens=int(prompt_tokens_map[item_id]),
                    num_tokens=int(rec["num_tokens"]),
                    truncated=trunc,
                    text=text,
                    token_ids=tok_ids,
                    gold_free_norm=gf["norm"],
                    gold_free_raw=gf["raw"],
                    gold_free_source=gf["source"],
                    has_boxed=gf["has_boxed"],
                    compliant=gf["compliant"],
                    thought_closed=gf["thought_closed"],
                    degenerate_loop=is_degenerate_loop(tok_ids),
                    rep_8gram_ratio=float(rep8_ratio),
                    strict_correct=corr,
                    relaxed_correct=corr,
                )
            )

    return inventory, by_domain


# ---------------------------------------------------------------------------
# Compute simulation helper (OFFLINE_SIMULATION)
# ---------------------------------------------------------------------------


def simulate_compute(
    gen_tokens_per_problem: float,
    prompt_tokens_per_problem: float,
    num_attempts_per_problem: float,
    serving: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Convert simulated token consumption into GPU-seconds, latency, and USD using #22F/#23F telemetry.

    Charges EVERY generated token (including aborted prefixes) and EVERY repeated prompt prefill
    (via measured TTFT per attempt). Parallel branches are NOT free: GPU-seconds scale with
    total aggregate tokens / batched throughput (c=32).
    """
    if serving is None:
        return {
            "simulation_label": "OFFLINE_SIMULATION",
            "mean_gen_tokens": gen_tokens_per_problem,
            "mean_prompt_tokens": prompt_tokens_per_problem,
            "mean_total_tokens": gen_tokens_per_problem + prompt_tokens_per_problem,
            "mean_attempts": num_attempts_per_problem,
            "gpu_seconds_per_problem_c32": None,
            "gpu_seconds_per_problem_c1": None,
            "usd_per_1k_problems_c32": None,
        }
    # Batched c=32 GPU-seconds per problem = (gen_tokens / c32_tps) + (attempts * c32_ttft / 32)
    # Note: c32_ttft is the wall time for a batch of 32 prefills, so per-request GPU-sec prefill is c32_ttft / 32
    # Wait: even more conservatively, charge FULL c1_ttft per attempt so repeated prefills are never undercharged!
    prefill_gpu_s = num_attempts_per_problem * float(serving["c1_ttft_s"])
    gpu_s_c32 = (gen_tokens_per_problem / float(serving["c32_tps"])) + prefill_gpu_s
    gpu_s_c1 = (gen_tokens_per_problem / float(serving["c1_tps"])) + prefill_gpu_s
    usd_per_1k_c32 = (gpu_s_c32 * 1000.0 / 3600.0) * RTX_PRO_6000_USD_PER_HOUR
    return {
        "simulation_label": "OFFLINE_SIMULATION",
        "mean_gen_tokens": round(gen_tokens_per_problem, 2),
        "mean_prompt_tokens": round(prompt_tokens_per_problem, 2),
        "mean_total_tokens": round(gen_tokens_per_problem + prompt_tokens_per_problem, 2),
        "mean_attempts": round(num_attempts_per_problem, 4),
        "gpu_seconds_per_problem_c32": round(gpu_s_c32, 5),
        "gpu_seconds_per_problem_c1": round(gpu_s_c1, 4),
        "usd_per_1k_problems_c32": round(usd_per_1k_c32, 5),
        "c32_tps_used": round(float(serving["c32_tps"]), 2),
        "c1_tps_used": round(float(serving["c1_tps"]), 2),
        "prefill_s_per_attempt_used": round(float(serving["c1_ttft_s"]), 4),
    }


# ---------------------------------------------------------------------------
# Core analyses
# ---------------------------------------------------------------------------


def analyze_within_problem_length(
    trajs_by_id: Mapping[str, list[TrajectoryRecord]],
    *,
    use_relaxed: bool,
) -> dict[str, Any]:
    """Test whether shorter trajectories predict correctness WITHIN the same problem (discordant items only)."""
    diffs_mean: list[float] = []
    shortest_hits = 0
    chance_sum = 0.0
    pos_shorter_correct = 0
    neg_longer_correct = 0
    for item_id in sorted(trajs_by_id):
        ts = trajs_by_id[item_id]
        flags = [t.relaxed_correct if use_relaxed else t.strict_correct for t in ts]
        n_corr = sum(flags)
        if 0 < n_corr < len(ts):
            corr_toks = [t.num_tokens for t, f in zip(ts, flags) if f]
            wrong_toks = [t.num_tokens for t, f in zip(ts, flags) if not f]
            d = float(np.mean(corr_toks) - np.mean(wrong_toks))
            diffs_mean.append(d)
            if d < 0:
                pos_shorter_correct += 1
            elif d > 0:
                neg_longer_correct += 1
            shortest_idx = min(range(len(ts)), key=lambda i: ts[i].num_tokens)
            if flags[shortest_idx]:
                shortest_hits += 1
            chance_sum += n_corr / len(ts)
    n_disc = len(diffs_mean)
    ci = paired_bootstrap_ci(diffs_mean) if n_disc else {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    return {
        "num_total_problems": len(trajs_by_id),
        "num_discordant_problems": n_disc,
        "mean_tok_correct_minus_wrong": round(ci["mean"], 2) if n_disc else None,
        "median_tok_correct_minus_wrong": round(float(np.median(diffs_mean)), 2) if n_disc else None,
        "ci_95_tok_diff": [round(ci["ci_low"], 2), round(ci["ci_high"], 2)] if n_disc else None,
        "problems_correct_shorter_count": pos_shorter_correct,
        "problems_correct_longer_count": neg_longer_correct,
        "sign_test_p_two_sided": round(exact_two_sided_sign_test_p(pos_shorter_correct, neg_longer_correct), 6),
        "shortest_is_correct_rate": round(shortest_hits / n_disc, 4) if n_disc else None,
        "null_chance_rate_given_discordant": round(chance_sum / n_disc, 4) if n_disc else None,
        "shortest_lift_pp_over_chance": round(100.0 * (shortest_hits / n_disc - chance_sum / n_disc), 2) if n_disc else None,
    }


def evaluate_selection_and_escalation(
    trajs_by_id: Mapping[str, list[TrajectoryRecord]],
    domain: str,
    fold_map: Mapping[str, int],
    serving: Optional[Mapping[str, Any]],
    tokenizer: LocalGemma4Tokenizer,
) -> dict[str, Any]:
    """Run all selection, random, length/loop-gated, and recoverability-aware policies with rotated seeds."""
    item_ids = sorted(trajs_by_id)
    n_items = len(item_ids)

    # Precompute full-completion features for attempt 1 (all 3 seeds)
    feat_names_full: Optional[list[str]] = None
    full_feat_cache: dict[tuple[str, int], np.ndarray] = {}
    for item_id in item_ids:
        for s_idx, traj in enumerate(trajs_by_id[item_id]):
            fdict = extract_prefix_features(traj, traj.num_tokens, tokenizer, full_completion=True)
            if feat_names_full is None:
                feat_names_full = sorted(fdict.keys())
            full_feat_cache[(item_id, s_idx)] = np.array([fdict[k] for k in feat_names_full], dtype=np.float64)
    assert feat_names_full is not None

    # Helper to summarize a policy given per-(item, rot) decision records
    def summarize_policy(
        name: str,
        strict_mat: np.ndarray,  # [n_items, 3]
        relaxed_mat: np.ndarray,  # [n_items, 3]
        gen_mat: np.ndarray,  # [n_items, 3]
        prompt_mat: np.ndarray,  # [n_items, 3]
        att_mat: np.ndarray,  # [n_items, 3]
        esc_mat: np.ndarray,  # [n_items, 3]
        base_strict_vec: np.ndarray,
        base_relaxed_vec: np.ndarray,
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        s_vec = strict_mat.mean(axis=1)
        r_vec = relaxed_mat.mean(axis=1)
        strict_ci = paired_bootstrap_ci(s_vec)
        relaxed_ci = paired_bootstrap_ci(r_vec)
        delta_s_ci = paired_bootstrap_ci(s_vec, base_strict_vec)
        delta_r_ci = paired_bootstrap_ci(r_vec, base_relaxed_vec)
        mean_gen = float(gen_mat.mean())
        mean_prompt = float(prompt_mat.mean())
        mean_att = float(att_mat.mean())
        esc_rate = float(esc_mat.mean())

        # Regressions and rescues relative to single-shot (per item-rotation)
        # Note: pass single-shot matrices via base comparison if needed
        out: dict[str, Any] = {
            "strategy": name,
            "strict_acc": round(strict_ci["mean"], 4),
            "strict_acc_ci95": [round(strict_ci["ci_low"], 4), round(strict_ci["ci_high"], 4)],
            "relaxed_acc": round(relaxed_ci["mean"], 4),
            "relaxed_acc_ci95": [round(relaxed_ci["ci_low"], 4), round(relaxed_ci["ci_high"], 4)],
            "delta_strict_pp": round(100.0 * delta_s_ci["mean"], 2),
            "delta_strict_pp_ci95": [round(100.0 * delta_s_ci["ci_low"], 2), round(100.0 * delta_s_ci["ci_high"], 2)],
            "delta_relaxed_pp": round(100.0 * delta_r_ci["mean"], 2),
            "delta_relaxed_pp_ci95": [round(100.0 * delta_r_ci["ci_low"], 2), round(100.0 * delta_r_ci["ci_high"], 2)],
            "escalation_rate": round(esc_rate, 4),
            "strict_tpc": round(mean_gen / strict_ci["mean"], 1) if strict_ci["mean"] > 0 else None,
            "relaxed_tpc": round(mean_gen / relaxed_ci["mean"], 1) if relaxed_ci["mean"] > 0 else None,
            "compute_sim": simulate_compute(mean_gen, mean_prompt, mean_att, serving),
            "_per_item_relaxed": r_vec.tolist(),
            "_per_item_strict": s_vec.tolist(),
        }
        if domain == "mmlu_pro_non_math":
            stem_broad_idx = [i for i, iid in enumerate(item_ids) if trajs_by_id[iid][0].subject in STEM_BROAD]
            stem_phys_idx = [i for i, iid in enumerate(item_ids) if trajs_by_id[iid][0].subject in STEM_PHYSICAL]
            non_stem_idx = [i for i, iid in enumerate(item_ids) if trajs_by_id[iid][0].subject not in STEM_BROAD]
            out["mmlu_subgroups"] = {
                "stem_broad_94": round(float(s_vec[stem_broad_idx].mean()), 4),
                "stem_broad_delta_pp": round(100.0 * float((s_vec[stem_broad_idx] - base_strict_vec[stem_broad_idx]).mean()), 2),
                "stem_physical_56": round(float(s_vec[stem_phys_idx].mean()), 4),
                "non_stem_146": round(float(s_vec[non_stem_idx].mean()), 4),
                "non_stem_delta_pp": round(100.0 * float((s_vec[non_stem_idx] - base_strict_vec[non_stem_idx]).mean()), 2),
            }
        if extra:
            out.update(extra)
        return out

    # Allocate base matrices for the 5 core K=1 / K=3 strategies
    ss_s = np.zeros((n_items, 3))
    ss_r = np.zeros((n_items, 3))
    ss_g = np.zeros((n_items, 3))
    ss_p = np.zeros((n_items, 3))

    maj_s = np.zeros((n_items, 3))
    maj_r = np.zeros((n_items, 3))
    short_s = np.zeros((n_items, 3))
    short_r = np.zeros((n_items, 3))
    clt_s = np.zeros((n_items, 3))
    clt_r = np.zeros((n_items, 3))
    ora_s = np.zeros((n_items, 3))
    ora_r = np.zeros((n_items, 3))
    k3_g = np.zeros((n_items, 3))
    k3_p = np.zeros((n_items, 3))

    for i, item_id in enumerate(item_ids):
        ts_all = trajs_by_id[item_id]
        for r_idx, rot in enumerate(ROTATIONS):
            ts = [ts_all[k] for k in rot]
            # Single shot
            ss_s[i, r_idx] = 1.0 if ts[0].strict_correct else 0.0
            ss_r[i, r_idx] = 1.0 if ts[0].relaxed_correct else 0.0
            ss_g[i, r_idx] = ts[0].num_tokens
            ss_p[i, r_idx] = ts[0].prompt_tokens

            # K=3 costs (all 3 attempts + 3 prefills)
            k3_g[i, r_idx] = sum(t.num_tokens for t in ts)
            k3_p[i, r_idx] = sum(t.prompt_tokens for t in ts)

            # Uniform K=3 majority (tie -> attempt 0)
            idx_m = select_majority(ts, domain, length_tiebreak=False)
            maj_s[i, r_idx] = 1.0 if ts[idx_m].strict_correct else 0.0
            maj_r[i, r_idx] = 1.0 if ts[idx_m].relaxed_correct else 0.0

            # Shortest complete non-looping
            idx_sh = select_shortest_complete_non_looping(ts)
            short_s[i, r_idx] = 1.0 if ts[idx_sh].strict_correct else 0.0
            short_r[i, r_idx] = 1.0 if ts[idx_sh].relaxed_correct else 0.0

            # Consensus + length tiebreak
            idx_c = select_majority(ts, domain, length_tiebreak=True)
            clt_s[i, r_idx] = 1.0 if ts[idx_c].strict_correct else 0.0
            clt_r[i, r_idx] = 1.0 if ts[idx_c].relaxed_correct else 0.0

            # Oracle pass@3 (diagnostic ceiling only)
            ora_s[i, r_idx] = 1.0 if any(t.strict_correct for t in ts) else 0.0
            ora_r[i, r_idx] = 1.0 if any(t.relaxed_correct for t in ts) else 0.0

    base_s_vec = ss_s.mean(axis=1)
    base_r_vec = ss_r.mean(axis=1)

    strategies: dict[str, Any] = {}
    strategies["single_shot"] = summarize_policy(
        "single_shot", ss_s, ss_r, ss_g, ss_p, np.ones((n_items, 3)), np.zeros((n_items, 3)), base_s_vec, base_r_vec
    )
    strategies["uniform_k3_majority"] = summarize_policy(
        "uniform_k3_majority", maj_s, maj_r, k3_g, k3_p, np.full((n_items, 3), 3.0), np.ones((n_items, 3)), base_s_vec, base_r_vec
    )
    strategies["shortest_complete_non_looping"] = summarize_policy(
        "shortest_complete_non_looping", short_s, short_r, k3_g, k3_p, np.full((n_items, 3), 3.0), np.ones((n_items, 3)), base_s_vec, base_r_vec
    )
    strategies["consensus_length_tiebreak"] = summarize_policy(
        "consensus_length_tiebreak", clt_s, clt_r, k3_g, k3_p, np.full((n_items, 3), 3.0), np.ones((n_items, 3)), base_s_vec, base_r_vec,
        extra={
            "k3_rescues_relaxed": int(((ss_r == 0) & (clt_r == 1)).sum()),
            "k3_regressions_relaxed": int(((ss_r == 1) & (clt_r == 0)).sum()),
            "k3_total_item_rotations": int(n_items * 3),
        },
    )
    strategies["oracle_pass_at_3_ceiling_only"] = summarize_policy(
        "oracle_pass_at_3_ceiling_only", ora_s, ora_r, k3_g, k3_p, np.full((n_items, 3), 3.0), np.ones((n_items, 3)), base_s_vec, base_r_vec,
        extra={"diagnostic_ceiling_only": True},
    )

    # Exact analytical random escalation at probability p (using consensus_length_tiebreak when escalated)
    def eval_random_at_p(p: float, label: str) -> dict[str, Any]:
        s_m = (1.0 - p) * ss_s + p * clt_s
        r_m = (1.0 - p) * ss_r + p * clt_r
        g_m = (1.0 - p) * ss_g + p * k3_g
        pr_m = (1.0 - p) * ss_p + p * k3_p
        a_m = (1.0 - p) * 1.0 + p * 3.0
        return summarize_policy(
            label, s_m, r_m, g_m, pr_m, np.full((n_items, 3), a_m), np.full((n_items, 3), p), base_s_vec, base_r_vec
        )

    random_curve = [eval_random_at_p(p, f"random_p{int(round(p*100))}") for p in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]

    # 6. Length/loop-gated K=1 -> K=3 escalation (retry-after-completion)
    # Tune tau on grouped calibration folds maximizing (net_relaxed_gain - 0.02 * esc_rate)
    candidate_taus = (1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 8192)

    def gated_decision_matrix(tau: int) -> np.ndarray:
        dec = np.zeros((n_items, 3), dtype=np.float64)
        for i, item_id in enumerate(item_ids):
            ts_all = trajs_by_id[item_id]
            for r_idx, rot in enumerate(ROTATIONS):
                t0 = ts_all[rot[0]]
                should_esc = (
                    t0.truncated
                    or (t0.gold_free_norm is None)
                    or t0.degenerate_loop
                    or (t0.num_tokens > tau)
                )
                dec[i, r_idx] = 1.0 if should_esc else 0.0
        return dec

    # Out-of-fold tuned length/loop gate (tau chosen on 4 train folds, evaluated on held-out fold)
    oof_ll_dec = np.zeros((n_items, 3), dtype=np.float64)
    chosen_taus: list[int] = []
    for fold in range(NUM_CV_FOLDS):
        tr_idx = [i for i, iid in enumerate(item_ids) if fold_map[iid] != fold]
        va_idx = [i for i, iid in enumerate(item_ids) if fold_map[iid] == fold]
        best_tau = candidate_taus[0]
        best_obj = -1e9
        for tau in candidate_taus:
            dec = gated_decision_matrix(tau)
            tr_gain = float(((clt_r[tr_idx] - ss_r[tr_idx]) * dec[tr_idx]).mean())
            tr_tok_ratio = float((((k3_g[tr_idx] - ss_g[tr_idx]) * dec[tr_idx]).mean()) / max(1.0, float(ss_g[tr_idx].mean())))
            # Utility: reward accuracy gain while penalizing extra tokens (~2.5 pp per 1x extra token budget)
            obj = tr_gain - 0.025 * tr_tok_ratio
            if obj > best_obj:
                best_obj = obj
                best_tau = tau
        chosen_taus.append(best_tau)
        dec_best = gated_decision_matrix(best_tau)
        oof_ll_dec[va_idx] = dec_best[va_idx]

    def apply_retry_decision(name: str, dec: np.ndarray, extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        s_m = np.where(dec > 0.5, clt_s, ss_s)
        r_m = np.where(dec > 0.5, clt_r, ss_r)
        g_m = np.where(dec > 0.5, k3_g, ss_g)
        p_m = np.where(dec > 0.5, k3_p, ss_p)
        a_m = np.where(dec > 0.5, 3.0, 1.0)
        esc_rate = float(dec.mean())
        matched_rand = eval_random_at_p(esc_rate, f"matched_random_{name}")
        # Also compute paired bootstrap of adaptive minus matched-rate random!
        ada_vs_rand_r = paired_bootstrap_ci(r_m.mean(axis=1), np.asarray(matched_rand["_per_item_relaxed"]))
        ada_vs_rand_s = paired_bootstrap_ci(s_m.mean(axis=1), np.asarray(matched_rand["_per_item_strict"]))
        # Also compute matched-compute random probability p_tok where random uses same mean_gen_tokens!
        extra_gen = float(g_m.mean() - ss_g.mean())
        full_extra_gen = float(k3_g.mean() - ss_g.mean())
        p_comp = float(np.clip(extra_gen / max(1e-9, full_extra_gen), 0.0, 1.0))
        matched_comp_rand = eval_random_at_p(p_comp, f"matched_compute_random_{name}")
        ada_vs_comp_r = paired_bootstrap_ci(r_m.mean(axis=1), np.asarray(matched_comp_rand["_per_item_relaxed"]))
        rescues = int(((dec > 0.5) & (ss_r == 0) & (clt_r == 1)).sum())
        regressions = int(((dec > 0.5) & (ss_r == 1) & (clt_r == 0)).sum())
        merged_extra = {
            "rescues_relaxed": rescues,
            "regressions_relaxed": regressions,
            "net_rescues_relaxed": rescues - regressions,
            "vs_matched_rate_random_relaxed_pp": round(100.0 * ada_vs_rand_r["mean"], 2),
            "vs_matched_rate_random_relaxed_ci95": [round(100.0 * ada_vs_rand_r["ci_low"], 2), round(100.0 * ada_vs_rand_r["ci_high"], 2)],
            "vs_matched_rate_random_strict_pp": round(100.0 * ada_vs_rand_s["mean"], 2),
            "matched_compute_random_p": round(p_comp, 4),
            "matched_compute_random_relaxed_acc": matched_comp_rand["relaxed_acc"],
            "vs_matched_compute_random_relaxed_pp": round(100.0 * ada_vs_comp_r["mean"], 2),
            "vs_matched_compute_random_relaxed_ci95": [round(100.0 * ada_vs_comp_r["ci_low"], 2), round(100.0 * ada_vs_comp_r["ci_high"], 2)],
        }
        if extra:
            merged_extra.update(extra)
        return summarize_policy(name, s_m, r_m, g_m, p_m, a_m, dec, base_s_vec, base_r_vec, extra=merged_extra)

    strategies["length_loop_gated_oof"] = apply_retry_decision(
        "length_loop_gated_oof", oof_ll_dec, extra={"fold_selected_taus": chosen_taus}
    )

    length_loop_sweep = [
        apply_retry_decision(f"length_loop_tau_{tau}", gated_decision_matrix(tau), extra={"tau_tokens": tau})
        for tau in (1024, 2048, 3072, 4096, 6144, 8192)
    ]

    # 7. Recoverability-aware escalation (grouped 5-fold CV logistic models for P_fail, P_rescue|fail, P_regress|succ)
    # Build flat sample table indexed by (i, r_idx)
    X_all = np.zeros((n_items, 3, len(feat_names_full)), dtype=np.float64)
    for i, item_id in enumerate(item_ids):
        for r_idx, rot in enumerate(ROTATIONS):
            X_all[i, r_idx] = full_feat_cache[(item_id, rot[0])]

    oof_p_fail = np.zeros((n_items, 3), dtype=np.float64)
    oof_p_rescue = np.zeros((n_items, 3), dtype=np.float64)
    oof_p_regress = np.zeros((n_items, 3), dtype=np.float64)
    oof_expected_net = np.zeros((n_items, 3), dtype=np.float64)
    oof_rec_dec = np.zeros((n_items, 3), dtype=np.float64)
    chosen_etas: list[float] = []

    y_fail = (1.0 - ss_r)  # relaxed failure of attempt 1
    y_resc = clt_r  # succeeds under K=3 consensus+length
    y_regr = (1.0 - clt_r)  # regresses under K=3 consensus+length

    for fold in range(NUM_CV_FOLDS):
        tr_idx = [i for i, iid in enumerate(item_ids) if fold_map[iid] != fold]
        va_idx = [i for i, iid in enumerate(item_ids) if fold_map[iid] == fold]

        X_tr = X_all[tr_idx].reshape(-1, len(feat_names_full))
        yf_tr = y_fail[tr_idx].reshape(-1)
        m_fail = fit_l2_logistic(X_tr, yf_tr, l2=10.0)

        # Rescue model on failing train trajectories
        fail_mask = yf_tr > 0.5
        if fail_mask.sum() >= 10:
            m_resc = fit_l2_logistic(X_tr[fail_mask], y_resc[tr_idx].reshape(-1)[fail_mask], l2=10.0)
        else:
            m_resc = None
        # Regression model on succeeding train trajectories
        succ_mask = yf_tr <= 0.5
        if succ_mask.sum() >= 10:
            m_regr = fit_l2_logistic(X_tr[succ_mask], y_regr[tr_idx].reshape(-1)[succ_mask], l2=10.0)
        else:
            m_regr = None

        # Predict on train folds to pick eta threshold without touching val fold
        pf_tr = predict_l2_logistic(m_fail, X_tr)
        pr_tr = predict_l2_logistic(m_resc, X_tr) if m_resc is not None else np.full_like(pf_tr, float(y_resc[tr_idx].reshape(-1)[fail_mask].mean()) if fail_mask.any() else 0.0)
        pg_tr = predict_l2_logistic(m_regr, X_tr) if m_regr is not None else np.full_like(pf_tr, float(y_regr[tr_idx].reshape(-1)[succ_mask].mean()) if succ_mask.any() else 0.0)
        eb_tr = (pf_tr * pr_tr - (1.0 - pf_tr) * pg_tr).reshape(len(tr_idx), 3)

        best_eta = 0.05
        best_obj = -1e9
        for eta in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25):
            dec_tr = (eb_tr > eta).astype(np.float64)
            tr_gain = float(((clt_r[tr_idx] - ss_r[tr_idx]) * dec_tr).mean())
            tr_tok_ratio = float((((k3_g[tr_idx] - ss_g[tr_idx]) * dec_tr).mean()) / max(1.0, float(ss_g[tr_idx].mean())))
            obj = tr_gain - 0.025 * tr_tok_ratio
            if obj > best_obj:
                best_obj = obj
                best_eta = eta
        chosen_etas.append(best_eta)

        # Out-of-fold predictions on held-out val fold
        X_va = X_all[va_idx].reshape(-1, len(feat_names_full))
        pf_va = predict_l2_logistic(m_fail, X_va)
        pr_va = predict_l2_logistic(m_resc, X_va) if m_resc is not None else np.full_like(pf_va, float(y_resc[tr_idx].reshape(-1)[fail_mask].mean()) if fail_mask.any() else 0.0)
        pg_va = predict_l2_logistic(m_regr, X_va) if m_regr is not None else np.full_like(pf_va, float(y_regr[tr_idx].reshape(-1)[succ_mask].mean()) if succ_mask.any() else 0.0)
        eb_va = (pf_va * pr_va - (1.0 - pf_va) * pg_va).reshape(len(va_idx), 3)

        oof_p_fail[va_idx] = pf_va.reshape(len(va_idx), 3)
        oof_p_rescue[va_idx] = pr_va.reshape(len(va_idx), 3)
        oof_p_regress[va_idx] = pg_va.reshape(len(va_idx), 3)
        oof_expected_net[va_idx] = eb_va
        oof_rec_dec[va_idx] = (eb_va > best_eta).astype(np.float64)

    strategies["recoverability_aware_retry_oof"] = apply_retry_decision(
        "recoverability_aware_retry_oof",
        oof_rec_dec,
        extra={
            "fold_selected_etas": chosen_etas,
            "oof_fail_auroc": round(compute_auroc(y_fail.reshape(-1), oof_p_fail.reshape(-1)), 4),
            "oof_rescue_given_fail_auroc": round(
                compute_auroc(
                    y_resc.reshape(-1)[y_fail.reshape(-1) > 0.5],
                    oof_p_rescue.reshape(-1)[y_fail.reshape(-1) > 0.5],
                ),
                4,
            ),
        },
    )

    recoverability_eta_sweep = [
        apply_retry_decision(
            f"recoverability_oof_eta_{eta:.2f}",
            (oof_expected_net > eta).astype(np.float64),
            extra={"eta_threshold": eta},
        )
        for eta in (0.02, 0.05, 0.08, 0.12, 0.16, 0.22)
    ]

    # Strip private helper vectors before returning clean JSON
    def strip_priv(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    return {
        "strategies": {k: strip_priv(v) for k, v in strategies.items()},
        "random_escalation_curve": [strip_priv(x) for x in random_curve],
        "length_loop_sweep": [strip_priv(x) for x in length_loop_sweep],
        "recoverability_eta_sweep": [strip_priv(x) for x in recoverability_eta_sweep],
        "within_problem_length_relaxed": analyze_within_problem_length(trajs_by_id, use_relaxed=True),
        "within_problem_length_strict": analyze_within_problem_length(trajs_by_id, use_relaxed=False),
        "_raw_vectors": {
            "single_shot_relaxed": base_r_vec.tolist(),
            "single_shot_strict": base_s_vec.tolist(),
            "clt_relaxed": clt_r.mean(axis=1).tolist(),
            "clt_strict": clt_s.mean(axis=1).tolist(),
            "ll_oof_relaxed": np.where(oof_ll_dec > 0.5, clt_r, ss_r).mean(axis=1).tolist(),
            "rec_oof_relaxed": np.where(oof_rec_dec > 0.5, clt_r, ss_r).mean(axis=1).tolist(),
            "oracle_relaxed": ora_r.mean(axis=1).tolist(),
        },
    }


def evaluate_prefix_and_early_abort(
    trajs_by_id: Mapping[str, list[TrajectoryRecord]],
    domain: str,
    fold_map: Mapping[str, int],
    serving: Optional[Mapping[str, Any]],
    tokenizer: LocalGemma4Tokenizer,
) -> dict[str, Any]:
    """Prefix-only failure/recoverability prediction + early-abort simulation at 256/512/1024/2048/3072 tokens."""
    item_ids = sorted(trajs_by_id)
    n_items = len(item_ids)
    results_by_prefix: dict[str, Any] = {}

    # Precompute K=3 and fresh-2 outcomes ONCE per (i, r_idx) outside the P loop
    y_fail = np.zeros((n_items, 3), dtype=np.float64)
    y_fresh2_succ = np.zeros((n_items, 3), dtype=np.float64)
    y_fresh2_strict = np.zeros((n_items, 3), dtype=np.float64)
    y_k3_succ = np.zeros((n_items, 3), dtype=np.float64)
    ss_r = np.zeros((n_items, 3), dtype=np.float64)
    ss_s = np.zeros((n_items, 3), dtype=np.float64)
    ss_g = np.zeros((n_items, 3), dtype=np.float64)
    ss_p = np.zeros((n_items, 3), dtype=np.float64)
    f2_t1_t2_g = np.zeros((n_items, 3), dtype=np.float64)
    abort_fresh2_p = np.zeros((n_items, 3), dtype=np.float64)

    for i, item_id in enumerate(item_ids):
        ts_all = trajs_by_id[item_id]
        for r_idx, rot in enumerate(ROTATIONS):
            ts = [ts_all[k] for k in rot]
            t0, t1, t2 = ts[0], ts[1], ts[2]
            ss_r[i, r_idx] = 1.0 if t0.relaxed_correct else 0.0
            ss_s[i, r_idx] = 1.0 if t0.strict_correct else 0.0
            ss_g[i, r_idx] = t0.num_tokens
            ss_p[i, r_idx] = t0.prompt_tokens
            y_fail[i, r_idx] = 0.0 if t0.relaxed_correct else 1.0
            idx_k3 = select_majority(ts, domain, length_tiebreak=True)
            y_k3_succ[i, r_idx] = 1.0 if ts[idx_k3].relaxed_correct else 0.0
            idx_f2 = select_majority([t1, t2], domain, length_tiebreak=True)
            y_fresh2_succ[i, r_idx] = 1.0 if [t1, t2][idx_f2].relaxed_correct else 0.0
            y_fresh2_strict[i, r_idx] = 1.0 if [t1, t2][idx_f2].strict_correct else 0.0
            f2_t1_t2_g[i, r_idx] = float(t1.num_tokens + t2.num_tokens)
            abort_fresh2_p[i, r_idx] = float(t0.prompt_tokens + t1.prompt_tokens + t2.prompt_tokens)

    for P in PREFIX_BUDGETS:
        feat_names: Optional[list[str]] = None
        X = np.zeros((n_items, 3, 12), dtype=np.float64)
        in_flight = np.zeros((n_items, 3), dtype=bool)
        abort_fresh2_g = f2_t1_t2_g + float(P)

        for i, item_id in enumerate(item_ids):
            ts_all = trajs_by_id[item_id]
            for s_idx, t0 in enumerate(ts_all):
                # In ROTATIONS, rot[0] == r_idx, so seed s_idx IS attempt 0 of rotation r_idx == s_idx!
                if len(t0.token_ids) > P:
                    in_flight[i, s_idx] = True
                    fdict = extract_prefix_features(t0, P, tokenizer, full_completion=False)
                    if feat_names is None:
                        feat_names = sorted(fdict.keys())
                    X[i, s_idx] = [fdict[k] for k in feat_names]
        if feat_names is None:
            results_by_prefix[str(P)] = {"prefix_tokens": P, "eligible_in_flight": 0, "total_trajectories": int(n_items * 3), "insufficient_population": True}
            continue

        # Grouped 5-fold CV strictly on active in-flight trajectories (len(ids) > P)
        oof_pf = np.full((n_items, 3), np.nan, dtype=np.float64)
        oof_pr_fresh2 = np.full((n_items, 3), np.nan, dtype=np.float64)
        oof_pg_fresh2 = np.full((n_items, 3), np.nan, dtype=np.float64)
        oof_pr_k3 = np.full((n_items, 3), np.nan, dtype=np.float64)

        for fold in range(NUM_CV_FOLDS):
            tr_idx = [i for i, iid in enumerate(item_ids) if fold_map[iid] != fold]
            va_idx = [i for i, iid in enumerate(item_ids) if fold_map[iid] == fold]

            tr_mask = in_flight[tr_idx].reshape(-1)
            va_mask = in_flight[va_idx].reshape(-1)
            if tr_mask.sum() < 15 or va_mask.sum() == 0:
                continue

            X_tr = X[tr_idx].reshape(-1, len(feat_names))[tr_mask]
            yf_tr = y_fail[tr_idx].reshape(-1)[tr_mask]
            yk3_tr = y_k3_succ[tr_idx].reshape(-1)[tr_mask]
            yf2_tr = y_fresh2_succ[tr_idx].reshape(-1)[tr_mask]

            m_fail = fit_l2_logistic(X_tr, yf_tr, l2=10.0)
            X_va_all = X[va_idx].reshape(-1, len(feat_names))
            pf_va = predict_l2_logistic(m_fail, X_va_all[va_mask])

            # Rescue given fail (both K=2 fresh after abort AND K=3 retry)
            fm = yf_tr > 0.5
            sm = yf_tr <= 0.5
            if fm.sum() >= 10:
                m_f2_resc = fit_l2_logistic(X_tr[fm], yf2_tr[fm], l2=10.0)
                pr_f2_va = predict_l2_logistic(m_f2_resc, X_va_all[va_mask])
                m_k3_resc = fit_l2_logistic(X_tr[fm], yk3_tr[fm], l2=10.0)
                pr_k3_va = predict_l2_logistic(m_k3_resc, X_va_all[va_mask])
            else:
                pr_f2_va = np.full(va_mask.sum(), float(yf2_tr[fm].mean()) if fm.any() else 0.0)
                pr_k3_va = np.full(va_mask.sum(), float(yk3_tr[fm].mean()) if fm.any() else 0.0)

            if sm.sum() >= 10:
                m_f2_regr = fit_l2_logistic(X_tr[sm], 1.0 - yf2_tr[sm], l2=10.0)
                pg_f2_va = predict_l2_logistic(m_f2_regr, X_va_all[va_mask])
            else:
                pg_f2_va = np.full(va_mask.sum(), float((1.0 - yf2_tr[sm]).mean()) if sm.any() else 0.0)

            pf_slot = np.full(len(va_idx) * 3, np.nan)
            pr_f2_slot = np.full(len(va_idx) * 3, np.nan)
            pg_f2_slot = np.full(len(va_idx) * 3, np.nan)
            pr_k3_slot = np.full(len(va_idx) * 3, np.nan)
            pf_slot[va_mask] = pf_va
            pr_f2_slot[va_mask] = pr_f2_va
            pg_f2_slot[va_mask] = pg_f2_va
            pr_k3_slot[va_mask] = pr_k3_va
            oof_pf[va_idx] = pf_slot.reshape(len(va_idx), 3)
            oof_pr_fresh2[va_idx] = pr_f2_slot.reshape(len(va_idx), 3)
            oof_pg_fresh2[va_idx] = pg_f2_slot.reshape(len(va_idx), 3)
            oof_pr_k3[va_idx] = pr_k3_slot.reshape(len(va_idx), 3)

        valid = in_flight & np.isfinite(oof_pf)
        n_eligible = int(valid.sum())
        n_total = int(n_items * 3)
        if n_eligible < 15:
            results_by_prefix[str(P)] = {"prefix_tokens": P, "eligible_in_flight": n_eligible, "total_trajectories": n_total, "insufficient_population": True}
            continue

        yf_v = y_fail[valid]
        pf_v = oof_pf[valid]
        brier_f, ece_f = compute_brier_and_ece(yf_v, pf_v)

        fail_v = valid & (y_fail > 0.5)
        n_fail_v = int(fail_v.sum())
        brier_rk3, ece_rk3 = compute_brier_and_ece(y_k3_succ[fail_v], oof_pr_k3[fail_v]) if n_fail_v >= 5 else (float("nan"), float("nan"))
        brier_rf2, ece_rf2 = compute_brier_and_ece(y_fresh2_succ[fail_v], oof_pr_fresh2[fail_v]) if n_fail_v >= 5 else (float("nan"), float("nan"))

        # Early-abort policy simulation at eta thresholds
        oof_eb_abort = oof_pf * oof_pr_fresh2 - (1.0 - oof_pf) * oof_pg_fresh2
        early_abort_points = []
        base_r_vec = ss_r.mean(axis=1)
        for eta in (0.0, 0.05, 0.10, 0.15):
            abort_dec = valid & (oof_eb_abort > eta)
            r_m = np.where(abort_dec, y_fresh2_succ, ss_r)
            s_m = np.where(abort_dec, y_fresh2_strict, ss_s)
            g_m = np.where(abort_dec, abort_fresh2_g, ss_g)
            p_m = np.where(abort_dec, abort_fresh2_p, ss_p)
            a_m = np.where(abort_dec, 3.0, 1.0)
            delta_ci = paired_bootstrap_ci(r_m.mean(axis=1), base_r_vec)
            resc = int((abort_dec & (ss_r == 0) & (y_fresh2_succ == 1)).sum())
            regr = int((abort_dec & (ss_r == 1) & (y_fresh2_succ == 0)).sum())
            early_abort_points.append(
                {
                    "eta": eta,
                    "abort_rate_overall": round(float(abort_dec.mean()), 4),
                    "abort_rate_among_eligible": round(float(abort_dec[valid].mean()), 4),
                    "relaxed_acc": round(float(r_m.mean()), 4),
                    "strict_acc": round(float(s_m.mean()), 4),
                    "delta_relaxed_pp": round(100.0 * delta_ci["mean"], 2),
                    "delta_relaxed_pp_ci95": [round(100.0 * delta_ci["ci_low"], 2), round(100.0 * delta_ci["ci_high"], 2)],
                    "rescues": resc,
                    "regressions": regr,
                    "net_rescues": resc - regr,
                    "compute_sim": simulate_compute(float(g_m.mean()), float(p_m.mean()), float(a_m.mean()), serving),
                }
            )

        results_by_prefix[str(P)] = {
            "prefix_tokens": P,
            "eligible_in_flight": n_eligible,
            "total_trajectories": n_total,
            "eligible_fraction": round(n_eligible / n_total, 4),
            "failure_prediction": {
                "base_failure_rate": round(float(yf_v.mean()), 4),
                "auroc": round(compute_auroc(yf_v, pf_v), 4),
                "pr_auc": round(compute_pr_auc(yf_v, pf_v), 4),
                "brier": round(brier_f, 4),
                "ece_10bin": round(ece_f, 4),
            },
            "rescue_given_fail_k3_retry": {
                "eligible_failing": n_fail_v,
                "base_rescue_rate": round(float(y_k3_succ[fail_v].mean()), 4) if n_fail_v else None,
                "auroc": round(compute_auroc(y_k3_succ[fail_v], oof_pr_k3[fail_v]), 4) if n_fail_v >= 5 else None,
                "pr_auc": round(compute_pr_auc(y_k3_succ[fail_v], oof_pr_k3[fail_v]), 4) if n_fail_v >= 5 else None,
                "brier": round(brier_rk3, 4) if n_fail_v >= 5 else None,
                "ece_10bin": round(ece_rk3, 4) if n_fail_v >= 5 else None,
            },
            "rescue_given_fail_early_abort_fresh2": {
                "eligible_failing": n_fail_v,
                "base_rescue_rate": round(float(y_fresh2_succ[fail_v].mean()), 4) if n_fail_v else None,
                "auroc": round(compute_auroc(y_fresh2_succ[fail_v], oof_pr_fresh2[fail_v]), 4) if n_fail_v >= 5 else None,
                "pr_auc": round(compute_pr_auc(y_fresh2_succ[fail_v], oof_pr_fresh2[fail_v]), 4) if n_fail_v >= 5 else None,
                "brier": round(brier_rf2, 4) if n_fail_v >= 5 else None,
                "ece_10bin": round(ece_rf2, 4) if n_fail_v >= 5 else None,
            },
            "early_abort_simulation": early_abort_points,
        }

    return results_by_prefix


def audit_selective_verification(
    trajs_by_id: Mapping[str, list[TrajectoryRecord]],
    suite_items: Mapping[str, Mapping[str, Any]],
    domain: str,
) -> dict[str, Any]:
    """Audit K=3 disagreements for gold-free selective controller-level Baseten verification."""
    counts = Counter()
    total_problems = len(trajs_by_id)
    disagreement_problems = 0
    verifiable_with_oracle_answer = 0
    verifiable_total = 0
    examples: list[dict[str, Any]] = []

    for item_id in sorted(trajs_by_id):
        ts = trajs_by_id[item_id]
        clusters = cluster_votes_gold_free(ts, domain)
        # Disagreement = at least 2 distinct normalized answers OR mixed valid/missing answers
        valid_count = sum(1 for t in ts if t.gold_free_norm is not None)
        is_disagreement = (len(clusters) >= 2) or (0 < valid_count < len(ts))
        if not is_disagreement:
            continue
        disagreement_problems += 1
        item = suite_items[item_id]
        prompt_text = str(item.get("problem") or item.get("question") or "")
        cand_norms = [t.gold_free_norm for t in ts if t.gold_free_norm is not None]
        cls = classify_disagreement_verifiability(prompt_text, domain, cand_norms)
        counts[cls["category"]] += 1

        any_correct = any(t.relaxed_correct for t in ts)
        clt_idx = select_majority(ts, domain, length_tiebreak=True)
        clt_correct = ts[clt_idx].relaxed_correct

        if cls["verifies_final_answer"]:
            verifiable_total += 1
            if any_correct and not clt_correct:
                verifiable_with_oracle_answer += 1
            if len(examples) < 8:
                examples.append(
                    {
                        "id": item_id,
                        "category": cls["category"],
                        "suggested_ops": cls["suggested_ops"],
                        "candidate_norms": cand_norms,
                        "any_seed_correct": any_correct,
                        "consensus_tiebreak_correct": clt_correct,
                        "prompt_excerpt": prompt_text[:180],
                    }
                )

    return {
        "domain": domain,
        "total_problems": total_problems,
        "disagreement_problems": disagreement_problems,
        "disagreement_rate": round(disagreement_problems / max(1, total_problems), 4),
        "category_counts": dict(counts),
        "answer_verifiable_count": verifiable_total,
        "answer_verifiable_share_of_disagreements": round(verifiable_total / max(1, disagreement_problems), 4),
        "answer_verifiable_share_of_all_problems": round(verifiable_total / max(1, total_problems), 4),
        "additional_rescues_possible_beyond_consensus_tiebreak": verifiable_with_oracle_answer,
        "additional_rescue_pp_ceiling": round(100.0 * verifiable_with_oracle_answer / max(1, total_problems), 2),
        "calculation_checkable_only_count": counts.get("calculation_checkable_only", 0),
        "unverifiable_fallback_count": counts.get("unverifiable_conceptual_or_proof", 0),
        "sample_verifiable_disagreements": examples,
    }


def run_audit(include_bonus: bool = True) -> dict[str, Any]:
    require_locked_math_grader()
    tokenizer = LocalGemma4Tokenizer.from_pretrained(local_files_only=True)
    dev_math_items = read_jsonl(RETENTION_SUITES_DIR / "dev_math.jsonl")
    mmlu_items = read_jsonl(RETENTION_SUITES_DIR / "mmlu_pro_non_math.jsonl")
    dm_by_id = {str(x["id"]): x for x in dev_math_items}
    mm_by_id = {str(x["id"]): x for x in mmlu_items}
    prompt_tokens_map = load_prompt_token_map()

    dm_folds = grouped_fold_assignment([str(x["id"]) for x in dev_math_items], NUM_CV_FOLDS)
    mm_folds = grouped_fold_assignment([str(x["id"]) for x in mmlu_items], NUM_CV_FOLDS)

    specs = list(PRIMARY_MODELS) + (list(BONUS_MODELS) if include_bonus else [])
    inventory: dict[str, Any] = {}
    results: dict[str, Any] = {}
    raw_vectors: dict[str, dict[str, Any]] = {}

    import time as _time
    for m_idx, spec in enumerate(specs, 1):
        _t0 = _time.perf_counter()
        inv, by_domain = load_model_trajectories(spec, dev_math_items, mmlu_items, prompt_tokens_map, tokenizer)
        inventory[spec["key"]] = inv
        model_out: dict[str, Any] = {"label": spec["label"], "primary": spec["primary"], "domains": {}}
        raw_vectors[spec["key"]] = {}
        for domain, fold_map, suite_map in (
            ("dev_math", dm_folds, dm_by_id),
            ("mmlu_pro_non_math", mm_folds, mm_by_id),
        ):
            sel = evaluate_selection_and_escalation(by_domain[domain], domain, fold_map, inv["serving"], tokenizer)
            raw_vectors[spec["key"]][domain] = sel.pop("_raw_vectors")
            # Prefix + early abort on all primary models (and bonus models for completeness)
            pref = evaluate_prefix_and_early_abort(by_domain[domain], domain, fold_map, inv["serving"], tokenizer)
            verif = audit_selective_verification(by_domain[domain], suite_map, domain)
            model_out["domains"][domain] = {
                "selection": sel,
                "prefix_recoverability": pref,
                "selective_verification": verif,
            }
        results[spec["key"]] = model_out
        print(f"[eac] {m_idx}/{len(specs)} {spec['key']} done in {_time.perf_counter() - _t0:.1f}s", flush=True)

    # Record G1 v4 seed-0 only status in inventory (cannot enter K=3 escalation)
    g1_dm = REPO_ROOT / "artifacts" / "wave_g_23" / "g1_cur1" / "seed0_scored" / "completions_dev_math.jsonl"
    if g1_dm.is_file():
        inventory["g1_v4_step75_seed0_only"] = {
            "label": "G1 v4 step-75 (seed-0 only; excluded from K=3 EAC audit)",
            "primary": False,
            "seeds_available": 1,
            "dev_math_sha256": sha256_file(g1_dm),
        }

    # Wave D post-training recoverability comparison: H3-QAT-4 minus H3-Affine-4
    post_training_recoverability: dict[str, Any] = {}
    for domain in ("dev_math", "mmlu_pro_non_math"):
        q_raw = raw_vectors["h3_qat_4"][domain]
        a_raw = raw_vectors["h3_affine_4"][domain]
        q_sel = results["h3_qat_4"]["domains"][domain]["selection"]["strategies"]
        a_sel = results["h3_affine_4"]["domains"][domain]["selection"]["strategies"]
        post_training_recoverability[domain] = {
            "single_shot_delta_pp": paired_bootstrap_ci(
                [100.0 * x for x in q_raw["single_shot_relaxed"]],
                [100.0 * x for x in a_raw["single_shot_relaxed"]],
            ),
            "consensus_tiebreak_delta_pp": paired_bootstrap_ci(
                [100.0 * x for x in q_raw["clt_relaxed"]],
                [100.0 * x for x in a_raw["clt_relaxed"]],
            ),
            "oracle_pass3_delta_pp": paired_bootstrap_ci(
                [100.0 * x for x in q_raw["oracle_relaxed"]],
                [100.0 * x for x in a_raw["oracle_relaxed"]],
            ),
            "h3_affine_consensus_uplift_pp": a_sel["consensus_length_tiebreak"]["delta_relaxed_pp"],
            "h3_qat_consensus_uplift_pp": q_sel["consensus_length_tiebreak"]["delta_relaxed_pp"],
            "h3_affine_k3_rescues_regressions": [
                a_sel["consensus_length_tiebreak"]["k3_rescues_relaxed"],
                a_sel["consensus_length_tiebreak"]["k3_regressions_relaxed"],
            ],
            "h3_qat_k3_rescues_regressions": [
                q_sel["consensus_length_tiebreak"]["k3_rescues_relaxed"],
                q_sel["consensus_length_tiebreak"]["k3_regressions_relaxed"],
            ],
        }

    # Section 4 Advancement Gate evaluation on H3-QAT-4 vs Stock BF16
    bf16_dm_ss = results["stock_bf16"]["domains"]["dev_math"]["selection"]["strategies"]["single_shot"]
    h3_dm_sel = results["h3_qat_4"]["domains"]["dev_math"]["selection"]
    h3_dm_ss = h3_dm_sel["strategies"]["single_shot"]
    h3_dm_ll = h3_dm_sel["strategies"]["length_loop_gated_oof"]
    h3_dm_rec = h3_dm_sel["strategies"]["recoverability_aware_retry_oof"]
    h3_dm_clt = h3_dm_sel["strategies"]["consensus_length_tiebreak"]
    h3_dm_ver = results["h3_qat_4"]["domains"]["dev_math"]["selective_verification"]

    # Pick the best adaptive policy on dev_math (among OOF length_loop and OOF recoverability)
    best_ada_key = (
        "length_loop_gated_oof"
        if h3_dm_ll["delta_relaxed_pp"] >= h3_dm_rec["delta_relaxed_pp"]
        else "recoverability_aware_retry_oof"
    )
    best_ada = h3_dm_sel["strategies"][best_ada_key]
    best_ada_vec = raw_vectors["h3_qat_4"]["dev_math"]["ll_oof_relaxed" if best_ada_key == "length_loop_gated_oof" else "rec_oof_relaxed"]
    h3_ada_vs_bf16_ci = paired_bootstrap_ci(
        [100.0 * x for x in best_ada_vec],
        [100.0 * x for x in raw_vectors["stock_bf16"]["dev_math"]["single_shot_relaxed"]],
    )

    # Also evaluate MMLU-Pro gap recovery
    bf16_mm_ss = results["stock_bf16"]["domains"]["mmlu_pro_non_math"]["selection"]["strategies"]["single_shot"]
    h3_mm_sel = results["h3_qat_4"]["domains"]["mmlu_pro_non_math"]["selection"]["strategies"]
    h3_mm_clt_vs_bf16 = paired_bootstrap_ci(
        [100.0 * x for x in raw_vectors["h3_qat_4"]["mmlu_pro_non_math"]["clt_strict"]],
        [100.0 * x for x in raw_vectors["stock_bf16"]["mmlu_pro_non_math"]["single_shot_strict"]],
    )

    gate1_pass = best_ada["delta_relaxed_pp"] >= 4.0 or h3_dm_clt["delta_relaxed_pp"] >= 4.0
    gate2_pass = best_ada["vs_matched_compute_random_relaxed_pp"] > 0.0
    bf16_gpu_s = bf16_dm_ss["compute_sim"]["gpu_seconds_per_problem_c32"]
    ada_gpu_s = best_ada["compute_sim"]["gpu_seconds_per_problem_c32"]
    gate3_pass = (best_ada["relaxed_acc"] >= bf16_dm_ss["relaxed_acc"] - 0.005) and (ada_gpu_s <= bf16_gpu_s)
    gate4_pass = h3_dm_ver["answer_verifiable_count"] >= 10

    advancement_gates = {
        "best_adaptive_policy": best_ada_key,
        "gate1_net_relaxed_math_ge_4pp": {
            "passed": bool(gate1_pass),
            "best_adaptive_delta_pp": best_ada["delta_relaxed_pp"],
            "best_adaptive_delta_ci95": best_ada["delta_relaxed_pp_ci95"],
            "k3_consensus_tiebreak_delta_pp": h3_dm_clt["delta_relaxed_pp"],
            "k3_consensus_tiebreak_delta_ci95": h3_dm_clt["delta_relaxed_pp_ci95"],
            "target_pp": 4.0,
        },
        "gate2_adaptive_beats_random_at_matched_compute": {
            "passed": bool(gate2_pass),
            "best_adaptive_vs_matched_compute_random_pp": best_ada["vs_matched_compute_random_relaxed_pp"],
            "best_adaptive_vs_matched_compute_random_ci95": best_ada["vs_matched_compute_random_relaxed_ci95"],
            "best_adaptive_vs_matched_rate_random_pp": best_ada["vs_matched_rate_random_relaxed_pp"],
            "length_loop_vs_matched_compute_random_pp": h3_dm_ll["vs_matched_compute_random_relaxed_pp"],
            "recoverability_vs_matched_compute_random_pp": h3_dm_rec["vs_matched_compute_random_relaxed_pp"],
        },
        "gate3_plausible_bf16_acc_at_le_gpu_seconds": {
            "passed": bool(gate3_pass),
            "h3_adaptive_relaxed_acc": best_ada["relaxed_acc"],
            "stock_bf16_single_shot_relaxed_acc": bf16_dm_ss["relaxed_acc"],
            "h3_adaptive_minus_bf16_pp": round(h3_ada_vs_bf16_ci["mean"], 2),
            "h3_adaptive_minus_bf16_ci95": [round(h3_ada_vs_bf16_ci["ci_low"], 2), round(h3_ada_vs_bf16_ci["ci_high"], 2)],
            "h3_adaptive_gpu_s_c32": ada_gpu_s,
            "stock_bf16_single_shot_gpu_s_c32": bf16_gpu_s,
            "gpu_s_ratio_h3_ada_to_bf16": round(ada_gpu_s / bf16_gpu_s, 3),
            "h3_k3_clt_relaxed_acc": h3_dm_clt["relaxed_acc"],
            "h3_k3_clt_gpu_s_c32": h3_dm_clt["compute_sim"]["gpu_seconds_per_problem_c32"],
            "simulation_label": "OFFLINE_SIMULATION",
        },
        "gate4_meaningful_verifiable_disagreements": {
            "passed": bool(gate4_pass),
            "answer_verifiable_count": h3_dm_ver["answer_verifiable_count"],
            "disagreement_problems": h3_dm_ver["disagreement_problems"],
            "additional_rescues_beyond_consensus_tiebreak": h3_dm_ver["additional_rescues_possible_beyond_consensus_tiebreak"],
            "additional_rescue_pp_ceiling": h3_dm_ver["additional_rescue_pp_ceiling"],
        },
        "mmlu_pro_gap_recovery": {
            "stock_bf16_single_shot": bf16_mm_ss["strict_acc"],
            "h3_single_shot": h3_mm_sel["single_shot"]["strict_acc"],
            "h3_adaptive_ll_oof": h3_mm_sel["length_loop_gated_oof"]["strict_acc"],
            "h3_k3_consensus_tiebreak": h3_mm_sel["consensus_length_tiebreak"]["strict_acc"],
            "h3_k3_minus_bf16_pp": round(h3_mm_clt_vs_bf16["mean"], 2),
            "h3_k3_minus_bf16_ci95": [round(h3_mm_clt_vs_bf16["ci_low"], 2), round(h3_mm_clt_vs_bf16["ci_high"], 2)],
            "gap_closed_fraction_k3": round(
                (h3_mm_sel["consensus_length_tiebreak"]["strict_acc"] - h3_mm_sel["single_shot"]["strict_acc"])
                / max(1e-9, bf16_mm_ss["strict_acc"] - h3_mm_sel["single_shot"]["strict_acc"]),
                3,
            ),
        },
        "all_four_gates_passed": bool(gate1_pass and gate2_pass and gate3_pass and gate4_pass),
    }

    return {
        "schema_version": "eac_offline_audit_v1",
        "simulation_disclosure": (
            "All multi-attempt compute frontiers are OFFLINE_SIMULATION derived from archived 3-seed #22F/#23F "
            "trajectories and measured RTX PRO 6000 serving telemetry. Every generated token, aborted prefix token, "
            "and repeated prompt prefill is charged; parallel branches are never free. Thresholds and recoverability "
            "models use strictly grouped 5-fold problem-level CV shared across all models, with zero gold-answer "
            "access during selection, voting, or disagreement classification."
        ),
        "tokenizer": "LocalGemma4Tokenizer (exact google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c token IDs)",
        "primary_trajectories_count": len(PRIMARY_MODELS) * 3 * (len(dev_math_items) + len(mmlu_items)),
        "total_trajectories_count": len(specs) * 3 * (len(dev_math_items) + len(mmlu_items)),
        "inventory": inventory,
        "models": results,
        "post_training_recoverability_h3_qat_minus_affine": post_training_recoverability,
        "advancement_gates": advancement_gates,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Offline EAC Feasibility Audit ($0 CPU-only).")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "logs" / "eac" / "w2_eac_offline_audit.json")
    parser.add_argument("--primary-only", action="store_true")
    args = parser.parse_args(argv)

    report = run_audit(include_bonus=not args.primary_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    gates = report["advancement_gates"]
    print(f"Wrote {args.out} ({report['total_trajectories_count']} trajectories)")
    print("Advancement gates:", json.dumps(gates, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
