"""Blinded behavioral error-classification pilot over archived EdgeThink trajectories via Baseten Model APIs.

Strictly OFFLINE evaluation auditing (ZERO test-time cloud LLM calls; ZERO training targets; ZERO sealed
``reference/`` access; ZERO private coding-agent trajectories transmitted).

Dry-run by default; pass ``--launch --cap-usd 2.20`` to execute the authorized blinded N=200 pilot:
  - 140 paired dev_math trajectories (20 stratified prompts x 7 archived models incl. G0 v5 and G1 v4)
  - 60 paired validation_160_v2 trajectories (30 stratified prompts x H3-QAT-4 vs G0 v5)
  - Primary annotator (N=200): deepseek-ai/DeepSeek-V4.1-Flash ($0.30 / $1.20 per Mtok)
  - Independent cross-judge (N=50): deepseek-ai/DeepSeek-V4-Pro-0813 ($1.32 / $3.96 per Mtok)
  - Clean blinded human-validation packet (N=30): artifacts/mechanistic_audit/human_check_30.jsonl
    (random IDs only; strictly ZERO model names, hashes, gold answers/scores, or LLM labels).

Usage:
    python scripts/edgethink/mechanistic_error_audit.py --dry-run
    python scripts/edgethink/mechanistic_error_audit.py --launch --cap-usd 2.20
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import secrets
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evaluation.parsing import answers_match, extract_boxed_answer  # noqa: E402
from wave_g_teacher import (  # noqa: E402
    Budget,
    CHEAP_MODEL,
    INFERENCE_URL,
    PRICES_USD_PER_MTOK,
    PRO_MODEL,
    cost_from_usage,
    parse_message,
    post_with_requests,
    require_key,
    scrub,
)
from wave_g_verify import verify_answer_v2  # noqa: E402

# ---------------------------------------------------------------------------
# Constants, Taxonomy & Allowed Non-Sealed Sources
# ---------------------------------------------------------------------------

TAXONOMY: tuple[str, ...] = (
    "valid_reasoning",
    "arithmetic_slip",
    "algebraic_manipulation",
    "setup_misread",
    "logic_leap",
    "loop_degeneration",
    "premature_abandonment",
    "format_box_failure",
)
TAXONOMY_SET = frozenset(TAXONOMY)
UNCLASSIFIABLE_LABEL = "unclassifiable"

# Extra verified cheap Baseten pricing for full-archive scaling projection (baseten_preflight.json)
V4_FLASH_0731_MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
SCALING_PRICES_USD_PER_MTOK: dict[str, dict[str, float]] = {
    **PRICES_USD_PER_MTOK,
    V4_FLASH_0731_MODEL: {"input": 0.13, "output": 0.26},
}

# Approved non-sealed sources (verified against docs/WAVE_G_CURATED_SOURCE_ELIGIBILITY.md)
ALLOWED_EXTERNAL_SOURCES = frozenset({
    "deepscaler_dev_math",
    "openr1_math",
    "nemotron_science_mcq",
    "nemotron_science_rqa",
})

SEVEN_MODELS_DEV_MATH: tuple[tuple[str, str], ...] = (
    ("stock_bf16", "artifacts/deploy_22f/stock_bf16_seed0/completions_dev_math.jsonl"),
    ("google_w4_qat", "artifacts/deploy_22f/google_qat_w4a16_seed0/completions_dev_math.jsonl"),
    ("trained_w4_4", "artifacts/deploy_22f/conv_w4_marlin_ple_int4_seed0/completions_dev_math.jsonl"),
    ("h3_affine_4", "artifacts/deploy_22f/conv_w4_h3_affine_ple_int4_seed0/completions_dev_math.jsonl"),
    ("h3_qat_4", "artifacts/deploy_22f/h3_qat_ple_int4_seed0/completions_dev_math.jsonl"),
    ("g0_v5", "artifacts/wave_g_23/g0_cur1/seed0_scored/completions_dev_math.jsonl"),
    ("g1_v4", "artifacts/wave_g_23/g1_cur1/seed0_scored/completions_dev_math.jsonl"),
)

TWO_MODELS_VAL160: tuple[tuple[str, str], ...] = (
    ("h3_qat_4", "artifacts/wave_g_23/incumbent/validation_160_v2/validation_160_v2.completions.jsonl"),
    ("g0_v5", "artifacts/wave_g_23/g0_cur1/validation_160_v2/validation_160_v2.completions.jsonl"),
)

DEV_MATH_ITEMS_PATH = REPO_ROOT / "artifacts" / "retention_suites" / "dev_math.jsonl"
VAL160_ITEMS_PATH = REPO_ROOT / "artifacts" / "wave_g2" / "validation_160_v2.jsonl"
DEFAULT_LOG_DIR = REPO_ROOT / "logs" / "mechanistic_audit"
DEFAULT_HUMAN_PACKET = REPO_ROOT / "artifacts" / "mechanistic_audit" / "human_check_30.jsonl"

DEFAULT_SEED = 20261209
DEFAULT_CAP_USD = 2.20
DEFAULT_MAX_TOKENS = 2048
MAX_TRAJECTORY_CHARS = 16000
MAX_CONCURRENCY = 6

SYSTEM_PROMPT = """You are an independent, blinded mathematical and scientific reasoning auditor.
You are shown a problem statement and ONE anonymized solution trajectory from an unspecified model.
You do NOT know the model identity or any external score. Classify the trajectory's behavioral reasoning outcome into EXACTLY ONE primary category from this 8-class taxonomy:

1. "valid_reasoning": The derivation is mathematically/scientifically sound, completes the reasoning, and states a valid, well-formatted final answer.
2. "arithmetic_slip": Problem setup and algebraic method are valid, but a concrete numerical, sign, fraction, or arithmetic computation mistake occurs.
3. "algebraic_manipulation": Error in symbolic algebra, factoring, substitution, calculus, equation solving, matrix algebra, or unit conversion.
4. "setup_misread": Misreads problem constraints/conditions/units or formulates the wrong mathematical or physical model at the start.
5. "logic_leap": Unjustified logical jump, invalid theorem/assumption, missing casework, hand-waved guess, or non-sequitur conclusion.
6. "loop_degeneration": Repetitive cycling, restarting the same derivation repeatedly, or degenerate text/thought repetition that stalls progress.
7. "premature_abandonment": Gives up early, stops mid-derivation (including length truncation before reaching a justified final answer), or guesses without deriving.
8. "format_box_failure": Reasoning reaches a valid conclusion/answer, but fails to output the final answer cleanly (missing/malformed \\boxed{}, contradictory final line, or answer trapped inside unclosed thought tags).

Respond ONLY with a valid JSON object matching this exact schema (no markdown fences, no extra text):
{
  "label": "<one of the 8 exact category strings above>",
  "secondary_label": "<optional secondary category from the 8 strings, or null>",
  "ambiguous": <true or false>,
  "confidence": "<high | medium | low>",
  "first_error_stage": "<setup | early_derivation | mid_derivation | late_derivation | final_answer | null>",
  "first_error_quote": "<verbatim 15-80 character substring from the trajectory where the FIRST decisive error begins, or null if valid_reasoning>",
  "rationale": "<concise <= 60-word factual justification>"
}
Keep internal thinking concise (<= 500 words) so the JSON output is never truncated."""


# ---------------------------------------------------------------------------
# Pre-transmission gate & sanitization checks
# ---------------------------------------------------------------------------


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_pretransmission_gate(
    *,
    source_paths: Sequence[Path],
    item_sources: Sequence[str],
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Enforce mandatory pre-transmission legal/isolation guard before any external API call."""
    sealed_dir = (repo_root / "reference").resolve()
    violations: list[str] = []

    for sp in source_paths:
        resolved = sp.resolve()
        try:
            resolved.relative_to(sealed_dir)
            violations.append(f"sealed reference path forbidden: {resolved}")
        except ValueError:
            pass
        low = str(resolved).lower()
        if "quarantine" in low or "trajector" in low or "transcript" in low:
            violations.append(f"quarantined or private-session path forbidden: {resolved}")
        if not resolved.is_file():
            violations.append(f"missing source file: {resolved}")

    source_counts = Counter(item_sources)
    disallowed_sources = sorted(set(source_counts) - ALLOWED_EXTERNAL_SOURCES)
    if disallowed_sources:
        violations.append(f"unapproved external-transmission sources: {disallowed_sources}")

    gate = {
        "checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "passed": len(violations) == 0,
        "violations": violations,
        "baseten_data_use_terms": {
            "provider": "Baseten Model APIs (https://inference.baseten.co/v1)",
            "zero_data_retention_synchronous": True,
            "no_training_on_customer_data": True,
            "metadata_retention_days": 92,
            "verified_date": "2026-12-09",
            "policy_basis": "Baseten Terms, Privacy Policy & Security Practices (Zero Data Retention for synchronous Model APIs; Customer Content never used for model training).",
        },
        "source_permissions": {
            "deepscaler_dev_math": "agentica-org/DeepScaleR-Preview-Dataset (MIT card; non-sealed dev_math split; owner-approved consistent rights standard; 0 sealed items)",
            "nemotron_science_mcq": "nvidia/Nemotron-Science-v1 (CC BY 4.0; already transmitted to Baseten during Wave G under owner approval)",
            "nemotron_science_rqa": "nvidia/Nemotron-Science-v1 (CC BY 4.0; already transmitted to Baseten during Wave G under owner approval)",
            "openr1_math": "open-r1/OpenR1-Math-220k (Apache-2.0 compilation; NuminaMath-1.5 problem statements owner-accepted; 0 quarantined human solutions)",
        },
        "source_item_counts": dict(source_counts),
        "sealed_reference_excluded": True,
        "quarantined_numinamath_solutions_excluded": True,
        "private_coding_agent_trajectories_excluded": True,
        "gold_answers_and_scores_stripped": True,
        "model_identities_and_hashes_stripped": True,
    }
    if violations:
        raise RuntimeError(f"Pre-transmission gate FAILED: {violations}")
    return gate


def assert_blind_payload_clean(
    payload: Mapping[str, Any],
    *,
    forbidden_model_tags: Sequence[str] = (
        "h3_qat_4", "h3-qat-4", "g0_v5", "g1_v4", "stock_bf16", "google_w4_qat",
        "h3_affine_4", "trained_w4_4", "83f8829e", "85c3304d", "3c62e958",
    ),
) -> None:
    """Assert no model identity, checkpoint hash, or gold score metadata leaks into an API payload."""
    serialized = json.dumps(payload, ensure_ascii=False).lower()
    for tag in forbidden_model_tags:
        if tag.lower() in serialized:
            raise RuntimeError(f"Blinding violation: forbidden identifier {tag!r} found in API payload")
    for bad_key in ("gold", "gold_correct", "model_id", "checkpoint_sha256", "strict_correct"):
        if f'"{bad_key}"' in serialized:
            raise RuntimeError(f"Blinding violation: forbidden key {bad_key!r} found in API payload")


# ---------------------------------------------------------------------------
# Stratified Blinded Pilot Construction (N=200: 140 dev_math + 60 val160_v2)
# ---------------------------------------------------------------------------


def _grade_dev_math_strict(text: str, gold: str) -> bool:
    visible = text.split("<channel|>")[-1] if "<channel|>" in text else text
    boxed = extract_boxed_answer(visible)
    if boxed is None:
        return False
    try:
        return bool(answers_match(boxed, gold))
    except Exception:
        return False


def _prepare_trajectory_for_audit(text: str, max_chars: int = MAX_TRAJECTORY_CHARS) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    half = max_chars // 2
    marker = "\n\n[... MIDDLE SECTION OMITTED FOR AUDIT LENGTH CAP ...]\n\n"
    return text[:half] + marker + text[-half:], True


def build_blinded_pilot_items(
    *,
    seed: int = DEFAULT_SEED,
    n_dev_math_prompts: int = 20,
    n_val160_prompts: int = 30,
    dev_math_path: Path = DEV_MATH_ITEMS_PATH,
    val160_path: Path = VAL160_ITEMS_PATH,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Path]]:
    """Build deterministic stratified N=200 blinded sample + private key.

    Returns ``(blinded_items, private_key_rows, source_paths)``.
    ``blinded_items`` contain ONLY blind_id, suite, problem, trajectory_for_audit, trajectory_truncated_for_audit,
    and num_tokens (ZERO model names, hashes, gold answers, or scores).
    """
    rng = random.Random(seed)
    source_paths: list[Path] = [dev_math_path, val160_path]

    # --- 1. Load dev_math (20 stratified prompts x 7 models = 140 trajectories) ---
    dm_items = {r["id"]: r for r in _load_jsonl(dev_math_path)}
    dm_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for model_id, rel in SEVEN_MODELS_DEV_MATH:
        fp = repo_root / rel
        source_paths.append(fp)
        dm_by_model[model_id] = {r["id"]: r for r in _load_jsonl(fp)}

    # Stratify dev_math prompts across discordant, shared-failure/truncation, and shared-success buckets
    dm_discordant: list[str] = []
    dm_all_wrong: list[str] = []
    dm_all_right: list[str] = []
    dm_scores: dict[tuple[str, str], bool] = {}

    for pid in sorted(dm_items):
        gold = str(dm_items[pid]["answer"])
        model_ok = []
        for model_id, _ in SEVEN_MODELS_DEV_MATH:
            ok = _grade_dev_math_strict(dm_by_model[model_id][pid]["text"], gold)
            dm_scores[(pid, model_id)] = ok
            model_ok.append(ok)
        n_ok = sum(model_ok)
        if 0 < n_ok < len(SEVEN_MODELS_DEV_MATH):
            dm_discordant.append(pid)
        elif n_ok == 0:
            dm_all_wrong.append(pid)
        else:
            dm_all_right.append(pid)

    rng.shuffle(dm_discordant)
    rng.shuffle(dm_all_wrong)
    rng.shuffle(dm_all_right)

    # Target: 12 discordant + 5 all-wrong + 3 all-right = 20 prompts (rich error + valid coverage)
    take_disc = min(12, len(dm_discordant))
    take_wrong = min(5, len(dm_all_wrong))
    take_right = min(n_dev_math_prompts - take_disc - take_wrong, len(dm_all_right))
    selected_dm = dm_discordant[:take_disc] + dm_all_wrong[:take_wrong] + dm_all_right[:take_right]
    # Backfill if any bucket was smaller
    if len(selected_dm) < n_dev_math_prompts:
        rem = [p for p in (dm_discordant[take_disc:] + dm_all_wrong[take_wrong:] + dm_all_right[take_right:])]
        selected_dm += rem[: n_dev_math_prompts - len(selected_dm)]

    # --- 2. Load validation_160_v2 (30 stratified prompts x 2 models = 60 trajectories) ---
    v160_items = {r["id"]: r for r in _load_jsonl(val160_path)}
    v160_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for model_id, rel in TWO_MODELS_VAL160:
        fp = repo_root / rel
        source_paths.append(fp)
        v160_by_model[model_id] = {r["id"]: r for r in _load_jsonl(fp)}

    v160_scores: dict[tuple[str, str], bool] = {}
    v160_buckets: dict[tuple[str, str], list[str]] = defaultdict(list)
    for pid in sorted(v160_items):
        item = v160_items[pid]
        stratum = "math" if item.get("stratum") == "math" or item.get("domain") == "math" else "stem"
        ok_h3 = bool(verify_answer_v2(item, v160_by_model["h3_qat_4"][pid]["text"]).get("correct"))
        ok_g0 = bool(verify_answer_v2(item, v160_by_model["g0_v5"][pid]["text"]).get("correct"))
        v160_scores[(pid, "h3_qat_4")] = ok_h3
        v160_scores[(pid, "g0_v5")] = ok_g0
        outcome = "discordant" if ok_h3 != ok_g0 else ("both_wrong" if not ok_h3 else "both_right")
        v160_buckets[(stratum, outcome)].append(pid)

    selected_v160: list[str] = []
    # 15 math + 15 STEM; prioritize discordant (up to 7), both_wrong (5), both_right (3) per stratum
    for stratum in ("math", "stem"):
        target = n_val160_prompts // 2
        disc = list(v160_buckets[(stratum, "discordant")])
        wrong = list(v160_buckets[(stratum, "both_wrong")])
        right = list(v160_buckets[(stratum, "both_right")])
        rng.shuffle(disc)
        rng.shuffle(wrong)
        rng.shuffle(right)
        chosen = disc[:7] + wrong[:5] + right[:3]
        if len(chosen) < target:
            leftover = disc[7:] + wrong[5:] + right[3:]
            chosen += leftover[: target - len(chosen)]
        selected_v160.extend(chosen[:target])

    # --- 3. Assemble raw pairs, assign opaque random IDs, and shuffle ---
    combined: list[tuple[dict[str, Any], dict[str, Any]]] = []
    used_ids: set[str] = set()

    def _new_blind_id() -> str:
        while True:
            bid = f"blind_{rng.getrandbits(48):012x}"
            if bid not in used_ids:
                used_ids.add(bid)
                return bid

    for pid in selected_dm:
        item = dm_items[pid]
        for model_id, _ in SEVEN_MODELS_DEV_MATH:
            comp = dm_by_model[model_id][pid]
            bid = _new_blind_id()
            audit_text, was_trunc = _prepare_trajectory_for_audit(comp["text"])
            blind_rec = {
                "blind_id": bid,
                "suite": "dev_math",
                "problem": item["problem"],
                "trajectory": audit_text,
                "trajectory_truncated_for_audit": was_trunc,
                "raw_num_tokens": int(comp.get("num_tokens") or 0),
                "raw_truncated_flag": bool(comp.get("truncated", False)),
            }
            key_rec = {
                "blind_id": bid,
                "suite": "dev_math",
                "prompt_id": pid,
                "source": "deepscaler_dev_math",
                "domain": "math",
                "model_id": model_id,
                "seed": 0,
                "gold_strict_correct": dm_scores[(pid, model_id)],
                "raw_num_tokens": int(comp.get("num_tokens") or 0),
                "raw_truncated_flag": bool(comp.get("truncated", False)),
                "trajectory_sha256": _sha256_text(comp["text"]),
            }
            combined.append((blind_rec, key_rec))

    for pid in selected_v160:
        item = v160_items[pid]
        for model_id, _ in TWO_MODELS_VAL160:
            comp = v160_by_model[model_id][pid]
            bid = _new_blind_id()
            audit_text, was_trunc = _prepare_trajectory_for_audit(comp["text"])
            blind_rec = {
                "blind_id": bid,
                "suite": "validation_160_v2",
                "problem": item["problem"],
                "trajectory": audit_text,
                "trajectory_truncated_for_audit": was_trunc,
                "raw_num_tokens": int(comp.get("num_tokens") or 0),
                "raw_truncated_flag": bool(comp.get("truncated", False)),
            }
            key_rec = {
                "blind_id": bid,
                "suite": "validation_160_v2",
                "prompt_id": pid,
                "source": str(item.get("source") or "unknown"),
                "domain": str(item.get("domain") or "unknown"),
                "model_id": model_id,
                "seed": 0,
                "gold_strict_correct": v160_scores[(pid, model_id)],
                "raw_num_tokens": int(comp.get("num_tokens") or 0),
                "raw_truncated_flag": bool(comp.get("truncated", False)),
                "trajectory_sha256": _sha256_text(comp["text"]),
            }
            combined.append((blind_rec, key_rec))

    rng.shuffle(combined)
    blinded_items = [pair[0] for pair in combined]
    key_rows = [pair[1] for pair in combined]
    return blinded_items, key_rows, source_paths


# ---------------------------------------------------------------------------
# LLM Judging, JSON Parsing & First-Error Token Position Grounding
# ---------------------------------------------------------------------------


def build_judge_messages(item: Mapping[str, Any]) -> list[dict[str, str]]:
    user_content = (
        f"Audit ID: {item['blind_id']}\n"
        f"Trajectory length: {item['raw_num_tokens']} tokens "
        f"(engine_truncated={item['raw_truncated_flag']})\n\n"
        f"### Problem\n{item['problem']}\n\n"
        f"### Anonymized Model Trajectory\n{item['trajectory']}\n\n"
        "Return ONLY the JSON object specified in the system instructions."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_judge_json(content: str, reasoning: str = "") -> dict[str, Any]:
    """Robustly parse JSON annotation from content (or fallback brace block); never fabricates labels."""
    candidates = [content.strip()]
    # Strip markdown code fences if present
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", content, flags=re.DOTALL | re.IGNORECASE)
    candidates.extend(fenced)
    # Extract outermost {...}
    m = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if m:
        candidates.append(m.group(0))
    if not content.strip() and reasoning:
        m2 = re.search(r"\{[^{}]*\"label\"[^{}]*\}", reasoning, flags=re.DOTALL)
        if m2:
            candidates.append(m2.group(0))

    parsed: Optional[dict[str, Any]] = None
    for cand in candidates:
        if not cand:
            continue
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "label" in obj:
                parsed = obj
                break
        except Exception:
            continue

    if parsed is None:
        return {
            "parse_ok": False,
            "label": UNCLASSIFIABLE_LABEL,
            "secondary_label": None,
            "ambiguous": True,
            "confidence": "low",
            "first_error_stage": None,
            "first_error_quote": None,
            "rationale": f"JSON parse failed (content_len={len(content)})",
        }

    raw_label = str(parsed.get("label") or "").strip().lower()
    label = raw_label if raw_label in TAXONOMY_SET else UNCLASSIFIABLE_LABEL
    raw_sec = parsed.get("secondary_label")
    sec_label = str(raw_sec).strip().lower() if isinstance(raw_sec, str) and raw_sec.strip() else None
    if sec_label not in TAXONOMY_SET:
        sec_label = None
    conf = str(parsed.get("confidence") or "medium").strip().lower()
    if conf not in ("high", "medium", "low"):
        conf = "medium"
    stage = parsed.get("first_error_stage")
    if stage is not None:
        stage = str(stage).strip().lower()
        if stage not in ("setup", "early_derivation", "mid_derivation", "late_derivation", "final_answer"):
            stage = None
    quote = parsed.get("first_error_quote")
    quote_str = str(quote).strip() if isinstance(quote, str) and quote.strip() else None
    return {
        "parse_ok": label != UNCLASSIFIABLE_LABEL,
        "label": label,
        "secondary_label": sec_label,
        "ambiguous": bool(parsed.get("ambiguous", False)) or (label == UNCLASSIFIABLE_LABEL),
        "confidence": conf,
        "first_error_stage": stage if label != "valid_reasoning" else None,
        "first_error_quote": quote_str if label != "valid_reasoning" else None,
        "rationale": str(parsed.get("rationale") or "")[:500],
    }


def locate_first_error_token_position(
    trajectory: str,
    raw_num_tokens: int,
    first_error_quote: Optional[str],
    first_error_stage: Optional[str],
) -> dict[str, Any]:
    """Map a verbatim first_error_quote to approximate character and token offset in the trajectory."""
    if not trajectory or not raw_num_tokens:
        return {"matched": False, "char_offset": None, "est_token_pos": None, "frac": None}
    n_chars = len(trajectory)
    if first_error_quote:
        q = first_error_quote.strip()
        idx = trajectory.find(q)
        if idx < 0 and len(q) >= 12:
            idx = trajectory.lower().find(q.lower())
        if idx < 0 and len(q) >= 24:
            # Try 24-char prefix of quote
            idx = trajectory.lower().find(q[:24].lower())
        if idx >= 0:
            frac = idx / max(n_chars, 1)
            return {
                "matched": True,
                "match_method": "quote_substring",
                "char_offset": idx,
                "est_token_pos": int(round(frac * raw_num_tokens)),
                "frac": round(frac, 4),
            }
    stage_fracs = {
        "setup": 0.08,
        "early_derivation": 0.25,
        "mid_derivation": 0.50,
        "late_derivation": 0.78,
        "final_answer": 0.94,
    }
    if first_error_stage in stage_fracs:
        frac = stage_fracs[first_error_stage]
        return {
            "matched": False,
            "match_method": "stage_fallback",
            "char_offset": int(round(frac * n_chars)),
            "est_token_pos": int(round(frac * raw_num_tokens)),
            "frac": frac,
        }
    return {"matched": False, "match_method": "none", "char_offset": None, "est_token_pos": None, "frac": None}


def annotate_one(
    item: Mapping[str, Any],
    *,
    model: str,
    budget: Budget,
    max_tokens: int,
    headers: dict[str, str],
    post_fn: Callable[..., tuple[int, dict[str, Any]]] = post_with_requests,
) -> dict[str, Any]:
    messages = build_judge_messages(item)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    assert_blind_payload_clean(payload)

    # Conservative token upper bound (1 token per ~2.5 UTF-8 bytes is conservative for English/LaTeX; use /2.0)
    prompt_bytes = sum(len(m["content"].encode("utf-8")) for m in messages)
    est_max_prompt_tok = int(prompt_bytes / 2.0) + 128
    price = PRICES_USD_PER_MTOK[model]
    reserve_usd = (est_max_prompt_tok * price["input"] + max_tokens * price["output"]) / 1e6

    if not budget.reserve(reserve_usd):
        return {
            "blind_id": item["blind_id"],
            "judge_model": model,
            "skipped_budget": True,
            "http_status": None,
            "cost_usd": 0.0,
            "usage": {},
            "parsed": {
                "parse_ok": False,
                "label": UNCLASSIFIABLE_LABEL,
                "secondary_label": None,
                "ambiguous": True,
                "confidence": "low",
                "first_error_stage": None,
                "first_error_quote": None,
                "rationale": "skipped due to budget cap",
            },
            "error_location": {"matched": False, "char_offset": None, "est_token_pos": None, "frac": None},
        }

    t0 = time.monotonic()
    actual_cost = reserve_usd
    http_status = 0
    body: dict[str, Any] = {}
    try:
        http_status, body = post_fn(f"{INFERENCE_URL}/chat/completions", headers, payload, timeout=180.0)
        usage = body.get("usage") or {}
        if http_status == 200 and usage:
            actual_cost = cost_from_usage(model, usage)
        elif http_status in (400, 401, 403, 404, 422):
            actual_cost = 0.0
    except Exception as exc:  # noqa: BLE001
        body = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    finally:
        budget.settle(reserve_usd, actual_cost)

    elapsed = round(time.monotonic() - t0, 3)
    choice = (body.get("choices") or [{}])[0] if isinstance(body, dict) else {}
    msg = choice.get("message") or {}
    reasoning, content = parse_message(msg)
    parsed = parse_judge_json(content, reasoning) if http_status == 200 else {
        "parse_ok": False,
        "label": UNCLASSIFIABLE_LABEL,
        "secondary_label": None,
        "ambiguous": True,
        "confidence": "low",
        "first_error_stage": None,
        "first_error_quote": None,
        "rationale": f"HTTP {http_status}: {str(body)[:200]}",
    }
    err_loc = locate_first_error_token_position(
        item["trajectory"],
        int(item["raw_num_tokens"]),
        parsed.get("first_error_quote"),
        parsed.get("first_error_stage"),
    )
    return {
        "blind_id": item["blind_id"],
        "judge_model": model,
        "skipped_budget": False,
        "http_status": http_status,
        "finish_reason": choice.get("finish_reason"),
        "elapsed_s": elapsed,
        "usage": body.get("usage") or {},
        "cost_usd": round(actual_cost, 6),
        "parsed": parsed,
        "error_location": err_loc,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
    }


# ---------------------------------------------------------------------------
# Inter-Rater Agreement: Overall Cohen's Kappa, Class-Specific Metrics, Confusion
# ---------------------------------------------------------------------------


def cohens_kappa(y1: Sequence[str], y2: Sequence[str], labels: Sequence[str]) -> float:
    n = len(y1)
    if n == 0 or n != len(y2):
        return 0.0
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    pe = sum((c1[k] / n) * (c2[k] / n) for k in set(labels) | set(c1) | set(c2))
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def compute_agreement_metrics(
    y_flash: Sequence[str],
    y_pro: Sequence[str],
    *,
    bootstrap_resamples: int = 2000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    assert len(y_flash) == len(y_pro)
    n = len(y_flash)
    all_labels = list(TAXONOMY) + ([UNCLASSIFIABLE_LABEL] if (UNCLASSIFIABLE_LABEL in y_flash or UNCLASSIFIABLE_LABEL in y_pro) else [])

    raw_agree = sum(1 for a, b in zip(y_flash, y_pro) if a == b) / max(n, 1)
    kappa = cohens_kappa(y_flash, y_pro, all_labels)

    # Bootstrap 95% CI on overall Cohen's kappa and raw agreement
    rng = random.Random(seed)
    k_boot: list[float] = []
    a_boot: list[float] = []
    if n > 1:
        for _ in range(bootstrap_resamples):
            idxs = [rng.randrange(n) for _ in range(n)]
            b1 = [y_flash[i] for i in idxs]
            b2 = [y_pro[i] for i in idxs]
            k_boot.append(cohens_kappa(b1, b2, all_labels))
            a_boot.append(sum(1 for a, b in zip(b1, b2) if a == b) / n)
        k_boot.sort()
        a_boot.sort()
        k_ci = [round(k_boot[int(0.025 * len(k_boot))], 4), round(k_boot[int(0.975 * len(k_boot))], 4)]
        a_ci = [round(a_boot[int(0.025 * len(a_boot))], 4), round(a_boot[int(0.975 * len(a_boot))], 4)]
    else:
        k_ci = [round(kappa, 4), round(kappa, 4)]
        a_ci = [round(raw_agree, 4), round(raw_agree, 4)]

    # Confusion matrix: rows = Flash, cols = Pro
    confusion: dict[str, dict[str, int]] = {r: {c: 0 for c in all_labels} for r in all_labels}
    for a, b in zip(y_flash, y_pro):
        confusion[a][b] += 1

    # Class-specific one-vs-rest metrics (binary kappa, F1, precision/recall treating Pro as ref, support)
    per_class: dict[str, dict[str, Any]] = {}
    for cls in all_labels:
        tp = sum(1 for a, b in zip(y_flash, y_pro) if a == cls and b == cls)
        fp = sum(1 for a, b in zip(y_flash, y_pro) if a == cls and b != cls)
        fn = sum(1 for a, b in zip(y_flash, y_pro) if a != cls and b == cls)
        tn = n - tp - fp - fn
        b1 = ["1" if a == cls else "0" for a in y_flash]
        b2 = ["1" if b == cls else "0" for b in y_pro]
        cls_kappa = cohens_kappa(b1, b2, ("0", "1")) if (tp + fp + fn) > 0 else None
        denom_f1 = 2 * tp + fp + fn
        f1 = (2 * tp / denom_f1) if denom_f1 > 0 else None
        pos_agree = (2 * tp / (2 * tp + fp + fn)) if denom_f1 > 0 else None
        per_class[cls] = {
            "flash_count": tp + fp,
            "pro_count": tp + fn,
            "both_agree_positive": tp,
            "binary_kappa": round(cls_kappa, 4) if cls_kappa is not None else None,
            "positive_specific_agreement_f1": round(pos_agree, 4) if pos_agree is not None else None,
            "exact_agreement_rate": round((tp + tn) / max(n, 1), 4),
        }

    # Coarse binary agreement: valid_reasoning vs any_error
    v1 = ["valid" if a == "valid_reasoning" else "error" for a in y_flash]
    v2 = ["valid" if b == "valid_reasoning" else "error" for b in y_pro]
    valid_vs_error_kappa = cohens_kappa(v1, v2, ("valid", "error"))
    valid_vs_error_agree = sum(1 for a, b in zip(v1, v2) if a == b) / max(n, 1)

    return {
        "n_paired": n,
        "raw_agreement": round(raw_agree, 4),
        "raw_agreement_ci95": a_ci,
        "cohens_kappa": round(kappa, 4),
        "cohens_kappa_ci95": k_ci,
        "valid_vs_error_agreement": round(valid_vs_error_agree, 4),
        "valid_vs_error_kappa": round(valid_vs_error_kappa, 4),
        "per_class": per_class,
        "confusion_matrix_flash_rows_pro_cols": confusion,
        "epistemic_note": (
            "Behavioral error classification from visible thought/answer traces measures observable failure modes, "
            "NOT internal neural/mechanistic causality in weights or activations."
        ),
    }


def export_clean_human_packet(
    blinded_items: Sequence[Mapping[str, Any]],
    *,
    selected_blind_ids: Sequence[str],
    out_path: Path,
) -> dict[str, Any]:
    """Export strictly clean blinded human-validation packet (ZERO model names, hashes, gold scores, or LLM labels)."""
    by_id = {r["blind_id"]: r for r in blinded_items}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows_written: list[dict[str, Any]] = []
    for bid in selected_blind_ids:
        src = by_id[bid]
        rec = {
            "blind_id": src["blind_id"],
            "suite": src["suite"],
            "problem": src["problem"],
            "trajectory": src["trajectory"],
            "trajectory_truncated_for_audit": src["trajectory_truncated_for_audit"],
            "raw_num_tokens": src["raw_num_tokens"],
            "raw_truncated_flag": src["raw_truncated_flag"],
            "allowed_labels": list(TAXONOMY),
            "human_label": None,
            "human_secondary_label": None,
            "human_ambiguous": None,
            "human_first_error_quote": None,
            "human_notes": "",
        }
        assert_blind_payload_clean(rec)
        rows_written.append(rec)

    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows_written) + "\n",
        encoding="utf-8",
    )
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {"path": str(out_path), "count": len(rows_written), "sha256": sha}


def compute_full_archive_scaling_projection(
    flash_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Project full-archive scaling cost from actual measured pilot token usage."""
    in_toks = [int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in flash_records if r.get("usage")]
    out_toks = [int((r.get("usage") or {}).get("completion_tokens") or 0) for r in flash_records if r.get("usage")]
    mean_in = (sum(in_toks) / len(in_toks)) if in_toks else 4200.0
    mean_out = (sum(out_toks) / len(out_toks)) if out_toks else 650.0

    def _cost(n_traj: int, model_id: str, in_scale: float = 1.0) -> float:
        p = SCALING_PRICES_USD_PER_MTOK[model_id]
        return round(n_traj * ((mean_in * in_scale) * p["input"] + mean_out * p["output"]) / 1e6, 2)

    return {
        "basis_measured_mean_prompt_tokens": round(mean_in, 1),
        "basis_measured_mean_completion_tokens": round(mean_out, 1),
        "conditional_gate": "Scale ONLY if BOTH cross-judge Cohen's kappa AND blinded human-check (N=30) kappa >= 0.75 (or coarse-cluster kappa >= 0.80 with documented taxonomy merge).",
        "scopes": {
            "all_7model_dev_math_2850": {
                "trajectories": 2850,
                "est_usd_v41_flash": _cost(2850, CHEAP_MODEL, 1.0),
                "est_usd_v4_flash_0731": _cost(2850, V4_FLASH_0731_MODEL, 1.0),
            },
            "all_7model_dev_math_plus_val160_3490": {
                "trajectories": 3490,
                "est_usd_v41_flash": _cost(3490, CHEAP_MODEL, 0.96),
                "est_usd_v4_flash_0731": _cost(3490, V4_FLASH_0731_MODEL, 0.96),
            },
            "full_7model_reasoning_archive_8050": {
                "trajectories": 8050,
                "breakdown": "2,850 dev_math + 4,560 MMLU-Pro + 640 val160_v2",
                "est_usd_v41_flash": _cost(8050, CHEAP_MODEL, 0.72),
                "est_usd_v4_flash_0731": _cost(8050, V4_FLASH_0731_MODEL, 0.72),
            },
        },
        "zero_hf_or_modal_cost": True,
    }


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------


def run_pilot(
    *,
    launch: bool,
    cap_usd: float = DEFAULT_CAP_USD,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    n_cross_judge: int = 50,
    n_human_packet: int = 30,
    seed: int = DEFAULT_SEED,
    log_dir: Path = DEFAULT_LOG_DIR,
    human_packet_path: Path = DEFAULT_HUMAN_PACKET,
    post_fn: Callable[..., tuple[int, dict[str, Any]]] = post_with_requests,
) -> dict[str, Any]:
    log_dir.mkdir(parents=True, exist_ok=True)
    blinded_items, key_rows, source_paths = build_blinded_pilot_items(seed=seed)

    # Mandatory pre-transmission gate BEFORE any API key read or HTTP call
    gate = verify_pretransmission_gate(
        source_paths=source_paths,
        item_sources=[k["source"] for k in key_rows],
    )
    (log_dir / "pretransmission_gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")

    # Select deterministic stratified cross-judge subset (50/200: 35 dev_math + 15 val160) & human packet (30/50)
    rng = random.Random(seed + 17)
    dm_bids = [r["blind_id"] for r in blinded_items if r["suite"] == "dev_math"]
    v160_bids = [r["blind_id"] for r in blinded_items if r["suite"] == "validation_160_v2"]
    rng.shuffle(dm_bids)
    rng.shuffle(v160_bids)
    cross_bids = dm_bids[:35] + v160_bids[:15]
    cross_bids = cross_bids[:n_cross_judge]
    human_bids = dm_bids[:20] + v160_bids[:10]
    human_bids = human_bids[:n_human_packet]

    # Always write private blinding key and clean blinded human packet (contains ZERO LLM labels or model names!)
    (log_dir / "blinding_key.json").write_text(
        json.dumps({"seed": seed, "count": len(key_rows), "cross_judge_blind_ids": cross_bids, "human_check_blind_ids": human_bids, "rows": key_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    human_info = export_clean_human_packet(blinded_items, selected_blind_ids=human_bids, out_path=human_packet_path)

    # Worst-case cost preflight
    def _upper_cost(items_sub: Sequence[Mapping[str, Any]], model: str) -> float:
        price = PRICES_USD_PER_MTOK[model]
        tot = 0.0
        for it in items_sub:
            msgs = build_judge_messages(it)
            p_tok = int(sum(len(m["content"].encode("utf-8")) for m in msgs) / 2.0) + 128
            tot += (p_tok * price["input"] + max_tokens * price["output"]) / 1e6
        return round(tot, 4)

    by_id = {r["blind_id"]: r for r in blinded_items}
    cross_items = [by_id[b] for b in cross_bids]
    wc_flash = _upper_cost(blinded_items, CHEAP_MODEL)
    wc_pro = _upper_cost(cross_items, PRO_MODEL)
    plan = {
        "launch": launch,
        "cap_usd": cap_usd,
        "max_tokens": max_tokens,
        "n_total": len(blinded_items),
        "n_dev_math": sum(1 for r in blinded_items if r["suite"] == "dev_math"),
        "n_val160": sum(1 for r in blinded_items if r["suite"] == "validation_160_v2"),
        "n_cross_judge": len(cross_items),
        "n_human_packet": human_info["count"],
        "human_packet": human_info,
        "worst_case_flash_usd": wc_flash,
        "worst_case_pro_usd": wc_pro,
        "worst_case_combined_usd": round(wc_flash + wc_pro, 4),
        "pretransmission_gate_passed": gate["passed"],
    }
    if not launch:
        return plan

    headers = {"Authorization": f"Api-Key {require_key()}"}
    budget = Budget(cap_usd=cap_usd)

    # Phase 1: 200 blinded calls on DeepSeek-V4.1-Flash
    t0 = time.monotonic()
    flash_results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as pool:
        futs = [
            pool.submit(
                annotate_one,
                it,
                model=CHEAP_MODEL,
                budget=budget,
                max_tokens=max_tokens,
                headers=headers,
                post_fn=post_fn,
            )
            for it in blinded_items
        ]
        for fut in as_completed(futs):
            flash_results.append(fut.result())

    flash_by_id = {r["blind_id"]: r for r in flash_results}
    flash_ordered = [flash_by_id[it["blind_id"]] for it in blinded_items]
    (log_dir / "pilot200_flash_raw.jsonl").write_text(
        scrub("\n".join(json.dumps(r, ensure_ascii=False) for r in flash_ordered) + "\n"),
        encoding="utf-8",
    )

    # Phase 2: 50 independent cross-judge calls on DeepSeek-V4-Pro-0813
    pro_results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as pool:
        futs = [
            pool.submit(
                annotate_one,
                it,
                model=PRO_MODEL,
                budget=budget,
                max_tokens=max_tokens,
                headers=headers,
                post_fn=post_fn,
            )
            for it in cross_items
        ]
        for fut in as_completed(futs):
            pro_results.append(fut.result())

    pro_by_id = {r["blind_id"]: r for r in pro_results}
    pro_ordered = [pro_by_id[b] for b in cross_bids]
    (log_dir / "pilot50_pro_raw.jsonl").write_text(
        scrub("\n".join(json.dumps(r, ensure_ascii=False) for r in pro_ordered) + "\n"),
        encoding="utf-8",
    )

    elapsed_total = round(time.monotonic() - t0, 2)

    # Phase 3: Compute agreement, confusion matrix, unblinded model breakdown, ambiguity & cost summary
    y_flash_50 = [flash_by_id[b]["parsed"]["label"] for b in cross_bids]
    y_pro_50 = [pro_by_id[b]["parsed"]["label"] for b in cross_bids]
    agreement = compute_agreement_metrics(y_flash_50, y_pro_50, seed=seed)

    # Ambiguous / unclassifiable breakdown
    flash_ambiguous = sum(1 for r in flash_ordered if r["parsed"].get("ambiguous"))
    flash_unclass = sum(1 for r in flash_ordered if r["parsed"]["label"] == UNCLASSIFIABLE_LABEL)
    pro_ambiguous = sum(1 for r in pro_ordered if r["parsed"].get("ambiguous"))
    pro_unclass = sum(1 for r in pro_ordered if r["parsed"]["label"] == UNCLASSIFIABLE_LABEL)

    # Unblinded behavioral error distribution per model & suite (for scientific analysis only)
    key_by_id = {k["blind_id"]: k for k in key_rows}
    by_suite_model: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    err_tok_pos_by_model: dict[str, list[int]] = defaultdict(list)
    gold_vs_valid = {"gold_ok_flash_valid": 0, "gold_ok_flash_error": 0, "gold_wrong_flash_valid": 0, "gold_wrong_flash_error": 0}

    for rec in flash_ordered:
        k = key_by_id[rec["blind_id"]]
        lbl = rec["parsed"]["label"]
        by_suite_model[k["suite"]][k["model_id"]][lbl] += 1
        pos = (rec.get("error_location") or {}).get("est_token_pos")
        if lbl != "valid_reasoning" and isinstance(pos, int):
            err_tok_pos_by_model[k["model_id"]].append(pos)
        g_ok = bool(k["gold_strict_correct"])
        f_ok = lbl == "valid_reasoning"
        if g_ok and f_ok:
            gold_vs_valid["gold_ok_flash_valid"] += 1
        elif g_ok and not f_ok:
            gold_vs_valid["gold_ok_flash_error"] += 1
        elif not g_ok and f_ok:
            gold_vs_valid["gold_wrong_flash_valid"] += 1
        else:
            gold_vs_valid["gold_wrong_flash_error"] += 1

    # Disagreement inspection (non-sealed anonymized summary)
    disagreements = []
    for b in cross_bids:
        lf = flash_by_id[b]["parsed"]["label"]
        lp = pro_by_id[b]["parsed"]["label"]
        if lf != lp:
            disagreements.append({
                "blind_id": b,
                "suite": key_by_id[b]["suite"],
                "flash_label": lf,
                "pro_label": lp,
                "flash_ambiguous": flash_by_id[b]["parsed"]["ambiguous"],
                "pro_ambiguous": pro_by_id[b]["parsed"]["ambiguous"],
                "flash_rationale": flash_by_id[b]["parsed"]["rationale"],
                "pro_rationale": pro_by_id[b]["parsed"]["rationale"],
            })

    flash_spend = round(sum(r["cost_usd"] for r in flash_ordered), 6)
    pro_spend = round(sum(r["cost_usd"] for r in pro_ordered), 6)
    total_spend = round(flash_spend + pro_spend, 6)
    flash_in_toks = sum(int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in flash_ordered)
    flash_out_toks = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in flash_ordered)
    pro_in_toks = sum(int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in pro_ordered)
    pro_out_toks = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in pro_ordered)

    summary = {
        "schema": "edgethink.mechanistic_audit_pilot.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "elapsed_seconds": elapsed_total,
        "pretransmission_gate": gate,
        "sample": {
            "total": len(blinded_items),
            "dev_math": 140,
            "validation_160_v2": 60,
            "cross_judge_n": len(cross_bids),
            "human_packet": human_info,
        },
        "spend_and_usage": {
            "cap_usd": cap_usd,
            "budget_spent_usd": round(budget.spent, 6),
            "budget_refused_calls": budget.refused,
            "flash_model": CHEAP_MODEL,
            "flash_calls": len(flash_ordered),
            "flash_http_200": sum(1 for r in flash_ordered if r["http_status"] == 200),
            "flash_prompt_tokens": flash_in_toks,
            "flash_completion_tokens": flash_out_toks,
            "flash_cost_usd": flash_spend,
            "pro_model": PRO_MODEL,
            "pro_calls": len(pro_ordered),
            "pro_http_200": sum(1 for r in pro_ordered if r["http_status"] == 200),
            "pro_prompt_tokens": pro_in_toks,
            "pro_completion_tokens": pro_out_toks,
            "pro_cost_usd": pro_spend,
            "total_cost_usd": total_spend,
            "within_cap": total_spend <= cap_usd + 1e-9,
        },
        "agreement_flash_vs_pro_n50": agreement,
        "ambiguity_and_parse_health": {
            "flash_parse_ok": sum(1 for r in flash_ordered if r["parsed"]["parse_ok"]),
            "flash_ambiguous": flash_ambiguous,
            "flash_unclassifiable": flash_unclass,
            "flash_quote_matched": sum(1 for r in flash_ordered if r["parsed"]["label"] != "valid_reasoning" and (r["error_location"] or {}).get("matched")),
            "pro_parse_ok": sum(1 for r in pro_ordered if r["parsed"]["parse_ok"]),
            "pro_ambiguous": pro_ambiguous,
            "pro_unclassifiable": pro_unclass,
        },
        "blind_judge_vs_gold_strict_sanity": gold_vs_valid,
        "flash_overall_distribution_n200": dict(Counter(r["parsed"]["label"] for r in flash_ordered)),
        "flash_by_suite_and_model": {
            suite: {m: dict(cnt) for m, cnt in models.items()}
            for suite, models in by_suite_model.items()
        },
        "mean_first_error_token_pos_by_model": {
            m: {"n": len(vals), "mean_tok": round(sum(vals) / len(vals), 1), "median_tok": sorted(vals)[len(vals) // 2]}
            for m, vals in sorted(err_tok_pos_by_model.items()) if vals
        },
        "disagreements_sample_n50": disagreements,
        "full_archive_scaling_projection": compute_full_archive_scaling_projection(flash_ordered),
    }

    (log_dir / "pilot200_summary.json").write_text(scrub(json.dumps(summary, indent=2) + "\n"), encoding="utf-8")
    return summary


def score_human_check(
    *,
    human_completed_path: Path,
    human_lock_path: Optional[Path] = None,
    flash_raw_path: Path = REPO_ROOT / "logs" / "mechanistic_audit" / "pilot200_flash_raw.jsonl",
    pro_raw_path: Path = REPO_ROOT / "logs" / "mechanistic_audit" / "pilot50_pro_raw.jsonl",
    blinding_key_path: Path = REPO_ROOT / "logs" / "mechanistic_audit" / "blinding_key.json",
    require_lock: bool = True,
    bootstrap_resamples: int = 2000,
    seed: int = DEFAULT_SEED,
    out_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Score locked blinded human annotations against Flash and Pro auditor outputs.

    Refuses to reveal auditor results unless ``human_lock_path`` exists and matches the
    SHA-256 of ``human_completed_path`` (when ``require_lock=True``).
    """
    import human_check_review as hcr  # noqa: PLC0415

    lock_doc: Optional[dict[str, Any]] = None
    if require_lock:
        resolved_lock = human_lock_path or hcr.DEFAULT_LOCK
        lock_doc = hcr.verify_lock_integrity(human_completed_path, resolved_lock)

    human_rows = [
        json.loads(ln) for ln in human_completed_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    if not human_rows:
        raise ValueError(f"no human annotations found in {human_completed_path}")
    for r in human_rows:
        hcr.validate_human_annotation(r)

    flash_by_id = {
        str(rec["blind_id"]): rec
        for rec in (json.loads(ln) for ln in flash_raw_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    pro_by_id = {
        str(rec["blind_id"]): rec
        for rec in (json.loads(ln) for ln in pro_raw_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    key_by_id: dict[str, dict[str, Any]] = {}
    if blinding_key_path.is_file():
        bk = json.loads(blinding_key_path.read_text(encoding="utf-8"))
        key_by_id = {str(r["blind_id"]): r for r in bk.get("rows", [])}

    # Verify exact overlap and denominators
    human_ids = [str(r["blind_id"]) for r in human_rows]
    flash_overlap_ids = [bid for bid in human_ids if bid in flash_by_id]
    pro_overlap_ids = [bid for bid in human_ids if bid in pro_by_id]
    pro_parsed_ids = [
        bid for bid in pro_overlap_ids
        if bool((pro_by_id[bid].get("parsed") or {}).get("parse_ok"))
        and (pro_by_id[bid].get("parsed") or {}).get("label") != UNCLASSIFIABLE_LABEL
    ]
    pro_truncated_ids = [bid for bid in pro_overlap_ids if bid not in pro_parsed_ids]
    human_by_id = {str(r["blind_id"]): r for r in human_rows}

    def _pair_metrics(ids: Sequence[str], ref_map: Mapping[str, Mapping[str, Any]], ref_name: str) -> dict[str, Any]:
        y_human = [str(human_by_id[bid]["human_label"]) for bid in ids]
        y_ref = [str((ref_map[bid].get("parsed") or {}).get("label") or UNCLASSIFIABLE_LABEL) for bid in ids]
        m = compute_agreement_metrics(y_human, y_ref, bootstrap_resamples=bootstrap_resamples, seed=seed)
        # Rename matrix key clearly for human rows x auditor cols
        conf = m.pop("confusion_matrix_flash_rows_pro_cols")
        # Also rename per_class count keys clearly
        per_cls: dict[str, Any] = {}
        zero_support_classes: list[str] = []
        for cls, stats in m["per_class"].items():
            h_cnt = stats["flash_count"]
            a_cnt = stats["pro_count"]
            if h_cnt == 0 and a_cnt == 0:
                zero_support_classes.append(cls)
            per_cls[cls] = {
                "human_count": h_cnt,
                f"{ref_name}_count": a_cnt,
                "both_agree_positive": stats["both_agree_positive"],
                "binary_kappa": stats["binary_kappa"],
                "positive_specific_agreement_f1": stats["positive_specific_agreement_f1"],
                "exact_agreement_rate": stats["exact_agreement_rate"],
            }
        m["per_class"] = per_cls
        m["zero_support_classes"] = zero_support_classes
        m[f"confusion_matrix_human_rows_{ref_name}_cols"] = conf
        return m

    hv_flash = _pair_metrics(flash_overlap_ids, flash_by_id, "flash")
    hv_pro_itt = _pair_metrics(pro_overlap_ids, pro_by_id, "pro_itt") if pro_overlap_ids else None
    hv_pro_parsed = _pair_metrics(pro_parsed_ids, pro_by_id, "pro_parsed") if pro_parsed_ids else None

    # Uncertainty & ambiguity stratification against Flash
    by_uncertainty: dict[str, dict[str, Any]] = {}
    for lvl in hcr.UNCERTAINTY_LEVELS:
        sub = [bid for bid in flash_overlap_ids if human_by_id[bid].get("human_uncertainty") == lvl]
        if not sub:
            by_uncertainty[lvl] = {"n": 0, "exact_agreement": None, "coarse_agreement": None}
            continue
        exact_ok = sum(
            1 for bid in sub if human_by_id[bid]["human_label"] == flash_by_id[bid]["parsed"]["label"]
        )
        coarse_ok = sum(
            1 for bid in sub
            if (human_by_id[bid]["human_label"] == "valid_reasoning")
            == (flash_by_id[bid]["parsed"]["label"] == "valid_reasoning")
        )
        by_uncertainty[lvl] = {
            "n": len(sub),
            "exact_agreement": round(exact_ok / len(sub), 4),
            "coarse_agreement": round(coarse_ok / len(sub), 4),
        }

    # Human derivation validity vs gold strict correctness (where blinding key is available)
    human_vs_gold = {"gold_ok_human_valid": 0, "gold_ok_human_error": 0, "gold_wrong_human_valid": 0, "gold_wrong_human_error": 0}
    disagreements_with_flash: list[dict[str, Any]] = []
    for bid in flash_overlap_ids:
        h = human_by_id[bid]
        f_lbl = str(flash_by_id[bid]["parsed"]["label"])
        p_lbl = str(pro_by_id[bid]["parsed"]["label"]) if bid in pro_by_id else None
        krow = key_by_id.get(bid)
        if krow is not None:
            g_ok = bool(krow["gold_strict_correct"])
            h_val = bool(h["human_derivation_valid"])
            if g_ok and h_val:
                human_vs_gold["gold_ok_human_valid"] += 1
            elif g_ok and not h_val:
                human_vs_gold["gold_ok_human_error"] += 1
            elif not g_ok and h_val:
                human_vs_gold["gold_wrong_human_valid"] += 1
            else:
                human_vs_gold["gold_wrong_human_error"] += 1
        if h["human_label"] != f_lbl:
            disagreements_with_flash.append(
                {
                    "blind_id": bid,
                    "suite": h.get("suite"),
                    "model_id": krow.get("model_id") if krow else None,
                    "gold_strict_correct": krow.get("gold_strict_correct") if krow else None,
                    "human_label": h["human_label"],
                    "human_derivation_valid": h["human_derivation_valid"],
                    "human_final_answer_correct": h["human_final_answer_correct"],
                    "human_uncertainty": h["human_uncertainty"],
                    "human_self_correction": h["human_self_correction"],
                    "flash_label": f_lbl,
                    "pro_label": p_lbl,
                    "human_notes": h.get("human_notes", ""),
                }
            )

    meets_flash_gate = bool(
        hv_flash["cohens_kappa"] >= 0.75 or hv_flash["valid_vs_error_kappa"] >= 0.80
    )
    report: dict[str, Any] = {
        "schema": "edgethink.human_check_scoring.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "lock_verification": lock_doc or {"require_lock": False},
        "denominators_and_overlap": {
            "human_completed_n": len(human_rows),
            "flash_overlap_n": len(flash_overlap_ids),
            "pro_overlap_itt_n": len(pro_overlap_ids),
            "pro_overlap_parsed_n": len(pro_parsed_ids),
            "pro_truncated_in_human_packet_n": len(pro_truncated_ids),
            "pro_truncated_blind_ids": pro_truncated_ids,
        },
        "human_vs_flash": hv_flash,
        "human_vs_pro_itt": hv_pro_itt,
        "human_vs_pro_parsed": hv_pro_parsed,
        "agreement_by_human_uncertainty": by_uncertainty,
        "human_derivation_valid_vs_gold_strict": human_vs_gold,
        "human_self_correction_counts": dict(Counter(r["human_self_correction"] for r in human_rows)),
        "human_final_answer_counts": dict(Counter(r["human_final_answer_correct"] for r in human_rows)),
        "disagreements_human_vs_flash": disagreements_with_flash,
        "scaling_validation_gate": {
            "meets_kappa_threshold": meets_flash_gate,
            "rule": "Human-vs-Flash 8-class kappa >= 0.75 (or coarse valid-vs-error kappa >= 0.80) PLUS separate owner authorization required before any full-archive scaling.",
            "scaling_authorized": False,
        },
        "epistemic_note": (
            "Stratified 30-item human check validates observable behavioral error labels; it does not establish "
            "neural mechanisms or cover zero-support taxonomy classes."
        ),
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(scrub(json.dumps(report, indent=2) + "\n"), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="Run pre-transmission gate & cost estimate only (default)")
    p.add_argument("--launch", action="store_true", help="Execute live Baseten Model API pilot under --cap-usd")
    p.add_argument("--score-human-check", action="store_true", help="Score locked human_check_30 annotations vs Flash/Pro (zero API calls)")
    p.add_argument("--human-completed", type=Path, default=REPO_ROOT / "artifacts" / "mechanistic_audit" / "human_check_30_completed.jsonl")
    p.add_argument("--human-lock", type=Path, default=REPO_ROOT / "artifacts" / "mechanistic_audit" / "human_check_30_locked.json")
    p.add_argument("--score-out", type=Path, default=REPO_ROOT / "logs" / "mechanistic_audit" / "human_check_30_score.json")
    p.add_argument("--cap-usd", type=float, default=DEFAULT_CAP_USD)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args(argv)
    if args.score_human_check:
        res = score_human_check(
            human_completed_path=args.human_completed,
            human_lock_path=args.human_lock,
            seed=args.seed,
            out_path=args.score_out,
        )
        print(json.dumps(res, indent=2))
        return 0
    launch = bool(args.launch and not args.dry_run)
    res = run_pilot(launch=launch, cap_usd=args.cap_usd, max_tokens=args.max_tokens, seed=args.seed)
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements_sample_n50"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
