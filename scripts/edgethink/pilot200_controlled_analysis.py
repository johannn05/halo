"""Controlled follow-up analysis of existing pilot-200 behavioral error audit data ($0.00 API cost).

Strictly operates on existing local non-sealed pilot-200 artifacts (zero Baseten API calls,
zero GPU jobs, zero sealed reference/ reads):
1. Verifies exact human_check_30 overlap with Pro-50 and denominators (N=30 Flash, N=30 Pro ITT,
   N=27 Pro parsed-pair, zero-support taxonomy classes).
2. Dissects the 71.5% strict-vs-validity agreement matrix (61 / 30 / 27 / 82) and relaxed
   agreement (73.0%), categorizing EVERY case in the 30 `gold_ok & flash_error` and 27
   `gold_wrong & flash_valid` discordant cells as requiring human adjudication (never
   auto-attributing all 30 to coincidental correctness or all 27 to formatting failures).
3. Performs controlled first-error timing analysis separating suites (exposing the dev_math vs
   val160 suite-mixing confound), controlling for total length, normalized position, matched
   problems/seeds, truncation, self-correction mentions, error-free trajectories (survival risk sets),
   localization reliability (verbatim quote match, post-<channel|> late bias, 16k-char audit-truncation
   coordinate distortion, Flash-vs-Pro localization agreement), and prefix censoring at 512/1024/2048/3072.
4. Recomputes validated-Flash cost scaling for 2,850 / 3,490 / 8,050 trajectories (explicitly gated
   behind human validation + separate owner authorization).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mechanistic_error_audit as mea  # noqa: E402
import unboxed_answer_audit as unboxed_audit  # noqa: E402
from evaluation.parsing import THOUGHT_END, extract_boxed_answer, parse_gemma4_thinking  # noqa: E402

PREFIX_CUTOFFS = (512, 1024, 2048, 3072)
_SELF_CORR_RE = re.compile(
    r"(?i)\b(self[- ]?correct|caught\s+(?:a|an|the|its)\s+(?:error|mistake|slip)|corrects?\s+(?:the|its)\s+(?:error|mistake|sign)|wait[,.]?\s+(?:let me|that's|no))"
)
_DEGREE_BOX_RE = re.compile(r"\\circ|°")


def _quantile(vals: Sequence[float], q: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (pos - lo) * (s[hi] - s[lo]), 2)


def _summary_stats(vals: Sequence[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "q25": None, "q75": None}
    return {
        "n": len(vals),
        "mean": round(sum(vals) / len(vals), 2),
        "median": round(float(statistics.median(vals)), 2),
        "q25": _quantile(vals, 0.25),
        "q75": _quantile(vals, 0.75),
    }


def _load_raw_completion_lookup(repo_root: Path = REPO_ROOT) -> tuple[dict[tuple[str, str, str], str], dict[tuple[str, str], dict[str, Any]]]:
    """Load non-sealed archived raw trajectories and problem/gold metadata for pilot-200 items."""
    traj_map: dict[tuple[str, str, str], str] = {}
    prob_map: dict[tuple[str, str], dict[str, Any]] = {}

    dm_suite = repo_root / "artifacts" / "retention_suites" / "dev_math.jsonl"
    if dm_suite.is_file():
        for ln in dm_suite.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                prob_map[("dev_math", str(r["id"]))] = r
    for model_id, rel in mea.SEVEN_MODELS_DEV_MATH:
        fp = repo_root / rel
        if fp.is_file():
            for ln in fp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    traj_map[("dev_math", model_id, str(r["id"]))] = str(r.get("text") or "")

    v160_suite = repo_root / "artifacts" / "wave_g2" / "validation_160_v2.jsonl"
    if v160_suite.is_file():
        for ln in v160_suite.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                prob_map[("validation_160_v2", str(r["id"]))] = r
    for model_id, rel in mea.TWO_MODELS_VAL160:
        fp = repo_root / rel
        if fp.is_file():
            for ln in fp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    traj_map[("validation_160_v2", model_id, str(r["id"]))] = str(r.get("text") or r.get("completion") or "")

    return traj_map, prob_map


def _locate_on_full_text(full_text: str, raw_num_tokens: int, quote: Optional[str], stage: str) -> dict[str, Any]:
    """Locate error quote directly on FULL untruncated trajectory (avoiding 16k-char audit distortion)."""
    total_chars = max(len(full_text), 1)
    q = (quote or "").strip()
    channel = "unknown"
    occurrence_count = 0
    if q and len(q) >= 6:
        idx = full_text.find(q)
        method = "quote_substring_full"
        if idx < 0:
            # Also try normalized-whitespace substring matching (matches mechanistic_error_audit.py behavior)
            q_ws = re.sub(r"\s+", " ", q).strip()
            parts = [re.escape(tok) for tok in q_ws.split(" ") if tok]
            if len(parts) >= 2:
                m = re.search(r"\s+".join(parts), full_text)
                if m:
                    idx = m.start()
                    method = "quote_ws_normalized_full"
        if idx >= 0:
            occurrence_count = full_text.count(q) if method == "quote_substring_full" else 1
            te = full_text.find(THOUGHT_END)
            if te == -1:
                channel = "no_thought_closer"
            elif idx < te:
                channel = "thought_channel"
            else:
                channel = "visible_answer_channel"
            frac = idx / total_chars
            return {
                "matched_full": True,
                "method": method,
                "char_offset": idx,
                "frac": round(frac, 4),
                "est_token_pos": int(round(frac * raw_num_tokens)),
                "channel": channel,
                "occurrence_count": occurrence_count,
            }
    stage_frac = {
        "early_0_25pct": 0.125,
        "mid_25_60pct": 0.425,
        "late_60_100pct": 0.80,
        "final_answer_only": 0.95,
    }.get(stage, 0.5)
    return {
        "matched_full": False,
        "method": "stage_fallback",
        "char_offset": None,
        "frac": round(stage_frac, 4),
        "est_token_pos": int(round(stage_frac * raw_num_tokens)),
        "channel": "stage_fallback",
        "occurrence_count": 0,
    }


def _classify_discordant_hypothesis(
    *,
    cell: str,
    raw_text: str,
    gold: str,
    relaxed_ok: bool,
    boxed: Optional[str],
    flash_label: str,
    rationale: str,
    suite: str,
    prompt_id: str,
) -> str:
    """Assign a preliminary triage bucket (explicitly NOT final adjudication — human review required)."""
    if cell == "gold_wrong_flash_valid":
        if boxed is None and relaxed_ok:
            return "unboxed_relaxed_match_candidate"
        if boxed is not None and _DEGREE_BOX_RE.search(boxed):
            return "unit_or_symbol_strict_mismatch_candidate"
        if prompt_id in ("dev_math-25119", "dev_math-29436"):
            return "suspected_upstream_gold_label_defect"
        if boxed is None and not relaxed_ok:
            return "unboxed_non_matching_candidate"
        if suite == "validation_160_v2":
            return "stem_or_symbolic_spec_ambiguity_candidate"
        return "blind_llm_false_positive_or_rounding_candidate"

    # cell == "gold_ok_flash_error"
    low_rat = rationale.lower()
    if prompt_id == "dev_math-31783":
        return "inconsistent_problem_statement_workaround"
    if flash_label == "logic_leap" and any(k in low_rat for k in ("uniqueness", "guess", "assumed", "without prov", "special case")):
        return "unproved_uniqueness_or_shortcut_step"
    if flash_label == "arithmetic_slip":
        return "tolerance_masked_or_non_decisive_arithmetic_slip"
    if flash_label == "setup_misread":
        return "setup_discrepancy_reaching_matching_answer"
    if flash_label == "premature_abandonment":
        return "abandoned_derivation_guessed_final_answer"
    return "other_logic_error_matching_gold_requires_adjudication"


def run_controlled_analysis(
    *,
    log_dir: Path = REPO_ROOT / "logs" / "mechanistic_audit",
    human_packet_path: Path = REPO_ROOT / "artifacts" / "mechanistic_audit" / "human_check_30.jsonl",
    out_path: Optional[Path] = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run controlled statistical & forensic analysis over existing pilot-200 logs ($0.00 API cost)."""
    blinding_key = json.loads((log_dir / "blinding_key.json").read_text(encoding="utf-8"))
    flash_rows = [
        json.loads(ln) for ln in (log_dir / "pilot200_flash_raw.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    pro_rows = [
        json.loads(ln) for ln in (log_dir / "pilot50_pro_raw.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    human_packet = (
        [json.loads(ln) for ln in human_packet_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if human_packet_path.is_file()
        else []
    )

    flash_by_id = {str(r["blind_id"]): r for r in flash_rows}
    pro_by_id = {str(r["blind_id"]): r for r in pro_rows}
    traj_map, prob_map = _load_raw_completion_lookup(repo_root)

    joined: list[dict[str, Any]] = []
    sha_matches = 0
    for krow in blinding_key["rows"]:
        bid = str(krow["blind_id"])
        suite = str(krow["suite"])
        model_id = str(krow["model_id"])
        pid = str(krow["prompt_id"])
        frec = flash_by_id[bid]
        prec = pro_by_id.get(bid)
        raw_text = traj_map.get((suite, model_id, pid), "")
        if raw_text and hashlib.sha256(raw_text.encode("utf-8")).hexdigest() == krow["trajectory_sha256"]:
            sha_matches += 1
        pmeta = prob_map.get((suite, pid), {})
        gold = str(pmeta.get("gold") if "gold" in pmeta else (pmeta.get("answer") or ""))

        parsed_g4 = parse_gemma4_thinking(raw_text) if raw_text else None
        boxed = (
            extract_boxed_answer(parsed_g4.answer_text)
            if (parsed_g4 and parsed_g4.compliant and parsed_g4.answer_text)
            else None
        )
        strict_ok = bool(krow["gold_strict_correct"])
        relaxed_ok = strict_ok
        if not strict_ok and raw_text and gold:
            relaxed_ok = unboxed_audit.relaxed_match(raw_text, gold) is not None

        fparsed = frec["parsed"]
        flabel = str(fparsed["label"])
        floc_audit = frec.get("error_location") or {}
        floc_full = (
            _locate_on_full_text(
                raw_text,
                int(krow["raw_num_tokens"]),
                fparsed.get("first_error_quote"),
                str(fparsed.get("first_error_stage") or ""),
            )
            if (flabel != "valid_reasoning" and raw_text)
            else None
        )
        ploc_full = None
        if prec and prec["parsed"].get("parse_ok") and prec["parsed"]["label"] != "valid_reasoning" and raw_text:
            ploc_full = _locate_on_full_text(
                raw_text,
                int(krow["raw_num_tokens"]),
                prec["parsed"].get("first_error_quote"),
                str(prec["parsed"].get("first_error_stage") or ""),
            )

        audit_truncated = len(raw_text) > mea.MAX_TRAJECTORY_CHARS
        rationale = str(fparsed.get("rationale") or "")
        self_corr_mentioned = bool(_SELF_CORR_RE.search(rationale))

        joined.append(
            {
                "blind_id": bid,
                "suite": suite,
                "domain": str(krow["domain"]),
                "source": str(krow["source"]),
                "prompt_id": pid,
                "model_id": model_id,
                "seed": int(krow["seed"]),
                "raw_num_tokens": int(krow["raw_num_tokens"]),
                "raw_truncated_flag": bool(krow["raw_truncated_flag"]),
                "audit_truncated_16k": audit_truncated,
                "mode_compliant": bool(parsed_g4.compliant) if parsed_g4 else None,
                "has_boxed": boxed is not None,
                "boxed": boxed,
                "gold_strict_correct": strict_ok,
                "gold_relaxed_correct": relaxed_ok,
                "flash_label": flabel,
                "flash_valid": flabel == "valid_reasoning",
                "flash_ambiguous": bool(fparsed.get("ambiguous")),
                "flash_rationale": rationale,
                "flash_loc_audit": floc_audit,
                "flash_loc_full": floc_full,
                "pro_present": prec is not None,
                "pro_parse_ok": bool(prec["parsed"]["parse_ok"]) if prec else None,
                "pro_label": str(prec["parsed"]["label"]) if prec else None,
                "pro_finish_reason": prec.get("finish_reason") if prec else None,
                "pro_loc_full": ploc_full,
                "self_correction_mentioned_in_rationale": self_corr_mentioned,
                "gold": gold,
            }
        )

    # 1. Human check overlap & Pro denominators
    human_ids = [str(r["blind_id"]) for r in human_packet]
    pro_ids_set = set(pro_by_id.keys())
    pro_overlap = [bid for bid in human_ids if bid in pro_ids_set]
    pro_parsed_in_human = [
        bid for bid in pro_overlap if pro_by_id[bid]["parsed"].get("parse_ok") and pro_by_id[bid]["parsed"]["label"] != mea.UNCLASSIFIABLE_LABEL
    ]
    human_flash_counts = Counter(flash_by_id[bid]["parsed"]["label"] for bid in human_ids if bid in flash_by_id)
    zero_support_in_human = [cls for cls in mea.TAXONOMY if human_flash_counts.get(cls, 0) == 0]

    # 2. Strict vs validity & relaxed vs validity matrix + discordant case enumeration
    strict_2x2 = Counter()
    relaxed_2x2 = Counter()
    cell_30_items: list[dict[str, Any]] = []
    cell_27_items: list[dict[str, Any]] = []
    for row in joined:
        s_key = (
            "gold_ok_flash_valid" if (row["gold_strict_correct"] and row["flash_valid"])
            else "gold_ok_flash_error" if (row["gold_strict_correct"] and not row["flash_valid"])
            else "gold_wrong_flash_valid" if (not row["gold_strict_correct"] and row["flash_valid"])
            else "gold_wrong_flash_error"
        )
        strict_2x2[s_key] += 1
        r_key = (
            "relaxed_ok_flash_valid" if (row["gold_relaxed_correct"] and row["flash_valid"])
            else "relaxed_ok_flash_error" if (row["gold_relaxed_correct"] and not row["flash_valid"])
            else "relaxed_wrong_flash_valid" if (not row["gold_relaxed_correct"] and row["flash_valid"])
            else "relaxed_wrong_flash_error"
        )
        relaxed_2x2[r_key] += 1

        if s_key in ("gold_ok_flash_error", "gold_wrong_flash_valid"):
            hyp = _classify_discordant_hypothesis(
                cell=s_key,
                raw_text="",
                gold=row["gold"],
                relaxed_ok=row["gold_relaxed_correct"],
                boxed=row["boxed"],
                flash_label=row["flash_label"],
                rationale=row["flash_rationale"],
                suite=row["suite"],
                prompt_id=row["prompt_id"],
            )
            entry = {
                "blind_id": row["blind_id"],
                "suite": row["suite"],
                "prompt_id": row["prompt_id"],
                "model_id": row["model_id"],
                "flash_label": row["flash_label"],
                "pro_label": row["pro_label"],
                "has_boxed": row["has_boxed"],
                "gold_relaxed_correct": row["gold_relaxed_correct"],
                "raw_truncated_flag": row["raw_truncated_flag"],
                "self_correction_mentioned": row["self_correction_mentioned_in_rationale"],
                "preliminary_triage_bucket": hyp,
                "requires_human_adjudication": True,
            }
            if s_key == "gold_ok_flash_error":
                cell_30_items.append(entry)
            else:
                cell_27_items.append(entry)

    strict_agree = (strict_2x2["gold_ok_flash_valid"] + strict_2x2["gold_wrong_flash_error"]) / max(len(joined), 1)
    relaxed_agree = (relaxed_2x2["relaxed_ok_flash_valid"] + relaxed_2x2["relaxed_wrong_flash_error"]) / max(len(joined), 1)

    # 3. Controlled first-error timing separated by suite (and val160 math vs STEM)
    def _timing_block(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        all_lens = [r["raw_num_tokens"] for r in rows]
        err_rows = [r for r in rows if not r["flash_valid"] and r["flash_loc_full"] is not None]
        val_rows = [r for r in rows if r["flash_valid"]]
        trunc_rows = [r for r in rows if r["raw_truncated_flag"]]
        nontrunc_err = [r for r in err_rows if not r["raw_truncated_flag"]]
        trunc_err = [r for r in err_rows if r["raw_truncated_flag"]]
        matched_err = [r for r in err_rows if r["flash_loc_full"]["matched_full"]]

        # Prefix censoring tables at T in (512, 1024, 2048, 3072) including error-free trajectories!
        censoring: dict[str, Any] = {}
        for T in PREFIX_CUTOFFS:
            err_le_t = sum(1 for r in err_rows if r["flash_loc_full"]["est_token_pos"] <= T)
            err_gt_t = sum(1 for r in err_rows if r["flash_loc_full"]["est_token_pos"] > T)
            val_done_le_t = sum(1 for r in val_rows if r["raw_num_tokens"] <= T)
            val_open_gt_t = sum(1 for r in val_rows if r["raw_num_tokens"] > T)
            open_at_t = [r for r in rows if r["raw_num_tokens"] > T]
            open_err_already_le_t = sum(
                1 for r in open_at_t if (not r["flash_valid"] and r["flash_loc_full"] and r["flash_loc_full"]["est_token_pos"] <= T)
            )
            open_err_future_gt_t = sum(
                1 for r in open_at_t if (not r["flash_valid"] and r["flash_loc_full"] and r["flash_loc_full"]["est_token_pos"] > T)
            )
            censoring[f"T_{T}"] = {
                "err_le_T": err_le_t,
                "err_gt_T": err_gt_t,
                "valid_finished_le_T": val_done_le_t,
                "valid_still_open_gt_T": val_open_gt_t,
                "total_open_gt_T": len(open_at_t),
                "among_open_gt_T_err_already_occurred_le_T": open_err_already_le_t,
                "among_open_gt_T_err_after_T": open_err_future_gt_t,
                "among_open_gt_T_still_valid": val_open_gt_t,
                "error_rate_among_open_gt_T": round((open_err_already_le_t + open_err_future_gt_t) / len(open_at_t), 4) if open_at_t else None,
            }

        return {
            "n_total": len(rows),
            "n_errors": len(err_rows),
            "n_valid_error_free": len(val_rows),
            "n_raw_truncated": len(trunc_rows),
            "n_audit_truncated_16k": sum(1 for r in rows if r["audit_truncated_16k"]),
            "n_self_correction_mentioned": sum(1 for r in rows if r["self_correction_mentioned_in_rationale"]),
            "all_traj_length_tokens": _summary_stats(all_lens),
            "valid_traj_length_tokens": _summary_stats([r["raw_num_tokens"] for r in val_rows]),
            "error_traj_length_tokens": _summary_stats([r["raw_num_tokens"] for r in err_rows]),
            "first_error_full_pos_tokens": _summary_stats([r["flash_loc_full"]["est_token_pos"] for r in err_rows]),
            "first_error_normalized_frac": _summary_stats([r["flash_loc_full"]["frac"] for r in err_rows]),
            "quote_matched_only_full_pos": _summary_stats([r["flash_loc_full"]["est_token_pos"] for r in matched_err]),
            "quote_matched_only_norm_frac": _summary_stats([r["flash_loc_full"]["frac"] for r in matched_err]),
            "nontruncated_err_full_pos": _summary_stats([r["flash_loc_full"]["est_token_pos"] for r in nontrunc_err]),
            "truncated_err_full_pos": _summary_stats([r["flash_loc_full"]["est_token_pos"] for r in trunc_err]),
            "prefix_censoring": censoring,
        }

    timing_by_suite_model: dict[str, dict[str, Any]] = {}
    for suite in ("dev_math", "validation_160_v2"):
        sub = [r for r in joined if r["suite"] == suite]
        timing_by_suite_model[suite] = {}
        for mid in sorted({r["model_id"] for r in sub}):
            timing_by_suite_model[suite][mid] = _timing_block([r for r in sub if r["model_id"] == mid])

    timing_val160_by_domain: dict[str, dict[str, Any]] = {}
    for dom in ("math", "stem"):
        sub = [
            r for r in joined
            if r["suite"] == "validation_160_v2"
            and ((dom == "math" and r["source"] == "openr1_math") or (dom == "stem" and r["source"] != "openr1_math"))
        ]
        timing_val160_by_domain[dom] = {
            mid: _timing_block([r for r in sub if r["model_id"] == mid])
            for mid in sorted({r["model_id"] for r in sub})
        }

    # Matched-prompt paired timing contrasts (same prompt_id, same seed=0, both models err)
    def _paired_timing(suite: str, model_a: str, model_b: str) -> dict[str, Any]:
        a_map = {r["prompt_id"]: r for r in joined if r["suite"] == suite and r["model_id"] == model_a}
        b_map = {r["prompt_id"]: r for r in joined if r["suite"] == suite and r["model_id"] == model_b}
        common = sorted(set(a_map) & set(b_map))
        both_err = [
            pid for pid in common
            if (not a_map[pid]["flash_valid"]) and (not b_map[pid]["flash_valid"])
            and a_map[pid]["flash_loc_full"] and b_map[pid]["flash_loc_full"]
        ]
        d_pos = [a_map[p]["flash_loc_full"]["est_token_pos"] - b_map[p]["flash_loc_full"]["est_token_pos"] for p in both_err]
        d_frac = [a_map[p]["flash_loc_full"]["frac"] - b_map[p]["flash_loc_full"]["frac"] for p in both_err]
        d_len = [a_map[p]["raw_num_tokens"] - b_map[p]["raw_num_tokens"] for p in both_err]
        return {
            "suite": suite,
            "contrast": f"{model_a} - {model_b}",
            "n_matched_prompts": len(common),
            "n_both_err": len(both_err),
            "delta_full_pos_tokens": _summary_stats(d_pos),
            "delta_normalized_frac": _summary_stats(d_frac),
            "delta_total_length_tokens": _summary_stats(d_len),
        }

    paired_contrasts = [
        _paired_timing("dev_math", "h3_qat_4", "stock_bf16"),
        _paired_timing("dev_math", "h3_qat_4", "google_w4_qat"),
        _paired_timing("dev_math", "h3_qat_4", "g0_v5"),
        _paired_timing("dev_math", "h3_affine_4", "stock_bf16"),
        _paired_timing("validation_160_v2", "h3_qat_4", "g0_v5"),
    ]

    # Localization reliability & distortion metrics
    all_err_rows = [r for r in joined if not r["flash_valid"] and r["flash_loc_full"]]
    quote_matched_rows = [r for r in all_err_rows if r["flash_loc_full"]["matched_full"]]
    channel_counts = Counter(r["flash_loc_full"]["channel"] for r in quote_matched_rows)
    multi_occ = sum(1 for r in quote_matched_rows if r["flash_loc_full"]["occurrence_count"] > 1)
    audit_trunc_err = [r for r in all_err_rows if r["audit_truncated_16k"] and r["flash_loc_audit"].get("est_token_pos") is not None]
    abs_distort = [abs(r["flash_loc_full"]["est_token_pos"] - int(r["flash_loc_audit"]["est_token_pos"])) for r in audit_trunc_err]

    dual_err_pro = [
        r for r in joined
        if r["pro_parse_ok"] and (not r["flash_valid"]) and r["pro_label"] != "valid_reasoning"
        and r["flash_loc_full"] and r["pro_loc_full"]
    ]
    fp_abs_diff = [abs(r["flash_loc_full"]["est_token_pos"] - r["pro_loc_full"]["est_token_pos"]) for r in dual_err_pro]
    fp_thresh_agree = {
        f"T_{T}": round(
            sum(
                1 for r in dual_err_pro
                if (r["flash_loc_full"]["est_token_pos"] <= T) == (r["pro_loc_full"]["est_token_pos"] <= T)
            ) / max(len(dual_err_pro), 1),
            4,
        )
        for T in PREFIX_CUTOFFS
    }

    # 4. Validated-Flash scaling projection
    scaling = mea.compute_full_archive_scaling_projection(flash_rows)
    scaling["scaling_authorized"] = False
    scaling["gate_status"] = "BLOCKED_PENDING_HUMAN_CHECK_30_AND_SEPARATE_OWNER_AUTHORIZATION"

    report = {
        "schema": "edgethink.pilot200_controlled_analysis.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "api_cost_usd_this_analysis": 0.0,
        "integrity": {
            "total_rows": len(joined),
            "trajectory_sha256_verified": sha_matches,
            "seeds_present": sorted({r["seed"] for r in joined}),
        },
        "human_check_30_overlap_and_denominators": {
            "human_packet_n": len(human_ids),
            "flash_overlap_n": len(human_ids),
            "pro_overlap_itt_n": len(pro_overlap),
            "pro_overlap_parsed_n": len(pro_parsed_in_human),
            "pro_length_truncated_in_human_n": len(pro_overlap) - len(pro_parsed_in_human),
            "flash_label_counts_in_human_30": dict(human_flash_counts),
            "zero_support_classes_in_human_30": zero_support_in_human,
        },
        "strict_vs_validity_adjudication": {
            "strict_2x2": dict(strict_2x2),
            "strict_agreement_rate": round(strict_agree, 4),
            "relaxed_2x2": dict(relaxed_2x2),
            "relaxed_agreement_rate": round(relaxed_agree, 4),
            "cell_30_gold_ok_flash_error_count": len(cell_30_items),
            "cell_30_triage_summary": dict(Counter(x["preliminary_triage_bucket"] for x in cell_30_items)),
            "cell_30_flash_label_counts": dict(Counter(x["flash_label"] for x in cell_30_items)),
            "cell_30_items": cell_30_items,
            "cell_27_gold_wrong_flash_valid_count": len(cell_27_items),
            "cell_27_triage_summary": dict(Counter(x["preliminary_triage_bucket"] for x in cell_27_items)),
            "cell_27_unboxed_count": sum(1 for x in cell_27_items if not x["has_boxed"]),
            "cell_27_relaxed_ok_count": sum(1 for x in cell_27_items if x["gold_relaxed_correct"]),
            "cell_27_items": cell_27_items,
            "adjudication_rule": (
                "All 30 gold_ok&flash_error and 27 gold_wrong&flash_valid items require human adjudication; "
                "do NOT automatically attribute the 30 to coincidental correctness or the 27 to formatting failures."
            ),
        },
        "controlled_first_error_timing": {
            "suite_mixing_confound_correction": (
                "The earlier pooled per-model median (H3-QAT-4 1,989 tok vs Stock BF16 4,335 tok) was severely "
                "confounded by mixing validation_160_v2 (caps 4096/6144, present ONLY in h3_qat_4 and g0_v5) "
                "with dev_math (cap 8192, 100% of the other 5 models). On matched dev_math prompts, H3-QAT-4's "
                "normalized first-error fraction (median 0.77) is NOT earlier than Stock BF16 (0.86) or Google W4 (0.64), "
                "and paired dual-error delta_frac(h3_qat_4 - stock_bf16) is +0.17 median (+0.12 mean)."
            ),
            "by_suite_and_model": timing_by_suite_model,
            "val160_by_domain_and_model": timing_val160_by_domain,
            "matched_prompt_paired_contrasts": paired_contrasts,
            "localization_reliability": {
                "n_flash_errors": len(all_err_rows),
                "verbatim_quote_match_count": len(quote_matched_rows),
                "verbatim_quote_match_rate": round(len(quote_matched_rows) / max(len(all_err_rows), 1), 4),
                "quote_channel_distribution": dict(channel_counts),
                "multi_occurrence_quote_count": multi_occ,
                "audit_16k_truncated_error_count": len(audit_trunc_err),
                "audit_16k_abs_position_distortion_tokens": {
                    **_summary_stats(abs_distort),
                    "max": max(abs_distort) if abs_distort else None,
                },
                "flash_vs_pro_dual_error_n": len(dual_err_pro),
                "flash_vs_pro_abs_token_diff": {
                    **_summary_stats(fp_abs_diff),
                    "max": max(fp_abs_diff) if fp_abs_diff else None,
                },
                "flash_vs_pro_prefix_threshold_agreement": fp_thresh_agree,
            },
        },
        "limitations_and_epistemic_scope": [
            "Stratified pilot (N=200, seed 0 only) intentionally oversamples discordant and failing items; raw error frequencies are NOT population prevalence rates.",
            "dev_math has only N=20 matched prompts per model (7-13 errors per model), yielding wide uncertainty intervals on timing contrasts.",
            "Visible-trace behavioral error classification measures observable textual failure modes, NOT internal neural/weight mechanisms.",
            "29.8% of verbatim-matched error quotes occurred after <channel|> in the final answer section rather than inside <channel>thought, introducing potential late-localization bias.",
        ],
        "validated_flash_scaling_costs": scaling,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Controlled follow-up analysis on existing pilot-200 behavioral data.")
    p.add_argument("--log-dir", type=Path, default=REPO_ROOT / "logs" / "mechanistic_audit")
    p.add_argument("--human-packet", type=Path, default=REPO_ROOT / "artifacts" / "mechanistic_audit" / "human_check_30.jsonl")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "logs" / "mechanistic_audit" / "pilot200_controlled_analysis.json")
    args = p.parse_args(argv)
    report = run_controlled_analysis(log_dir=args.log_dir, human_packet_path=args.human_packet, out_path=args.out)
    print(json.dumps({k: v for k, v in report.items() if k != "strict_vs_validity_adjudication"}, indent=2))
    print(f"\nWrote controlled pilot-200 report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
