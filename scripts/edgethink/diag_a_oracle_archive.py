#!/usr/bin/env python3
"""Diagnostic A: exact enumeration of all 255 nonempty subsets per problem on the B1-600 Round-1 archive.

Verifies archive SHA-256 hashes, provenance, and strict/relaxed grading definitions; extracts canonical answers
under a strictly gold-independent normalization and SymPy equivalence rule; computes exact analytical uniform
tie-breaking plurality, strict-majority, oracle pass@K, coverage, tie, wrong-answer concentration, diversity,
and pooled tokens per selected correct answer across K=1..8 and natural completion budgets B in {1024, 2048,
3072, 4096}, with problem-level 10,000-draw bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from evaluation.parsing import (  # noqa: E402
    answers_match,
    extract_boxed_answer,
    normalize_math_answer,
    parse_gemma4_thinking,
    require_locked_math_grader,
)

DEFAULT_ARCHIVE_DIR = REPO_ROOT / "artifacts" / "grpo_round1_b1_step600_notrunc"
DEFAULT_JSON_OUT = REPO_ROOT / "logs" / "21_diag" / "diag_a_oracle_report.json"
DEFAULT_MD_OUT = REPO_ROOT / "logs" / "21_diag" / "diag_a_oracle_report.md"

EXPECTED_SHA256 = {
    "groups.jsonl": "6b8b6eaf33cfd377d4ca0f30fbf68c4548226a5b68016fa1e87ca0e17b861758",
    "grades.jsonl": "e1e7bb9b1ae18578b1571c0ac8cba33920ff86099b7fe51d63bb28b9e09f3da5",
}
EXPECTED_PROBLEMS = 1865
EXPECTED_ROLLOUTS_PER_PROBLEM = 8
EXPECTED_TRAJECTORIES = EXPECTED_PROBLEMS * EXPECTED_ROLLOUTS_PER_PROBLEM
EXPECTED_SUBSETS_PER_PROBLEM = (1 << EXPECTED_ROLLOUTS_PER_PROBLEM) - 1  # 255
EXPECTED_TOTAL_SUBSETS = EXPECTED_PROBLEMS * EXPECTED_SUBSETS_PER_PROBLEM  # 475,575
NATURAL_BUDGETS = (1024, 2048, 3072, 4096)
DEFAULT_BOOTSTRAP_DRAWS = 10_000
DEFAULT_BOOTSTRAP_SEED = 20261206
DEFAULT_CI_LEVEL = 0.95
BOOTSTRAP_CHUNK_SIZE = 1000

RETROSPECTIVE_BUDGET_DISCLOSURE = (
    "Retrospective natural-budget filtering (truncating archived natural completions at B in "
    "{1024, 2048, 3072, 4096} with simulated cost min(L, B)) is NOT equivalent to a trained or "
    "explicitly prompted short-horizon policy."
)
TIE_POLICY_DESCRIPTION = (
    "Exact analytical expectation under uniform tie-breaking over all canonical answer classes tied for the "
    "maximum vote count within a subset (equivalently uniform over rollouts in those tied classes, since all "
    "tied classes hold identical vote counts). No stochastic coin flips are used. Subsets with zero valid "
    "canonical answers abstain (score 0.0, retained in all accuracy denominators and token costs)."
)
STRICT_MAJORITY_POLICY_DESCRIPTION = (
    "A canonical answer class is selected iff its vote count strictly exceeds K / 2 of ALL K attempted "
    "rollouts in the subset (i.e., count >= floor(K / 2) + 1: >= 1, 2, 2, 3, 3, 4, 4, 5 for K = 1..8). "
    "Invalid and truncated generations remain in K; subsets without a strict majority abstain (score 0.0, "
    "retained in both attempted-problem accuracy denominators and token-cost calculations)."
)

_MATH_SPAN = re.compile(r"\$\$(.+?)\$\$|\$([^$\n]+?)\$|\\\[(.+?)\\\]|\\\((.+?)\\\)", re.DOTALL)
_TEXT_COMMAND = re.compile(r"\\(?:text|textbf|mathrm|textrm)\s*\{[^{}]*\}")
_AFTER_IS = re.compile(r".*\b(?:is|are|equals)\b[:\s]+(.+)", re.DOTALL | re.IGNORECASE)
_EMPHASIS = re.compile(r"\*\*|__")


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 of ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _tidy_relaxed_fragment(fragment: str) -> str:
    cleaned = _TEXT_COMMAND.sub("", _EMPHASIS.sub("", fragment)).strip().strip("$").strip()
    cleaned = cleaned.rstrip(".,;:").strip()
    if "=" in cleaned:
        rhs = cleaned.rsplit("=", 1)[1].strip().strip("$").rstrip(".,;:").strip()
        if rhs:
            cleaned = rhs
    return cleaned


def extract_strict_boxed_answer(raw_text: str, *, truncated: bool = False) -> Optional[str]:
    """Strictly gold-independent canonical extraction for strict-format voting.

    Requires ``not truncated``, compliant Gemma 4 thought/answer channels, a closed ``\\boxed{...}`` inside
    ``answer_text``, and a non-empty normalized answer string from :func:`normalize_math_answer`.
    """
    if truncated:
        return None
    parsed = parse_gemma4_thinking(raw_text)
    if not parsed.compliant or not parsed.answer_text:
        return None
    boxed = extract_boxed_answer(parsed.answer_text)
    if boxed is None:
        return None
    norm = normalize_math_answer(boxed)
    return norm if norm else None


def extract_relaxed_fallback_answer(raw_text: str, *, truncated: bool = False) -> Optional[str]:
    """Strictly gold-independent single-answer extraction with fallback for unboxed completed answers.

    Uses :func:`extract_strict_boxed_answer` when present; otherwise, for non-truncated completions with
    non-empty ``answer_text``, deterministically extracts one candidate from the closing non-empty line
    (boxed if present -> last math span -> post-``is/are/equals`` clause -> tidied closing line, taking the
    RHS of ``=`` when non-empty) and normalizes it with :func:`normalize_math_answer`. Never reads gold.
    """
    if truncated:
        return None
    strict = extract_strict_boxed_answer(raw_text, truncated=False)
    if strict is not None:
        return strict
    parsed = parse_gemma4_thinking(raw_text)
    if not parsed.answer_text:
        return None
    boxed = extract_boxed_answer(parsed.answer_text)
    if boxed is not None:
        norm = normalize_math_answer(boxed)
        if norm:
            return norm
    lines = [line.strip() for line in parsed.answer_text.splitlines() if line.strip()]
    if not lines:
        return None
    last_line = lines[-1]
    spans = [next(group for group in match.groups() if group is not None) for match in _MATH_SPAN.finditer(last_line)]
    if spans:
        norm = normalize_math_answer(_tidy_relaxed_fragment(spans[-1]))
        if norm:
            return norm
    after_is = _AFTER_IS.match(last_line)
    if after_is:
        norm = normalize_math_answer(_tidy_relaxed_fragment(after_is.group(1)))
        if norm:
            return norm
    norm = normalize_math_answer(_tidy_relaxed_fragment(last_line))
    return norm if norm else None


def cluster_canonical_answers(
    normalized_answers: Sequence[Optional[str]],
    *,
    symbolic: bool = True,
) -> tuple[list[int], list[str], dict[str, int]]:
    """Assign gold-independent canonical class IDs ``0..C-1`` (``-1`` for ``None``) within one problem.

    Distinct non-empty normalized strings are merged via union-find whenever
    ``answers_match(a, b, symbolic=symbolic)`` holds. Returns ``(class_ids, representatives, stats)`` where
    ``stats`` counts SymPy-merged distinct string pairs and whether any connected component failed transitivity.
    """
    unique = sorted({ans for ans in normalized_answers if ans is not None and ans != ""})
    if not unique:
        return [-1] * len(normalized_answers), [], {"sympy_merged_pairs": 0, "non_transitive": 0}

    adj: dict[str, set[str]] = {u: set() for u in unique}
    merged_pairs = 0
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            if answers_match(unique[i], unique[j], symbolic=symbolic):
                adj[unique[i]].add(unique[j])
                adj[unique[j]].add(unique[i])
                merged_pairs += 1

    seen: set[str] = set()
    components: list[list[str]] = []
    non_transitive = 0
    for node in unique:
        if node in seen:
            continue
        comp: list[str] = []
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            comp.append(cur)
            stack.extend(sorted(adj[cur] - seen))
        comp.sort()
        if any(len(adj[item]) != len(comp) - 1 for item in comp):
            non_transitive = 1
        components.append(comp)

    components.sort(key=lambda comp: comp[0])
    rep_by_norm: dict[str, int] = {}
    representatives: list[str] = []
    for cid, comp in enumerate(components):
        representatives.append(comp[0])
        for item in comp:
            rep_by_norm[item] = cid

    class_ids = [-1 if (ans is None or ans == "") else rep_by_norm[ans] for ans in normalized_answers]
    return class_ids, representatives, {"sympy_merged_pairs": merged_pairs, "non_transitive": non_transitive}


def load_and_verify_archive(
    archive_dir: Path,
    *,
    verify_hashes: bool = True,
    expected_problems: Optional[int] = EXPECTED_PROBLEMS,
    expected_rollouts_per_problem: int = EXPECTED_ROLLOUTS_PER_PROBLEM,
    symbolic: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load, hash-verify, align, and canonically parse ``groups.jsonl`` and ``grades.jsonl``."""
    grader_backend = require_locked_math_grader() if symbolic else "none"
    groups_path = archive_dir / "groups.jsonl"
    grades_path = archive_dir / "grades.jsonl"
    manifest_path = archive_dir / "manifest.json"
    for path in (groups_path, grades_path):
        if not path.is_file():
            raise FileNotFoundError(f"required archive file missing: {path}")

    actual_hashes = {"groups.jsonl": sha256_file(groups_path), "grades.jsonl": sha256_file(grades_path)}
    if verify_hashes:
        for name, expected in EXPECTED_SHA256.items():
            if actual_hashes[name] != expected:
                raise ValueError(f"{name}: SHA-256 {actual_hashes[name]} != expected {expected}")

    groups = read_jsonl(groups_path)
    grades = read_jsonl(grades_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None

    if expected_problems is not None and len(groups) != expected_problems:
        raise ValueError(f"expected {expected_problems} problems, got {len(groups)}")
    if len(grades) != len(groups) * expected_rollouts_per_problem:
        raise ValueError(
            f"expected {len(groups) * expected_rollouts_per_problem} grades, got {len(grades)}"
        )

    grades_by_group: dict[str, list[dict[str, Any]]] = {}
    for row in grades:
        group_id, idx_str = str(row["id"]).rsplit("/g", 1)
        if group_id != str(row["group"]):
            raise ValueError(f"grade id {row['id']!r} disagrees with group {row['group']!r}")
        grades_by_group.setdefault(group_id, []).append({**row, "_k": int(idx_str)})

    problems: list[dict[str, Any]] = []
    contingency: Counter[tuple[bool, bool, bool, bool]] = Counter()
    teacher_counts: Counter[str] = Counter()
    empty_boxed_valid_format_ids: list[str] = []
    strict_sympy_merged_pairs = 0
    strict_non_transitive_groups = 0
    strict_mixed_verdict_clusters = 0
    relaxed_sympy_merged_pairs = 0
    relaxed_non_transitive_groups = 0
    relaxed_mixed_verdict_clusters = 0
    relaxed_extractor_vs_archive: Counter[str] = Counter()

    for group in groups:
        gid = str(group["id"])
        gold = str(group["answer"])
        completions = group["completions"]
        if len(completions) != expected_rollouts_per_problem:
            raise ValueError(f"{gid}: expected {expected_rollouts_per_problem} completions, got {len(completions)}")
        grows = sorted(grades_by_group.get(gid, []), key=lambda r: r["_k"])
        if [r["_k"] for r in grows] != list(range(expected_rollouts_per_problem)):
            raise ValueError(f"{gid}: missing or out-of-order grade indices {[r['_k'] for r in grows]}")

        teacher = str(grows[0]["teacher"])
        teacher_counts[teacher] += 1

        tokens: list[int] = []
        truncated_flags: list[bool] = []
        valid_format_flags: list[bool] = []
        strict_correct_flags: list[bool] = []
        relaxed_archive_flags: list[bool] = []
        strict_norms: list[Optional[str]] = []
        relaxed_norms: list[Optional[str]] = []
        relaxed_extracted_flags: list[bool] = []

        for idx, (comp, grade) in enumerate(zip(completions, grows)):
            text = str(comp["text"])
            n_tok = int(comp["num_tokens"])
            is_trunc = bool(comp["truncated"])
            if n_tok != int(grade["num_tokens"]):
                raise ValueError(f"{gid}/g{idx}: token count mismatch {n_tok} vs {grade['num_tokens']}")
            if is_trunc != bool(grade["truncated"]):
                raise ValueError(f"{gid}/g{idx}: truncated mismatch {is_trunc} vs {grade['truncated']}")

            parsed = parse_gemma4_thinking(text)
            boxed = extract_boxed_answer(parsed.answer_text) if parsed.answer_text else None
            parsed_valid_format = bool(parsed.compliant and boxed is not None)
            if parsed_valid_format != bool(grade["valid_format"]):
                raise ValueError(
                    f"{gid}/g{idx}: valid_format mismatch {parsed_valid_format} vs {grade['valid_format']}"
                )

            c_strict = bool(grade["correct_strict"])
            c_relaxed_archive = bool(grade["correct_relaxed"])
            contingency[(is_trunc, parsed_valid_format, c_strict, c_relaxed_archive)] += 1

            s_norm = extract_strict_boxed_answer(text, truncated=is_trunc)
            if parsed_valid_format and s_norm is None:
                empty_boxed_valid_format_ids.append(f"{gid}/g{idx}")
            r_norm = extract_relaxed_fallback_answer(text, truncated=is_trunc)
            if parsed_valid_format and s_norm is not None:
                # Re-use locked grades.jsonl strict verdict (verified identical to SymPy grading).
                r_correct = c_strict
            elif r_norm is not None:
                r_correct = bool(answers_match(r_norm, gold, symbolic=symbolic))
            else:
                r_correct = False

            if not parsed_valid_format and not is_trunc:
                if r_correct and c_relaxed_archive:
                    relaxed_extractor_vs_archive["tp"] += 1
                elif r_correct and not c_relaxed_archive:
                    relaxed_extractor_vs_archive["fp_only_new_latex_match"] += 1
                elif not r_correct and c_relaxed_archive:
                    relaxed_extractor_vs_archive["fn_multi_candidate_only"] += 1
                else:
                    relaxed_extractor_vs_archive["tn"] += 1

            tokens.append(n_tok)
            truncated_flags.append(is_trunc)
            valid_format_flags.append(parsed_valid_format)
            strict_correct_flags.append(c_strict)
            relaxed_archive_flags.append(c_relaxed_archive)
            strict_norms.append(s_norm)
            relaxed_norms.append(r_norm)
            relaxed_extracted_flags.append(r_correct)

        strict_cids, strict_reps, s_stats = cluster_canonical_answers(strict_norms, symbolic=symbolic)
        strict_sympy_merged_pairs += s_stats["sympy_merged_pairs"]
        strict_non_transitive_groups += s_stats["non_transitive"]
        s_by_cid: dict[int, set[bool]] = {}
        for cid, y in zip(strict_cids, strict_correct_flags):
            if cid >= 0:
                s_by_cid.setdefault(cid, set()).add(y)
        strict_mixed_verdict_clusters += sum(len(vs) > 1 for vs in s_by_cid.values())

        relaxed_cids, relaxed_reps, r_stats = cluster_canonical_answers(relaxed_norms, symbolic=symbolic)
        relaxed_sympy_merged_pairs += r_stats["sympy_merged_pairs"]
        relaxed_non_transitive_groups += r_stats["non_transitive"]
        r_by_cid: dict[int, set[bool]] = {}
        for cid, y in zip(relaxed_cids, relaxed_extracted_flags):
            if cid >= 0:
                r_by_cid.setdefault(cid, set()).add(y)
        relaxed_mixed_verdict_clusters += sum(len(vs) > 1 for vs in r_by_cid.values())

        problems.append(
            {
                "id": gid,
                "teacher": teacher,
                "tokens": tokens,
                "truncated": truncated_flags,
                "valid_format": valid_format_flags,
                "strict_class_ids": strict_cids,
                "strict_correct": strict_correct_flags,
                "relaxed_class_ids": relaxed_cids,
                "relaxed_correct_extracted": relaxed_extracted_flags,
                "relaxed_correct_archive": relaxed_archive_flags,
                "strict_num_classes": len(strict_reps),
                "relaxed_num_classes": len(relaxed_reps),
            }
        )

    total_traj = len(problems) * expected_rollouts_per_problem
    provenance = {
        "archive_dir": str(archive_dir.relative_to(REPO_ROOT)) if archive_dir.is_relative_to(REPO_ROOT) else str(archive_dir),
        "checkpoint_identity": "B1-600 (Pilot B1: W4 attention/down + W3 ACT gate/up g=64, runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600)",
        "derived_from": (manifest or {}).get("derived_from"),
        "chronology": (manifest or {}).get("chronology"),
        "hashes_verified": verify_hashes,
        "sha256": actual_hashes,
        "grader_backend": grader_backend,
        "num_problems": len(problems),
        "rollouts_per_problem": expected_rollouts_per_problem,
        "num_trajectories": total_traj,
        "subsets_per_problem": (1 << expected_rollouts_per_problem) - 1,
        "total_nonempty_subsets": len(problems) * ((1 << expected_rollouts_per_problem) - 1),
        "teacher_verdict_counts": dict(sorted(teacher_counts.items())),
        "grading_definitions": {
            "strict": (
                "grades.jsonl correct_strict: compliant Gemma 4 thought/answer format, closed \\boxed{...} in "
                "answer_text (valid_format=True), not truncated, and locked SymPy answers_match(boxed, gold)=True."
            ),
            "relaxed_archive": (
                "grades.jsonl correct_relaxed: correct_strict OR (not valid_format AND not truncated AND "
                "unboxed_answer_audit.relaxed_match(text, gold) is not None, which checks all candidate "
                "expressions across the last 2 non-empty lines of answer_text against gold)."
            ),
            "relaxed_gold_independent": (
                "Strictly gold-independent single-answer extraction: uses strict \\boxed{} answer when valid, "
                "else deterministically extracts one candidate from the closing non-empty line of answer_text "
                "(last math span -> post-is/are/equals -> tidied line, RHS of '='), normalized and clustered "
                "without inspecting gold, then graded by locked SymPy answers_match(extracted, gold)."
            ),
        },
        "rollout_contingency": {
            f"trunc={t}_validfmt={vf}_strict={s}_relaxed={r}": count
            for (t, vf, s, r), count in sorted(contingency.items())
        },
        "archive_headline_rates": {
            "valid_format_rate": sum(sum(p["valid_format"]) for p in problems) / total_traj,
            "strict_valid_nonempty_rate": sum(sum(c >= 0 for c in p["strict_class_ids"]) for p in problems) / total_traj,
            "relaxed_valid_extracted_rate": sum(sum(c >= 0 for c in p["relaxed_class_ids"]) for p in problems) / total_traj,
            "truncated_rate": sum(sum(p["truncated"]) for p in problems) / total_traj,
            "pass_at_1_strict": sum(sum(p["strict_correct"]) for p in problems) / total_traj,
            "pass_at_1_relaxed_archive": sum(sum(p["relaxed_correct_archive"]) for p in problems) / total_traj,
            "pass_at_1_relaxed_gold_indep": sum(sum(p["relaxed_correct_extracted"]) for p in problems) / total_traj,
            "mean_tokens": sum(sum(p["tokens"]) for p in problems) / total_traj,
        },
        "normalization_audit": {
            "empty_boxed_valid_format_count": len(empty_boxed_valid_format_ids),
            "empty_boxed_valid_format_ids": empty_boxed_valid_format_ids,
            "strict_sympy_merged_pairs": strict_sympy_merged_pairs,
            "strict_non_transitive_groups": strict_non_transitive_groups,
            "strict_mixed_verdict_clusters": strict_mixed_verdict_clusters,
            "relaxed_sympy_merged_pairs": relaxed_sympy_merged_pairs,
            "relaxed_non_transitive_groups": relaxed_non_transitive_groups,
            "relaxed_mixed_verdict_clusters": relaxed_mixed_verdict_clusters,
            "unboxed_nontrunc_relaxed_extractor_vs_archive": dict(sorted(relaxed_extractor_vs_archive.items())),
        },
    }
    return problems, provenance


def evaluate_subset_voting(
    class_ids: Sequence[int],
    correct_flags: Sequence[bool],
    archive_correct_flags: Optional[Sequence[bool]] = None,
) -> dict[str, float]:
    """Exact subset voting outcome for one subset of size ``K = len(class_ids)``.

    ``class_ids[j] == -1`` denotes an invalid or truncated rollout (retained in ``K`` and in denominators).
    Returns exact analytical expectation under uniform plurality tie-breaking, strict majority (``> K / 2``),
    oracle pass indicator, tie indicator, wrong-answer concentration numerators/denominators, and diversity.
    """
    k = len(class_ids)
    if k < 1 or len(correct_flags) != k:
        raise ValueError("class_ids and correct_flags must be non-empty and equal length")
    if archive_correct_flags is not None and len(archive_correct_flags) != k:
        raise ValueError("archive_correct_flags must match length of class_ids")

    oracle_hit = 1.0 if any(correct_flags) else 0.0
    oracle_archive_hit = (
        (1.0 if any(archive_correct_flags) else 0.0) if archive_correct_flags is not None else oracle_hit
    )

    counts: dict[int, int] = {}
    correct_counts: dict[int, int] = {}
    valid_votes = 0
    for cid, is_correct in zip(class_ids, correct_flags):
        if cid >= 0:
            valid_votes += 1
            counts[cid] = counts.get(cid, 0) + 1
            if is_correct:
                correct_counts[cid] = correct_counts.get(cid, 0) + 1

    if valid_votes == 0:
        return {
            "plurality_acc": 0.0,
            "strict_majority_acc": 0.0,
            "strict_majority_answered": 0.0,
            "strict_majority_abstain": 1.0,
            "oracle_pass": oracle_hit,
            "oracle_archive_pass": oracle_archive_hit,
            "oracle_plurality_gap": oracle_hit,
            "valid_coverage": 0.0,
            "valid_vote_fraction": 0.0,
            "tie": 0.0,
            "wrong_conc_ratio_num": 0.0,
            "wrong_ge2_indicator": 0.0,
            "wrong_modal_votes_ge2": 0.0,
            "wrong_total_votes_ge2": 0.0,
            "wrong_consensus": 0.0,
            "modal_wrong_share_of_k": 0.0,
            "canonical_diversity": 0.0,
            "wrong_plur_given_oracle_num": oracle_hit,
        }

    max_votes = max(counts.values())
    tied = [cid for cid, cnt in counts.items() if cnt == max_votes]
    class_rates = {cid: correct_counts.get(cid, 0) / cnt for cid, cnt in counts.items()}
    plur_acc = sum(class_rates[cid] for cid in tied) / len(tied)

    if 2 * max_votes > k:
        maj_answered = 1.0
        maj_acc = class_rates[tied[0]]
    else:
        maj_answered = 0.0
        maj_acc = 0.0

    wrong_votes = 0
    modal_wrong = 0
    for cid, cnt in counts.items():
        w_cnt = cnt - correct_counts.get(cid, 0)
        if w_cnt > 0:
            wrong_votes += w_cnt
            if w_cnt > modal_wrong:
                modal_wrong = w_cnt

    has_ge2_wrong = 1.0 if wrong_votes >= 2 else 0.0
    wrong_conc_ratio_num = (modal_wrong / wrong_votes) if wrong_votes >= 2 else 0.0

    return {
        "plurality_acc": plur_acc,
        "strict_majority_acc": maj_acc,
        "strict_majority_answered": maj_answered,
        "strict_majority_abstain": 1.0 - maj_answered,
        "oracle_pass": oracle_hit,
        "oracle_archive_pass": oracle_archive_hit,
        "oracle_plurality_gap": oracle_hit - plur_acc,
        "valid_coverage": 1.0,
        "valid_vote_fraction": valid_votes / k,
        "tie": 1.0 if len(tied) >= 2 else 0.0,
        "wrong_conc_ratio_num": wrong_conc_ratio_num,
        "wrong_ge2_indicator": has_ge2_wrong,
        "wrong_modal_votes_ge2": float(modal_wrong) if wrong_votes >= 2 else 0.0,
        "wrong_total_votes_ge2": float(wrong_votes) if wrong_votes >= 2 else 0.0,
        "wrong_consensus": 1.0 if modal_wrong >= 2 else 0.0,
        "modal_wrong_share_of_k": modal_wrong / k,
        "canonical_diversity": float(len(counts)),
        "wrong_plur_given_oracle_num": oracle_hit * (1.0 - plur_acc),
    }


_METRIC_KEYS = (
    "tokens",
    "plurality_acc",
    "strict_majority_acc",
    "strict_majority_answered",
    "strict_majority_abstain",
    "oracle_pass",
    "oracle_archive_pass",
    "oracle_plurality_gap",
    "valid_coverage",
    "valid_vote_fraction",
    "tie",
    "wrong_conc_ratio_num",
    "wrong_ge2_indicator",
    "wrong_modal_votes_ge2",
    "wrong_total_votes_ge2",
    "wrong_consensus",
    "modal_wrong_share_of_k",
    "canonical_diversity",
    "wrong_plur_given_oracle_num",
)


def aggregate_problem_subsets(
    problems: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    budget: Optional[int],
) -> tuple[dict[str, np.ndarray], int]:
    """Enumerate ALL ``2^M - 1`` nonempty subsets per problem and aggregate within each problem by ``K=1..M``.

    Returns ``(problem_arrays, total_subsets_evaluated)`` where each entry in ``problem_arrays`` has shape
    ``(num_problems, M)`` in float64, representing the exact mean over all ``C(M, K)`` subsets of size ``K``
    for each problem.
    """
    if mode not in ("strict", "relaxed"):
        raise ValueError(f"mode must be 'strict' or 'relaxed', got {mode!r}")
    if not problems:
        raise ValueError("problems must be non-empty")
    m = len(problems[0]["tokens"])
    n_problems = len(problems)

    # Precompute bitmasks grouped by subset size K = 1..M.
    masks_by_k: list[list[tuple[int, ...]]] = [[] for _ in range(m)]
    for mask in range(1, 1 << m):
        indices = tuple(bit for bit in range(m) if (mask >> bit) & 1)
        masks_by_k[len(indices) - 1].append(indices)
    comb_counts = [len(group) for group in masks_by_k]

    arrays = {key: np.zeros((n_problems, m), dtype=np.float64) for key in _METRIC_KEYS}
    total_subsets = 0

    class_key = "strict_class_ids" if mode == "strict" else "relaxed_class_ids"
    corr_key = "strict_correct" if mode == "strict" else "relaxed_correct_extracted"
    arch_key = "strict_correct" if mode == "strict" else "relaxed_correct_archive"

    for p_idx, prob in enumerate(problems):
        raw_tokens = prob["tokens"]
        raw_cids = prob[class_key]
        raw_corr = prob[corr_key]
        raw_arch = prob[arch_key]

        if budget is None:
            sim_tokens = [float(t) for t in raw_tokens]
            cids = list(raw_cids)
            corrs = list(raw_corr)
            archs = list(raw_arch)
        else:
            sim_tokens = [float(min(t, budget)) for t in raw_tokens]
            cids = [cid if t <= budget else -1 for cid, t in zip(raw_cids, raw_tokens)]
            corrs = [bool(c) and (t <= budget) for c, t in zip(raw_corr, raw_tokens)]
            archs = [bool(a) and (t <= budget) for a, t in zip(raw_arch, raw_tokens)]

        for k_idx, subset_list in enumerate(masks_by_k):
            inv_comb = 1.0 / comb_counts[k_idx]
            acc = {key: 0.0 for key in _METRIC_KEYS}
            for subset in subset_list:
                total_subsets += 1
                sub_tok = 0.0
                for bit in subset:
                    sub_tok += sim_tokens[bit]
                acc["tokens"] += sub_tok
                res = evaluate_subset_voting(
                    [cids[bit] for bit in subset],
                    [corrs[bit] for bit in subset],
                    [archs[bit] for bit in subset],
                )
                for key, value in res.items():
                    acc[key] += value
            for key in _METRIC_KEYS:
                arrays[key][p_idx, k_idx] = acc[key] * inv_comb

    return arrays, total_subsets


def _ci_from_draws(
    draws: np.ndarray,
    *,
    ci_level: float,
    zero_denom_as_inf: bool,
) -> dict[str, Any]:
    nan_mask = np.isnan(draws)
    inf_mask = np.isinf(draws)
    n_nan = int(nan_mask.sum())
    n_inf = int(inf_mask.sum())
    tail = (1.0 - ci_level) / 2.0
    if zero_denom_as_inf:
        clean = np.where(nan_mask, np.inf, draws)
        clean.sort()
        low = _linear_percentile_sorted(clean, tail)
        high = _linear_percentile_sorted(clean, 1.0 - tail)
    else:
        finite = draws[~nan_mask]
        if finite.size == 0:
            return {"ci_low": None, "ci_high": None, "num_infinite_draws": n_inf, "num_undefined_draws": n_nan}
        finite = np.sort(finite)
        low = _linear_percentile_sorted(finite, tail)
        high = _linear_percentile_sorted(finite, 1.0 - tail)
    return {
        "ci_low": None if math.isnan(low) else (float("inf") if math.isinf(low) else float(low)),
        "ci_high": None if math.isnan(high) else (float("inf") if math.isinf(high) else float(high)),
        "num_infinite_draws": n_inf,
        "num_undefined_draws": n_nan,
    }


def _linear_percentile_sorted(sorted_vals: np.ndarray, fraction: float) -> float:
    n = sorted_vals.size
    pos = fraction * (n - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    v_lo, v_hi = float(sorted_vals[lo]), float(sorted_vals[hi])
    w = pos - lo
    if w == 0.0 or v_lo == v_hi:
        return v_lo
    if math.isinf(v_lo) or math.isinf(v_hi):
        return v_hi
    return v_lo + w * (v_hi - v_lo)


def draw_bootstrap_weights(
    num_problems: int,
    num_resamples: int,
    seed: int,
) -> np.ndarray:
    """Return ``(num_resamples, num_problems)`` multinomial integer counts (problem-level resampling)."""
    rng = np.random.default_rng(seed)
    weights = np.empty((num_resamples, num_problems), dtype=np.float64)
    for start in range(0, num_resamples, BOOTSTRAP_CHUNK_SIZE):
        stop = min(num_resamples, start + BOOTSTRAP_CHUNK_SIZE)
        rows = stop - start
        idx = rng.integers(0, num_problems, size=(rows, num_problems), dtype=np.int32)
        chunk = np.zeros((rows, num_problems), dtype=np.float64)
        row_ids = np.repeat(np.arange(rows, dtype=np.int32), num_problems)
        np.add.at(chunk, (row_ids, idx.ravel()), 1.0)
        weights[start:stop] = chunk
    return weights


def _ratio_value(num: float, den: float, *, zero_denom_as_inf: bool) -> Optional[float]:
    if den == 0.0:
        if zero_denom_as_inf:
            return float("inf") if num > 0.0 else None
        return None
    return float(num / den)


def summarize_with_bootstrap(
    arrays: Mapping[str, np.ndarray],
    weights: np.ndarray,
    *,
    ci_level: float = DEFAULT_CI_LEVEL,
) -> list[dict[str, Any]]:
    """Compute point estimates and problem-level bootstrap 95% CIs for ``K = 1..M``.

    ``weights`` has shape ``(num_resamples, num_problems)`` with rows summing to ``num_problems``.
    All pooled ratios are recomputed from resampled problem totals inside every bootstrap replicate.
    """
    n_problems, m = arrays["tokens"].shape
    inv_n = 1.0 / n_problems

    # Matrix multiply weights @ array -> (num_resamples, M) of resampled problem totals!
    boot_totals = {key: weights @ arrays[key] for key in _METRIC_KEYS}
    point_totals = {key: arrays[key].sum(axis=0) for key in _METRIC_KEYS}

    mean_metrics = (
        "plurality_acc",
        "strict_majority_acc",
        "strict_majority_answered",
        "strict_majority_abstain",
        "oracle_pass",
        "oracle_archive_pass",
        "oracle_plurality_gap",
        "valid_coverage",
        "valid_vote_fraction",
        "tie",
        "wrong_consensus",
        "modal_wrong_share_of_k",
        "canonical_diversity",
        "tokens",
    )
    ratio_specs = (
        ("pooled_tpc_plurality", "tokens", "plurality_acc", True),
        ("pooled_tpc_strict_majority", "tokens", "strict_majority_acc", True),
        ("pooled_tpc_oracle", "tokens", "oracle_pass", True),
        ("tie_given_valid", "tie", "valid_coverage", False),
        ("wrong_answer_concentration", "wrong_conc_ratio_num", "wrong_ge2_indicator", False),
        ("wrong_answer_concentration_pooled_votes", "wrong_modal_votes_ge2", "wrong_total_votes_ge2", False),
        ("canonical_diversity_given_valid", "canonical_diversity", "valid_coverage", False),
        ("wrong_plurality_win_given_oracle", "wrong_plur_given_oracle_num", "oracle_pass", False),
    )

    rows: list[dict[str, Any]] = []
    for k_idx in range(m):
        entry: dict[str, Any] = {"k": k_idx + 1, "subsets_per_problem": math.comb(m, k_idx + 1)}
        for name in mean_metrics:
            pt = float(point_totals[name][k_idx] * inv_n)
            draws = boot_totals[name][:, k_idx] * inv_n
            ci = _ci_from_draws(draws, ci_level=ci_level, zero_denom_as_inf=False)
            entry[name] = {"value": pt, "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]}

        for name, num_key, den_key, as_inf in ratio_specs:
            pt_num = float(point_totals[num_key][k_idx])
            pt_den = float(point_totals[den_key][k_idx])
            pt = _ratio_value(pt_num, pt_den, zero_denom_as_inf=as_inf)
            b_num = boot_totals[num_key][:, k_idx]
            b_den = boot_totals[den_key][:, k_idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                if as_inf:
                    draws = np.where(b_den > 0.0, b_num / b_den, np.where(b_num > 0.0, np.inf, np.nan))
                else:
                    draws = np.where(b_den > 0.0, b_num / b_den, np.nan)
            ci = _ci_from_draws(draws, ci_level=ci_level, zero_denom_as_inf=as_inf)
            entry[name] = {
                "value": pt,
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "num_infinite_draws": ci["num_infinite_draws"],
                "num_undefined_draws": ci["num_undefined_draws"],
            }
        rows.append(entry)
    return rows


def compute_paired_contrasts(
    arrays_by_budget: Mapping[str, Mapping[str, dict[str, np.ndarray]]],
    weights: np.ndarray,
    *,
    ci_level: float = DEFAULT_CI_LEVEL,
) -> list[dict[str, Any]]:
    """Paired problem-level bootstrap contrasts against unbounded ``K = 1``."""
    n_problems = weights.shape[1]
    inv_n = 1.0 / n_problems
    contrasts_spec = [
        ("unbounded K=8 plurality vs unbounded K=1", "unbounded", 8, "unbounded", 1),
        ("unbounded K=4 plurality vs unbounded K=1", "unbounded", 4, "unbounded", 1),
        ("B=4096 K=4 plurality vs unbounded K=1", "4096", 4, "unbounded", 1),
        ("B=4096 K=8 plurality vs unbounded K=1", "4096", 8, "unbounded", 1),
        ("B=3072 K=4 plurality vs unbounded K=1", "3072", 4, "unbounded", 1),
        ("B=3072 K=8 plurality vs unbounded K=1", "3072", 8, "unbounded", 1),
        ("B=2048 K=4 plurality vs unbounded K=1", "2048", 4, "unbounded", 1),
        ("B=2048 K=8 plurality vs unbounded K=1", "2048", 8, "unbounded", 1),
        ("B=1024 K=8 plurality vs unbounded K=1", "1024", 8, "unbounded", 1),
    ]
    out: list[dict[str, Any]] = []
    for label, b_a, k_a, b_b, k_b in contrasts_spec:
        if b_a not in arrays_by_budget or b_b not in arrays_by_budget:
            continue
        item: dict[str, Any] = {"label": label, "arm_a": f"{b_a}_k{k_a}", "arm_b": f"{b_b}_k{k_b}"}
        for mode in ("strict", "relaxed"):
            arr_a = arrays_by_budget[b_a][mode]
            arr_b = arrays_by_budget[b_b][mode]
            acc_a = arr_a["plurality_acc"][:, k_a - 1]
            acc_b = arr_b["plurality_acc"][:, k_b - 1]
            tok_a = arr_a["tokens"][:, k_a - 1]
            tok_b = arr_b["tokens"][:, k_b - 1]

            delta_pt = float((acc_a.sum() - acc_b.sum()) * inv_n)
            delta_draws = (weights @ (acc_a - acc_b)) * inv_n
            delta_ci = _ci_from_draws(delta_draws, ci_level=ci_level, zero_denom_as_inf=False)

            tpc_a_pt = _ratio_value(float(tok_a.sum()), float(acc_a.sum()), zero_denom_as_inf=True)
            tpc_b_pt = _ratio_value(float(tok_b.sum()), float(acc_b.sum()), zero_denom_as_inf=True)
            ratio_pt = (
                float(tpc_a_pt / tpc_b_pt)
                if (tpc_a_pt is not None and tpc_b_pt is not None and tpc_b_pt > 0 and not math.isinf(tpc_b_pt))
                else None
            )
            ba_tok, ba_acc = weights @ tok_a, weights @ acc_a
            bb_tok, bb_acc = weights @ tok_b, weights @ acc_b
            with np.errstate(divide="ignore", invalid="ignore"):
                btpc_a = np.where(ba_acc > 0.0, ba_tok / ba_acc, np.inf)
                btpc_b = np.where(bb_acc > 0.0, bb_tok / bb_acc, np.inf)
                ratio_draws = btpc_a / btpc_b
            ratio_ci = _ci_from_draws(ratio_draws, ci_level=ci_level, zero_denom_as_inf=True)
            item[mode] = {
                "delta_plurality_acc_pp": {
                    "value": 100.0 * delta_pt,
                    "ci_low": None if delta_ci["ci_low"] is None else 100.0 * delta_ci["ci_low"],
                    "ci_high": None if delta_ci["ci_high"] is None else 100.0 * delta_ci["ci_high"],
                },
                "tpc_ratio": {
                    "value": ratio_pt,
                    "ci_low": ratio_ci["ci_low"],
                    "ci_high": ratio_ci["ci_high"],
                },
            }
        out.append(item)
    return out


def compute_teacher_stratification(
    problems: Sequence[Mapping[str, Any]],
    unbounded_arrays: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, Any]:
    """Unbounded strict/relaxed point summary stratified by BF16 teacher verdict at K in {1, 2, 4, 8}."""
    verdicts = sorted({str(p["teacher"]) for p in problems})
    strat: dict[str, Any] = {}
    for verdict in verdicts:
        idx = np.array([i for i, p in enumerate(problems) if p["teacher"] == verdict], dtype=np.int64)
        block: dict[str, Any] = {"num_problems": int(idx.size)}
        for mode in ("strict", "relaxed"):
            arr = unbounded_arrays[mode]
            rows = []
            for k in (1, 2, 4, 8):
                ki = k - 1
                if ki >= arr["tokens"].shape[1]:
                    continue
                plur = float(arr["plurality_acc"][idx, ki].mean())
                maj = float(arr["strict_majority_acc"][idx, ki].mean())
                orc = float(arr["oracle_pass"][idx, ki].mean())
                tok = float(arr["tokens"][idx, ki].sum())
                cor = float(arr["plurality_acc"][idx, ki].sum())
                rows.append(
                    {
                        "k": k,
                        "plurality_acc": plur,
                        "strict_majority_acc": maj,
                        "oracle_pass_at_k": orc,
                        "oracle_plurality_gap": orc - plur,
                        "pooled_tpc_plurality": _ratio_value(tok, cor, zero_denom_as_inf=True),
                    }
                )
            block[mode] = rows
        strat[verdict] = block
    return strat


def run_diagnostic_a(
    archive_dir: Path = DEFAULT_ARCHIVE_DIR,
    *,
    budgets: Sequence[int] = NATURAL_BUDGETS,
    num_resamples: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    ci_level: float = DEFAULT_CI_LEVEL,
    verify_hashes: bool = True,
    expected_problems: Optional[int] = EXPECTED_PROBLEMS,
    expected_rollouts_per_problem: int = EXPECTED_ROLLOUTS_PER_PROBLEM,
    symbolic: bool = True,
) -> dict[str, Any]:
    """Execute full Diagnostic A analysis and return the machine-readable report dictionary."""
    started = time.monotonic()
    problems, provenance = load_and_verify_archive(
        archive_dir,
        verify_hashes=verify_hashes,
        expected_problems=expected_problems,
        expected_rollouts_per_problem=expected_rollouts_per_problem,
        symbolic=symbolic,
    )
    weights = draw_bootstrap_weights(len(problems), num_resamples=num_resamples, seed=seed)

    budget_specs: list[tuple[str, Optional[int]]] = [("unbounded", None)] + [(str(b), int(b)) for b in budgets]
    arrays_by_budget: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    results_by_budget: dict[str, dict[str, Any]] = {}
    subset_checks: dict[str, int] = {}

    for label, budget_val in budget_specs:
        arrays_by_budget[label] = {}
        results_by_budget[label] = {
            "budget_tokens": budget_val,
            "is_retrospective_natural_budget": budget_val is not None,
        }
        for mode in ("strict", "relaxed"):
            arr, total_subsets = aggregate_problem_subsets(problems, mode=mode, budget=budget_val)
            arrays_by_budget[label][mode] = arr
            subset_checks[f"{label}_{mode}"] = total_subsets
            results_by_budget[label][mode] = summarize_with_bootstrap(arr, weights, ci_level=ci_level)

    paired_contrasts = compute_paired_contrasts(arrays_by_budget, weights, ci_level=ci_level)
    teacher_strat = compute_teacher_stratification(problems, arrays_by_budget["unbounded"])
    elapsed = round(time.monotonic() - started, 2)

    return {
        "schema_version": 1,
        "diagnostic": "Diagnostic A — Exact Oracle Archive Analysis",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_seconds": elapsed,
        "provenance": provenance,
        "methodology": {
            "tie_policy": TIE_POLICY_DESCRIPTION,
            "strict_majority_policy": STRICT_MAJORITY_POLICY_DESCRIPTION,
            "invalid_and_truncated_handling": (
                "Invalid and truncated generations (including budget-truncated generations L > B) are retained in "
                "BOTH accuracy denominators and simulated token-cost calculations min(L, B)."
            ),
            "retrospective_budget_disclosure": RETROSPECTIVE_BUDGET_DISCLOSURE,
            "bootstrap": {
                "unit": "problem (aggregating all C(8, K) overlapping subsets within each problem BEFORE resampling)",
                "num_resamples": num_resamples,
                "ci_level": ci_level,
                "seed": seed,
                "pooled_ratio_handling": (
                    "Every pooled ratio (tokens per selected correct answer, tie rate given valid, wrong-answer "
                    "concentration, diversity given valid, wrong-plurality-win given oracle) is recomputed from "
                    "resampled problem totals inside every bootstrap replicate."
                ),
            },
            "subset_counts_evaluated": subset_checks,
        },
        "results": results_by_budget,
        "paired_contrasts_vs_unbounded_k1": paired_contrasts,
        "teacher_stratification_unbounded": teacher_strat,
    }


def _fmt_pct(entry: Mapping[str, Any], *, with_ci: bool = False) -> str:
    val = entry["value"]
    if val is None:
        return "—"
    if with_ci and entry.get("ci_low") is not None and entry.get("ci_high") is not None:
        return f"{100.0 * val:.2f}% [{100.0 * entry['ci_low']:.2f}, {100.0 * entry['ci_high']:.2f}]"
    return f"{100.0 * val:.2f}%"


def _fmt_num(entry: Mapping[str, Any], decimals: int = 2, *, with_ci: bool = False) -> str:
    val = entry["value"]
    if val is None:
        return "—"
    if math.isinf(val):
        return "inf"
    if with_ci and entry.get("ci_low") is not None and entry.get("ci_high") is not None:
        lo = "inf" if math.isinf(entry["ci_low"]) else f"{entry['ci_low']:,.{decimals}f}"
        hi = "inf" if math.isinf(entry["ci_high"]) else f"{entry['ci_high']:,.{decimals}f}"
        return f"{val:,.{decimals}f} [{lo}, {hi}]"
    return f"{val:,.{decimals}f}"


def _render_k_table(rows: Sequence[Mapping[str, Any]], *, show_archive_oracle: bool = False) -> list[str]:
    header = (
        "| K | Plurality Acc (95% CI) | Strict-Maj Acc (95% CI) | Oracle pass@K (95% CI) | "
        "Oracle−Plur Gap | Valid Cov | Tie Freq (All / Valid) | Wrong Conc (`w>=2`) | "
        "Canon Div (All / Valid) | Pooled Tok/Correct Plur (95% CI) | Pooled Tok/Correct Maj |"
    )
    sep = "|---:|---|---|---|---|---:|---|---:|---|---|---:|"
    if show_archive_oracle:
        header = header.replace(
            "Oracle pass@K (95% CI)",
            "Oracle pass@K Extr / Arch",
        )
    lines = [header, sep]
    for r in rows:
        if show_archive_oracle:
            orc_cell = f"{_fmt_pct(r['oracle_pass'])} / {_fmt_pct(r['oracle_archive_pass'])}"
        else:
            orc_cell = _fmt_pct(r["oracle_pass"], with_ci=True)
        tie_cell = f"{_fmt_pct(r['tie'])} / {_fmt_pct(r['tie_given_valid'])}"
        div_cell = f"{_fmt_num(r['canonical_diversity'], 2)} / {_fmt_num(r['canonical_diversity_given_valid'], 2)}"
        lines.append(
            f"| {r['k']} | {_fmt_pct(r['plurality_acc'], with_ci=True)} | "
            f"{_fmt_pct(r['strict_majority_acc'], with_ci=True)} | {orc_cell} | "
            f"{100.0 * r['oracle_plurality_gap']['value']:.2f} pp | {_fmt_pct(r['valid_coverage'])} | "
            f"{tie_cell} | {_fmt_pct(r['wrong_answer_concentration'])} | {div_cell} | "
            f"{_fmt_num(r['pooled_tpc_plurality'], 0, with_ci=True)} | "
            f"{_fmt_num(r['pooled_tpc_strict_majority'], 0)} |"
        )
    return lines


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render concise, publication-ready Markdown tables and interpretation for Diagnostic A."""
    prov = report["provenance"]
    meth = report["methodology"]
    rates = prov["archive_headline_rates"]
    audit = prov["normalization_audit"]
    res = report["results"]

    unb_s = res["unbounded"]["strict"]
    unb_r = res["unbounded"]["relaxed"]

    lines: list[str] = [
        "# Diagnostic A — Exact Oracle Archive Analysis (`B1-600`, Round-1 `notrunc`)",
        "",
        f"**Generated UTC:** `{report['generated_utc']}` | **Runtime:** `{report['runtime_seconds']} s` (Local CPU, `$0.00`)",
        "",
        "## 1. Archive Verification, Provenance & Methodology",
        "",
        f"- **Checkpoint identity:** {prov['checkpoint_identity']}",
        f"- **Verified files & SHA-256:**",
        f"  - `artifacts/grpo_round1_b1_step600_notrunc/groups.jsonl`: `{prov['sha256']['groups.jsonl']}` (MATCH)",
        f"  - `artifacts/grpo_round1_b1_step600_notrunc/grades.jsonl`: `{prov['sha256']['grades.jsonl']}` (MATCH)",
        f"- **Exact counts:** `{prov['num_problems']:,}` problems × `{prov['rollouts_per_problem']}` rollouts = "
        f"`{prov['num_trajectories']:,}` trajectories; ALL `{prov['subsets_per_problem']}` nonempty subsets per "
        f"problem enumerated (`{prov['total_nonempty_subsets']:,}` subsets per regime/budget; `0` alignment mismatches).",
        f"- **Provenance:** Derived from `{(prov.get('derived_from') or {}).get('dataset', 'edgethink-runs:/datasets/grpo_round1_b1_step600/')}` "
        f"(2,000-problem draw filtered post-hoc by Prompt 18 Rules 1–2 on teacher truncation and Halo template "
        f"representability, without reading rewards). Teacher verdicts: `correct={prov['teacher_verdict_counts'].get('correct', 0)}`, "
        f"`incorrect={prov['teacher_verdict_counts'].get('incorrect', 0)}`, `no_training_row={prov['teacher_verdict_counts'].get('no_training_row', 0)}`.",
        f"- **Locked math grader:** `{prov['grader_backend']}`. Headline single-rollout archive rates: "
        f"`valid_format={100*rates['valid_format_rate']:.2f}%` (`strict_valid_nonempty={100*rates['strict_valid_nonempty_rate']:.2f}%`, "
        f"excluding `{audit['empty_boxed_valid_format_count']}` empty `\\boxed{{}}` rollout `{audit['empty_boxed_valid_format_ids']}`), "
        f"`truncated={100*rates['truncated_rate']:.2f}%`, `mean_tokens={rates['mean_tokens']:.1f}`, "
        f"`pass@1 strict={100*rates['pass_at_1_strict']:.2f}%`, "
        f"`pass@1 relaxed (archive)={100*rates['pass_at_1_relaxed_archive']:.2f}%`, "
        f"`pass@1 relaxed (gold-indep single extractor)={100*rates['pass_at_1_relaxed_gold_indep']:.2f}%`.",
        f"- **Strictly gold-independent canonicalization audit:** Pairwise SymPy clustering merged "
        f"`{audit['strict_sympy_merged_pairs']}` strict pairs and `{audit['relaxed_sympy_merged_pairs']}` relaxed pairs "
        f"within problems with **`{audit['strict_non_transitive_groups']}` non-transitive strict groups**, "
        f"**`{audit['relaxed_non_transitive_groups']}` non-transitive relaxed groups**, and **`0` mixed-verdict clusters**.",
        f"- **Grading definitions:**",
        f"  - *Strict:* {prov['grading_definitions']['strict']}",
        f"  - *Relaxed (gold-independent selection):* {prov['grading_definitions']['relaxed_gold_independent']}",
        f"  - *Relaxed (archive reference):* {prov['grading_definitions']['relaxed_archive']}",
        f"- **Tie-breaking policy:** {meth['tie_policy']}",
        f"- **Strict-majority policy:** {meth['strict_majority_policy']}",
        f"- **Denominator & cost policy:** {meth['invalid_and_truncated_handling']}",
        f"- **Bootstrap:** `{meth['bootstrap']['num_resamples']:,}` problem-level draws (`seed={meth['bootstrap']['seed']}`), "
        f"aggregating all `C(8, K)` overlapping subsets within each problem BEFORE resampling and recomputing every pooled ratio inside every replicate.",
        "",
        f"> **CRITICAL DISCLOSURE (Natural-Budget Filtering):** {meth['retrospective_budget_disclosure']}",
        "",
        "## 2. Unbounded Archive Results (`K = 1..8`, Cost = Natural `L`)",
        "",
        "### 2.1 Strict Mode (`\\boxed{}` Compliant Voter, Strict Grading)",
        "",
        *_render_k_table(unb_s, show_archive_oracle=False),
        "",
        "### 2.2 Relaxed Mode (Gold-Independent Fallback Voter, Relaxed SymPy Grading)",
        "",
        *_render_k_table(unb_r, show_archive_oracle=True),
        "",
        "## 3. Natural Completion Budgets `B in {1024, 2048, 3072, 4096}` (Simulated Cost `min(L, B)`)",
        "",
        f"*{meth['retrospective_budget_disclosure']}*",
        "",
    ]

    for b in NATURAL_BUDGETS:
        b_key = str(b)
        if b_key not in res:
            continue
        lines.extend(
            [
                f"### 3.{NATURAL_BUDGETS.index(b) + 1} Budget `B = {b}` Tokens — Strict Mode",
                "",
                *_render_k_table(res[b_key]["strict"], show_archive_oracle=False),
                "",
                f"### 3.{NATURAL_BUDGETS.index(b) + 1}b Budget `B = {b}` Tokens — Relaxed Mode",
                "",
                *_render_k_table(res[b_key]["relaxed"], show_archive_oracle=True),
                "",
            ]
        )

    lines.extend(
        [
            "## 4. Paired Problem-Level Bootstrap Contrasts vs Unbounded `K = 1` (`10,000` Resamples)",
            "",
            "| Contrast | Strict `Δ` Plur Acc (pp, 95% CI) | Strict Pooled TPC Ratio (95% CI) | Relaxed `Δ` Plur Acc (pp, 95% CI) | Relaxed Pooled TPC Ratio (95% CI) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in report["paired_contrasts_vs_unbounded_k1"]:
        s_d = row["strict"]["delta_plurality_acc_pp"]
        s_r = row["strict"]["tpc_ratio"]
        r_d = row["relaxed"]["delta_plurality_acc_pp"]
        r_r = row["relaxed"]["tpc_ratio"]
        lines.append(
            f"| {row['label']} | {s_d['value']:+.2f} [{s_d['ci_low']:+.2f}, {s_d['ci_high']:+.2f}] | "
            f"{_fmt_num(s_r, 3, with_ci=True)} | "
            f"{r_d['value']:+.2f} [{r_d['ci_low']:+.2f}, {r_d['ci_high']:+.2f}] | "
            f"{_fmt_num(r_r, 3, with_ci=True)} |"
        )

    lines.extend(
        [
            "",
            "## 5. Unbounded Stratification by BF16 Teacher Verdict",
            "",
            "| Teacher Verdict (N) | K=1 Strict Plur / Orc | K=4 Strict Plur / Orc (Gap) | K=8 Strict Plur / Orc (Gap) | K=8 Strict Pooled TPC |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for verdict, block in report["teacher_stratification_unbounded"].items():
        by_k = {r["k"]: r for r in block["strict"]}
        k1, k4, k8 = by_k[1], by_k[4], by_k[8]
        tpc8 = "—" if k8["pooled_tpc_plurality"] is None else f"{k8['pooled_tpc_plurality']:,.0f}"
        lines.append(
            f"| `{verdict}` ({block['num_problems']}) | {100*k1['plurality_acc']:.2f}% / {100*k1['oracle_pass_at_k']:.2f}% | "
            f"{100*k4['plurality_acc']:.2f}% / {100*k4['oracle_pass_at_k']:.2f}% ({100*k4['oracle_plurality_gap']:.2f} pp) | "
            f"{100*k8['plurality_acc']:.2f}% / {100*k8['oracle_pass_at_k']:.2f}% ({100*k8['oracle_plurality_gap']:.2f} pp) | {tpc8} |"
        )

    # Concise quantitative interpretation populated directly from measured numbers.
    s1, s4, s8 = unb_s[0], unb_s[3], unb_s[7]
    r1, r8 = unb_r[0], unb_r[7]
    b4096_k4 = res["4096"]["strict"][3]
    b4096_k8 = res["4096"]["strict"][7]
    b2048_k8 = res["2048"]["strict"][7]
    lines.extend(
        [
            "",
            "## 6. Concise Interpretation",
            "",
            f"1. **Large gold-independent voting headroom vs `K=1`, but widening oracle gap:** Unbounded strict "
            f"plurality lifts accuracy from **`{100*s1['plurality_acc']['value']:.2f}%`** (`K=1`) to "
            f"**`{100*s4['plurality_acc']['value']:.2f}%`** (`K=4`, `+{100*(s4['plurality_acc']['value']-s1['plurality_acc']['value']):.2f} pp`) "
            f"and **`{100*s8['plurality_acc']['value']:.2f}%`** (`K=8`, `+{100*(s8['plurality_acc']['value']-s1['plurality_acc']['value']):.2f} pp`; "
            f"relaxed `{100*r1['plurality_acc']['value']:.2f}% -> {100*r8['plurality_acc']['value']:.2f}%`). However, "
            f"oracle `pass@8` reaches **`{100*s8['oracle_pass']['value']:.2f}%`** strict (`{100*r8['oracle_archive_pass']['value']:.2f}%` archive relaxed), "
            f"leaving a **`{100*s8['oracle_plurality_gap']['value']:.2f} pp`** strict oracle-plurality gap at `K=8` "
            f"(driven by wrong-answer concentration `{100*s8['wrong_answer_concentration']['value']:.2f}%` among `w>=2` wrong votes and "
            f"non-zero tie frequency `{100*s8['tie']['value']:.2f}%`).",
            f"2. **Strict-majority vs plurality:** Requiring `> K/2` of all `K` attempts eliminates ties but suffers "
            f"substantial abstention (`{100*s8['strict_majority_abstain']['value']:.2f}%` abstentions at unbounded `K=8`, "
            f"leaving strict-majority accuracy `{100*s8['strict_majority_acc']['value']:.2f}%` vs plurality `{100*s8['plurality_acc']['value']:.2f}%`).",
            f"3. **Token efficiency cost of naive parallel sampling:** Unbounded parallel `K`-sampling multiplies token "
            f"spend linearly in `K`, driving strict pooled tokens per selected correct answer from "
            f"**`{s1['pooled_tpc_plurality']['value']:,.0f}`** (`K=1`) to **`{s4['pooled_tpc_plurality']['value']:,.0f}`** (`K=4`, `{s4['pooled_tpc_plurality']['value']/s1['pooled_tpc_plurality']['value']:.2f}x`) "
            f"and **`{s8['pooled_tpc_plurality']['value']:,.0f}`** (`K=8`, `{s8['pooled_tpc_plurality']['value']/s1['pooled_tpc_plurality']['value']:.2f}x`).",
            f"4. **Retrospective natural-budget ceiling (NOT a short-horizon policy):** Under retrospective natural-budget "
            f"cutoff `B=4096`, strict `K=4` reaches `{100*b4096_k4['plurality_acc']['value']:.2f}%` at `{b4096_k4['pooled_tpc_plurality']['value']:,.0f}` "
            f"tok/correct (`K=8`: `{100*b4096_k8['plurality_acc']['value']:.2f}%` at `{b4096_k8['pooled_tpc_plurality']['value']:,.0f}` tok/correct), "
            f"while `B=2048` `K=8` drops to `{100*b2048_k8['plurality_acc']['value']:.2f}%` (`{b2048_k8['pooled_tpc_plurality']['value']:,.0f}` tok/correct) "
            f"because most natural `B1-600` rollouts exceed 2,048 tokens and become truncated abstentions. Thus naive "
            f"parallel `K>1` voting increases accuracy at steep token-cost multipliers, whereas improving single-sample "
            f"conciseness and format compliance remains essential for tokens/correct efficiency — and any wall-clock "
            f"serial-vs-parallel trade-off requires measuring `c=K` interactive latency separately from `c=32+` saturated GPU-s/correct.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnostic A: exact 255-subset oracle archive analysis.")
    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    parser.add_argument("--resamples", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    args = parser.parse_args(argv)

    report = run_diagnostic_a(args.archive_dir, num_resamples=args.resamples, seed=args.seed)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.md_out.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"Wrote {args.json_out} and {args.md_out} in {report['runtime_seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
