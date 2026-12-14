"""Unified post-training and inference-time attribution analysis from archived item-level results.

Computes verified paired contrasts across the full EdgeThink causal chain:
  1. Stock BF16 vs untrained Stock W4-8 and Stock W4-4 (Frozen-710)
  2. Stock BF16 vs Stage-1 continuous BF16 master (Frozen-710, W4-STE-trained master)
  3. Stock W4-8 vs Trained W4-8 (Frozen-710)
  4. Stock W4-4 vs Trained W4-4 (Frozen-710)
  5. Stage-1 continuous BF16 master vs Trained W4-8 and Trained W4-4 (Frozen-710)
  6. Stage-1 continuous BF16 master vs H3-Affine-4 (Frozen-710; H3-Affine-4 descends from trained master)
  7. H3-Affine-4 vs H3-QAT-4 (Frozen-710, Seed-0 and 3-seed prompt-clustered)
  8. H3 standalone vs Balanced Verified V2 (S1 live replication, Final-300 archived decomposition,
     Cal-36 exploratory screening, V3-A 120-item validation aggregate)
  9. V2 vs V3-A on their separate 120-item targeted validation population (H3-QAT-4 & Stock BF16)

Strictly read-only; refuses any owner-gold or sealed-gold input path; never invents unavailable
estimates. Outputs machine-readable JSON, flat CSV, and a human-readable Markdown attribution report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys

import numpy as np
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import unboxed_answer_audit as unboxed  # noqa: E402

SCHEMA_VERSION = "edgethink.post_training_attribution.v1"
SUITES = ("ifeval", "mmlu_pro_non_math", "dev_math", "bfcl_tool_use")
EXPECTED_SUITE_SIZES = {
    "ifeval": 160,
    "mmlu_pro_non_math": 240,
    "dev_math": 150,
    "bfcl_tool_use": 160,
}
FORBIDDEN_PATH_TOKENS = ("owner_gold", "sealed_gold", "gold_items", "sealed_eval", "_owner_")


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    display_name: str
    dir_prefix: str
    available_seeds: tuple[int, ...]
    training_stage: str
    parent_checkpoint: str
    is_trained: bool
    quantization: str
    ple_precision: str
    lineage_note: str


ARM_CATALOG: dict[str, ArmSpec] = {
    "stock_bf16": ArmSpec(
        arm_id="stock_bf16",
        display_name="Stock BF16",
        dir_prefix="stock_bf16",
        available_seeds=(0, 1, 2),
        training_stage="untrained_stock",
        parent_checkpoint="google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        is_trained=False,
        quantization="BF16 (unquantized)",
        ple_precision="BF16",
        lineage_note="Untrained official Gemma-4 E4B-it reference checkpoint.",
    ),
    "stock_w4_8": ArmSpec(
        arm_id="stock_w4_8",
        display_name="Stock W4-8 (untrained)",
        dir_prefix="stock_w4_marlin_ple_int8",
        available_seeds=(0, 1, 2),
        training_stage="untrained_ptq",
        parent_checkpoint="stock_bf16",
        is_trained=False,
        quantization="Symmetric W4 Marlin (168 core linear layers)",
        ple_precision="INT8",
        lineage_note="Untrained symmetric W4 PTQ + INT8 PLE applied directly to Stock BF16.",
    ),
    "stock_w4_4": ArmSpec(
        arm_id="stock_w4_4",
        display_name="Stock W4-4 (untrained)",
        dir_prefix="stock_w4_marlin_ple_int4",
        available_seeds=(0,),
        training_stage="untrained_ptq",
        parent_checkpoint="stock_bf16",
        is_trained=False,
        quantization="Symmetric W4 Marlin (168 core linear layers)",
        ple_precision="INT4",
        lineage_note="Untrained symmetric W4 PTQ + INT4 PLE applied directly to Stock BF16. Only Seed-0 archived.",
    ),
    "stage1_bf16_master": ArmSpec(
        arm_id="stage1_bf16_master",
        display_name="Stage-1 Continuous BF16 Master (conv_w4_bf16_master)",
        dir_prefix="conv_w4_bf16_master",
        available_seeds=(0,),
        training_stage="stage1_w4_ste_qat_master",
        parent_checkpoint="stock_bf16",
        is_trained=True,
        quantization="BF16 unquantized export of W4-STE-trained Stage-1 master (acb4226f)",
        ple_precision="BF16",
        lineage_note=(
            "CONFOUNDING NOTE: Continuous BF16 shadow weights from Stage-1 W4 STE QAT + SFT/KL "
            "(conv_w4_23), NOT pure unquantized BF16 SFT. Only Seed-0 archived."
        ),
    ),
    "trained_w4_8": ArmSpec(
        arm_id="trained_w4_8",
        display_name="Trained W4-8 (conv_w4_marlin_ple_int8)",
        dir_prefix="conv_w4_marlin_ple_int8",
        available_seeds=(0,),
        training_stage="stage1_w4_ste_qat_packed",
        parent_checkpoint="stage1_bf16_master",
        is_trained=True,
        quantization="Symmetric W4 Marlin (168 core linear layers)",
        ple_precision="INT8",
        lineage_note="Stage-1 W4-STE-trained master packed to W4 Marlin + INT8 PLE. Only Seed-0 archived.",
    ),
    "trained_w4_4": ArmSpec(
        arm_id="trained_w4_4",
        display_name="Trained W4-4 (conv_w4_marlin_ple_int4)",
        dir_prefix="conv_w4_marlin_ple_int4",
        available_seeds=(0, 1, 2),
        training_stage="stage1_w4_ste_qat_packed",
        parent_checkpoint="stage1_bf16_master",
        is_trained=True,
        quantization="Symmetric W4 Marlin (168 core linear layers)",
        ple_precision="INT4",
        lineage_note="Stage-1 W4-STE-trained master packed to W4 Marlin + INT4 PLE (5.73 GiB).",
    ),
    "h3_affine_4": ArmSpec(
        arm_id="h3_affine_4",
        display_name="H3-Affine-4 (conv_w4_h3_affine_ple_int4)",
        dir_prefix="conv_w4_h3_affine_ple_int4",
        available_seeds=(0, 1, 2),
        training_stage="stage1_trained_master_plus_h3_ptq",
        parent_checkpoint="stage1_bf16_master",
        is_trained=True,
        quantization="Mixed W3/W4 (42 W3 affine Humming down_proj + 126 W4 Marlin)",
        ple_precision="INT4",
        lineage_note=(
            "CRITICAL LINEAGE / CONFOUNDING FLAG: H3-Affine-4 already descends from the trained "
            "Stage-1 conv_w4_23 continuous master (acb4226f). It is a post-Stage-1 H3 quantization "
            "bridge, NOT an untrained control."
        ),
    ),
    "h3_qat_4": ArmSpec(
        arm_id="h3_qat_4",
        display_name="H3-QAT-4 (Flagship)",
        dir_prefix="h3_qat_ple_int4",
        available_seeds=(0, 1, 2),
        training_stage="stage2_h3_affine_qat",
        parent_checkpoint="h3_affine_4",
        is_trained=True,
        quantization="Mixed W3/W4 (42 W3 affine Humming down_proj + 126 W4 Marlin)",
        ple_precision="INT4",
        lineage_note=(
            "Frozen flagship H3-QAT-4: Stage-2 H3-specific affine QAT (Wave D, 785 steps) initialized "
            "from Stage-1 master / H3-Affine-4 geometry (5.51 GiB, SHA-256 83f8829e...)."
        ),
    ),
    "google_w4_qat": ArmSpec(
        arm_id="google_w4_qat",
        display_name="Google Official W4 QAT (Reference)",
        dir_prefix="google_qat_w4a16",
        available_seeds=(0, 1, 2),
        training_stage="external_official_qat",
        parent_checkpoint="google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa",
        is_trained=True,
        quantization="Google official W4A16 CT Marlin (253 layers)",
        ple_precision="BF16 (unquantized)",
        lineage_note="External official Google W4 QAT checkpoint (10.72 GiB).",
    ),
}


def assert_non_gold_path(path: Path) -> None:
    """Fail-loud guard preventing access to any owner-gold or sealed-gold file."""
    low = path.as_posix().lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise ValueError(f"Refusing restricted gold/sealed path: {path}")
    parts = [p.lower() for p in path.parts]
    if "reference" in parts:
        raise ValueError(f"Refusing restricted reference/ directory path: {path}")


def exact_mcnemar_two_sided(b_rescues: int, a_regressions: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts (b, c)."""
    if b_rescues < 0 or a_regressions < 0:
        raise ValueError(f"Negative discordant counts: b={b_rescues}, c={a_regressions}")
    n = b_rescues + a_regressions
    if n == 0:
        return 1.0
    k = min(b_rescues, a_regressions)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def paired_bootstrap_binary(
    vec_a: Sequence[int],
    vec_b: Sequence[int],
    *,
    n_boot: int = 10000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Paired bootstrap of (B - A) in percentage points plus exact two-sided McNemar test."""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Mismatched vector lengths: {len(vec_a)} vs {len(vec_b)}")
    n = len(vec_a)
    if n == 0:
        raise ValueError("Cannot compute paired bootstrap on empty vector")
    diffs = [int(b) - int(a) for a, b in zip(vec_a, vec_b)]
    acc_a = sum(int(x) for x in vec_a) / n
    acc_b = sum(int(x) for x in vec_b) / n
    obs_pp = 100.0 * (acc_b - acc_a)
    b_wins = sum(1 for d in diffs if d == 1)
    a_wins = sum(1 for d in diffs if d == -1)

    diff_arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots_chunks: list[np.ndarray] = []
    chunk_size = 2000
    remaining = n_boot
    while remaining > 0:
        cur = min(chunk_size, remaining)
        idx = rng.integers(0, n, size=(cur, n))
        boots_chunks.append(100.0 * diff_arr[idx].mean(axis=1))
        remaining -= cur
    boots = np.sort(np.concatenate(boots_chunks))
    ge0 = int(np.sum(boots >= 0.0))
    le0 = int(np.sum(boots <= 0.0))
    ci_lo = float(boots[int(0.025 * n_boot)])
    ci_hi = float(boots[min(n_boot - 1, int(0.975 * n_boot))])
    p_emp = min(1.0, 2.0 * (min(ge0, le0) + 1) / (n_boot + 1))
    return {
        "n": n,
        "correct_a": sum(int(x) for x in vec_a),
        "correct_b": sum(int(x) for x in vec_b),
        "rate_a": round(acc_a, 6),
        "rate_b": round(acc_b, 6),
        "delta_pp": round(obs_pp, 3),
        "ci95_pp": [round(ci_lo, 3), round(ci_hi, 3)],
        "p_emp_two_sided": round(p_emp, 6),
        "b_rescues_over_a": b_wins,
        "b_regressions_vs_a": a_wins,
        "net_b_minus_a": b_wins - a_wins,
        "mcnemar_exact_p": exact_mcnemar_two_sided(b_wins, a_wins),
        "n_boot": n_boot,
        "bootstrap_seed": seed,
    }


def paired_bootstrap_clustered_seeds(
    seed_vecs_a: Sequence[Sequence[int]],
    seed_vecs_b: Sequence[Sequence[int]],
    *,
    n_boot: int = 10000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Prompt-clustered paired bootstrap across K matched inference seeds of fixed checkpoints.

    Resamples prompts with replacement while keeping all K inference seeds per prompt together,
    matching the fixed-checkpoint variance model (inference seeds are not training seeds).
    """
    if len(seed_vecs_a) != len(seed_vecs_b) or not seed_vecs_a:
        raise ValueError("Matched non-empty seed lists required")
    k_seeds = len(seed_vecs_a)
    n_items = len(seed_vecs_a[0])
    for v in list(seed_vecs_a) + list(seed_vecs_b):
        if len(v) != n_items:
            raise ValueError("All seed vectors must have identical item count")

    seed_rates_a = [sum(v) / n_items for v in seed_vecs_a]
    seed_rates_b = [sum(v) / n_items for v in seed_vecs_b]
    mean_a = sum(seed_rates_a) / k_seeds
    mean_b = sum(seed_rates_b) / k_seeds
    sd_a = statistics.stdev(seed_rates_a) if k_seeds > 1 else 0.0
    sd_b = statistics.stdev(seed_rates_b) if k_seeds > 1 else 0.0

    # Prompt-level mean difference across K seeds
    prompt_diffs = [
        sum(seed_vecs_b[s][i] - seed_vecs_a[s][i] for s in range(k_seeds)) / k_seeds
        for i in range(n_items)
    ]
    obs_pp = 100.0 * sum(prompt_diffs) / n_items

    diff_arr = np.asarray(prompt_diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots_chunks: list[np.ndarray] = []
    chunk_size = 2000
    remaining = n_boot
    while remaining > 0:
        cur = min(chunk_size, remaining)
        idx = rng.integers(0, n_items, size=(cur, n_items))
        boots_chunks.append(100.0 * diff_arr[idx].mean(axis=1))
        remaining -= cur
    boots = np.sort(np.concatenate(boots_chunks))
    ge0 = int(np.sum(boots >= 0.0))
    le0 = int(np.sum(boots <= 0.0))
    ci_lo = float(boots[int(0.025 * n_boot)])
    ci_hi = float(boots[min(n_boot - 1, int(0.975 * n_boot))])
    p_emp = min(1.0, 2.0 * (min(ge0, le0) + 1) / (n_boot + 1))

    # Also compute exact McNemar on Seed-0 (binary single-draw pairing) for transparency
    seed0_b_wins = sum(1 for a, b in zip(seed_vecs_a[0], seed_vecs_b[0]) if b == 1 and a == 0)
    seed0_a_wins = sum(1 for a, b in zip(seed_vecs_a[0], seed_vecs_b[0]) if a == 1 and b == 0)
    return {
        "n_prompts": n_items,
        "n_seeds": k_seeds,
        "rate_a_mean": round(mean_a, 6),
        "rate_a_sd_across_seeds": round(sd_a, 6),
        "rate_b_mean": round(mean_b, 6),
        "rate_b_sd_across_seeds": round(sd_b, 6),
        "seed_rates_a": [round(x, 6) for x in seed_rates_a],
        "seed_rates_b": [round(x, 6) for x in seed_rates_b],
        "delta_pp": round(obs_pp, 3),
        "ci95_pp": [round(ci_lo, 3), round(ci_hi, 3)],
        "p_emp_two_sided": round(p_emp, 6),
        "seed0_b_rescues_over_a": seed0_b_wins,
        "seed0_b_regressions_vs_a": seed0_a_wins,
        "seed0_mcnemar_exact_p": exact_mcnemar_two_sided(seed0_b_wins, seed0_a_wins),
        "mcnemar_note": (
            "Exact McNemar is defined on binary single-seed pairs (reported for Seed-0); "
            "3-seed inference uses prompt-clustered paired bootstrap."
        ),
        "n_boot": n_boot,
        "bootstrap_seed": seed,
    }


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni family-wise error adjustment."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(items):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        adjusted[key] = round(running_max, 6)
    return adjusted


def load_dev_math_suite(suites_dir: Path) -> dict[str, Mapping[str, Any]]:
    """Load non-sealed Frozen-710 dev_math.jsonl answers for relaxed unboxed grading."""
    path = suites_dir / "dev_math.jsonl"
    assert_non_gold_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"dev_math suite not found: {path}")
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_id = {str(r["id"]): r for r in rows}
    if len(by_id) != EXPECTED_SUITE_SIZES["dev_math"]:
        raise ValueError(f"Expected {EXPECTED_SUITE_SIZES['dev_math']} dev_math items, got {len(by_id)}")
    return by_id


def load_seed_run(run_dir: Path, math_suite: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Load and validate one Frozen-710 seed directory (reports.json, summary.json, completions)."""
    assert_non_gold_path(run_dir)
    summary_path = run_dir / "summary.json"
    reports_path = run_dir / "reports.json"
    math_comp_path = run_dir / "completions_dev_math.jsonl"
    for req in (summary_path, reports_path, math_comp_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required archived file: {req}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    reports = json.loads(reports_path.read_text(encoding="utf-8"))
    math_comps = {
        str(r["id"]).partition("::")[2] if "::" in str(r["id"]) else str(r["id"]): r
        for r in (json.loads(ln) for ln in math_comp_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }

    suite_ids: dict[str, list[str]] = {}
    suite_strict: dict[str, list[int]] = {}
    for suite in SUITES:
        items = reports[suite]["items"]
        if len(items) != EXPECTED_SUITE_SIZES[suite]:
            raise ValueError(
                f"{run_dir.name}/{suite}: expected {EXPECTED_SUITE_SIZES[suite]} items, got {len(items)}"
            )
        suite_ids[suite] = [str(it["id"]) for it in items]
        suite_strict[suite] = [1 if bool(it["correct"]) else 0 for it in items]

    # Exact dev_math relaxed grading (matches score_bench_22f.py & w3_asym_confirm_21b1.py)
    dev_math_relaxed: list[int] = []
    dev_math_valid_format: list[int] = []
    dev_math_truncated: list[int] = []
    dev_math_tokens: list[int] = []
    for item in reports["dev_math"]["items"]:
        iid = str(item["id"])
        comp = math_comps[iid]
        ok_strict = bool(item["correct"])
        vf = bool(item["valid_format"])
        trunc = bool(comp["truncated"])
        ok_relaxed = ok_strict
        if not ok_strict and not vf and not trunc:
            ok_relaxed = unboxed.relaxed_match(str(comp["text"]), str(math_suite[iid]["answer"])) is not None
        dev_math_relaxed.append(1 if ok_relaxed else 0)
        dev_math_valid_format.append(1 if vf else 0)
        dev_math_truncated.append(1 if trunc else 0)
        dev_math_tokens.append(int(comp["num_tokens"]))

    pooled_ids: list[str] = []
    pooled_strict: list[int] = []
    pooled_relaxed: list[int] = []
    for suite in SUITES:
        pooled_ids.extend(f"{suite}::{iid}" for iid in suite_ids[suite])
        pooled_strict.extend(suite_strict[suite])
        if suite == "dev_math":
            pooled_relaxed.extend(dev_math_relaxed)
        else:
            pooled_relaxed.extend(suite_strict[suite])

    # Fingerprint first 3 dev_math completion texts to verify distinct draws across seeds
    sample_texts = [str(math_comps[iid]["text"]) for iid in suite_ids["dev_math"][:3]]

    return {
        "run_dir_name": run_dir.name,
        "backend": summary.get("backend"),
        "is_mock_backend": bool(summary.get("is_mock_backend", False)),
        "math_grader_backend": summary.get("math_grader_backend"),
        "settings": dict(summary.get("settings") or {}),
        "suite_ids": suite_ids,
        "pooled_ids": pooled_ids,
        "vectors": {
            "dev_math_strict": suite_strict["dev_math"],
            "dev_math_relaxed": dev_math_relaxed,
            "ifeval": suite_strict["ifeval"],
            "mmlu_pro_non_math": suite_strict["mmlu_pro_non_math"],
            "bfcl_tool_use": suite_strict["bfcl_tool_use"],
            "pooled_710_strict": pooled_strict,
            "pooled_710_relaxed": pooled_relaxed,
        },
        "diagnostics": {
            "dev_math_boxed_valid_rate": round(sum(dev_math_valid_format) / len(dev_math_valid_format), 6),
            "dev_math_truncated_rate": round(sum(dev_math_truncated) / len(dev_math_truncated), 6),
            "dev_math_mean_tokens": round(sum(dev_math_tokens) / len(dev_math_tokens), 2),
            "dev_math_unboxed_rescues": sum(dev_math_relaxed) - sum(suite_strict["dev_math"]),
        },
        "sample_texts_first3": sample_texts,
    }


def verify_pair_compatibility(
    arm_a: ArmSpec,
    runs_a: Sequence[Mapping[str, Any]],
    arm_b: ArmSpec,
    runs_b: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify population, settings, backend, grader, item pairing, and seed distinctness."""
    if len(runs_a) != len(runs_b) or not runs_a:
        raise ValueError(f"Seed count mismatch for {arm_a.arm_id} vs {arm_b.arm_id}: {len(runs_a)} vs {len(runs_b)}")

    checks: dict[str, Any] = {
        "n_seeds_matched": len(runs_a),
        "backend_matched": True,
        "non_mock_backend": True,
        "math_grader_matched": True,
        "generation_hyperparams_matched": True,
        "item_ids_and_order_matched_all_suites": True,
        "seed_metadata_notes": [],
        "multi_seed_texts_distinct": True,
    }
    expected_hyper = ("max_new_tokens", "temperature", "top_p", "top_k")

    for idx, (ra, rb) in enumerate(zip(runs_a, runs_b)):
        if ra["backend"] != rb["backend"]:
            checks["backend_matched"] = False
        if ra["is_mock_backend"] or rb["is_mock_backend"]:
            checks["non_mock_backend"] = False
        if ra["math_grader_backend"] != rb["math_grader_backend"]:
            checks["math_grader_matched"] = False
        for k in expected_hyper:
            if ra["settings"].get(k) != rb["settings"].get(k):
                checks["generation_hyperparams_matched"] = False
        if ra["pooled_ids"] != rb["pooled_ids"]:
            checks["item_ids_and_order_matched_all_suites"] = False
        sa_seed = ra["settings"].get("seed")
        sb_seed = rb["settings"].get("seed")
        if sa_seed != sb_seed:
            checks["seed_metadata_notes"].append(
                f"seed_slot_{idx}: summary.json recorded seed={sa_seed} ({ra['run_dir_name']}) vs "
                f"seed={sb_seed} ({rb['run_dir_name']}); score_bench_22f rescoring defaulted seed=0 on "
                "later arms while underlying completion texts across seed0/1/2 are verified distinct."
            )

    for label, runs in ((arm_a.arm_id, runs_a), (arm_b.arm_id, runs_b)):
        if len(runs) > 1:
            for i in range(len(runs)):
                for j in range(i + 1, len(runs)):
                    if runs[i]["sample_texts_first3"] == runs[j]["sample_texts_first3"]:
                        checks["multi_seed_texts_distinct"] = False

    hard_ok = all(
        checks[k]
        for k in (
            "backend_matched",
            "non_mock_backend",
            "math_grader_matched",
            "generation_hyperparams_matched",
            "item_ids_and_order_matched_all_suites",
            "multi_seed_texts_distinct",
        )
    )
    if not hard_ok:
        raise ValueError(f"Pair compatibility verification FAILED for {arm_a.arm_id} vs {arm_b.arm_id}: {checks}")
    checks["verified_pass"] = True
    checks["grader_details"] = {
        "backend": runs_a[0]["backend"],
        "math_grader_backend": runs_a[0]["math_grader_backend"],
        "generation_settings": {k: runs_a[0]["settings"].get(k) for k in expected_hyper},
        "strict_vs_relaxed_rule": (
            "Strict requires valid boxed answer in dev_math; relaxed additionally accepts an unboxed "
            "closing answer via unboxed_answer_audit.relaxed_match on non-truncated dev_math items. "
            "IFEval, MMLU-Pro non-math, and BFCL have strict programmatic grading only."
        ),
    }
    return checks


def compute_frozen710_contrast(
    *,
    contrast_id: str,
    group_label: str,
    arm_a: ArmSpec,
    arm_b: ArmSpec,
    loaded_runs: Mapping[str, list[dict[str, Any]]],
    use_3seed: bool,
    confounding_status: str,
    confounding_note: str,
    causal_interpretation: str,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute a verified Frozen-710 paired contrast (Seed-0 or 3-seed prompt-clustered)."""
    if use_3seed:
        if len(loaded_runs[arm_a.arm_id]) < 3 or len(loaded_runs[arm_b.arm_id]) < 3:
            return {
                "contrast_id": contrast_id,
                "group": group_label,
                "status": "UNAVAILABLE",
                "availability_reason": (
                    f"3-seed pairing requires 3 archived seeds on both arms; archived seeds: "
                    f"{arm_a.arm_id}={len(loaded_runs[arm_a.arm_id])}, "
                    f"{arm_b.arm_id}={len(loaded_runs[arm_b.arm_id])}."
                ),
                "arm_a": arm_a.arm_id,
                "arm_b": arm_b.arm_id,
                "population": "Frozen-710 (3-seed prompt-clustered)",
                "confounding_status": confounding_status,
                "confounding_note": confounding_note,
            }
        runs_a = loaded_runs[arm_a.arm_id][:3]
        runs_b = loaded_runs[arm_b.arm_id][:3]
    else:
        runs_a = loaded_runs[arm_a.arm_id][:1]
        runs_b = loaded_runs[arm_b.arm_id][:1]

    verification = verify_pair_compatibility(arm_a, runs_a, arm_b, runs_b)
    metrics_out: dict[str, Any] = {}
    metric_keys = (
        "pooled_710_strict",
        "pooled_710_relaxed",
        "dev_math_strict",
        "dev_math_relaxed",
        "ifeval",
        "mmlu_pro_non_math",
        "bfcl_tool_use",
    )
    for m_idx, mk in enumerate(metric_keys):
        if use_3seed:
            metrics_out[mk] = paired_bootstrap_clustered_seeds(
                [r["vectors"][mk] for r in runs_a],
                [r["vectors"][mk] for r in runs_b],
                n_boot=n_boot,
                seed=seed + m_idx * 17,
            )
        else:
            metrics_out[mk] = paired_bootstrap_binary(
                runs_a[0]["vectors"][mk],
                runs_b[0]["vectors"][mk],
                n_boot=n_boot,
                seed=seed + m_idx * 17,
            )

    return {
        "contrast_id": contrast_id,
        "group": group_label,
        "status": "AVAILABLE",
        "direction": f"{arm_b.display_name} minus {arm_a.display_name}",
        "arm_a": {
            "arm_id": arm_a.arm_id,
            "display_name": arm_a.display_name,
            "training_stage": arm_a.training_stage,
            "parent_checkpoint": arm_a.parent_checkpoint,
            "is_trained": arm_a.is_trained,
            "quantization": arm_a.quantization,
            "ple_precision": arm_a.ple_precision,
            "lineage_note": arm_a.lineage_note,
        },
        "arm_b": {
            "arm_id": arm_b.arm_id,
            "display_name": arm_b.display_name,
            "training_stage": arm_b.training_stage,
            "parent_checkpoint": arm_b.parent_checkpoint,
            "is_trained": arm_b.is_trained,
            "quantization": arm_b.quantization,
            "ple_precision": arm_b.ple_precision,
            "lineage_note": arm_b.lineage_note,
        },
        "population": "Frozen-710 (3-seed prompt-clustered)" if use_3seed else "Frozen-710 (Seed-0)",
        "seeds_used": [0, 1, 2] if use_3seed else [0],
        "verification": verification,
        "confounding_status": confounding_status,
        "confounding_note": confounding_note,
        "causal_interpretation": causal_interpretation,
        "metrics": metrics_out,
    }


def descriptive_recovery_fraction(
    *,
    label: str,
    baseline_rate: float,
    degraded_rate: float,
    recovered_rate: float,
    formula_desc: str,
    caveat: str,
) -> dict[str, Any]:
    """Compute a descriptive recovery ratio (never an inferential causal CI)."""
    drop = baseline_rate - degraded_rate
    gain = recovered_rate - degraded_rate
    if abs(drop) < 1e-9:
        frac = None
        note = "Zero baseline degradation; recovery fraction undefined."
    else:
        frac = round(gain / drop, 4)
        note = (
            "Descriptive ratio of point estimates (gain / initial_drop); unstable when denominator "
            "is small or crosses zero; interpret jointly with paired CIs."
        )
    return {
        "label": label,
        "formula": formula_desc,
        "baseline_pct": round(100.0 * baseline_rate, 2),
        "degraded_pct": round(100.0 * degraded_rate, 2),
        "recovered_pct": round(100.0 * recovered_rate, 2),
        "initial_drop_pp": round(100.0 * drop, 2),
        "recovery_gain_pp": round(100.0 * gain, 2),
        "net_vs_baseline_pp": round(100.0 * (recovered_rate - baseline_rate), 2),
        "descriptive_recovery_fraction": frac,
        "descriptive_recovery_pct": round(100.0 * frac, 1) if frac is not None else None,
        "method_note": note,
        "caveat": caveat,
    }


def build_inference_time_contrasts(
    *,
    s1_h3_path: Optional[Path],
    plan_b_report_path: Optional[Path],
    b1r_report_path: Optional[Path],
    v3a_h3_path: Optional[Path],
    v3a_bf16_path: Optional[Path],
) -> dict[str, Any]:
    """Ingest archived inference-time (H3 standalone vs BV V2, and V2 vs V3-A) contrasts cleanly."""
    out: dict[str, Any] = {"h3_standalone_vs_balanced_verified_v2": [], "v2_vs_v3a_validation": []}

    # --- 8a. S1 live operational replication on Final-300 240 roots ---
    if s1_h3_path and s1_h3_path.is_file():
        assert_non_gold_path(s1_h3_path)
        s1 = json.loads(s1_h3_path.read_text(encoding="utf-8"))
        c = s1["contrasts"]["live_balanced_verified_vs_live_standalone_k1"]
        ov = c["overall"]
        out["h3_standalone_vs_balanced_verified_v2"].append(
            {
                "contrast_id": "C8a_h3_standalone_vs_bv_v2_s1_live_240",
                "status": "AVAILABLE",
                "source_file": s1_h3_path.name,
                "population": "Final-300 primary roots (n=240; live S1 operational timing replication)",
                "lineage_and_settings": (
                    "Identical frozen H3-QAT-4 checkpoint (83f8829e...) + frozen B1-R v2 policy "
                    "(ef7feea9...), live vLLM server on RTX PRO 6000, programmatic grader (strict=relaxed)."
                ),
                "pairing_verification": {
                    "n_items": ov["n"],
                    "exact_c0_text_match_count": c["exact_c0_text_match_count"],
                    "exact_c0_text_match_rate": c["exact_c0_text_match_rate"],
                    "pairing_note": (
                        "Paired on the exact 240 root prompts, but executed as independent live server "
                        "runs (not replay over identical c0 draws; exact c0 text match 17.08%)."
                    ),
                },
                "confounding_status": "CLEAN_LIVE_PAIRED_PROMPT_REPLICATION",
                "confounding_note": (
                    "Independent live runs capture end-to-end operational stochasticity plus wall-clock "
                    "and sandbox latency; not family-clustered (root-level paired McNemar & bootstrap)."
                ),
                "overall": ov,
                "by_domain": c["by_domain"],
            }
        )
    else:
        out["h3_standalone_vs_balanced_verified_v2"].append(
            {
                "contrast_id": "C8a_h3_standalone_vs_bv_v2_s1_live_240",
                "status": "UNAVAILABLE",
                "availability_reason": "s1_paired_contrasts_h3_qat_4.json not provided or missing.",
            }
        )

    # --- 8b. Final-300 primary replay report (plan_b_final_report.json) ---
    if plan_b_report_path and plan_b_report_path.is_file():
        assert_non_gold_path(plan_b_report_path)
        pb = json.loads(plan_b_report_path.read_text(encoding="utf-8"))
        arms = pb["arms_and_modes"]
        holm = pb["family_clustered_contrasts_holm"]
        fs = arms["h3_qat_4::fast_standalone"]
        bc = arms["h3_qat_4::balanced_core"]
        bv = arms["h3_qat_4::balanced_verified"]
        dv = arms["h3_qat_4::deep_verified"]
        out["h3_standalone_vs_balanced_verified_v2"].append(
            {
                "contrast_id": "C8b_h3_standalone_vs_bv_v2_final300_primary_240",
                "status": "PARTIAL_DECOMPOSED_ONLY",
                "source_file": plan_b_report_path.name,
                "population": "Final-300 primary roots (n=240, 38 families; sealed primary confirmation)",
                "lineage_and_settings": (
                    "Frozen H3-QAT-4 + frozen B1-R v2 policy (ef7feea9...), single-draw trajectory reuse "
                    "audit verified, deterministic programmatic grader (strict=relaxed)."
                ),
                "direct_contrast_availability": (
                    "UNAVAILABLE_WITHOUT_OWNER_GOLD: plan_b_final_report.json archives the two prespecified "
                    "stepwise family-clustered Holm contrasts (Balanced Core vs Standalone and Balanced "
                    "Verified vs Balanced Core) plus Deep Verified vs Standalone, but does NOT archive a "
                    "direct Balanced Verified vs Standalone paired CI/McNemar object."
                ),
                "confounding_status": "CLEAN_SEALED_PRIMARY_CONFIRMATORY",
                "confounding_note": (
                    "Prespecified 8-contrast Holm family with 38-family cluster resampling. Note that "
                    "root-paired p-values are narrower than family-clustered p-values."
                ),
                "archived_rates_primary_roots_240": {
                    "h3_standalone_strict": fs["accuracy"]["strict_accuracy_primary_roots"],
                    "h3_balanced_core_strict": bc["accuracy"]["strict_accuracy_primary_roots"],
                    "h3_balanced_verified_v2_strict": bv["accuracy"]["strict_accuracy_primary_roots"],
                    "h3_deep_verified_v2_strict": dv["accuracy"]["strict_accuracy_primary_roots"],
                    "implied_total_delta_bv_minus_standalone_pp": round(
                        100.0
                        * (
                            bv["accuracy"]["strict_accuracy_primary_roots"]
                            - fs["accuracy"]["strict_accuracy_primary_roots"]
                        ),
                        3,
                    ),
                },
                "archived_family_clustered_holm_components": {
                    "h3_balanced_core_vs_h3_standalone": holm["h3_balanced_core_vs_h3_standalone"],
                    "h3_balanced_verified_vs_h3_balanced_core": holm["h3_balanced_verified_vs_h3_balanced_core"],
                    "h3_deep_verified_vs_h3_standalone": holm["h3_deep_verified_vs_h3_standalone"],
                },
            }
        )
    else:
        out["h3_standalone_vs_balanced_verified_v2"].append(
            {
                "contrast_id": "C8b_h3_standalone_vs_bv_v2_final300_primary_240",
                "status": "UNAVAILABLE",
                "availability_reason": "plan_b_final_report.json not provided or missing.",
            }
        )

    # --- 8c. Cal-36 B1-R exploratory calibration screening ---
    if b1r_report_path and b1r_report_path.is_file():
        assert_non_gold_path(b1r_report_path)
        b1r = json.loads(b1r_report_path.read_text(encoding="utf-8"))
        m_fs = b1r["per_model"]["h3_qat_4"]["modes"]["fast_standalone"]
        m_bv = b1r["per_model"]["h3_qat_4"]["modes"]["balanced_verified"]
        resc = int(m_bv["accuracy"]["rescued_vs_standalone_k1"])
        regr = int(m_bv["accuracy"]["regressed_vs_standalone_k1"])
        acc_a = float(m_fs["accuracy"]["strict_accuracy_all"])
        acc_b = float(m_bv["accuracy"]["strict_accuracy_all"])
        out["h3_standalone_vs_balanced_verified_v2"].append(
            {
                "contrast_id": "C8c_h3_standalone_vs_bv_v2_cal36_screening",
                "status": "AVAILABLE_AGGREGATE_AND_MCNEMAR_ONLY",
                "source_file": b1r_report_path.name,
                "population": "Cal-36 calibration screening set (n=36 roots, 25 families)",
                "confounding_status": "CONFOUNDED_CALIBRATION_SELECTION",
                "confounding_note": (
                    "Cal-36 was used to screen and freeze the B1-R v2 policy thresholds; accuracy gain "
                    "on Cal-36 is exploratory/in-sample and must NOT be treated as confirmatory. "
                    "Item-level paired bootstrap CI is UNAVAILABLE from aggregate JSON alone."
                ),
                "n": int(m_bv["counts"]["n_total"]),
                "rate_a": round(acc_a, 6),
                "rate_b": round(acc_b, 6),
                "delta_pp": round(100.0 * (acc_b - acc_a), 3),
                "b_rescues_over_a": resc,
                "b_regressions_vs_a": regr,
                "net_b_minus_a": resc - regr,
                "mcnemar_exact_p": exact_mcnemar_two_sided(resc, regr),
                "paired_bootstrap_ci95_pp": None,
            }
        )

    # --- 8d & 9. V3-A 120-item targeted validation population ---
    for arm_label, p_v3a in (("h3_qat_4", v3a_h3_path), ("stock_bf16", v3a_bf16_path)):
        if not (p_v3a and p_v3a.is_file()):
            out["v2_vs_v3a_validation"].append(
                {
                    "contrast_id": f"C9_v2_vs_v3a_{arm_label}",
                    "status": "UNAVAILABLE",
                    "availability_reason": f"v3a_validation_scored_{arm_label}.json not found.",
                }
            )
            continue
        assert_non_gold_path(p_v3a)
        vd = json.loads(p_v3a.read_text(encoding="utf-8"))
        if arm_label == "h3_qat_4":
            g0 = vd["groups"]["overall_120"]
            out["h3_standalone_vs_balanced_verified_v2"].append(
                {
                    "contrast_id": "C8d_h3_standalone_vs_bv_v2_v3a_val_120",
                    "status": "AVAILABLE_AGGREGATE_ONLY",
                    "source_file": p_v3a.name,
                    "population": "Separate V3-A targeted validation population (n=120: 40 pH + 40 series + 40 control)",
                    "confounding_status": "SEPARATE_TARGETED_POPULATION_REPLAY",
                    "confounding_note": (
                        "Replay over K=3 pool on a targeted 2-family + control validation set (NOT Final-300). "
                        "Per-item paired rescues/regressions for standalone vs BV V2 are UNAVAILABLE in the "
                        "archived aggregate JSON without owner gold; only marginal totals are reported."
                    ),
                    "n": g0["n_items"],
                    "standalone_k1_correct": g0["standalone_k1_correct"],
                    "standalone_k1_accuracy": g0["standalone_k1_accuracy"],
                    "balanced_verified_v2_correct": g0["balanced_verified_v2_correct"],
                    "balanced_verified_v2_accuracy": g0["balanced_verified_v2_accuracy"],
                    "marginal_delta_pp": round(
                        100.0 * (g0["balanced_verified_v2_accuracy"] - g0["standalone_k1_accuracy"]), 3
                    ),
                    "paired_bootstrap_ci95_pp": None,
                    "mcnemar_exact_p": None,
                }
            )

        slices_out: dict[str, Any] = {}
        for gname, g in vd["groups"].items():
            acc_resc = int(g["v3a_vs_v2_rescues"])
            acc_regr = int(g["v3a_vs_v2_regressions"])
            # False confirmation item McNemar: when V3-A has 0 false confirmations, every V2 false-conf
            # item is strictly a (V2=1, V3A=0) discordant pair and (V2=0, V3A=1) == 0.
            v2_fc_pool = int(g["v2"]["full_k3_pool"]["false_final_confirmations_unique_items"])
            v3_fc_pool = int(g["v3a"]["full_k3_pool"]["false_final_confirmations_unique_items"])
            v2_fc_bv = int(g["v2"]["balanced_verified"]["false_final_confirmations_unique_items"])
            v3_fc_bv = int(g["v3a"]["balanced_verified"]["false_final_confirmations_unique_items"])
            pool_fc_mcnemar = exact_mcnemar_two_sided(v3_fc_pool, v2_fc_pool) if v3_fc_pool == 0 else None
            bv_fc_mcnemar = exact_mcnemar_two_sided(v3_fc_bv, v2_fc_bv) if v3_fc_bv == 0 else None
            slices_out[gname] = {
                "n_items": int(g["n_items"]),
                "v2_bv_correct": int(g["balanced_verified_v2_correct"]),
                "v2_bv_accuracy": g["balanced_verified_v2_accuracy"],
                "v3a_bv_correct": int(g["balanced_verified_v3a_correct"]),
                "v3a_bv_accuracy": g["balanced_verified_v3a_accuracy"],
                "accuracy_rescues_v3a_over_v2": acc_resc,
                "accuracy_regressions_v3a_vs_v2": acc_regr,
                "accuracy_net": int(g["v3a_vs_v2_net_rescues"]),
                "accuracy_delta_pp": round(100.0 * g["v3a_minus_v2_accuracy_paired_bootstrap"]["mean"], 3),
                "accuracy_ci95_pp": [
                    round(100.0 * x, 3) for x in g["v3a_minus_v2_accuracy_paired_bootstrap"]["ci95"]
                ],
                "accuracy_p_emp_two_sided": g["v3a_minus_v2_accuracy_paired_bootstrap"]["p_emp_two_sided"],
                "accuracy_mcnemar_exact_p": exact_mcnemar_two_sided(acc_resc, acc_regr),
                "full_pool_false_conf_items_v2": v2_fc_pool,
                "full_pool_false_conf_items_v3a": v3_fc_pool,
                "full_pool_false_conf_item_delta_pp": round(
                    100.0 * g["v3a_minus_v2_false_conf_item_rate_paired_bootstrap"]["mean"], 3
                ),
                "full_pool_false_conf_item_ci95_pp": [
                    round(100.0 * x, 3) for x in g["v3a_minus_v2_false_conf_item_rate_paired_bootstrap"]["ci95"]
                ],
                "full_pool_false_conf_item_p_emp": g["v3a_minus_v2_false_conf_item_rate_paired_bootstrap"][
                    "p_emp_two_sided"
                ],
                "full_pool_false_conf_mcnemar_exact_p": pool_fc_mcnemar,
                "active_bv_false_conf_items_v2": v2_fc_bv,
                "active_bv_false_conf_items_v3a": v3_fc_bv,
                "active_bv_false_conf_mcnemar_exact_p": bv_fc_mcnemar,
                "tokens_per_item_delta": g["v3a_minus_v2_tokens_per_item_paired_bootstrap"]["mean"],
                "tokens_per_item_ci95": g["v3a_minus_v2_tokens_per_item_paired_bootstrap"]["ci95"],
                "tokens_per_item_p_emp": g["v3a_minus_v2_tokens_per_item_paired_bootstrap"]["p_emp_two_sided"],
            }
        out["v2_vs_v3a_validation"].append(
            {
                "contrast_id": f"C9_v2_vs_v3a_{arm_label}",
                "status": "AVAILABLE",
                "arm_id": arm_label,
                "source_file": p_v3a.name,
                "population": (
                    "Separate V3-A targeted validation population (n=120: 40 pH strong-acid/base mix + "
                    "40 arithmetic/geometric series + 40 unaffected control)"
                ),
                "measurement_mode": "REPLAY_OVER_IDENTICAL_K3_POOL (NOT live wall-clock GPU serving)",
                "confounding_status": "CLEAN_PAIRED_REPLAY_TARGETED_SCOPE_CAVEAT",
                "confounding_note": vd.get("scope_disclosure"),
                "promotion_gates": vd.get("promotion_gates"),
                "slices": slices_out,
            }
        )
    return out


def generate_attribution_report(
    *,
    deploy_dir: Path,
    suites_dir: Path,
    s1_h3_path: Optional[Path],
    plan_b_report_path: Optional[Path],
    b1r_report_path: Optional[Path],
    v3a_h3_path: Optional[Path],
    v3a_bf16_path: Optional[Path],
    n_boot: int = 10000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Run the full unified post-training and inference-time attribution analysis."""
    math_suite = load_dev_math_suite(suites_dir)

    loaded_runs: dict[str, list[dict[str, Any]]] = {}
    arm_summaries: dict[str, Any] = {}
    for arm_id, spec in ARM_CATALOG.items():
        runs: list[dict[str, Any]] = []
        for s in spec.available_seeds:
            rdir = deploy_dir / f"{spec.dir_prefix}_seed{s}"
            runs.append(load_seed_run(rdir, math_suite))
        loaded_runs[arm_id] = runs
        # Seed-0 & 3-seed summary rates
        s0_rates = {k: round(sum(v) / len(v), 6) for k, v in runs[0]["vectors"].items()}
        mean_rates = {
            k: round(sum(sum(r["vectors"][k]) / len(r["vectors"][k]) for r in runs) / len(runs), 6)
            for k in runs[0]["vectors"]
        }
        arm_summaries[arm_id] = {
            "display_name": spec.display_name,
            "archived_seeds": list(spec.available_seeds),
            "training_stage": spec.training_stage,
            "parent_checkpoint": spec.parent_checkpoint,
            "is_trained": spec.is_trained,
            "quantization": spec.quantization,
            "ple_precision": spec.ple_precision,
            "lineage_note": spec.lineage_note,
            "seed0_rates": s0_rates,
            "seed0_diagnostics": runs[0]["diagnostics"],
            "mean_across_available_seeds": mean_rates,
        }

    # All required Frozen-710 contrasts
    contrast_specs: list[dict[str, Any]] = [
        # 1. Stock BF16 vs untrained Stock W4-8 and W4-4
        {
            "contrast_id": "C1a_stock_bf16_vs_stock_w4_8_seed0",
            "group": "1_untrained_ptq_baseline",
            "a": "stock_bf16",
            "b": "stock_w4_8",
            "use_3seed": False,
            "confounding_status": "CLEAN_UNCONFOUNDED_PTQ",
            "confounding_note": "Both untrained; isolates pure symmetric W4 Marlin + INT8 PLE PTQ drop on Seed-0.",
            "causal_interpretation": "Direct quantization degradation of Stock BF16 under W4 Marlin + INT8 PLE.",
        },
        {
            "contrast_id": "C1a_stock_bf16_vs_stock_w4_8_3seed",
            "group": "1_untrained_ptq_baseline",
            "a": "stock_bf16",
            "b": "stock_w4_8",
            "use_3seed": True,
            "confounding_status": "CLEAN_UNCONFOUNDED_PTQ",
            "confounding_note": "3-seed prompt-clustered fixed-checkpoint comparison of Stock BF16 vs untrained Stock W4-8.",
            "causal_interpretation": "Direct 3-seed quantization degradation of Stock BF16 under W4 Marlin + INT8 PLE.",
        },
        {
            "contrast_id": "C1b_stock_bf16_vs_stock_w4_4_seed0",
            "group": "1_untrained_ptq_baseline",
            "a": "stock_bf16",
            "b": "stock_w4_4",
            "use_3seed": False,
            "confounding_status": "CLEAN_UNCONFOUNDED_PTQ",
            "confounding_note": "Both untrained; isolates pure symmetric W4 Marlin + INT4 PLE PTQ drop on Seed-0.",
            "causal_interpretation": "Direct quantization degradation of Stock BF16 under W4 Marlin + INT4 PLE.",
        },
        {
            "contrast_id": "C1b_stock_bf16_vs_stock_w4_4_3seed",
            "group": "1_untrained_ptq_baseline",
            "a": "stock_bf16",
            "b": "stock_w4_4",
            "use_3seed": True,
            "confounding_status": "UNAVAILABLE_SINGLE_SEED_ARCHIVE",
            "confounding_note": "Stock W4-4 was only archived on Seed-0; 3-seed estimate intentionally marked UNAVAILABLE.",
            "causal_interpretation": "Unavailable.",
        },
        # 2. Stock BF16 vs Stage-1 continuous BF16 master
        {
            "contrast_id": "C2_stock_bf16_vs_stage1_bf16_master_seed0",
            "group": "2_stage1_continuous_master",
            "a": "stock_bf16",
            "b": "stage1_bf16_master",
            "use_3seed": False,
            "confounding_status": "CONFOUNDED_STE_NOT_PURE_BF16_SFT",
            "confounding_note": (
                "Stage-1 continuous BF16 master (conv_w4_bf16_master / acb4226f) was trained under W4 STE "
                "QAT + SFT/KL, NOT pure unquantized BF16 SFT. This contrast conflates post-training data/loss "
                "effects with W4-STE weight-space regularization. Only Seed-0 archived."
            ),
            "causal_interpretation": (
                "Net effect of Stage-1 W4-STE training evaluated on its unquantized BF16 shadow weights."
            ),
        },
        # 3. Stock W4-8 vs Trained W4-8
        {
            "contrast_id": "C3_stock_w4_8_vs_trained_w4_8_seed0",
            "group": "3_stage1_trained_vs_stock_w4_8",
            "a": "stock_w4_8",
            "b": "trained_w4_8",
            "use_3seed": False,
            "confounding_status": "CLEAN_MATCHED_PRECISION_STAGE1_EFFECT",
            "confounding_note": (
                "Exact matched deployment precision (W4 Marlin + INT8 PLE); isolates total Stage-1 training "
                "effect (SFT+KL + W4 STE QAT) at W4-8 precision. Only Seed-0 archived for Trained W4-8."
            ),
            "causal_interpretation": "Total Stage-1 post-training gain at matched W4-8 deployment format.",
        },
        # 4. Stock W4-4 vs Trained W4-4
        {
            "contrast_id": "C4_stock_w4_4_vs_trained_w4_4_seed0",
            "group": "4_stage1_trained_vs_stock_w4_4",
            "a": "stock_w4_4",
            "b": "trained_w4_4",
            "use_3seed": False,
            "confounding_status": "CLEAN_MATCHED_PRECISION_STAGE1_EFFECT",
            "confounding_note": (
                "Exact matched deployment precision (W4 Marlin + INT4 PLE); isolates total Stage-1 training "
                "effect (SFT+KL + W4 STE QAT) at W4-4 precision. Only Seed-0 archived for Stock W4-4."
            ),
            "causal_interpretation": "Total Stage-1 post-training gain at matched W4-4 deployment format.",
        },
        # 5. Continuous master vs Trained W4-8 and W4-4
        {
            "contrast_id": "C5a_stage1_master_vs_trained_w4_8_seed0",
            "group": "5_trained_master_quantization_cost",
            "a": "stage1_bf16_master",
            "b": "trained_w4_8",
            "use_3seed": False,
            "confounding_status": "CLEAN_PURE_QUANTIZATION_DROP_ON_TRAINED_MASTER",
            "confounding_note": (
                "Identical trained Stage-1 parent weights (acb4226f); isolates pure W4 Marlin + INT8 PLE "
                "quantization cost after W4-STE training. Only Seed-0 archived."
            ),
            "causal_interpretation": "Residual quantization loss of W4-8 packing on the W4-STE-trained master.",
        },
        {
            "contrast_id": "C5b_stage1_master_vs_trained_w4_4_seed0",
            "group": "5_trained_master_quantization_cost",
            "a": "stage1_bf16_master",
            "b": "trained_w4_4",
            "use_3seed": False,
            "confounding_status": "CLEAN_PURE_QUANTIZATION_DROP_ON_TRAINED_MASTER",
            "confounding_note": (
                "Identical trained Stage-1 parent weights (acb4226f); isolates pure W4 Marlin + INT4 PLE "
                "quantization cost after W4-STE training. Only Seed-0 archived for master."
            ),
            "causal_interpretation": "Residual quantization loss of W4-4 packing on the W4-STE-trained master.",
        },
        # 6. Continuous master vs H3-Affine-4
        {
            "contrast_id": "C6_stage1_master_vs_h3_affine_4_seed0",
            "group": "6_trained_master_to_h3_affine",
            "a": "stage1_bf16_master",
            "b": "h3_affine_4",
            "use_3seed": False,
            "confounding_status": "CONFOUNDED_IF_MISLABELED_UNTRAINED_CLEAN_AS_POST_STAGE1_BRIDGE",
            "confounding_note": (
                "CRITICAL: H3-Affine-4 already descends from the trained Stage-1 continuous master (acb4226f) "
                "and MUST NOT be labeled an untrained control. Relative to stage1_bf16_master, this contrast "
                "cleanly isolates the pure Wave-C H3 mixed W3/W4 affine + INT4 PLE quantization shock on the "
                "already-trained Stage-1 master. Only Seed-0 archived for master."
            ),
            "causal_interpretation": (
                "Pure post-Stage-1 quantization shock from replacing 42 down_proj layers with W3 affine + INT4 PLE."
            ),
        },
        # 7. H3-Affine-4 vs H3-QAT-4
        {
            "contrast_id": "C7_h3_affine_4_vs_h3_qat_4_seed0",
            "group": "7_stage2_h3_qat_recovery",
            "a": "h3_affine_4",
            "b": "h3_qat_4",
            "use_3seed": False,
            "confounding_status": "CLEAN_STAGE2_H3_QAT_RECOVERY_FROM_TRAINED_BRIDGE",
            "confounding_note": (
                "Exact matched deployment geometry (42 W3 Humming + 126 W4 Marlin + INT4 PLE). Note that "
                "baseline H3-Affine-4 is ALREADY Stage-1-trained (not untrained), so this isolates Stage-2 "
                "H3-specific affine QAT (Wave D, 785 steps) incremental recovery on Seed-0."
            ),
            "causal_interpretation": "Incremental Stage-2 H3-QAT recovery over the post-Stage-1 H3-Affine-4 bridge.",
        },
        {
            "contrast_id": "C7_h3_affine_4_vs_h3_qat_4_3seed",
            "group": "7_stage2_h3_qat_recovery",
            "a": "h3_affine_4",
            "b": "h3_qat_4",
            "use_3seed": True,
            "confounding_status": "CLEAN_STAGE2_H3_QAT_RECOVERY_FROM_TRAINED_BRIDGE",
            "confounding_note": (
                "3-seed prompt-clustered matched deployment geometry; isolates Stage-2 H3-QAT (Wave D) "
                "incremental recovery over the Stage-1-trained H3-Affine-4 bridge."
            ),
            "causal_interpretation": "3-seed incremental Stage-2 H3-QAT recovery over H3-Affine-4.",
        },
        # Supplementary end-to-end context checks
        {
            "contrast_id": "S_e2e_stock_bf16_vs_h3_qat_4_3seed",
            "group": "supplementary_end_to_end_context",
            "a": "stock_bf16",
            "b": "h3_qat_4",
            "use_3seed": True,
            "confounding_status": "COMPOSITE_END_TO_END_NET_EFFECT",
            "confounding_note": (
                "Composite end-to-end comparison combining 2.70x memory compression (14.89->5.51 GiB), "
                "Stage-1 W4-STE training, Wave-C H3 compression, and Stage-2 H3-QAT recovery."
            ),
            "causal_interpretation": "End-to-end retention of H3-QAT-4 relative to unquantized Stock BF16.",
        },
        {
            "contrast_id": "S_e2e_google_w4_qat_vs_h3_qat_4_3seed",
            "group": "supplementary_end_to_end_context",
            "a": "google_w4_qat",
            "b": "h3_qat_4",
            "use_3seed": True,
            "confounding_status": "EXTERNAL_BASELINE_DIFFERENT_TRAINING_AND_MEMORY",
            "confounding_note": (
                "External reference comparison: Google W4 QAT is 10.72 GiB (BF16 PLE) vs H3-QAT-4 5.51 GiB "
                "(1.95x smaller, INT4 PLE + 42 W3 Humming layers) with distinct training pipelines."
            ),
            "causal_interpretation": "Net quality difference between 5.51 GiB H3-QAT-4 and 10.72 GiB Google W4 QAT.",
        },
    ]

    frozen710_contrasts: list[dict[str, Any]] = []
    for idx, spec in enumerate(contrast_specs):
        frozen710_contrasts.append(
            compute_frozen710_contrast(
                contrast_id=spec["contrast_id"],
                group_label=spec["group"],
                arm_a=ARM_CATALOG[spec["a"]],
                arm_b=ARM_CATALOG[spec["b"]],
                loaded_runs=loaded_runs,
                use_3seed=bool(spec["use_3seed"]),
                confounding_status=spec["confounding_status"],
                confounding_note=spec["confounding_note"],
                causal_interpretation=spec["causal_interpretation"],
                n_boot=n_boot,
                seed=seed + idx * 1009,
            )
        )

    # Multiplicity adjustment (Holm-Bonferroni) across the 8 primary Seed-0 Frozen-710 causal contrasts
    primary_seed0_ids = {
        "C1a_stock_bf16_vs_stock_w4_8_seed0",
        "C1b_stock_bf16_vs_stock_w4_4_seed0",
        "C2_stock_bf16_vs_stage1_bf16_master_seed0",
        "C3_stock_w4_8_vs_trained_w4_8_seed0",
        "C4_stock_w4_4_vs_trained_w4_4_seed0",
        "C5a_stage1_master_vs_trained_w4_8_seed0",
        "C5b_stage1_master_vs_trained_w4_4_seed0",
        "C6_stage1_master_vs_h3_affine_4_seed0",
        "C7_h3_affine_4_vs_h3_qat_4_seed0",
    }
    holm_families: dict[str, dict[str, float]] = {}
    for mk in ("pooled_710_strict", "pooled_710_relaxed", "dev_math_strict", "dev_math_relaxed", "ifeval", "mmlu_pro_non_math", "bfcl_tool_use"):
        p_mcnemar = {
            c["contrast_id"]: float(c["metrics"][mk]["mcnemar_exact_p"])
            for c in frozen710_contrasts
            if c["status"] == "AVAILABLE" and c["contrast_id"] in primary_seed0_ids
        }
        p_boot = {
            c["contrast_id"]: float(c["metrics"][mk]["p_emp_two_sided"])
            for c in frozen710_contrasts
            if c["status"] == "AVAILABLE" and c["contrast_id"] in primary_seed0_ids
        }
        adj_mc = holm_bonferroni(p_mcnemar)
        adj_bt = holm_bonferroni(p_boot)
        holm_families[mk] = {"mcnemar_holm_p": adj_mc, "bootstrap_holm_p": adj_bt}
        for c in frozen710_contrasts:
            if c["contrast_id"] in adj_mc:
                c["metrics"][mk]["mcnemar_holm_p_family9"] = adj_mc[c["contrast_id"]]
                c["metrics"][mk]["bootstrap_holm_p_family9"] = adj_bt[c["contrast_id"]]

    # Descriptive recovery fractions (Seed-0 exact matched rates)
    r0 = {k: v["seed0_rates"] for k, v in arm_summaries.items()}
    recovery_fractions: list[dict[str, Any]] = []
    for metric_key, metric_label in (
        ("pooled_710_strict", "Pooled-710 strict"),
        ("pooled_710_relaxed", "Pooled-710 relaxed-math"),
        ("dev_math_strict", "dev_math strict"),
        ("dev_math_relaxed", "dev_math relaxed"),
    ):
        recovery_fractions.append(
            descriptive_recovery_fraction(
                label=f"Stage-1 recovery of Stock W4-8 PTQ drop ({metric_label}, Seed-0)",
                baseline_rate=r0["stock_bf16"][metric_key],
                degraded_rate=r0["stock_w4_8"][metric_key],
                recovered_rate=r0["trained_w4_8"][metric_key],
                formula_desc="(Trained_W4_8 - Stock_W4_8) / (Stock_BF16 - Stock_W4_8)",
                caveat="Combines SFT/KL data effect and W4-STE quantization adaptation; Seed-0 single draw.",
            )
        )
        recovery_fractions.append(
            descriptive_recovery_fraction(
                label=f"Stage-1 recovery of Stock W4-4 PTQ drop ({metric_label}, Seed-0)",
                baseline_rate=r0["stock_bf16"][metric_key],
                degraded_rate=r0["stock_w4_4"][metric_key],
                recovered_rate=r0["trained_w4_4"][metric_key],
                formula_desc="(Trained_W4_4 - Stock_W4_4) / (Stock_BF16 - Stock_W4_4)",
                caveat="Combines SFT/KL data effect and W4-STE quantization adaptation; Seed-0 single draw.",
            )
        )
        recovery_fractions.append(
            descriptive_recovery_fraction(
                label=f"Stage-2 H3-QAT recovery of Wave-C H3-Affine-4 shock ({metric_label}, Seed-0)",
                baseline_rate=r0["stage1_bf16_master"][metric_key],
                degraded_rate=r0["h3_affine_4"][metric_key],
                recovered_rate=r0["h3_qat_4"][metric_key],
                formula_desc="(H3_QAT_4 - H3_Affine_4) / (Stage1_Master - H3_Affine_4)",
                caveat=(
                    "H3-Affine-4 already descends from Stage-1 master; measures Stage-2 Wave-D H3-QAT "
                    "recovery of the Wave-C H3 quantization drop (Seed-0)."
                ),
            )
        )

    inference_contrasts = build_inference_time_contrasts(
        s1_h3_path=s1_h3_path,
        plan_b_report_path=plan_b_report_path,
        b1r_report_path=b1r_report_path,
        v3a_h3_path=v3a_h3_path,
        v3a_bf16_path=v3a_bf16_path,
    )

    return {
        "schema": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "owner_gold_accessed": False,
        "methodological_disclosures": {
            "fixed_checkpoint_variance": (
                "All Frozen-710 confidence intervals resample prompts with checkpoints fixed. They quantify "
                "item-sampling and inference-seed uncertainty, NOT training-seed variance."
            ),
            "multiplicity_caveat": (
                "Nine post-training Seed-0 Frozen-710 contrasts across 7 correlated metrics (63 tests) plus "
                "inference-time contrasts create substantial multiplicity. Holm-Bonferroni p-values are "
                "reported within each metric across the 9 primary Seed-0 contrasts; nominal p < 0.05 without "
                "Holm survival should be treated as exploratory."
            ),
            "strict_vs_relaxed_distinction": (
                "Frozen-710 dev_math reports both strict (boxed answer required) and relaxed (accepts an "
                "unboxed closing answer on non-truncated completions via unboxed_answer_audit.relaxed_match). "
                "IFEval, MMLU-Pro non-math, BFCL, Final-300, S1, and V3-A use deterministic programmatic grading."
            ),
            "confounded_contrasts_summary": [
                "C2 (Stock BF16 vs Stage-1 BF16 Master): Master trained under W4 STE + SFT/KL, not pure BF16 SFT.",
                "C6 (Stage-1 Master vs H3-Affine-4): H3-Affine-4 already descends from trained Stage-1 master (acb4226f); NOT an untrained control.",
                "C8c (Cal-36 B1-R screening): Exploratory policy-selection set; in-sample upward bias.",
                "C8d & C9 (V3-A validation 120): Targeted 2-family + control replay population; NOT Final-300 and NOT live wall-clock serving.",
            ],
            "single_seed_availability_gaps": [
                "Stock W4-4 (stock_w4_marlin_ple_int4): Seed-0 only (3-seed UNAVAILABLE).",
                "Stage-1 BF16 Master (conv_w4_bf16_master): Seed-0 only (3-seed UNAVAILABLE).",
                "Trained W4-8 (conv_w4_marlin_ple_int8): Seed-0 only (3-seed UNAVAILABLE).",
                "Final-300 direct H3 Balanced Verified vs Standalone paired CI/McNemar: UNAVAILABLE without owner gold (archived only as stepwise Core vs Standalone + Verified vs Core).",
                "V3-A validation 120 H3 Standalone vs Balanced Verified V2 paired CI/McNemar: UNAVAILABLE in aggregate JSON without owner gold.",
            ],
        },
        "arm_summaries": arm_summaries,
        "frozen710_contrasts": frozen710_contrasts,
        "holm_bonferroni_family9_seed0": holm_families,
        "descriptive_recovery_fractions": recovery_fractions,
        "inference_time_contrasts": inference_contrasts,
    }


def flatten_to_csv_rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Flatten all available and unavailable attribution contrasts into a clean CSV table."""
    rows: list[dict[str, Any]] = []
    for c in report["frozen710_contrasts"]:
        if c["status"] != "AVAILABLE":
            rows.append(
                {
                    "contrast_id": c["contrast_id"],
                    "population": c["population"],
                    "metric": "ALL",
                    "status": c["status"],
                    "arm_a": c["arm_a"],
                    "arm_b": c["arm_b"],
                    "n_items": "",
                    "n_seeds": "",
                    "rate_a_pct": "",
                    "rate_b_pct": "",
                    "delta_pp": "",
                    "ci95_lo_pp": "",
                    "ci95_hi_pp": "",
                    "p_boot_two_sided": "",
                    "b_rescues": "",
                    "b_regressions": "",
                    "mcnemar_exact_p": "",
                    "mcnemar_holm_p": "",
                    "confounding_status": c["confounding_status"],
                    "notes": c.get("availability_reason", ""),
                }
            )
            continue
        for mk, m in c["metrics"].items():
            is_3s = "n_seeds" in m
            ra = m["rate_a_mean"] if is_3s else m["rate_a"]
            rb = m["rate_b_mean"] if is_3s else m["rate_b"]
            rows.append(
                {
                    "contrast_id": c["contrast_id"],
                    "population": c["population"],
                    "metric": mk,
                    "status": c["status"],
                    "arm_a": c["arm_a"]["arm_id"],
                    "arm_b": c["arm_b"]["arm_id"],
                    "n_items": m["n_prompts"] if is_3s else m["n"],
                    "n_seeds": m["n_seeds"] if is_3s else 1,
                    "rate_a_pct": round(100.0 * ra, 2),
                    "rate_b_pct": round(100.0 * rb, 2),
                    "delta_pp": m["delta_pp"],
                    "ci95_lo_pp": m["ci95_pp"][0],
                    "ci95_hi_pp": m["ci95_pp"][1],
                    "p_boot_two_sided": m["p_emp_two_sided"],
                    "b_rescues": m["seed0_b_rescues_over_a"] if is_3s else m["b_rescues_over_a"],
                    "b_regressions": m["seed0_b_regressions_vs_a"] if is_3s else m["b_regressions_vs_a"],
                    "mcnemar_exact_p": m["seed0_mcnemar_exact_p"] if is_3s else m["mcnemar_exact_p"],
                    "mcnemar_holm_p": m.get("mcnemar_holm_p_family9", ""),
                    "confounding_status": c["confounding_status"],
                    "notes": c["confounding_note"],
                }
            )

    # Inference-time C8 contrasts
    for c8 in report["inference_time_contrasts"]["h3_standalone_vs_balanced_verified_v2"]:
        cid = c8["contrast_id"]
        if cid == "C8a_h3_standalone_vs_bv_v2_s1_live_240" and c8["status"] == "AVAILABLE":
            ov = c8["overall"]
            rows.append(
                {
                    "contrast_id": cid,
                    "population": c8["population"],
                    "metric": "strict_overall_240",
                    "status": c8["status"],
                    "arm_a": "h3_live_standalone_k1",
                    "arm_b": "h3_live_balanced_verified_v2",
                    "n_items": ov["n"],
                    "n_seeds": 1,
                    "rate_a_pct": round(100.0 * ov["acc_a"], 2),
                    "rate_b_pct": round(100.0 * ov["acc_b"], 2),
                    "delta_pp": ov["delta_pp"],
                    "ci95_lo_pp": ov["ci95_pp"][0],
                    "ci95_hi_pp": ov["ci95_pp"][1],
                    "p_boot_two_sided": ov["p_emp_two_sided"],
                    "b_rescues": ov["b_rescues_over_a"],
                    "b_regressions": ov["b_regressions_vs_a"],
                    "mcnemar_exact_p": ov["mcnemar_exact_p"],
                    "mcnemar_holm_p": "",
                    "confounding_status": c8["confounding_status"],
                    "notes": c8["pairing_verification"]["pairing_note"],
                }
            )
        elif cid == "C8b_h3_standalone_vs_bv_v2_final300_primary_240" and c8["status"] == "PARTIAL_DECOMPOSED_ONLY":
            for comp_name, comp in c8["archived_family_clustered_holm_components"].items():
                rows.append(
                    {
                        "contrast_id": f"{cid}::{comp_name}",
                        "population": c8["population"],
                        "metric": "strict_primary_roots_240_38fam",
                        "status": "AVAILABLE_ARCHIVED_COMPONENT",
                        "arm_a": comp_name.split("_vs_")[1],
                        "arm_b": comp_name.split("_vs_")[0],
                        "n_items": comp["n_items"],
                        "n_seeds": 1,
                        "rate_a_pct": round(100.0 * comp["acc_b"], 2),
                        "rate_b_pct": round(100.0 * comp["acc_a"], 2),
                        "delta_pp": comp["delta_pp"],
                        "ci95_lo_pp": comp["ci_low_pp"],
                        "ci95_hi_pp": comp["ci_high_pp"],
                        "p_boot_two_sided": comp["p_two_sided_family_clustered"],
                        "b_rescues": "",
                        "b_regressions": "",
                        "mcnemar_exact_p": "",
                        "mcnemar_holm_p": comp["p_holm_family_clustered"],
                        "confounding_status": c8["confounding_status"],
                        "notes": "Family-clustered 38-family bootstrap & 8-contrast Holm from plan_b_final_report.json.",
                    }
                )
        elif cid == "C8c_h3_standalone_vs_bv_v2_cal36_screening":
            rows.append(
                {
                    "contrast_id": cid,
                    "population": c8["population"],
                    "metric": "strict_cal36",
                    "status": c8["status"],
                    "arm_a": "h3_fast_standalone",
                    "arm_b": "h3_balanced_verified_v2",
                    "n_items": c8["n"],
                    "n_seeds": 1,
                    "rate_a_pct": round(100.0 * c8["rate_a"], 2),
                    "rate_b_pct": round(100.0 * c8["rate_b"], 2),
                    "delta_pp": c8["delta_pp"],
                    "ci95_lo_pp": "",
                    "ci95_hi_pp": "",
                    "p_boot_two_sided": "",
                    "b_rescues": c8["b_rescues_over_a"],
                    "b_regressions": c8["b_regressions_vs_a"],
                    "mcnemar_exact_p": c8["mcnemar_exact_p"],
                    "mcnemar_holm_p": "",
                    "confounding_status": c8["confounding_status"],
                    "notes": c8["confounding_note"],
                }
            )
        elif cid == "C8d_h3_standalone_vs_bv_v2_v3a_val_120":
            rows.append(
                {
                    "contrast_id": cid,
                    "population": c8["population"],
                    "metric": "strict_v3a_val_120",
                    "status": c8["status"],
                    "arm_a": "h3_standalone_k1",
                    "arm_b": "h3_balanced_verified_v2",
                    "n_items": c8["n"],
                    "n_seeds": 1,
                    "rate_a_pct": round(100.0 * c8["standalone_k1_accuracy"], 2),
                    "rate_b_pct": round(100.0 * c8["balanced_verified_v2_accuracy"], 2),
                    "delta_pp": c8["marginal_delta_pp"],
                    "ci95_lo_pp": "",
                    "ci95_hi_pp": "",
                    "p_boot_two_sided": "",
                    "b_rescues": "",
                    "b_regressions": "",
                    "mcnemar_exact_p": "",
                    "mcnemar_holm_p": "",
                    "confounding_status": c8["confounding_status"],
                    "notes": c8["confounding_note"],
                }
            )

    # Inference-time C9 (V2 vs V3-A) contrasts
    for c9 in report["inference_time_contrasts"]["v2_vs_v3a_validation"]:
        if c9["status"] != "AVAILABLE":
            continue
        for gname, s in c9["slices"].items():
            rows.append(
                {
                    "contrast_id": f"{c9['contrast_id']}::{gname}::accuracy",
                    "population": f"V3-A validation ({gname})",
                    "metric": "balanced_verified_accuracy",
                    "status": "AVAILABLE",
                    "arm_a": f"{c9['arm_id']}_v2",
                    "arm_b": f"{c9['arm_id']}_v3a",
                    "n_items": s["n_items"],
                    "n_seeds": 1,
                    "rate_a_pct": round(100.0 * s["v2_bv_accuracy"], 2),
                    "rate_b_pct": round(100.0 * s["v3a_bv_accuracy"], 2),
                    "delta_pp": s["accuracy_delta_pp"],
                    "ci95_lo_pp": s["accuracy_ci95_pp"][0],
                    "ci95_hi_pp": s["accuracy_ci95_pp"][1],
                    "p_boot_two_sided": s["accuracy_p_emp_two_sided"],
                    "b_rescues": s["accuracy_rescues_v3a_over_v2"],
                    "b_regressions": s["accuracy_regressions_v3a_vs_v2"],
                    "mcnemar_exact_p": s["accuracy_mcnemar_exact_p"],
                    "mcnemar_holm_p": "",
                    "confounding_status": c9["confounding_status"],
                    "notes": "Replay over identical K=3 candidate pool.",
                }
            )
            rows.append(
                {
                    "contrast_id": f"{c9['contrast_id']}::{gname}::false_conf_item_rate",
                    "population": f"V3-A validation ({gname})",
                    "metric": "full_pool_false_conf_item_rate",
                    "status": "AVAILABLE",
                    "arm_a": f"{c9['arm_id']}_v2",
                    "arm_b": f"{c9['arm_id']}_v3a",
                    "n_items": s["n_items"],
                    "n_seeds": 1,
                    "rate_a_pct": round(100.0 * s["full_pool_false_conf_items_v2"] / s["n_items"], 2),
                    "rate_b_pct": round(100.0 * s["full_pool_false_conf_items_v3a"] / s["n_items"], 2),
                    "delta_pp": s["full_pool_false_conf_item_delta_pp"],
                    "ci95_lo_pp": s["full_pool_false_conf_item_ci95_pp"][0],
                    "ci95_hi_pp": s["full_pool_false_conf_item_ci95_pp"][1],
                    "p_boot_two_sided": s["full_pool_false_conf_item_p_emp"],
                    "b_rescues": s["full_pool_false_conf_items_v2"] - s["full_pool_false_conf_items_v3a"],
                    "b_regressions": 0 if s["full_pool_false_conf_items_v3a"] == 0 else "",
                    "mcnemar_exact_p": s["full_pool_false_conf_mcnemar_exact_p"] if s["full_pool_false_conf_mcnemar_exact_p"] is not None else "",
                    "mcnemar_holm_p": "",
                    "confounding_status": c9["confounding_status"],
                    "notes": "Negative delta_pp indicates fewer false final confirmations under V3-A.",
                }
            )
    return rows


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a concise human-readable Markdown attribution report with tables and caveats."""
    lines: list[str] = [
        "# Unified Post-Training and Inference-Time Attribution Analysis",
        "",
        f"- **Schema:** `{report['schema']}`",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        "- **Owner gold accessed:** `false` (all Frozen-710 contrasts computed directly from archived non-sealed item-level reports; sealed Final-300 / S1 / V3-A contrasts ingested strictly from owner-scored aggregate reports)",
        "",
        "## 1. Lineage, Population, Seed & Grader Audit",
        "",
        "| Arm | Stage | Parent Checkpoint | Trained? | Format / PLE | Archived Seeds | Seed-0 Pooled-710 (Strict / Relaxed) | Seed-0 dev_math (Strict / Relaxed) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm_id, a in report["arm_summaries"].items():
        r = a["seed0_rates"]
        seeds_str = ",".join(str(s) for s in a["archived_seeds"])
        lines.append(
            f"| `{arm_id}` | `{a['training_stage']}` | `{a['parent_checkpoint']}` | "
            f"{'Yes' if a['is_trained'] else 'No'} | {a['quantization']} / {a['ple_precision']} | "
            f"{seeds_str} | {100*r['pooled_710_strict']:.2f}% / {100*r['pooled_710_relaxed']:.2f}% | "
            f"{100*r['dev_math_strict']:.2f}% / {100*r['dev_math_relaxed']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "### Critical Lineage & Confounding Disclosures",
            "",
            "1. **`H3-Affine-4` (`conv_w4_h3_affine_ple_int4`) is NOT an untrained control:** it already descends from the trained Stage-1 continuous master (`conv_w4_bf16_master`, `acb4226f`). Contrasts `Stage-1 Master -> H3-Affine-4` isolate the Wave-C H3 compression shock on the trained master; `H3-Affine-4 -> H3-QAT-4` isolates Stage-2 Wave-D H3-QAT incremental recovery.",
            "2. **`Stage-1 Continuous BF16 Master` (`conv_w4_bf16_master`) is NOT pure unquantized BF16 SFT:** it consists of the unquantized BF16 shadow weights produced under W4 STE QAT + SFT/KL.",
            "3. **Inference-seed provenance note:** All Frozen-710 runs used identical `vllm-offline`, `sympy` math grader, `max_new_tokens=8192`, `temperature=1.0`, `top_p=0.95`, `top_k=64`, and verified identical 710 item IDs/order. For rescored 3-seed arms (`Trained W4-4`, `H3-Affine-4`, `H3-QAT-4`, `Google W4 QAT`), `summary.json` recorded default `seed=0`, while direct text comparison confirms distinct stochastic draws across `seed0`, `seed1`, and `seed2`. Single-seed arms (`Stock W4-4`, `Stage-1 BF16 Master`, `Trained W4-8`) are explicitly marked `UNAVAILABLE` for 3-seed contrasts.",
            "4. **Fixed-checkpoint variance & multiplicity:** All bootstrap CIs resample prompts with checkpoints fixed (no training-seed variance). Nine Seed-0 post-training contrasts across 7 metrics carry substantial multiplicity; Holm-Bonferroni adjusted p-values (family of 9 primary Seed-0 contrasts per metric) are reported alongside nominal exact McNemar p-values.",
            "",
            "## 2. Post-Training Attribution Table — Frozen-710 (Pooled-710 Strict & dev_math Strict/Relaxed)",
            "",
            "| Contrast | Seeds | Pooled-710 Strict (A -> B, Delta [95% CI], resc/regr, McNemar p / Holm p) | dev_math Strict (Delta [95% CI], McNemar p) | dev_math Relaxed (Delta [95% CI], McNemar p) | Confounding Status |",
            "|---|---|---|---|---|---|",
        ]
    )
    for c in report["frozen710_contrasts"]:
        if c["status"] != "AVAILABLE":
            lines.append(
                f"| `{c['contrast_id']}` | UNAVAILABLE | *UNAVAILABLE* ({c['availability_reason']}) | — | — | `{c['confounding_status']}` |"
            )
            continue
        p710 = c["metrics"]["pooled_710_strict"]
        dms = c["metrics"]["dev_math_strict"]
        dmr = c["metrics"]["dev_math_relaxed"]
        is_3s = "n_seeds" in p710
        ra = p710["rate_a_mean"] if is_3s else p710["rate_a"]
        rb = p710["rate_b_mean"] if is_3s else p710["rate_b"]
        resc = p710["seed0_b_rescues_over_a"] if is_3s else p710["b_rescues_over_a"]
        regr = p710["seed0_b_regressions_vs_a"] if is_3s else p710["b_regressions_vs_a"]
        mc_p = p710["seed0_mcnemar_exact_p"] if is_3s else p710["mcnemar_exact_p"]
        holm_p = p710.get("mcnemar_holm_p_family9")
        holm_str = f"{holm_p:.4f}" if holm_p is not None else "n/a (3s/supp)"
        dms_mc = dms["seed0_mcnemar_exact_p"] if is_3s else dms["mcnemar_exact_p"]
        dmr_mc = dmr["seed0_mcnemar_exact_p"] if is_3s else dmr["mcnemar_exact_p"]
        if is_3s:
            p710_p_str = f"p_boot={p710['p_emp_two_sided']:.4f}; s0 McN {resc}/{regr} p={mc_p:.4f}"
            dms_p_str = f"p_boot={dms['p_emp_two_sided']:.4f}"
            dmr_p_str = f"p_boot={dmr['p_emp_two_sided']:.4f}"
            seeds_lbl = "3-seed"
        else:
            p710_p_str = f"{resc}/{regr}, McN p={mc_p:.4f} / Holm={holm_str}"
            dms_p_str = f"McN p={dms_mc:.4f}"
            dmr_p_str = f"McN p={dmr_mc:.4f}"
            seeds_lbl = "Seed-0"
        lines.append(
            f"| `{c['contrast_id']}` | {seeds_lbl} | "
            f"{100*ra:.2f}% -> {100*rb:.2f}% (**{p710['delta_pp']:+.2f} pp** [{p710['ci95_pp'][0]:+.2f}, {p710['ci95_pp'][1]:+.2f}], "
            f"{p710_p_str}) | "
            f"{dms['delta_pp']:+.2f} pp [{dms['ci95_pp'][0]:+.2f}, {dms['ci95_pp'][1]:+.2f}] ({dms_p_str}) | "
            f"{dmr['delta_pp']:+.2f} pp [{dmr['ci95_pp'][0]:+.2f}, {dmr['ci95_pp'][1]:+.2f}] ({dmr_p_str}) | "
            f"`{c['confounding_status']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Suite-Level Breakdown — Frozen-710 (IFEval, MMLU-Pro non-math, BFCL Tool Use)",
            "",
            "| Contrast | IFEval (n=160) Delta [95% CI] (McNemar p) | MMLU-Pro non-math (n=240) Delta [95% CI] (McNemar p) | BFCL Tool Use (n=160) Delta [95% CI] (McNemar p) |",
            "|---|---|---|---|",
        ]
    )
    for c in report["frozen710_contrasts"]:
        if c["status"] != "AVAILABLE":
            continue
        parts = []
        for mk in ("ifeval", "mmlu_pro_non_math", "bfcl_tool_use"):
            m = c["metrics"][mk]
            if "n_seeds" in m:
                p_lbl = f"p_boot={m['p_emp_two_sided']:.4f}"
            else:
                p_lbl = f"McN p={m['mcnemar_exact_p']:.4f}"
            parts.append(f"{m['delta_pp']:+.2f} pp [{m['ci95_pp'][0]:+.2f}, {m['ci95_pp'][1]:+.2f}] ({p_lbl})")
        lines.append(f"| `{c['contrast_id']}` | {parts[0]} | {parts[1]} | {parts[2]} |")

    lines.extend(
        [
            "",
            "## 4. Descriptive Recovery Fractions (Point-Estimate Ratios Only)",
            "",
            "| Recovery Quantity | Baseline -> Degraded -> Recovered | Initial Drop | Gain | Descriptive Recovery % |",
            "|---|---|---|---|---|",
        ]
    )
    for rf in report["descriptive_recovery_fractions"]:
        rec_s = f"{rf['descriptive_recovery_pct']:.1f}%" if rf["descriptive_recovery_pct"] is not None else "undefined"
        lines.append(
            f"| {rf['label']} | {rf['baseline_pct']:.2f}% -> {rf['degraded_pct']:.2f}% -> {rf['recovered_pct']:.2f}% | "
            f"{rf['initial_drop_pp']:+.2f} pp | {rf['recovery_gain_pp']:+.2f} pp | {rec_s} |"
        )

    lines.extend(
        [
            "",
            "## 5. Inference-Time Attribution — H3 Standalone vs Balanced Verified V2",
            "",
            "| Source & Population | Standalone -> BV V2 | Delta [95% CI] | Rescues / Regressions | Exact McNemar / Clustered p | Scope & Confounding Status |",
            "|---|---|---|---|---|---|",
        ]
    )
    for c8 in report["inference_time_contrasts"]["h3_standalone_vs_balanced_verified_v2"]:
        cid = c8["contrast_id"]
        if cid == "C8a_h3_standalone_vs_bv_v2_s1_live_240" and c8["status"] == "AVAILABLE":
            ov = c8["overall"]
            lines.append(
                f"| **S1 Live Operational Replication** (Final-300 roots, n={ov['n']}) | "
                f"{100*ov['acc_a']:.2f}% -> {100*ov['acc_b']:.2f}% | **{ov['delta_pp']:+.2f} pp** [{ov['ci95_pp'][0]:+.2f}, {ov['ci95_pp'][1]:+.2f}] | "
                f"{ov['b_rescues_over_a']}/{ov['b_regressions_vs_a']} | McNemar p={ov['mcnemar_exact_p']:.6f} | `{c8['confounding_status']}` |"
            )
        elif cid == "C8b_h3_standalone_vs_bv_v2_final300_primary_240" and c8["status"] == "PARTIAL_DECOMPOSED_ONLY":
            r = c8["archived_rates_primary_roots_240"]
            comps = c8["archived_family_clustered_holm_components"]
            c_core = comps["h3_balanced_core_vs_h3_standalone"]
            c_ver = comps["h3_balanced_verified_vs_h3_balanced_core"]
            lines.append(
                f"| **Final-300 Primary Replay** (240 roots, 38 families; direct CI unavailable without gold) | "
                f"{100*r['h3_standalone_strict']:.2f}% -> {100*r['h3_balanced_verified_v2_strict']:.2f}% | "
                f"**{r['implied_total_delta_bv_minus_standalone_pp']:+.2f} pp** (Core {c_core['delta_pp']:+.2f} [{c_core['ci_low_pp']:+.2f},{c_core['ci_high_pp']:+.2f}] + Ver {c_ver['delta_pp']:+.2f} [{c_ver['ci_low_pp']:+.2f},{c_ver['ci_high_pp']:+.2f}]) | "
                f"UNAVAILABLE (sealed) | Core p_fc={c_core['p_two_sided_family_clustered']:.4f}; Ver p_fc={c_ver['p_two_sided_family_clustered']:.4f} (root p={c_ver['p_two_sided_root_paired']:.4f}) | `{c8['confounding_status']}` |"
            )
        elif cid == "C8c_h3_standalone_vs_bv_v2_cal36_screening":
            lines.append(
                f"| **Cal-36 B1-R Screening** (n={c8['n']}, 25 families) | "
                f"{100*c8['rate_a']:.2f}% -> {100*c8['rate_b']:.2f}% | {c8['delta_pp']:+.2f} pp (CI UNAVAILABLE) | "
                f"{c8['b_rescues_over_a']}/{c8['b_regressions_vs_a']} | McNemar p={c8['mcnemar_exact_p']:.4f} | `{c8['confounding_status']}` |"
            )
        elif cid == "C8d_h3_standalone_vs_bv_v2_v3a_val_120":
            lines.append(
                f"| **V3-A Validation Set** (separate targeted n={c8['n']}) | "
                f"{100*c8['standalone_k1_accuracy']:.2f}% -> {100*c8['balanced_verified_v2_accuracy']:.2f}% | "
                f"{c8['marginal_delta_pp']:+.2f} pp (paired CI UNAVAILABLE) | UNAVAILABLE | UNAVAILABLE | `{c8['confounding_status']}` |"
            )

    lines.extend(
        [
            "",
            "## 6. Verifier Attribution — V2 vs V3-A (Separate 120-Item Targeted Validation Population, Replay Only)",
            "",
            "| Model & Slice (n) | BV Accuracy (V2 -> V3-A, Delta [95% CI], resc/regr, McNemar p) | Full-Pool False-Conf Items (V2 -> V3-A, Delta [95% CI], McNemar p) | Active BV False-Conf Items (V2 -> V3-A, McNemar p) | Tokens/Item Delta [95% CI] |",
            "|---|---|---|---|---|",
        ]
    )
    for c9 in report["inference_time_contrasts"]["v2_vs_v3a_validation"]:
        if c9["status"] != "AVAILABLE":
            continue
        for gname, s in c9["slices"].items():
            fc_p = f"{s['full_pool_false_conf_mcnemar_exact_p']:.6f}" if s["full_pool_false_conf_mcnemar_exact_p"] is not None else "n/a"
            bv_p = f"{s['active_bv_false_conf_mcnemar_exact_p']:.6f}" if s["active_bv_false_conf_mcnemar_exact_p"] is not None else "n/a"
            lines.append(
                f"| `{c9['arm_id']}` / `{gname}` ({s['n_items']}) | "
                f"{100*s['v2_bv_accuracy']:.2f}% -> {100*s['v3a_bv_accuracy']:.2f}% ({s['accuracy_delta_pp']:+.2f} pp [{s['accuracy_ci95_pp'][0]:+.2f}, {s['accuracy_ci95_pp'][1]:+.2f}], {s['accuracy_rescues_v3a_over_v2']}/{s['accuracy_regressions_v3a_vs_v2']}, p={s['accuracy_mcnemar_exact_p']:.4f}) | "
                f"{s['full_pool_false_conf_items_v2']} -> {s['full_pool_false_conf_items_v3a']} ({s['full_pool_false_conf_item_delta_pp']:+.2f} pp [{s['full_pool_false_conf_item_ci95_pp'][0]:+.2f}, {s['full_pool_false_conf_item_ci95_pp'][1]:+.2f}], p={fc_p}) | "
                f"{s['active_bv_false_conf_items_v2']} -> {s['active_bv_false_conf_items_v3a']} (p={bv_p}) | "
                f"{s['tokens_per_item_delta']:+.1f} [{s['tokens_per_item_ci95'][0]:+.1f}, {s['tokens_per_item_ci95'][1]:+.1f}] |"
            )

    lines.append("")
    return "\n".join(lines)


def _resolve_default_path(candidates: Sequence[Path]) -> Optional[Path]:
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    sibling_orig = REPO_ROOT.parent / "halo-private"
    default_deploy = _resolve_default_path(
        [REPO_ROOT / "artifacts" / "deploy_22f", sibling_orig / "artifacts" / "deploy_22f"]
    )
    default_suites = _resolve_default_path(
        [REPO_ROOT / "artifacts" / "retention_suites", sibling_orig / "artifacts" / "retention_suites"]
    )
    default_s1 = _resolve_default_path(
        [REPO_ROOT.parent / "edgethink_supp_reports" / "s1_paired_contrasts_h3_qat_4.json"]
    )
    default_plan_b = _resolve_default_path(
        [REPO_ROOT.parent / "edgethink_final300_report" / "plan_b_final_report.json"]
    )
    default_b1r = _resolve_default_path(
        [REPO_ROOT.parent / "edgethink_plan_b_outputs" / "b1r_screening_report.json"]
    )

    p = argparse.ArgumentParser(description="Unified post-training & inference-time attribution analysis.")
    p.add_argument("--deploy-dir", type=Path, default=default_deploy, required=default_deploy is None)
    p.add_argument("--suites-dir", type=Path, default=default_suites, required=default_suites is None)
    p.add_argument("--s1-h3-paired", type=Path, default=default_s1)
    p.add_argument("--plan-b-report", type=Path, default=default_plan_b)
    p.add_argument("--b1r-report", type=Path, default=default_b1r)
    p.add_argument("--v3a-h3-scored", type=Path, default=REPO_ROOT / "logs" / "v3a_validation_scored_h3_qat_4.json")
    p.add_argument("--v3a-bf16-scored", type=Path, default=REPO_ROOT / "logs" / "v3a_validation_scored_stock_bf16.json")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261211)
    p.add_argument("--out-json", type=Path, default=REPO_ROOT / "logs" / "post_training_attribution_report.json")
    p.add_argument("--out-csv", type=Path, default=REPO_ROOT / "logs" / "post_training_attribution_table.csv")
    p.add_argument("--out-md", type=Path, default=REPO_ROOT / "docs" / "POST_TRAINING_ATTRIBUTION_ANALYSIS.md")
    args = p.parse_args(argv)

    report = generate_attribution_report(
        deploy_dir=args.deploy_dir,
        suites_dir=args.suites_dir,
        s1_h3_path=args.s1_h3_paired,
        plan_b_report_path=args.plan_b_report,
        b1r_report_path=args.b1r_report,
        v3a_h3_path=args.v3a_h3_scored,
        v3a_bf16_path=args.v3a_bf16_scored,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    rows = flatten_to_csv_rows(report)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "contrast_id",
        "population",
        "metric",
        "status",
        "arm_a",
        "arm_b",
        "n_items",
        "n_seeds",
        "rate_a_pct",
        "rate_b_pct",
        "delta_pp",
        "ci95_lo_pp",
        "ci95_hi_pp",
        "p_boot_two_sided",
        "b_rescues",
        "b_regressions",
        "mcnemar_exact_p",
        "mcnemar_holm_p",
        "confounding_status",
        "notes",
    ]
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    md = render_markdown_report(report)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8", newline="\n")

    print(
        json.dumps(
            {
                "status": "OK",
                "n_frozen710_contrasts": len(report["frozen710_contrasts"]),
                "n_csv_rows": len(rows),
                "out_json": str(args.out_json.relative_to(REPO_ROOT).as_posix()),
                "out_csv": str(args.out_csv.relative_to(REPO_ROOT).as_posix()),
                "out_md": str(args.out_md.relative_to(REPO_ROOT).as_posix()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
