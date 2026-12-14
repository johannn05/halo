"""Build the reproducible 6-stage unified post-training attribution report (CPU-only).

Distinguishes six strictly separated stages on Gemma-4 E4B:
  1. Stock BF16 (pinned google/gemma-4-E4B-it@4ecc2ba6)
  2. Stage-1 W4 QAT-SFT continuous master (conv_w4_bf16_master, acb4226f...,
     evaluated WITHOUT deployment quantization; NOT a conventional unquantized SFT control)
  3. Conventional W4 decoder with INT8 / INT4 PLE (Trained W4-8, Trained W4-4)
  4. H3-Affine-4 (before Wave-D recovery)
  5. H3-QAT-4 (after Wave-D recovery, immutable flagship 83f8829e...)
  6. Test-time verification and adaptive compute (evaluated SEPARATELY from single-shot stages 1-5)

Outputs:
  - Compact machine-readable JSON (zero owner gold or raw prompts exposed)
  - Publication-ready Markdown report with paired bootstrap 95% CIs, exact two-sided
    McNemar tests, Holm-Bonferroni multiplicity adjustments, descriptive capability-loss
    and Wave-D recovery fractions, strict-vs-relaxed math separation, secondary 3-seed
    reference context (never mixed with single-seed arms), and full Option C provenance.

Usage (from repo or isolated worktree root):
  python scripts/edgethink/build_unified_attribution_table.py \
    --deploy-dir ../halo-private/artifacts/deploy_22f \
    --supp-dir ../edgethink_supp_reports \
    --out-json logs/23_w4/unified_six_stage_attribution.json \
    --out-md docs/UNIFIED_POST_TRAINING_ATTRIBUTION.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import numpy as np  # noqa: E402
import w3_asym_confirm_21b1 as confirm  # noqa: E402

SCHEMA_VERSION = "edgethink.unified_six_stage_attribution.v1"
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261205
STEM_SUBJECTS = tuple(confirm.STEM_SUBJECTS)  # ("engineering", "chemistry", "physics")

# Seed-0 Frozen-710 arm specification (strictly matched single-seed primary comparison)
SEED0_ARMS: tuple[dict[str, Any], ...] = (
    {
        "key": "stock_bf16",
        "stage": "Stage 1",
        "stage_order": 1,
        "role": "primary_stage",
        "label": "Stock BF16",
        "dir_name": "stock_bf16_seed0",
        "disk_gib": 14.89,
        "loaded_gib": "15.20-15.36",
        "decoder_bpw": 16.0,
        "ple_precision": "BF16",
        "quantization_note": "Unquantized pinned google/gemma-4-E4B-it@4ecc2ba6",
    },
    {
        "key": "stock_w4_int8",
        "stage": "Ref (Untrained PTQ)",
        "stage_order": 1.1,
        "role": "reference_control",
        "label": "Untrained Stock W4-8",
        "dir_name": "stock_w4_marlin_ple_int8_seed0",
        "disk_gib": 6.99,
        "loaded_gib": "7.49",
        "decoder_bpw": 4.25,
        "ple_precision": "INT8",
        "quantization_note": "Zero-SFT PTQ: symmetric W4 g=64 Marlin + INT8 PLE",
    },
    {
        "key": "stock_w4_int4",
        "stage": "Ref (Untrained PTQ)",
        "stage_order": 1.2,
        "role": "reference_control",
        "label": "Untrained Stock W4-4",
        "dir_name": "stock_w4_marlin_ple_int4_seed0",
        "disk_gib": 5.68,
        "loaded_gib": "6.18",
        "decoder_bpw": 4.25,
        "ple_precision": "INT4",
        "quantization_note": "Zero-SFT PTQ: symmetric W4 g=64 Marlin + INT4 PLE",
    },
    {
        "key": "conv_w4_bf16_master",
        "stage": "Stage 2",
        "stage_order": 2,
        "role": "primary_stage",
        "label": "Stage-1 W4 QAT-SFT Continuous Master (unquantized eval)",
        "dir_name": "conv_w4_bf16_master_seed0",
        "disk_gib": 14.89,
        "loaded_gib": "15.20",
        "decoder_bpw": 16.0,
        "ple_precision": "BF16",
        "quantization_note": (
            "Continuous BF16 master (acb4226f...) from Stage-1 W4 fake-quantized SFT "
            "overlaid onto stock BF16 with NO deployment quantization (quantization=None); "
            "NOT a conventional unquantized SFT control"
        ),
    },
    {
        "key": "conv_w4_int8",
        "stage": "Stage 3a",
        "stage_order": 3.0,
        "role": "primary_stage",
        "label": "Trained W4-8 (W4 decoder + INT8 PLE)",
        "dir_name": "conv_w4_marlin_ple_int8_seed0",
        "disk_gib": 6.99,
        "loaded_gib": "7.49",
        "decoder_bpw": 4.25,
        "ple_precision": "INT8",
        "quantization_note": "Stage-1 conv_w4_23 packed to symmetric W4 g=64 Marlin + INT8 PLE",
    },
    {
        "key": "conv_w4_int4",
        "stage": "Stage 3b",
        "stage_order": 3.5,
        "role": "primary_stage",
        "label": "Trained W4-4 (W4 decoder + INT4 PLE)",
        "dir_name": "conv_w4_marlin_ple_int4_seed0",
        "disk_gib": 5.68,
        "loaded_gib": "6.18",
        "decoder_bpw": 4.25,
        "ple_precision": "INT4",
        "quantization_note": "Stage-1 conv_w4_23 packed to symmetric W4 g=64 Marlin + INT4 PLE",
    },
    {
        "key": "conv_w4_h3_affine_int4",
        "stage": "Stage 4",
        "stage_order": 4,
        "role": "primary_stage",
        "label": "H3-Affine-4 (pre-Wave-D recovery)",
        "dir_name": "conv_w4_h3_affine_ple_int4_seed0",
        "disk_gib": 5.51,
        "loaded_gib": "5.62-5.73",
        "decoder_bpw": 3.88,
        "ple_precision": "INT4",
        "quantization_note": "Stage-1 conv_w4_23 repacked to H3 mixed W3-affine/W4 + INT4 PLE before Wave-D",
    },
    {
        "key": "h3_qat_int4",
        "stage": "Stage 5",
        "stage_order": 5,
        "role": "primary_stage",
        "label": "H3-QAT-4 (post-Wave-D flagship, immutable)",
        "dir_name": "h3_qat_ple_int4_seed0",
        "disk_gib": 5.51,
        "loaded_gib": "5.62-5.73",
        "decoder_bpw": 3.88,
        "ple_precision": "INT4",
        "quantization_note": "Wave-D QAT recovery packed to H3 mixed W3-affine/W4 (Humming+Marlin) + INT4 PLE",
    },
    {
        "key": "google_qat",
        "stage": "Ref (External QAT)",
        "stage_order": 5.5,
        "role": "external_comparator",
        "label": "Google Official W4 QAT",
        "dir_name": "google_qat_w4a16_seed0",
        "disk_gib": 10.72,
        "loaded_gib": "11.08",
        "decoder_bpw": 4.25,
        "ple_precision": "BF16 (uncompressed)",
        "quantization_note": "External comparator: Google W4A16 QAT with uncompressed PLE/embeddings",
    },
)

# Ordered stage-to-stage and cumulative contrasts
CONTRAST_SPECS: tuple[tuple[str, str, str, str], ...] = (
    # Sequential stage transitions (Family A core)
    ("conv_w4_bf16_master", "stock_bf16", "sequential", "Stage 2 - Stage 1 (Stage-1 QAT-SFT continuous master vs Stock BF16)"),
    ("conv_w4_int8", "conv_w4_bf16_master", "sequential", "Stage 3a - Stage 2 (W4 decoder + INT8 PLE deployment from master)"),
    ("conv_w4_int4", "conv_w4_int8", "sequential", "Stage 3b - Stage 3a (PLE INT8 -> INT4 under W4 decoder)"),
    ("conv_w4_h3_affine_int4", "conv_w4_int4", "sequential", "Stage 4 - Stage 3b (W4 -> H3 mixed W3-affine/W4 before Wave-D)"),
    ("h3_qat_int4", "conv_w4_h3_affine_int4", "sequential", "Stage 5 - Stage 4 (Wave-D H3-QAT recovery)"),
    # Key cumulative & post-master diagnostic links
    ("conv_w4_int4", "conv_w4_bf16_master", "cumulative", "Stage 3b - Stage 2 (W4 + INT4 PLE deployment from master)"),
    ("conv_w4_h3_affine_int4", "conv_w4_bf16_master", "cumulative", "Stage 4 - Stage 2 (Total pre-Wave-D deployment quant from master)"),
    ("h3_qat_int4", "conv_w4_bf16_master", "cumulative", "Stage 5 - Stage 2 (Net post-master delta remaining after Wave-D)"),
    ("h3_qat_int4", "stock_bf16", "cumulative", "Stage 5 - Stage 1 (End-to-end Stock BF16 -> H3-QAT-4, Seed 0)"),
    ("h3_qat_int4", "conv_w4_int4", "cumulative", "Stage 5 - Stage 3b (H3-QAT-4 vs Trained W4-4 at matched INT4 PLE)"),
    # Matched-quantization Stage-1 training contrasts (Family C: fixed deployment quantization)
    ("conv_w4_int8", "stock_w4_int8", "matched_quant", "Matched W4+INT8: Trained W4-8 - Untrained Stock W4-8"),
    ("conv_w4_int4", "stock_w4_int4", "matched_quant", "Matched W4+INT4: Trained W4-4 - Untrained Stock W4-4"),
    # Untrained & external reference contrasts
    ("stock_w4_int8", "stock_bf16", "reference", "Ref: Untrained Stock W4-8 - Stock BF16"),
    ("stock_w4_int4", "stock_bf16", "reference", "Ref: Untrained Stock W4-4 - Stock BF16"),
    ("conv_w4_int4", "stock_bf16", "reference", "Ref: Trained W4-4 - Stock BF16"),
    ("h3_qat_int4", "google_qat", "reference", "Ref: H3-QAT-4 - Google Official W4 QAT (Seed 0)"),
)

METRICS_BINARY: tuple[str, ...] = (
    "mmlu_overall",
    "mmlu_stem",
    "mmlu_non_stem",
    "dev_math_strict",
    "dev_math_relaxed",
    "dev_math_boxed_valid",
    "dev_math_truncated",
    "ifeval",
    "bfcl",
)

CORE_HOLM_METRICS: tuple[str, ...] = (
    "mmlu_overall",
    "dev_math_strict",
    "ifeval",
    "bfcl",
)

MMLU_DIAGNOSTIC_CONTRASTS: tuple[str, ...] = (
    "conv_w4_bf16_master_minus_stock_bf16",
    "conv_w4_int4_minus_conv_w4_bf16_master",
    "conv_w4_h3_affine_int4_minus_conv_w4_bf16_master",
    "h3_qat_int4_minus_conv_w4_h3_affine_int4",
    "h3_qat_int4_minus_conv_w4_bf16_master",
    "h3_qat_int4_minus_stock_bf16",
)


def exact_mcnemar_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs (wins, losses)."""
    if wins < 0 or losses < 0:
        raise ValueError(f"Discordant counts must be non-negative: wins={wins}, losses={losses}")
    n_disc = wins + losses
    if n_disc == 0:
        return 1.0
    k = min(wins, losses)
    # Sum C(n_disc, i) / 2^n_disc for i = 0..k, doubled for two-sided exact test
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2**n_disc)
    return min(1.0, 2.0 * tail)


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving monotone ordering."""
    if not p_values:
        return {}
    m = len(p_values)
    ordered = sorted(p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, raw_p) in enumerate(ordered):
        if not (0.0 <= raw_p <= 1.0):
            raise ValueError(f"p-value out of [0, 1] for {key}: {raw_p}")
        adj = min(1.0, float(raw_p) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[key] = round(running_max, 6)
    return adjusted


def paired_binary_contrast(
    arm_map: Mapping[str, bool],
    base_map: Mapping[str, bool],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Exact paired binary contrast with 10k problem-level bootstrap 95% CI and exact McNemar p."""
    ids = sorted(arm_map.keys())
    if set(ids) != set(base_map.keys()):
        raise ValueError(
            f"Item ID mismatch: arm has {len(arm_map)} items, base has {len(base_map)} items"
        )
    n = len(ids)
    if n == 0:
        raise ValueError("Cannot compute paired contrast on empty item set")

    a_vec = [1 if bool(arm_map[i]) else 0 for i in ids]
    b_vec = [1 if bool(base_map[i]) else 0 for i in ids]
    d_vec = [a - b for a, b in zip(a_vec, b_vec, strict=True)]

    arm_ok = sum(a_vec)
    base_ok = sum(b_vec)
    wins = sum(1 for d in d_vec if d == 1)
    losses = sum(1 for d in d_vec if d == -1)
    net = wins - losses
    arm_acc = arm_ok / n
    base_acc = base_ok / n
    diff_pp = ((arm_ok - base_ok) / n) * 100.0

    # Exact vectorized paired problem-level bootstrap: sampling n items i.i.d. with replacement
    # from d_vec in {-1, 0, +1} has exact count distribution Multinomial(n; [wins/n, losses/n, ties/n]).
    ties = n - wins - losses
    rng_np = np.random.default_rng(seed)
    counts = rng_np.multinomial(n, [wins / n, losses / n, ties / n], size=draws)
    boot_diffs = np.sort(((counts[:, 0] - counts[:, 1]) / float(n)) * 100.0)
    lo_idx = int(0.025 * draws)
    hi_idx = min(draws - 1, int(0.975 * draws))

    p_exact = exact_mcnemar_p(wins, losses)
    return {
        "n": n,
        "arm_ok": arm_ok,
        "base_ok": base_ok,
        "arm_acc": round(arm_acc, 6),
        "base_acc": round(base_acc, 6),
        "arm_pct": round(arm_acc * 100.0, 2),
        "base_pct": round(base_acc * 100.0, 2),
        "diff_pp": round(diff_pp, 2),
        "ci95_pp": [round(float(boot_diffs[lo_idx]), 2), round(float(boot_diffs[hi_idx]), 2)],
        "wins": wins,
        "losses": losses,
        "net": net,
        "mcnemar_exact_p": round(p_exact, 6),
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
    }


def compute_descriptive_loss_recovery(
    s1_ok: int,
    s2_ok: int,
    s3a_ok: int,
    s3b_ok: int,
    s4_ok: int,
    s5_ok: int,
    n: int,
) -> dict[str, Any]:
    """Compute descriptive capability-loss and Wave-D recovery fractions on a single matched seed.

    Fractions are descriptive point-estimate ratios (NOT causal decompositions or bounded CIs).
    When a denominator does not reflect a net loss (<= 0 drop), the ratio is returned as None
    with an explanatory status instead of an unstable or misleading sign-flipped percentage.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")

    def pp(delta_items: int) -> float:
        return round((delta_items / n) * 100.0, 2)

    d_master = s2_ok - s1_ok
    d_w4_int8_from_master = s3a_ok - s2_ok
    d_ple_int4_from_int8 = s3b_ok - s3a_ok
    d_h3_from_w4_int4 = s4_ok - s3b_ok
    d_quant_to_s4 = s4_ok - s2_ok
    d_total_to_s4 = s4_ok - s1_ok
    d_waved_recovery = s5_ok - s4_ok
    d_net_post_master = s5_ok - s2_ok
    d_net_end_to_end = s5_ok - s1_ok

    out: dict[str, Any] = {
        "n": n,
        "counts": {
            "s1_stock_bf16": s1_ok,
            "s2_continuous_master": s2_ok,
            "s3a_trained_w4_int8": s3a_ok,
            "s3b_trained_w4_int4": s3b_ok,
            "s4_h3_affine_int4": s4_ok,
            "s5_h3_qat_int4": s5_ok,
        },
        "deltas_items": {
            "s2_minus_s1_master": d_master,
            "s3a_minus_s2_w4_int8": d_w4_int8_from_master,
            "s3b_minus_s3a_ple_int4": d_ple_int4_from_int8,
            "s4_minus_s3b_h3_w3": d_h3_from_w4_int4,
            "s4_minus_s2_total_deploy_quant": d_quant_to_s4,
            "s4_minus_s1_total_pre_recovery": d_total_to_s4,
            "s5_minus_s4_waved_recovery": d_waved_recovery,
            "s5_minus_s2_net_post_master": d_net_post_master,
            "s5_minus_s1_net_end_to_end": d_net_end_to_end,
        },
        "deltas_pp": {
            "s2_minus_s1_master": pp(d_master),
            "s3a_minus_s2_w4_int8": pp(d_w4_int8_from_master),
            "s3b_minus_s3a_ple_int4": pp(d_ple_int4_from_int8),
            "s4_minus_s3b_h3_w3": pp(d_h3_from_w4_int4),
            "s4_minus_s2_total_deploy_quant": pp(d_quant_to_s4),
            "s4_minus_s1_total_pre_recovery": pp(d_total_to_s4),
            "s5_minus_s4_waved_recovery": pp(d_waved_recovery),
            "s5_minus_s2_net_post_master": pp(d_net_post_master),
            "s5_minus_s1_net_end_to_end": pp(d_net_end_to_end),
        },
        "descriptive_fractions_pct": {},
    }

    fracs = out["descriptive_fractions_pct"]
    # 1) Pre-recovery drop attribution (well-posed share only when S4 < S1 and S2 <= S1)
    pre_drop = s1_ok - s4_ok
    if pre_drop > 0 and s2_ok <= s1_ok:
        fracs["master_share_of_s1_to_s4_drop_pct"] = round(((s1_ok - s2_ok) / pre_drop) * 100.0, 1)
        fracs["deploy_quant_share_of_s1_to_s4_drop_pct"] = round(((s2_ok - s4_ok) / pre_drop) * 100.0, 1)
    else:
        fracs["master_share_of_s1_to_s4_drop_pct"] = None
        fracs["deploy_quant_share_of_s1_to_s4_drop_pct"] = None

    if pre_drop > 0:
        fracs["waved_recovery_of_s1_to_s4_drop_pct"] = round((d_waved_recovery / pre_drop) * 100.0, 1)
    else:
        fracs["waved_recovery_of_s1_to_s4_drop_pct"] = None

    if pre_drop > 0 and s2_ok > s1_ok:
        out["attribution_note"] = (
            "Stage-2 continuous master gained over Stage-1; S1->S4 drop shares are omitted "
            "to avoid sign-flipped >100% shares; see S2->S4 deployment drop and Wave-D recovery."
        )

    # 2) Post-master deployment drop recovery (defined whenever S4 < S2)
    post_master_drop = s2_ok - s4_ok
    if post_master_drop > 0:
        fracs["waved_recovery_of_s2_to_s4_deploy_drop_pct"] = round(
            (d_waved_recovery / post_master_drop) * 100.0, 1
        )
    else:
        fracs["waved_recovery_of_s2_to_s4_deploy_drop_pct"] = None

    # 3) Net end-to-end deficit attribution (well-posed share only when S5 < S1 and S2 <= S1)
    net_deficit = s1_ok - s5_ok
    if net_deficit > 0 and s2_ok <= s1_ok:
        fracs["master_share_of_net_s1_to_s5_deficit_pct"] = round(
            ((s1_ok - s2_ok) / net_deficit) * 100.0, 1
        )
        fracs["post_master_share_of_net_s1_to_s5_deficit_pct"] = round(
            ((s2_ok - s5_ok) / net_deficit) * 100.0, 1
        )
    else:
        fracs["master_share_of_net_s1_to_s5_deficit_pct"] = None
        fracs["post_master_share_of_net_s1_to_s5_deficit_pct"] = None

    return out


def compute_strict_vs_relaxed_decomposition(
    arm_items: Mapping[str, Mapping[str, Mapping[str, Any]]]
) -> dict[str, Any]:
    """Descriptive accounting comparison of strict boxed vs. relaxed grading across stages.

    Note: This is a descriptive scoring decomposition on identical completions, NOT causal
    proof that boxing formatting alone explains an exact percentage of capability change.
    """
    per_arm: dict[str, Any] = {}
    for arm_key, item_maps in arm_items.items():
        strict_map = item_maps["dev_math_strict"]
        relaxed_map = item_maps["dev_math_relaxed"]
        boxed_map = item_maps["dev_math_boxed_valid"]
        trunc_map = item_maps["dev_math_truncated"]
        n = len(strict_map)
        strict_ok = sum(strict_map.values())
        relaxed_ok = sum(relaxed_map.values())
        boxed_ok = sum(boxed_map.values())
        trunc_ok = sum(trunc_map.values())
        unboxed_correct = relaxed_ok - strict_ok
        per_arm[arm_key] = {
            "n": n,
            "strict_ok": strict_ok,
            "strict_pct": round((strict_ok / n) * 100.0, 2),
            "relaxed_ok": relaxed_ok,
            "relaxed_pct": round((relaxed_ok / n) * 100.0, 2),
            "unboxed_correct_gap_items": unboxed_correct,
            "unboxed_correct_gap_pp": round((unboxed_correct / n) * 100.0, 2),
            "boxed_valid_ok": boxed_ok,
            "boxed_valid_pct": round((boxed_ok / n) * 100.0, 2),
            "truncated_ok": trunc_ok,
            "truncated_pct": round((trunc_ok / n) * 100.0, 2),
        }

    transitions: dict[str, Any] = {}
    for arm_key, base_key, _group, desc in (
        ("conv_w4_bf16_master", "stock_bf16", "sequential", "Stage 2 - Stage 1"),
        ("conv_w4_int8", "stock_w4_int8", "matched_quant", "Matched W4+INT8 (Trained W4-8 - Stock W4-8)"),
        ("conv_w4_int4", "stock_w4_int4", "matched_quant", "Matched W4+INT4 (Trained W4-4 - Stock W4-4)"),
        ("conv_w4_h3_affine_int4", "conv_w4_bf16_master", "cumulative", "Stage 4 - Stage 2"),
        ("h3_qat_int4", "conv_w4_h3_affine_int4", "sequential", "Stage 5 - Stage 4"),
        ("h3_qat_int4", "stock_bf16", "cumulative", "Stage 5 - Stage 1"),
        ("h3_qat_int4", "google_qat", "reference", "Stage 5 - Google W4 QAT"),
    ):
        if arm_key not in per_arm or base_key not in per_arm:
            continue
        a = per_arm[arm_key]
        b = per_arm[base_key]
        n = a["n"]
        d_strict_items = a["strict_ok"] - b["strict_ok"]
        d_relaxed_items = a["relaxed_ok"] - b["relaxed_ok"]
        d_format_items = d_strict_items - d_relaxed_items
        d_strict = round((d_strict_items / n) * 100.0, 2)
        d_relaxed = round((d_relaxed_items / n) * 100.0, 2)
        d_format_component = round((d_format_items / n) * 100.0, 2)
        format_share_pct = (
            round((d_format_items / d_strict_items) * 100.0, 1)
            if d_strict_items > 0 and d_format_items >= 0
            else None
        )
        transitions[f"{arm_key}_minus_{base_key}"] = {
            "description": desc,
            "delta_strict_pp": d_strict,
            "delta_relaxed_pp": d_relaxed,
            "descriptive_strict_minus_relaxed_pp": d_format_component,
            "descriptive_gap_closure_ratio_pct": format_share_pct,
            # Legacy alias keys retained for backward compatibility with v1 consumers
            "formatting_gap_closure_pp": d_format_component,
            "formatting_share_of_strict_gain_pct": format_share_pct,
            "delta_boxed_valid_pp": round(((a["boxed_valid_ok"] - b["boxed_valid_ok"]) / n) * 100.0, 2),
        }

    return {
        "epistemic_note": (
            "Descriptive Seed-0 scoring accounting decomposition comparing strict boxed grading "
            "against relaxed grading on identical completions. Ratios are descriptive accounting "
            "shares of the observed strict-minus-relaxed delta and are NOT causal proof that "
            "boxing formatting alone explains an exact percentage of capability improvement."
        ),
        "per_arm": per_arm,
        "transitions": transitions,
    }


def load_seed0_arm_items(
    run_dir: Path,
    suites_dir: Path | None = None,
) -> tuple[dict[str, dict[str, bool]], dict[str, Any]]:
    """Extract matched item-level binary maps and summary stats from one scored Frozen-710 seed dir."""
    reports_path = run_dir / "reports.json"
    if not reports_path.is_file():
        raise FileNotFoundError(f"Missing reports.json in {run_dir}")

    reports = json.loads(reports_path.read_text(encoding="utf-8"))
    if suites_dir is not None:
        scored = confirm.score_single_seed_dir(run_dir, suites_dir=suites_dir)
    else:
        scored = confirm.score_single_seed_dir(run_dir)
    per_math = scored["per_item"]["dev_math"]

    mmlu_items = reports["mmlu_pro_non_math"]["items"]
    mmlu_overall = {str(it["id"]): bool(it["correct"]) for it in mmlu_items}
    mmlu_stem = {str(it["id"]): bool(it["correct"]) for it in mmlu_items if it.get("subject") in STEM_SUBJECTS}
    mmlu_non_stem = {
        str(it["id"]): bool(it["correct"]) for it in mmlu_items if it.get("subject") not in STEM_SUBJECTS
    }
    ifeval_map = {str(it["id"]): bool(it["correct"]) for it in reports["ifeval"]["items"]}
    bfcl_map = {str(it["id"]): bool(it["correct"]) for it in reports["bfcl_tool_use"]["items"]}

    dev_math_strict = {str(k): bool(v["strict"]) for k, v in per_math.items()}
    dev_math_relaxed = {str(k): bool(v["relaxed"]) for k, v in per_math.items()}
    dev_math_boxed_valid = {str(k): bool(v["valid_format"]) for k, v in per_math.items()}
    dev_math_truncated = {str(k): bool(v["truncated"]) for k, v in per_math.items()}

    item_maps = {
        "mmlu_overall": mmlu_overall,
        "mmlu_stem": mmlu_stem,
        "mmlu_non_stem": mmlu_non_stem,
        "dev_math_strict": dev_math_strict,
        "dev_math_relaxed": dev_math_relaxed,
        "dev_math_boxed_valid": dev_math_boxed_valid,
        "dev_math_truncated": dev_math_truncated,
        "ifeval": ifeval_map,
        "bfcl": bfcl_map,
    }

    metrics = {
        k: {
            "n": len(v),
            "ok": sum(v.values()),
            "pct": round((sum(v.values()) / len(v)) * 100.0, 2),
        }
        for k, v in item_maps.items()
    }
    metrics["dev_math_mean_tokens"] = round(float(scored["metrics"]["mean_tokens"]), 1)
    metrics["dev_math_tokens_per_correct_strict"] = round(float(scored["metrics"]["tokens_per_correct"]), 1)
    return item_maps, metrics


def load_secondary_three_seed_reference(repo_root: Path) -> dict[str, Any]:
    """Load secondary 3-seed Frozen-710 aggregates strictly segregated from single-seed Option C."""
    f23f = json.loads((repo_root / "logs/23f/three_seed_baselines.json").read_text(encoding="utf-8"))
    f23e = json.loads((repo_root / "logs/23e/three_seed_contrasts.json").read_text(encoding="utf-8"))

    arms_out: dict[str, Any] = {}
    selected = (
        ("stock_bf16", f23f["arms"]["stock_bf16"], "Stage 1: Stock BF16 (3 seeds)"),
        ("stock_w4_int8", f23e["arms"]["stock_w4"], "Ref: Untrained Stock W4-8 (3 seeds)"),
        ("conv_w4_int4", f23e["arms"]["w4_int4"], "Stage 3b: Trained W4-4 (3 seeds)"),
        ("h3_affine_int4", f23f["arms"]["h3affine_int4"], "Stage 4: H3-Affine-4 pre-Wave-D (3 seeds)"),
        ("h3_qat_int4", f23f["arms"]["h3qat_int4"], "Stage 5: H3-QAT-4 flagship (3 seeds)"),
        ("google_qat", f23f["arms"]["google_qat"], "Ref: Google Official W4 QAT (3 seeds)"),
    )
    for key, raw, label in selected:
        m, sd = raw["mean"], raw["sd"]
        arms_out[key] = {
            "label": label,
            "n_seeds": raw["n_seeds"],
            "mmlu_pct": round(m["mmlu"] * 100.0, 2),
            "mmlu_sd_pp": round(sd["mmlu"] * 100.0, 2),
            "mmlu_stem_pct": round(m["mmlu_stem"] * 100.0, 2),
            "mmlu_non_stem_pct": round(m["mmlu_non_stem"] * 100.0, 2),
            "dev_math_strict_pct": round(m["dev_math"] * 100.0, 2),
            "dev_math_relaxed_pct": round(m["dev_math_relaxed"] * 100.0, 2),
            "dev_math_boxed_valid_pct": round(m["dev_math_boxed_valid"] * 100.0, 2),
            "dev_math_truncated_pct": round(m["dev_math_truncated"] * 100.0, 2),
            "ifeval_pct": round(m["ifeval"] * 100.0, 2),
            "bfcl_pct": round(m["bfcl"] * 100.0, 2),
        }

    key_contrasts: dict[str, Any] = {}
    for ck in ("h3qat_int4_minus_h3affine_int4", "h3qat_int4_minus_google_qat", "google_qat_minus_stock_bf16"):
        src = f23f["contrasts"][ck]
        key_contrasts[ck] = {
            mk: {
                "diff_pp": round(src[mk]["difference"], 2),
                "ci95_pp": [round(x, 2) for x in src[mk]["ci95"]],
                "p_two_sided": round(src[mk]["p_two_sided"], 4),
                "p_holm": round(src[mk]["p_holm"], 4) if src[mk].get("p_holm") is not None else None,
            }
            for mk in ("mmlu_pro_non_math", "dev_math_strict", "dev_math_relaxed", "ifeval", "bfcl_tool_use")
        }

    # Add H3-QAT-4 minus Stock BF16 from 23e (3-seed paired bootstrap)
    c_vs_bf16 = f23e["contrasts"]["h3qat_int4_minus_stock_bf16"]
    key_contrasts["h3qat_int4_minus_stock_bf16"] = {
        "mmlu_pro_non_math": {
            "diff_pp": round(c_vs_bf16["mmlu_pro_non_math"]["difference"] * 100.0, 2),
            "ci95_pp": [round(x * 100.0, 2) for x in c_vs_bf16["mmlu_pro_non_math"]["ci95"]],
        },
        "dev_math_strict": {
            "diff_pp": round(c_vs_bf16["dev_math"]["strict"]["difference"] * 100.0, 2),
            "ci95_pp": [round(x * 100.0, 2) for x in c_vs_bf16["dev_math"]["strict"]["ci95"]],
        },
        "dev_math_relaxed": {
            "diff_pp": round(c_vs_bf16["dev_math"]["relaxed"]["difference"] * 100.0, 2),
            "ci95_pp": [round(x * 100.0, 2) for x in c_vs_bf16["dev_math"]["relaxed"]["ci95"]],
        },
        "ifeval": {
            "diff_pp": round(c_vs_bf16["ifeval"]["difference"] * 100.0, 2),
            "ci95_pp": [round(x * 100.0, 2) for x in c_vs_bf16["ifeval"]["ci95"]],
        },
        "bfcl_tool_use": {
            "diff_pp": round(c_vs_bf16["bfcl_tool_use"]["difference"] * 100.0, 2),
            "ci95_pp": [round(x * 100.0, 2) for x in c_vs_bf16["bfcl_tool_use"]["ci95"]],
        },
    }

    return {
        "segregation_policy": (
            "Secondary 3-seed reference ONLY (seeds 0, 1, 2). Never contrasted directly against "
            "single-seed Stage-2 conv_w4_bf16_master (n_seeds=1)."
        ),
        "arms": arms_out,
        "contrasts": key_contrasts,
    }


def load_stage6_test_time_summary(repo_root: Path, supp_dir: Path) -> dict[str, Any]:
    """Load verified Stage-6 test-time verification & adaptive compute aggregates (strictly separated)."""

    def rjson(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    s1_h3 = rjson(supp_dir / "s1_scored_h3_qat_4.json")
    s1_w4 = rjson(supp_dir / "s1_scored_google_w4_qat.json")
    s1_bf16 = rjson(supp_dir / "s1_scored_stock_bf16.json")
    s1_paired = rjson(supp_dir / "s1_paired_contrasts_h3_qat_4.json")
    s1r_h3 = rjson(supp_dir / "s1r_scored_h3_qat_4_paired.json")
    s1r_w4 = rjson(supp_dir / "s1r_scored_google_w4_qat_mrv.json")
    s1r_bf16 = rjson(supp_dir / "s1r_scored_stock_bf16_mrv.json")
    s1r_paired = rjson(supp_dir / "s1r_paired_contrasts_h3_qat_4.json")
    s2_h3 = rjson(supp_dir / "s2_mmlu_pro_700_scored_h3_qat_4.json")
    s2_cal = rjson(supp_dir / "s2_calibration_diag_h3_qat_4.json")
    s4_h3 = rjson(supp_dir / "s4_advmath_200_scored_h3_qat_4.json")
    s4_bf16 = rjson(supp_dir / "s4_advmath_200_scored_stock_bf16.json")
    s5a_h3 = rjson(supp_dir / "s5a_if_bfcl_scored_h3_qat_4.json")
    s5a_w4 = rjson(supp_dir / "s5a_if_bfcl_scored_google_w4_qat.json")
    s5a_bf16 = rjson(supp_dir / "s5a_if_bfcl_scored_stock_bf16.json")
    f300_diag = rjson(supp_dir / "final300_owner_verifier_and_trigger_diagnostics.json")
    v3a_h3 = rjson(repo_root / "logs/v3a_validation_scored_h3_qat_4.json")
    v3a_bf16 = rjson(repo_root / "logs/v3a_validation_scored_stock_bf16.json")

    return {
        "separation_note": (
            "Stage 6 evaluates test-time verification and adaptive compute on separate multi-candidate "
            "protocols and benchmarks (Final-300, S1/S1-R 240 roots, V3-A 120 fresh items, S2 MMLU-Pro-700, "
            "S4 AdvMath-200, S5a IFEval/BFCL). It is NOT directly additive onto single-shot Frozen-710 Stages 1-5."
        ),
        "s1_live_conditional_240_roots": {
            "h3_standalone_pct": round(s1_h3["arms"]["live_standalone_k1"]["strict_accuracy"] * 100.0, 2),
            "h3_fixed_k3_pct": round(s1_h3["arms"]["live_fixed_k3"]["strict_accuracy"] * 100.0, 2),
            "h3_balanced_core_pct": round(s1_h3["arms"]["live_balanced_core"]["strict_accuracy"] * 100.0, 2),
            "h3_balanced_verified_pct": round(s1_h3["arms"]["live_balanced_verified"]["strict_accuracy"] * 100.0, 2),
            "h3_bv_correct": s1_h3["arms"]["live_balanced_verified"]["strict_correct"],
            "h3_bv_wall_s": s1_h3["arms"]["live_balanced_verified"]["actual_batch_wall_seconds"],
            "h3_bv_tokens": s1_h3["arms"]["live_balanced_verified"]["unique_generated_tokens"],
            "h3_bv_p50_s": s1_h3["arms"]["live_balanced_verified"]["latency_p50_s"],
            "google_w4_bv_pct": round(s1_w4["arms"]["live_balanced_verified"]["strict_accuracy"] * 100.0, 2),
            "google_w4_bv_wall_s": s1_w4["arms"]["live_balanced_verified"]["actual_batch_wall_seconds"],
            "bf16_fixed_k3_pct": round(s1_bf16["arms"]["live_fixed_k3"]["strict_accuracy"] * 100.0, 2),
            "bf16_bv_pct": round(s1_bf16["arms"]["live_balanced_verified"]["strict_accuracy"] * 100.0, 2),
            "h3_bv_vs_standalone_paired": s1_paired["contrasts"]["live_balanced_verified_vs_live_standalone_k1"]["overall"],
            "h3_bv_vs_fixed_k3_paired": s1_paired["contrasts"]["live_balanced_verified_vs_live_fixed_k3"]["overall"],
            "pareto_note": (
                "Descriptive operating-point dominance only: H3 BV (95.42%, 335.424 s) vs "
                "Google W4 BV (94.17%, 388.016 s) = +1.25 pp, -13.55% batch wall time; "
                "not formal statistical superiority or independently held-out superiority."
            ),
        },
        "s1r_uncensored_verified_random_control_240_roots": {
            "h3_adaptive_verified_pct": round(s1r_h3["arms"]["live_balanced_verified"]["strict_accuracy"] * 100.0, 2),
            "h3_adaptive_verified_ok": s1r_h3["arms"]["live_balanced_verified"]["strict_correct"],
            "h3_random_verified_pct": round(s1r_h3["arms"]["live_matched_random_verified"]["strict_accuracy"] * 100.0, 2),
            "h3_random_verified_ok": s1r_h3["arms"]["live_matched_random_verified"]["strict_correct"],
            "h3_paired_contrast": s1r_paired["contrasts"]["live_balanced_verified_vs_live_matched_random_verified"]["overall"],
            "h3_exact_c0_match": s1r_paired["contrasts"]["live_balanced_verified_vs_live_matched_random_verified"]["exact_c0_text_match_count"],
            "h3_mean_candidates_both_arms": s1r_h3["arms"]["live_balanced_verified"]["mean_candidates_per_item"],
            "h3_realized_token_overhead_pct": round(
                (
                    (s1r_h3["arms"]["live_balanced_verified"]["unique_generated_tokens"]
                     - s1r_h3["arms"]["live_matched_random_verified"]["unique_generated_tokens"])
                    / s1r_h3["arms"]["live_matched_random_verified"]["unique_generated_tokens"]
                ) * 100.0,
                2,
            ),
            "h3_realized_wall_overhead_pct": round(
                (
                    (s1r_h3["arms"]["live_balanced_verified"]["actual_batch_wall_seconds"]
                     - s1r_h3["arms"]["live_matched_random_verified"]["actual_batch_wall_seconds"])
                    / s1r_h3["arms"]["live_matched_random_verified"]["actual_batch_wall_seconds"]
                ) * 100.0,
                2,
            ),
            "google_w4_mrv_pct": round(s1r_w4["arms"]["live_matched_random_verified"]["strict_accuracy"] * 100.0, 2),
            "bf16_mrv_pct": round(s1r_bf16["arms"]["live_matched_random_verified"]["strict_accuracy"] * 100.0, 2),
            "caveat": (
                "Identical mean_candidates (1.217) is NOT equal GPU compute (+8.67% tokens, +17.70% wall time); "
                "only 40/240 identical c0 trajectories; exact McNemar p=0.057373 (not definitive superiority)."
            ),
        },
        "v3a_fresh_targeted_validation_120": {
            "h3_promotion_decision": (
                "PROMOTED" if v3a_h3["promotion_gates"]["all_prespecified_gates_passed"] else "RETAIN_V2"
            ),
            "h3_bv_accuracy_v2_to_v3_pct": [
                round(v3a_h3["groups"]["overall_120"]["balanced_verified_v2_accuracy"] * 100.0, 2),
                round(v3a_h3["groups"]["overall_120"]["balanced_verified_v3a_accuracy"] * 100.0, 2),
            ],
            "h3_full_pool_false_conf_v2_to_v3": [
                f"{v3a_h3['groups']['overall_120']['v2']['full_k3_pool']['false_final_confirmations_candidates']}/{v3a_h3['groups']['overall_120']['v2']['full_k3_pool']['confirmed_final_candidates']}",
                f"{v3a_h3['groups']['overall_120']['v3a']['full_k3_pool']['false_final_confirmations_candidates']}/{v3a_h3['groups']['overall_120']['v3a']['full_k3_pool']['confirmed_final_candidates']}",
            ],
            "h3_bv_token_delta_pct": round(
                (
                    (v3a_h3["groups"]["overall_120"]["v3a"]["balanced_verified"]["unique_generated_tokens"]
                     - v3a_h3["groups"]["overall_120"]["v2"]["balanced_verified"]["unique_generated_tokens"])
                    / v3a_h3["groups"]["overall_120"]["v2"]["balanced_verified"]["unique_generated_tokens"]
                ) * 100.0,
                2,
            ),
            "bf16_promotion_decision": (
                "PROMOTED" if v3a_bf16["promotion_gates"]["all_prespecified_gates_passed"] else "RETAIN_V2"
            ),
            "bf16_bv_accuracy_v2_to_v3_pct": [
                round(v3a_bf16["groups"]["overall_120"]["balanced_verified_v2_accuracy"] * 100.0, 2),
                round(v3a_bf16["groups"]["overall_120"]["balanced_verified_v3a_accuracy"] * 100.0, 2),
            ],
            "bf16_full_pool_false_conf_v2_to_v3": [
                f"{v3a_bf16['groups']['overall_120']['v2']['full_k3_pool']['false_final_confirmations_candidates']}/{v3a_bf16['groups']['overall_120']['v2']['full_k3_pool']['confirmed_final_candidates']}",
                f"{v3a_bf16['groups']['overall_120']['v3a']['full_k3_pool']['false_final_confirmations_candidates']}/{v3a_bf16['groups']['overall_120']['v3a']['full_k3_pool']['confirmed_final_candidates']}",
            ],
            "bf16_bv_token_delta_pct": round(
                (
                    (v3a_bf16["groups"]["overall_120"]["v3a"]["balanced_verified"]["unique_generated_tokens"]
                     - v3a_bf16["groups"]["overall_120"]["v2"]["balanced_verified"]["unique_generated_tokens"])
                    / v3a_bf16["groups"]["overall_120"]["v2"]["balanced_verified"]["unique_generated_tokens"]
                ) * 100.0,
                2,
            ),
            "caveat": (
                "Establishes targeted-family generalization (pH mixtures & series) only; "
                "0 observed false confirmations in n=120 is not proof of perfection or broad-domain generalization; "
                "historical Final-300 V2 false confirmations (7 H3 items, 6 at K1) remain unaltered."
            ),
            "historical_final300_h3_bv_false_confirmations": f300_diag["verifier_error_concentration"]["h3_qat_4::balanced_verified"]["false_final_confirmations_unique_items"],
        },
        "s2_mmlu_pro_700": {
            "h3_standalone_pct": round(s2_h3["primary_groups"]["balanced_14_overall"]["k1_standalone"] * 100.0, 2),
            "h3_k3_majority_pct": round(s2_h3["primary_groups"]["balanced_14_overall"]["k3_majority"] * 100.0, 2),
            "h3_k3_confidence_pct": round(s2_h3["primary_groups"]["balanced_14_overall"]["k3_confidence"] * 100.0, 2),
            "h3_adaptive_core_pct": round(s2_h3["primary_groups"]["balanced_14_overall"]["adaptive_core"] * 100.0, 2),
            "h3_oracle_pass3_pct_non_deployable": round(s2_h3["primary_groups"]["balanced_14_overall"]["oracle_pass_at_3"] * 100.0, 2),
            "h3_ece_equals_brier": s2_cal["c0_valid_error_rate_equals_saturated_ece_brier"],
            "h3_auroc_p_opt_chosen": s2_cal["signal_error_discrimination"]["p_opt_chosen"]["auroc"],
            "h3_auroc_answer_span": s2_cal["signal_error_discrimination"]["answer_span_mean_lp"]["auroc"],
            "h3_auroc_seq_mean_lp_exploratory": s2_cal["signal_error_discrimination"]["seq_mean_lp"]["auroc"],
        },
        "s4_advmath_200": {
            "h3_standalone_strict_pct": round(s4_h3["overall_200"]["standalone_k1_strict"] * 100.0, 2),
            "h3_standalone_relaxed_pct": round(s4_h3["overall_200"]["standalone_k1_relaxed"] * 100.0, 2),
            "h3_k5_majority_strict_pct": round(s4_h3["overall_200"]["uniform_k5_majority_strict"] * 100.0, 2),
            "h3_k5_majority_relaxed_pct": round(s4_h3["overall_200"]["uniform_k5_majority_relaxed"] * 100.0, 2),
            "h3_oracle_pass5_relaxed_pct_non_deployable": round(s4_h3["overall_200"]["oracle_pass_at_5_relaxed"] * 100.0, 2),
            "bf16_standalone_relaxed_pct": round(s4_bf16["overall_200"]["standalone_k1_relaxed"] * 100.0, 2),
            "bf16_k5_majority_relaxed_pct": round(s4_bf16["overall_200"]["uniform_k5_majority_relaxed"] * 100.0, 2),
        },
        "s5a_ifeval_327_bfcl_300": {
            "h3_ifeval_standalone_pct": round(s5a_h3["modes"]["standalone"]["ifeval"]["prompt_strict_accuracy"] * 100.0, 2),
            "h3_ifeval_fast_core_pct": round(s5a_h3["modes"]["fast_core"]["ifeval"]["prompt_strict_accuracy"] * 100.0, 2),
            "h3_ifeval_k3_pct": round(s5a_h3["modes"]["uniform_k3"]["ifeval"]["prompt_strict_accuracy"] * 100.0, 2),
            "h3_bfcl_standalone_pct": round(s5a_h3["modes"]["standalone"]["bfcl_single_turn"]["overall_accuracy"] * 100.0, 2),
            "h3_bfcl_k3_pct": round(s5a_h3["modes"]["uniform_k3"]["bfcl_single_turn"]["overall_accuracy"] * 100.0, 2),
            "google_w4_bfcl_standalone_pct": round(s5a_w4["modes"]["standalone"]["bfcl_single_turn"]["overall_accuracy"] * 100.0, 2),
            "bf16_bfcl_standalone_pct": round(s5a_bf16["modes"]["standalone"]["bfcl_single_turn"]["overall_accuracy"] * 100.0, 2),
            "caveat": "Single-turn BFCL subset only; do not generalize to full multi-turn or agentic capability.",
        },
    }


def load_option_c_provenance(repo_root: Path) -> dict[str, Any]:
    """Assemble exact reproducible provenance for Option C continuous-master BF16 diagnostic."""
    eval_rep = json.loads(
        (repo_root / "artifacts/conv_w4_23/bf16_master_diag/bf16_master_eval_report.json").read_text(encoding="utf-8")
    )
    qgate = json.loads(
        (repo_root / "logs/23_w4/conv_w4_bf16_master_seed0_queue_gate.json").read_text(encoding="utf-8")
    )["conv_w4_bf16_master"]
    ver = eval_rep["verification"]
    vllm = eval_rep["vllm_bf16_audit"]
    ev = eval_rep["eval"]
    return {
        "diagnostic_distinction": eval_rep["diagnostic_distinction"],
        "stock_model_id": eval_rep["stock_model_id"],
        "stock_revision": eval_rep["stock_revision"],
        "hf_jobs": {
            "attempt_1_aborted_schema_guard": {
                "job_id": "6b1bbe9b1d2c2e31c0b5f57e",
                "url": "https://huggingface.co/jobs/johannn05/6b1bbe9b1d2c2e31c0b5f57e",
                "running_seconds": 36,
                "total_seconds": 42,
                "usd_running": 0.0275,
                "usd_total": 0.0321,
                "outcome": "Clean fail-loud abort on 1872 vs 1818 stock non-decoder tensor count",
            },
            "attempt_2_completed": {
                "job_id": "6b1bc1c81d2c2e31c0b604d0",
                "url": "https://huggingface.co/jobs/johannn05/6b1bc1c81d2c2e31c0b604d0",
                "hardware": "rtx-pro-6000",
                "image": "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
                "running_seconds": 480,
                "total_seconds": 486,
                "usd_running": 0.3667,
                "usd_total": 0.3713,
                "outcome": "COMPLETED (710/710 answered, 0 failed, 0 prompt-token mismatches)",
            },
            "cumulative_hf_usd_running": 0.3942,
            "cumulative_hf_usd_total": 0.4033,
            "authorized_cap_usd": 0.83,
        },
        "verification": {
            "master_file": ver["master_file"],
            "master_bytes": ver["master_bytes"],
            "master_sha256": ver["master_sha256"],
            "decoder_tensors_verified_bf16": ver["decoder_tensors_verified_bf16"],
            "decoder_tensors_changed_vs_stock": ver["decoder_tensors_changed_vs_stock"],
            "non_decoder_tensors_verified_unchanged": ver["non_decoder_tensors_verified_unchanged"],
            "total_merged_tensors": ver["total_merged_tensors"],
            "merged_safetensors_bytes": ver["merged_safetensors_bytes"],
            "stock_decoder_bf16_sha256": ver["stock_decoder_bf16_sha256"],
            "merged_decoder_bf16_sha256": ver["merged_decoder_bf16_sha256"],
            "config_has_quantization_config": ver["config_has_quantization_config"],
            "packed_quantized_keys_count": ver["packed_quantized_keys_count"],
            "deployment_quantization_absent": ver["deployment_quantization_absent"],
            "vllm_unquantized_bf16_confirmed": vllm["unquantized_bf16_confirmed"],
            "vllm_quantization_field": vllm["vllm_quantization_field"],
            "loaded_model_weights_gib": vllm["loaded_model_weights_gib"],
        },
        "eval_and_queue_gate": {
            "eval_queue": eval_rep["eval_queue"],
            "concurrency": eval_rep["concurrency"],
            "requests": ev["requests"],
            "failed_requests": ev["failed_requests"],
            "completion_tokens": ev["completion_tokens"],
            "generation_seconds": ev["generation_seconds"],
            "tokens_per_second": ev["tokens_per_second"],
            "queue_gate_passed": qgate["passed"],
            "queue_gate_checks_passed": sum(1 for v in qgate["checks"].values() if v),
            "queue_gate_checks_total": len(qgate["checks"]),
            "frozen_requests_sha256": qgate["frozen_requests_sha256"],
            "completions_sha256": qgate["completions_sha256"],
        },
        "artifact_locations": {
            "tracked_compact_json_reports": [
                "artifacts/conv_w4_23/bf16_master_diag/bf16_master_eval_report.json",
                "artifacts/conv_w4_23/bf16_master_diag/conv_w4_bf16_master_seed0.summary.json",
                "logs/23_w4/conv_w4_bf16_master_seed0_queue_gate.json",
                "logs/23_w4/conv_w4_bf16_master_seed0_contrasts.json",
                "logs/23_w4/conv_w4_bf16_master_mmlu_bfcl_paired.json",
                "logs/23_w4/unified_six_stage_attribution.json",
            ],
            "full_completions_bucket_path": (
                "hf://buckets/johannn05/edgethink-artifacts/conv_w4_23/bf16_master_diag/"
                "conv_w4_bf16_master_seed0.completions.jsonl"
            ),
            "full_completions_git_policy": (
                "10.88 MB completions JSONL intentionally excluded from Git to obey the <=10 MB file limit; "
                "SHA-256 pinned in queue_gate.json (403c1e78...)."
            ),
            "no_full_model_uploaded": eval_rep["no_full_model_uploaded"],
        },
    }


def build_attribution_payload(
    deploy_dir: Path,
    repo_root: Path,
    supp_dir: Path,
    *,
    suites_dir: Path | None = None,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Assemble the complete unified 6-stage post-training attribution JSON payload."""
    if suites_dir is None:
        candidate = deploy_dir.parent / "retention_suites"
        if candidate.is_dir():
            suites_dir = candidate

    arm_items: dict[str, dict[str, dict[str, bool]]] = {}
    arm_summaries: dict[str, Any] = {}

    for spec in SEED0_ARMS:
        key = spec["key"]
        run_dir = deploy_dir / spec["dir_name"]
        items, metrics = load_seed0_arm_items(run_dir, suites_dir=suites_dir)
        arm_items[key] = items
        arm_summaries[key] = {**spec, "metrics": metrics}

    # Compute all paired Seed-0 contrasts
    contrasts: dict[str, Any] = {}
    for idx, (arm_k, base_k, group, desc) in enumerate(CONTRAST_SPECS):
        cname = f"{arm_k}_minus_{base_k}"
        cmetrics: dict[str, Any] = {}
        for m_idx, mk in enumerate(METRICS_BINARY):
            cmetrics[mk] = paired_binary_contrast(
                arm_items[arm_k][mk],
                arm_items[base_k][mk],
                draws=draws,
                seed=seed + idx * 31 + m_idx,
            )
        contrasts[cname] = {
            "arm": arm_k,
            "base": base_k,
            "group": group,
            "description": desc,
            "metrics": cmetrics,
        }

    # Multiplicity Family A: 5 sequential stage transitions x 4 core benchmarks = 20 tests
    seq_names = [f"{a}_minus_{b}" for a, b, g, _ in CONTRAST_SPECS if g == "sequential"]
    fam_a_raw = {
        f"{cn}::{mk}": contrasts[cn]["metrics"][mk]["mcnemar_exact_p"]
        for cn in seq_names
        for mk in CORE_HOLM_METRICS
    }
    fam_a_holm = holm_bonferroni(fam_a_raw)

    # Multiplicity Family B: 6 key MMLU-Pro attribution contrasts (m=6) per slice
    fam_b_slices: dict[str, dict[str, float]] = {}
    for mmlu_slice in ("mmlu_overall", "mmlu_stem", "mmlu_non_stem"):
        raw_p = {cn: contrasts[cn]["metrics"][mmlu_slice]["mcnemar_exact_p"] for cn in MMLU_DIAGNOSTIC_CONTRASTS}
        fam_b_slices[mmlu_slice] = holm_bonferroni(raw_p)

    # Multiplicity Family C: 2 matched-quantization contrasts (Trained vs Untrained W4-8 & W4-4) x 4 core suites = 8 tests
    mq_names = [f"{a}_minus_{b}" for a, b, g, _ in CONTRAST_SPECS if g == "matched_quant"]
    fam_c_raw = {
        f"{cn}::{mk}": contrasts[cn]["metrics"][mk]["mcnemar_exact_p"]
        for cn in mq_names
        for mk in CORE_HOLM_METRICS
    }
    fam_c_holm = holm_bonferroni(fam_c_raw)

    # Attach Holm p-values back onto contrast metric records where applicable
    for comp_key, p_adj in fam_a_holm.items():
        cn, mk = comp_key.split("::")
        contrasts[cn]["metrics"][mk]["holm_p_family_a_20"] = p_adj
    for mmlu_slice, adj_map in fam_b_slices.items():
        for cn, p_adj in adj_map.items():
            contrasts[cn]["metrics"][mmlu_slice]["holm_p_family_b_6"] = p_adj
    for comp_key, p_adj in fam_c_holm.items():
        cn, mk = comp_key.split("::")
        contrasts[cn]["metrics"][mk]["holm_p_family_c_8"] = p_adj

    # Descriptive capability-loss and Wave-D recovery fractions across key metrics
    loss_recovery: dict[str, Any] = {}
    for mk in ("mmlu_overall", "mmlu_stem", "mmlu_non_stem", "dev_math_strict", "dev_math_relaxed", "ifeval", "bfcl"):
        loss_recovery[mk] = compute_descriptive_loss_recovery(
            s1_ok=arm_summaries["stock_bf16"]["metrics"][mk]["ok"],
            s2_ok=arm_summaries["conv_w4_bf16_master"]["metrics"][mk]["ok"],
            s3a_ok=arm_summaries["conv_w4_int8"]["metrics"][mk]["ok"],
            s3b_ok=arm_summaries["conv_w4_int4"]["metrics"][mk]["ok"],
            s4_ok=arm_summaries["conv_w4_h3_affine_int4"]["metrics"][mk]["ok"],
            s5_ok=arm_summaries["h3_qat_int4"]["metrics"][mk]["ok"],
            n=arm_summaries["stock_bf16"]["metrics"][mk]["n"],
        )

    strict_vs_relaxed = compute_strict_vs_relaxed_decomposition(arm_items)
    sec_3seed = load_secondary_three_seed_reference(repo_root)
    stage6 = load_stage6_test_time_summary(repo_root, supp_dir)

    # Explicit nominal vs. Holm-adjusted reconciliation table across Seed-0, 3-Seed, and Stage-6 claims
    def _reconcile_seed0(cn: str, mk: str, label: str, family_label: str, holm_key: str | None) -> dict[str, Any]:
        x = contrasts[cn]["metrics"][mk]
        raw_p = x["mcnemar_exact_p"]
        holm_p = x.get(holm_key) if holm_key else None
        if holm_p is not None:
            if holm_p < 0.05:
                status = "SURVIVES_HOLM"
            elif raw_p < 0.05:
                status = "NOMINAL_ONLY_FAILS_HOLM"
            else:
                status = "NOT_SIGNIFICANT_NO_EQUIVALENCE"
        else:
            status = "NOMINAL_UNADJUSTED_EXPLORATORY" if raw_p < 0.05 else "NOT_SIGNIFICANT_NO_EQUIVALENCE"
        return {
            "scope": "Seed-0 Frozen-710",
            "claim": label,
            "delta_pp": x["diff_pp"],
            "ci95_pp": x["ci95_pp"],
            "raw_p": raw_p,
            "holm_family": family_label,
            "holm_p": holm_p,
            "reconciled_status": status,
        }

    c3_waved = sec_3seed["contrasts"]["h3qat_int4_minus_h3affine_int4"]
    c3_gq = sec_3seed["contrasts"]["h3qat_int4_minus_google_qat"]
    c3_gbf16 = sec_3seed["contrasts"]["google_qat_minus_stock_bf16"]
    s1r_pc = stage6["s1r_uncensored_verified_random_control_240_roots"]["h3_paired_contrast"]

    reconciliation_rows: list[dict[str, Any]] = [
        _reconcile_seed0("conv_w4_bf16_master_minus_stock_bf16", "dev_math_strict", "S2 - S1: dev_math strict (Master vs Stock BF16)", "Family A (m=20)", "holm_p_family_a_20"),
        _reconcile_seed0("conv_w4_bf16_master_minus_stock_bf16", "mmlu_overall", "S2 - S1: MMLU-Pro overall (Master vs Stock BF16)", "Family B (m=6)", "holm_p_family_b_6"),
        _reconcile_seed0("conv_w4_int8_minus_stock_w4_int8", "dev_math_strict", "Matched W4+INT8: dev_math strict (Trained W4-8 vs Stock W4-8)", "Family C (m=8)", "holm_p_family_c_8"),
        _reconcile_seed0("conv_w4_int8_minus_stock_w4_int8", "mmlu_overall", "Matched W4+INT8: MMLU-Pro overall (Trained W4-8 vs Stock W4-8)", "Family C (m=8)", "holm_p_family_c_8"),
        _reconcile_seed0("conv_w4_int4_minus_stock_w4_int4", "dev_math_strict", "Matched W4+INT4: dev_math strict (Trained W4-4 vs Stock W4-4)", "Family C (m=8)", "holm_p_family_c_8"),
        _reconcile_seed0("conv_w4_int4_minus_stock_w4_int4", "mmlu_overall", "Matched W4+INT4: MMLU-Pro overall (Trained W4-4 vs Stock W4-4)", "Family C (m=8)", "holm_p_family_c_8"),
        _reconcile_seed0("conv_w4_h3_affine_int4_minus_conv_w4_bf16_master", "mmlu_overall", "S4 - S2: MMLU-Pro overall (Pre-Wave-D quant drop from master)", "Family B (m=6)", "holm_p_family_b_6"),
        _reconcile_seed0("conv_w4_h3_affine_int4_minus_conv_w4_bf16_master", "mmlu_non_stem", "S4 - S2: MMLU-Pro Non-STEM (Pre-Wave-D quant drop from master)", "Family B (m=6)", "holm_p_family_b_6"),
        _reconcile_seed0("conv_w4_h3_affine_int4_minus_conv_w4_bf16_master", "dev_math_strict", "S4 - S2: dev_math strict (Pre-Wave-D quant drop from master)", "Unadjusted cumulative", None),
        _reconcile_seed0("conv_w4_h3_affine_int4_minus_conv_w4_bf16_master", "dev_math_relaxed", "S4 - S2: dev_math relaxed (Pre-Wave-D quant drop from master)", "Unadjusted cumulative", None),
        _reconcile_seed0("h3_qat_int4_minus_conv_w4_h3_affine_int4", "mmlu_overall", "S5 - S4: MMLU-Pro overall (Wave-D recovery, Seed 0)", "Family B (m=6)", "holm_p_family_b_6"),
        _reconcile_seed0("h3_qat_int4_minus_conv_w4_h3_affine_int4", "dev_math_strict", "S5 - S4: dev_math strict (Wave-D recovery, Seed 0)", "Family A (m=20)", "holm_p_family_a_20"),
        _reconcile_seed0("h3_qat_int4_minus_stock_bf16", "dev_math_strict", "S5 - S1: dev_math strict (H3-QAT-4 vs Stock BF16, Seed 0)", "Unadjusted cumulative", None),
        _reconcile_seed0("h3_qat_int4_minus_stock_bf16", "bfcl", "S5 - S1: BFCL (H3-QAT-4 vs Stock BF16, Seed 0)", "Unadjusted cumulative", None),
        {
            "scope": "3-Seed Frozen-710 (23f)",
            "claim": "H3-QAT-4 - H3-Affine-4: MMLU-Pro overall (Wave-D 3-seed)",
            "delta_pp": c3_waved["mmlu_pro_non_math"]["diff_pp"],
            "ci95_pp": c3_waved["mmlu_pro_non_math"]["ci95_pp"],
            "raw_p": c3_waved["mmlu_pro_non_math"]["p_two_sided"],
            "holm_family": "23f Primary (m=12)",
            "holm_p": c3_waved["mmlu_pro_non_math"]["p_holm"],
            "reconciled_status": "NOMINAL_ONLY_FAILS_HOLM",
        },
        {
            "scope": "3-Seed Frozen-710 (23f)",
            "claim": "Google W4 QAT - Stock BF16: MMLU-Pro overall (3-seed)",
            "delta_pp": c3_gbf16["mmlu_pro_non_math"]["diff_pp"],
            "ci95_pp": c3_gbf16["mmlu_pro_non_math"]["ci95_pp"],
            "raw_p": c3_gbf16["mmlu_pro_non_math"]["p_two_sided"],
            "holm_family": "23f Primary (m=12)",
            "holm_p": c3_gbf16["mmlu_pro_non_math"]["p_holm"],
            "reconciled_status": "NOMINAL_ONLY_FAILS_HOLM",
        },
        {
            "scope": "3-Seed Frozen-710 (23f)",
            "claim": "H3-QAT-4 - Google W4 QAT: dev_math strict (3-seed)",
            "delta_pp": c3_gq["dev_math_strict"]["diff_pp"],
            "ci95_pp": c3_gq["dev_math_strict"]["ci95_pp"],
            "raw_p": c3_gq["dev_math_strict"]["p_two_sided"],
            "holm_family": "23f Primary (m=12)",
            "holm_p": c3_gq["dev_math_strict"]["p_holm"],
            "reconciled_status": "SURVIVES_HOLM",
        },
        {
            "scope": "3-Seed Frozen-710 (23f)",
            "claim": "H3-QAT-4 - Google W4 QAT: BFCL (3-seed)",
            "delta_pp": c3_gq["bfcl_tool_use"]["diff_pp"],
            "ci95_pp": c3_gq["bfcl_tool_use"]["ci95_pp"],
            "raw_p": c3_gq["bfcl_tool_use"]["p_two_sided"],
            "holm_family": "23f Primary (m=12)",
            "holm_p": c3_gq["bfcl_tool_use"]["p_holm"],
            "reconciled_status": "SURVIVES_HOLM",
        },
        {
            "scope": "Stage 6 (Final-300 B3)",
            "claim": "H3 Deep Verified vs Standalone (300 items)",
            "delta_pp": 6.67,
            "ci95_pp": [2.15, 11.88],
            "raw_p": None,
            "holm_family": "Final-300 B3 Holm",
            "holm_p": 0.0128,
            "reconciled_status": "SURVIVES_HOLM",
        },
        {
            "scope": "Stage 6 (S4 AdvMath-200)",
            "claim": "H3 K5 Majority vs Standalone relaxed (200 items)",
            "delta_pp": 6.50,
            "ci95_pp": [2.50, 10.50],
            "raw_p": None,
            "holm_family": "S4 Primary (m=4)",
            "holm_p": 0.006,
            "reconciled_status": "SURVIVES_HOLM",
        },
        {
            "scope": "Stage 6 (S1-R 240 roots)",
            "claim": "H3 Paired Adaptive Verified vs Matched Random Verified",
            "delta_pp": s1r_pc["delta_pp"],
            "ci95_pp": s1r_pc["ci95_pp"],
            "raw_p": s1r_pc["mcnemar_exact_p"],
            "holm_family": "Single paired control (boot p=0.0352, exact McNemar p=0.0574)",
            "holm_p": None,
            "reconciled_status": "BORDERLINE_DISCORDANT_NON_SIG_MCNEMAR",
        },
    ]

    return {
        "schema": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gold_or_prompts_exposed": False,
        "research_status": {
            "lora_grpo_weight_training_closed": True,
            "flagship_immutable": "H3-QAT-4 (83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3)",
            "final_review": False,
        },
        "epistemic_guardrails": [
            "Stage 2 (conv_w4_bf16_master) is the continuous BF16 master of Stage-1 W4 fake-quantized QAT-SFT evaluated without deployment quantization; it is NOT a conventional unquantized BF16 SFT control.",
            "Single-seed Frozen-710 contrasts (n=240 MMLU, n=56 STEM, n=184 Non-STEM, n=150 dev_math, n=160 IFEval/BFCL) do NOT establish equivalence when p >= 0.05; non-significance reflects limited statistical power, not proof of null effect.",
            "Strict-versus-relaxed dev_math ratios are DESCRIPTIVE scoring accounting decompositions on identical completions, NOT causal proof that boxing formatting alone explains an exact percentage of capability improvement; always report strict and relaxed side by side.",
            "Nominal (raw p < 0.05) findings that fail Holm-Bonferroni multiplicity correction (p_holm >= 0.05) MUST be described as nominal/exploratory evidence rather than multiplicity-confirmed statistical discoveries.",
            "Single-seed Stage-2 challenger metrics are NEVER directly contrasted against 3-seed baseline means; the 3-seed Frozen-710 table is strictly segregated as secondary reference context.",
            "Stage 6 test-time verification and adaptive compute results come from separate multi-candidate protocols and benchmarks and are NOT additive onto single-shot Frozen-710 accuracy.",
        ],
        "seed0_primary_stages": arm_summaries,
        "seed0_paired_contrasts": contrasts,
        "multiplicity_families": {
            "family_a_sequential_5x4_20_tests": {
                "description": "Holm-Bonferroni across 5 sequential stage transitions x 4 core suites (MMLU overall, dev_math strict, IFEval, BFCL)",
                "m": len(fam_a_raw),
                "holm_adjusted_p": fam_a_holm,
            },
            "family_b_mmlu_attribution_6_tests_per_slice": {
                "description": "Holm-Bonferroni across 6 diagnostic MMLU-Pro attribution contrasts per slice (overall, STEM, non-STEM)",
                "m": len(MMLU_DIAGNOSTIC_CONTRASTS),
                "holm_adjusted_p_by_slice": fam_b_slices,
            },
            "family_c_matched_quant_2x4_8_tests": {
                "description": "Holm-Bonferroni across 2 matched-quantization contrasts (Trained W4-8 vs Stock W4-8, Trained W4-4 vs Stock W4-4) x 4 core suites",
                "m": len(fam_c_raw),
                "holm_adjusted_p": fam_c_holm,
            },
            "caveat": (
                "Both raw exact two-sided McNemar p-values and Holm-Bonferroni adjusted p-values are reported. "
                "Single-seed inference contrasts do not account for training-seed variance; exploratory subgroup slices "
                "(especially MMLU STEM n=56) have wide confidence intervals."
            ),
        },
        "nominal_vs_holm_reconciliation": reconciliation_rows,
        "descriptive_loss_and_recovery_fractions_seed0": loss_recovery,
        "strict_vs_relaxed_math_decomposition_seed0": strict_vs_relaxed,
        "secondary_three_seed_reference": sec_3seed,
        "stage6_test_time_verification_and_adaptive_compute": stage6,
        "option_c_reproducibility_provenance": load_option_c_provenance(repo_root),
    }


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    return f"{p:.4f}"


def _fmt_frac(v: float | None) -> str:
    if v is None:
        return "n/a"
    return f"{v:.1f}%"


def render_markdown(payload: Mapping[str, Any]) -> str:
    """Render a clean, standalone, publication-ready Markdown attribution report."""
    arms = payload["seed0_primary_stages"]
    contrasts = payload["seed0_paired_contrasts"]
    lr = payload["descriptive_loss_and_recovery_fractions_seed0"]
    sr = payload["strict_vs_relaxed_math_decomposition_seed0"]
    s3 = payload["secondary_three_seed_reference"]
    s6 = payload["stage6_test_time_verification_and_adaptive_compute"]
    prov = payload["option_c_reproducibility_provenance"]

    lines: list[str] = [
        "# EdgeThink — Unified 6-Stage Post-Training Attribution & Option C Provenance",
        "",
        f"> **Generated:** `{payload['generated_utc']}` (CPU-only, `$0.00` spent; schema `{payload['schema']}`; `gold_or_prompts_exposed: false`).  ",
        "> **Research Closure:** Option C is accepted; all further LoRA, GRPO, and weight-training research is **closed** for this competition. **`H3-QAT-4`** (`83f8829e...`) remains the immutable competition flagship; `final_review: false`.",
        "",
        "## Epistemic & Statistical Guardrails",
        "",
    ]
    for g in payload["epistemic_guardrails"]:
        lines.append(f"- {g}")

    lines.extend([
        "",
        "---",
        "",
        "## 1. Unified Stages 1–5 Attribution Table (Matched Single-Seed Frozen-710, Seed 0)",
        "",
        "All rows below evaluate the exact frozen 710-prompt Seed-0 request queue (`138ca5da...`, identical prompts, ordering, and per-item seeds, `max_new_tokens=8192`, `T=1.0`, `top_p=0.95`, `top_k=64`). Untrained PTQ and external QAT comparators are explicitly labeled as reference rows.",
        "",
        "| Stage | Model / Checkpoint | Disk / Loaded GiB | Decoder bpw / PLE | MMLU-Pro (`n=240`) | MMLU STEM (`n=56`) | MMLU Non-STEM (`n=184`) | `dev_math` Strict (`n=150`) | `dev_math` Relaxed | `dev_math` Boxed / Trunc | IFEval (`n=160`) | BFCL (`n=160`) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for spec in SEED0_ARMS:
        a = arms[spec["key"]]
        m = a["metrics"]
        lines.append(
            f"| **{a['stage']}** | {a['label']} | `{a['disk_gib']:.2f}` / `{a['loaded_gib']}` | "
            f"`{a['decoder_bpw']:.2f}` / {a['ple_precision']} | "
            f"`{m['mmlu_overall']['pct']:.2f}%` ({m['mmlu_overall']['ok']}) | "
            f"`{m['mmlu_stem']['pct']:.2f}%` ({m['mmlu_stem']['ok']}) | "
            f"`{m['mmlu_non_stem']['pct']:.2f}%` ({m['mmlu_non_stem']['ok']}) | "
            f"`{m['dev_math_strict']['pct']:.2f}%` ({m['dev_math_strict']['ok']}) | "
            f"`{m['dev_math_relaxed']['pct']:.2f}%` ({m['dev_math_relaxed']['ok']}) | "
            f"`{m['dev_math_boxed_valid']['pct']:.2f}%` / `{m['dev_math_truncated']['pct']:.2f}%` | "
            f"`{m['ifeval']['pct']:.2f}%` ({m['ifeval']['ok']}) | "
            f"`{m['bfcl']['pct']:.2f}%` ({m['bfcl']['ok']}) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Descriptive Capability-Loss & Wave-D Recovery Fractions (Seed 0 Point Estimates)",
        "",
        "> **Caveat:** Ratios below are **descriptive Seed-0 point-estimate fractions** (`n=240` MMLU, `n=56` STEM, `n=184` Non-STEM, `n=150` `dev_math`, `n=160` IFEval/BFCL). They do **not** represent causal isolation of SFT vs QAT vs PLE compression and carry sampling uncertainty reflected in Section 3's paired confidence intervals.",
        "",
        "| Metric (`n`) | S1→S2 Master Δ | S2→S3a W4+INT8 Δ | S3a→S3b PLE INT4 Δ | S3b→S4 H3 W3 Δ | S2→S4 Total Deploy Quant Δ | S1→S4 Total Pre-Recov Δ | Master Share of S1→S4 Drop | Deploy-Quant Share of S1→S4 Drop | S4→S5 Wave-D Recovery Δ | Wave-D Recovery of S2→S4 Drop | Wave-D Recovery of S1→S4 Drop | Net S1→S5 Δ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    metric_labels = {
        "mmlu_overall": "MMLU-Pro overall (240)",
        "mmlu_non_stem": "MMLU-Pro Non-STEM (184)",
        "mmlu_stem": "MMLU-Pro STEM (56)",
        "dev_math_strict": "`dev_math` strict (150)",
        "dev_math_relaxed": "`dev_math` relaxed (150)",
        "ifeval": "IFEval (160)",
        "bfcl": "BFCL (160)",
    }
    for mk, lbl in metric_labels.items():
        r = lr[mk]
        dp = r["deltas_pp"]
        fr = r["descriptive_fractions_pct"]
        lines.append(
            f"| {lbl} | `{dp['s2_minus_s1_master']:+.2f} pp` | `{dp['s3a_minus_s2_w4_int8']:+.2f} pp` | "
            f"`{dp['s3b_minus_s3a_ple_int4']:+.2f} pp` | `{dp['s4_minus_s3b_h3_w3']:+.2f} pp` | "
            f"`{dp['s4_minus_s2_total_deploy_quant']:+.2f} pp` | `{dp['s4_minus_s1_total_pre_recovery']:+.2f} pp` | "
            f"`{_fmt_frac(fr['master_share_of_s1_to_s4_drop_pct'])}` | "
            f"`{_fmt_frac(fr['deploy_quant_share_of_s1_to_s4_drop_pct'])}` | "
            f"`{dp['s5_minus_s4_waved_recovery']:+.2f} pp` | "
            f"`{_fmt_frac(fr['waved_recovery_of_s2_to_s4_deploy_drop_pct'])}` | "
            f"`{_fmt_frac(fr['waved_recovery_of_s1_to_s4_drop_pct'])}` | "
            f"`{dp['s5_minus_s1_net_end_to_end']:+.2f} pp` |"
        )

    lines.extend([
        "",
        "**Key Descriptive Attribution Takeaways (Seed 0):**",
        f"- **MMLU-Pro overall (`n=240`):** Of the `-8.75 pp` (`-21` items) Stock BF16 → `H3-Affine-4` pre-recovery drop, only `-0.83 pp` (`-2/21 = 9.5%`) appears in Stage-1's continuous master (`acb4226f...`), whereas `-7.92 pp` (`-19/21 = 90.5%`, exact McNemar `p={_fmt_p(contrasts['conv_w4_h3_affine_int4_minus_conv_w4_bf16_master']['metrics']['mmlu_overall']['mcnemar_exact_p'])}`, Holm Family B `p={_fmt_p(contrasts['conv_w4_h3_affine_int4_minus_conv_w4_bf16_master']['metrics']['mmlu_overall']['holm_p_family_b_6'])}`) occurs across deployment quantization (`Trained W4-8` `+0.83 pp` → `PLE INT4` `-3.33 pp` → `H3 W3-affine` `-5.42 pp`). Wave-D (`H3-QAT-4`) restores `+3.75 pp` (`+9` items = **`47.4%`** of the post-master quantization drop; **`42.9%`** of the total Stock BF16 drop), leaving a net `-5.00 pp` (`-12` items) Seed-0 deficit (`16.7%` present in master, `83.3%` post-master).",
        "- **MMLU-Pro Non-STEM (`n=184`) vs. Quantitative STEM (`n=56`):** Non-STEM shows **`0.00 pp` (`0.0%`)** change in the continuous master (`121/184 -> 121/184`), `-7.61 pp` (`-14` items, `100.0%` of drop) under deployment quantization, and `+4.35 pp` (`+8/14 = 57.1%`) recovery under Wave-D. Quantitative STEM shows `-3.57 pp` (`-2/7 = 28.6%`) in the continuous master, `-8.93 pp` (`-5/7 = 71.4%`) under deployment quantization, and only `+1.79 pp` (`+1/5 = 20.0%`) recovery under Wave-D — but with `n=56`, every STEM contrast has wide CIs (`~±10–14 pp`) and remains exploratory.",
        "- **Descriptive Strict vs. Relaxed `dev_math` Scoring Decomposition (`n=150`, descriptive accounting only — NOT causal proof that boxing formatting alone explains an exact percentage of improvement):**",
    ])

    for tk, tv in sr["transitions"].items():
        ratio = tv["descriptive_gap_closure_ratio_pct"]
        share = f" (descriptive strict-vs-relaxed gap-closure ratio `{ratio:.1f}%`)" if ratio is not None else ""
        lines.append(
            f"  - **{tv['description']}:** Strict `{tv['delta_strict_pp']:+.2f} pp`, Relaxed `{tv['delta_relaxed_pp']:+.2f} pp`, "
            f"Descriptive Strict−Relaxed delta `{tv['descriptive_strict_minus_relaxed_pp']:+.2f} pp`{share}, "
            f"`boxed_valid` `{tv['delta_boxed_valid_pp']:+.2f} pp`."
        )

    lines.extend([
        "",
        "  Descriptively, comparing strict boxed grading against relaxed grading on identical Seed-0 completions shows that Stage 1's `+12.00 pp` strict `dev_math` lift over Stock BF16 coincides with a `+10.00 pp` closure of the strict-minus-relaxed gap (descriptive ratio `83.3%`, alongside a `+2.00 pp` relaxed delta, `p=0.6636`) — consistent with substantial formatting recovery rather than pure underlying math reasoning gains, though this scoring decomposition is **descriptive accounting, not causal proof** of an exact formatting percentage. By contrast, the `H3-Affine-4` quantization drop (`-8.67 pp` strict / `-8.00 pp` relaxed) and Wave-D recovery (`+6.67 pp` strict / `+6.67 pp` relaxed = descriptive `83.3%` recovery of relaxed math drop, `0.00 pp` strict-minus-relaxed shift) move strict and relaxed scores together. End-to-end (`Stock BF16 → H3-QAT-4`, Seed 0), strict rises `+10.00 pp` while relaxed is `+0.67 pp` (`p=1.0000`, descriptive gap-closure ratio `93.3%`; 3-seed relaxed is `-3.33 pp`).",
        "",
        "---",
        "",
        "## 3. Paired Bootstrap 95% CIs, Exact McNemar Tests & Multiplicity Adjustments (Seed 0)",
        "",
        "All CIs use 10,000 paired problem-level bootstrap resamples (`seed=20261205`). Exact two-sided binomial McNemar `p` is computed on discordant item pairs `(wins/losses)`. Three prespecified Holm-Bonferroni multiplicity families are reported:",
        "- **Family A (`m=20`):** 5 sequential stage transitions × 4 core suites (`MMLU overall`, `dev_math strict`, `IFEval`, `BFCL`).",
        "- **Family B (`m=6` per MMLU slice):** 6 key MMLU-Pro attribution contrasts (`S2-S1`, `S3b-S2`, `S4-S2`, `S5-S4`, `S5-S2`, `S5-S1`).",
        "- **Family C (`m=8`):** 2 matched-quantization contrasts (`Trained W4-8 - Untrained Stock W4-8` and `Trained W4-4 - Untrained Stock W4-4`) × 4 core suites.",
        "- **Multiplicity & Power Caveat:** Single-seed Frozen-710 contrasts are underpowered for `3–6 pp` effects and exclude training-seed variation. A non-significant raw or Holm-adjusted `p >= 0.05` **never** proves equivalence between stages.",
        "",
        "### 3.1 MMLU-Pro Attribution Contrasts (Overall `n=240`, STEM `n=56`, Non-STEM `n=184`)",
        "",
        "| Contrast | Overall Δ pp [95% CI] (`W/L`, raw `p`, Holm `p`) | STEM Δ pp [95% CI] (`W/L`, raw `p`, Holm `p`) | Non-STEM Δ pp [95% CI] (`W/L`, raw `p`, Holm `p`) |",
        "|---|---|---|---|",
    ])

    for arm_k, base_k, _grp, desc in CONTRAST_SPECS:
        cn = f"{arm_k}_minus_{base_k}"
        cm = contrasts[cn]["metrics"]
        cells = []
        for sl in ("mmlu_overall", "mmlu_stem", "mmlu_non_stem"):
            x = cm[sl]
            hp = x.get("holm_p_family_b_6") if sl != "mmlu_overall" else (x.get("holm_p_family_b_6") or x.get("holm_p_family_c_8"))
            hb = _fmt_p(hp)
            cells.append(
                f"`{x['diff_pp']:+.2f}` `[{x['ci95_pp'][0]:+.2f}, {x['ci95_pp'][1]:+.2f}]` "
                f"(`{x['wins']}/{x['losses']}`, `p={x['mcnemar_exact_p']:.4f}`, `p_H={hb}`)"
            )
        lines.append(f"| {desc} | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines.extend([
        "",
        "### 3.2 `dev_math` (Strict & Relaxed, `n=150`), IFEval (`n=160`), and BFCL (`n=160`) Contrasts",
        "",
        "| Contrast | `dev_math` Strict Δ pp [95% CI] (`W/L`, raw `p`, Holm `p`) | `dev_math` Relaxed Δ pp [95% CI] (`W/L`, raw `p`) | IFEval Δ pp [95% CI] (`W/L`, raw `p`, Holm `p`) | BFCL Δ pp [95% CI] (`W/L`, raw `p`, Holm `p`) |",
        "|---|---|---|---|---|",
    ])

    for arm_k, base_k, _grp, desc in CONTRAST_SPECS:
        cn = f"{arm_k}_minus_{base_k}"
        cm = contrasts[cn]["metrics"]
        ms = cm["dev_math_strict"]
        mr = cm["dev_math_relaxed"]
        mi = cm["ifeval"]
        mb = cm["bfcl"]
        hs = _fmt_p(ms.get("holm_p_family_a_20") if ms.get("holm_p_family_a_20") is not None else ms.get("holm_p_family_c_8"))
        hi = _fmt_p(mi.get("holm_p_family_a_20") if mi.get("holm_p_family_a_20") is not None else mi.get("holm_p_family_c_8"))
        hb = _fmt_p(mb.get("holm_p_family_a_20") if mb.get("holm_p_family_a_20") is not None else mb.get("holm_p_family_c_8"))
        lines.append(
            f"| {desc} | "
            f"`{ms['diff_pp']:+.2f}` `[{ms['ci95_pp'][0]:+.2f}, {ms['ci95_pp'][1]:+.2f}]` (`{ms['wins']}/{ms['losses']}`, `p={ms['mcnemar_exact_p']:.4f}`, `p_H={hs}`) | "
            f"`{mr['diff_pp']:+.2f}` `[{mr['ci95_pp'][0]:+.2f}, {mr['ci95_pp'][1]:+.2f}]` (`{mr['wins']}/{mr['losses']}`, `p={mr['mcnemar_exact_p']:.4f}`) | "
            f"`{mi['diff_pp']:+.2f}` `[{mi['ci95_pp'][0]:+.2f}, {mi['ci95_pp'][1]:+.2f}]` (`{mi['wins']}/{mi['losses']}`, `p={mi['mcnemar_exact_p']:.4f}`, `p_H={hi}`) | "
            f"`{mb['diff_pp']:+.2f}` `[{mb['ci95_pp'][0]:+.2f}, {mb['ci95_pp'][1]:+.2f}]` (`{mb['wins']}/{mb['losses']}`, `p={mb['mcnemar_exact_p']:.4f}`, `p_H={hb}`) |"
        )

    lines.extend([
        "",
        "### 3.3 Nominal vs. Holm-Adjusted Statistical Reconciliation",
        "",
        "Every headline statistical claim across Seed-0 attribution, 3-seed baselines (`23f`), and Stage-6 protocols is reconciled below so nominal (`raw p < 0.05`) signals are never conflated with Holm-confirmed (`p_holm < 0.05`) findings:",
        "",
        "| Scope | Claim / Contrast | Δ pp [95% CI] | Raw `p` | Multiplicity Family | Holm `p` | Reconciled Interpretation |",
        "|---|---|---:|---:|---|---:|---|",
    ])
    for row in payload["nominal_vs_holm_reconciliation"]:
        ci_s = f"[{row['ci95_pp'][0]:+.2f}, {row['ci95_pp'][1]:+.2f}]"
        lines.append(
            f"| {row['scope']} | {row['claim']} | `{row['delta_pp']:+.2f}` `{ci_s}` | "
            f"`{_fmt_p(row['raw_p'])}` | {row['holm_family']} | `{_fmt_p(row['holm_p'])}` | `{row['reconciled_status']}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Secondary Reference Only: 3-Seed Frozen-710 Means (Strictly Segregated from Single-Seed Stage 2)",
        "",
        f"> {s3['segregation_policy']}",
        "",
        "| Model (3 Seeds: `0, 1, 2`) | MMLU-Pro Mean ± SD | STEM / Non-STEM | `dev_math` Strict / Relaxed | Boxed / Trunc | IFEval | BFCL |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])

    for _k, v in s3["arms"].items():
        lines.append(
            f"| {v['label']} | `{v['mmlu_pct']:.2f}% ± {v['mmlu_sd_pp']:.2f}` | "
            f"`{v['mmlu_stem_pct']:.2f}%` / `{v['mmlu_non_stem_pct']:.2f}%` | "
            f"`{v['dev_math_strict_pct']:.2f}%` / `{v['dev_math_relaxed_pct']:.2f}%` | "
            f"`{v['dev_math_boxed_valid_pct']:.2f}%` / `{v['dev_math_truncated_pct']:.2f}%` | "
            f"`{v['ifeval_pct']:.2f}%` | `{v['bfcl_pct']:.2f}%` |"
        )

    c_3s_waved = s3["contrasts"]["h3qat_int4_minus_h3affine_int4"]
    c_3s_bf16 = s3["contrasts"]["h3qat_int4_minus_stock_bf16"]
    lines.extend([
        "",
        f"- **3-seed Wave-D recovery (`H3-QAT-4 - H3-Affine-4`, `logs/23f/three_seed_baselines.json`):** MMLU-Pro `{c_3s_waved['mmlu_pro_non_math']['diff_pp']:+.2f} pp` `[{c_3s_waved['mmlu_pro_non_math']['ci95_pp'][0]:+.2f}, {c_3s_waved['mmlu_pro_non_math']['ci95_pp'][1]:+.2f}]` (unadjusted `p={c_3s_waved['mmlu_pro_non_math']['p_two_sided']:.4f}`, Holm `p={c_3s_waved['mmlu_pro_non_math']['p_holm']:.4f}`); `dev_math` strict `{c_3s_waved['dev_math_strict']['diff_pp']:+.2f} pp`, relaxed `{c_3s_waved['dev_math_relaxed']['diff_pp']:+.2f} pp`.",
        f"- **3-seed end-to-end (`H3-QAT-4 - Stock BF16`, `logs/23e/three_seed_contrasts.json`):** MMLU-Pro `{c_3s_bf16['mmlu_pro_non_math']['diff_pp']:+.2f} pp` `[{c_3s_bf16['mmlu_pro_non_math']['ci95_pp'][0]:+.2f}, {c_3s_bf16['mmlu_pro_non_math']['ci95_pp'][1]:+.2f}]`; `dev_math` strict `{c_3s_bf16['dev_math_strict']['diff_pp']:+.2f} pp` vs relaxed `{c_3s_bf16['dev_math_relaxed']['diff_pp']:+.2f} pp`; BFCL `{c_3s_bf16['bfcl_tool_use']['diff_pp']:+.2f} pp`.",
        "",
        "---",
        "",
        "## 5. Stage 6 — Test-Time Verification & Adaptive Compute (Evaluated Separately)",
        "",
        f"> {s6['separation_note']}",
        "",
        "| Stage-6 Evaluation | Population & Protocol | Headline H3-QAT-4 Result | Key Comparator / Control | Mandatory Interpretation Caveat |",
        "|---|---|---|---|---|",
        "| **Final-300 (`B2`/`B3`)** | 300 sealed roots+variants (frozen V2 verifier) | Standalone `88.00%` → Balanced Core `89.33%` → Balanced Verified `93.00%` (`+15/-0`; clean-short-valid STEM `n=110`: `90 → 90` Core → `100` Verified, `10/20` rescued) → Deep Verified `95.33%` | Deep Verified `+6.67 pp [+2.15, +11.88]`, Holm `p=0.0128`; H3 BV false final conf = `7` unique items (`6` pH, `1` series, `6` at K1) | Original `recommended_for_deployment: false` gate strictly preserved; historical Final-300 results never altered retroactively |",
        f"| **S1 Live Conditional** | 240 Final-300 roots (operational replication, V2 verifier) | Standalone `{s6['s1_live_conditional_240_roots']['h3_standalone_pct']:.2f}%` → BV **`{s6['s1_live_conditional_240_roots']['h3_balanced_verified_pct']:.2f}%`** (`{s6['s1_live_conditional_240_roots']['h3_bv_correct']}/240`, `{s6['s1_live_conditional_240_roots']['h3_bv_wall_s']:.3f} s`, `p50={s6['s1_live_conditional_240_roots']['h3_bv_p50_s']:.4f} s`) | vs Standalone `+7.08 pp [3.75, 10.83]` (McNemar `p=0.0002`); vs Fixed K3 `+3.33 pp [0.42, 6.25]` (`p=0.0386`, `-52.21%` tok, `-15.74%` wall); vs Google W4 BV `94.17% / 388.016 s` (`+1.25 pp`, `-13.55%` wall) | Descriptive operational replication & operating-point dominance only; not formal non-inferiority or held-out superiority |",
        f"| **S1-R Verified-Random Control** | 240 roots (uncensored, concurrently paired H3, `0` cap-blocked calls) | Adaptive Verified **`{s6['s1r_uncensored_verified_random_control_240_roots']['h3_adaptive_verified_pct']:.2f}%`** (`{s6['s1r_uncensored_verified_random_control_240_roots']['h3_adaptive_verified_ok']}/240`) vs Random Verified `{s6['s1r_uncensored_verified_random_control_240_roots']['h3_random_verified_pct']:.2f}%` (`{s6['s1r_uncensored_verified_random_control_240_roots']['h3_random_verified_ok']}/240`) | `+3.33 pp [0.42, 6.67]`, exact McNemar `p=0.0574` (`11/3`); Google W4 MRV `{s6['s1r_uncensored_verified_random_control_240_roots']['google_w4_mrv_pct']:.2f}%`, BF16 MRV `{s6['s1r_uncensored_verified_random_control_240_roots']['bf16_mrv_pct']:.2f}%` | Same `mean_candidates=1.217`, but Adaptive used `+{s6['s1r_uncensored_verified_random_control_240_roots']['h3_realized_token_overhead_pct']:.2f}%` tokens & `+{s6['s1r_uncensored_verified_random_control_240_roots']['h3_realized_wall_overhead_pct']:.2f}%` wall time (`{s6['s1r_uncensored_verified_random_control_240_roots']['h3_exact_c0_match']}/240` identical `c0`); not equal compute or definitive superiority |",
        f"| **V3-A Fresh Validation** | 120 fresh blind items (`40` pH, `40` series, `40` controls; live Sandbox) | **`{s6['v3a_fresh_targeted_validation_120']['h3_promotion_decision']}`** (5/5 gates on H3 & BF16): H3 full-pool false conf `{s6['v3a_fresh_targeted_validation_120']['h3_full_pool_false_conf_v2_to_v3'][0]} → {s6['v3a_fresh_targeted_validation_120']['h3_full_pool_false_conf_v2_to_v3'][1]}` (`p=0.0020`), BV acc `{s6['v3a_fresh_targeted_validation_120']['h3_bv_accuracy_v2_to_v3_pct'][0]:.2f}% → {s6['v3a_fresh_targeted_validation_120']['h3_bv_accuracy_v2_to_v3_pct'][1]:.2f}%`, tokens `{s6['v3a_fresh_targeted_validation_120']['h3_bv_token_delta_pct']:+.2f}%` | BF16 false conf `{s6['v3a_fresh_targeted_validation_120']['bf16_full_pool_false_conf_v2_to_v3'][0]} → {s6['v3a_fresh_targeted_validation_120']['bf16_full_pool_false_conf_v2_to_v3'][1]}`, acc `{s6['v3a_fresh_targeted_validation_120']['bf16_bv_accuracy_v2_to_v3_pct'][0]:.2f}% → {s6['v3a_fresh_targeted_validation_120']['bf16_bv_accuracy_v2_to_v3_pct'][1]:.2f}%` (`+3/-0`), controls `100%` identical | Targeted-family generalization only; `0` false conf in `n=120` is not proof of perfection; historical Final-300 V2 results (`7` H3 false conf, `recommended_for_deployment: false`) unaltered |",
        f"| **S2 MMLU-Pro-700** | 700 items, `K=3` candidate pool | Standalone `{s6['s2_mmlu_pro_700']['h3_standalone_pct']:.2f}%` → K3 maj `{s6['s2_mmlu_pro_700']['h3_k3_majority_pct']:.2f}%` / K3 conf `{s6['s2_mmlu_pro_700']['h3_k3_confidence_pct']:.2f}%` / Adaptive Core `{s6['s2_mmlu_pro_700']['h3_adaptive_core_pct']:.2f}%` (Oracle pass@3 `{s6['s2_mmlu_pro_700']['h3_oracle_pass3_pct_non_deployable']:.2f}%`, non-deployable) | `ECE=Brier={s6['s2_mmlu_pro_700']['h3_ece_equals_brier']:.4f}` (post-CoT saturation); AUROC `p_opt_chosen={s6['s2_mmlu_pro_700']['h3_auroc_p_opt_chosen']:.4f}`, `answer_span={s6['s2_mmlu_pro_700']['h3_auroc_answer_span']:.4f}`, `seq_mean_lp={s6['s2_mmlu_pro_700']['h3_auroc_seq_mean_lp_exploratory']:.4f}` | General-intelligence deficit preserved; no strong calibration claim; `seq_mean_lp` AUROC is exploratory future work only |",
        f"| **S4 AdvMath-200** | 200 items, `K=5` pool (MATH-500 L5, Omni-MATH, TheoremQA) | Standalone `{s6['s4_advmath_200']['h3_standalone_strict_pct']:.2f}%` strict / `{s6['s4_advmath_200']['h3_standalone_relaxed_pct']:.2f}%` relaxed → K5 maj `{s6['s4_advmath_200']['h3_k5_majority_strict_pct']:.2f}%` / `{s6['s4_advmath_200']['h3_k5_majority_relaxed_pct']:.2f}%` (`+6.50 pp [2.50, 10.50]`, Holm `p=0.006`) | BF16 retains higher accuracy (`{s6['s4_advmath_200']['bf16_standalone_relaxed_pct']:.2f}%` → `{s6['s4_advmath_200']['bf16_k5_majority_relaxed_pct']:.2f}%` relaxed) & oracle ceiling | Oracle pass@5 (`{s6['s4_advmath_200']['h3_oracle_pass5_relaxed_pct_non_deployable']:.2f}%`) is non-deployable; BF16 remains stronger on frontier math |",
        f"| **S5a IFEval / BFCL** | 327 IFEval + 300 BFCL single-turn | IFEval `{s6['s5a_ifeval_327_bfcl_300']['h3_ifeval_standalone_pct']:.2f}%` → Fast Core **`{s6['s5a_ifeval_327_bfcl_300']['h3_ifeval_fast_core_pct']:.2f}%`** (`+26/-0`) → K3 `{s6['s5a_ifeval_327_bfcl_300']['h3_ifeval_k3_pct']:.2f}%`; BFCL **`{s6['s5a_ifeval_327_bfcl_300']['h3_bfcl_standalone_pct']:.2f}%`** → K3 `{s6['s5a_ifeval_327_bfcl_300']['h3_bfcl_k3_pct']:.2f}%` | Standalone BFCL: Google W4 `{s6['s5a_ifeval_327_bfcl_300']['google_w4_bfcl_standalone_pct']:.2f}%`, BF16 `{s6['s5a_ifeval_327_bfcl_300']['bf16_bfcl_standalone_pct']:.2f}%`; `100%` native Gemma-4 tool syntax on all emitted calls | Single-turn BFCL subset only; do not generalize to full agentic or multi-turn capability |",
        "",
        "---",
        "",
        "## 6. Option C Continuous-Master Reproducibility Provenance",
        "",
        f"- **Diagnostic Distinction:** {prov['diagnostic_distinction']}",
        f"- **Pinned Base Model:** `{prov['stock_model_id']}@{prov['stock_revision']}`",
        f"- **HF Jobs Settled Spend:** Attempt 1 ([`{prov['hf_jobs']['attempt_1_aborted_schema_guard']['job_id']}`]({prov['hf_jobs']['attempt_1_aborted_schema_guard']['url']}), `36 s` running / `42 s` total, `$0.0275` / `$0.0321`, schema guard abort) + Attempt 2 ([`{prov['hf_jobs']['attempt_2_completed']['job_id']}`]({prov['hf_jobs']['attempt_2_completed']['url']}), `480 s` running / `486 s` total, `$0.3667` / `$0.3713`, `COMPLETED`) = **`${prov['hf_jobs']['cumulative_hf_usd_running']:.4f}` running / `${prov['hf_jobs']['cumulative_hf_usd_total']:.4f}` total** (`<= ${prov['hf_jobs']['authorized_cap_usd']:.2f}` cap; `0` full-model uploads).",
        "- **Cryptographic & Runtime Invariants:**",
        f"  - `decoder_master.safetensors`: `{prov['verification']['master_bytes']:,} B`, SHA-256 `{prov['verification']['master_sha256']}`.",
        f"  - Decoder overlay: `{prov['verification']['decoder_tensors_changed_vs_stock']}/{prov['verification']['decoder_tensors_verified_bf16']}` BF16 tensors changed (`stock {prov['verification']['stock_decoder_bf16_sha256'][:16]}... -> merged {prov['verification']['merged_decoder_bf16_sha256'][:16]}...`); `{prov['verification']['non_decoder_tensors_verified_unchanged']}/{prov['verification']['non_decoder_tensors_verified_unchanged']}` non-decoder tensors verified byte-identical (`{prov['verification']['total_merged_tensors']}` total tensors, `{prov['verification']['merged_safetensors_bytes']:,} B`).",
        f"  - Unquantized serving verified: `config_has_quantization_config={prov['verification']['config_has_quantization_config']}`, `packed_quantized_keys_count={prov['verification']['packed_quantized_keys_count']}`, `deployment_quantization_absent={prov['verification']['deployment_quantization_absent']}`, vLLM `quantization={prov['verification']['vllm_quantization_field']}`, loaded weights `{prov['verification']['loaded_model_weights_gib']:.2f} GiB`.",
        f"  - Frozen-710 Seed-0 queue gate: **`{prov['eval_and_queue_gate']['queue_gate_checks_passed']}/{prov['eval_and_queue_gate']['queue_gate_checks_total']}` PASSED** (`frozen_requests_sha256={prov['eval_and_queue_gate']['frozen_requests_sha256'][:16]}...`, `completions_sha256={prov['eval_and_queue_gate']['completions_sha256'][:16]}...`, `{prov['eval_and_queue_gate']['requests']}/710` answered, `{prov['eval_and_queue_gate']['failed_requests']}` failed, `{prov['eval_and_queue_gate']['completion_tokens']:,}` tokens at `{prov['eval_and_queue_gate']['tokens_per_second']:.1f} tok/s`).",
        f"- **Preserved Artifacts:** Tracked compact JSONs in Git (`logs/23_w4/unified_six_stage_attribution.json`, `logs/23_w4/conv_w4_bf16_master_seed0_contrasts.json`, `logs/23_w4/conv_w4_bf16_master_mmlu_bfcl_paired.json`, `logs/23_w4/conv_w4_bf16_master_seed0_queue_gate.json`, `artifacts/conv_w4_23/bf16_master_diag/bf16_master_eval_report.json`, `artifacts/conv_w4_23/bf16_master_diag/conv_w4_bf16_master_seed0.summary.json`); full `10.88 MB` completions preserved in private HF bucket (`{prov['artifact_locations']['full_completions_bucket_path']}`).",
        "",
    ])

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build unified 6-stage post-training attribution JSON and Markdown.")
    ap.add_argument(
        "--deploy-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "deploy_22f",
        help="Directory holding scored Frozen-710 seed0 folders (e.g. ../halo-private/artifacts/deploy_22f).",
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root containing logs/ and artifacts/conv_w4_23/bf16_master_diag/.",
    )
    ap.add_argument(
        "--supp-dir",
        type=Path,
        default=REPO_ROOT.parent / "edgethink_supp_reports",
        help="Directory holding owner-scored aggregate supplementary JSON reports.",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "logs" / "23_w4" / "unified_six_stage_attribution.json",
    )
    ap.add_argument(
        "--out-md",
        type=Path,
        default=REPO_ROOT / "docs" / "UNIFIED_POST_TRAINING_ATTRIBUTION.md",
    )
    ap.add_argument(
        "--suites-dir",
        type=Path,
        default=None,
        help="Optional retention_suites dir (defaults to <deploy-dir>/../retention_suites if present).",
    )
    ap.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    ap.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = ap.parse_args(argv)

    payload = build_attribution_payload(
        deploy_dir=args.deploy_dir.resolve(),
        repo_root=args.repo_root.resolve(),
        supp_dir=args.supp_dir.resolve(),
        suites_dir=args.suites_dir.resolve() if args.suites_dir is not None else None,
        draws=args.draws,
        seed=args.seed,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md = render_markdown(payload)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")

    digest = hashlib.sha256(args.out_json.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "ok": True,
                "out_json": str(args.out_json),
                "out_json_bytes": args.out_json.stat().st_size,
                "out_json_sha256": digest,
                "out_md": str(args.out_md),
                "out_md_bytes": args.out_md.stat().st_size,
                "seed0_arms": len(payload["seed0_primary_stages"]),
                "seed0_contrasts": len(payload["seed0_paired_contrasts"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
