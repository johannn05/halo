"""EdgeThink #21Q: Bounded Quantization-Boundary Plasticity (QEP) Stage 0 + Stage 1 causal pilot.

Implements exact public-checkpoint-only Arm B (Centered) and Arm C (BF16-exact uniform code-preserving
within-bin dither) initializations, Stage 0 retrospective CPU counterfactual + mobility-matched LR
multiplier estimator, the matched 100-step native Halo QAD arm runner (Arm D, centered at a higher learning
rate, behind an explicit opt-in with a stability preflight), and the shared full-vocab KL probe.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import launcher_common as common  # noqa: E402
import train_qad_21b2 as qad21b2  # noqa: E402
from quantization.affine_ste import (  # noqa: E402
    AFFINE_GROUP_SIZE,
    AFFINE_Q_MAX,
    AFFINE_Q_MIN,
    AffineSTEQuantizedLinear,
    affine_dequantize,
    affine_quantize_to_codes,
    build_affine_module_manifest,
    build_affine_quantizer_binding,
    snap_affine_weight,
    verify_affine_on_grid,
    verify_affine_params,
    verify_checkpoint_buffers_unchanged,
    wrap_decoder_linears_affine,
    wrapped_affine_snap_sha256,
)
from quantization.fixed_clip import bf16_bytes_sha256  # noqa: E402
from quantization.mixed_precision import WEIGHT_SUFFIX, file_sha256, named_digest_sha256  # noqa: E402

BASE_DITHER_SEED = 20261206
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261206
MAX_NEXTAFTER_STEPS = 8
SPARSE_MULTIPLIER_THRESHOLD_BIN = 0.40

EXPECTED_B1_MASTER_SHA256 = "533a361a3fdf6da10b0c68c474177a74a096cd23716a6839657c83d2da9e914d"
EXPECTED_21B2_STEP250_SHA256 = "9d91d5e4a65fc62de1e85cd598d3c1091c458f4900560a3b2b9bf785aab4a79c"
EXPECTED_AFFINE_PARAMS_SHA256 = "fa443ad2fc7df1422e399bbc5e0090f9705f0aaddfa02f2d119f92a6d6d194e1"
EXPECTED_START_SNAP_SHA256 = "94f76a882bc337856975df3169cd2c74acd11bcdc356a66779a74b05c679096b"
EXPECTED_WRAPPED_LINEARS = 258

B1_600_DIR = "/mnt/halo/runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600"
STEP250_21B2_DIR = "/mnt/halo/runs/qad_21b2_affine_w3/pinned/checkpoint-250"
STEP125_21B2_DIR = "/mnt/halo/runs/qad_21b2_affine_w3/checkpoint-125"
AFFINE_PARAMS_FILE = "/mnt/halo/calibration/pregate_21b2/affine_params_b1_600_5c_nosmooth.safetensors"
STOCK_SNAPSHOT = "/mnt/halo/hf/hub/models--google--gemma-4-E4B-it/snapshots/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
PROBE_ROWS_VOLUME = "/mnt/halo/calibration/rows/probe_rows.jsonl"
QEP_RUN_ROOT = "/mnt/halo/runs/qep_21q"
BASE_RECIPE_REL = "configs/edgethink/recipes/qad_w3_affine_21b2.yaml"
MODULE_MANIFEST_REL = "manifests/gemma4_module_manifest.json"

STAGE1_ARMS: tuple[str, ...] = ("orig", "centered", "dither")
ARM_D = "centered_highlr"
HELD_ARMS: tuple[str, ...] = (ARM_D,)
ARM_INIT_KIND: dict[str, str] = {"orig": "orig", "centered": "centered", "dither": "dither", ARM_D: "centered"}
ARM_D_LEARNING_RATE = 6.0e-05
ARM_D_PREFLIGHT_STEPS = 5
ARM_D_PREFLIGHT_DIR = "/tmp/qep_21q_preflight_centered_highlr"
PREFLIGHT_MAX_LOSS = 0.30
PREFLIGHT_MAX_GRAD_NORM = 10.0
PREFLIGHT_MAX_FLIP_RATE = 0.05
PREFLIGHT_MAX_MULTI_BIN_SHARE = 0.10
STEP0_CENTERED_LABEL = "step0_centered"
ARCHIVED_PROBE_ENDPOINTS: tuple[str, ...] = ("step0", "orig", "centered", "dither")
PROBE_PAIRS_STAGE1: tuple[tuple[str, str, str], ...] = (
    ("B_minus_A", "centered", "orig"),
    ("B_minus_C", "centered", "dither"),
    ("C_minus_A", "dither", "orig"),
    ("A_minus_step0", "orig", "step0"),
    ("B_minus_step0", "centered", "step0"),
    ("C_minus_step0", "dither", "step0"),
)
PROBE_PAIRS_ARM_D: tuple[tuple[str, str, str], ...] = (
    ("D_minus_A", ARM_D, "orig"),
    ("D_minus_B", ARM_D, "centered"),
    ("D_minus_C", ARM_D, "dither"),
    ("D_minus_step0", ARM_D, "step0"),
    ("step0centered_minus_step0", STEP0_CENTERED_LABEL, "step0"),
)
MULTIPLIER_GRID: tuple[int, ...] = (1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64, 100)

STAGE1_LOCKED_HALO_OVERRIDES: dict[str, Any] = {
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 2,
    "max_steps": 100,
    "learning_rate": 6.0e-06,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 10,
    "adam_beta2": 0.999,
    "max_grad_norm": 1.0,
    "weight_decay": 0.0,
    "seed": 42,
    "max_length": 8192,
    "eval_strategy": "steps",
    "eval_steps": 25,
    "eval_on_start": True,
    "per_device_eval_batch_size": 4,
    "save_strategy": "steps",
    "save_steps": 100,
    "save_total_limit": 1,
    "save_only_model": False,
    "logging_steps": 1,
    "logging_first_step": True,
    "report_to": "none",
}

_RESIDUAL_HIST_BINS = 2400
_RESIDUAL_HIST_LO = -0.6
_RESIDUAL_HIST_HI = 0.6
_DW_FINE_BINS = 1000
_DW_FINE_HI = 0.10
_DW_TAIL_BINS = 190
_DW_TAIL_HI = 2.00
_DW_OVER_S_HIST_EDGES = np.concatenate(
    [
        np.linspace(0.0, _DW_FINE_HI, _DW_FINE_BINS + 1, dtype=np.float64),
        np.linspace(_DW_FINE_HI, _DW_TAIL_HI, _DW_TAIL_BINS + 1, dtype=np.float64)[1:],
        np.array([float("inf")], dtype=np.float64),
    ]
)


def _fast_dw_over_s_hist(abs_dw_over_s: Tensor) -> np.ndarray:
    """O(1)-per-element exact histogram of ``|dw|/s_0`` over fine ``[0, 0.1]`` + tail ``[0.1, 2.0]`` + ``[2.0, inf)``."""
    x = abs_dw_over_s.reshape(-1)
    in_fine = x < _DW_FINE_HI
    if bool(in_fine.any().item()):
        h_fine = torch.histc(x[in_fine], bins=_DW_FINE_BINS, min=0.0, max=_DW_FINE_HI).to(torch.int64).cpu().numpy()
    else:
        h_fine = np.zeros(_DW_FINE_BINS, dtype=np.int64)
    in_tail = (~in_fine) & (x < _DW_TAIL_HI)
    if bool(in_tail.any().item()):
        h_tail = (
            torch.histc(x[in_tail], bins=_DW_TAIL_BINS, min=_DW_FINE_HI, max=_DW_TAIL_HI).to(torch.int64).cpu().numpy()
        )
    else:
        h_tail = np.zeros(_DW_TAIL_BINS, dtype=np.int64)
    n_over = int((x >= _DW_TAIL_HI).sum().item())
    return np.concatenate([h_fine, h_tail, np.array([n_over], dtype=np.int64)])


# ---------------------------------------------------------------------------
# Arm validation & exact BF16-safe initialization (100% public-checkpoint-only for B & C)
# ---------------------------------------------------------------------------


def require_stage1_arm(arm: str) -> str:
    """Validate that ``arm`` is one of the Stage-1 authorized arms (refusing held Arm D)."""
    if arm in HELD_ARMS:
        raise ValueError(
            f"arm {arm!r} (Arm D) is STRICTLY HELD behind the explicit --allow-arm-d opt-in; refusing to launch"
        )
    if arm not in STAGE1_ARMS:
        raise ValueError(f"arm must be one of {list(STAGE1_ARMS)}, got {arm!r}")
    return arm


def require_qep_arm(arm: str, *, allow_arm_d: bool = False) -> str:
    """Validate ``arm``; Arm D passes only with the explicit ``allow_arm_d`` opt-in."""
    if arm == ARM_D and allow_arm_d:
        return arm
    return require_stage1_arm(arm)


def resolve_arm_init_kind(arm: str) -> str:
    """The step-0 master initialization of ``arm``: Arm D shares Arm B's centered reconstruction."""
    if arm not in ARM_INIT_KIND:
        raise ValueError(f"arm must be one of {sorted(ARM_INIT_KIND)}, got {arm!r}")
    return ARM_INIT_KIND[arm]


def build_centered_weight(
    codes_0: Tensor,
    affine_scales: Tensor,
    affine_zero_points: Tensor,
    group_size: int = AFFINE_GROUP_SIZE,
) -> Tensor:
    """Construct Arm B (Centered) BF16 master weight strictly from public quantized ``(codes_0, s, z)``."""
    w_hat = affine_dequantize(codes_0, affine_scales, affine_zero_points, group_size)
    c_check = affine_quantize_to_codes(w_hat, affine_scales, affine_zero_points, group_size)
    if not torch.equal(c_check, codes_0):
        mismatches = int((c_check != codes_0).sum().item())
        raise RuntimeError(f"centered weight w_hat failed exact code round-trip with {mismatches} mismatches")
    return w_hat


def code_preserving_uniform_dither(
    w_hat: Tensor,
    codes_0: Tensor,
    affine_scales: Tensor,
    affine_zero_points: Tensor,
    *,
    seed: int,
    group_size: int = AFFINE_GROUP_SIZE,
    max_ulp_steps: int = MAX_NEXTAFTER_STEPS,
    work_device: Optional[Any] = None,
) -> tuple[Tensor, dict[str, Any]]:
    """Construct Arm C (BF16-exact uniform code-preserving within-bin dither) from ``(w_hat, codes_0, s, z)``.

    Draws ``u ~ Uniform(-0.5, +0.5)`` in float32 using a local CPU ``torch.Generator`` (zero global RNG side
    effect, bit-identical across CPU Stage 0 and GPU Stage 1) for every element (both interior and outermost
    codes). Steps any element whose BF16 rounding crossed a quantization boundary toward ``w_hat`` via
    CPU ``torch.nextafter`` until ``affine_quantize_to_codes(w_cand, s, z) == codes_0`` bit-for-bit.
    """
    if w_hat.dtype != torch.bfloat16:
        raise ValueError(f"w_hat must be torch.bfloat16, got {w_hat.dtype}")
    out_device = w_hat.device
    dev = out_device if work_device is None else torch.device(work_device)
    w_hat_dev = w_hat.detach().to(dev).contiguous()
    codes_dev = codes_0.detach().to(dev).contiguous()
    scales_dev = affine_scales.detach().to(dev).contiguous()
    zps_dev = affine_zero_points.detach().to(dev).contiguous()

    expected_w_hat = affine_dequantize(codes_dev, scales_dev, zps_dev, group_size)
    if not torch.equal(expected_w_hat, w_hat_dev):
        raise ValueError("w_hat does not equal affine_dequantize(codes_0, affine_scales, affine_zero_points)")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    u = (torch.rand(w_hat_dev.shape, generator=gen, dtype=torch.float32) - 0.5).to(dev)
    s_exp = scales_dev.to(torch.float32).repeat_interleave(group_size, dim=1)
    w_cand = (w_hat_dev.to(torch.float32) + u * s_exp).to(torch.bfloat16)

    c_cand = affine_quantize_to_codes(w_cand, scales_dev, zps_dev, group_size)
    mismatch = c_cand != codes_dev
    initial_mismatches = int(mismatch.sum().item())
    ulp_step_counts: dict[int, int] = {}
    max_steps_used = 0

    if initial_mismatches > 0:
        w_flat = w_cand.reshape(-1)
        active_idx = mismatch.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        # Resolve sparse (<0.3%) boundary overshoots on CPU via exact BF16 torch.nextafter
        cur = w_flat.index_select(0, active_idx).to("cpu")
        tgt = w_hat_dev.reshape(-1).index_select(0, active_idx).to("cpu")
        c0_act = codes_dev.reshape(-1).index_select(0, active_idx).to("cpu")
        s_act = s_exp.reshape(-1).index_select(0, active_idx).to("cpu")
        z_act = zps_dev.to(torch.float32).repeat_interleave(group_size, dim=1).reshape(-1).index_select(0, active_idx).to("cpu")
        sub_mask = torch.ones(cur.shape, dtype=torch.bool)
        steps_taken = 0
        while bool(sub_mask.any().item()):
            steps_taken += 1
            if steps_taken > max_ulp_steps:
                raise RuntimeError(
                    f"BF16 nextafter parity guard failed to resolve {int(sub_mask.sum().item())} mismatches "
                    f"within max_ulp_steps={max_ulp_steps}"
                )
            cur = torch.where(sub_mask, torch.nextafter(cur, tgt), cur)
            raw_act = torch.round(cur.to(torch.float32) / s_act) + z_act
            c_act = raw_act.clamp(AFFINE_Q_MIN, AFFINE_Q_MAX).to(torch.int8)
            still = c_act != c0_act
            ulp_step_counts[steps_taken] = int((sub_mask & (~still)).sum().item())
            sub_mask = still
        w_flat.index_copy_(0, active_idx, cur.to(dev))
        max_steps_used = steps_taken

    c_verify = affine_quantize_to_codes(w_cand, scales_dev, zps_dev, group_size)
    if not torch.equal(c_verify, codes_dev):
        rem = int((c_verify != codes_dev).sum().item())
        raise RuntimeError(f"Arm C dither failed post-guard code parity with {rem} mismatches")
    w_hat_verify = affine_dequantize(c_verify, scales_dev, zps_dev, group_size)
    if not torch.equal(w_hat_verify, w_hat_dev):
        raise RuntimeError("Arm C dither failed post-guard dequantize parity")

    r_post = (w_cand.to(torch.float32) - w_hat_dev.to(torch.float32)) / s_exp
    hist = torch.histc(r_post, bins=_RESIDUAL_HIST_BINS, min=_RESIDUAL_HIST_LO, max=_RESIDUAL_HIST_HI).to(
        device="cpu", dtype=torch.int64
    )
    stats = {
        "n_elements": int(w_cand.numel()),
        "initial_bf16_mismatches": initial_mismatches,
        "ulp_step_counts": {str(k): int(v) for k, v in ulp_step_counts.items()},
        "max_ulp_steps_used": max_steps_used,
        "final_mismatches": 0,
        "sum_r": float(r_post.sum(dtype=torch.float64).item()),
        "sum_abs_r": float(r_post.abs().sum(dtype=torch.float64).item()),
        "sum_sq_r": float(r_post.square().sum(dtype=torch.float64).item()),
        "min_r": float(r_post.min().item()),
        "max_r": float(r_post.max().item()),
        "n_abs_r_gt_0p5": int((r_post.abs() > 0.5).sum().item()),
        "n_zero_r": int((r_post == 0.0).sum().item()),
        "hist": hist.numpy(),
    }
    return w_cand.to(out_device), stats


def arm_a_clipping_stats(
    w_0: Tensor,
    codes_0: Tensor,
    w_hat: Tensor,
    affine_scales: Tensor,
    affine_zero_points: Tensor,
    group_size: int = AFFINE_GROUP_SIZE,
) -> dict[str, int]:
    """Count interior, outermost-unclipped, and deeply-clipped elements in Arm A (``raw < -0.5`` or ``raw > 7.5``)."""
    s_exp = affine_scales.to(device=w_0.device, dtype=torch.float32).repeat_interleave(group_size, dim=1)
    z_exp = affine_zero_points.to(device=w_0.device, dtype=torch.float32).repeat_interleave(group_size, dim=1)
    raw_cont = w_0.to(torch.float32) / s_exp + z_exp
    outermost = (codes_0 == AFFINE_Q_MIN) | (codes_0 == AFFINE_Q_MAX)
    deeply_low = raw_cont < -0.5
    deeply_high = raw_cont > 7.5
    deeply = deeply_low | deeply_high
    if bool((deeply & (~outermost)).any().item()):
        raise RuntimeError("found deeply clipped weight (raw < -0.5 or raw > 7.5) outside outermost codes {0, 7}")
    abs_r = (w_0.to(torch.float32) - w_hat.to(torch.float32)).abs() / s_exp
    deeply_by_r = outermost & (abs_r > 0.5)
    return {
        "n_total": int(w_0.numel()),
        "n_interior": int((~outermost).sum().item()),
        "n_outermost": int(outermost.sum().item()),
        "n_outermost_unclipped": int((outermost & (~deeply)).sum().item()),
        "n_deeply_clipped": int(deeply.sum().item()),
        "n_deeply_clipped_low": int(deeply_low.sum().item()),
        "n_deeply_clipped_high": int(deeply_high.sum().item()),
        "n_abs_r_gt_0p5_at_outermost": int(deeply_by_r.sum().item()),
    }


def _histogram_quantiles(
    counts: np.ndarray,
    edges: np.ndarray,
    probs: Sequence[float] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99),
) -> dict[str, Optional[float]]:
    total = int(counts.sum())
    if total == 0:
        return {f"p{int(round(100 * p)):02d}": None for p in probs}
    cdf = np.cumsum(counts.astype(np.float64)) / float(total)
    out: dict[str, Optional[float]] = {}
    for p in probs:
        idx = min(int(np.searchsorted(cdf, p)), len(counts) - 1)
        lo_e, hi_e = float(edges[idx]), float(edges[idx + 1])
        prev_cdf = float(cdf[idx - 1]) if idx > 0 else 0.0
        cur_cdf = float(cdf[idx])
        frac = 0.0 if cur_cdf <= prev_cdf else (p - prev_cdf) / (cur_cdf - prev_cdf)
        if math.isinf(lo_e) or math.isinf(hi_e):
            val = lo_e if not math.isinf(lo_e) else hi_e
        else:
            val = lo_e + frac * (hi_e - lo_e)
        out[f"p{int(round(100 * p)):02d}"] = round(float(val), 6)
    return out


def _aggregate_dither_stats(layer_stats: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = sum(int(s["n_elements"]) for s in layer_stats)
    init_mis = sum(int(s["initial_bf16_mismatches"]) for s in layer_stats)
    ulp_counts: dict[str, int] = {}
    for s in layer_stats:
        for k, v in s["ulp_step_counts"].items():
            ulp_counts[k] = ulp_counts.get(k, 0) + int(v)
    hist = np.zeros(_RESIDUAL_HIST_BINS, dtype=np.int64)
    for s in layer_stats:
        hist += s["hist"]
    edges = np.linspace(_RESIDUAL_HIST_LO, _RESIDUAL_HIST_HI, _RESIDUAL_HIST_BINS + 1, dtype=np.float64)
    sum_r = sum(float(s["sum_r"]) for s in layer_stats)
    sum_abs_r = sum(float(s["sum_abs_r"]) for s in layer_stats)
    sum_sq_r = sum(float(s["sum_sq_r"]) for s in layer_stats)
    mean_r = sum_r / total if total else 0.0
    var_r = max(0.0, (sum_sq_r / total) - mean_r * mean_r) if total else 0.0
    return {
        "n_elements": total,
        "initial_bf16_mismatches": init_mis,
        "initial_bf16_mismatch_rate": init_mis / total if total else 0.0,
        "ulp_step_counts": dict(sorted(ulp_counts.items(), key=lambda kv: int(kv[0]))),
        "max_ulp_steps_used": max((int(s["max_ulp_steps_used"]) for s in layer_stats), default=0),
        "final_mismatches": sum(int(s["final_mismatches"]) for s in layer_stats),
        "mean_r": mean_r,
        "mean_abs_r": sum_abs_r / total if total else 0.0,
        "std_r": math.sqrt(var_r),
        "min_r": min(float(s["min_r"]) for s in layer_stats) if layer_stats else 0.0,
        "max_r": max(float(s["max_r"]) for s in layer_stats) if layer_stats else 0.0,
        "n_abs_r_gt_0p5": sum(int(s["n_abs_r_gt_0p5"]) for s in layer_stats),
        "share_abs_r_gt_0p5": sum(int(s["n_abs_r_gt_0p5"]) for s in layer_stats) / total if total else 0.0,
        "n_zero_r": sum(int(s["n_zero_r"]) for s in layer_stats),
        "residual_quantiles": _histogram_quantiles(hist, edges),
    }


def _aggregate_clipping_stats(layer_stats: Sequence[Mapping[str, int]]) -> dict[str, Any]:
    keys = (
        "n_total",
        "n_interior",
        "n_outermost",
        "n_outermost_unclipped",
        "n_deeply_clipped",
        "n_deeply_clipped_low",
        "n_deeply_clipped_high",
        "n_abs_r_gt_0p5_at_outermost",
    )
    totals = {k: sum(int(s[k]) for s in layer_stats) for k in keys}
    n = max(1, totals["n_total"])
    return {
        **totals,
        "share_interior": totals["n_interior"] / n,
        "share_outermost": totals["n_outermost"] / n,
        "share_outermost_unclipped": totals["n_outermost_unclipped"] / n,
        "share_deeply_clipped": totals["n_deeply_clipped"] / n,
        "share_abs_r_gt_0p5_at_outermost": totals["n_abs_r_gt_0p5_at_outermost"] / n,
    }


def _copy_and_sha256(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        for block in iter(lambda: fin.read(1 << 24), b""):
            digest.update(block)
            fout.write(block)
    return digest.hexdigest()


def _open_safetensors_dir(directory: Path) -> dict[str, Any]:
    handles: dict[str, Any] = {}
    files = sorted(Path(directory).glob(f"*{WEIGHT_SUFFIX}"))
    if not files:
        raise FileNotFoundError(f"no {WEIGHT_SUFFIX} files in {directory}")
    for file in files:
        handle = safe_open(str(file), framework="pt")
        for key in handle.keys():
            handles[key] = handle
    return handles


def _estimate_multiplier_star(
    sweep: Mapping[int, Mapping[str, Any]],
    target_flip_rate: float,
) -> dict[str, Any]:
    """Estimate mobility-matched multiplier ``m*`` via log-linear interpolation on ``(log(m), flip_rate(m))``."""
    ordered = sorted(int(m) for m in sweep)
    rates = [float(sweep[m]["flip_rate"]) for m in ordered]
    if target_flip_rate <= 0.0:
        return {"m_star": None, "status": "zero_target_rate", "bracket": None}
    if target_flip_rate <= rates[0]:
        return {
            "m_star": float(ordered[0]),
            "status": "below_or_at_min_grid",
            "bracket": [ordered[0], ordered[0]],
            "jump_ge2_rate_at_nearest": float(sweep[ordered[0]]["jump_ge2_rate_all"]),
            "jump_ge2_share_of_flips_at_nearest": float(sweep[ordered[0]]["jump_ge2_share_of_flips"]),
        }
    if target_flip_rate >= rates[-1]:
        return {
            "m_star": float(ordered[-1]),
            "status": "above_max_grid",
            "bracket": [ordered[-1], ordered[-1]],
            "jump_ge2_rate_at_nearest": float(sweep[ordered[-1]]["jump_ge2_rate_all"]),
            "jump_ge2_share_of_flips_at_nearest": float(sweep[ordered[-1]]["jump_ge2_share_of_flips"]),
        }
    for i in range(len(ordered) - 1):
        m_lo, m_hi = ordered[i], ordered[i + 1]
        r_lo, r_hi = rates[i], rates[i + 1]
        if r_lo <= target_flip_rate <= r_hi:
            if r_hi <= r_lo:
                m_star = float(m_lo)
                frac = 0.0
            else:
                frac = (target_flip_rate - r_lo) / (r_hi - r_lo)
                m_star = math.exp(math.log(m_lo) + frac * (math.log(m_hi) - math.log(m_lo)))
            nearest = m_lo if abs(math.log(m_star) - math.log(m_lo)) <= abs(math.log(m_hi) - math.log(m_star)) else m_hi
            j2_interp = float(sweep[m_lo]["jump_ge2_rate_all"]) + frac * (
                float(sweep[m_hi]["jump_ge2_rate_all"]) - float(sweep[m_lo]["jump_ge2_rate_all"])
            )
            j2_share_interp = float(sweep[m_lo]["jump_ge2_share_of_flips"]) + frac * (
                float(sweep[m_hi]["jump_ge2_share_of_flips"]) - float(sweep[m_lo]["jump_ge2_share_of_flips"])
            )
            return {
                "m_star": round(m_star, 3),
                "status": "interpolated",
                "bracket": [m_lo, m_hi],
                "bracket_rates": [r_lo, r_hi],
                "nearest_grid_m": nearest,
                "jump_ge2_rate_interpolated": j2_interp,
                "jump_ge2_share_of_flips_interpolated": j2_share_interp,
                "jump_ge2_rate_at_nearest": float(sweep[nearest]["jump_ge2_rate_all"]),
                "jump_ge2_share_of_flips_at_nearest": float(sweep[nearest]["jump_ge2_share_of_flips"]),
            }
    return {"m_star": None, "status": "non_monotonic_no_bracket", "bracket": None}


# ---------------------------------------------------------------------------
# Stage 0: Retrospective CPU Counterfactual
# ---------------------------------------------------------------------------


def _eval_centered_multipliers_layer(
    w_hat: Tensor,
    codes_0: Tensor,
    dw: Tensor,
    s_exp: Tensor,
    z_exp: Tensor,
    abs_dw_over_s: Tensor,
    flip_a: Tensor,
    flip_c: Tensor,
    interior_mask: Tensor,
    multipliers: Sequence[int],
) -> dict[int, dict[str, int]]:
    """Exact BF16 flip & multi-bin jump counts for ``BF16(w_B + m * dw)`` using a provably exact sparse filter."""
    w_hat_f = w_hat.to(torch.float32).reshape(-1)
    c0_f = codes_0.reshape(-1)
    dw_f = dw.reshape(-1)
    s_f = s_exp.reshape(-1)
    z_f = z_exp.reshape(-1)
    adws_f = abs_dw_over_s.reshape(-1)
    fa_f = flip_a.reshape(-1)
    fc_f = flip_c.reshape(-1)
    int_f = interior_mask.reshape(-1)

    results: dict[int, dict[str, int]] = {}
    for m in multipliers:
        thresh = SPARSE_MULTIPLIER_THRESHOLD_BIN / float(m)
        cand = adws_f >= thresh
        idx = cand.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            results[int(m)] = {
                "flips": 0,
                "interior_flips": 0,
                "outermost_flips": 0,
                "jump_ge2": 0,
                "inter_a": 0,
                "inter_c": 0,
            }
            continue
        w_m = (w_hat_f.index_select(0, idx) + float(m) * dw_f.index_select(0, idx)).to(torch.bfloat16)
        raw_m = torch.round(w_m.to(torch.float32) / s_f.index_select(0, idx)) + z_f.index_select(0, idx)
        c_m = raw_m.clamp(AFFINE_Q_MIN, AFFINE_Q_MAX).to(torch.int8)
        c0_sub = c0_f.index_select(0, idx)
        diff = (c_m.to(torch.int16) - c0_sub.to(torch.int16)).abs()
        fl = diff > 0
        int_sub = int_f.index_select(0, idx)
        results[int(m)] = {
            "flips": int(fl.sum().item()),
            "interior_flips": int((fl & int_sub).sum().item()),
            "outermost_flips": int((fl & (~int_sub)).sum().item()),
            "jump_ge2": int((diff >= 2).sum().item()),
            "inter_a": int((fl & fa_f.index_select(0, idx)).sum().item()),
            "inter_c": int((fl & fc_f.index_select(0, idx)).sum().item()),
        }
    return results


def _analyze_counterfactual_transition(
    *,
    label: str,
    target_paths: Sequence[str],
    w0_handles: Mapping[str, Any],
    wend_handles: Mapping[str, Any],
    scales_by_path: Mapping[str, Tensor],
    zps_by_path: Mapping[str, Tensor],
    base_seed: int = BASE_DITHER_SEED,
    multipliers: Sequence[int] = MULTIPLIER_GRID,
    group_size: int = AFFINE_GROUP_SIZE,
    expected_start_snap_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """Run exact BF16 retrospective counterfactual across all ``target_paths`` on CPU."""
    started = time.monotonic()
    sorted_paths = sorted(target_paths)

    snap_digests: dict[str, dict[str, bytes]] = {arm: {} for arm in STAGE1_ARMS}
    arm_a_clip_layers: list[dict[str, int]] = []
    dither_layers: list[dict[str, Any]] = []

    arm_totals: dict[str, dict[str, Any]] = {
        arm: {
            "n_total": 0,
            "n_moved": 0,
            "sum_sq_dw": 0.0,
            "flips_all": 0,
            "flips_step1": 0,
            "flips_step_gt1": 0,
            "flips_interior": 0,
            "flips_outermost": 0,
            "flips_outermost_unclipped_a": 0,
            "flips_deeply_clipped_a": 0,
            "invisible_moves": 0,
            "invisible_sq_dw": 0.0,
        }
        for arm in STAGE1_ARMS
    }
    pair_totals: dict[str, dict[str, int]] = {
        key: {"any_inter": 0, "any_union": 0, "exact_inter": 0, "conflict": 0}
        for key in ("a_vs_c", "a_vs_b", "b_vs_c")
    }
    mult_totals: dict[int, dict[str, int]] = {
        int(m): {"flips": 0, "interior_flips": 0, "outermost_flips": 0, "jump_ge2": 0, "inter_a": 0, "inter_c": 0}
        for m in multipliers
    }

    dw_over_s_hist = np.zeros(len(_DW_OVER_S_HIST_EDGES) - 1, dtype=np.int64)
    sum_abs_dw_over_s = 0.0
    max_abs_dw_over_s = 0.0
    n_dw_ge_0p5 = 0
    n_dw_ge_1p0 = 0
    analytic_expected_flips_sum = 0.0
    analytic_expected_flips_interior_sum = 0.0
    w_a_end_exact_matches = 0

    for layer_idx, path in enumerate(sorted_paths):
        key = f"{path}.weight"
        w_0 = w0_handles[key].get_tensor(key).to("cpu")
        w_end = wend_handles[key].get_tensor(key).to("cpu")
        sc = scales_by_path[path].to("cpu")
        zp = zps_by_path[path].to("cpu")

        codes_0 = affine_quantize_to_codes(w_0, sc, zp, group_size)
        w_hat = affine_dequantize(codes_0, sc, zp, group_size)
        s_exp = sc.to(torch.float32).repeat_interleave(group_size, dim=1)
        z_exp = zp.to(torch.float32).repeat_interleave(group_size, dim=1)

        w_a = w_0
        w_b = build_centered_weight(codes_0, sc, zp, group_size)
        w_c, d_stat = code_preserving_uniform_dither(
            w_hat, codes_0, sc, zp, seed=base_seed + layer_idx, group_size=group_size
        )
        dither_layers.append(d_stat)
        arm_a_clip_layers.append(arm_a_clipping_stats(w_0, codes_0, w_hat, sc, zp, group_size))

        # Exact step-0 code & snapped-weight parity across A, B, C
        for arm_name, w_init in (("orig", w_a), ("centered", w_b), ("dither", w_c)):
            snap0 = snap_affine_weight(w_init, sc, zp, group_size)
            if not torch.equal(snap0.codes, codes_0) or not torch.equal(snap0.snapped_weight, w_hat):
                raise RuntimeError(f"step-0 parity failure on arm={arm_name} layer={path}")
            snap_digests[arm_name][key] = bf16_bytes_sha256(snap0.snapped_weight)

        # Frozen observed displacement dw = w_end - w_0
        dw = w_end.to(torch.float32) - w_0.to(torch.float32)
        moved = dw != 0.0
        sq_dw = dw * dw
        abs_dw_over_s = dw.abs() / s_exp

        # Histogram + summary stats of |dw|/s_0 (O(1) torch.histc)
        dw_over_s_hist += _fast_dw_over_s_hist(abs_dw_over_s)
        sum_abs_dw_over_s += float(abs_dw_over_s.sum(dtype=torch.float64).item())
        max_abs_dw_over_s = max(max_abs_dw_over_s, float(abs_dw_over_s.max().item()))
        n_dw_ge_0p5 += int((abs_dw_over_s >= 0.5).sum().item())
        n_dw_ge_1p0 += int((abs_dw_over_s >= 1.0).sum().item())

        # Regimes from w_0 & codes_0
        raw_a = w_0.to(torch.float32) / s_exp + z_exp
        outermost = (codes_0 == AFFINE_Q_MIN) | (codes_0 == AFFINE_Q_MAX)
        interior = ~outermost
        deeply_a = (raw_a < -0.5) | (raw_a > 7.5)
        outer_unclipped_a = outermost & (~deeply_a)

        # Analytic frozen-displacement stochastic rounding prediction E[min(|delta|, 1)]
        # Accounting for saturation: outward moves from c=0 (dw < 0) or c=7 (dw > 0) have 0 flip probability.
        can_flip_dir = interior | ((codes_0 == AFFINE_Q_MIN) & (dw > 0)) | ((codes_0 == AFFINE_Q_MAX) & (dw < 0))
        prob_flip = torch.where(can_flip_dir, abs_dw_over_s.clamp_max(1.0), torch.zeros_like(abs_dw_over_s))
        analytic_expected_flips_sum += float(prob_flip.sum(dtype=torch.float64).item())
        analytic_expected_flips_interior_sum += float(
            torch.where(interior, abs_dw_over_s.clamp_max(1.0), torch.zeros_like(abs_dw_over_s))
            .sum(dtype=torch.float64)
            .item()
        )

        # Apply identical frozen displacement in BF16 to A, B, C
        w_a_end = (w_a.to(torch.float32) + dw).to(torch.bfloat16)
        w_a_end_exact_matches += int(torch.equal(w_a_end, w_end))
        w_b_end = (w_b.to(torch.float32) + dw).to(torch.bfloat16)
        w_c_end = (w_c.to(torch.float32) + dw).to(torch.bfloat16)

        codes_end = {
            "orig": affine_quantize_to_codes(w_a_end, sc, zp, group_size),
            "centered": affine_quantize_to_codes(w_b_end, sc, zp, group_size),
            "dither": affine_quantize_to_codes(w_c_end, sc, zp, group_size),
        }

        flips: dict[str, Tensor] = {}
        dc_signed: dict[str, Tensor] = {}
        n_el = int(codes_0.numel())
        n_mv = int(moved.sum().item())
        sum_sq = float(sq_dw.sum(dtype=torch.float64).item())

        for arm_name in STAGE1_ARMS:
            c_e = codes_end[arm_name]
            dc = c_e.to(torch.int16) - codes_0.to(torch.int16)
            abs_dc = dc.abs()
            fl = abs_dc > 0
            flips[arm_name] = fl
            dc_signed[arm_name] = dc
            inv = moved & (~fl)
            t = arm_totals[arm_name]
            t["n_total"] += n_el
            t["n_moved"] += n_mv
            t["sum_sq_dw"] += sum_sq
            t["flips_all"] += int(fl.sum().item())
            t["flips_step1"] += int((abs_dc == 1).sum().item())
            t["flips_step_gt1"] += int((abs_dc >= 2).sum().item())
            t["flips_interior"] += int((fl & interior).sum().item())
            t["flips_outermost"] += int((fl & outermost).sum().item())
            t["flips_outermost_unclipped_a"] += int((fl & outer_unclipped_a).sum().item())
            t["flips_deeply_clipped_a"] += int((fl & deeply_a).sum().item())
            t["invisible_moves"] += int(inv.sum().item())
            t["invisible_sq_dw"] += float(torch.where(inv, sq_dw, torch.zeros_like(sq_dw)).sum(dtype=torch.float64).item())

        for pkey, x_arm, y_arm in (("a_vs_c", "orig", "dither"), ("a_vs_b", "orig", "centered"), ("b_vs_c", "centered", "dither")):
            fx, fy = flips[x_arm], flips[y_arm]
            inter = fx & fy
            union = fx | fy
            exact = inter & (codes_end[x_arm] == codes_end[y_arm])
            conflict = inter & ((dc_signed[x_arm] * dc_signed[y_arm]) < 0)
            pt = pair_totals[pkey]
            pt["any_inter"] += int(inter.sum().item())
            pt["any_union"] += int(union.sum().item())
            pt["exact_inter"] += int(exact.sum().item())
            pt["conflict"] += int(conflict.sum().item())

        m_layer = _eval_centered_multipliers_layer(
            w_hat, codes_0, dw, s_exp, z_exp, abs_dw_over_s, flips["orig"], flips["dither"], interior, multipliers
        )
        for m, mstats in m_layer.items():
            for mk, mv in mstats.items():
                mult_totals[m][mk] += mv

        if (layer_idx + 1) % 64 == 0 or (layer_idx + 1) == len(sorted_paths):
            print(
                f"[stage0:{label}] {layer_idx + 1}/{len(sorted_paths)} layers "
                f"({time.monotonic() - started:.1f}s)",
                flush=True,
            )

    arm_snap_shas = {arm: named_digest_sha256(snap_digests[arm]) for arm in STAGE1_ARMS}
    if len(set(arm_snap_shas.values())) != 1:
        raise RuntimeError(f"step-0 snapped SHA mismatch across arms: {arm_snap_shas}")
    if expected_start_snap_sha256 is not None and arm_snap_shas["orig"] != expected_start_snap_sha256:
        raise RuntimeError(
            f"step-0 snapped SHA {arm_snap_shas['orig']} != expected {expected_start_snap_sha256}"
        )

    clip_summary = _aggregate_clipping_stats(arm_a_clip_layers)
    dither_summary = _aggregate_dither_stats(dither_layers)
    n_total = clip_summary["n_total"]
    n_int = max(1, clip_summary["n_interior"])
    n_out = max(1, clip_summary["n_outermost"])
    n_out_unc = max(1, clip_summary["n_outermost_unclipped"])
    n_deep = max(1, clip_summary["n_deeply_clipped"])

    arms_report: dict[str, Any] = {}
    for arm_name, t in arm_totals.items():
        arms_report[arm_name] = {
            "step0_snapped_sha256": arm_snap_shas[arm_name],
            "n_total": t["n_total"],
            "flips_all": t["flips_all"],
            "flip_rate_all": t["flips_all"] / max(1, t["n_total"]),
            "flips_step1": t["flips_step1"],
            "flips_step_gt1": t["flips_step_gt1"],
            "flips_interior": t["flips_interior"],
            "flip_rate_interior": t["flips_interior"] / n_int,
            "flips_outermost": t["flips_outermost"],
            "flip_rate_outermost": t["flips_outermost"] / n_out,
            "flips_outermost_unclipped_in_A": t["flips_outermost_unclipped_a"],
            "flip_rate_outermost_unclipped_in_A": t["flips_outermost_unclipped_a"] / n_out_unc,
            "flips_deeply_clipped_in_A": t["flips_deeply_clipped_a"],
            "flip_rate_deeply_clipped_in_A": t["flips_deeply_clipped_a"] / n_deep if clip_summary["n_deeply_clipped"] else 0.0,
            "invisible_moves": t["invisible_moves"],
            "invisible_share_of_moved": t["invisible_moves"] / max(1, t["n_moved"]),
            "invisible_sq_dw_share": t["invisible_sq_dw"] / max(1e-30, t["sum_sq_dw"]),
        }

    overlaps_report: dict[str, Any] = {}
    for pkey, pt in pair_totals.items():
        union = pt["any_union"]
        overlaps_report[pkey] = {
            "any_flip_intersection": pt["any_inter"],
            "any_flip_union": union,
            "any_flip_jaccard": pt["any_inter"] / union if union else 0.0,
            "exact_code_intersection": pt["exact_inter"],
            "exact_code_jaccard": pt["exact_inter"] / union if union else 0.0,
            "conflicting_direction_flips": pt["conflict"],
        }

    flips_a_tot = arm_totals["orig"]["flips_all"]
    flips_c_tot = arm_totals["dither"]["flips_all"]
    mult_report: dict[int, dict[str, Any]] = {}
    for m in sorted(mult_totals):
        mt = mult_totals[m]
        fl = mt["flips"]
        u_a = fl + flips_a_tot - mt["inter_a"]
        u_c = fl + flips_c_tot - mt["inter_c"]
        mult_report[m] = {
            "multiplier": m,
            "flips": fl,
            "flip_rate": fl / max(1, n_total),
            "interior_flip_rate": mt["interior_flips"] / n_int,
            "outermost_flip_rate": mt["outermost_flips"] / n_out,
            "jump_ge2_count": mt["jump_ge2"],
            "jump_ge2_rate_all": mt["jump_ge2"] / max(1, n_total),
            "jump_ge2_share_of_flips": mt["jump_ge2"] / fl if fl else 0.0,
            "jaccard_vs_orig": mt["inter_a"] / u_a if u_a else 0.0,
            "jaccard_vs_dither": mt["inter_c"] / u_c if u_c else 0.0,
        }

    m_star_a = _estimate_multiplier_star(mult_report, arms_report["orig"]["flip_rate_all"])
    m_star_c = _estimate_multiplier_star(mult_report, arms_report["dither"]["flip_rate_all"])

    return {
        "label": label,
        "layers": len(sorted_paths),
        "n_elements": n_total,
        "w_a_end_exact_bf16_layers": f"{w_a_end_exact_matches}/{len(sorted_paths)}",
        "step0_parity_all_arms_identical": True,
        "step0_snapped_sha256": arm_snap_shas["orig"],
        "arm_a_clipping": clip_summary,
        "arm_c_dither_init": dither_summary,
        "displacement_distribution": {
            "n_moved": arm_totals["orig"]["n_moved"],
            "moved_share": arm_totals["orig"]["n_moved"] / max(1, n_total),
            "zero_update_share": 1.0 - (arm_totals["orig"]["n_moved"] / max(1, n_total)),
            "mean_abs_dw_over_s0": sum_abs_dw_over_s / max(1, n_total),
            "max_abs_dw_over_s0": max_abs_dw_over_s,
            "share_ge_0p5": n_dw_ge_0p5 / max(1, n_total),
            "share_ge_1p0": n_dw_ge_1p0 / max(1, n_total),
            "quantiles_abs_dw_over_s0": _histogram_quantiles(
                dw_over_s_hist, _DW_OVER_S_HIST_EDGES, probs=(0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
            ),
            "analytic_stochastic_rounding_expected_flip_rate_all": analytic_expected_flips_sum / max(1, n_total),
            "analytic_stochastic_rounding_expected_flip_rate_interior": analytic_expected_flips_interior_sum / n_int,
        },
        "arms": arms_report,
        "flip_overlaps": overlaps_report,
        "centered_lr_multiplier_sweep": {str(m): mult_report[m] for m in sorted(mult_report)},
        "estimated_m_star_matching_orig": m_star_a,
        "estimated_m_star_matching_dither": m_star_c,
        "runtime_seconds": round(time.monotonic() - started, 1),
    }


def run_stage0_counterfactual(
    *,
    b1_dir: Path = Path(B1_600_DIR),
    step250_dir: Path = Path(STEP250_21B2_DIR),
    step125_dir: Optional[Path] = Path(STEP125_21B2_DIR),
    affine_params_path: Path = Path(AFFINE_PARAMS_FILE),
    manifest_path: Path = REPO_ROOT / MODULE_MANIFEST_REL,
    out_json: Optional[Path] = None,
    out_md: Optional[Path] = None,
    verify_expected_shas: bool = True,
    base_seed: int = BASE_DITHER_SEED,
) -> dict[str, Any]:
    """Run Stage 0 retrospective CPU counterfactual on verified Volume checkpoints (0 GPU min)."""
    started = time.monotonic()
    targets = list(json.loads(Path(manifest_path).read_text(encoding="utf-8"))["wrap"]["wrapped_paths"])
    scratch = Path(tempfile.mkdtemp(prefix="qep_21q_stage0_"))
    try:
        # Stream-copy checkpoints to local scratch while computing exact SHA-256 in one sequential read.
        b1_local = scratch / "b1_600"
        b1_sha = _copy_and_sha256(b1_dir / "model.safetensors", b1_local / "model.safetensors")
        if verify_expected_shas and b1_sha != EXPECTED_B1_MASTER_SHA256:
            raise ValueError(f"B1-600 SHA mismatch: {b1_sha} != {EXPECTED_B1_MASTER_SHA256}")

        s250_local = scratch / "step250"
        s250_sha = _copy_and_sha256(step250_dir / "model.safetensors", s250_local / "model.safetensors")
        if verify_expected_shas and s250_sha != EXPECTED_21B2_STEP250_SHA256:
            raise ValueError(f"#21B2 Step-250 SHA mismatch: {s250_sha} != {EXPECTED_21B2_STEP250_SHA256}")

        w0_h = _open_safetensors_dir(b1_local)
        s250_h = _open_safetensors_dir(s250_local)
        expected_shapes = {
            path: (
                int(w0_h[f"{path}.weight"].get_slice(f"{path}.weight").get_shape()[0]),
                int(w0_h[f"{path}.weight"].get_slice(f"{path}.weight").get_shape()[1]) // AFFINE_GROUP_SIZE,
            )
            for path in targets
        }

        if verify_expected_shas:
            scales, zps, params_binding = verify_affine_params(
                affine_params_path, EXPECTED_AFFINE_PARAMS_SHA256, expected_shapes, group_size=AFFINE_GROUP_SIZE
            )
        else:
            actual_params_sha = file_sha256(affine_params_path)
            scales, zps, params_binding = verify_affine_params(
                affine_params_path, actual_params_sha, expected_shapes, group_size=AFFINE_GROUP_SIZE
            )

        s250_buf_check = verify_checkpoint_buffers_unchanged(s250_local, scales, zps)
        expected_snap = EXPECTED_START_SNAP_SHA256 if verify_expected_shas else None

        transitions: dict[str, Any] = {}
        transitions["step250"] = _analyze_counterfactual_transition(
            label="b1_600_to_21b2_step250",
            target_paths=targets,
            w0_handles=w0_h,
            wend_handles=s250_h,
            scales_by_path=scales,
            zps_by_path=zps,
            base_seed=base_seed,
            expected_start_snap_sha256=expected_snap,
        )

        # Release step-250 handles & scratch copy before optional step-125 copy to keep peak /tmp <= 32 GB
        del s250_h
        shutil.rmtree(s250_local, ignore_errors=True)

        step125_info: dict[str, Any] = {"present": False, "path": None if step125_dir is None else str(step125_dir)}
        if step125_dir is not None and (step125_dir / "model.safetensors").is_file():
            s125_local = scratch / "step125"
            s125_sha = _copy_and_sha256(step125_dir / "model.safetensors", s125_local / "model.safetensors")
            s125_buf = verify_checkpoint_buffers_unchanged(s125_local, scales, zps)
            s125_h = _open_safetensors_dir(s125_local)
            transitions["step125"] = _analyze_counterfactual_transition(
                label="b1_600_to_21b2_step125",
                target_paths=targets,
                w0_handles=w0_h,
                wend_handles=s125_h,
                scales_by_path=scales,
                zps_by_path=zps,
                base_seed=base_seed,
                expected_start_snap_sha256=expected_snap,
            )
            del s125_h
            shutil.rmtree(s125_local, ignore_errors=True)
            step125_info = {
                "present": True,
                "path": str(step125_dir),
                "model_safetensors_sha256": s125_sha,
                "buffer_invariance": s125_buf,
            }

        report = {
            "stage": "stage0_retrospective_cpu_counterfactual_21q",
            "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "base_dither_seed": base_seed,
            "inputs": {
                "b1_600_dir": str(b1_dir),
                "b1_600_sha256": b1_sha,
                "step250_dir": str(step250_dir),
                "step250_sha256": s250_sha,
                "step250_buffer_invariance": s250_buf_check,
                "step125": step125_info,
                "affine_params_binding": params_binding,
            },
            "scientific_scope_note": (
                "Retrospective frozen-displacement counterfactual on cross-grid B1-600 -> 5c_nosmooth residuals "
                "(not converged same-grid QAT residuals). Frozen-displacement unbiasedness E[Delta w_hat] = Delta w "
                "is a first-step / frozen-displacement stochastic-rounding identity, NOT a guarantee of multi-step "
                "optimization superiority or KL improvement."
            ),
            "transitions": transitions,
            "passed": True,
            "runtime_seconds": round(time.monotonic() - started, 1),
        }
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_counterfactual_markdown(report), encoding="utf-8")
    return report


def render_counterfactual_markdown(report: Mapping[str, Any]) -> str:
    """Render concise Markdown summary for Stage 0 counterfactual report."""
    lines = [
        "# EdgeThink #21Q — Stage 0 Retrospective CPU Counterfactual",
        "",
        f"**Generated UTC:** `{report['utc']}` | **Runtime:** `{report['runtime_seconds']} s` (Modal CPU, `0` GPUs) | **Dither Seed Base:** `{report['base_dither_seed']}`",
        "",
        f"> **Scientific Scope:** {report['scientific_scope_note']}",
        "",
        "## 1. Verified Immutable Inputs",
        f"- **B1-600 Master:** `{report['inputs']['b1_600_sha256']}`",
        f"- **#21B2 Step 250:** `{report['inputs']['step250_sha256']}` (`258/258` stored affine buffers invariant)",
        f"- **Fixed `affine_params`:** `{report['inputs']['affine_params_binding']['sha256']}` (`5c_nosmooth`, `g=32`, `zp=int3`)",
        f"- **#21B2 Step 125 present:** `{report['inputs']['step125']['present']}`",
        "",
    ]

    for key in ("step250", "step125"):
        if key not in report["transitions"]:
            continue
        tr = report["transitions"][key]
        clip = tr["arm_a_clipping"]
        dith = tr["arm_c_dither_init"]
        disp = tr["displacement_distribution"]
        ov = tr["flip_overlaps"]
        lines.extend(
            [
                f"## Transition: `{tr['label']}` (`{tr['n_elements']:,}` weights across `{tr['layers']}` layers)",
                "",
                f"- **Step-0 Parity:** All 3 arms identical (`0` code mismatches, snapped SHA `{tr['step0_snapped_sha256']}`).",
                f"- **Arm A Deeply Clipped (`raw < -0.5` or `raw > 7.5`):** `{clip['n_deeply_clipped']:,}` / `{clip['n_total']:,}` (`{clip['share_deeply_clipped']:.4%}`; low=`{clip['n_deeply_clipped_low']:,}`, high=`{clip['n_deeply_clipped_high']:,}`; `|r_A|>0.5` at outermost=`{clip['n_abs_r_gt_0p5_at_outermost']:,}`).",
                f"- **Arm C BF16 `nextafter` Guard:** `{dith['initial_bf16_mismatches']:,}` initial mismatches (`{dith['initial_bf16_mismatch_rate']:.5%}`), ULP steps=`{dith['ulp_step_counts']}`, max ULPs=`{dith['max_ulp_steps_used']}`, final mismatches=`{dith['final_mismatches']}`.",
                f"- **Arm C Post-BF16 Residual `r_C`:** mean=`{dith['mean_r']:+.6f}`, mean|r|=`{dith['mean_abs_r']:.4f}`, std=`{dith['std_r']:.4f}`, quantiles `p10/p25/p50/p75/p90`=`{dith['residual_quantiles']['p10']}/{dith['residual_quantiles']['p25']}/{dith['residual_quantiles']['p50']}/{dith['residual_quantiles']['p75']}/{dith['residual_quantiles']['p90']}`.",
                f"- **Frozen Displacement `|Δw|/s_0`:** moved=`{disp['moved_share']:.2%}`, mean=`{disp['mean_abs_dw_over_s0']:.5f}`, p50=`{disp['quantiles_abs_dw_over_s0']['p50']}`, p90=`{disp['quantiles_abs_dw_over_s0']['p90']}`, p99=`{disp['quantiles_abs_dw_over_s0']['p99']}`, max=`{disp['max_abs_dw_over_s0']:.4f}`; analytic stochastic-rounding predicted flip rate=`{disp['analytic_stochastic_rounding_expected_flip_rate_all']:.4%}` (interior=`{disp['analytic_stochastic_rounding_expected_flip_rate_interior']:.4%}`).",
                "",
                "### Predicted Endpoint Code-Flip Rates (Frozen Displacement in BF16)",
                "",
                "| Arm | Overall Flip Rate | Interior (`1..6`) | Outermost All (`0,7`) | Outermost Unclipped (A) | Deeply Clipped (A) | Step >=2 Jumps | Invisible Move Share (`Δw²` Share) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm in STAGE1_ARMS:
            a = tr["arms"][arm]
            lines.append(
                f"| `{arm}` | **{a['flip_rate_all']:.4%}** (`{a['flips_all']:,}`) | {a['flip_rate_interior']:.4%} | "
                f"{a['flip_rate_outermost']:.4%} | {a['flip_rate_outermost_unclipped_in_A']:.4%} | "
                f"{a['flip_rate_deeply_clipped_in_A']:.4%} | {a['flips_step_gt1']:,} | "
                f"{a['invisible_share_of_moved']:.3%} ({a['invisible_sq_dw_share']:.2%}) |"
            )
        lines.extend(
            [
                "",
                "### Pairwise Flip-Set Overlap",
                "",
                "| Pair | Any-Flip Intersection | Any-Flip Union | Any-Flip Jaccard | Exact-Code Jaccard | Conflicting Flips |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for pkey, plabel in (("a_vs_c", "A (Original) vs C (Dither)"), ("a_vs_b", "A (Original) vs B (Centered)"), ("b_vs_c", "B (Centered) vs C (Dither)")):
            p = ov[pkey]
            lines.append(
                f"| {plabel} | {p['any_flip_intersection']:,} | {p['any_flip_union']:,} | "
                f"{p['any_flip_jaccard']:.5f} | {p['exact_code_jaccard']:.5f} | {p['conflicting_direction_flips']:,} |"
            )

        ma = tr["estimated_m_star_matching_orig"]
        mc = tr["estimated_m_star_matching_dither"]
        lines.extend(
            [
                "",
                "### Mobility-Matched Centered LR Multiplier Sweep (`w_B + m · Δw` in BF16)",
                "",
                f"- **Estimated `m*` matching Arm A (`orig`) flip rate:** `m* = {ma['m_star']}` (`{ma['status']}`, bracket=`{ma['bracket']}`, jump>=2 share of flips at nearest=`{ma.get('jump_ge2_share_of_flips_at_nearest', 0.0):.2%}`).",
                f"- **Estimated `m*` matching Arm C (`dither`) flip rate:** `m* = {mc['m_star']}` (`{mc['status']}`, bracket=`{mc['bracket']}`, jump>=2 share of flips at nearest=`{mc.get('jump_ge2_share_of_flips_at_nearest', 0.0):.2%}`).",
                "",
                "| `m` | Flip Rate | Flips | Interior Flip | Outermost Flip | `>=2`-Bin Jumps (All / of Flips) | Jaccard vs A | Jaccard vs C |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m in sorted(int(k) for k in tr["centered_lr_multiplier_sweep"]):
            mv = tr["centered_lr_multiplier_sweep"][str(m)]
            lines.append(
                f"| `{m}x` | {mv['flip_rate']:.4%} | {mv['flips']:,} | {mv['interior_flip_rate']:.4%} | "
                f"{mv['outermost_flip_rate']:.4%} | {mv['jump_ge2_rate_all']:.4%} / {mv['jump_ge2_share_of_flips']:.2%} | "
                f"{mv['jaccard_vs_orig']:.5f} | {mv['jaccard_vs_dither']:.5f} |"
            )
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Stage 1: Runtime Recipe Builder & Matched 100-Step Native Halo QAD Runner
# ---------------------------------------------------------------------------


def build_stage1_arm_config(
    arm: str,
    *,
    base_recipe_path: Path = REPO_ROOT / BASE_RECIPE_REL,
    output_dir: Optional[str] = None,
    extra_sets: Sequence[str] = (),
    allow_arm_d: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build runtime Stage-1 Halo & EdgeThink config in memory from ``qad_w3_affine_21b2.yaml`` (zero repo YAML edits).

    Arm D differs from Arm B in ``learning_rate`` alone. Raises when the recipe's ``weight_decay`` is not exactly
    zero: AdamW's decay is ``1 - lr * weight_decay``, so any nonzero value would couple it to the arm's rate.
    """
    require_qep_arm(arm, allow_arm_d=allow_arm_d)
    halo, edge = common.load_recipe(base_recipe_path)
    halo.update(STAGE1_LOCKED_HALO_OVERRIDES)
    if arm == ARM_D:
        halo["learning_rate"] = ARM_D_LEARNING_RATE
    halo["output_dir"] = output_dir or f"{QEP_RUN_ROOT}/{arm}"
    common.apply_sets(halo, extra_sets)
    if float(halo["weight_decay"]) != 0.0:
        raise ValueError(f"arm={arm} recipe weight_decay must be exactly 0.0, got {halo['weight_decay']!r}")
    edge["init_tag"] = f"qep_21q_{arm}"
    plan = qad21b2.validate_affine_qad_recipe(halo, edge)
    plan["qep_arm"] = arm
    plan["qep_dither_seed"] = BASE_DITHER_SEED if arm == "dither" else None
    plan["qep_learning_rate"] = float(halo["learning_rate"])
    plan["qep_recipe_weight_decay"] = float(halo["weight_decay"])
    return halo, edge, plan


def apply_qep_arm_init_to_model(
    model: nn.Module,
    arm: str,
    *,
    base_seed: int = BASE_DITHER_SEED,
    expected_snap_sha256: Optional[str] = None,
    work_device: Optional[str] = None,
) -> dict[str, Any]:
    """Initialize all wrapped ``AffineSTEQuantizedLinear`` master weights for ``arm`` and assert exact step-0 parity."""
    kind = resolve_arm_init_kind(arm)
    wrapped: dict[str, AffineSTEQuantizedLinear] = {
        name: mod for name, mod in model.named_modules() if isinstance(mod, AffineSTEQuantizedLinear)
    }
    if not wrapped:
        raise ValueError("model holds no AffineSTEQuantizedLinear layers")

    dev = torch.device(work_device if work_device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    sorted_names = sorted(wrapped)
    arm_a_clip_layers: list[dict[str, int]] = []
    dither_layers: list[dict[str, Any]] = []
    snap_digests: dict[str, bytes] = {}
    max_master_diff_from_hat = 0.0
    total_mismatches = 0

    with torch.no_grad():
        for layer_idx, name in enumerate(sorted_names):
            layer = wrapped[name]
            param_dev = layer.weight.device
            w_0 = layer.weight.detach().to(dev).contiguous()
            sc = layer.affine_scales.detach().to(dev).contiguous()
            zp = layer.affine_zero_points.detach().to(dev).contiguous()
            codes_0 = affine_quantize_to_codes(w_0, sc, zp, layer.group_size)
            w_hat = affine_dequantize(codes_0, sc, zp, layer.group_size)
            arm_a_clip_layers.append(arm_a_clipping_stats(w_0, codes_0, w_hat, sc, zp, layer.group_size))

            if kind == "orig":
                w_init = w_0
            elif kind == "centered":
                w_init = build_centered_weight(codes_0, sc, zp, layer.group_size)
            else:
                w_init, d_stat = code_preserving_uniform_dither(
                    w_hat,
                    codes_0,
                    sc,
                    zp,
                    seed=base_seed + layer_idx,
                    group_size=layer.group_size,
                    work_device=dev,
                )
                dither_layers.append(d_stat)

            if kind != "orig":
                layer.weight.copy_(w_init.to(device=param_dev, dtype=torch.bfloat16))

            # Verify initialized master weight snaps bit-for-bit identically to codes_0 & w_hat
            live_snap = snap_affine_weight(w_init, sc, zp, layer.group_size)
            verify_affine_on_grid(live_snap)
            mis = int((live_snap.codes != codes_0).sum().item())
            total_mismatches += mis
            if mis != 0 or not torch.equal(live_snap.snapped_weight, w_hat):
                raise RuntimeError(f"step-0 representation parity failed on arm={arm} layer={name}: mismatches={mis}")
            snap_digests[f"{name}.weight"] = bf16_bytes_sha256(live_snap.snapped_weight)
            diff_hat = float((w_init.float() - w_hat.float()).abs().max().item())
            max_master_diff_from_hat = max(max_master_diff_from_hat, diff_hat)

    if kind == "centered" and max_master_diff_from_hat != 0.0:
        raise RuntimeError(f"arm={arm} (centered) must have exact zero residual, got max diff {max_master_diff_from_hat}")
    if kind == "dither" and max_master_diff_from_hat == 0.0:
        raise RuntimeError("Arm C (dither) unexpectedly has zero residual from w_hat")

    live_sha = named_digest_sha256(snap_digests)
    if expected_snap_sha256 is not None and live_sha != expected_snap_sha256:
        raise RuntimeError(f"arm={arm} step-0 snapped SHA {live_sha} != expected {expected_snap_sha256}")

    return {
        "arm": arm,
        "layers_verified": len(sorted_names),
        "total_code_mismatches": total_mismatches,
        "step0_snap_sha256": live_sha,
        "max_master_abs_diff_from_w_hat": max_master_diff_from_hat,
        "arm_a_source_clipping": _aggregate_clipping_stats(arm_a_clip_layers),
        "arm_c_dither_stats": _aggregate_dither_stats(dither_layers) if dither_layers else None,
    }


def compute_wrapped_grad_digest(model: nn.Module) -> dict[str, Any]:
    """Compute deterministic SHA-256 digest and audit over all wrapped ``AffineSTEQuantizedLinear.weight.grad``."""
    wrapped = {name: mod for name, mod in model.named_modules() if isinstance(mod, AffineSTEQuantizedLinear)}
    digests: dict[str, bytes] = {}
    total_sq = 0.0
    max_abs = 0.0
    for name in sorted(wrapped):
        grad = wrapped[name].weight.grad
        if grad is None:
            raise RuntimeError(f"missing step-1 gradient on wrapped layer {name}")
        g_det = grad.detach()
        g_f = g_det.float()
        if not bool(torch.isfinite(g_f).all().item()):
            raise RuntimeError(f"non-finite step-1 gradient on wrapped layer {name}")
        total_sq += float(g_f.square().sum(dtype=torch.float64).item())
        max_abs = max(max_abs, float(g_f.abs().max().item()))
        if g_det.dtype == torch.bfloat16:
            digests[f"{name}.weight.grad"] = bf16_bytes_sha256(g_det)
        else:
            raw = g_det.to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            digests[f"{name}.weight.grad"] = hashlib.sha256(raw).digest()
    audit = qad21b2._affine_layer_gradients(model)
    return {
        "grad_sha256": named_digest_sha256(digests),
        "grad_l2_norm": math.sqrt(total_sq),
        "grad_max_abs": max_abs,
        **audit,
    }


def qep_policy_loader(
    original: Callable[..., Any],
    plan: Mapping[str, Any],
    state: dict[str, Any],
    output_dir: Path,
    arm: str,
    base_seed: int = BASE_DITHER_SEED,
) -> Callable[..., Any]:
    """Wrap ``teacher_distill.load_policy_model`` with SHA-bound affine wrapping + exact Arm A/B/C init."""

    def load(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        if hasattr(result, "model"):
            model, tokenizer = result.model, getattr(result, "tokenizer", None)
        else:
            model, tokenizer = result[0], result[1]

        prefixes = tuple(plan["quantizer"]["allowed_target_prefixes"])
        pre_manifest = build_affine_module_manifest(
            model, group_size=AFFINE_GROUP_SIZE, allowed_target_prefixes=prefixes
        )
        if pre_manifest["summary"]["violations"]:
            raise RuntimeError(f"affine manifest violations: {pre_manifest['summary']['violations']}")
        expected_shapes = {
            m["path"]: (int(m["weight_shape"][0]), int(m["weight_shape"][1]) // AFFINE_GROUP_SIZE)
            for m in pre_manifest["modules"]
            if m["quantized"]
        }
        scales, zps, params_binding = verify_affine_params(
            plan["affine_params_file"],
            plan["affine_params_sha256"],
            expected_shapes,
            group_size=AFFINE_GROUP_SIZE,
        )
        manifest = wrap_decoder_linears_affine(
            model,
            scales,
            zps,
            group_size=AFFINE_GROUP_SIZE,
            allowed_target_prefixes=prefixes,
            freeze_non_targets=True,
        )
        wrapped_n = manifest["wrap"]["num_wrapped_modules"]
        expected_n = int(plan["quantizer"]["expected_wrapped_linears"])
        if wrapped_n != expected_n:
            raise RuntimeError(f"wrapped {wrapped_n} affine linears, expected {expected_n}")

        # Apply exact Arm A/B/C initialization on GPU & assert 258/258 step-0 code & snapped SHA parity!
        work_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        init_audit = apply_qep_arm_init_to_model(
            model, arm, base_seed=base_seed, expected_snap_sha256=plan["start_snap_sha256"], work_device=work_dev
        )
        live_snap_gpu = init_audit["step0_snap_sha256"]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        binding = build_affine_quantizer_binding(
            params_binding=params_binding,
            start_checkpoint=plan["start_checkpoint"],
            start_snap_sha256=plan["start_snap_sha256"],
            wrapped_layers=wrapped_n,
            allowed_target_prefixes=prefixes,
            group_size=AFFINE_GROUP_SIZE,
        )
        state["manifest"] = manifest
        state["model"] = model
        state["tokenizer"] = tokenizer
        state["affine_scales"] = scales
        state["affine_zero_points"] = zps
        state["affine_quantizer_binding"] = binding
        state["step0_snap_sha256"] = live_snap_gpu
        state["start_snap_check"] = f"byte-exact match to start_snap_sha256 (arm={arm}, 0 code mismatches)"
        state["qep_init_audit"] = init_audit

        extra = {
            "stage": "qep_21q_stage1",
            "mode": "halo_trainer",
            "qep_arm": arm,
            "qep_dither_seed": base_seed if arm == "dither" else None,
            "mask_assistant_header": bool(plan.get("mask_assistant_header", True)),
            common.START_SNAP_KEY: plan["start_snap_sha256"],
        }
        state["sidecar"] = str(common.write_quantizer_sidecar(output_dir, binding, extra))
        print(
            f"[qep:{arm}] step-0 init verified: 258/258 layers, 0 mismatches, sha={live_snap_gpu[:16]}",
            flush=True,
        )
        return result

    return load


def _step1_grad_observer(state: dict[str, Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Capture bit-exact step-1 gradient digest right before step-1 optimizer update, plus non-finite tracking."""

    def wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
        def run(trainer: Any, *args: Any, **kwargs: Any) -> Any:
            import transformers  # noqa: PLC0415

            state["non_finite_events"] = 0

            class Step1ParityCallback(transformers.TrainerCallback):
                def on_pre_optimizer_step(self, args, trainer_state, control, model=None, **kw):
                    if trainer_state.global_step == 0 and model is not None and "step1_grad_parity" not in state:
                        state["step1_grad_parity"] = compute_wrapped_grad_digest(model)
                        print(
                            f"[qep] step-1 pre-opt grad parity captured: "
                            f"sha={state['step1_grad_parity']['grad_sha256'][:16]} "
                            f"l2={state['step1_grad_parity']['grad_l2_norm']:.6f} "
                            f"finite={state['step1_grad_parity']['finite']}/{state['step1_grad_parity']['wrapped']}",
                            flush=True,
                        )

                def on_log(self, args, trainer_state, control, logs=None, **kw):
                    for k in ("loss", "distillation_loss", "sft_loss", "grad_norm", "eval_loss", "eval_distillation_loss"):
                        val = (logs or {}).get(k)
                        if isinstance(val, (int, float)) and not math.isfinite(val):
                            state["non_finite_events"] = int(state.get("non_finite_events", 0)) + 1

            trainer.add_callback(Step1ParityCallback())
            return original(trainer, *args, **kwargs)

        return run

    return wrapper


def summarize_param_groups(optimizer: Any) -> list[dict[str, Any]]:
    """The live ``lr`` and ``weight_decay`` of every optimizer parameter group, with its size."""
    return [
        {
            "index": index,
            "lr": float(group["lr"]),
            "weight_decay": float(group["weight_decay"]),
            "tensors": len(group["params"]),
            "parameters": int(sum(p.numel() for p in group["params"])),
        }
        for index, group in enumerate(optimizer.param_groups)
    ]


def require_zero_weight_decay(step: int, groups: Sequence[Mapping[str, Any]]) -> None:
    """Raise when a non-empty parameter group decays: its ``1 - lr * weight_decay`` shrink would differ by arm."""
    decaying = [dict(g) for g in groups if g["parameters"] > 0 and g["weight_decay"] != 0.0]
    if decaying:
        raise RuntimeError(
            f"step {step}: live optimizer weight_decay must be exactly 0.0 in every non-empty group, got {decaying}; "
            "set weight_decay: 0.0 in the recipe"
        )


def _optimizer_group_observer(state: dict[str, Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Record the parameter groups each optimizer step is about to apply, and refuse a decaying one."""

    def wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
        def run(trainer: Any, *args: Any, **kwargs: Any) -> Any:
            import transformers  # noqa: PLC0415

            state["optimizer_groups"] = []

            class OptimizerGroupCallback(transformers.TrainerCallback):
                def on_pre_optimizer_step(self, args, trainer_state, control, **kw):
                    step = int(trainer_state.global_step) + 1
                    groups = summarize_param_groups(trainer.optimizer)
                    state["optimizer_groups"].append({"step": step, "groups": groups})
                    require_zero_weight_decay(step, groups)

            trainer.add_callback(OptimizerGroupCallback())
            return original(trainer, *args, **kwargs)

        return run

    return wrapper


def _stop_without_checkpoint(
    state: dict[str, Any], stop_at_step: int
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """End training after ``stop_at_step`` on the full run's schedule, writing no checkpoint."""

    def wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
        def run(trainer: Any, *args: Any, **kwargs: Any) -> Any:
            import transformers  # noqa: PLC0415

            class StopCallback(transformers.TrainerCallback):
                def on_step_end(self, args, trainer_state, control, **kw):
                    if trainer_state.global_step >= stop_at_step:
                        control.should_training_stop = True
                        state["stopped_at_step"] = int(trainer_state.global_step)
                    return control

            trainer.add_callback(StopCallback())
            return original(trainer, *args, **kwargs)

        return run

    return wrapper


def checkpoint_weight_reader(ckpt_dir: Path) -> Callable[[str], Tensor]:
    """Read ``<path>.weight`` master tensors from a saved checkpoint directory."""
    handles = _open_safetensors_dir(ckpt_dir)
    return lambda key: handles[key].get_tensor(key)


def live_weight_reader(model: nn.Module) -> Callable[[str], Tensor]:
    """Read ``<path>.weight`` master tensors from a model still in memory."""
    return lambda key: model.get_submodule(key.removesuffix(".weight")).weight.detach()


def verify_live_buffers_unchanged(
    model: nn.Module, scales_by_path: Mapping[str, Tensor], zps_by_path: Mapping[str, Tensor]
) -> dict[str, Any]:
    """Raise unless every wrapped layer of a live model still holds the calibrated scales and zero points."""
    wrapped = {name: mod for name, mod in model.named_modules() if isinstance(mod, AffineSTEQuantizedLinear)}
    if sorted(wrapped) != sorted(scales_by_path):
        raise ValueError(f"live wrapped layers ({len(wrapped)}) do not match affine_params ({len(scales_by_path)})")
    drifted = [
        name
        for name, layer in wrapped.items()
        if not torch.equal(layer.affine_scales.detach().cpu(), scales_by_path[name].cpu())
        or not torch.equal(layer.affine_zero_points.detach().cpu(), zps_by_path[name].cpu())
    ]
    if drifted:
        raise ValueError(f"affine buffer drift detected in live model: {drifted[:3]}")
    return {"layers_verified": len(wrapped), "scales_identical": True, "zero_points_identical": True}


def compute_endpoint_mobility(
    *,
    arm: str,
    end_weight: Callable[[str], Tensor],
    end_label: str,
    b1_start_dir: Path,
    scales_by_path: Mapping[str, Tensor],
    zps_by_path: Mapping[str, Tensor],
    base_seed: int = BASE_DITHER_SEED,
    group_size: int = AFFINE_GROUP_SIZE,
    device: str = "cpu",
) -> dict[str, Any]:
    """Measure endpoint code flips vs ``codes_0`` AND master displacement ``w_end - w_init_arm`` across 258 layers."""
    kind = resolve_arm_init_kind(arm)
    start_h = _open_safetensors_dir(b1_start_dir)
    sorted_paths = sorted(scales_by_path)

    total_el = 0
    moved_el = 0
    flips_all = 0
    flips_step1 = 0
    flips_step_gt1 = 0
    flips_int = 0
    flips_out = 0
    flips_out_unc_a = 0
    flips_deep_a = 0
    n_int = 0
    n_out = 0
    n_out_unc_a = 0
    n_deep_a = 0
    layers_flipped = 0
    inv_moves = 0
    sum_sq_dw = 0.0
    sum_sq_dw_inv = 0.0
    sum_abs_dw_over_s = 0.0
    max_abs_dw_over_s = 0.0
    dw_hist = np.zeros(len(_DW_OVER_S_HIST_EDGES) - 1, dtype=np.int64)
    snap_digests: dict[str, bytes] = {}

    for layer_idx, path in enumerate(sorted_paths):
        key = f"{path}.weight"
        w_0 = start_h[key].get_tensor(key).to(device)
        w_end = end_weight(key).to(device)
        sc = scales_by_path[path].to(device)
        zp = zps_by_path[path].to(device)

        codes_0 = affine_quantize_to_codes(w_0, sc, zp, group_size)
        w_hat = affine_dequantize(codes_0, sc, zp, group_size)
        if kind == "orig":
            w_init = w_0
        elif kind == "centered":
            w_init = build_centered_weight(codes_0, sc, zp, group_size)
        else:
            w_init, _ = code_preserving_uniform_dither(
                w_hat, codes_0, sc, zp, seed=base_seed + layer_idx, group_size=group_size, work_device=device
            )

        snap_end = snap_affine_weight(w_end, sc, zp, group_size)
        verify_affine_on_grid(snap_end)
        snap_digests[key] = bf16_bytes_sha256(snap_end.snapped_weight)

        s_exp = sc.to(torch.float32).repeat_interleave(group_size, dim=1)
        z_exp = zp.to(torch.float32).repeat_interleave(group_size, dim=1)
        raw_a = w_0.to(torch.float32) / s_exp + z_exp
        outermost = (codes_0 == AFFINE_Q_MIN) | (codes_0 == AFFINE_Q_MAX)
        interior = ~outermost
        deeply_a = (raw_a < -0.5) | (raw_a > 7.5)
        out_unc_a = outermost & (~deeply_a)

        dw = w_end.to(torch.float32) - w_init.to(torch.float32)
        moved = dw != 0.0
        sq_dw = dw * dw
        abs_dw_over_s = dw.abs() / s_exp
        abs_dc = (snap_end.codes.to(torch.int16) - codes_0.to(torch.int16)).abs()
        fl = abs_dc > 0
        inv = moved & (~fl)

        fl_n = int(fl.sum().item())
        total_el += int(codes_0.numel())
        moved_el += int(moved.sum().item())
        flips_all += fl_n
        layers_flipped += int(fl_n > 0)
        flips_step1 += int((abs_dc == 1).sum().item())
        flips_step_gt1 += int((abs_dc >= 2).sum().item())
        flips_int += int((fl & interior).sum().item())
        flips_out += int((fl & outermost).sum().item())
        flips_out_unc_a += int((fl & out_unc_a).sum().item())
        flips_deep_a += int((fl & deeply_a).sum().item())
        n_int += int(interior.sum().item())
        n_out += int(outermost.sum().item())
        n_out_unc_a += int(out_unc_a.sum().item())
        n_deep_a += int(deeply_a.sum().item())
        inv_moves += int(inv.sum().item())
        sum_sq_dw += float(sq_dw.sum(dtype=torch.float64).item())
        sum_sq_dw_inv += float(torch.where(inv, sq_dw, torch.zeros_like(sq_dw)).sum(dtype=torch.float64).item())
        sum_abs_dw_over_s += float(abs_dw_over_s.sum(dtype=torch.float64).item())
        max_abs_dw_over_s = max(max_abs_dw_over_s, float(abs_dw_over_s.max().item()))

        dw_hist += _fast_dw_over_s_hist(abs_dw_over_s)

    return {
        "arm": arm,
        "checkpoint": end_label,
        "snapped_decoder_linear_sha256": named_digest_sha256(snap_digests),
        "layers": len(sorted_paths),
        "layers_with_code_flips": layers_flipped,
        "n_total": total_el,
        "n_moved_from_arm_init": moved_el,
        "moved_share": moved_el / max(1, total_el),
        "flips_all": flips_all,
        "code_flip_rate": flips_all / max(1, total_el),
        "flips_step1": flips_step1,
        "flips_step_gt1": flips_step_gt1,
        "multi_bin_share_of_flips": flips_step_gt1 / max(1, flips_all),
        "flip_rate_interior": flips_int / max(1, n_int),
        "flip_rate_outermost": flips_out / max(1, n_out),
        "flip_rate_outermost_unclipped_in_A": flips_out_unc_a / max(1, n_out_unc_a),
        "flip_rate_deeply_clipped_in_A": flips_deep_a / max(1, n_deep_a) if n_deep_a else 0.0,
        "invisible_moves": inv_moves,
        "invisible_share_of_moved": inv_moves / max(1, moved_el),
        "invisible_sq_dw_share": sum_sq_dw_inv / max(1e-30, sum_sq_dw),
        "mean_abs_dw_over_s0": sum_abs_dw_over_s / max(1, total_el),
        "max_abs_dw_over_s0": max_abs_dw_over_s,
        "quantiles_abs_dw_over_s0": _histogram_quantiles(
            dw_hist, _DW_OVER_S_HIST_EDGES, probs=(0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
        ),
    }


_TRAIN_LOG_KEYS: tuple[str, ...] = (
    "loss",
    "distillation_loss",
    "sft_loss",
    "grad_norm",
    "learning_rate",
    "num_unmasked_output_tokens_seen",
)


def _extract_training_trajectories(smoke_rec: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the held-out eval trajectory, the per-step training curve, and the step-1 and step-100 log entries."""
    eval_points: dict[str, dict[str, Any]] = {}
    train_curve: list[dict[str, Any]] = []
    step1_log: Optional[dict[str, Any]] = None
    step100_log: Optional[dict[str, Any]] = None
    grad_norms: list[float] = []
    for entry in smoke_rec.get("logs", []):
        step = int(entry.get("step", -1))
        if "eval_distillation_loss" in entry or "eval_loss" in entry:
            eval_points[str(step)] = {
                "step": step,
                "eval_loss": entry.get("eval_loss"),
                "eval_distillation_loss": entry.get("eval_distillation_loss"),
                "eval_sft_loss": entry.get("eval_sft_loss"),
            }
        if "loss" in entry:
            row = {"step": step, **{key: entry.get(key) for key in _TRAIN_LOG_KEYS}}
            train_curve.append(row)
            if step == 1 and step1_log is None:
                step1_log = row
            if step == 100:
                step100_log = row
            gn = entry.get("grad_norm")
            if isinstance(gn, (int, float)) and math.isfinite(gn):
                grad_norms.append(float(gn))
    return {
        "eval_points": eval_points,
        "step1_log": step1_log,
        "step100_log": step100_log,
        "train_curve": train_curve,
        "grad_norm_summary": {
            "count": len(grad_norms),
            "min": min(grad_norms) if grad_norms else None,
            "mean": sum(grad_norms) / len(grad_norms) if grad_norms else None,
            "max": max(grad_norms) if grad_norms else None,
        },
    }


def _train_arm(
    arm: str,
    *,
    allow_arm_d: bool,
    out_json: Path,
    base_recipe_path: Path,
    output_dir: Optional[str],
    extra_sets: Sequence[str],
    base_seed: int,
    clean_output_dir: bool,
    stop_at_step: Optional[int],
) -> dict[str, Any]:
    """Run the patched Halo distillation script for one arm and return its config, live state and trainer record."""
    halo, _, plan = build_stage1_arm_config(
        arm, base_recipe_path=base_recipe_path, output_dir=output_dir, extra_sets=extra_sets, allow_arm_d=allow_arm_d
    )
    run_out_dir = Path(plan["output_dir"])
    if clean_output_dir and run_out_dir.exists():
        shutil.rmtree(run_out_dir)

    state: dict[str, Any] = {}
    common.enable_per_tower_attention(state)
    # Runtime YAML lives strictly in /tmp via common.write_halo_config (never under configs/edgethink/recipes/)
    config_path = common.write_halo_config(halo)
    script = common.halo_script(qad21b2.TEACHER_DISTILL_SCRIPT)
    module = common.load_script_module(script, f"edgethink_halo_teacher_distill_21q_{arm}")

    smoke_metrics_path = out_json.parent / f"qep_arm_{arm}_trainer_metrics.json"
    patches: dict[str, Callable[[Any], Any]] = {
        "load_policy_model": lambda original: qep_policy_loader(
            original, plan, state, run_out_dir, arm, base_seed=base_seed
        ),
        "_text_distill_collator": lambda original: qad21b2.header_masking_distill_collator(original, state),
    }

    staged = common.staged_runner(state, abort_eval_loss_jump=0.25)

    def wrap_runner(original: Callable[..., Any]) -> Callable[..., Any]:
        fn = staged(original)
        if stop_at_step is not None:
            fn = _stop_without_checkpoint(state, stop_at_step)(fn)
        fn = _step1_grad_observer(state)(fn)
        fn = _optimizer_group_observer(state)(fn)
        fn = qad21b2.affine_smoke_recorder(smoke_metrics_path, state)(fn)
        return fn

    patches["run_trainer"] = wrap_runner
    common.run_patched_script(module, [str(config_path)], patches, script_name=qad21b2.TEACHER_DISTILL_SCRIPT)
    return {
        "halo": halo,
        "plan": plan,
        "state": state,
        "run_out_dir": run_out_dir,
        "smoke_rec": json.loads(smoke_metrics_path.read_text(encoding="utf-8")),
    }


def _finish_from_checkpoint(arm: str, run: Mapping[str, Any], base_seed: int) -> dict[str, Any]:
    """Audit a completed run from its saved final checkpoint, keeping that checkpoint alone on the Volume."""
    state, plan, run_out_dir = run["state"], run["plan"], run["run_out_dir"]
    final_ckpt = run_out_dir / f"checkpoint-{run['halo']['max_steps']}"
    if not final_ckpt.is_dir():
        raise FileNotFoundError(f"expected final checkpoint missing: {final_ckpt}")
    deleted_intermediates: list[str] = []
    for child in sorted(run_out_dir.glob("checkpoint-*")):
        if child.is_dir() and child.name != final_ckpt.name:
            shutil.rmtree(child)
            deleted_intermediates.append(child.name)

    scales, zps = state["affine_scales"], state["affine_zero_points"]
    state.pop("model", None)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "final_checkpoint": str(final_ckpt),
        "deleted_intermediate_checkpoints": deleted_intermediates,
        "buffer_invariance": verify_checkpoint_buffers_unchanged(final_ckpt, scales, zps),
        "mobility": compute_endpoint_mobility(
            arm=arm,
            end_weight=checkpoint_weight_reader(final_ckpt),
            end_label=str(final_ckpt),
            b1_start_dir=Path(plan["start_checkpoint"]),
            scales_by_path=scales,
            zps_by_path=zps,
            base_seed=base_seed,
            device="cuda:0" if torch.cuda.is_available() else "cpu",
        ),
    }


def _finish_live(arm: str, run: Mapping[str, Any], base_seed: int) -> dict[str, Any]:
    """Audit a run that wrote no final checkpoint (a preflight or an aborted run) from the model still in memory."""
    state, plan = run["state"], run["plan"]
    model, scales, zps = state["model"], state["affine_scales"], state["affine_zero_points"]
    step = int(run["smoke_rec"].get("global_step", -1))
    return {
        "final_checkpoint": None,
        "deleted_intermediate_checkpoints": [],
        "buffer_invariance": verify_live_buffers_unchanged(model, scales, zps),
        "mobility": compute_endpoint_mobility(
            arm=arm,
            end_weight=live_weight_reader(model),
            end_label=f"live model after step {step}",
            b1_start_dir=Path(plan["start_checkpoint"]),
            scales_by_path=scales,
            zps_by_path=zps,
            base_seed=base_seed,
            device="cuda:0" if torch.cuda.is_available() else "cpu",
        ),
    }


def _arm_report(
    arm: str, stage: str, run: Mapping[str, Any], finish: Mapping[str, Any], started: float
) -> dict[str, Any]:
    """Assemble one arm's report; ``passed`` covers the invariants every run owes, not its length."""
    state, plan, smoke_rec = run["state"], run["plan"], run["smoke_rec"]
    step = int(smoke_rec.get("global_step", -1))
    peak_reserved = max((int(s["peak_reserved"]) for s in smoke_rec.get("steps", []) if s.get("peak_reserved")), default=0)
    groups = state.get("optimizer_groups", [])
    weight_decay_all_zero = bool(groups) and all(
        g["weight_decay"] == 0.0 for entry in groups for g in entry["groups"] if g["parameters"] > 0
    )
    return {
        "stage": stage,
        "arm": arm,
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "output_dir": str(run["run_out_dir"]),
        "final_checkpoint": finish["final_checkpoint"],
        "deleted_intermediate_checkpoints": finish["deleted_intermediate_checkpoints"],
        "trainer_class": smoke_rec.get("trainer_class"),
        "optimizer_class": smoke_rec.get("optimizer_class"),
        "student": smoke_rec.get("student"),
        "teacher": smoke_rec.get("teacher"),
        "header_masking_stats": smoke_rec.get("header_masking_stats"),
        "global_step": step,
        "max_steps": smoke_rec.get("max_steps"),
        "aborted": state.get("aborted"),
        "learning_rate": plan["qep_learning_rate"],
        "recipe_weight_decay": plan["qep_recipe_weight_decay"],
        "optimizer_groups_first_step": groups[0] if groups else None,
        "optimizer_groups_last_step": groups[-1] if groups else None,
        "applied_lr_by_step": [
            {"step": entry["step"], "lr": sorted({g["lr"] for g in entry["groups"]})} for entry in groups
        ],
        "optimizer_weight_decay_all_zero": weight_decay_all_zero,
        "non_finite_events": int(state.get("non_finite_events", 0)),
        "peak_reserved_bytes": peak_reserved,
        "peak_reserved_gb": round(peak_reserved / 1e9, 2),
        "qep_init_audit": state["qep_init_audit"],
        "step1_grad_parity": state.get("step1_grad_parity"),
        "affine_quantizer_binding": state["affine_quantizer_binding"],
        "endpoint_step": step,
        f"buffer_invariance_step{step}": finish["buffer_invariance"],
        f"mobility_step{step}": finish["mobility"],
        **_extract_training_trajectories(smoke_rec),
        "train_wall_seconds": smoke_rec.get("run_seconds"),
        "total_seconds": round(time.monotonic() - started, 1),
        "passed": bool(
            int(state.get("non_finite_events", 0)) == 0
            and weight_decay_all_zero
            and finish["buffer_invariance"]["scales_identical"]
            and finish["buffer_invariance"]["zero_points_identical"]
            and state["qep_init_audit"]["total_code_mismatches"] == 0
            and state["qep_init_audit"]["step0_snap_sha256"] == plan["start_snap_sha256"]
        ),
    }


def run_stage1_arm(
    arm: str,
    *,
    out_json: Path,
    base_recipe_path: Path = REPO_ROOT / BASE_RECIPE_REL,
    output_dir: Optional[str] = None,
    extra_sets: Sequence[str] = (),
    base_seed: int = BASE_DITHER_SEED,
    clean_output_dir: bool = False,
    allow_arm_d: bool = False,
) -> dict[str, Any]:
    """Run one matched 100-step native Halo QAD arm on Modal 1xH200.

    A run the loss guard aborts still writes its report, audited from the live model, with ``passed`` false.
    """
    started = time.monotonic()
    run = _train_arm(
        arm,
        allow_arm_d=allow_arm_d,
        out_json=out_json,
        base_recipe_path=base_recipe_path,
        output_dir=output_dir,
        extra_sets=extra_sets,
        base_seed=base_seed,
        clean_output_dir=clean_output_dir,
        stop_at_step=None,
    )
    aborted = run["state"].get("aborted")
    finish = _finish_live(arm, run, base_seed) if aborted else _finish_from_checkpoint(arm, run, base_seed)
    report = _arm_report(arm, "stage1_qep_arm_21q", run, finish, started)
    report["passed"] = bool(report["passed"] and not aborted and report["global_step"] == int(run["halo"]["max_steps"]))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    mobility = finish["mobility"]
    print(
        f"[qep:{arm}] DONE passed={report['passed']} aborted={aborted} "
        f"eval_distill(0->100)={report['eval_points'].get('0', {}).get('eval_distillation_loss')}->"
        f"{report['eval_points'].get('100', {}).get('eval_distillation_loss')} "
        f"flips={mobility['code_flip_rate']:.4%} peak={report['peak_reserved_gb']}GB in {report['total_seconds']}s",
        flush=True,
    )
    return report


def evaluate_arm_d_preflight(report: Mapping[str, Any], stop_at_step: int = ARM_D_PREFLIGHT_STEPS) -> dict[str, Any]:
    """Apply the Arm D stability gate to a preflight report: every check must hold for the 100-step run to launch."""
    curve = list(report["train_curve"])
    losses = [row["loss"] for row in curve]
    grad_norms = [row["grad_norm"] for row in curve]
    finite = all(isinstance(v, (int, float)) and math.isfinite(v) for v in losses + grad_norms)
    mobility = report.get(f"mobility_step{stop_at_step}")
    observed = {
        "steps_logged": len(curve),
        "global_step": report["global_step"],
        "losses": losses,
        "grad_norms": grad_norms,
        "final_loss": losses[-1] if losses else None,
        "max_grad_norm": max(grad_norms) if grad_norms and finite else None,
        "non_finite_events": report["non_finite_events"],
        "code_flip_rate": mobility["code_flip_rate"] if mobility else None,
        "multi_bin_share_of_flips": mobility["multi_bin_share_of_flips"] if mobility else None,
        "optimizer_weight_decay_all_zero": report["optimizer_weight_decay_all_zero"],
        "aborted": report["aborted"],
    }
    checks = {
        "ran_exactly_the_preflight_steps": report["global_step"] == stop_at_step and len(curve) == stop_at_step,
        "not_aborted": report["aborted"] is None,
        "zero_non_finite": report["non_finite_events"] == 0 and finite,
        "grad_norm_bounded": finite and bool(grad_norms) and max(grad_norms) <= PREFLIGHT_MAX_GRAD_NORM,
        "loss_not_exploding": finite and bool(losses) and losses[-1] < PREFLIGHT_MAX_LOSS,
        "flip_rate_not_catastrophic": mobility is not None and mobility["code_flip_rate"] < PREFLIGHT_MAX_FLIP_RATE,
        "multi_bin_share_not_catastrophic": (
            mobility is not None and mobility["multi_bin_share_of_flips"] < PREFLIGHT_MAX_MULTI_BIN_SHARE
        ),
        "weight_decay_zero_in_live_optimizer": report["optimizer_weight_decay_all_zero"] is True,
        "step0_and_buffer_invariants": report["passed"] is True,
    }
    return {
        "thresholds": {
            "steps": stop_at_step,
            "max_final_loss": PREFLIGHT_MAX_LOSS,
            "max_grad_norm": PREFLIGHT_MAX_GRAD_NORM,
            "max_code_flip_rate": PREFLIGHT_MAX_FLIP_RATE,
            "max_multi_bin_share_of_flips": PREFLIGHT_MAX_MULTI_BIN_SHARE,
        },
        "observed": observed,
        "checks": checks,
        "passed": all(checks.values()),
    }


def run_arm_d_preflight(
    *,
    out_json: Path,
    base_recipe_path: Path = REPO_ROOT / BASE_RECIPE_REL,
    output_dir: str = ARM_D_PREFLIGHT_DIR,
    extra_sets: Sequence[str] = (),
    base_seed: int = BASE_DITHER_SEED,
    stop_at_step: int = ARM_D_PREFLIGHT_STEPS,
) -> dict[str, Any]:
    """Run Arm D's first steps on the unchanged 100-step schedule, gate their stability, and leave no checkpoint."""
    started = time.monotonic()
    run = _train_arm(
        ARM_D,
        allow_arm_d=True,
        out_json=out_json,
        base_recipe_path=base_recipe_path,
        output_dir=output_dir,
        extra_sets=extra_sets,
        base_seed=base_seed,
        clean_output_dir=True,
        stop_at_step=stop_at_step,
    )
    finish = _finish_live(ARM_D, run, base_seed)
    report = _arm_report(ARM_D, "arm_d_preflight_21q", run, finish, started)
    report["preflight_gate"] = evaluate_arm_d_preflight(report, stop_at_step)
    report["passed"] = report["preflight_gate"]["passed"]
    shutil.rmtree(run["run_out_dir"], ignore_errors=True)
    report["preflight_dir_deleted"] = not run["run_out_dir"].exists()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(
        f"[qep:{ARM_D}] PREFLIGHT passed={report['passed']} checks={report['preflight_gate']['checks']} "
        f"in {report['total_seconds']}s",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# Stage 1: Shared Full-Vocab KL Probe + 10k Paired Row-Level Bootstrap CIs & R
# ---------------------------------------------------------------------------


def paired_row_bootstrap_ci(
    token_counts: Sequence[int],
    sums_a: Sequence[float],
    sums_b: Sequence[float],
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """10,000-draw paired row-level bootstrap 95% CI on token-pooled difference ``metric(A) - metric(B)``.

    ``p_diff_gt_0`` is the directional bootstrap probability ``P(diff > 0)``, not a p-value. ``p_two_sided`` is
    ``2 * min(P(diff >= 0), P(diff <= 0))``; a value of 0 means below ``p_two_sided_resolution`` (``2 / draws``).
    """
    n = len(token_counts)
    if n == 0 or len(sums_a) != n or len(sums_b) != n:
        raise ValueError("token_counts, sums_a, and sums_b must be non-empty and equal length")
    tok = np.asarray(token_counts, dtype=np.float64)
    sa = np.asarray(sums_a, dtype=np.float64)
    sb = np.asarray(sums_b, dtype=np.float64)
    tot_tok = float(tok.sum())
    if tot_tok <= 0.0:
        raise ValueError("total token count must be positive")

    point_a = float(sa.sum() / tot_tok)
    point_b = float(sb.sum() / tot_tok)
    point_diff = point_a - point_b

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_draws), n))
    boot_tok = tok[idx].sum(axis=1)
    boot_diff = (sa[idx].sum(axis=1) - sb[idx].sum(axis=1)) / boot_tok
    ci_lo, ci_hi = float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))
    return {
        "n_rows": n,
        "n_tokens": int(round(tot_tok)),
        "point_a": point_a,
        "point_b": point_b,
        "diff_a_minus_b": point_diff,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "ci_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "p_diff_gt_0": float((boot_diff > 0.0).mean()),
        "p_two_sided": min(1.0, 2.0 * min(float((boot_diff >= 0.0).mean()), float((boot_diff <= 0.0).mean()))),
        "p_two_sided_resolution": 2.0 / int(n_draws),
        "draws": int(n_draws),
        "seed": int(seed),
    }


def restoration_ratio_bootstrap(
    token_counts: Sequence[int],
    sums_orig: Sequence[float],
    sums_centered: Sequence[float],
    sums_dither: Sequence[float],
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute Restoration Ratio ``R = (L_centered - L_dither) / (L_centered - L_original)`` with paired CI."""
    tok = np.asarray(token_counts, dtype=np.float64)
    so = np.asarray(sums_orig, dtype=np.float64)
    sc = np.asarray(sums_centered, dtype=np.float64)
    sd = np.asarray(sums_dither, dtype=np.float64)
    tot_tok = float(tok.sum())
    l_orig = float(so.sum() / tot_tok)
    l_cent = float(sc.sum() / tot_tok)
    l_dith = float(sd.sum() / tot_tok)
    denom = l_cent - l_orig
    numer = l_cent - l_dith

    denom_ci = paired_row_bootstrap_ci(token_counts, sums_centered, sums_orig, n_draws=n_draws, seed=seed)
    numer_ci = paired_row_bootstrap_ci(token_counts, sums_centered, sums_dither, n_draws=n_draws, seed=seed)
    well_defined = bool(denom_ci["ci_excludes_zero"] and denom > 0.0)
    point_r = (numer / denom) if abs(denom) > 1e-12 else None

    r_ci_lo: Optional[float] = None
    r_ci_hi: Optional[float] = None
    if well_defined:
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, len(token_counts), size=(int(n_draws), len(token_counts)))
        bt = tok[idx].sum(axis=1)
        b_den = (sc[idx].sum(axis=1) - so[idx].sum(axis=1)) / bt
        b_num = (sc[idx].sum(axis=1) - sd[idx].sum(axis=1)) / bt
        valid = np.abs(b_den) > 1e-12
        if bool(valid.all()):
            b_r = b_num / b_den
            r_ci_lo, r_ci_hi = float(np.percentile(b_r, 2.5)), float(np.percentile(b_r, 97.5))

    return {
        "L_original": l_orig,
        "L_centered": l_cent,
        "L_dither": l_dith,
        "denom_centered_minus_original": denom,
        "denom_ci95": [denom_ci["ci95_lo"], denom_ci["ci95_hi"]],
        "denom_ci_excludes_zero": denom_ci["ci_excludes_zero"],
        "numer_centered_minus_dither": numer,
        "numer_ci95": [numer_ci["ci95_lo"], numer_ci["ci95_hi"]],
        "well_defined": well_defined,
        "R_point": point_r,
        "R_ci95": [r_ci_lo, r_ci_hi] if r_ci_lo is not None else None,
    }


def compute_scalar_restoration_ratio(l_orig: float, l_cent: float, l_dith: float) -> dict[str, Any]:
    """Compute scalar Restoration Ratio ``R = (L_centered - L_dither) / (L_centered - L_original)``."""
    denom = float(l_cent) - float(l_orig)
    numer = float(l_cent) - float(l_dith)
    return {
        "L_original": float(l_orig),
        "L_centered": float(l_cent),
        "L_dither": float(l_dith),
        "denom_centered_minus_original": denom,
        "numer_centered_minus_dither": numer,
        "R": (numer / denom) if abs(denom) > 1e-12 else None,
    }


def _row_level_from_fields(fields: Mapping[str, Tensor], n_rows: int) -> dict[str, list[Any]]:
    rows = fields["row"].to(torch.int64)
    kl = fields["kl_teacher_student"].to(torch.float64)
    top1 = (fields["argmax_student"] == fields["argmax_teacher"]).to(torch.float64)
    counts = torch.bincount(rows, minlength=n_rows).to(torch.int64)
    kl_sums = torch.zeros(n_rows, dtype=torch.float64).index_add_(0, rows, kl)
    top1_sums = torch.zeros(n_rows, dtype=torch.float64).index_add_(0, rows, top1)
    return {
        "token_counts": [int(c) for c in counts.tolist()],
        "kl_sums": [float(v) for v in kl_sums.tolist()],
        "top1_sums": [float(v) for v in top1_sums.tolist()],
    }


def _score_probe_endpoints(
    endpoints: Sequence[Mapping[str, Any]],
    *,
    probe_rows_path: Path,
    stock_dir: Path,
    b1_start_dir: Path,
    affine_params_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Score each endpoint's master and snapped decoder against one frozen-teacher trace, in one GPU job.

    An endpoint with ``center_master`` has its master replaced by the dequantized reconstruction ``w_hat`` before
    scoring, so its master and snapped passes run the same weights twice.
    """
    import teacher_kl_probe as kl_probe  # noqa: PLC0415
    import three_way_scorer as scorer  # noqa: PLC0415
    import w3_rep_screen as rep  # noqa: PLC0415

    started = time.monotonic()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    targets = list(json.loads(Path(manifest_path).read_text(encoding="utf-8"))["wrap"]["wrapped_paths"])
    src0 = rep.TensorSource(b1_start_dir)
    expected_shapes = {
        path: (src0.shape(f"{path}.weight")[0], src0.shape(f"{path}.weight")[1] // AFFINE_GROUP_SIZE)
        for path in targets
    }
    scales, zps, params_binding = verify_affine_params(
        affine_params_path, EXPECTED_AFFINE_PARAMS_SHA256, expected_shapes, group_size=AFFINE_GROUP_SIZE
    )

    rows = scorer.read_rows(probe_rows_path)
    positions = [scorer.validate_row(row) for row in rows]
    tokens = [torch.tensor(row["input_ids"], dtype=torch.int64)[spans] for row, spans in zip(rows, positions)]
    groups = [str(row.get("group", "all")) for row in rows]
    n_rows = len(rows)

    teacher_model = rep.load_model(stock_dir, device)
    teacher_trace = rep.trace_loaded(teacher_model, "teacher", rows, positions, device)
    stand_in = scorer.ModelTrace("master", teacher_trace.hidden, teacher_trace.head, teacher_trace.softcap)
    del teacher_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def score_vs_teacher(trace: scorer.ModelTrace) -> tuple[dict[str, Any], dict[str, list[Any]]]:
        as_student = scorer.ModelTrace("student", trace.hidden, trace.head, trace.softcap)
        fields = scorer.score_traces([teacher_trace, stand_in, as_student], tokens)
        return kl_probe.summarize_student(fields, groups), _row_level_from_fields(fields, n_rows)

    def score_checkpoint_pair(label: str, ckpt_dir: Path, check_buffers: bool, center_master: bool) -> dict[str, Any]:
        buf_check = verify_checkpoint_buffers_unchanged(ckpt_dir, scales, zps) if check_buffers else None
        model = rep.load_model(ckpt_dir, device)
        if center_master:
            with torch.no_grad():
                for path in targets:
                    mod = model.get_submodule(path)
                    sc, zp = scales[path].to(device), zps[path].to(device)
                    codes = affine_quantize_to_codes(mod.weight.detach(), sc, zp, AFFINE_GROUP_SIZE)
                    mod.weight.copy_(build_centered_weight(codes, sc, zp, AFFINE_GROUP_SIZE))
        master_trace = rep.trace_loaded(model, f"{label}_master", rows, positions, device)
        kl_t_m, row_t_m = score_vs_teacher(master_trace)

        digests: dict[str, bytes] = {}
        with torch.no_grad():
            for path in sorted(targets):
                mod = model.get_submodule(path)
                snap = snap_affine_weight(
                    mod.weight.detach(), scales[path].to(device), zps[path].to(device), AFFINE_GROUP_SIZE
                )
                verify_affine_on_grid(snap)
                mod.weight.copy_(snap.snapped_weight)
                digests[f"{path}.weight"] = bf16_bytes_sha256(snap.snapped_weight)
        snap_sha = named_digest_sha256(digests)

        snapped_trace = rep.trace_loaded(model, f"{label}_snapped", rows, positions, device)
        kl_t_q, row_t_q = score_vs_teacher(snapped_trace)
        kl_m_q = rep.kl_summary(master_trace, snapped_trace, tokens, groups)
        del model, master_trace, snapped_trace
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(
            f"[probe:{label}] KL(pT||pQ)={kl_t_q['all']['mean_kl']:.5f} "
            f"KL(pT||pM)={kl_t_m['all']['mean_kl']:.5f} "
            f"KL(pM||pQ)={kl_m_q['all']['mean_kl']:.5f} "
            f"top1_T={kl_t_q['all']['same_top_token_as_the_teacher']:.4f} sha={snap_sha[:16]}",
            flush=True,
        )
        return {
            "label": label,
            "checkpoint": str(ckpt_dir),
            "master_centered_before_scoring": center_master,
            "snapped_decoder_linear_sha256": snap_sha,
            "buffer_invariance": buf_check,
            "kl_teacher_vs_snapped": kl_t_q,
            "kl_teacher_vs_master": kl_t_m,
            "kl_master_vs_snapped": kl_m_q,
            "ste_compensation_kl_t_m_minus_kl_t_q": float(kl_t_m["all"]["mean_kl"] - kl_t_q["all"]["mean_kl"]),
            "ste_compensated": bool(kl_t_q["all"]["mean_kl"] < kl_t_m["all"]["mean_kl"]),
            "row_level_t_q": row_t_q,
            "row_level_t_m": row_t_m,
        }

    scored = {
        e["name"]: score_checkpoint_pair(
            e["label"], Path(e["checkpoint"]), bool(e["check_buffers"]), bool(e.get("center_master", False))
        )
        for e in endpoints
    }
    first = next(iter(scored.values()))
    return {
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": device,
        "probe_rows_path": str(probe_rows_path),
        "rows": n_rows,
        "row_ids": [r["id"] for r in rows],
        "row_groups": groups,
        "scored_tokens": int(sum(first["row_level_t_q"]["token_counts"])),
        "affine_params_binding": params_binding,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "endpoints": scored,
        "seconds": round(time.monotonic() - started, 1),
    }


def build_probe_comparisons(
    scored: Mapping[str, Mapping[str, Any]],
    pairs: Sequence[tuple[str, str, str]],
    indices: Sequence[int],
    restoration_arms: Sequence[str] = ("dither",),
) -> dict[str, Any]:
    """Paired row-bootstrap comparisons of snapped-decoder KL and top-1 over the rows in ``indices``.

    ``restoration_arms`` each get ``R = (L_centered - L_arm) / (L_centered - L_original)``.
    """
    tok_all = scored["step0"]["row_level_t_q"]["token_counts"]
    sub_tok = [tok_all[i] for i in indices]

    def sums(name: str, field: str) -> list[float]:
        arr = scored[name]["row_level_t_q"][field]
        return [arr[i] for i in indices]

    out: dict[str, Any] = {
        "kl_teacher_vs_snapped": {
            pname: paired_row_bootstrap_ci(sub_tok, sums(a, "kl_sums"), sums(b, "kl_sums")) for pname, a, b in pairs
        },
        "top1_T": {
            pname: paired_row_bootstrap_ci(sub_tok, sums(a, "top1_sums"), sums(b, "top1_sums"))
            for pname, a, b in pairs
        },
    }
    for arm in restoration_arms:
        key = "restoration_ratio_kl" if arm == "dither" else f"restoration_ratio_kl_{arm}"
        out[key] = restoration_ratio_bootstrap(
            sub_tok, sums("orig", "kl_sums"), sums("centered", "kl_sums"), sums(arm, "kl_sums")
        )
    return out


def _comparisons_all_and_by_group(
    scored: Mapping[str, Mapping[str, Any]],
    groups: Sequence[str],
    pairs: Sequence[tuple[str, str, str]],
    restoration_arms: Sequence[str],
) -> dict[str, Any]:
    return {
        "all": build_probe_comparisons(scored, pairs, list(range(len(groups))), restoration_arms),
        "by_group": {
            dom: build_probe_comparisons(scored, pairs, [i for i, g in enumerate(groups) if g == dom], restoration_arms)
            for dom in sorted(set(groups))
        },
    }


def run_shared_kl_probe(
    *,
    arm_checkpoints: Mapping[str, Path],
    out_json: Path,
    probe_rows_path: Path = Path(PROBE_ROWS_VOLUME),
    stock_dir: Path = Path(STOCK_SNAPSHOT),
    b1_start_dir: Path = Path(B1_600_DIR),
    affine_params_path: Path = Path(AFFINE_PARAMS_FILE),
    manifest_path: Path = REPO_ROOT / MODULE_MANIFEST_REL,
) -> dict[str, Any]:
    """Score step-0 baseline + all 3 step-100 arms (master & snapped) in ONE Modal H200 job with 10k bootstrap CIs."""
    endpoints = [{"name": "step0", "label": "step0_b1_600", "checkpoint": b1_start_dir, "check_buffers": False}] + [
        {"name": arm, "label": f"step100_{arm}", "checkpoint": arm_checkpoints[arm], "check_buffers": True}
        for arm in STAGE1_ARMS
    ]
    probe = _score_probe_endpoints(
        endpoints,
        probe_rows_path=probe_rows_path,
        stock_dir=stock_dir,
        b1_start_dir=b1_start_dir,
        affine_params_path=affine_params_path,
        manifest_path=manifest_path,
    )
    scored = probe["endpoints"]
    if scored["step0"]["snapped_decoder_linear_sha256"] != EXPECTED_START_SNAP_SHA256:
        raise RuntimeError(
            f"step-0 probe snap SHA {scored['step0']['snapped_decoder_linear_sha256']} != {EXPECTED_START_SNAP_SHA256}"
        )
    report = {
        "stage": "stage1_shared_kl_probe_21q",
        **probe,
        "paired_bootstrap": _comparisons_all_and_by_group(scored, probe["row_groups"], PROBE_PAIRS_STAGE1, ("dither",)),
        "passed": True,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def run_arm_d_kl_probe(
    *,
    arm_d_checkpoint: Path,
    out_json: Path,
    probe_rows_path: Path = Path(PROBE_ROWS_VOLUME),
    stock_dir: Path = Path(STOCK_SNAPSHOT),
    b1_start_dir: Path = Path(B1_600_DIR),
    affine_params_path: Path = Path(AFFINE_PARAMS_FILE),
    manifest_path: Path = REPO_ROOT / MODULE_MANIFEST_REL,
) -> dict[str, Any]:
    """Score only the two endpoints the Stage-1 probe lacks: the centered step-0 master and Arm D's step 100.

    The comparisons against the archived arms are made by ``merge_probe_reports`` from both jobs' row-level sums.
    """
    endpoints = [
        {
            "name": STEP0_CENTERED_LABEL,
            "label": STEP0_CENTERED_LABEL,
            "checkpoint": b1_start_dir,
            "check_buffers": False,
            "center_master": True,
        },
        {"name": ARM_D, "label": f"step100_{ARM_D}", "checkpoint": arm_d_checkpoint, "check_buffers": True},
    ]
    probe = _score_probe_endpoints(
        endpoints,
        probe_rows_path=probe_rows_path,
        stock_dir=stock_dir,
        b1_start_dir=b1_start_dir,
        affine_params_path=affine_params_path,
        manifest_path=manifest_path,
    )
    centered_sha = probe["endpoints"][STEP0_CENTERED_LABEL]["snapped_decoder_linear_sha256"]
    if centered_sha != EXPECTED_START_SNAP_SHA256:
        raise RuntimeError(f"{STEP0_CENTERED_LABEL} probe snap SHA {centered_sha} != {EXPECTED_START_SNAP_SHA256}")
    report = {"stage": "arm_d_incremental_kl_probe_21q", **probe, "passed": True}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def _row_mean_kl(row_level: Mapping[str, Sequence[float]]) -> np.ndarray:
    return np.asarray(row_level["kl_sums"], dtype=np.float64) / np.asarray(row_level["token_counts"], dtype=np.float64)


def merge_probe_reports(archived: Mapping[str, Any], incremental: Mapping[str, Any]) -> dict[str, Any]:
    """Join the Stage-1 probe with the Arm D probe and bootstrap every comparison over the shared rows.

    Raises when the two jobs did not score the same rows, tokens and affine grid, or when the Stage-1 comparisons
    recomputed here differ from the archived ones.
    """
    for key in ("rows", "row_ids", "row_groups", "scored_tokens", "bootstrap_draws", "bootstrap_seed"):
        if archived[key] != incremental[key]:
            raise ValueError(f"probe reports disagree on {key!r}: the two jobs did not score the same rows")
    if archived["affine_params_binding"]["sha256"] != incremental["affine_params_binding"]["sha256"]:
        raise ValueError("probe reports were scored on different affine_params")
    missing = [name for name in ARCHIVED_PROBE_ENDPOINTS if name not in archived["endpoints"]]
    missing += [name for name in (STEP0_CENTERED_LABEL, ARM_D) if name not in incremental["endpoints"]]
    if missing:
        raise ValueError(f"probe reports lack endpoints {missing}")

    scored = {name: archived["endpoints"][name] for name in ARCHIVED_PROBE_ENDPOINTS}
    scored[STEP0_CENTERED_LABEL] = incremental["endpoints"][STEP0_CENTERED_LABEL]
    scored[ARM_D] = incremental["endpoints"][ARM_D]
    token_counts = scored["step0"]["row_level_t_q"]["token_counts"]
    for name, endpoint in scored.items():
        for kind in ("row_level_t_q", "row_level_t_m"):
            if endpoint[kind]["token_counts"] != token_counts:
                raise ValueError(f"endpoint {name!r} {kind} token counts differ from step0")

    groups = list(archived["row_groups"])
    recomputed = _comparisons_all_and_by_group(scored, groups, PROBE_PAIRS_STAGE1, ("dither",))
    for pname, _, _ in PROBE_PAIRS_STAGE1:
        old = archived["paired_bootstrap"]["all"]["kl_teacher_vs_snapped"][pname]
        new = recomputed["all"]["kl_teacher_vs_snapped"][pname]
        for field in ("diff_a_minus_b", "ci95_lo", "ci95_hi", "p_diff_gt_0"):
            if not math.isclose(old[field], new[field], rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"archived bootstrap {pname}.{field} = {old[field]} is not reproduced ({new[field]})")

    centered0 = scored[STEP0_CENTERED_LABEL]
    kl_centered0_master = float(centered0["kl_teacher_vs_master"]["all"]["mean_kl"])
    kl_step0_snapped = float(scored["step0"]["kl_teacher_vs_snapped"]["all"]["mean_kl"])
    kl_arm_b_master = float(scored["centered"]["kl_teacher_vs_master"]["all"]["mean_kl"])
    kl_arm_d_master = float(scored[ARM_D]["kl_teacher_vs_master"]["all"]["mean_kl"])
    row_gap = np.abs(_row_mean_kl(centered0["row_level_t_m"]) - _row_mean_kl(scored["step0"]["row_level_t_q"]))
    return {
        "stage": "arm_d_merged_kl_probe_21q",
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "archived_probe_utc": archived["utc"],
        "incremental_probe_utc": incremental["utc"],
        "rows": archived["rows"],
        "row_ids": archived["row_ids"],
        "row_groups": groups,
        "scored_tokens": archived["scored_tokens"],
        "bootstrap_draws": archived["bootstrap_draws"],
        "bootstrap_seed": archived["bootstrap_seed"],
        "archived_stage1_bootstrap_reproduced": True,
        "endpoint_summary": {
            name: {
                "kl_teacher_vs_snapped": endpoint["kl_teacher_vs_snapped"]["all"]["mean_kl"],
                "kl_teacher_vs_master": endpoint["kl_teacher_vs_master"]["all"]["mean_kl"],
                "kl_master_vs_snapped": endpoint["kl_master_vs_snapped"]["all"]["mean_kl"],
                "top1_T": endpoint["kl_teacher_vs_snapped"]["all"]["same_top_token_as_the_teacher"],
                "snapped_decoder_linear_sha256": endpoint["snapped_decoder_linear_sha256"],
            }
            for name, endpoint in scored.items()
        },
        "step0_centered_parity": {
            "kl_teacher_vs_master_step0_centered": kl_centered0_master,
            "kl_teacher_vs_snapped_step0_b1_600_archived": kl_step0_snapped,
            "abs_diff": abs(kl_centered0_master - kl_step0_snapped),
            "max_abs_row_mean_kl_diff": float(row_gap.max()),
            "same_weights_rerun_kl_master_vs_snapped": centered0["kl_master_vs_snapped"]["all"]["mean_kl"],
            "note": "both passes run the w_hat decoder; the gap is cross-job forward nondeterminism, teacher included",
        },
        "master_divergence_vs_step0_centered": {
            "arm_b_step100_kl_teacher_vs_master": kl_arm_b_master,
            "arm_b_ratio": kl_arm_b_master / kl_centered0_master,
            "arm_d_step100_kl_teacher_vs_master": kl_arm_d_master,
            "arm_d_ratio": kl_arm_d_master / kl_centered0_master,
        },
        "paired_bootstrap": _comparisons_all_and_by_group(
            scored, groups, PROBE_PAIRS_STAGE1 + PROBE_PAIRS_ARM_D, ("dither", ARM_D)
        ),
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Parity Verification Across Arms A, B, C & Pilot Report Assembler
# ---------------------------------------------------------------------------


def _endpoint_buffer_check(arm_report: Mapping[str, Any]) -> Mapping[str, Any]:
    return arm_report[f"buffer_invariance_step{arm_report.get('endpoint_step', 100)}"]


def verify_cross_arm_step1_parity(
    arm_reports: Mapping[str, Mapping[str, Any]], arms: Sequence[str] = STAGE1_ARMS
) -> dict[str, Any]:
    """Verify exact step-0 snap parity, step-0 eval parity, step-1 log parity, and step-1 grad parity across ``arms``.

    ``scalar_checks_passed`` leaves out the gradient digest, which CUDA SDPA nondeterminism can change between
    two GPU runs of identical weights.
    """
    arms = list(arms)
    step0_shas = {a: arm_reports[a]["qep_init_audit"]["step0_snap_sha256"] for a in arms}
    step0_mismatches = {a: arm_reports[a]["qep_init_audit"]["total_code_mismatches"] for a in arms}
    eval0_distill = {
        a: arm_reports[a]["eval_points"].get("0", {}).get("eval_distillation_loss") for a in arms
    }
    eval0_sft = {a: arm_reports[a]["eval_points"].get("0", {}).get("eval_sft_loss") for a in arms}
    step1_logs = {a: arm_reports[a]["step1_log"] for a in arms}
    step1_grads = {a: arm_reports[a].get("step1_grad_parity") or {} for a in arms}

    def all_equal(values: Mapping[str, Any]) -> bool:
        vals = list(values.values())
        return all(v is not None for v in vals) and len(set(vals)) == 1

    checks = {
        "step0_snap_sha256_all_match_expected": all(
            v == EXPECTED_START_SNAP_SHA256 for v in step0_shas.values()
        ),
        "step0_zero_code_mismatches": all(v == 0 for v in step0_mismatches.values()),
        "step0_eval_distillation_loss_exact": all_equal(eval0_distill),
        "step0_eval_sft_loss_exact": all_equal(eval0_sft),
        "step1_loss_exact": all_equal({a: (step1_logs[a] or {}).get("loss") for a in arms}),
        "step1_distillation_loss_exact": all_equal({a: (step1_logs[a] or {}).get("distillation_loss") for a in arms}),
        "step1_sft_loss_exact": all_equal({a: (step1_logs[a] or {}).get("sft_loss") for a in arms}),
        "step1_grad_norm_exact": all_equal({a: (step1_logs[a] or {}).get("grad_norm") for a in arms}),
        "step1_tokens_exact": all_equal(
            {a: (step1_logs[a] or {}).get("num_unmasked_output_tokens_seen") for a in arms}
        ),
        "step1_grad_sha256_exact": all_equal({a: step1_grads[a].get("grad_sha256") for a in arms}),
        "affine_params_sha_all_match": all(
            arm_reports[a]["affine_quantizer_binding"]["affine_params"]["sha256"] == EXPECTED_AFFINE_PARAMS_SHA256
            for a in arms
        ),
        "step100_buffers_invariant_all": all(
            _endpoint_buffer_check(arm_reports[a])["scales_identical"]
            and _endpoint_buffer_check(arm_reports[a])["zero_points_identical"]
            for a in arms
        ),
    }
    return {
        "step0_snap_shas": step0_shas,
        "eval0_distillation_loss": eval0_distill,
        "eval0_sft_loss": eval0_sft,
        "step1_logs": step1_logs,
        "step1_grad_shas": {a: step1_grads[a].get("grad_sha256") for a in arms},
        "step1_grad_l2_norms": {a: step1_grads[a].get("grad_l2_norm") for a in arms},
        "checks": checks,
        "all_passed": all(checks.values()),
        "scalar_checks_passed": all(ok for name, ok in checks.items() if name != "step1_grad_sha256_exact"),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    s0 = sub.add_parser("stage0-counterfactual", help="Run Stage 0 retrospective CPU counterfactual")
    s0.add_argument("--b1-dir", type=Path, default=Path(B1_600_DIR))
    s0.add_argument("--step250-dir", type=Path, default=Path(STEP250_21B2_DIR))
    s0.add_argument("--step125-dir", type=Path, default=Path(STEP125_21B2_DIR))
    s0.add_argument("--affine-params", type=Path, default=Path(AFFINE_PARAMS_FILE))
    s0.add_argument("--manifest", type=Path, default=REPO_ROOT / MODULE_MANIFEST_REL)
    s0.add_argument("--out-json", type=Path, required=True)
    s0.add_argument("--out-md", type=Path, default=None)

    tr = sub.add_parser("train-arm", help="Run one Stage 1 matched 100-step native Halo QAD arm")
    tr.add_argument("--arm", required=True, help="orig | centered | dither | centered_highlr (with --allow-arm-d)")
    tr.add_argument("--allow-arm-d", action="store_true", help="explicit opt-in for Arm D (centered_highlr)")
    tr.add_argument("--base-recipe", type=Path, default=REPO_ROOT / BASE_RECIPE_REL)
    tr.add_argument("--output-dir", type=str, default=None)
    tr.add_argument("--set", action="append", default=[])
    tr.add_argument("--clean-output-dir", action="store_true")
    tr.add_argument("--out", type=Path, required=True)

    pf = sub.add_parser("preflight-arm-d", help="Run Arm D's first steps on the 100-step schedule and gate stability")
    pf.add_argument("--base-recipe", type=Path, default=REPO_ROOT / BASE_RECIPE_REL)
    pf.add_argument("--output-dir", type=str, default=ARM_D_PREFLIGHT_DIR)
    pf.add_argument("--stop-at-step", type=int, default=ARM_D_PREFLIGHT_STEPS)
    pf.add_argument("--set", action="append", default=[])
    pf.add_argument("--out", type=Path, required=True)

    pr = sub.add_parser("probe-arms", help="Run shared full-vocab KL probe on all 3 step-100 endpoints")
    pr.add_argument(
        "--incremental",
        action="store_true",
        help="score only step0_centered and Arm D's step 100; merge with the archived probe via merge-probe",
    )
    pr.add_argument("--arm-d-ckpt", type=Path, default=Path(f"{QEP_RUN_ROOT}/{ARM_D}/checkpoint-100"))
    pr.add_argument("--orig-ckpt", type=Path, default=Path(f"{QEP_RUN_ROOT}/orig/checkpoint-100"))
    pr.add_argument("--centered-ckpt", type=Path, default=Path(f"{QEP_RUN_ROOT}/centered/checkpoint-100"))
    pr.add_argument("--dither-ckpt", type=Path, default=Path(f"{QEP_RUN_ROOT}/dither/checkpoint-100"))
    pr.add_argument("--probe-rows", type=Path, default=Path(PROBE_ROWS_VOLUME))
    pr.add_argument("--stock-dir", type=Path, default=Path(STOCK_SNAPSHOT))
    pr.add_argument("--b1-dir", type=Path, default=Path(B1_600_DIR))
    pr.add_argument("--affine-params", type=Path, default=Path(AFFINE_PARAMS_FILE))
    pr.add_argument("--out", type=Path, required=True)

    mg = sub.add_parser("merge-probe", help="Join the archived Stage-1 probe with the Arm D probe (CPU, local)")
    mg.add_argument("--archived", type=Path, required=True)
    mg.add_argument("--incremental", type=Path, required=True)
    mg.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "stage0-counterfactual":
        report = run_stage0_counterfactual(
            b1_dir=args.b1_dir,
            step250_dir=args.step250_dir,
            step125_dir=args.step125_dir,
            affine_params_path=args.affine_params,
            manifest_path=args.manifest,
            out_json=args.out_json,
            out_md=args.out_md,
        )
        print(json.dumps({"passed": report["passed"], "runtime_seconds": report["runtime_seconds"]}, indent=2))
        return 0 if report.get("passed") else 1

    if args.command == "train-arm":
        require_qep_arm(args.arm, allow_arm_d=args.allow_arm_d)
        report = run_stage1_arm(
            args.arm,
            out_json=args.out,
            base_recipe_path=args.base_recipe,
            output_dir=args.output_dir,
            extra_sets=args.set,
            clean_output_dir=args.clean_output_dir,
            allow_arm_d=args.allow_arm_d,
        )
        return 0 if report.get("passed") else 1

    if args.command == "preflight-arm-d":
        report = run_arm_d_preflight(
            out_json=args.out,
            base_recipe_path=args.base_recipe,
            output_dir=args.output_dir,
            extra_sets=args.set,
            stop_at_step=args.stop_at_step,
        )
        return 0 if report.get("passed") else 1

    if args.command == "merge-probe":
        report = merge_probe_reports(
            json.loads(args.archived.read_text(encoding="utf-8")),
            json.loads(args.incremental.read_text(encoding="utf-8")),
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        return 0

    if args.command == "probe-arms" and args.incremental:
        report = run_arm_d_kl_probe(
            arm_d_checkpoint=args.arm_d_ckpt,
            out_json=args.out,
            probe_rows_path=args.probe_rows,
            stock_dir=args.stock_dir,
            b1_start_dir=args.b1_dir,
            affine_params_path=args.affine_params,
        )
        return 0 if report.get("passed") else 1

    if args.command == "probe-arms":
        report = run_shared_kl_probe(
            arm_checkpoints={
                "orig": args.orig_ckpt,
                "centered": args.centered_ckpt,
                "dither": args.dither_ckpt,
            },
            out_json=args.out,
            probe_rows_path=args.probe_rows,
            stock_dir=args.stock_dir,
            b1_start_dir=args.b1_dir,
            affine_params_path=args.affine_params,
        )
        return 0 if report.get("passed") else 1

    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
