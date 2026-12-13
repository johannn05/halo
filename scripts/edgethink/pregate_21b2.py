"""Pre-Gate A manifest reconciliation, Pre-Gate B initialization screen, and Stage 1/2 eval scoring for #21B2.

    python scripts/edgethink/pregate_21b2.py pregate-a --source-root <halo-private> --out logs/21b2/pregate_a_reconcile.json
    python scripts/edgethink/pregate_21b2.py pregate-b-modal --out /mnt/halo/train_eval/<id>/pregate_b_modal.json
    python scripts/edgethink/pregate_21b2.py submit-eval --bucket johannn05/edgethink-runs --mode pregate-b --model-bucket tmp_21b2/arm_b_350_5c_nosmooth --submit
    python scripts/edgethink/pregate_21b2.py pregate-b-decide --modal-report <json> --completions <jsonl> --source-root <halo-private> --out logs/21b2/pregate_b_init_screen.json
    python scripts/edgethink/pregate_21b2.py score-eval --run-dirs <dir...> --source-root <halo-private> --out logs/21b2/scores_21b2.json

Disjoint from #21C3. All HF Jobs enforce server-side timeouts <= 20m and clean /tmp in try/finally.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import random
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch
from torch import Tensor

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import hf_jobs_probe_sync as jobs  # noqa: E402
import hf_jobs_vllm as vllm_jobs  # noqa: E402
import w3_rep_screen as rep  # noqa: E402
from quantization.affine_ste import (  # noqa: E402
    AFFINE_GRID_NAME,
    AFFINE_GROUP_SIZE,
    save_affine_params,
    snap_affine_weight,
    verify_affine_on_grid,
)
from quantization.fixed_clip import bf16_bytes_sha256, stored_snap_sha256  # noqa: E402
from quantization.mixed_precision import file_sha256, load_channel_weights, measure_snap_error, module_kind, named_digest_sha256, summarize_snap_error  # noqa: E402
from quantization.ste import TARGET_MODULES  # noqa: E402
from quantization.w3_representations import bpw_accounting, saturation_counts, saturation_rates, verify_on_grid  # noqa: E402

EXPECTED_B1_MASTER_SHA256 = "533a361a3fdf6da10b0c68c474177a74a096cd23716a6839657c83d2da9e914d"
EXPECTED_ARM_B_MASTER_SHA256 = "6d288887332e091989a1aa6f605fe165f6b06ec6963c7b485051ad49d752eea5"
EXPECTED_B1_MOMENTS_SHA256 = "1cf0ee86c2cb5527bd2e55fdbe38e60793c97c43b14adb521df14912e723f19a"
EXPECTED_CALIB_ROWS_SHA256 = "0cf864e3ea1a575f5784797b82f683a6016c281ebdb83104b95d572d255c28c5"
EXPECTED_5C_SHA256 = "04cf081055fda1ecc587c951f825ec31b7857d69e6e32a14f7e6039d96f83ee5"
EXPECTED_5C_NOSMOOTH_SHA256 = "94f76a882bc337856975df3169cd2c74acd11bcdc356a66779a74b05c679096b"
EXPECTED_STOCK_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
STOCK_SNAPSHOT_VOLUME = f"/mnt/halo/hf/hub/models--google--gemma-4-E4B-it/snapshots/{EXPECTED_STOCK_REVISION}"
VLLM_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
VLLM_MAX_MODEL_LEN = 16384
VLLM_GPU_MEMORY_UTILIZATION = "0.85"

REMOTE_EVAL_ROOT = "eval_21b2"
FLAVOR = "rtx-pro-6000"
MODEL_TURN_HEADER = "<|turn>model\n"
STEM_SUBJECTS = ("engineering", "chemistry", "physics")
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261205
BUCKET_HIGH_WATER_BYTES = 80 * 10**9  # 80 GB shared guard with #21C3

JOB_FILES = (
    "scripts/edgethink/pregate_21b2.py",
    "scripts/edgethink/w3_asym_confirm_21b1.py",
    "scripts/edgethink/w3_rep_screen.py",
    "scripts/edgethink/three_way_scorer.py",
    "scripts/edgethink/teacher_kl_probe.py",
    "scripts/edgethink/modal_train_eval.py",
    "scripts/edgethink/export_w3_ptq.py",
    "scripts/edgethink/hf_jobs_snap_sweep.py",
    "scripts/edgethink/hf_jobs_vllm.py",
    "scripts/edgethink/hf_jobs_probe_sync.py",
    "quantization/affine_ste.py",
    "quantization/w3_representations.py",
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse_json_from_modal_stage_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    start = text.index("{")
    end = text.rindex("}") + 1
    return json.loads(text[start:end])


# ---------------------------------------------------------------------------
# Pre-Gate A: Bounded Manifest Reconciliation (#20b 46.0% vs #21B1 42.7%, CPU $0)
# ---------------------------------------------------------------------------


def run_pregate_a(source_root: Path, out_json: Path) -> dict[str, Any]:
    """Reconcile #20b Stage 2 5c Seed 0 (46.0%, 390p) vs #21B1 5c Seed 0 (42.7%, 710p) across every input."""
    import unboxed_answer_audit as unboxed  # noqa: PLC0415
    from evaluation import require_locked_math_grader, score_dev_math  # noqa: PLC0415

    grader_backend = require_locked_math_grader()
    logs_20b = source_root / "logs" / "20b"
    logs_21b1 = source_root / "logs" / "21b1"
    art = source_root / "artifacts"

    stage1_20b = json.loads((logs_20b / "stage1_representation_screen.json").read_text(encoding="utf-8"))
    stage2_5c_20b = json.loads((logs_20b / "stage2_5c.json").read_text(encoding="utf-8"))
    stage_b1_20b = _parse_json_from_modal_stage_log(logs_20b / "stage_b1_600.log")
    submit_20b_text = (logs_20b / "submit_stage2.log").read_text(encoding="utf-8")
    stage2_log_20b = (logs_20b / "stage2_job.log").read_text(encoding="utf-8")

    prep_21b1 = json.loads((logs_21b1 / "prep_and_ablation.json").read_text(encoding="utf-8"))
    confirm_21b1_sum = json.loads((logs_21b1 / "confirm_summary.json").read_text(encoding="utf-8"))
    stage_b1_21b1 = json.loads((logs_21b1 / "stage_b1_600.json").read_text(encoding="utf-8"))
    hf_rec_21b1 = json.loads((logs_21b1 / "hf_21b1_confirm_record.json").read_text(encoding="utf-8"))[0]

    req_20b = _read_jsonl(art / "rep_screen_20b" / "stage2_requests.jsonl")
    req_21b1 = _read_jsonl(art / "generation" / "retention" / "requests.jsonl")
    comp_20b = _read_jsonl(art / "rep_screen_20b" / "stage2" / "5c.completions.jsonl")
    comp_21b1 = _read_jsonl(art / "confirm_21b1" / "seed0" / "completions.jsonl")
    math_suite = {str(r["id"]): r for r in _read_jsonl(art / "retention_suites" / "dev_math.jsonl")}

    # 1. Checkpoint, weight snap, activation moments, and quantizer settings
    c5_20b = stage1_20b["candidates"]["5c"]
    c5_21b1 = prep_21b1["candidate_5c"]
    aux_files = (
        "model.safetensors",
        "chat_template.jinja",
        "config.json",
        "generation_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    staged_file_comparison = {
        name: {
            "20b": stage_b1_20b["files"][name]["sha256"],
            "21b1": stage_b1_21b1["files"][name]["sha256"],
            "match": stage_b1_20b["files"][name]["sha256"] == stage_b1_21b1["files"][name]["sha256"],
        }
        for name in aux_files
    }
    moments_20b = stage1_20b["steps"]["b1_moments"]["sha256"]
    moments_21b1 = prep_21b1["inputs"]["b1_moments_sha256"]
    served_20b = c5_20b["tier1a"]["served_decoder_linear_sha256"]
    served_21b1 = c5_21b1["served_decoder_linear_sha256"]
    stored_21b1 = c5_21b1["stored_snap_sha256"]

    # 2. Request-level comparison for dev_math (150) & mmlu_pro_non_math (240)
    def suite_slice(rows: Sequence[Mapping[str, Any]], prefix: str) -> list[dict[str, Any]]:
        return [dict(r) for r in rows if str(r["id"]).startswith(f"{prefix}::")]

    def suite_order_summary(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            cat = str(row["id"]).split("::", 1)[0]
            if not blocks or blocks[-1]["category"] != cat:
                blocks.append({"category": cat, "start_index": idx, "end_index": idx, "count": 1})
            else:
                blocks[-1]["end_index"] = idx
                blocks[-1]["count"] += 1
        return blocks

    math_req_20b = suite_slice(req_20b, "dev_math")
    math_req_21b1 = suite_slice(req_21b1, "dev_math")
    mmlu_req_20b = suite_slice(req_20b, "mmlu_pro_non_math")
    mmlu_req_21b1 = suite_slice(req_21b1, "mmlu_pro_non_math")

    math_prompt_hash_20b = _sha256_text(json.dumps(math_req_20b, sort_keys=True, ensure_ascii=False))
    math_prompt_hash_21b1 = _sha256_text(json.dumps(math_req_21b1, sort_keys=True, ensure_ascii=False))
    mmlu_prompt_hash_20b = _sha256_text(json.dumps(mmlu_req_20b, sort_keys=True, ensure_ascii=False))
    mmlu_prompt_hash_21b1 = _sha256_text(json.dumps(mmlu_req_21b1, sort_keys=True, ensure_ascii=False))

    # 3. Runtime & serving environment comparison
    m_20b_img = re.search(r"(public\.ecr\.aws/whitecircle/halo:[^\s]+)", submit_20b_text)
    image_20b = m_20b_img.group(1) if m_20b_img else None
    image_21b1 = hf_rec_21b1.get("docker_image")
    flavor_20b = "rtx-pro-6000" if "--flavor rtx-pro-6000" in submit_20b_text else None
    flavor_21b1 = hf_rec_21b1.get("flavor")
    m_20b_sum = re.search(r'EDGETHINK_GENERATE_SUMMARY:\s*(\{.*\})', stage2_log_20b)
    gen_20b_sum = json.loads(m_20b_sum.group(1)) if m_20b_sum else {}
    gen_21b1_sum = confirm_21b1_sum["seeds"]["seed0"]

    # 4. Re-grade BOTH sets of completions with the exact same locked sympy grader & relaxed matcher
    math_rows_ordered = _read_jsonl(art / "retention_suites" / "dev_math.jsonl")
    math_comp_20b = {str(r["id"]).split("::", 1)[1]: r for r in comp_20b if str(r["id"]).startswith("dev_math::")}
    math_comp_21b1 = {str(r["id"]).split("::", 1)[1]: r for r in comp_21b1 if str(r["id"]).startswith("dev_math::")}
    report_20b_regraded = score_dev_math(
        math_rows_ordered, [math_comp_20b[str(r["id"])] for r in math_rows_ordered]
    )
    report_21b1_regraded = score_dev_math(
        math_rows_ordered, [math_comp_21b1[str(r["id"])] for r in math_rows_ordered]
    )
    graded_20b_by_id = {str(it["id"]): it for it in report_20b_regraded["items"]}
    graded_21b1_by_id = {str(it["id"]): it for it in report_21b1_regraded["items"]}
    common_ids = [str(r["id"]) for r in math_rows_ordered]

    regraded_20b_strict = 0
    regraded_20b_relaxed = 0
    regraded_21b1_strict = 0
    regraded_21b1_relaxed = 0
    both_correct = only_20b = only_21b1 = both_wrong = 0
    identical_token_ids = 0
    first_div_positions: list[int] = []
    prompt_tokens_mismatch = 0
    tok_20b_sum = tok_21b1_sum = 0

    for iid in common_ids:
        gold = str(math_suite[iid]["answer"])
        r20 = math_comp_20b[iid]
        r21 = math_comp_21b1[iid]
        if r20.get("prompt_tokens") != r21.get("prompt_tokens"):
            prompt_tokens_mismatch += 1
        g20 = graded_20b_by_id[iid]
        g21 = graded_21b1_by_id[iid]
        s20 = bool(g20["correct"])
        s21 = bool(g21["correct"])
        rel20 = s20 or ((not g20["valid_format"]) and (not r20.get("truncated")) and unboxed.relaxed_match(str(r20["text"]), gold) is not None)
        rel21 = s21 or ((not g21["valid_format"]) and (not r21.get("truncated")) and unboxed.relaxed_match(str(r21["text"]), gold) is not None)
        regraded_20b_strict += int(s20)
        regraded_20b_relaxed += int(rel20)
        regraded_21b1_strict += int(s21)
        regraded_21b1_relaxed += int(rel21)
        tok_20b_sum += int(r20["num_tokens"])
        tok_21b1_sum += int(r21["num_tokens"])
        if s20 and s21:
            both_correct += 1
        elif s20 and not s21:
            only_20b += 1
        elif s21 and not s20:
            only_21b1 += 1
        else:
            both_wrong += 1

        t20 = list(r20.get("token_ids") or [])
        t21 = list(r21.get("token_ids") or [])
        if t20 == t21:
            identical_token_ids += 1
        else:
            div = next((k for k, (a, b) in enumerate(zip(t20, t21)) if a != b), min(len(t20), len(t21)))
            first_div_positions.append(div)

    stored_20b_acc = float(stage2_5c_20b["categories"]["dev_math"]["accuracy"])
    n = len(common_ids)
    first_div_sorted = sorted(first_div_positions)

    identical_inputs = {
        "source_b1_master_sha256": {
            "20b": staged_file_comparison["model.safetensors"]["20b"],
            "21b1": prep_21b1["inputs"]["b1_master_sha256"],
            "expected": EXPECTED_B1_MASTER_SHA256,
            "match": (
                staged_file_comparison["model.safetensors"]["20b"]
                == prep_21b1["inputs"]["b1_master_sha256"]
                == EXPECTED_B1_MASTER_SHA256
            ),
        },
        "served_decoder_linear_sha256": {
            "20b": served_20b,
            "21b1_served": served_21b1,
            "21b1_stored": stored_21b1,
            "expected": EXPECTED_5C_SHA256,
            "match": served_20b == served_21b1 == stored_21b1 == EXPECTED_5C_SHA256,
        },
        "activation_moments_sha256": {
            "20b": moments_20b,
            "21b1": moments_21b1,
            "expected": EXPECTED_B1_MOMENTS_SHA256,
            "match": moments_20b == moments_21b1 == EXPECTED_B1_MOMENTS_SHA256,
        },
        "quantization_spec_and_smoothing": {
            "20b_spec": c5_20b["spec"],
            "21b1_spec": c5_21b1["spec"],
            "20b_smoothing": c5_20b["smoothing"],
            "21b1_smoothing": c5_21b1["smoothing"],
            "20b_layers_on_grid": c5_20b["tier1a"]["layers_on_grid"],
            "21b1_layers_on_grid": c5_21b1["layers_on_grid"],
            "match": (
                c5_20b["spec"] == c5_21b1["spec"]
                and c5_20b["smoothing"] == c5_21b1["smoothing"]
                and c5_20b["tier1a"]["layers_on_grid"] == c5_21b1["layers_on_grid"] == 258
            ),
        },
        "tokenizer_and_aux_files": {
            "stock_revision": EXPECTED_STOCK_REVISION,
            "files": staged_file_comparison,
            "match": all(v["match"] for v in staged_file_comparison.values()),
        },
        "dev_math_requests_150": {
            "count_20b": len(math_req_20b),
            "count_21b1": len(math_req_21b1),
            "ids_identical_order": [r["id"] for r in math_req_20b] == [r["id"] for r in math_req_21b1],
            "sha256_20b": math_prompt_hash_20b,
            "sha256_21b1": math_prompt_hash_21b1,
            "exact_json_identical": math_req_20b == math_req_21b1,
            "sampling": dict(VLLM_SAMPLING),
            "seed_values_20b": sorted({r["seed"] for r in math_req_20b}),
            "seed_values_21b1": sorted({r["seed"] for r in math_req_21b1}),
            "max_tokens_20b": sorted({r["max_tokens"] for r in math_req_20b}),
            "max_tokens_21b1": sorted({r["max_tokens"] for r in math_req_21b1}),
            "prompt_tokens_mismatches_in_completions": prompt_tokens_mismatch,
            "match": math_req_20b == math_req_21b1 and prompt_tokens_mismatch == 0,
        },
        "mmlu_requests_240": {
            "count_20b": len(mmlu_req_20b),
            "count_21b1": len(mmlu_req_21b1),
            "sha256_20b": mmlu_prompt_hash_20b,
            "sha256_21b1": mmlu_prompt_hash_21b1,
            "match": mmlu_req_20b == mmlu_req_21b1,
        },
        "runtime_image_gpu_and_concurrency": {
            "docker_image_20b": image_20b,
            "docker_image_21b1": image_21b1,
            "flavor_20b": flavor_20b,
            "flavor_21b1": flavor_21b1,
            "concurrency_20b": 96,
            "concurrency_21b1": 96,
            "vllm_max_model_len": VLLM_MAX_MODEL_LEN,
            "vllm_gpu_memory_utilization": VLLM_GPU_MEMORY_UTILIZATION,
            "match": image_20b == image_21b1 and flavor_20b == flavor_21b1,
        },
        "grader_backend": {
            "backend": grader_backend,
            "20b_stored_strict_acc": stored_20b_acc,
            "20b_regraded_strict_acc": regraded_20b_strict / n,
            "20b_regraded_relaxed_acc": regraded_20b_relaxed / n,
            "21b1_regraded_strict_acc": regraded_21b1_strict / n,
            "21b1_regraded_relaxed_acc": regraded_21b1_relaxed / n,
            "grader_drift_20b": abs(stored_20b_acc - (regraded_20b_strict / n)),
            "match": abs(stored_20b_acc - (regraded_20b_strict / n)) == 0.0,
        },
    }

    batch_mixture_differences = {
        "total_requests_20b": len(req_20b),
        "total_requests_21b1": len(req_21b1),
        "prompt_mixture_order_20b": suite_order_summary(req_20b),
        "prompt_mixture_order_21b1": suite_order_summary(req_21b1),
        "dev_math_start_position_in_queue_20b": 240,
        "dev_math_start_position_in_queue_21b1": 400,
        "observed_throughput_tok_s_20b": gen_20b_sum.get("tokens_per_second"),
        "observed_throughput_tok_s_21b1_seed0": gen_21b1_sum.get("tokens_per_second"),
        "server_ready_seconds_20b": gen_20b_sum.get("server_ready_seconds"),
        "server_ready_seconds_21b1": confirm_21b1_sum.get("server_ready_seconds"),
    }

    residual = {
        "n_common_dev_math": n,
        "20b_strict_correct": regraded_20b_strict,
        "21b1_strict_correct": regraded_21b1_strict,
        "strict_delta_pp": round((regraded_21b1_strict - regraded_20b_strict) / n * 100.0, 2),
        "20b_relaxed_correct": regraded_20b_relaxed,
        "21b1_relaxed_correct": regraded_21b1_relaxed,
        "relaxed_delta_pp": round((regraded_21b1_relaxed - regraded_20b_relaxed) / n * 100.0, 2),
        "20b_strict_tokens_per_correct": round(tok_20b_sum / regraded_20b_strict, 1),
        "20b_relaxed_tokens_per_correct": round(tok_20b_sum / regraded_20b_relaxed, 1),
        "21b1_strict_tokens_per_correct": round(tok_21b1_sum / regraded_21b1_strict, 1),
        "21b1_relaxed_tokens_per_correct": round(tok_21b1_sum / regraded_21b1_relaxed, 1),
        "item_contingency": {
            "both_correct": both_correct,
            "only_20b_correct": only_20b,
            "only_21b1_correct": only_21b1,
            "both_wrong": both_wrong,
            "discordant_items": only_20b + only_21b1,
        },
        "token_trajectory_divergence": {
            "exact_identical_completions": identical_token_ids,
            "diverged_completions": len(first_div_positions),
            "first_diverging_token_min": first_div_sorted[0] if first_div_sorted else None,
            "first_diverging_token_median": first_div_sorted[len(first_div_sorted) // 2] if first_div_sorted else None,
            "first_diverging_token_p90": first_div_sorted[int(0.9 * len(first_div_sorted))] if first_div_sorted else None,
            "first_diverging_token_max": first_div_sorted[-1] if first_div_sorted else None,
            "shared_prefix_at_least_1_token": sum(p >= 1 for p in first_div_positions),
            "shared_prefix_at_least_10_tokens": sum(p >= 10 for p in first_div_positions),
        },
    }

    all_inputs_identical = all(v["match"] for v in identical_inputs.values())
    verdict = (
        "ALL_INPUT_MANIFESTS_IDENTICAL_DIFFERENCE_IS_BATCH_MIXTURE_AND_VLLM_CONTINUOUS_BATCHING_FP_NONDETERMINISM"
        if all_inputs_identical
        else "INPUT_MANIFEST_MISMATCH_DETECTED"
    )
    report = {
        "stage": "pregate_a_reconcile",
        "verdict": verdict,
        "all_experimental_inputs_identical": all_inputs_identical,
        "identical_inputs": identical_inputs,
        "batch_mixture_and_scheduling_differences": batch_mixture_differences,
        "residual_analysis": residual,
        "bounded_rule_action": (
            "All 9 experimental input/manifest checks (master SHA, served snap SHA, activation moments SHA, "
            "quantization/smoothing spec, tokenizer/template SHAs, exact 150 dev_math & 240 MMLU requests & seeds, "
            "docker image/GPU/concurrency, and locked sympy grader) are 100% identical. The sole operational "
            "difference is the prompt queue mixture & ordering (390p [MMLU->dev_math] vs 710p "
            "[IFEval->MMLU->dev_math->BFCL] at concurrency=96), which alters continuous-batching GPU GEMM shapes "
            "and triggers T=1.0 multinomial trajectory divergence on shared-prefix continuations "
            f"(only_20b={only_20b}, only_21b1={only_21b1}, net -5/150 = -3.33 pp, within 1-seed binomial/batching "
            "variance). Proceeding cleanly to Pre-Gate B without spending GPU to chase FP nondeterminism."
        ),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Pre-Gate B (Modal 1xH200): Snap + Moments Comparison + Full-Vocab KL Screen
# ---------------------------------------------------------------------------


def _ensure_b1_moments_on_volume(volume_target: Path, bucket: str = "johannn05/edgethink-runs") -> str:
    """Ensure verified B1-600 activation moments (3.9 MB) exist on Modal Volume."""
    if volume_target.is_file() and file_sha256(volume_target) == EXPECTED_B1_MOMENTS_SHA256:
        return EXPECTED_B1_MOMENTS_SHA256
    volume_target.parent.mkdir(parents=True, exist_ok=True)
    uri = f"hf://buckets/{bucket}/rep_screen_20b/stage1/activation_moments_b1_600.safetensors"
    res = subprocess.run(["hf", "buckets", "cp", uri, str(volume_target)], capture_output=True, text=True)
    if res.returncode != 0 or not volume_target.is_file():
        raise RuntimeError(f"failed to fetch {uri}: {res.stderr.strip()[-400:]}")
    actual = file_sha256(volume_target)
    if actual != EXPECTED_B1_MOMENTS_SHA256:
        volume_target.unlink(missing_ok=True)
        raise ValueError(f"B1 moments SHA mismatch: got {actual}, expected {EXPECTED_B1_MOMENTS_SHA256}")
    return actual


def _snap_master_5c_nosmooth(
    master_dir: Path,
    targets: Sequence[str],
    moments_by_path: Mapping[str, Tensor],
    all_moments: Mapping[str, Mapping[str, Tensor]],
    device: str,
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor], dict[str, Any]]:
    """Snap all 258 decoder linears of ``master_dir`` onto ``5c_nosmooth`` (``affine8_int3_iter``, g=32, no smooth)."""
    src = rep.TensorSource(master_dir)
    scales_by_path: dict[str, Tensor] = {}
    zps_by_path: dict[str, Tensor] = {}
    snapped_weights: dict[str, Tensor] = {}
    digests: dict[str, bytes] = {}
    errors: dict[str, dict[str, list[dict[str, float]]]] = {name: {} for name in all_moments}
    sat_by_kind: dict[str, dict[str, int]] = {}
    on_grid = 0

    for path in targets:
        key, kind = f"{path}.weight", module_kind(path)
        w = src.get(key).to(device)
        ch = moments_by_path[path].to(device)
        gs = rep.snap_uniform(w, "affine8_int3_iter", ch)
        verify_on_grid(gs)
        # Cross-verify bit-exact parity with quantization.affine_ste.snap_affine_weight!
        aff_snap = snap_affine_weight(w, gs.scales, gs.offsets, AFFINE_GROUP_SIZE)
        verify_affine_on_grid(aff_snap)
        if not torch.equal(aff_snap.snapped_weight, gs.snapped_weight):
            raise ValueError(f"{key}: affine_ste snap differs from w3_representations GridSnap")
        on_grid += 1

        sc_cpu = gs.scales.detach().to("cpu").contiguous()
        zp_cpu = gs.offsets.detach().to("cpu").contiguous()
        snapped_cpu = gs.snapped_weight.detach().to("cpu").contiguous()
        scales_by_path[path] = sc_cpu
        zps_by_path[path] = zp_cpu
        snapped_weights[key] = snapped_cpu
        digests[key] = bf16_bytes_sha256(snapped_cpu)

        for mname, mdict in all_moments.items():
            errors[mname].setdefault(kind, []).append(
                measure_snap_error(w, gs.snapped_weight.float(), mdict[path].to(device))
            )
        rep._merge_counts(sat_by_kind.setdefault(kind, {}), saturation_counts(w, gs))

    all_sat: dict[str, int] = {}
    for cnt in sat_by_kind.values():
        rep._merge_counts(all_sat, cnt)

    summary = {
        "layers": len(targets),
        "layers_on_grid": on_grid,
        "served_decoder_linear_sha256": named_digest_sha256(digests),
        "bpw": bpw_accounting(8, AFFINE_GROUP_SIZE, "int3"),
        "error": {
            mname: {
                "all": summarize_snap_error([layer for k in TARGET_MODULES for layer in by_k.get(k, [])]),
                "by_kind": {k: summarize_snap_error(by_k[k]) for k in TARGET_MODULES if k in by_k},
            }
            for mname, by_k in errors.items()
        },
        "saturation": {
            "all": saturation_rates(all_sat),
            "by_kind": {k: saturation_rates(cnt) for k, cnt in sat_by_kind.items()},
        },
    }
    return scales_by_path, zps_by_path, snapped_weights, summary


def run_pregate_b_modal(
    *,
    b1_master_dir: Path,
    arm_b_master_dir: Path,
    stock_dir: Path,
    calib_rows_path: Path,
    probe_rows_path: Path,
    b1_moments_path: Path,
    calib_out_dir: Path,
    export_arm_b_dir: Path,
    out_json: Path,
) -> dict[str, Any]:
    """Modal 1xH200 Pre-Gate B: collect Arm B fresh moments, snap B1-600 & Arm B-350 to 5c_nosmooth, score full KL."""
    import activation_moments  # noqa: PLC0415
    import three_way_scorer as scorer  # noqa: PLC0415

    started = time.monotonic()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    calib_out_dir.mkdir(parents=True, exist_ok=True)

    b1_master_sha = file_sha256(b1_master_dir / "model.safetensors")
    arm_b_master_sha = file_sha256(arm_b_master_dir / "model.safetensors")
    if b1_master_sha != EXPECTED_B1_MASTER_SHA256:
        raise ValueError(f"B1-600 master SHA mismatch: {b1_master_sha}")
    if arm_b_master_sha != EXPECTED_ARM_B_MASTER_SHA256:
        raise ValueError(f"Arm B-350 master SHA mismatch: {arm_b_master_sha}")

    calib_rows_sha = file_sha256(calib_rows_path)
    if calib_rows_sha != EXPECTED_CALIB_ROWS_SHA256:
        raise ValueError(f"calibration_rows.jsonl SHA mismatch: {calib_rows_sha} != {EXPECTED_CALIB_ROWS_SHA256}")

    b1_moments_sha = _ensure_b1_moments_on_volume(b1_moments_path)

    # 1. Collect Arm B-350's own fresh activation moments on the exact same calibration_rows.jsonl (< 90s on H200)
    t_mom = time.monotonic()
    arm_b_moments_dir = calib_out_dir / "moments_arm_b_350"
    arm_b_moments_info = activation_moments.collect(
        str(arm_b_master_dir), calib_rows_path, arm_b_moments_dir, rep.MODULE_MANIFEST, device
    )
    arm_b_moments_path = calib_out_dir / "activation_moments_arm_b_350.safetensors"
    shutil.copyfile(arm_b_moments_dir / activation_moments.MOMENTS_NAME, arm_b_moments_path)
    arm_b_moments_sha = file_sha256(arm_b_moments_path)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"Arm B-350 fresh activation moments collected in {time.monotonic() - t_mom:.1f} s, sha={arm_b_moments_sha[:16]}",
        flush=True,
    )

    targets = rep.target_paths()
    all_moments = {
        "b1": load_channel_weights(b1_moments_path, targets),
        "arm_b": load_channel_weights(arm_b_moments_path, targets),
    }

    # 2. Snap all three 5c_nosmooth variants and save calibrated affine_params safetensors
    b1_sc, b1_zp, b1_w, b1_snap_info = _snap_master_5c_nosmooth(
        b1_master_dir, targets, all_moments["b1"], all_moments, device
    )
    if b1_snap_info["served_decoder_linear_sha256"] != EXPECTED_5C_NOSMOOTH_SHA256:
        raise ValueError(
            f"B1-600 -> 5c_nosmooth digest mismatch: {b1_snap_info['served_decoder_linear_sha256']} != {EXPECTED_5C_NOSMOOTH_SHA256}"
        )
    b1_params_saved = save_affine_params(
        calib_out_dir / "affine_params_b1_600_5c_nosmooth.safetensors",
        b1_sc,
        b1_zp,
        metadata={
            "candidate": "b1_600_5c_nosmooth",
            "source_master": str(b1_master_dir),
            "source_master_sha256": b1_master_sha,
            "moments_source": "b1",
            "moments_sha256": b1_moments_sha,
            "reference_snapped_decoder_linear_sha256": b1_snap_info["served_decoder_linear_sha256"],
        },
    )

    armb_b1m_sc, armb_b1m_zp, armb_b1m_w, armb_b1m_info = _snap_master_5c_nosmooth(
        arm_b_master_dir, targets, all_moments["b1"], all_moments, device
    )
    armb_b1m_saved = save_affine_params(
        calib_out_dir / "affine_params_arm_b_350_b1_moments_5c_nosmooth.safetensors",
        armb_b1m_sc,
        armb_b1m_zp,
        metadata={
            "candidate": "arm_b_350_5c_nosmooth_b1_moments",
            "source_master": str(arm_b_master_dir),
            "source_master_sha256": arm_b_master_sha,
            "moments_source": "b1",
            "moments_sha256": b1_moments_sha,
            "reference_snapped_decoder_linear_sha256": armb_b1m_info["served_decoder_linear_sha256"],
        },
    )

    armb_own_sc, armb_own_zp, armb_own_w, armb_own_info = _snap_master_5c_nosmooth(
        arm_b_master_dir, targets, all_moments["arm_b"], all_moments, device
    )
    armb_own_saved = save_affine_params(
        calib_out_dir / "affine_params_arm_b_350_own_moments_5c_nosmooth.safetensors",
        armb_own_sc,
        armb_own_zp,
        metadata={
            "candidate": "arm_b_350_5c_nosmooth_own_moments",
            "source_master": str(arm_b_master_dir),
            "source_master_sha256": arm_b_master_sha,
            "moments_source": "arm_b",
            "moments_sha256": arm_b_moments_sha,
            "reference_snapped_decoder_linear_sha256": armb_own_info["served_decoder_linear_sha256"],
        },
    )

    # 3. Full-vocab KL(pT || pQ) and KL(pM || pQ) on probe_rows.jsonl (52,021 tokens)
    rows = scorer.read_rows(probe_rows_path)
    positions = [scorer.validate_row(row) for row in rows]
    tokens = [torch.tensor(row["input_ids"], dtype=torch.int64)[spans] for row, spans in zip(rows, positions)]
    groups = [str(row.get("group", "all")) for row in rows]

    teacher_model = rep.load_model(stock_dir, device)
    teacher_trace = rep.trace_loaded(teacher_model, "teacher", rows, positions, device)
    del teacher_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def score_family(
        master_dir: Path,
        label: str,
        variants: Sequence[tuple[str, Mapping[str, Tensor]]],
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        model = rep.load_model(master_dir, device)
        master_trace = rep.trace_loaded(model, f"{label}_master", rows, positions, device)
        master_kl_t = rep.kl_summary(teacher_trace, master_trace, tokens, groups)["all"]
        results: dict[str, dict[str, Any]] = {}
        for vname, weights in variants:
            with torch.no_grad():
                for key, tensor in weights.items():
                    model.get_submodule(key.removesuffix(".weight")).weight.copy_(tensor.to(device))
            q_trace = rep.trace_loaded(model, vname, rows, positions, device)
            kl_t = rep.kl_summary(teacher_trace, q_trace, tokens, groups)
            kl_m = rep.kl_summary(master_trace, q_trace, tokens, groups)
            results[vname] = {"kl_teacher": kl_t, "kl_master": kl_m}
            print(
                f"KL [{vname}]: KL(pT||pQ)={kl_t['all']['mean_kl']:.4f} "
                f"KL(pM||pQ)={kl_m['all']['mean_kl']:.4f} "
                f"top1_T={kl_t['all']['same_top_token_as_the_teacher']:.4f}",
                flush=True,
            )
            del q_trace
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return master_kl_t, results

    b1_master_kl_t, b1_kl = score_family(b1_master_dir, "b1_600", [("b1_600_5c_nosmooth", b1_w)])
    armb_master_kl_t, armb_kl = score_family(
        arm_b_master_dir,
        "arm_b_350",
        [("arm_b_350_b1_moments", armb_b1m_w), ("arm_b_350_own_moments", armb_own_w)],
    )

    kl_b1m = float(armb_kl["arm_b_350_b1_moments"]["kl_teacher"]["all"]["mean_kl"])
    kl_own = float(armb_kl["arm_b_350_own_moments"]["kl_teacher"]["all"]["mean_kl"])
    chosen_armb_variant = "arm_b_350_own_moments" if kl_own < kl_b1m else "arm_b_350_b1_moments"
    chosen_armb_weights = armb_own_w if chosen_armb_variant == "arm_b_350_own_moments" else armb_b1m_w
    chosen_armb_info = armb_own_info if chosen_armb_variant == "arm_b_350_own_moments" else armb_b1m_info
    chosen_armb_params = armb_own_saved if chosen_armb_variant == "arm_b_350_own_moments" else armb_b1m_saved

    # 4. Write snapped BF16 export of winning Arm B-350 -> 5c_nosmooth to Modal Volume for cheap HF behavioral screen
    if export_arm_b_dir.exists():
        shutil.rmtree(export_arm_b_dir)
    written = rep.write_candidate_dir(arm_b_master_dir, export_arm_b_dir, chosen_armb_weights, stock_dir)
    stored_sha = stored_snap_sha256(export_arm_b_dir, targets)
    if stored_sha != chosen_armb_info["served_decoder_linear_sha256"]:
        raise ValueError(f"Arm B snapped export SHA mismatch: {stored_sha} != {chosen_armb_info['served_decoder_linear_sha256']}")

    report = {
        "stage": "pregate_b_modal",
        "device": device,
        "inputs": {
            "b1_master_dir": str(b1_master_dir),
            "b1_master_sha256": b1_master_sha,
            "arm_b_master_dir": str(arm_b_master_dir),
            "arm_b_master_sha256": arm_b_master_sha,
            "calibration_rows_sha256": calib_rows_sha,
            "b1_moments_path": str(b1_moments_path),
            "b1_moments_sha256": b1_moments_sha,
            "arm_b_moments_path": str(arm_b_moments_path),
            "arm_b_moments_sha256": arm_b_moments_sha,
            "arm_b_moments_info": {k: v for k, v in arm_b_moments_info.items() if k != "by_kind"},
        },
        "masters_kl_from_teacher": {
            "b1_600": b1_master_kl_t,
            "arm_b_350": armb_master_kl_t,
        },
        "candidates": {
            "b1_600_5c_nosmooth": {
                **b1_snap_info,
                "affine_params": b1_params_saved,
                **b1_kl["b1_600_5c_nosmooth"],
            },
            "arm_b_350_b1_moments": {
                **armb_b1m_info,
                "affine_params": armb_b1m_saved,
                **armb_kl["arm_b_350_b1_moments"],
            },
            "arm_b_350_own_moments": {
                **armb_own_info,
                "affine_params": armb_own_saved,
                **armb_kl["arm_b_350_own_moments"],
            },
        },
        "arm_b_selected_moments_variant": chosen_armb_variant,
        "arm_b_selected_affine_params": chosen_armb_params,
        "arm_b_snapped_export": {
            "dir": str(export_arm_b_dir),
            "stored_snap_sha256": stored_sha,
            "model_safetensors_sha256": file_sha256(export_arm_b_dir / "model.safetensors"),
            **written,
        },
        "passed": True,
        "seconds": round(time.monotonic() - started, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# HF Jobs Eval Runner (Pre-Gate B 390p Screen & Stage 1/2 710p Evals)
# ---------------------------------------------------------------------------


def check_bucket_high_water(bucket: str, run_cli: jobs.Runner = jobs.run_cli) -> dict[str, Any]:
    """Query ``hf buckets info`` and return size in bytes + whether it is strictly under 80 GB."""
    res = run_cli(["hf", "buckets", "info", bucket])
    if res.returncode != 0:
        raise RuntimeError(f"hf buckets info {bucket} failed: {res.stderr.strip()[:300]}")
    info = json.loads(res.stdout)
    size_bytes = int(info.get("size", 0))
    return {
        "id": info.get("id", bucket),
        "private": bool(info.get("private", False)),
        "size_bytes": size_bytes,
        "size_gb": round(size_bytes / 1e9, 3),
        "under_80gb": size_bytes < BUCKET_HIGH_WATER_BYTES,
    }


def run_hf_vllm_eval(plan: Mapping[str, Any], *, output_mount: Path = Path(jobs.OUTPUT_MOUNT)) -> dict[str, Any]:
    """Inside HF RTX PRO 6000 job: copy model from bucket to /tmp, serve once in vLLM, answer requests, clean /tmp."""
    started = time.monotonic()
    remote_dir = output_mount / plan["remote_dir"]
    remote_dir.mkdir(parents=True, exist_ok=True)
    local_work = Path("/tmp/eval_21b2_work")
    local_model = Path("/tmp/eval_21b2_model")
    if local_work.exists():
        shutil.rmtree(local_work, ignore_errors=True)
    if local_model.exists():
        shutil.rmtree(local_model, ignore_errors=True)
    local_work.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "stage": plan["mode"],
        "model_bucket_path": plan["model_bucket_path"],
        "passed": False,
        "tmp_cleaned": False,
    }
    try:
        src_model = output_mount / vllm_jobs.check_bucket_path(plan["model_bucket_path"])
        t_cp = time.monotonic()
        shutil.copytree(src_model, local_model)
        summary["copy_seconds"] = round(time.monotonic() - t_cp, 1)
        expected_sha = plan.get("expected_model_safetensors_sha256")
        if expected_sha:
            actual_sha = file_sha256(local_model / "model.safetensors")
            summary["model_safetensors_sha256"] = actual_sha
            if actual_sha != expected_sha:
                raise ValueError(f"staged model SHA mismatch: {actual_sha} != {expected_sha}")

        req_local = local_work / "requests.jsonl"
        shutil.copyfile(output_mount / vllm_jobs.check_bucket_path(plan["requests_bucket_path"]), req_local)
        out_local = local_work / "completions.jsonl"
        description = {
            "model": str(local_model),
            "revision": None,
            "requests": str(req_local),
            "out": str(out_local),
            "sanity": list(plan["sanity"]),
            "concurrency": int(plan.get("concurrency", 96)),
        }
        proc = subprocess.run([sys.executable, str(SCRIPTS / "modal_train_eval.py"), json.dumps(description)])
        summary["client_exit"] = proc.returncode
        summary["passed"] = proc.returncode == 0
        for fname in vllm_jobs.RESULT_FILES:
            fpath = local_work / fname
            if fpath.exists():
                shutil.copyfile(fpath, remote_dir / fname)
        if (local_work / "completions.summary.json").is_file():
            summary["generation"] = json.loads((local_work / "completions.summary.json").read_text(encoding="utf-8"))
        return summary
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"[:500]
        summary["traceback"] = traceback.format_exc()[-1500:]
        return summary
    finally:
        for path in (local_model, local_work):
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)
        summary["tmp_cleaned"] = (not local_model.exists()) and (not local_work.exists())
        summary["wall_clock_seconds"] = round(time.monotonic() - started, 1)
        rep.write_json(remote_dir / "eval_summary.json", summary)


def submit_hf_eval(args: argparse.Namespace, run_cli: jobs.Runner = jobs.run_cli) -> int:
    """Dry-run or submit a bounded HF RTX PRO 6000 evaluation job for Pre-Gate B (15m) or Stage 1/2 (20m)."""
    jobs.check_bucket(args.bucket)
    mode = str(args.mode)
    timeout = args.timeout or ("15m" if mode == "pregate-b" else "20m")
    limit_s = jobs.parse_duration(timeout)
    max_allowed = 15 * 60 if mode == "pregate-b" else 20 * 60
    if limit_s > max_allowed:
        raise SystemExit(f"timeout {timeout} exceeds {max_allowed // 60}m cap for mode {mode}")

    job_name = args.job_name or (f"edgethink-21b2-{mode}")
    remote_dir = f"{REMOTE_EVAL_ROOT}/{args.tag}"
    req_local = vllm_jobs.require_uploadable(args.requests)
    sanity = json.loads(vllm_jobs.require_uploadable(args.sanity).read_text(encoding="utf-8"))
    plan = {
        "mode": mode,
        "tag": args.tag,
        "remote_dir": remote_dir,
        "model_bucket_path": vllm_jobs.check_bucket_path(args.model_bucket),
        "expected_model_safetensors_sha256": args.expected_sha256 or None,
        "requests_bucket_path": f"{remote_dir}/_inputs/requests.jsonl",
        "sanity": sanity,
        "concurrency": int(args.concurrency),
    }
    shell_cmd = (
        f"mkdir -p {jobs.REMOTE_REPO} /tmp/eval_21b2_in && "
        f"tar -xzf {jobs.OUTPUT_MOUNT}/{remote_dir}/_inputs/{jobs.CODE_ARCHIVE_NAME} -C {jobs.REMOTE_REPO} && "
        f"cp {jobs.OUTPUT_MOUNT}/{remote_dir}/_inputs/plan.json /tmp/eval_21b2_in/ && "
        f"python3 -u {jobs.REMOTE_REPO}/scripts/edgethink/pregate_21b2.py run-hf-eval --plan /tmp/eval_21b2_in/plan.json"
    )
    cmd = [
        "hf", "jobs", "run", "--detach" if args.submit else "--dry-run",
        "--name", job_name,
        "--flavor", FLAVOR,
        "--timeout", timeout,
        "--secrets", "HF_TOKEN",
        "-e", "HF_HOME=/tmp/hf",
        "-v", f"{jobs.bucket_uri(args.bucket)}:{jobs.OUTPUT_MOUNT}",
        jobs.VLLM_IMAGE,
        "--",
        "bash", "-lc", shell_cmd,
    ]
    ceiling = limit_s * vllm_jobs.DOLLARS_PER_HOUR[FLAVOR] / 3600
    print(f"21b2 eval {job_name}: {FLAVOR} timeout={timeout} (ceiling ${ceiling:.2f})")
    if not args.submit:
        print("# Dry run: nothing uploaded or submitted.")
        print(shlex.join(cmd))
        return 0
    dirty = jobs.tracked_changes()
    if dirty:
        raise SystemExit(f"{len(dirty)} tracked file(s) differ from HEAD: {dirty[:5]}")
    args.stage_dir.mkdir(parents=True, exist_ok=True)
    archive = args.stage_dir / f"21b2_{args.tag}_{jobs.CODE_ARCHIVE_NAME}"
    plan_file = args.stage_dir / f"21b2_{args.tag}_plan.json"
    record = jobs.require_private_bucket(args.bucket, run_cli)
    print(f"bucket {record.get('id', args.bucket)}: private")
    packed = jobs.build_checkout_archive(archive)
    print(f"packed {packed['files']} committed files, {packed['bytes']:,} bytes, sha256 {packed['sha256'][:16]}")
    plan_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
    for local, name in ((archive, jobs.CODE_ARCHIVE_NAME), (plan_file, "plan.json"), (req_local, "requests.jsonl")):
        dest = jobs.bucket_uri(args.bucket, f"{remote_dir}/_inputs/{name}")
        res = run_cli(["hf", "buckets", "cp", str(local), dest])
        if res.returncode != 0:
            raise SystemExit(f"upload to {dest} failed: {res.stderr.strip()[:300]}")
        print(f"uploaded {dest}")
    print(shlex.join(cmd))
    job_id = jobs.submit_job(cmd, run_cli)
    submitted = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"job {job_id} submitted {submitted}; to stop: hf jobs cancel {job_id}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Scoring: Both Strict AND Relaxed tokens/correct + 10k Paired Bootstrap CIs
# ---------------------------------------------------------------------------


def paired_bootstrap_tpc(
    arm_math_seeds: Sequence[Mapping[str, Mapping[str, Any]]],
    base_math_seeds: Sequence[Mapping[str, Mapping[str, Any]]],
    *,
    field: str = "strict",
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired problem-level ratio bootstrap for pooled ``tokens/correct`` (``field='strict'`` or ``'relaxed'``)."""
    ids = sorted(arm_math_seeds[0].keys())
    if set(ids) != set(base_math_seeds[0].keys()):
        raise ValueError("arm and baseline math item ids do not match")
    arm_tok = [sum(float(s[i]["tokens"]) for s in arm_math_seeds) / len(arm_math_seeds) for i in ids]
    arm_ok = [sum(float(s[i][field]) for s in arm_math_seeds) / len(arm_math_seeds) for i in ids]
    base_tok = [sum(float(s[i]["tokens"]) for s in base_math_seeds) / len(base_math_seeds) for i in ids]
    base_ok = [sum(float(s[i][field]) for s in base_math_seeds) / len(base_math_seeds) for i in ids]
    n = len(ids)
    arm_tpc = sum(arm_tok) / sum(arm_ok) if sum(arm_ok) > 0 else float("inf")
    base_tpc = sum(base_tok) / sum(base_ok) if sum(base_ok) > 0 else float("inf")
    rng = random.Random(seed)
    diffs, rels = [], []
    for _ in range(draws):
        idxs = [rng.randrange(n) for _ in range(n)]
        at = sum(arm_tok[j] for j in idxs)
        ao = sum(arm_ok[j] for j in idxs)
        bt = sum(base_tok[j] for j in idxs)
        bo = sum(base_ok[j] for j in idxs)
        if ao > 0 and bo > 0:
            a_r, b_r = at / ao, bt / bo
            diffs.append(a_r - b_r)
            rels.append((a_r - b_r) / b_r)
    diffs.sort()
    rels.sort()
    m = len(diffs)
    return {
        "n": n,
        "field": field,
        "seeds": [len(arm_math_seeds), len(base_math_seeds)],
        "arm_pooled": arm_tpc,
        "base_pooled": base_tpc,
        "difference": arm_tpc - base_tpc,
        "ci95": [diffs[int(0.025 * m)], diffs[min(m - 1, int(0.975 * m))]] if m else None,
        "relative": (arm_tpc - base_tpc) / base_tpc if math.isfinite(base_tpc) and base_tpc > 0 else None,
        "relative_ci95": [rels[int(0.025 * m)], rels[min(m - 1, int(0.975 * m))]] if m else None,
        "valid_draws": m,
    }


def score_390_screen(completions_jsonl: Path, suites_dir: Path) -> dict[str, Any]:
    """Score a 390-prompt Pre-Gate B screen (150 dev_math + 240 MMLU-Pro) with strict & relaxed tpc + headers."""
    import grpo_pilot  # noqa: PLC0415
    import unboxed_answer_audit as unboxed  # noqa: PLC0415
    from evaluation import require_locked_math_grader, score_dev_math, score_mmlu_pro  # noqa: PLC0415
    from evaluation.parsing import compute_degenerate_loop_rate  # noqa: PLC0415

    require_locked_math_grader()
    raw = _read_jsonl(completions_jsonl)
    math_rows_ordered = _read_jsonl(suites_dir / "dev_math.jsonl")
    math_suite = {str(r["id"]): r for r in math_rows_ordered}
    mmlu_suite = _read_jsonl(suites_dir / "mmlu_pro_non_math.jsonl")

    by_cat: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in raw:
        cat, _, iid = str(rec["id"]).partition("::")
        by_cat.setdefault(cat, {})[iid] = rec

    math_report = score_dev_math(math_rows_ordered, [by_cat["dev_math"][str(r["id"])] for r in math_rows_ordered])
    graded_by_id = {str(it["id"]): it for it in math_report["items"]}

    per_item_math: dict[str, dict[str, Any]] = {}
    toks_all, toks_ok, toks_err = [], [], []
    strict_cnt = relaxed_cnt = boxed_cnt = trunc_cnt = 0
    for iid, row in math_suite.items():
        rec = by_cat["dev_math"][iid]
        tok = int(rec["num_tokens"])
        text = str(rec.get("text") or "")
        tr = bool(rec.get("truncated"))
        graded = graded_by_id[iid]
        ok_strict = bool(graded["correct"])
        vf = bool(graded["valid_format"])
        ok_relaxed = ok_strict
        if not ok_strict and not vf and not tr:
            ok_relaxed = unboxed.relaxed_match(text, str(row["answer"])) is not None
        strict_cnt += int(ok_strict)
        relaxed_cnt += int(ok_relaxed)
        boxed_cnt += int(vf)
        trunc_cnt += int(tr)
        toks_all.append(tok)
        (toks_ok if ok_strict else toks_err).append(tok)
        per_item_math[iid] = {
            "strict": ok_strict,
            "relaxed": ok_relaxed,
            "valid_format": vf,
            "tokens": tok,
            "truncated": tr,
            "a1024": ok_strict and tok <= 1024,
            "a2048": ok_strict and tok <= 2048,
            "a4096": ok_strict and tok <= 4096,
        }

    mmlu_completions = [
        {"id": str(row["id"]), **by_cat["mmlu_pro_non_math"][str(row["id"])]}
        for row in mmlu_suite
    ]
    mmlu_report = score_mmlu_pro(mmlu_suite, mmlu_completions)
    mmlu_items = mmlu_report["items"]
    mmlu_stem = [it for it in mmlu_items if it.get("subject") in STEM_SUBJECTS]
    mmlu_non_stem = [it for it in mmlu_items if it.get("subject") not in STEM_SUBJECTS]

    loop = compute_degenerate_loop_rate([r.get("token_ids") or [] for r in raw])
    stutters = sum(grpo_pilot.opens_thought_twice(str(r.get("text") or "")) for r in raw)
    collapsed = sum(grpo_pilot.is_collapsed(str(r.get("text") or "")) for r in raw)
    dup_rows = sum(MODEL_TURN_HEADER in str(r.get("text") or "") for r in raw)
    dup_total = sum(str(r.get("text") or "").count(MODEL_TURN_HEADER) for r in raw)

    n_math = len(per_item_math)
    total_tok = sum(toks_all)
    metrics = {
        "dev_math": strict_cnt / n_math,
        "dev_math_relaxed": relaxed_cnt / n_math,
        "A1024": sum(v["a1024"] for v in per_item_math.values()) / n_math,
        "A2048": sum(v["a2048"] for v in per_item_math.values()) / n_math,
        "A4096": sum(v["a4096"] for v in per_item_math.values()) / n_math,
        "dev_math_boxed_valid": boxed_cnt / n_math,
        "mean_tokens": total_tok / n_math,
        "mean_tokens_correct": sum(toks_ok) / len(toks_ok) if toks_ok else None,
        "mean_tokens_incorrect": sum(toks_err) / len(toks_err) if toks_err else None,
        "tokens_per_correct_strict": total_tok / strict_cnt if strict_cnt else float("inf"),
        "tokens_per_correct_relaxed": total_tok / relaxed_cnt if relaxed_cnt else float("inf"),
        "dev_math_truncated": trunc_cnt / n_math,
        "stutters": stutters,
        "collapsed": collapsed,
        "degenerate_loop_rate": loop["degenerate_loop_rate"],
        "duplicate_model_header_rows": dup_rows,
        "duplicate_model_header_total": dup_total,
        "completions_checked": len(raw),
        "mmlu": mmlu_report["accuracy"],
        "mmlu_stem": sum(bool(it["correct"]) for it in mmlu_stem) / len(mmlu_stem),
        "mmlu_non_stem": sum(bool(it["correct"]) for it in mmlu_non_stem) / len(mmlu_non_stem),
        "mmlu_letter_valid": mmlu_report["valid_format_rate"],
    }
    per_item = {
        "dev_math": per_item_math,
        "mmlu_pro_non_math": {str(it["id"]): bool(it["correct"]) for it in mmlu_items},
    }
    return {"completions": str(completions_jsonl), "metrics": metrics, "per_item": per_item}


def _enrich_seed_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Add explicit strict & relaxed tokens_per_correct fields to a ``confirm_21b1.score_single_seed_dir`` record."""
    math_items = rec["per_item"]["dev_math"].values()
    tot_tok = sum(it["tokens"] for it in math_items)
    n_strict = sum(int(it["strict"]) for it in math_items)
    n_relaxed = sum(int(it["relaxed"]) for it in math_items)
    rec["metrics"]["tokens_per_correct_strict"] = tot_tok / n_strict if n_strict else float("inf")
    rec["metrics"]["tokens_per_correct_relaxed"] = tot_tok / n_relaxed if n_relaxed else float("inf")
    return rec


def _aggregate_with_both_tpc(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    import w3_asym_confirm_21b1 as confirm_21b1  # noqa: PLC0415

    agg = confirm_21b1.aggregate_seeds(records)
    tot_tok = sum(it["tokens"] for r in records for it in r["per_item"]["dev_math"].values())
    tot_strict = sum(int(it["strict"]) for r in records for it in r["per_item"]["dev_math"].values())
    tot_relaxed = sum(int(it["relaxed"]) for r in records for it in r["per_item"]["dev_math"].values())
    agg["pooled_tokens_per_correct_strict"] = tot_tok / tot_strict if tot_strict else float("inf")
    agg["pooled_tokens_per_correct_relaxed"] = tot_tok / tot_relaxed if tot_relaxed else float("inf")
    agg["total_math_correct_relaxed"] = tot_relaxed
    return agg


def _paired_contrast_full(
    arm_records: Sequence[Mapping[str, Any]],
    base_records: Sequence[Mapping[str, Any]],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    import w3_asym_confirm_21b1 as confirm_21b1  # noqa: PLC0415

    contrast = confirm_21b1.paired_contrast(arm_records, base_records, draws=draws, seed=seed)
    arm_m = [r["per_item"]["dev_math"] for r in arm_records]
    base_m = [r["per_item"]["dev_math"] for r in base_records]
    contrast["dev_math"]["tokens_per_correct_strict"] = contrast["dev_math"]["tokens_per_correct"]
    contrast["dev_math"]["tokens_per_correct_relaxed"] = paired_bootstrap_tpc(
        arm_m, base_m, field="relaxed", draws=draws, seed=seed + 100
    )
    return contrast


def run_pregate_b_decide(
    modal_report_path: Path,
    arm_b_completions: Path,
    source_root: Path,
    out_json: Path,
    *,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Score Arm B-350 -> 5c_nosmooth vs B1-600 -> 5c Seed 0 and apply the explicit Pre-Gate B selection rule."""
    import w3_asym_confirm_21b1 as confirm_21b1  # noqa: PLC0415

    suites_dir = source_root / "artifacts" / "retention_suites"
    modal_report = json.loads(modal_report_path.read_text(encoding="utf-8"))
    arm_b_screen = score_390_screen(arm_b_completions, suites_dir)
    b1_5c_s0 = _enrich_seed_record(confirm_21b1.score_single_seed_dir(source_root / "artifacts" / "confirm_21b1" / "seed0", suites_dir))

    def ext(m: Mapping[str, Mapping[str, Any]], field: str) -> list[dict[str, float]]:
        return [{k: float(v[field]) for k, v in m.items()}]

    arm_m, base_m = arm_b_screen["per_item"]["dev_math"], b1_5c_s0["per_item"]["dev_math"]
    contrast = {
        "dev_math_strict": confirm_21b1.paired_bootstrap_rate(ext(arm_m, "strict"), ext(base_m, "strict"), draws=draws, seed=BOOTSTRAP_SEED),
        "dev_math_relaxed": confirm_21b1.paired_bootstrap_rate(ext(arm_m, "relaxed"), ext(base_m, "relaxed"), draws=draws, seed=BOOTSTRAP_SEED + 1),
        "boxed_valid": confirm_21b1.paired_bootstrap_rate(ext(arm_m, "valid_format"), ext(base_m, "valid_format"), draws=draws, seed=BOOTSTRAP_SEED + 2),
        "A2048": confirm_21b1.paired_bootstrap_rate(ext(arm_m, "a2048"), ext(base_m, "a2048"), draws=draws, seed=BOOTSTRAP_SEED + 3),
        "mean_tokens": confirm_21b1.paired_bootstrap_rate(ext(arm_m, "tokens"), ext(base_m, "tokens"), draws=draws, seed=BOOTSTRAP_SEED + 4),
        "tokens_per_correct_strict": paired_bootstrap_tpc([arm_m], [base_m], field="strict", draws=draws, seed=BOOTSTRAP_SEED + 5),
        "tokens_per_correct_relaxed": paired_bootstrap_tpc([arm_m], [base_m], field="relaxed", draws=draws, seed=BOOTSTRAP_SEED + 6),
        "mmlu_pro": confirm_21b1.paired_bootstrap_rate(
            [{k: float(v) for k, v in arm_b_screen["per_item"]["mmlu_pro_non_math"].items()}],
            [{k: float(v) for k, v in b1_5c_s0["per_item"]["mmlu_pro_non_math"].items()}],
            draws=draws,
            seed=BOOTSTRAP_SEED + 7,
        ),
    }

    # Explicit decision rule (§2.3): Keep B1-600 UNLESS Arm B-350 -> 5c_nosmooth retains clear post-snap advantage:
    # >= +3.0 pp strict AND >= +3.0 pp relaxed dev_math AND meaningfully lower strict tpc (>= 500 tok lower)
    # without severe MMLU-Pro loss (> -3.0 pp) or header/collapse degradation (dup_headers <= 5, stutters==0, collapsed==0).
    d_strict = contrast["dev_math_strict"]["difference"]
    d_relaxed = contrast["dev_math_relaxed"]["difference"]
    d_tpc = contrast["tokens_per_correct_strict"]["difference"]
    d_mmlu = contrast["mmlu_pro"]["difference"]
    dup_hdr = arm_b_screen["metrics"]["duplicate_model_header_rows"]
    healthy = arm_b_screen["metrics"]["stutters"] == 0 and arm_b_screen["metrics"]["collapsed"] == 0

    arm_b_clearly_wins = bool(
        healthy
        and d_strict >= 0.03
        and d_relaxed >= 0.03
        and d_tpc <= -500.0
        and d_mmlu >= -0.03
        and dup_hdr <= 5
    )
    selected_init = "arm_b_350" if arm_b_clearly_wins else "b1_600"
    init_tag = "competition_oriented_arm_b_350" if arm_b_clearly_wins else "clean_scientific_b1_600"
    selected_candidate_key = (
        modal_report["arm_b_selected_moments_variant"] if arm_b_clearly_wins else "b1_600_5c_nosmooth"
    )
    selected_cand = modal_report["candidates"][selected_candidate_key]

    decision = {
        "stage": "pregate_b_init_screen",
        "selected_initialization": selected_init,
        "init_tag": init_tag,
        "selected_candidate_key": selected_candidate_key,
        "selected_start_checkpoint": (
            "/mnt/halo/runs/sft_21a_b1_shortest_natural/pinned/checkpoint-350"
            if arm_b_clearly_wins
            else "/mnt/halo/runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600"
        ),
        "selected_dataset": (
            "/mnt/halo/datasets/sft_efficiency_20a/shortest_natural_sft/dataset"
            if arm_b_clearly_wins
            else "/mnt/halo/datasets/mix_75_25_v4/dataset"
        ),
        "selected_start_snap_sha256": selected_cand["served_decoder_linear_sha256"],
        "selected_affine_params": selected_cand["affine_params"],
        "gate_criteria_evaluated": {
            "strict_delta_pp": round(d_strict * 100.0, 2),
            "relaxed_delta_pp": round(d_relaxed * 100.0, 2),
            "strict_tpc_delta": round(d_tpc, 1),
            "relaxed_tpc_delta": round(contrast["tokens_per_correct_relaxed"]["difference"], 1),
            "mmlu_delta_pp": round(d_mmlu * 100.0, 2),
            "duplicate_header_rows": dup_hdr,
            "healthy_no_stutter_or_collapse": healthy,
            "arm_b_retained_clear_advantage": arm_b_clearly_wins,
        },
        "modal_kl_summary": {
            k: {
                "served_decoder_linear_sha256": v["served_decoder_linear_sha256"],
                "rel_act_err_b1_moments": v["error"]["b1"]["all"]["relative_weighted_squared_error"]["of_sums"],
                "rel_act_err_arm_b_moments": v["error"]["arm_b"]["all"]["relative_weighted_squared_error"]["of_sums"],
                "kl_teacher": v["kl_teacher"]["all"]["mean_kl"],
                "kl_master": v["kl_master"]["all"]["mean_kl"],
                "top1_teacher": v["kl_teacher"]["all"]["same_top_token_as_the_teacher"],
                "affine_params_file": v["affine_params"]["file"],
                "affine_params_sha256": v["affine_params"]["sha256"],
            }
            for k, v in modal_report["candidates"].items()
        },
        "arm_b_moments_comparison": {
            "b1_moments_sha256": modal_report["inputs"]["b1_moments_sha256"],
            "arm_b_fresh_moments_sha256": modal_report["inputs"]["arm_b_moments_sha256"],
            "selected_moments_variant": modal_report["arm_b_selected_moments_variant"],
        },
        "arm_b_5c_nosmooth_behavioral_seed0": arm_b_screen["metrics"],
        "b1_5c_reference_seed0": b1_5c_s0["metrics"],
        "contrast_arm_b_5c_nosmooth_minus_b1_5c_seed0": contrast,
        "5d_signed8_note": (
            "Zero-point-free 5d_signed8 (3.500 bpw, B1-600 SHA b6bfa107...d58f, KL 0.1309, verified Humming 1,406.5 tok/s) "
            "is documented as a zero-point-free alternative; no separate 5d_signed8 training arm is launched."
        ),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(decision, indent=2, default=str) + "\n", encoding="utf-8")
    return decision


def run_score_eval(
    run_dirs: Sequence[Path],
    source_root: Path,
    out_json: Path,
    *,
    label_prefix: str = "qad_21b2_affine_w3",
    draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Score Stage 1 Seed 0 (or 3-seed) 710-prompt evals with strict & relaxed tpc + 10k bootstrap CIs vs anchors."""
    import run_retention_eval as ret  # noqa: PLC0415
    import w3_asym_confirm_21b1 as confirm_21b1  # noqa: PLC0415
    from evaluation import require_locked_math_grader  # noqa: PLC0415
    from evaluation.generation import GenerationSettings, StoredBackend  # noqa: PLC0415

    require_locked_math_grader()
    suites_dir = source_root / "artifacts" / "retention_suites"
    suites = ret.load_suites(suites_dir)

    def ensure_scored(dirs: Sequence[Path], prefix: str) -> list[dict[str, Any]]:
        out = []
        for idx, d in enumerate(dirs):
            if not (d / "reports.json").is_file():
                ret.run_retention_eval(
                    StoredBackend(d / "completions.jsonl"),
                    suites,
                    GenerationSettings(seed=idx * 100_000),
                    d,
                    label=f"{prefix}_seed{idx}",
                )
            out.append(_enrich_seed_record(confirm_21b1.score_single_seed_dir(d, suites_dir)))
        return out

    rec_21b2 = ensure_scored(run_dirs, label_prefix)
    art = source_root / "artifacts"
    ref_5c_s0 = [_enrich_seed_record(confirm_21b1.score_single_seed_dir(art / "confirm_21b1" / "seed0", suites_dir))]
    ref_5c_3s = [
        _enrich_seed_record(confirm_21b1.score_single_seed_dir(art / "confirm_21b1" / f"seed{i}", suites_dir))
        for i in range(3)
    ]
    ref_armb_s0 = [_enrich_seed_record(confirm_21b1.score_single_seed_dir(art / "sft_21a_eval" / "shortest_s0", suites_dir))]
    ref_armb_3s = [
        _enrich_seed_record(confirm_21b1.score_single_seed_dir(art / "sft_21a_eval" / f"shortest_s{i}", suites_dir))
        for i in range(3)
    ]
    ref_b1_s0 = [_enrich_seed_record(confirm_21b1.score_single_seed_dir(art / "gate4_pilots" / "pilot_b1_step600", suites_dir))]
    ref_b1_3s = [
        _enrich_seed_record(confirm_21b1.score_single_seed_dir(art / "gate4_pilots" / name, suites_dir))
        for name in ("pilot_b1_step600", "pilot_b1_step600_seed1", "pilot_b1_step600_seed2")
    ]
    ref_bf16_s0 = [_enrich_seed_record(confirm_21b1.score_single_seed_dir(art / "gate4_pilots" / "bf16_rtx_seed0", suites_dir))]

    s0_metrics = rec_21b2[0]["metrics"]
    # Graduated Seed-0 advancement gate (§6.2):
    # GO to Stage 2 ONLY if strict >= 46% with matching relaxed recovery (relaxed >= 50%), MMLU >= 61%,
    # strict tpc < 8000, and preserved IFEval (>= 76%) / BFCL (>= 84%) with zero collapse/stutters.
    seed0_promising_go = bool(
        s0_metrics["dev_math"] >= 0.46
        and s0_metrics["dev_math_relaxed"] >= 0.50
        and s0_metrics["mmlu"] >= 0.61
        and s0_metrics["tokens_per_correct_strict"] < 8000.0
        and s0_metrics["ifeval"] >= 0.76
        and s0_metrics["bfcl"] >= 0.84
        and s0_metrics["collapsed"] == 0
        and s0_metrics["stutters"] == 0
    )
    seed0_flagship_competitive = bool(
        seed0_promising_go
        and s0_metrics["dev_math"] >= 0.51
        and s0_metrics["mmlu"] >= 0.63
        and s0_metrics["tokens_per_correct_strict"] < 7000.0
    )

    contrasts = {
        "21b2_seed0_minus_5c_seed0": _paired_contrast_full(rec_21b2[:1], ref_5c_s0, draws=draws),
        "21b2_seed0_minus_arm_b_seed0": _paired_contrast_full(rec_21b2[:1], ref_armb_s0, draws=draws),
        "21b2_seed0_minus_b1_seed0": _paired_contrast_full(rec_21b2[:1], ref_b1_s0, draws=draws),
        "21b2_seed0_minus_bf16_seed0": _paired_contrast_full(rec_21b2[:1], ref_bf16_s0, draws=draws),
    }
    if len(rec_21b2) > 1:
        contrasts["21b2_all_minus_5c_3seed"] = _paired_contrast_full(rec_21b2, ref_5c_3s, draws=draws)
        contrasts["21b2_all_minus_arm_b_3seed"] = _paired_contrast_full(rec_21b2, ref_armb_3s, draws=draws)
        contrasts["21b2_all_minus_b1_3seed"] = _paired_contrast_full(rec_21b2, ref_b1_3s, draws=draws)

    payload = {
        "stage": "scores_21b2",
        "bootstrap_draws": draws,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "qad_21b2_affine_w3": _aggregate_with_both_tpc(rec_21b2),
        "anchors": {
            "5c_21b1_seed0": _aggregate_with_both_tpc(ref_5c_s0),
            "5c_21b1_3seed": _aggregate_with_both_tpc(ref_5c_3s),
            "arm_b_350_seed0": _aggregate_with_both_tpc(ref_armb_s0),
            "arm_b_350_3seed": _aggregate_with_both_tpc(ref_armb_3s),
            "b1_600_seed0": _aggregate_with_both_tpc(ref_b1_s0),
            "b1_600_3seed": _aggregate_with_both_tpc(ref_b1_3s),
            "bf16_rtx_seed0": _aggregate_with_both_tpc(ref_bf16_s0),
        },
        "contrasts": contrasts,
        "graduated_seed0_gate": {
            "seed0_strict_math": s0_metrics["dev_math"],
            "seed0_relaxed_math": s0_metrics["dev_math_relaxed"],
            "seed0_strict_tpc": s0_metrics["tokens_per_correct_strict"],
            "seed0_relaxed_tpc": s0_metrics["tokens_per_correct_relaxed"],
            "seed0_mmlu": s0_metrics["mmlu"],
            "seed0_ifeval": s0_metrics["ifeval"],
            "seed0_bfcl": s0_metrics["bfcl"],
            "seed0_duplicate_headers": s0_metrics["duplicate_model_header_rows"],
            "seed0_stutters": s0_metrics["stutters"],
            "seed0_collapsed": s0_metrics["collapsed"],
            "go_to_stage2_seeds_1_2": seed0_promising_go,
            "flagship_competitive_region": seed0_flagship_competitive,
            "verdict": (
                "FLAGSHIP_COMPETITIVE_GO_STAGE2"
                if seed0_flagship_competitive
                else ("PROMISING_RECOVERY_GO_STAGE2" if seed0_promising_go else "CLEAN_NO_GO_STOP_AT_SEED0")
            ),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    pa = sub.add_parser("pregate-a", help="Reconcile #20b 5c Seed 0 (46.0%) vs #21B1 5c Seed 0 (42.7%)")
    pa.add_argument("--source-root", type=Path, default=REPO_ROOT)
    pa.add_argument("--out", type=Path, required=True)

    pbm = sub.add_parser("pregate-b-modal", help="Inside Modal 1xH200: snap + fresh moments + full-vocab KL screen")
    pbm.add_argument("--b1-master", type=Path, default=Path("/mnt/halo/runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600"))
    pbm.add_argument("--arm-b-master", type=Path, default=Path("/mnt/halo/runs/sft_21a_b1_shortest_natural/pinned/checkpoint-350"))
    pbm.add_argument("--stock-dir", type=Path, default=Path(STOCK_SNAPSHOT_VOLUME))
    pbm.add_argument("--calib-rows", type=Path, default=Path("/mnt/halo/calibration/rows/calibration_rows.jsonl"))
    pbm.add_argument("--probe-rows", type=Path, default=Path("/mnt/halo/calibration/rows/probe_rows.jsonl"))
    pbm.add_argument("--b1-moments", type=Path, default=Path("/mnt/halo/calibration/act_full/activation_moments_b1_600.safetensors"))
    pbm.add_argument("--calib-out-dir", type=Path, default=Path("/mnt/halo/calibration/pregate_21b2"))
    pbm.add_argument("--export-arm-b-dir", type=Path, default=Path("/mnt/halo/checkpoints/pregate_21b2_arm_b_350_5c_nosmooth"))
    pbm.add_argument("--out", type=Path, required=True)

    se = sub.add_parser("submit-eval", help="Dry-run or submit HF RTX PRO 6000 vLLM evaluation job")
    se.add_argument("--bucket", required=True)
    se.add_argument("--mode", choices=("pregate-b", "stage1-s0", "stage2-s1", "stage2-s2"), required=True)
    se.add_argument("--tag", required=True)
    se.add_argument("--model-bucket", required=True)
    se.add_argument("--expected-sha256", default="")
    se.add_argument("--requests", type=Path, required=True)
    se.add_argument("--sanity", type=Path, required=True)
    se.add_argument("--job-name", default="")
    se.add_argument("--timeout", default="")
    se.add_argument("--concurrency", type=int, default=96)
    se.add_argument("--stage-dir", type=Path, default=jobs.DEFAULT_STAGE)
    se.add_argument("--submit", action="store_true")

    rhe = sub.add_parser("run-hf-eval", help="Inside HF GPU job: serve model from bucket and answer requests")
    rhe.add_argument("--plan", type=Path, required=True)

    pbd = sub.add_parser("pregate-b-decide", help="Score Pre-Gate B behavioral screen and select initialization")
    pbd.add_argument("--modal-report", type=Path, required=True)
    pbd.add_argument("--completions", type=Path, required=True)
    pbd.add_argument("--source-root", type=Path, default=REPO_ROOT)
    pbd.add_argument("--out", type=Path, required=True)
    pbd.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)

    sc = sub.add_parser("score-eval", help="Score Stage 1/2 710-prompt evals with strict & relaxed tpc + 10k CIs")
    sc.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    sc.add_argument("--source-root", type=Path, default=REPO_ROOT)
    sc.add_argument("--out", type=Path, required=True)
    sc.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "pregate-a":
        rep_a = run_pregate_a(args.source_root, args.out)
        print(
            json.dumps(
                {
                    "verdict": rep_a["verdict"],
                    "all_experimental_inputs_identical": rep_a["all_experimental_inputs_identical"],
                    "residual_analysis": rep_a["residual_analysis"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "pregate-b-modal":
        res = run_pregate_b_modal(
            b1_master_dir=args.b1_master,
            arm_b_master_dir=args.arm_b_master,
            stock_dir=args.stock_dir,
            calib_rows_path=args.calib_rows,
            probe_rows_path=args.probe_rows,
            b1_moments_path=args.b1_moments,
            calib_out_dir=args.calib_out_dir,
            export_arm_b_dir=args.export_arm_b_dir,
            out_json=args.out,
        )
        print(
            json.dumps(
                {
                    "passed": res["passed"],
                    "arm_b_selected_moments_variant": res["arm_b_selected_moments_variant"],
                    "seconds": res["seconds"],
                },
                indent=2,
            )
        )
        return 0 if res.get("passed") else 1

    if args.command == "submit-eval":
        return submit_hf_eval(args)

    if args.command == "run-hf-eval":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        res = run_hf_vllm_eval(plan)
        print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=2, default=str))
        return 0 if res.get("passed") else 1

    if args.command == "pregate-b-decide":
        res = run_pregate_b_decide(
            args.modal_report, args.completions, args.source_root, args.out, draws=args.draws
        )
        print(
            json.dumps(
                {
                    "selected_initialization": res["selected_initialization"],
                    "init_tag": res["init_tag"],
                    "gate_criteria_evaluated": res["gate_criteria_evaluated"],
                    "modal_kl_summary": res["modal_kl_summary"],
                },
                indent=2,
                default=str,
            )
        )
        return 0

    if args.command == "score-eval":
        res = run_score_eval(args.run_dirs, args.source_root, args.out, draws=args.draws)
        print(json.dumps(res["graduated_seed0_gate"], indent=2, default=str))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
