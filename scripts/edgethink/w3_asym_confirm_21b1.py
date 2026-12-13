"""Prompt 21B Phase B1: three-seed behavioral confirmation of asymmetric uniform-W3 candidate 5c (NO training).

    python scripts/edgethink/w3_asym_confirm_21b1.py submit --bucket johannn05/edgethink-runs          # dry run
    python scripts/edgethink/w3_asym_confirm_21b1.py submit --bucket johannn05/edgethink-runs --submit
    python scripts/edgethink/w3_asym_confirm_21b1.py score --in-dir artifacts/confirm_21b1 --out logs/21b1/scores_21b1.json

Inside one bounded HF RTX PRO 6000 job (``edgethink-21b1-confirm``, ``--timeout 38m``):
1. ``prep-and-ablate`` (clean subprocess so PyTorch GPU memory exits before vLLM starts): fetches stock Gemma 4 E4B,
   staged immutable B1 step-600 master (``tmp_21b1/b1_step600_master``), and B1 activation moments; verifies exact
   SHA-256 digests; reconstructs exact #20b ``5c`` (``affine8_int3_iter`` + smoothing, B1 moments, 3.59375 nominal bpw)
   into ``/tmp/confirm_21b1/5c`` and asserts ``served_decoder_linear_sha256 == 04cf0810...83ee5`` and 258/258 layers
   on grid; runs the ~90 s full-vocabulary KL ablation for ``5c_nosmooth`` (3.59375 bpw) and ``5d_signed8`` (3.500 bpw)
   on ``probe_rows.jsonl`` and frees source snapshots.
2. ``run``: serves ``/tmp/confirm_21b1/5c`` ONCE under unmodified ``vllm-0.32.0-1.3.0`` and answers all three frozen
   710-prompt development suites (seed 0, seed +100,000, seed +200,000) sequentially, deleting ``/tmp/confirm_21b1`` in
   ``finally``.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import torch
import transformers
from torch import Tensor

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import hf_jobs_probe_sync as jobs  # noqa: E402
import hf_jobs_snap_sweep as sweep  # noqa: E402
import hf_jobs_vllm as vllm_jobs  # noqa: E402
import modal_train_eval as modal_eval  # noqa: E402
import three_way_scorer as scorer  # noqa: E402
import w3_rep_screen as rep  # noqa: E402
from quantization.fixed_clip import stored_snap_sha256  # noqa: E402
from quantization.w3_representations import PHYSICAL_STORAGE, SIMULATED_STORAGE_BPW  # noqa: E402

REMOTE_ROOT = "confirm_21b1"
TEMP_MASTER_BUCKET_PATH = "tmp_21b1/b1_step600_master"
B1_MOMENTS_BUCKET_PATH = f"{rep.REMOTE_ROOT}/stage1/{rep.B1_MOMENTS_NAME}"
JOB_NAME = "edgethink-21b1-confirm"
FLAVOR = "rtx-pro-6000"
TIMEOUT = "38m"
WORK_DIR = "/tmp/confirm_21b1_work"
SOURCE_ROOT = "/tmp/confirm_21b1_sources"
CANDIDATE_5C_DIR = "/tmp/confirm_21b1/5c"
OUTPUT_MOUNT = jobs.OUTPUT_MOUNT
REMOTE_REPO = jobs.REMOTE_REPO

EXPECTED_B1_MASTER_SHA256 = "533a361a3fdf6da10b0c68c474177a74a096cd23716a6839657c83d2da9e914d"
EXPECTED_B1_MOMENTS_SHA256 = "1cf0ee86c2cb5527bd2e55fdbe38e60793c97c43b14adb521df14912e723f19a"
EXPECTED_5C_SERVED_SHA256 = "04cf081055fda1ecc587c951f825ec31b7857d69e6e32a14f7e6039d96f83ee5"
EXPECTED_LAYERS = 258
SEED_LABELS = ("seed0", "seed1", "seed2")
DEFAULT_REQUEST_FILES = {
    "seed0": REPO_ROOT / "artifacts" / "generation" / "retention" / "requests.jsonl",
    "seed1": REPO_ROOT / "artifacts" / "generation" / "retention_seed1" / "requests.jsonl",
    "seed2": REPO_ROOT / "artifacts" / "generation" / "retention_seed2" / "requests.jsonl",
}
DEFAULT_PROBE_ROWS = REPO_ROOT / "artifacts" / "act_calibration" / "rows" / "probe_rows.jsonl"
DEFAULT_SANITY = REPO_ROOT / "artifacts" / "generation" / "sanity.json"
EXPECTED_SUITE_COUNTS = {"dev_math": 150, "ifeval": 160, "mmlu_pro_non_math": 240, "bfcl_tool_use": 160}
STEM_SUBJECTS = ("engineering", "chemistry", "physics")
BUDGETS = (1024, 2048, 4096)
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261205
MODEL_TURN_HEADER = "<|turn>model\n"
JOB_FILES = (
    "scripts/edgethink/w3_asym_confirm_21b1.py",
    "scripts/edgethink/w3_rep_screen.py",
    "scripts/edgethink/three_way_scorer.py",
    "scripts/edgethink/teacher_kl_probe.py",
    "scripts/edgethink/modal_train_eval.py",
    "scripts/edgethink/export_w3_ptq.py",
    "scripts/edgethink/hf_jobs_snap_sweep.py",
    "scripts/edgethink/hf_jobs_vllm.py",
    "scripts/edgethink/hf_jobs_probe_sync.py",
    "quantization/w3_representations.py",
)
PRECISION_DISCLOSURE = {
    "candidate": "5c",
    "starting_master": "runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600 (inherits B1 recovery training; not stock PTQ)",
    "numerical_code_bpw": 3.0,
    "levels": 8,
    "codebook": "{0, 1, 2, 3, 4, 5, 6, 7}",
    "group_size": 32,
    "zero_point": "int3",
    "nominal_metadata_adjusted_bpw": 3.59375,
    "simulated_storage_bpw": SIMULATED_STORAGE_BPW,
    "physical_storage": PHYSICAL_STORAGE,
}


def spec_5c() -> dict[str, Any]:
    """Exact #20b candidate 5c: B1-600 master, 8-level affine int3 ZP iterated, smoothing=True, B1 moments."""
    return rep._candidate(
        "5c",
        "B1-600 master, affine8_int3_iter + smoothing, B1 moments",
        "b1_uniform_w3",
        base="b1_600",
        masters={"b1_600": 1.0},
        moments="b1",
        representation="affine8_int3_iter",
        smoothing=True,
    )


def spec_5c_nosmooth() -> dict[str, Any]:
    """Ablation: exact 5c without intra-MLP smoothing (3.59375 nominal bpw)."""
    return rep._candidate(
        "5c_nosmooth",
        "B1-600 master, affine8_int3_iter (no smoothing), B1 moments",
        "b1_uniform_w3",
        base="b1_600",
        masters={"b1_600": 1.0},
        moments="b1",
        representation="affine8_int3_iter",
        smoothing=False,
    )


def spec_5d_signed8() -> dict[str, Any]:
    """Ablation: B1-600 master on signed 8-level {-4..3} iterated grid (strict 3.500 nominal bpw, no ZP)."""
    return rep._candidate(
        "5d_signed8",
        "B1-600 master, signed8_iter {-4..3} (no ZP, no smoothing), B1 moments",
        "b1_uniform_w3",
        base="b1_600",
        masters={"b1_600": 1.0},
        moments="b1",
        representation="signed8_iter",
        smoothing=False,
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file_sha256(path: Path, expected: str, label: str) -> str:
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch at {path}: got {actual}, expected {expected}")
    return actual


def verify_5c_digest(actual: str, layers_on_grid: int, expected: str = EXPECTED_5C_SERVED_SHA256) -> None:
    """Mandatory hash gate before serving: abort immediately if 5c differs from #20b Stage 1."""
    if layers_on_grid != EXPECTED_LAYERS:
        raise ValueError(f"5c layers_on_grid is {layers_on_grid}, expected {EXPECTED_LAYERS}")
    if actual != expected:
        raise ValueError(
            f"5c served_decoder_linear_sha256 mismatch: got {actual}, expected {expected} (#20b Stage 1 exact match)"
        )


def build_plan(*, sanity: Sequence[Mapping[str, Any]] = (), concurrency: int = 96) -> dict[str, Any]:
    return {
        "remote_dir": REMOTE_ROOT,
        "stock": dict(rep.STOCK_SOURCE),
        "masters": {"b1_600": TEMP_MASTER_BUCKET_PATH},
        "stock_moments": rep.STOCK_MOMENTS,
        "b1_clip_factors": rep.B1_CLIP_FACTORS,
        "b1_moments": B1_MOMENTS_BUCKET_PATH,
        "expected_b1_master_sha256": EXPECTED_B1_MASTER_SHA256,
        "expected_b1_moments_sha256": EXPECTED_B1_MOMENTS_SHA256,
        "expected_5c_sha256": EXPECTED_5C_SERVED_SHA256,
        "probe_rows": f"{WORK_DIR}/probe_rows.jsonl",
        "requests": {label: f"{WORK_DIR}/requests_{label}.jsonl" for label in SEED_LABELS},
        "sanity": list(sanity),
        "concurrency": int(concurrency),
        "candidate_dir": CANDIDATE_5C_DIR,
    }


def prep_and_ablate(
    plan: Mapping[str, Any],
    *,
    output_mount: Path = Path(OUTPUT_MOUNT),
    work: Path = Path(WORK_DIR),
    source_root: Path = Path(SOURCE_ROOT),
    candidate_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Reconstruct and hash-verify 5c into ``candidate_dir``, then run the ~90 s KL check on 5c_nosmooth & 5d_signed8."""
    started = time.monotonic()
    remote = output_mount / plan["remote_dir"]
    remote.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    out_5c = Path(candidate_dir or plan["candidate_dir"])
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    modules = json.loads(rep.MODULE_MANIFEST.read_text(encoding="utf-8"))["modules"]
    report: dict[str, Any] = {
        "stage": "prep_and_ablate",
        "precision_disclosure": PRECISION_DISCLOSURE,
        "device": device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "passed": False,
        "ablations": {},
    }

    clock = time.monotonic()
    directories = {
        "stock": sweep.fetch_source("stock", plan["stock"], output_mount, source_root),
        "b1_600": sweep.fetch_source("b1_600", {"bucket_path": plan["masters"]["b1_600"]}, output_mount, source_root),
    }
    b1_master_sha = verify_file_sha256(
        directories["b1_600"] / "model.safetensors", plan["expected_b1_master_sha256"], "b1_600 model.safetensors"
    )
    b1_moments = work / rep.B1_MOMENTS_NAME
    shutil.copyfile(output_mount / vllm_jobs.check_bucket_path(plan["b1_moments"]), b1_moments)
    b1_moments_sha = verify_file_sha256(b1_moments, plan["expected_b1_moments_sha256"], "b1 activation moments")
    for key in ("stock_moments", "b1_clip_factors"):
        target = work / Path(plan[key]).name
        if not target.exists():
            shutil.copyfile(output_mount / vllm_jobs.check_bucket_path(plan[key]), target)
    context = rep.build_context(plan, directories, work, b1_moments, device)
    report["inputs"] = {
        "b1_master_sha256": b1_master_sha,
        "b1_moments_sha256": b1_moments_sha,
        "fetch_seconds": round(time.monotonic() - clock, 1),
    }

    # Step 1: Reconstruct exact 5c and enforce the mandatory SHA-256 hash gate.
    clock = time.monotonic()
    s5c = spec_5c()
    factors_5c, smooth_info = rep.choose_candidate_smoothing(s5c, context)
    weights_5c: dict[str, Tensor] = {}
    built_5c = rep.build_candidate(
        s5c, context, smoothing=factors_5c, sink=lambda key, tensor: weights_5c.__setitem__(key, tensor.cpu())
    )
    verify_5c_digest(built_5c["served_decoder_linear_sha256"], built_5c["layers_on_grid"], plan["expected_5c_sha256"])
    if out_5c.exists():
        shutil.rmtree(out_5c)
    written = rep.write_candidate_dir(directories["b1_600"], out_5c, weights_5c, directories["stock"])
    del weights_5c
    stored_sha = stored_snap_sha256(out_5c, context.targets)
    verify_5c_digest(stored_sha, built_5c["layers_on_grid"], plan["expected_5c_sha256"])
    report["candidate_5c"] = {
        "spec": s5c,
        "smoothing": smooth_info,
        "served_decoder_linear_sha256": built_5c["served_decoder_linear_sha256"],
        "stored_snap_sha256": stored_sha,
        "hash_gate_passed": True,
        "layers_on_grid": built_5c["layers_on_grid"],
        "layers": built_5c["layers"],
        "bpw": rep.candidate_bpw(s5c, modules),
        "error": built_5c["error"],
        "saturation": built_5c["saturation"],
        "checkpoint": written,
        "seconds": round(time.monotonic() - clock, 1),
    }
    print(f"5c hash gate PASSED: {stored_sha} ({built_5c['layers_on_grid']}/258 on grid) in {report['candidate_5c']['seconds']} s", flush=True)

    # Step 2: ~90 s ablation KL check on probe_rows.jsonl for 5c_nosmooth and 5d_signed8.
    kl_clock = time.monotonic()
    rows = scorer.read_rows(Path(plan["probe_rows"]))
    positions = [scorer.validate_row(row) for row in rows]
    tokens = [torch.tensor(row["input_ids"], dtype=torch.int64)[spans] for row, spans in zip(rows, positions)]
    groups = [str(row.get("group", "all")) for row in rows]
    holder = rep.ModelHolder(directories, device)

    stock_model = holder.ensure("stock")
    rep.build_candidate(rep._master_spec(rep._candidate("stock", "", "")), context, sink=rep.install_sink(stock_model))
    teacher_trace = rep.trace_loaded(stock_model, "teacher", rows, positions, device)

    b1_model = holder.ensure("b1_600")
    b1_master_spec = rep._master_spec(spec_5c_nosmooth())
    rep.build_candidate(b1_master_spec, context, sink=rep.install_sink(b1_model))
    b1_master_trace = rep.trace_loaded(b1_model, "master", rows, positions, device)
    report["b1_master_kl_from_teacher"] = rep.kl_summary(teacher_trace, b1_master_trace, tokens, groups)["all"]

    for ablation_spec in (spec_5c_nosmooth(), spec_5d_signed8()):
        t0 = time.monotonic()
        built = rep.build_candidate(ablation_spec, context, smoothing=None, sink=rep.install_sink(b1_model))
        if built["layers_on_grid"] != EXPECTED_LAYERS:
            raise ValueError(f"{ablation_spec['name']}: only {built['layers_on_grid']}/{EXPECTED_LAYERS} on grid")
        student_trace = rep.trace_loaded(b1_model, ablation_spec["name"], rows, positions, device)
        kl_t = rep.kl_summary(teacher_trace, student_trace, tokens, groups)
        kl_m = rep.kl_summary(b1_master_trace, student_trace, tokens, groups)
        del student_trace
        report["ablations"][ablation_spec["name"]] = {
            "spec": ablation_spec,
            "served_decoder_linear_sha256": built["served_decoder_linear_sha256"],
            "layers_on_grid": built["layers_on_grid"],
            "bpw": rep.candidate_bpw(ablation_spec, modules),
            "error": built["error"],
            "saturation": built["saturation"],
            "kl_teacher": kl_t,
            "kl_master": kl_m,
            "forward_check": None,
            "seconds": round(time.monotonic() - t0, 1),
        }
        print(
            f"ablation {ablation_spec['name']}: bpw={report['ablations'][ablation_spec['name']]['bpw']['packed_bpw']:.5f} "
            f"KL(pT||pQ)={kl_t['all']['mean_kl']:.4f} KL(pM_B1||pQ)={kl_m['all']['mean_kl']:.4f} "
            f"top1_T={kl_t['all']['same_top_token_as_the_teacher']:.4f} "
            f"sha={built['served_decoder_linear_sha256'][:16]} in {report['ablations'][ablation_spec['name']]['seconds']} s",
            flush=True,
        )
    report["ablation_total_seconds"] = round(time.monotonic() - kl_clock, 1)
    report["passed"] = True
    report["seconds"] = round(time.monotonic() - started, 1)
    rep.write_json(remote / "prep_and_ablation.json", report)
    return report


def serve_three_seeds(
    plan: Mapping[str, Any],
    *,
    output_mount: Path = Path(OUTPUT_MOUNT),
    work: Path = Path(WORK_DIR),
    source_root: Path = Path(SOURCE_ROOT),
    run_prep: Optional[Callable[[Path], int]] = None,
    serve_fn: Optional[Callable[[dict[str, Any], Path, Path], dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Run prep-and-ablate in a clean subprocess, then serve /tmp/confirm_21b1/5c ONCE for all 3 seeds."""
    started = time.monotonic()
    remote = output_mount / plan["remote_dir"]
    remote.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    candidate_dir = Path(plan["candidate_dir"])
    plan_file = work / "plan_runtime.json"
    plan_file.write_text(json.dumps(dict(plan), indent=2) + "\n", encoding="utf-8")
    summary: dict[str, Any] = {
        "stage": "confirm_21b1",
        "precision_disclosure": PRECISION_DISCLOSURE,
        "passed": False,
        "seeds": {},
        "tmp_cleaned": False,
    }
    try:
        if run_prep is None:
            prep_cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "prep-and-ablate", "--plan", str(plan_file)]
            prep_exit = subprocess.run(prep_cmd).returncode
        else:
            prep_exit = run_prep(plan_file)
        summary["prep_exit"] = prep_exit
        if prep_exit != 0:
            summary["error"] = f"prep-and-ablate failed with exit code {prep_exit}"
            return summary
        # Free source snapshots before starting vLLM so /tmp only holds /tmp/confirm_21b1/5c (~16 GB).
        if source_root.exists():
            shutil.rmtree(source_root, ignore_errors=True)
        if serve_fn is not None:
            serve_result = serve_fn(dict(plan), remote, work)
            summary.update(serve_result)
        else:
            summary.update(_serve_vllm_multi_seed(plan, remote, work))
        return summary
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"[:500]
        summary["traceback"] = traceback.format_exc()[-1500:]
        return summary
    finally:
        for path in (candidate_dir.parent, source_root):
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)
        summary["tmp_cleaned"] = not candidate_dir.exists()
        summary["wall_clock_seconds"] = round(time.monotonic() - started, 1)
        rep.write_json(remote / "confirm_summary.json", summary)


def _serve_vllm_multi_seed(plan: Mapping[str, Any], remote: Path, work: Path) -> dict[str, Any]:
    """Start ONE vLLM server on /tmp/confirm_21b1/5c, pass sanity, answer seeds 0, 1, 2 sequentially, stop."""
    if modal_eval._healthy():
        raise RuntimeError(f"a server already answers on port {modal_eval.VLLM_PORT}")
    started = time.monotonic()
    server_log = work / "completions.server.log"
    result: dict[str, Any] = {"model": plan["candidate_dir"], "seeds": {}, "passed": False}
    with open(server_log, "w", encoding="utf-8") as log:
        server = subprocess.Popen(
            modal_eval.vllm_serve_command(plan["candidate_dir"], None), stdout=log, stderr=subprocess.STDOUT
        )
        try:
            while not modal_eval._healthy():
                if server.poll() is not None:
                    result["error"] = f"vllm serve exited with {server.returncode} before ready"
                    return result
                if time.monotonic() - started > modal_eval.SERVER_START_SECONDS:
                    result["error"] = f"vllm serve not ready after {modal_eval.SERVER_START_SECONDS} s"
                    return result
                time.sleep(5)
            result["server_ready_seconds"] = round(time.monotonic() - started, 1)
            print(f"vLLM server ready after {result['server_ready_seconds']} s", flush=True)

            sanity = list(plan.get("sanity") or [])
            checked = [modal_eval.answer(req) for req in sanity]
            result["sanity"] = [{k: v for k, v in rec.items() if k != "token_ids"} for rec in checked]
            problems = modal_eval.sanity_problems(checked, sanity)
            if problems:
                result["error"] = "; ".join(problems)
                return result
            print(f"sanity passed on {len(sanity)} prompts", flush=True)

            concurrency = int(plan.get("concurrency", 96))
            all_ok = True
            for label in SEED_LABELS:
                req_path = Path(plan["requests"][label])
                requests = [json.loads(ln) for ln in req_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                local_seed_dir = work / label
                local_seed_dir.mkdir(parents=True, exist_ok=True)
                out_jsonl = local_seed_dir / "completions.jsonl"
                t0, done, tokens = time.monotonic(), 0, 0
                with ThreadPoolExecutor(max_workers=concurrency) as pool, open(
                    out_jsonl, "w", encoding="utf-8", newline="\n"
                ) as handle:
                    for rec in pool.map(modal_eval.answer, requests):
                        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done += 1
                        tokens += int(rec.get("num_tokens") or 0)
                        if done % 100 == 0 or done == len(requests):
                            dt = time.monotonic() - t0
                            print(f"[{label}] {done}/{len(requests)} answered, {tokens:,} tok, {tokens / max(dt, 1e-3):,.0f} tok/s", flush=True)
                dt = time.monotonic() - t0
                records = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
                failed = [r for r in records if "error" in r]
                answered = [r for r in records if "error" not in r]
                seed_summary = {
                    "seed_label": label,
                    "requests": len(requests),
                    "generation_seconds": round(dt, 1),
                    "completion_tokens": tokens,
                    "tokens_per_second": round(tokens / dt, 1) if dt > 0 else None,
                    "failed_requests": len(failed),
                    "first_errors": [r["error"] for r in failed[:3]],
                    "truncated": sum(bool(r["truncated"]) for r in answered),
                    "prompt_token_mismatches": sum(r["prompt_tokens_match"] is False for r in answered),
                    "with_token_ids": sum(r.get("token_ids") is not None for r in answered),
                    "mean_completion_tokens": round(tokens / len(answered), 1) if answered else None,
                    "passed": not failed and sum(r["prompt_tokens_match"] is False for r in answered) == 0,
                }
                summary_path = local_seed_dir / "completions.summary.json"
                summary_path.write_text(json.dumps(seed_summary, indent=2) + "\n", encoding="utf-8")
                remote_seed = remote / label
                remote_seed.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(out_jsonl, remote_seed / "completions.jsonl")
                shutil.copyfile(summary_path, remote_seed / "completions.summary.json")
                result["seeds"][label] = seed_summary
                all_ok = all_ok and seed_summary["passed"]
                rep.write_json(remote / "confirm_partial.json", result)
                print(f"[{label}] copied to {remote_seed} (passed={seed_summary['passed']})", flush=True)
            result["passed"] = all_ok and len(result["seeds"]) == len(SEED_LABELS)
            return result
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
            if server_log.exists():
                shutil.copyfile(server_log, remote / "completions.server.log")


def job_shell_command() -> str:
    source = f"{OUTPUT_MOUNT}/{REMOTE_ROOT}/_inputs"
    req_copies = " ".join(f"{source}/requests_{label}.jsonl" for label in SEED_LABELS)
    return (
        f"mkdir -p {REMOTE_REPO} {WORK_DIR} && "
        f"tar -xzf {source}/{jobs.CODE_ARCHIVE_NAME} -C {REMOTE_REPO} && "
        f"cp {source}/probe_rows.jsonl {source}/plan.json {req_copies} {WORK_DIR}/ && "
        f"python3 -u {REMOTE_REPO}/scripts/edgethink/w3_asym_confirm_21b1.py run --plan {WORK_DIR}/plan.json"
    )


def job_command(*, bucket: str, submit: bool = False) -> list[str]:
    limit = jobs.parse_duration(TIMEOUT)
    if limit > 38 * 60:
        raise ValueError(f"timeout {TIMEOUT} exceeds 38m safety ceiling")
    return [
        "hf", "jobs", "run", "--detach" if submit else "--dry-run",
        "--name", JOB_NAME,
        "--flavor", FLAVOR,
        "--timeout", TIMEOUT,
        "--secrets", "HF_TOKEN",
        "-e", "HF_HOME=/tmp/hf",
        "-v", f"{jobs.bucket_uri(bucket)}:{OUTPUT_MOUNT}",
        jobs.VLLM_IMAGE,
        "--",
        "bash", "-lc", job_shell_command(),
    ]


def uncommitted_job_files(repo: Path = REPO_ROOT) -> list[str]:
    listed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", *sorted({str(Path(n).parent) for n in JOB_FILES})],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    return [name for name in JOB_FILES if name not in listed]


def submit_job(args: argparse.Namespace, run_cli: jobs.Runner = jobs.run_cli) -> int:
    jobs.check_bucket(args.bucket)
    probe_rows = vllm_jobs.require_uploadable(args.probe_rows)
    sanity = json.loads(vllm_jobs.require_uploadable(args.sanity).read_text(encoding="utf-8"))
    req_paths = {label: vllm_jobs.require_uploadable(DEFAULT_REQUEST_FILES[label]) for label in SEED_LABELS}
    plan = build_plan(sanity=sanity, concurrency=args.concurrency)
    command = job_command(bucket=args.bucket, submit=args.submit)
    limit = jobs.parse_duration(TIMEOUT)
    ceiling = limit * vllm_jobs.DOLLARS_PER_HOUR[FLAVOR] / 3600
    print(f"confirm_21b1: job {JOB_NAME}, {FLAVOR} for at most {TIMEOUT}: ${ceiling:.2f} (cap $2.00)")
    if not args.submit:
        print("# Dry run: nothing is uploaded and nothing is submitted.")
        print(shlex.join(command))
        return 0
    if shutil.which("hf") is None:
        raise SystemExit("the `hf` CLI is not on PATH")
    dirty = jobs.tracked_changes()
    if dirty:
        raise SystemExit(f"{len(dirty)} tracked file(s) differ from HEAD: {dirty[:5]}")
    missing = uncommitted_job_files()
    if missing:
        raise SystemExit(f"HEAD does not hold {missing}")
    args.stage_dir.mkdir(parents=True, exist_ok=True)
    archive = args.stage_dir / f"confirm21b1_{jobs.CODE_ARCHIVE_NAME}"
    planned = args.stage_dir / "confirm21b1_plan.json"
    record = jobs.require_private_bucket(args.bucket, run_cli)
    print(f"bucket {record.get('id', args.bucket)}: private")
    packed = jobs.build_checkout_archive(archive)
    print(f"packed {packed['files']} committed files, {packed['bytes']:,} bytes, sha256 {packed['sha256'][:16]}")
    planned.write_text(json.dumps(plan) + "\n", encoding="utf-8", newline="\n")
    uploads = [
        (archive, jobs.CODE_ARCHIVE_NAME),
        (probe_rows, "probe_rows.jsonl"),
        (planned, "plan.json"),
        *((path, f"requests_{label}.jsonl") for label, path in req_paths.items()),
    ]
    for local, name in uploads:
        dest = jobs.bucket_uri(args.bucket, f"{REMOTE_ROOT}/_inputs/{name}")
        res = run_cli(["hf", "buckets", "cp", str(local), dest])
        if res.returncode != 0:
            raise SystemExit(f"upload to {dest} failed: {res.stderr.strip()[:300]}")
        print(f"uploaded {dest}")
    print(shlex.join(command))
    job_id = jobs.submit_job(command, run_cli)
    submitted = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"job {job_id} submitted {submitted}; to stop it: hf jobs cancel {job_id}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Local multi-seed scoring & paired problem-level bootstrap (10,000 resamples)
# ---------------------------------------------------------------------------


def score_single_seed_dir(run_dir: Path, suites_dir: Path = REPO_ROOT / "artifacts" / "retention_suites") -> dict[str, Any]:
    """Read a scored run_retention_eval directory and compute full metrics including relaxed math, stutters & headers."""
    import grpo_pilot  # noqa: PLC0415
    import unboxed_answer_audit as unboxed  # noqa: PLC0415
    from evaluation.parsing import compute_degenerate_loop_rate  # noqa: PLC0415

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    reports = json.loads((run_dir / "reports.json").read_text(encoding="utf-8"))
    raw = [json.loads(ln) for ln in (run_dir / "completions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_cat: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in raw:
        cat, _, item_id = rec["id"].partition("::")
        by_cat.setdefault(cat, {})[item_id] = rec

    math_suite = {
        str(row["id"]): row for row in (json.loads(ln) for ln in (suites_dir / "dev_math.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    math_items = reports["dev_math"]["items"]
    math_raw = by_cat["dev_math"]
    n_math = len(math_items)
    strict_flags, relaxed_flags, tokens_list, valid_fmt, trunc_flags = [], [], [], [], []
    per_item_math: dict[str, dict[str, Any]] = {}
    for item in math_items:
        iid = str(item["id"])
        rec = math_raw[iid]
        tok = int(rec["num_tokens"])
        ok_strict = bool(item["correct"])
        vf = bool(item["valid_format"])
        tr = bool(rec["truncated"])
        ok_relaxed = ok_strict
        if not ok_strict and not vf and not tr:
            ok_relaxed = unboxed.relaxed_match(str(rec["text"]), str(math_suite[iid]["answer"])) is not None
        strict_flags.append(ok_strict)
        relaxed_flags.append(ok_relaxed)
        tokens_list.append(tok)
        valid_fmt.append(vf)
        trunc_flags.append(tr)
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

    n_correct = sum(strict_flags)
    tok_correct = [t for ok, t in zip(strict_flags, tokens_list) if ok]
    tok_incorrect = [t for ok, t in zip(strict_flags, tokens_list) if not ok]
    loop = compute_degenerate_loop_rate([r.get("token_ids") or [] for r in raw])
    stutters = sum(grpo_pilot.opens_thought_twice(str(r.get("text") or "")) for r in raw)
    collapsed = sum(grpo_pilot.is_collapsed(str(r.get("text") or "")) for r in raw)
    dup_header_rows = sum(MODEL_TURN_HEADER in str(r.get("text") or "") for r in raw)
    dup_header_total = sum(str(r.get("text") or "").count(MODEL_TURN_HEADER) for r in raw)

    mmlu_items = reports["mmlu_pro_non_math"]["items"]
    mmlu_stem = [it for it in mmlu_items if it.get("subject") in STEM_SUBJECTS]
    mmlu_non_stem = [it for it in mmlu_items if it.get("subject") not in STEM_SUBJECTS]

    ifeval_rep = summary["reports"]["ifeval"]
    mmlu_rep = summary["reports"]["mmlu_pro_non_math"]
    bfcl_rep = summary["reports"]["bfcl_tool_use"]
    metrics = {
        "dev_math": n_correct / n_math,
        "dev_math_relaxed": sum(relaxed_flags) / n_math,
        "A1024": sum(v["a1024"] for v in per_item_math.values()) / n_math,
        "A2048": sum(v["a2048"] for v in per_item_math.values()) / n_math,
        "A4096": sum(v["a4096"] for v in per_item_math.values()) / n_math,
        "dev_math_boxed_valid": sum(valid_fmt) / n_math,
        "mean_tokens": sum(tokens_list) / n_math,
        "mean_tokens_correct": sum(tok_correct) / len(tok_correct) if tok_correct else None,
        "mean_tokens_incorrect": sum(tok_incorrect) / len(tok_incorrect) if tok_incorrect else None,
        "tokens_per_correct": sum(tokens_list) / n_correct if n_correct else float("inf"),
        "dev_math_truncated": sum(trunc_flags) / n_math,
        "dev_math_at_limit": sum(t >= 8192 for t in tokens_list) / n_math,
        "stutters": stutters,
        "collapsed": collapsed,
        "degenerate_loop_rate": loop["degenerate_loop_rate"],
        "duplicate_model_header_rows": dup_header_rows,
        "duplicate_model_header_total": dup_header_total,
        "completions_checked": len(raw),
        "ifeval": ifeval_rep["ifeval_overall"],
        "ifeval_on": ifeval_rep["ifeval_thinking_on"],
        "ifeval_off": ifeval_rep["ifeval_thinking_off"],
        "mmlu": mmlu_rep["accuracy"],
        "mmlu_stem": sum(bool(it["correct"]) for it in mmlu_stem) / len(mmlu_stem),
        "mmlu_non_stem": sum(bool(it["correct"]) for it in mmlu_non_stem) / len(mmlu_non_stem),
        "mmlu_letter_valid": mmlu_rep["valid_format_rate"],
        "bfcl": bfcl_rep["accuracy"],
        "bfcl_call": bfcl_rep["call_accuracy"],
        "bfcl_irrelevance": bfcl_rep["irrelevance_accuracy"],
        "bfcl_structural": bfcl_rep["structural_format_rate"],
    }
    per_item = {
        "dev_math": per_item_math,
        "ifeval": {str(it["id"]): bool(it["correct"]) for it in reports["ifeval"]["items"]},
        "mmlu_pro_non_math": {str(it["id"]): bool(it["correct"]) for it in mmlu_items},
        "bfcl_tool_use": {str(it["id"]): bool(it["correct"]) for it in reports["bfcl_tool_use"]["items"]},
    }
    return {"dir": str(run_dir), "metrics": metrics, "per_item": per_item}


def aggregate_seeds(seed_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean ± sample SD across seeds, plus pooled tokens_per_correct over all seeds together."""
    keys = list(seed_records[0]["metrics"].keys())
    mean: dict[str, Any] = {}
    sd: dict[str, Any] = {}
    for key in keys:
        vals = [rec["metrics"][key] for rec in seed_records]
        if all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
            mean[key] = sum(vals) / len(vals)
            sd[key] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        else:
            mean[key] = None
            sd[key] = None
    total_tok = sum(it["tokens"] for rec in seed_records for it in rec["per_item"]["dev_math"].values())
    total_ok = sum(int(it["strict"]) for rec in seed_records for it in rec["per_item"]["dev_math"].values())
    return {
        "n_seeds": len(seed_records),
        "dirs": [rec["dir"] for rec in seed_records],
        "seeds": [rec["metrics"] for rec in seed_records],
        "mean": mean,
        "sd": sd,
        "pooled_tokens_per_correct": total_tok / total_ok if total_ok else float("inf"),
        "total_math_tokens": total_tok,
        "total_math_correct": total_ok,
    }


def paired_bootstrap_rate(
    arm_seeds: Sequence[Mapping[str, float]],
    base_seeds: Sequence[Mapping[str, float]],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired problem-level bootstrap over per-problem seed-averaged rates (handles K_arm vs K_base seeds cleanly)."""
    ids = sorted(arm_seeds[0].keys())
    if set(ids) != set(base_seeds[0].keys()):
        raise ValueError("arm and baseline item ids do not match")
    arm_vals = [sum(float(s[i]) for s in arm_seeds) / len(arm_seeds) for i in ids]
    base_vals = [sum(float(s[i]) for s in base_seeds) / len(base_seeds) for i in ids]
    deltas = [a - b for a, b in zip(arm_vals, base_vals)]
    n = len(ids)
    rng = random.Random(seed)
    samples = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return {
        "n": n,
        "seeds": [len(arm_seeds), len(base_seeds)],
        "arm_mean": sum(arm_vals) / n,
        "base_mean": sum(base_vals) / n,
        "difference": sum(deltas) / n,
        "ci95": [samples[int(0.025 * draws)], samples[min(draws - 1, int(0.975 * draws))]],
        "arm_gt_base": sum(a > b for a, b in zip(arm_vals, base_vals)),
        "base_gt_arm": sum(b > a for a, b in zip(arm_vals, base_vals)),
    }


def paired_bootstrap_tokens_per_correct(
    arm_math_seeds: Sequence[Mapping[str, Mapping[str, Any]]],
    base_math_seeds: Sequence[Mapping[str, Mapping[str, Any]]],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired problem-level ratio bootstrap: recomputes pooled sum(tokens)/sum(correct) inside EVERY resample."""
    ids = sorted(arm_math_seeds[0].keys())
    if set(ids) != set(base_math_seeds[0].keys()):
        raise ValueError("arm and baseline math item ids do not match")
    # Per-problem seed-mean tokens and seed-mean correctness (ratio of sums over problems equals pooled across seeds).
    arm_tok = [sum(float(s[i]["tokens"]) for s in arm_math_seeds) / len(arm_math_seeds) for i in ids]
    arm_ok = [sum(float(s[i]["strict"]) for s in arm_math_seeds) / len(arm_math_seeds) for i in ids]
    base_tok = [sum(float(s[i]["tokens"]) for s in base_math_seeds) / len(base_math_seeds) for i in ids]
    base_ok = [sum(float(s[i]["strict"]) for s in base_math_seeds) / len(base_math_seeds) for i in ids]
    n = len(ids)
    arm_tpc = sum(arm_tok) / sum(arm_ok)
    base_tpc = sum(base_tok) / sum(base_ok)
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
        "seeds": [len(arm_math_seeds), len(base_math_seeds)],
        "arm_pooled": arm_tpc,
        "base_pooled": base_tpc,
        "difference": arm_tpc - base_tpc,
        "ci95": [diffs[int(0.025 * m)], diffs[min(m - 1, int(0.975 * m))]],
        "relative": (arm_tpc - base_tpc) / base_tpc,
        "relative_ci95": [rels[int(0.025 * m)], rels[min(m - 1, int(0.975 * m))]],
        "valid_draws": m,
    }


def paired_contrast(
    arm_records: Sequence[Mapping[str, Any]],
    base_records: Sequence[Mapping[str, Any]],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Full paired 4-suite contrast with 10,000-resample problem-level bootstrap CIs."""
    arm_m = [r["per_item"]["dev_math"] for r in arm_records]
    base_m = [r["per_item"]["dev_math"] for r in base_records]

    def extract(records: Sequence[Mapping[str, Mapping[str, Any]]], field: str) -> list[dict[str, float]]:
        return [{k: float(v[field]) for k, v in rec.items()} for rec in records]

    return {
        "dev_math": {
            "strict": paired_bootstrap_rate(extract(arm_m, "strict"), extract(base_m, "strict"), draws=draws, seed=seed),
            "relaxed": paired_bootstrap_rate(extract(arm_m, "relaxed"), extract(base_m, "relaxed"), draws=draws, seed=seed + 1),
            "boxed_valid": paired_bootstrap_rate(extract(arm_m, "valid_format"), extract(base_m, "valid_format"), draws=draws, seed=seed + 2),
            "A1024": paired_bootstrap_rate(extract(arm_m, "a1024"), extract(base_m, "a1024"), draws=draws, seed=seed + 3),
            "A2048": paired_bootstrap_rate(extract(arm_m, "a2048"), extract(base_m, "a2048"), draws=draws, seed=seed + 4),
            "A4096": paired_bootstrap_rate(extract(arm_m, "a4096"), extract(base_m, "a4096"), draws=draws, seed=seed + 5),
            "mean_tokens": paired_bootstrap_rate(extract(arm_m, "tokens"), extract(base_m, "tokens"), draws=draws, seed=seed + 6),
            "tokens_per_correct": paired_bootstrap_tokens_per_correct(arm_m, base_m, draws=draws, seed=seed + 7),
        },
        "ifeval": paired_bootstrap_rate(
            [r["per_item"]["ifeval"] for r in arm_records],
            [r["per_item"]["ifeval"] for r in base_records],
            draws=draws, seed=seed + 8,
        ),
        "mmlu_pro_non_math": paired_bootstrap_rate(
            [r["per_item"]["mmlu_pro_non_math"] for r in arm_records],
            [r["per_item"]["mmlu_pro_non_math"] for r in base_records],
            draws=draws, seed=seed + 9,
        ),
        "bfcl_tool_use": paired_bootstrap_rate(
            [r["per_item"]["bfcl_tool_use"] for r in arm_records],
            [r["per_item"]["bfcl_tool_use"] for r in base_records],
            draws=draws, seed=seed + 10,
        ),
    }


def score_21b1_all(in_dir: Path, out_json: Path, *, draws: int = BOOTSTRAP_DRAWS) -> dict[str, Any]:
    """Score 5c seeds 0/1/2 with locked graders and compute all 6 required paired contrasts."""
    import run_retention_eval as ret  # noqa: PLC0415
    from evaluation import require_locked_math_grader  # noqa: PLC0415
    from evaluation.generation import GenerationSettings, StoredBackend  # noqa: PLC0415

    require_locked_math_grader()
    suites = ret.load_suites(ret.DEFAULT_SUITES_DIR)
    seed_dirs = []
    for idx, label in enumerate(SEED_LABELS):
        sdir = in_dir / label
        if not (sdir / "reports.json").is_file():
            ret.run_retention_eval(
                StoredBackend(sdir / "completions.jsonl"),
                suites,
                GenerationSettings(seed=idx * 100_000),
                sdir,
                label=f"confirm_21b1_5c_{label}",
            )
        seed_dirs.append(sdir)

    records_5c = [score_single_seed_dir(d) for d in seed_dirs]
    anchors_dirs: dict[str, list[Path]] = {
        "b1_step600": [
            REPO_ROOT / "artifacts/gate4_pilots/pilot_b1_step600",
            REPO_ROOT / "artifacts/gate4_pilots/pilot_b1_step600_seed1",
            REPO_ROOT / "artifacts/gate4_pilots/pilot_b1_step600_seed2",
        ],
        "pilot_a_step974": [
            REPO_ROOT / "artifacts/gate4_pilots/pilot_a_step974",
            REPO_ROOT / "artifacts/gate4_pilots/pilot_a_step974_seed1",
            REPO_ROOT / "artifacts/gate4_pilots/pilot_a_step974_seed2",
        ],
        "w3_opd_500": [
            REPO_ROOT / "artifacts/opd_w3_eval/opd_w3_g32_pilot_a974_step500",
            REPO_ROOT / "artifacts/opd_w3_eval/opd_w3_g32_pilot_a974_step500_seed1",
            REPO_ROOT / "artifacts/opd_w3_eval/opd_w3_g32_pilot_a974_step500_seed2",
        ],
        "w3_qad_control_500": [
            REPO_ROOT / "artifacts/opd_w3_eval/qad_w3_g32_control_pilot_a974_step500",
            REPO_ROOT / "artifacts/opd_w3_eval/qad_w3_g32_control_pilot_a974_step500_seed1",
            REPO_ROOT / "artifacts/opd_w3_eval/qad_w3_g32_control_pilot_a974_step500_seed2",
        ],
        "bf16_rtx_seed0": [REPO_ROOT / "artifacts/gate4_pilots/bf16_rtx_seed0"],
    }
    for cand in (
        REPO_ROOT / "artifacts/gate4_mixed_sweep/stock_w4_ptq_g64_four_suites",
        REPO_ROOT / "artifacts/gate3_baselines/stock_w4_ptq_g64",
    ):
        if (cand / "summary.json").is_file() and (cand / "reports.json").is_file() and (cand / "completions.jsonl").is_file():
            anchors_dirs["stock_w4_ptq_g64"] = [cand]
            break

    anchor_records = {name: [score_single_seed_dir(d) for d in dirs] for name, dirs in anchors_dirs.items()}
    contrasts = {
        f"5c_minus_{name}": paired_contrast(records_5c, recs, draws=draws) for name, recs in anchor_records.items()
    }
    payload = {
        "precision_disclosure": PRECISION_DISCLOSURE,
        "bootstrap_draws": draws,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "5c": aggregate_seeds(records_5c),
        "anchors": {name: aggregate_seeds(recs) for name, recs in anchor_records.items()},
        "contrasts": contrasts,
    }
    rep.write_json(out_json, payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("prep-and-ablate", "run"):
        p = sub.add_parser(cmd)
        p.add_argument("--plan", type=Path, required=True)
    sub_cmd = sub.add_parser("submit")
    sub_cmd.add_argument("--bucket", required=True)
    sub_cmd.add_argument("--probe-rows", type=Path, default=DEFAULT_PROBE_ROWS)
    sub_cmd.add_argument("--sanity", type=Path, default=DEFAULT_SANITY)
    sub_cmd.add_argument("--concurrency", type=int, default=96)
    sub_cmd.add_argument("--stage-dir", type=Path, default=jobs.DEFAULT_STAGE)
    sub_cmd.add_argument("--submit", action="store_true")
    sc = sub.add_parser("score")
    sc.add_argument("--in-dir", type=Path, required=True)
    sc.add_argument("--out", type=Path, required=True)
    sc.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prep-and-ablate":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        res = prep_and_ablate(plan)
        return 0 if res.get("passed") else 1
    if args.command == "run":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        res = serve_three_seeds(plan)
        print(json.dumps({k: res.get(k) for k in ("passed", "prep_exit", "tmp_cleaned", "wall_clock_seconds", "error")}, indent=2))
        return 0 if res.get("passed") else 1
    if args.command == "submit":
        return submit_job(args)
    if args.command == "score":
        res = score_21b1_all(args.in_dir, args.out, draws=args.draws)
        print(json.dumps({"5c_mean": res["5c"]["mean"], "5c_sd": res["5c"]["sd"], "pooled_tpc": res["5c"]["pooled_tokens_per_correct"]}, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
