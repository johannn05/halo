"""EdgeThink Wave 1 Workstream 1: Live End-to-End Smoke Launcher for ``reproduce_eval.py``.

Exercises BOTH serving modes of ``scripts/edgethink/reproduce_eval.py`` inside the pinned unmodified
``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` image on HF ``rtx-pro-6000`` under the
``$0.60`` HF cap (``12m`` timeout = ``$0.5500`` worst case):
  1. Mode A (local ``vllm serve``): ``VLLM_SERVER_URL`` unset, 8 non-sealed ``dev_math`` items,
     outputs under ``/tmp/edgethink_smoke_local``, ``--report_to=none``.
  2. Mode B (external ``VLLM_SERVER_URL``): attaches to a running ``vllm serve`` on port 8011
     without spawning a second engine, 4 non-sealed ``dev_math`` items, outputs under
     ``/tmp/edgethink_smoke_external``, ``--report_to=none``.

Explicitly distinguishes this authenticated pre-freeze private-checkpoint smoke (using
``johannn05/edgethink-h3-qat-4-fallback``) from post-freeze clean-checkout credential-free
reproduction (which requires public HF model & dataset repos after the Dec 9 flagship freeze).

    python scripts/edgethink/run_repro_eval_smoke.py plan --bucket johannn05/edgethink-runs
    python scripts/edgethink/run_repro_eval_smoke.py submit --bucket johannn05/edgethink-runs --spent-dollars 0.0 --launch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import combined_deploy_21c3 as c3  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import humming_int3_probe_21c1 as c1  # noqa: E402
import reproduce_eval as repro  # noqa: E402

WORK = "/tmp/w1_repro_smoke"
REMOTE_ROOT = "repro_eval_w1"
FLAVOR = "rtx-pro-6000"
TIMEOUT_MINUTES = 12
CAP_DOLLARS = 0.60  # 12m * $2.75/h = $0.5500 worst <= $0.60 HF cap
SHUTDOWN_BUFFER_SECONDS = 60

H3_QAT_4_REPO = "johannn05/edgethink-h3-qat-4-fallback"
H3_QAT_4_SHA256 = "83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3"
DEFAULT_DEV_MATH = REPO_ROOT / "artifacts" / "retention_suites" / "dev_math.jsonl"
DEFAULT_SMOKE_FILE = REPO_ROOT / "artifacts" / "repro_eval_w1" / "smoke8_dev_math.jsonl"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_smoke8_file(dev_math_path: Path = DEFAULT_DEV_MATH, out_path: Path = DEFAULT_SMOKE_FILE) -> Path:
    rows = [json.loads(ln) for ln in dev_math_path.read_text(encoding="utf-8").splitlines() if ln.strip()][:8]
    if len(rows) != 8:
        raise ValueError(f"expected 8 non-sealed dev_math rows, found {len(rows)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps({"id": r["id"], "problem": r["problem"], "answer": r["answer"], "answer_type": "math"}, ensure_ascii=False) + "\n")
    return out_path


def run_job(args: argparse.Namespace) -> int:
    """Inside HF RTX PRO 6000 job: run reproduce_eval.py in BOTH local-serve and external-URL modes."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    started = time.monotonic()
    work, out, io_dir = Path(WORK), Path(WORK) / "out", Path(bundles.IO_DIR)
    publish_dir = Path(args.publish_dir)
    out.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "stage": "wave1_reproduce_eval_live_smoke",
        "smoke_scope_disclosure": (
            "Authenticated pre-freeze live smoke on private HF repo johannn05/edgethink-h3-qat-4-fallback "
            "and 8 non-sealed dev_math prompts. Proves harness, local vllm serve, external VLLM_SERVER_URL, "
            "--report_to=none, /tmp output isolation, and SymPy grading; full credential-free clean-checkout "
            "reproduction requires post-freeze public HF publication."
        ),
        "model_repo": H3_QAT_4_REPO,
        "mode_a_local_vllm_serve": None,
        "mode_b_external_vllm_url": None,
        "repo_tree_untouched": None,
        "passed": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)

    ext_proc: Optional[subprocess.Popen[str]] = None
    model_dir = work / "h3_qat_4"
    try:
        eval_file = io_dir / "smoke8_dev_math.jsonl"
        c1.verify_sha256(eval_file, args.eval_sha256, "smoke8_dev_math.jsonl")

        # Snapshot private model locally once so Mode A & Mode B run fast without double download
        t_dl = time.monotonic()
        snapshot_download(H3_QAT_4_REPO, local_dir=str(model_dir))
        report["download_seconds"] = round(time.monotonic() - t_dl, 2)
        got_sha = c1.file_sha256(model_dir / "model.safetensors")
        if got_sha != H3_QAT_4_SHA256:
            raise RuntimeError(f"H3-QAT-4 model.safetensors sha {got_sha} != {H3_QAT_4_SHA256}")

        # Snapshot repo file count before running reproduce_eval.py (proves zero writes inside repo tree)
        before_files = sorted(str(p.relative_to(REPO_ROOT)) for p in REPO_ROOT.rglob("*") if p.is_file())

        # --- Mode A: local vllm serve (VLLM_SERVER_URL explicitly UNSET) ---
        local_out = Path("/tmp/edgethink_smoke_local")
        shutil.rmtree(local_out, ignore_errors=True)
        env_a = dict(os.environ)
        env_a.pop("VLLM_SERVER_URL", None)
        cmd_a = [
            sys.executable, "-u", "scripts/edgethink/reproduce_eval.py",
            "--model", str(model_dir),
            "--eval-file", str(eval_file),
            "--out-dir", str(local_out),
            "--port", "8010",
            "--max-tokens", "2048",
            "--concurrency", "8",
            "--seed", "0",
            "--report_to=none",
        ]
        t_a = time.monotonic()
        p_a = subprocess.run(cmd_a, cwd=str(REPO_ROOT), env=env_a, capture_output=True, text=True, check=False)
        mode_a_summary = json.loads((local_out / "summary.json").read_text(encoding="utf-8")) if (local_out / "summary.json").is_file() else None
        report["mode_a_local_vllm_serve"] = {
            "returncode": p_a.returncode,
            "wall_seconds": round(time.monotonic() - t_a, 2),
            "summary": mode_a_summary,
            "stderr_tail": p_a.stderr.splitlines()[-15:] if p_a.returncode != 0 else [],
        }
        if (local_out / "summary.json").is_file():
            shutil.copy2(local_out / "summary.json", out / "mode_a_summary.json")
            shutil.copy2(local_out / "predictions_model.jsonl", out / "mode_a_predictions.jsonl")
        publish()
        if p_a.returncode != 0 or not mode_a_summary:
            raise RuntimeError(f"Mode A failed rc={p_a.returncode}: {p_a.stderr[-800:]}")

        # --- Mode B: external VLLM_SERVER_URL (attaches to existing server on port 8011) ---
        ext_out = Path("/tmp/edgethink_smoke_external")
        shutil.rmtree(ext_out, ignore_errors=True)
        ext_proc = repro.start_local_vllm_server(
            str(model_dir),
            revision=None,
            port=8011,
            served_model_name="edgethink-ext",
            max_model_len=16384,
            gpu_memory_utilization=0.85,
            log_path=out / "external_server.log",
            reasoning_parser="gemma4",
        )
        env_b = dict(os.environ)
        env_b["VLLM_SERVER_URL"] = "http://127.0.0.1:8011"
        cmd_b = [
            sys.executable, "-u", "scripts/edgethink/reproduce_eval.py",
            "--model", str(model_dir),
            "--eval-file", str(eval_file),
            "--smoke-limit", "4",
            "--out-dir", str(ext_out),
            "--max-tokens", "2048",
            "--concurrency", "4",
            "--seed", "0",
            "--report_to=none",
        ]
        t_b = time.monotonic()
        p_b = subprocess.run(cmd_b, cwd=str(REPO_ROOT), env=env_b, capture_output=True, text=True, check=False)
        mode_b_summary = json.loads((ext_out / "summary.json").read_text(encoding="utf-8")) if (ext_out / "summary.json").is_file() else None
        report["mode_b_external_vllm_url"] = {
            "returncode": p_b.returncode,
            "wall_seconds": round(time.monotonic() - t_b, 2),
            "summary": mode_b_summary,
            "stderr_tail": p_b.stderr.splitlines()[-15:] if p_b.returncode != 0 else [],
        }
        if (ext_out / "summary.json").is_file():
            shutil.copy2(ext_out / "summary.json", out / "mode_b_summary.json")
            shutil.copy2(ext_out / "predictions_model.jsonl", out / "mode_b_predictions.jsonl")

        after_files = sorted(str(p.relative_to(REPO_ROOT)) for p in REPO_ROOT.rglob("*") if p.is_file())
        added_in_repo = [f for f in after_files if f not in set(before_files) and "__pycache__" not in f]
        report["repo_tree_untouched"] = len(added_in_repo) == 0
        report["repo_tree_added_files"] = added_in_repo[:20]

        report["passed"] = (
            p_a.returncode == 0
            and p_b.returncode == 0
            and mode_a_summary is not None
            and mode_b_summary is not None
            and mode_a_summary["results"]["model"]["server_mode"] == "local_vllm_serve"
            and mode_b_summary["results"]["model"]["server_mode"] == "external_vllm_server_url"
            and mode_a_summary["results"]["model"]["n_gradable"] == 8
            and mode_b_summary["results"]["model"]["n_gradable"] == 4
            and report["repo_tree_untouched"]
        )
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        report["traceback"] = traceback.format_exc()[-2000:]
    finally:
        repro.stop_local_vllm_server(ext_proc)
        shutil.rmtree(model_dir, ignore_errors=True)
        publish()
    print(json.dumps({"passed": report["passed"], "error": report.get("error")}, indent=2), flush=True)
    return 0 if report["passed"] else 1


def job_bundle(run_tag: str, eval_sha256: str) -> bundles.Bundle:
    if not run_tag.isidentifier():
        raise ValueError(f"--run-tag {run_tag!r} must be a plain identifier")
    mount = jobs.OUTPUT_MOUNT
    remote = f"{REMOTE_ROOT}/{run_tag}"
    budget = TIMEOUT_MINUTES * 60 - SHUTDOWN_BUFFER_SECONDS
    shell = (
        f"python3 -u scripts/edgethink/run_repro_eval_smoke.py run-job "
        f"--publish-dir {mount}/{remote} "
        f"--budget-seconds {budget} "
        f"--eval-sha256 {eval_sha256}"
    )
    return bundles.Bundle(
        name=f"edgethink-w1-repro-{run_tag}".replace("_", "-"),
        flavor=FLAVOR,
        image=jobs.VLLM_IMAGE,
        timeout_minutes=TIMEOUT_MINUTES,
        remote=remote,
        cap_dollars=CAP_DOLLARS,
        staged_bytes=int(15e6),
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
        secrets=("HF_TOKEN",),
        shell=shell,
    )


def submit_command(args: argparse.Namespace) -> int:
    eval_path = prepare_smoke8_file(Path(args.dev_math), Path(args.smoke_out))
    bundle = job_bundle(args.run_tag, sha256_file(eval_path))
    results = ("report.json", "mode_a_summary.json", "mode_b_summary.json")
    try:
        record = bundles.launch(
            bundle,
            args.bucket,
            {"smoke8_dev_math.jsonl": eval_path},
            submit=(args.command == "submit" and args.launch),
            wait=args.wait,
            spent_dollars=args.spent_dollars,
            results=results,
            out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"stopped: {exc}")
        return 2
    print(json.dumps(record, indent=2, default=str))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "submit"):
        p = sub.add_parser(name)
        p.add_argument("--bucket", default="johannn05/edgethink-runs")
        p.add_argument("--run-tag", default="repro_smoke_run1")
        p.add_argument("--dev-math", default=str(DEFAULT_DEV_MATH))
        p.add_argument("--smoke-out", default=str(DEFAULT_SMOKE_FILE))
        p.add_argument("--spent-dollars", type=float, default=0.0)
        p.add_argument("--launch", action="store_true")
        p.add_argument("--wait", action="store_true")

    r = sub.add_parser("run-job")
    r.add_argument("--publish-dir", required=True)
    r.add_argument("--budget-seconds", type=float, required=True)
    r.add_argument("--eval-sha256", required=True)

    args = parser.parse_args(argv)
    if args.command in ("plan", "submit"):
        return submit_command(args)
    return run_job(args)


if __name__ == "__main__":
    raise SystemExit(main())
