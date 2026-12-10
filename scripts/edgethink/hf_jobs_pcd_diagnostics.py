"""The precision diagnostics of Run C on Hugging Face Jobs: one job each, in Halo's vLLM image.

    python scripts/edgethink/hf_jobs_pcd_diagnostics.py --bucket <user>/<bucket> --job three_way \
        --input artifacts/pcd_diagnostics/three_way_rows.jsonl                              # prints the job
    ... --job baseline --input <dir>/requests.jsonl --sanity artifacts/generation/sanity.json --submit --wait
    ... --job branches --input <dir>/branch_requests.jsonl --sanity artifacts/generation/sanity.json --submit --wait

Every job copies Run C's BF16 master weights from the private bucket, its only mount, and snaps them to the active
grid with ``snap_by_kind.py``. ``three_way`` scores the rows of ``--input`` under the stock teacher, the master
weights and the snapped student (``three_way_scorer.py``). ``baseline`` has the student answer the requests through
the client of ``modal_train_eval.py`` and scores every token it sampled. ``branches`` has it answer the forked
prompts of ``counterfactual_forks.py``. A job's files go to ``pcd_diagnostics/<job>/`` of the bucket.

A diagnostic: nothing here trains, and no checkpoint outlives its job. The default is a dry run. ``--submit`` and
``--wait`` behave as in ``hf_jobs_snap_sweep.py``, whose checks hold here too.
"""

from __future__ import annotations

import argparse
import datetime
import json
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import hf_jobs_probe_sync as jobs
import hf_jobs_snap_sweep as sweep
import hf_jobs_vllm as vllm_jobs
import launcher_common as common

REPO_ROOT = jobs.REPO_ROOT
OUTPUT_MOUNT = jobs.OUTPUT_MOUNT
REMOTE_REPO = jobs.REMOTE_REPO
SCRIPTS = Path(__file__).resolve().parent
REMOTE_DIR = "pcd_diagnostics"
WORK_DIR = "/tmp/pcd"
SNAPPED_DIR = "/tmp/runC_student"
MASTER, TEACHER = "runC_master", "stock"  # sources of the sweep's configuration
# What a job does after the snap: answer its input with the student, score tokens under the three models.
JOBS = {
    "three_way": {"generate": False, "score": True},
    "baseline": {"generate": True, "score": True},
    "branches": {"generate": True, "score": False},
}
JOB_SCRIPTS = ("hf_jobs_pcd_diagnostics.py", "snap_by_kind.py", "modal_train_eval.py", "three_way_scorer.py")
GENERATED_FILES = ("completions.jsonl", "completions.summary.json", "completions.server.log")
SCORED_FILES = ("positions.pt", "scorer_report.json")

Command = Callable[[Sequence[str]], int]


def job_name(job: str) -> str:
    return f"edgethink-pcd-{vllm_jobs.check_run_name(job)}"


def job_remote_dir(job: str) -> str:
    return f"{REMOTE_DIR}/{vllm_jobs.check_run_name(job)}"


def result_files(plan: dict[str, Any]) -> tuple[str, ...]:
    return (
        "snap_report.json",
        *(GENERATED_FILES if plan["generate"] else ()),
        *(SCORED_FILES if plan["score"] else ()),
    )


def build_plan(job: str, *, sanity: Sequence[dict[str, Any]], concurrency: int) -> dict[str, Any]:
    """What the job reads. Every path is inside the job. Raises ``ValueError`` for a job this script does not know."""
    if job not in JOBS:
        raise ValueError(f"{job!r} is not a diagnostic job; known: {sorted(JOBS)}")
    sources = sweep.load_config()["sources"]
    wanted = (MASTER, TEACHER) if JOBS[job]["score"] else (MASTER,)
    return {
        "job": job,
        "remote_dir": job_remote_dir(job),
        **JOBS[job],
        "sources": {name: sources[name] for name in wanted},
        "bits": common.QUANTIZER["bits"],
        "group_size": common.QUANTIZER["group_size"],
        "input": f"{WORK_DIR}/input.jsonl",
        "sanity": list(sanity),
        "concurrency": int(concurrency),
    }


def uncommitted_job_scripts() -> list[str]:
    """The scripts a job runs that ``HEAD`` does not hold. The job's code is an archive of ``HEAD``."""
    listed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", "scripts/edgethink"], cwd=REPO_ROOT, capture_output=True,
        text=True, check=True,
    ).stdout.splitlines()  # fmt: skip
    return [name for name in JOB_SCRIPTS if f"scripts/edgethink/{name}" not in listed]


def _run(command: Sequence[str]) -> int:
    return subprocess.run(list(command)).returncode


def run_plan(
    plan: dict[str, Any],
    *,
    run: Command = _run,
    output_mount: Path = Path(OUTPUT_MOUNT),
    work_dir: Path = Path(WORK_DIR),
    snapped_dir: Path = Path(SNAPPED_DIR),
    source_root: Path = Path(sweep.SOURCE_ROOT),
    scripts: Path = SCRIPTS,
    python: str = "python3",
    fetch: Callable[[str, dict[str, Any], Path, Path], Path] = sweep.fetch_source,
) -> dict[str, Any]:
    """Run the job's steps in order, inside the job: snap, then generate and score as the plan says.

    It stops at the first step that fails. Whatever a step left is copied into the bucket either way, and the
    snapped checkpoint is deleted.
    """
    started = time.monotonic()
    out = work_dir / "out"
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"job": plan["job"], "passed": False, "steps": []}

    def step(name: str, command: Sequence[str]) -> bool:
        clock = time.monotonic()
        code = run(command)
        summary["steps"].append({"step": name, "exit": code, "seconds": round(time.monotonic() - clock, 1)})
        print(f"step {name}: exit {code} after {summary['steps'][-1]['seconds']} s", flush=True)
        return code == 0

    try:
        fetched = {name: fetch(name, source, output_mount, source_root) for name, source in plan["sources"].items()}
    except Exception as error:  # the summary must still be written, and say why
        summary["error"] = f"a source could not be fetched: {type(error).__name__}: {error}"[:500]
        print(summary["error"], flush=True)
        fetched = None
    if fetched is not None:
        summary["source_seconds"] = round(time.monotonic() - started, 1)
        if snapped_dir.exists():
            shutil.rmtree(snapped_dir)
        passed = step("snap", [
            python, str(scripts / "snap_by_kind.py"), "--source", str(fetched[MASTER]), "--out", str(snapped_dir),
            "--default-bits", str(plan["bits"]), "--group-size", str(plan["group_size"]), "--calibration", "rtn",
        ])  # fmt: skip
        if (snapped_dir / "snap_report.json").exists():
            shutil.copyfile(snapped_dir / "snap_report.json", out / "snap_report.json")
        if passed and plan["generate"]:
            description = {
                "model": str(snapped_dir), "revision": None, "requests": plan["input"],
                "out": str(out / "completions.jsonl"), "sanity": plan["sanity"], "concurrency": plan["concurrency"],
            }  # fmt: skip
            passed = step("generate", [python, str(scripts / "modal_train_eval.py"), json.dumps(description)])
        if passed and plan["score"]:
            scored = (
                ["--requests", plan["input"], "--completions", str(out / "completions.jsonl")]
                if plan["generate"]
                else ["--rows", plan["input"]]
            )
            passed = step("score", [
                python, str(scripts / "three_way_scorer.py"), "--teacher", str(fetched[TEACHER]),
                "--master", str(fetched[MASTER]), "--student", str(snapped_dir), *scored, "--out", str(out),
            ])  # fmt: skip
        summary["passed"] = passed
        if snapped_dir.exists():
            shutil.rmtree(snapped_dir)
    remote = output_mount / plan["remote_dir"]
    remote.mkdir(parents=True, exist_ok=True)
    for file in result_files(plan):
        if (out / file).exists():
            shutil.copyfile(out / file, remote / file)
    summary["seconds"] = round(time.monotonic() - started, 1)
    (remote / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def job_shell_command(job: str) -> str:
    """What the job runs: unpack the committed checkout, fetch the input and the plan, run the plan."""
    source = f"{OUTPUT_MOUNT}/{job_remote_dir(job)}/_inputs"
    return (
        f"mkdir -p {REMOTE_REPO} {WORK_DIR} && "
        f"tar -xzf {source}/{jobs.CODE_ARCHIVE_NAME} -C {REMOTE_REPO} && "
        f"cp {source}/input.jsonl {source}/plan.json {WORK_DIR}/ && "
        f"python3 {REMOTE_REPO}/scripts/edgethink/hf_jobs_pcd_diagnostics.py --in-job {WORK_DIR}/plan.json"
    )


def job_command(*, bucket: str, job: str, flavor: str, timeout: str, submit: bool = False) -> list[str]:
    """``hf jobs run`` for one diagnostic job, in the user's own namespace: no ``--namespace`` is ever passed."""
    if jobs.parse_duration(timeout) > vllm_jobs.MAX_TIMEOUT_SECONDS:
        raise ValueError(f"--timeout {timeout} is above the two-hour limit of a diagnostic job")
    return [
        "hf", "jobs", "run", "--detach" if submit else "--dry-run",
        "--name", job_name(job),
        "--flavor", flavor,
        "--timeout", timeout,
        "--secrets", "HF_TOKEN",
        "-e", "HF_HOME=/tmp/hf",
        "-v", f"{jobs.bucket_uri(bucket)}:{OUTPUT_MOUNT}",
        jobs.VLLM_IMAGE,
        "--",
        "bash", "-lc", job_shell_command(job),
    ]  # fmt: skip


def upload_inputs(
    archive: Path, source: Path, plan: dict[str, Any], *, bucket: str, stage: Path, run_cli: jobs.Runner
) -> list[str]:
    """Copy the code archive, the input and the plan into the job's directory of the bucket."""
    stage.mkdir(parents=True, exist_ok=True)
    planned = stage / f"pcd_{plan['job']}_plan.json"
    planned.write_text(json.dumps(plan) + "\n", encoding="utf-8", newline="\n")
    uploaded = []
    for local, name in ((archive, jobs.CODE_ARCHIVE_NAME), (source, "input.jsonl"), (planned, "plan.json")):
        destination = jobs.bucket_uri(bucket, f"{plan['remote_dir']}/_inputs/{name}")
        result = run_cli(["hf", "buckets", "cp", str(local), destination])
        if result.returncode != 0:
            detail = result.stderr.strip()[:300]
            raise RuntimeError(f"upload to {destination} failed (exit {result.returncode}): {detail}")
        uploaded.append(destination)
    return uploaded


def collect_results(
    job_id: str, plan: dict[str, Any], *, bucket: str, out_dir: Path, log_dir: Path,
    run_cli: jobs.Runner = jobs.run_cli,
) -> dict[str, Any]:
    """The job's log and record under ``log_dir`` and its files under ``out_dir``. Nothing raises."""
    log_dir.mkdir(parents=True, exist_ok=True)
    logs = run_cli(["hf", "jobs", "logs", job_id])
    log_path = log_dir / f"hf_pcd_{plan['job']}.log"
    log_path.write_text(logs.stdout + (f"\n[stderr]\n{logs.stderr}" if logs.stderr.strip() else ""), encoding="utf-8")
    record = jobs.job_record(job_id, run_cli)
    saved: dict[str, Any] = {
        "id": job_id, "log": str(log_path), "record": record, "cost": vllm_jobs.job_cost(record), "files": {},
    }  # fmt: skip
    for file in (*result_files(plan), "summary.json"):
        target = out_dir / file
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()  # a file of an earlier run must not be read as this one's
        copied = run_cli(["hf", "buckets", "cp", jobs.bucket_uri(bucket, f"{plan['remote_dir']}/{file}"), str(target)])
        saved["files"][file] = str(target) if copied.returncode == 0 and target.exists() else None
    summary = saved["files"]["summary.json"]
    saved["summary"] = json.loads(Path(summary).read_text(encoding="utf-8")) if summary else None
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--in-job", type=Path, default=None, help="inside the job: run this plan")
    parser.add_argument("--bucket", default=None, help="<user>/<bucket>, mounted at /outputs; it must be private")
    parser.add_argument("--job", default=None, choices=sorted(JOBS))
    parser.add_argument("--input", type=Path, default=None, help="local JSONL: rows to score or requests to answer")
    parser.add_argument("--sanity", type=Path, default=None, help="local JSON list of prompts checked first")
    parser.add_argument("--concurrency", type=int, default=96)
    parser.add_argument("--flavor", default="rtx-pro-6000", choices=sorted(vllm_jobs.DOLLARS_PER_HOUR))
    parser.add_argument("--timeout", default="1h", help="the job's own time limit, at most 2h")
    parser.add_argument("--submit", action="store_true", help="upload and submit (default: print, send nothing)")
    parser.add_argument("--wait", action="store_true", help="with --submit: watch, clean up, collect the results")
    parser.add_argument("--out-dir", type=Path, default=None, help="where --wait puts the results")
    parser.add_argument("--stage-dir", type=Path, default=jobs.DEFAULT_STAGE)
    parser.add_argument("--log-dir", type=Path, default=jobs.DEFAULT_LOG_DIR)
    return parser


def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv: Optional[Sequence[str]] = None, *, run_cli: jobs.Runner = jobs.run_cli) -> int:
    args = build_parser().parse_args(argv)
    if args.in_job is not None:
        summary = run_plan(json.loads(args.in_job.read_text(encoding="utf-8")))
        print(json.dumps(summary, indent=2), flush=True)
        return 0 if summary["passed"] else 1
    if not (args.bucket and args.job and args.input):
        raise SystemExit("--bucket, --job and --input are required")
    if args.wait and not args.submit:
        raise SystemExit("--wait needs --submit")
    try:
        jobs.check_bucket(args.bucket)
        source = vllm_jobs.require_uploadable(args.input)
        sanity = (
            json.loads(vllm_jobs.require_uploadable(args.sanity).read_text(encoding="utf-8")) if args.sanity else []
        )
        plan = build_plan(args.job, sanity=sanity, concurrency=args.concurrency)
        command = job_command(
            bucket=args.bucket, job=args.job, flavor=args.flavor, timeout=args.timeout, submit=args.submit
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if plan["generate"] and not sanity:
        raise SystemExit(f"job {args.job} answers requests: --sanity is required")
    rows = sum(1 for line in source.read_text(encoding="utf-8").splitlines() if line.strip())
    limit = jobs.parse_duration(args.timeout)
    ceiling = limit * vllm_jobs.DOLLARS_PER_HOUR[args.flavor] / 3600
    print(f"job {args.job}: {rows} rows of {source}; {args.flavor} for at most {args.timeout}: ${ceiling:.2f}")
    if not args.submit:
        print("# Dry run: nothing is uploaded and nothing is submitted.")
        print(shlex.join(command))
        return 0

    if shutil.which("hf") is None:
        raise SystemExit("the `hf` CLI is not on PATH: uv tool install 'huggingface_hub>=1.8.0', then hf auth login")
    dirty = jobs.tracked_changes()
    if dirty:
        raise SystemExit(f"{len(dirty)} tracked file(s) differ from HEAD and would not be in the archive: {dirty[:5]}")
    missing = uncommitted_job_scripts()
    if missing:
        raise SystemExit(f"HEAD does not hold {missing}: the job would not find them in its archive")
    archive = args.stage_dir / f"pcd_{args.job}_{jobs.CODE_ARCHIVE_NAME}"
    try:
        record = jobs.require_private_bucket(args.bucket, run_cli)
        print(f"bucket {record.get('id', args.bucket)}: private")
        packed = jobs.build_checkout_archive(archive)
        print(f"packed {packed['files']} committed files, {packed['bytes']:,} bytes, sha256 {packed['sha256'][:16]}")
        for destination in upload_inputs(
            archive, source, plan, bucket=args.bucket, stage=args.stage_dir, run_cli=run_cli
        ):
            print(f"uploaded {destination}")
    except RuntimeError as error:
        print(f"stopped before the job was submitted: {error}")
        return 2

    name = job_name(args.job)
    submitted_utc = _utc()
    try:
        print(shlex.join(command))
        job_id = jobs.submit_job(command, run_cli)
    except RuntimeError as error:
        print(f"submission failed: {error}")
        for leftover in jobs.active_jobs_named([name], run_cli):
            print(f"cancel {leftover}: {'sent' if jobs.cancel_job(leftover, run_cli) else 'not accepted'}")
        return 3
    print(f"job {job_id} submitted {submitted_utc}", flush=True)
    if not args.wait:
        print(f"To stop it: hf jobs cancel {job_id}")
        return 0

    outcome = vllm_jobs.wait_for_job(
        job_id, timeout_seconds=limit + jobs.WAIT_SLACK_SECONDS, run_cli=run_cli, sleep=time.sleep,
        clock=time.monotonic,
    )
    out_dir = args.out_dir or REPO_ROOT / "artifacts" / REMOTE_DIR / args.job
    saved = collect_results(job_id, plan, bucket=args.bucket, out_dir=out_dir, log_dir=args.log_dir, run_cli=run_cli)
    still_active = vllm_jobs.active_jobs(run_cli)
    passed = outcome["stage"] == "COMPLETED" and bool((saved["summary"] or {}).get("passed"))
    report = {
        "job": args.job, "name": name, "passed": passed, "submitted_utc": submitted_utc, "ended_utc": _utc(),
        "code_sha256": packed["sha256"], "rows": rows, "plan": plan, **outcome, **saved,
        "still_active": still_active,
    }  # fmt: skip
    report_path = args.log_dir / f"hf_pcd_{args.job}.json"
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    brief = {key: report[key] for key in ("job", "passed", "stage", "reason", "cancelled", "cost", "still_active")}
    brief["steps"] = (saved["summary"] or {}).get("steps", [])
    print(json.dumps(brief, indent=2, default=str))
    print(f"saved {report_path}; results in {out_dir}")
    if still_active is None:
        print("WARNING: the list of active jobs could not be read: check `hf jobs ps`")
    elif still_active:
        print(f"jobs still active: {still_active}")
    leftover = still_active is None or any(entry["name"] == name for entry in still_active)
    return 0 if passed and not leftover else 1


if __name__ == "__main__":
    sys.exit(main())
