"""Batched generation on Hugging Face Jobs: one GPU job that serves a model with vLLM and answers a requests file.

    python scripts/edgethink/hf_jobs_vllm.py --bucket <user>/edgethink-runs --run concise_bf16 \
        --model google/gemma-4-E4B-it --revision <sha> --requests artifacts/generation/concise/requests.jsonl
    ... --submit --wait                                    # uploads, runs, saves the log, leaves no job behind

The job runs Halo's pinned vLLM image with the private bucket mounted at ``/outputs`` and nothing mounted from this
machine. It unpacks the committed checkout from the bucket and runs ``modal_train_eval.py`` under the image's
``python3``: the same server, sanity prompts and ``/v1/completions`` client as the Modal Sandbox, so a file answered
here and one answered there are answered the same way. The work happens on the job's own disk; the completions,
their summary and the server log are copied into ``generation/<run>/`` of the bucket when the client ends, whatever
its exit code.

``--model`` is a Hub id pinned by ``--revision``, or with ``--bucket-model`` a checkpoint directory inside the
bucket, copied to the job's disk before it is served.

The default is a dry run that prints the command. ``--submit`` reads the bucket back as private, uploads the code
archive, the requests and the job description, and submits the job detached; ``--wait`` then watches it, cancels it
in a ``finally`` block unless it ended by itself, saves its log and record under ``logs/``, downloads the results
and lists the jobs still active. The job's own time limit is capped at two hours.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shlex
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import hf_jobs_probe_sync as jobs  # noqa: E402

REPO_ROOT = jobs.REPO_ROOT
VLLM_IMAGE = jobs.VLLM_IMAGE
OUTPUT_MOUNT = jobs.OUTPUT_MOUNT
REMOTE_REPO = jobs.REMOTE_REPO
CLIENT_SCRIPT = f"{REMOTE_REPO}/scripts/edgethink/modal_train_eval.py"
WORK_DIR = "/tmp/generation"
MODEL_DIR = "/tmp/model"
RESULT_FILES = ("completions.jsonl", "completions.summary.json", "completions.server.log")
MAX_TIMEOUT_SECONDS = 2 * 3600.0
DEFAULT_TIMEOUT = "2h"
DOLLARS_PER_HOUR = {"h200": 5.00, "rtx-pro-6000": 2.75}  # `hf jobs hardware`, 3 December 2026
LOCAL_ONLY_DIRECTORIES = ("reference",)  # the sealed benchmarks: nothing under it is ever uploaded

Runner = jobs.Runner


def check_run_name(run: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", run or ""):
        raise ValueError(f"--run must be 1 to 48 of a-z, 0-9, '_' and '-', got {run!r}")
    return run


def job_name(run: str) -> str:
    return f"edgethink-vllm-{check_run_name(run)}"


def remote_dir(run: str) -> str:
    """Where a run's files sit inside the bucket."""
    return f"generation/{check_run_name(run)}"


def check_bucket_path(path: str) -> str:
    parts = Path(path).parts
    if not path or path.startswith(("/", "\\")) or ":" in path or ".." in parts:
        raise ValueError(f"{path!r} is not a path relative to the bucket")
    return path.replace("\\", "/").strip("/")


def require_uploadable(path: Path, repo: Path = REPO_ROOT) -> Path:
    """``path`` resolved, refused when it is missing or sits under a directory that never leaves this machine."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise ValueError(f"{path} is not a file")
    try:
        inside = resolved.relative_to(repo.resolve()).parts
    except ValueError:
        inside = ()
    if inside and inside[0] in LOCAL_ONLY_DIRECTORIES:
        raise ValueError(f"{path} is under {inside[0]}/, which is never uploaded")
    return resolved


def job_description(
    *, run: str, model: str, revision: Optional[str], sanity: Sequence[dict[str, Any]], concurrency: int
) -> dict[str, Any]:
    """What ``modal_train_eval.serve_and_generate`` reads inside the job. Every path is on the job's own disk."""
    check_run_name(run)
    return {
        "model": model,
        "revision": revision,
        "requests": f"{WORK_DIR}/requests.jsonl",
        "out": f"{WORK_DIR}/completions.jsonl",
        "sanity": list(sanity),
        "concurrency": int(concurrency),
    }


def generation_shell_command(run: str, bucket_model: Optional[str] = None) -> str:
    """What the job runs. The results are copied to the bucket whether the client passed or not, and the job
    ends with the client's exit code."""
    source = f"{OUTPUT_MOUNT}/{remote_dir(run)}"
    fetch_model = ""
    if bucket_model:
        fetch_model = f"cp -r {OUTPUT_MOUNT}/{check_bucket_path(bucket_model)} {MODEL_DIR} && "
    return (
        f"mkdir -p {REMOTE_REPO} {WORK_DIR} && "
        f"tar -xzf {OUTPUT_MOUNT}/{jobs.CODE_REMOTE_PATH} -C {REMOTE_REPO} && "
        f"cp {source}/requests.jsonl {source}/job.json {WORK_DIR}/ && "
        f"{fetch_model}"
        f'python3 {CLIENT_SCRIPT} "$(cat {WORK_DIR}/job.json)"; code=$?; '
        f"cp {WORK_DIR}/completions* {source}/; exit $code"
    )


def generation_job_command(
    *,
    bucket: str,
    run: str,
    flavor: str = "h200",
    timeout: str = DEFAULT_TIMEOUT,
    submit: bool = False,
    bucket_model: Optional[str] = None,
) -> list[str]:
    """``hf jobs run`` for one generation job. The one volume is the bucket; the model cache stays on the job's
    disk. The job runs in the user's own namespace: no ``--namespace`` is ever passed."""
    if jobs.parse_duration(timeout) > MAX_TIMEOUT_SECONDS:
        raise ValueError(f"--timeout {timeout} is above the two-hour limit of a generation job")
    return [
        "hf", "jobs", "run", "--detach" if submit else "--dry-run",
        "--name", job_name(run),
        "--flavor", flavor,
        "--timeout", timeout,
        "--secrets", "HF_TOKEN",
        "-e", "HF_HOME=/tmp/hf",
        "-v", f"{jobs.bucket_uri(bucket)}:{OUTPUT_MOUNT}",
        VLLM_IMAGE,
        "--",
        "bash", "-lc", generation_shell_command(run, bucket_model),
    ]  # fmt: skip


def upload_inputs(
    archive: Path, requests: Path, description: dict[str, Any], *, bucket: str, run: str, stage: Path, run_cli: Runner
) -> list[str]:
    """Copy the code archive, the requests and the job description into the bucket. Raises on a failed copy."""
    stage.mkdir(parents=True, exist_ok=True)
    described = stage / f"{run}_job.json"
    described.write_text(json.dumps(description) + "\n", encoding="utf-8", newline="\n")
    copies = [
        (archive, jobs.CODE_REMOTE_PATH),
        (requests, f"{remote_dir(run)}/requests.jsonl"),
        (described, f"{remote_dir(run)}/job.json"),
    ]
    uploaded = []
    for local, remote in copies:
        destination = jobs.bucket_uri(bucket, remote)
        result = run_cli(["hf", "buckets", "cp", str(local), destination])
        if result.returncode != 0:
            detail = result.stderr.strip()[:300]
            raise RuntimeError(f"upload to {destination} failed (exit {result.returncode}): {detail}")
        uploaded.append(destination)
    return uploaded


def wait_for_job(
    job_id: str,
    *,
    timeout_seconds: float,
    poll_seconds: float = jobs.POLL_SECONDS,
    run_cli: Runner = jobs.run_cli,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Watch the job to its end. Unless it ended by itself it is cancelled, in a ``finally`` block: after a
    timeout, a job that cannot be read, an error here and a keyboard interrupt alike."""
    outcome: dict[str, Any] = {"stage": None, "reason": None, "cancelled": None}
    ended = False
    started, failed_polls, last = clock(), 0, None
    try:
        while True:
            stage = jobs.job_stage(job_id, run_cli)
            if stage != last:
                log(f"[{clock() - started:6.0f} s] job {job_id}: {stage}")
                last = stage
            failed_polls = failed_polls + 1 if stage is None else 0
            outcome["stage"] = stage
            if stage in jobs.TERMINAL_STAGES:
                ended = True
                outcome["reason"] = f"the job ended: {stage}"
                break
            if failed_polls >= jobs.MAX_FAILED_POLLS:
                outcome["reason"] = f"the job could not be read {failed_polls} times in a row"
                break
            if clock() - started > timeout_seconds:
                outcome["reason"] = f"no end after {timeout_seconds:.0f} s"
                break
            sleep(poll_seconds)
    finally:
        if not ended:
            outcome["cancelled"] = jobs.cancel_job(job_id, run_cli)
            log(f"cancel {job_id}: {'sent' if outcome['cancelled'] else 'not accepted (it may have ended already)'}")
    outcome["seconds"] = round(clock() - started, 1)
    return outcome


def job_cost(record: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Seconds the job ran and what they cost at the flavor's listed price (``None`` for an unlisted flavor)."""
    record = record or {}
    seconds = (record.get("durations") or {}).get("running_secs")
    price = DOLLARS_PER_HOUR.get(record.get("flavor"))
    dollars = None if seconds is None or price is None else round(seconds * price / 3600, 4)
    return {"flavor": record.get("flavor"), "running_seconds": seconds, "dollars_per_hour": price, "dollars": dollars}


def active_jobs(run_cli: Runner = jobs.run_cli) -> Optional[list[dict[str, Any]]]:
    """Every running or scheduled job of the user, or ``None`` when the list could not be read."""
    result = run_cli(["hf", "jobs", "ls", "--json"])
    try:
        records = json.loads(result.stdout) if result.returncode == 0 else None
    except ValueError:
        records = None
    if not isinstance(records, list):
        return None
    return [
        {"id": record.get("id"), "name": record.get("name") or (record.get("labels") or {}).get("name")}
        for record in records
    ]


def collect_results(
    job_id: str, *, bucket: str, run: str, out_dir: Path, log_dir: Path, run_cli: Runner = jobs.run_cli
) -> dict[str, Any]:
    """The job's log and record under ``log_dir`` and its result files under ``out_dir``. Nothing here raises."""
    log_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs = run_cli(["hf", "jobs", "logs", job_id])
    log_path = log_dir / f"hf_vllm_{run}.log"
    log_path.write_text(logs.stdout + (f"\n[stderr]\n{logs.stderr}" if logs.stderr.strip() else ""), encoding="utf-8")
    record = jobs.job_record(job_id, run_cli)
    saved: dict[str, Any] = {"id": job_id, "log": str(log_path), "record": record, "cost": job_cost(record)}
    saved["files"] = {}
    for name in RESULT_FILES:
        target = out_dir / name
        if target.exists():
            target.unlink()  # a file of an earlier run must not be read as this one's
        copied = run_cli(["hf", "buckets", "cp", jobs.bucket_uri(bucket, f"{remote_dir(run)}/{name}"), str(target)])
        saved["files"][name] = str(target) if copied.returncode == 0 and target.exists() else None
    summary = saved["files"]["completions.summary.json"]
    saved["summary"] = json.loads(Path(summary).read_text(encoding="utf-8")) if summary else None
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bucket", required=True, help="<user>/<bucket>, mounted at /outputs; it must be private")
    parser.add_argument("--run", required=True, help="name of the run: generation/<run>/ in the bucket")
    parser.add_argument("--model", default=None, help="Hub id of the model to serve (with --revision)")
    parser.add_argument("--revision", default=None, help="commit of --model; required with it")
    parser.add_argument("--bucket-model", default=None, help="a checkpoint directory inside the bucket, instead")
    parser.add_argument("--requests", required=True, type=Path, help="local JSONL of rendered requests")
    parser.add_argument("--sanity", type=Path, default=None, help="local JSON list of prompts checked first")
    parser.add_argument("--concurrency", type=int, default=96)
    parser.add_argument("--flavor", default="h200", choices=sorted(DOLLARS_PER_HOUR))
    parser.add_argument("--timeout", default=DEFAULT_TIMEOUT, help="the job's own time limit, at most 2h")
    parser.add_argument("--submit", action="store_true", help="upload and submit (default: print, send nothing)")
    parser.add_argument("--wait", action="store_true", help="with --submit: watch, clean up, collect the results")
    parser.add_argument("--out-dir", type=Path, default=None, help="where --wait puts the results")
    parser.add_argument("--stage-dir", type=Path, default=jobs.DEFAULT_STAGE)
    parser.add_argument("--log-dir", type=Path, default=jobs.DEFAULT_LOG_DIR)
    return parser


def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv: Optional[Sequence[str]] = None, *, run_cli: Runner = jobs.run_cli) -> int:
    args = build_parser().parse_args(argv)
    if args.wait and not args.submit:
        raise SystemExit("--wait needs --submit")
    if bool(args.model) == bool(args.bucket_model):
        raise SystemExit("give --model with --revision, or --bucket-model, not both and not neither")
    if args.model and not args.revision:
        raise SystemExit("--model needs --revision: a Hub model is served at a pinned commit only")
    try:
        jobs.check_bucket(args.bucket)
        requests = require_uploadable(args.requests)
        sanity = json.loads(require_uploadable(args.sanity).read_text(encoding="utf-8")) if args.sanity else []
        command = generation_job_command(
            bucket=args.bucket, run=args.run, flavor=args.flavor, timeout=args.timeout, submit=args.submit,
            bucket_model=args.bucket_model,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None
    description = job_description(
        run=args.run, model=MODEL_DIR if args.bucket_model else args.model, revision=args.revision, sanity=sanity,
        concurrency=args.concurrency,
    )
    rows = sum(1 for line in requests.read_text(encoding="utf-8").splitlines() if line.strip())
    limit = jobs.parse_duration(args.timeout)
    ceiling = limit * DOLLARS_PER_HOUR[args.flavor] / 3600
    print(f"{rows} requests, {len(sanity)} sanity prompts; {args.flavor} for at most {args.timeout}: ${ceiling:.2f}")
    if not args.submit:
        print("# Dry run: nothing is uploaded and nothing is submitted. With --submit the bucket is read back as")
        print(f"# private, then the code archive, the requests and the job description go to {args.bucket}.")
        print(shlex.join(command))
        return 0

    if shutil.which("hf") is None:
        raise SystemExit("the `hf` CLI is not on PATH: uv tool install 'huggingface_hub>=1.8.0', then hf auth login")
    dirty = jobs.tracked_changes()
    if dirty:
        raise SystemExit(f"{len(dirty)} tracked file(s) differ from HEAD and would not be in the archive: {dirty[:5]}")
    archive = args.stage_dir / jobs.CODE_ARCHIVE_NAME
    try:
        record = jobs.require_private_bucket(args.bucket, run_cli)
        print(f"bucket {record.get('id', args.bucket)}: private")
        packed = jobs.build_checkout_archive(archive)
        print(f"packed {packed['files']} committed files, {packed['bytes']:,} bytes, sha256 {packed['sha256'][:16]}")
        for destination in upload_inputs(
            archive, requests, description, bucket=args.bucket, run=args.run, stage=args.stage_dir, run_cli=run_cli
        ):
            print(f"uploaded {destination}")
    except RuntimeError as error:
        print(f"stopped before the job was submitted: {error}")
        return 2

    name = job_name(args.run)
    submitted_utc = _utc()
    try:
        print(shlex.join(command))
        job_id = jobs.submit_job(command, run_cli)
    except RuntimeError as error:
        print(f"submission failed: {error}")
        for leftover in jobs.active_jobs_named([name], run_cli):
            print(f"cancel {leftover}: {'sent' if jobs.cancel_job(leftover, run_cli) else 'not accepted'}")
        return 3
    print(f"job {job_id} submitted {submitted_utc}")
    if not args.wait:
        print(f"Results: {jobs.bucket_uri(args.bucket, remote_dir(args.run))}. To stop it: hf jobs cancel {job_id}")
        return 0

    outcome = wait_for_job(
        job_id, timeout_seconds=limit + jobs.WAIT_SLACK_SECONDS, run_cli=run_cli, sleep=time.sleep
    )
    out_dir = args.out_dir or REPO_ROOT / "artifacts" / "generation" / args.run
    saved = collect_results(
        job_id, bucket=args.bucket, run=args.run, out_dir=out_dir, log_dir=args.log_dir, run_cli=run_cli
    )
    still_active = active_jobs(run_cli)
    passed = outcome["stage"] == "COMPLETED" and bool((saved["summary"] or {}).get("passed"))
    report = {
        "run": args.run, "job": name, "passed": passed, "submitted_utc": submitted_utc, "ended_utc": _utc(),
        "code_sha256": packed["sha256"], "requests": rows, **outcome, **saved, "still_active": still_active,
    }  # fmt: skip
    report_path = args.log_dir / f"hf_vllm_{args.run}.json"
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    brief = {key: report[key] for key in ("run", "passed", "stage", "reason", "cancelled", "cost", "still_active")}
    summary = saved["summary"] or {}
    brief |= {key: summary.get(key) for key in ("tokens_per_second", "completion_tokens", "failed_requests", "error")}
    print(json.dumps(brief, indent=2, default=str))
    print(f"saved {report_path}; results in {out_dir}")
    if still_active is None:
        print("WARNING: the list of active jobs could not be read: check `hf jobs ls`")
    elif still_active:
        print(f"jobs still active: {still_active}")
    leftover = still_active is None or any(entry["name"] == name for entry in still_active)
    return 0 if passed and not leftover else 1


if __name__ == "__main__":
    sys.exit(main())
