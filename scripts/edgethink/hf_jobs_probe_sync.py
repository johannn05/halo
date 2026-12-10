"""Gate 2 on Hugging Face Jobs: a vLLM server and the ``probe-sync`` trainer as two jobs in one network group.

    python scripts/edgethink/hf_jobs_probe_sync.py --bucket <user>/edgethink-runs                   # prints only
    python scripts/edgethink/hf_jobs_probe_sync.py --bucket <user>/edgethink-runs --submit --wait   # runs, cleans up

Follows "Online GRPO in a network group" in ``human-docs/huggingface-jobs.md``: jobs that share a
``--network-group`` reach each other on any port, the server under its ``--network-alias``.

Job 1, ``vllm``: Halo's pinned vLLM image serving ``google/gemma-4-E4B-it`` at a fixed revision in BF16, with the
NCCL weight-transfer backend and the development routes on. The image has no bare ``python``; the job runs
``vllm serve``. It mounts nothing.

Job 2, ``trainer``: Halo's Hopper image with the bucket mounted at ``/outputs``. It unpacks this checkout from the
bucket into ``/tmp/edgethink``, runs ``gate12_probe.py probe-sync`` against
``http://${HF_NETWORK_GROUP_PREFIX}vllm:8000`` and writes its report to ``/outputs/gate2/probe_sync.json``.

How the code gets there. Nothing is mounted from this machine: ``hf jobs run -v <local dir>`` would sync the
directory to a bucket of the CLI's choosing, and a personal bucket is public unless made private. Instead the
committed tree (``git archive HEAD``: no ``.git``, no logs, artifacts or untracked files, regular files only) is
packed into one ``.tar.gz`` and copied into the bucket named by ``--bucket``, after that bucket was read back as
private. A bucket that is public, or cannot be read, stops the submission.

The default is a dry run: both ``hf jobs run`` commands are printed and nothing is sent. ``--submit`` uploads the
archive and submits the server, then the trainer. With ``--wait`` the script then watches both jobs until the
trainer ends, the server ends first, or the time runs out, and cancels the server in a ``finally`` block whatever
happened, so no GPU is left running; it then saves both job logs, the job records and the report under ``logs/``.
Without ``--wait`` the server keeps running until it is cancelled by hand or reaches its timeout.

``--secrets HF_TOKEN`` passes the token by name: the ``hf`` CLI fills the value from ``hf auth login`` (or from
``HF_TOKEN`` in the environment) and it is never printed here.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "google/gemma-4-E4B-it"
MODEL_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
NETWORK_GROUP = "edgethink-gate2"
VLLM_ALIAS = "vllm"
VLLM_PORT = 8000
# The checkpoint advertises a 131,072-token context; the probe's rows are a few hundred tokens.
VLLM_MAX_MODEL_LEN = 16384
VLLM_GPU_MEMORY_UTILIZATION = "0.85"  # docker-compose.vllm.yml
REMOTE_REPO = "/tmp/edgethink"
OUTPUT_MOUNT = "/outputs"
CODE_ARCHIVE_NAME = "edgethink_checkout.tar.gz"
CODE_REMOTE_PATH = f"code/{CODE_ARCHIVE_NAME}"
REPORT_REMOTE_PATH = "gate2/probe_sync.json"
REPORT_PATH = f"{OUTPUT_MOUNT}/{REPORT_REMOTE_PATH}"
DEFAULT_STAGE = REPO_ROOT / "artifacts" / "hf_jobs_checkout"
DEFAULT_LOG_DIR = REPO_ROOT / "logs"
DEFAULT_TIMEOUT = "1h"
TERMINAL_STAGES = ("COMPLETED", "CANCELED", "ERROR", "DELETED")
POLL_SECONDS = 20.0
WAIT_SLACK_SECONDS = 600.0
MAX_FAILED_POLLS = 5

Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]


def _mode_flag(submit: bool) -> str:
    return "--detach" if submit else "--dry-run"


def check_bucket(bucket: str) -> str:
    if not bucket or bucket.count("/") != 1 or bucket.startswith("/") or bucket.endswith("/"):
        raise ValueError(f"--bucket must be <user>/<bucket>, got {bucket!r}")
    return bucket


def bucket_uri(bucket: str, path: str = "") -> str:
    return f"hf://buckets/{check_bucket(bucket)}" + (f"/{path}" if path else "")


def _namespace(namespace: Optional[str]) -> list[str]:
    return ["--namespace", namespace] if namespace else []


def vllm_job_command(
    *, flavor: str = "h200", timeout: str = DEFAULT_TIMEOUT, submit: bool = False, namespace: Optional[str] = None
) -> list[str]:
    """``hf jobs run`` for the rollout server. It mounts no volume: one job writes the bucket, not two."""
    return [
        "hf", "jobs", "run", _mode_flag(submit),
        "--name", f"{NETWORK_GROUP}-vllm",
        "--flavor", flavor,
        "--timeout", timeout,
        *_namespace(namespace),
        "--network-group", NETWORK_GROUP,
        "--network-alias", VLLM_ALIAS,
        "-e", "VLLM_SERVER_DEV_MODE=1",
        "-e", "NCCL_DEBUG=WARN",
        "--secrets", "HF_TOKEN",
        VLLM_IMAGE,
        "--",
        "vllm", "serve", MODEL_ID,
        "--revision", MODEL_REVISION,
        "--port", str(VLLM_PORT),
        "--dtype", "bfloat16",
        "--max-model-len", str(VLLM_MAX_MODEL_LEN),
        "--gpu-memory-utilization", VLLM_GPU_MEMORY_UTILIZATION,
        "--weight-transfer-config", '{"backend":"nccl"}',
        "--return-tokens-as-token-ids",
        "--logprobs-mode", "processed_logprobs",
        "--enable-prefix-caching",
    ]  # fmt: skip


def probe_sync_shell_command(extra_probe_args: Sequence[str] = ()) -> str:
    """What the trainer job runs: unpack the checkout from the bucket, then the probe. The server's host name is
    expanded inside the job, not here."""
    url = f'"http://${{HF_NETWORK_GROUP_PREFIX}}{VLLM_ALIAS}:{VLLM_PORT}"'
    extra = "".join(f" {shlex.quote(argument)}" for argument in extra_probe_args)
    return (
        f"mkdir -p {REMOTE_REPO} && tar -xzf {OUTPUT_MOUNT}/{CODE_REMOTE_PATH} -C {REMOTE_REPO} && "
        f"PYTHONPATH={REMOTE_REPO}:/workspace python {REMOTE_REPO}/scripts/edgethink/gate12_probe.py probe-sync "
        f"--vllm-url {url} --out {REPORT_PATH}{extra}"
    )


def trainer_job_command(
    *,
    bucket: str,
    flavor: str = "h200",
    timeout: str = DEFAULT_TIMEOUT,
    submit: bool = False,
    extra_probe_args: Sequence[str] = (),
    namespace: Optional[str] = None,
) -> list[str]:
    """``hf jobs run`` for the probe. The one volume is the bucket itself; no local directory is mounted.

    The model cache stays on the job's own disk (``HF_HOME=/tmp/hf``): the 16 GB checkpoint is not written into
    the bucket.
    """
    return [
        "hf", "jobs", "run", _mode_flag(submit),
        "--name", f"{NETWORK_GROUP}-trainer",
        "--flavor", flavor,
        "--timeout", timeout,
        *_namespace(namespace),
        "--network-group", NETWORK_GROUP,
        "--secrets", "HF_TOKEN",
        "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "-e", "CUDA_DEVICE_MAX_CONNECTIONS=1",
        "-e", "NCCL_DEBUG=WARN",
        "-e", "HF_HOME=/tmp/hf",
        "-v", f"{bucket_uri(bucket)}:{OUTPUT_MOUNT}",
        TRAINER_IMAGE,
        "--",
        "bash", "-lc", probe_sync_shell_command(extra_probe_args),
    ]  # fmt: skip


def build_checkout_archive(destination: Path, repo: Path = REPO_ROOT, ref: str = "HEAD") -> dict[str, Any]:
    """Pack the tree of ``ref`` into the gzipped tar ``destination`` and say what went in.

    Only committed files are packed, so nothing untracked or ignored can be uploaded by accident. Symlinks (Halo's
    own two) are left out: they point at ``skills/``, which no probe reads. The bytes are the committed ones
    (``core.autocrlf`` is switched off for the export), and the archive is deterministic: members in name order
    with the commit's time and no owner, and a gzip header without a timestamp.
    """
    exported = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-C", str(repo), "archive", "--format=tar", ref],
        capture_output=True,
        check=True,
    )
    buffer = io.BytesIO()
    files, skipped = 0, []
    with tarfile.open(fileobj=io.BytesIO(exported.stdout)) as source, tarfile.open(
        fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT
    ) as target:
        for member in sorted(source.getmembers(), key=lambda entry: entry.name):
            if member.isdir():
                continue  # directories come with their files
            if not member.isfile():
                skipped.append(member.name)
                continue
            info = tarfile.TarInfo(member.name)
            info.size, info.mtime, info.mode = member.size, member.mtime, 0o755 if member.mode & 0o100 else 0o644
            target.addfile(info, source.extractfile(member))
            files += 1
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed:
        packed.write(buffer.getvalue())
    payload = destination.read_bytes()
    return {
        "path": str(destination),
        "files": files,
        "skipped_links": skipped,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def tracked_changes(repo: Path = REPO_ROOT) -> list[str]:
    """Tracked files that differ from ``HEAD``: what ``git archive HEAD`` would silently leave behind."""
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True
    )
    return [line for line in status.stdout.splitlines() if line.strip()]


def run_cli(command: Sequence[str]) -> "subprocess.CompletedProcess[str]":
    """Run an ``hf`` command and capture its output as UTF-8. The environment is passed on, never printed."""
    environment = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        list(command), capture_output=True, text=True, encoding="utf-8", errors="replace", env=environment
    )


def _json_objects(text: str) -> list[dict[str, Any]]:
    """Every JSON object in ``text``: the whole of it as an object or a list, or one object per line."""
    try:
        loaded = json.loads(text)
    except ValueError:
        loaded = []
        for line in text.splitlines():
            line = line.strip()
            if line.startswith(("{", "[")):
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                loaded += value if isinstance(value, list) else [value]
    if isinstance(loaded, dict):
        loaded = [loaded]
    return [entry for entry in loaded if isinstance(entry, dict)] if isinstance(loaded, list) else []


def require_private_bucket(bucket: str, run: Runner = run_cli) -> dict[str, Any]:
    """The bucket's record, read back from the Hub. Raises unless it exists and says ``private: true``."""
    result = run(["hf", "buckets", "info", check_bucket(bucket), "--json"])
    records = _json_objects(result.stdout) if result.returncode == 0 else []
    if not records:
        detail = result.stderr.strip()[:300]
        raise RuntimeError(f"bucket {bucket} could not be read (exit {result.returncode}): {detail}")
    if records[0].get("private") is not True:
        private = records[0].get("private")
        raise RuntimeError(f"bucket {bucket} is not private ({private!r}): nothing is uploaded to it")
    return records[0]


def upload_checkout(archive: Path, bucket: str, run: Runner = run_cli) -> str:
    destination = bucket_uri(bucket, CODE_REMOTE_PATH)
    result = run(["hf", "buckets", "cp", str(archive), destination])
    if result.returncode != 0:
        raise RuntimeError(f"upload to {destination} failed (exit {result.returncode}): {result.stderr.strip()[:300]}")
    return destination


def submit_job(command: Sequence[str], run: Runner = run_cli) -> str:
    """Submit one detached job and return its id. ``--json`` is added so the id can be read reliably."""
    command = list(command)
    image_at = command.index("--") - 1
    result = run(command[:image_at] + ["--json"] + command[image_at:])
    if result.returncode != 0:
        detail = (result.stderr.strip() or result.stdout.strip())[-600:]
        raise RuntimeError(f"`{command[5]}` was not submitted (exit {result.returncode}): {detail}")
    for record in _json_objects(result.stdout):
        if record.get("id"):
            return str(record["id"])
    match = re.search(r"\b[0-9a-f]{24}\b", result.stdout)
    if match is None:
        raise RuntimeError(f"`{command[5]}` was submitted but no job id could be read from: {result.stdout[-300:]!r}")
    return match.group(0)


def job_record(job_id: str, run: Runner = run_cli, namespace: Optional[str] = None) -> Optional[dict[str, Any]]:
    result = run(["hf", "jobs", "inspect", job_id, *_namespace(namespace), "--json"])
    records = _json_objects(result.stdout) if result.returncode == 0 else []
    return records[0] if records else None


def job_stage(job_id: str, run: Runner = run_cli, namespace: Optional[str] = None) -> Optional[str]:
    """``RUNNING``, ``COMPLETED`` and so on, or ``None`` when the job could not be read this time."""
    record = job_record(job_id, run, namespace)
    stage = ((record or {}).get("status") or {}).get("stage")
    return str(stage).upper() if stage else None


def cancel_job(job_id: str, run: Runner = run_cli, namespace: Optional[str] = None) -> bool:
    return run(["hf", "jobs", "cancel", job_id, *_namespace(namespace)]).returncode == 0


def active_jobs_named(names: Sequence[str], run: Runner = run_cli, namespace: Optional[str] = None) -> list[str]:
    """Ids of the running or scheduled jobs carrying one of ``names``: the net under a job id that was never read."""
    result = run(["hf", "jobs", "ls", *_namespace(namespace), "--json"])
    found = []
    for record in _json_objects(result.stdout) if result.returncode == 0 else []:
        name = record.get("name") or (record.get("labels") or {}).get("name")
        if name in names and record.get("id"):
            found.append(str(record["id"]))
    return found


def parse_duration(text: str) -> float:
    """``90``, ``90s``, ``30m``, ``1h`` or ``2d`` in seconds, as ``hf jobs run --timeout`` reads them."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", text)
    if match is None:
        raise ValueError(f"unreadable duration {text!r}")
    return float(match.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[match.group(2)]


def wait_and_cleanup(
    trainer_id: str,
    vllm_id: str,
    *,
    timeout_seconds: float,
    poll_seconds: float = POLL_SECONDS,
    run: Runner = run_cli,
    namespace: Optional[str] = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Watch both jobs until the trainer ends, then cancel the server whatever happened.

    The watch also ends when the server ends first (the trainer could then only wait for it) and when
    ``timeout_seconds`` pass or the jobs cannot be read ``MAX_FAILED_POLLS`` times in a row; in those cases the
    trainer is cancelled as well. The cancellation of the server sits in a ``finally`` block: it runs after a
    normal end, a failed trainer, an error in this function and a keyboard interrupt alike.
    """
    outcome: dict[str, Any] = {"trainer_stage": None, "vllm_stage": None, "reason": None, "cancelled": []}
    trainer_done = False
    started, failed_polls, last = clock(), 0, (None, None)
    try:
        while True:
            stages = (job_stage(trainer_id, run, namespace), job_stage(vllm_id, run, namespace))
            if stages != last:
                log(f"[{clock() - started:6.0f} s] trainer {stages[0]}, vllm {stages[1]}")
                last = stages
            failed_polls = failed_polls + 1 if stages[0] is None else 0
            outcome["trainer_stage"], outcome["vllm_stage"] = stages
            if stages[0] in TERMINAL_STAGES:
                trainer_done = True
                outcome["reason"] = f"the trainer ended: {stages[0]}"
                break
            if stages[1] in TERMINAL_STAGES:
                outcome["reason"] = f"the vLLM job ended before the trainer ({stages[1]})"
                break
            if failed_polls >= MAX_FAILED_POLLS:
                outcome["reason"] = f"the trainer job could not be read {failed_polls} times in a row"
                break
            if clock() - started > timeout_seconds:
                outcome["reason"] = f"no end after {timeout_seconds:.0f} s"
                break
            sleep(poll_seconds)
    finally:
        # The server never ends by itself. Cancelled first: it is the job that would otherwise run to its timeout.
        for label, job_id, needed in (("vllm", vllm_id, True), ("trainer", trainer_id, not trainer_done)):
            if needed:
                cancelled = cancel_job(job_id, run, namespace)
                outcome["cancelled"].append({"job": label, "id": job_id, "accepted": cancelled})
                log(f"cancel {label} {job_id}: {'sent' if cancelled else 'not accepted (it may have ended already)'}")
    outcome["seconds"] = round(clock() - started, 1)
    return outcome


def collect_results(
    trainer_id: str,
    vllm_id: str,
    bucket: str,
    log_dir: Path,
    *,
    run: Runner = run_cli,
    namespace: Optional[str] = None,
) -> dict[str, Any]:
    """Both job logs, both job records and the report, saved under ``log_dir``. Nothing here can fail the run."""
    log_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Any] = {"jobs": {}}
    for label, job_id in (("vllm", vllm_id), ("trainer", trainer_id)):
        logs = run(["hf", "jobs", "logs", job_id, *_namespace(namespace)])
        path = log_dir / f"hf_probe_sync_{label}.log"
        path.write_text(logs.stdout + (f"\n[stderr]\n{logs.stderr}" if logs.stderr.strip() else ""), encoding="utf-8")
        saved["jobs"][label] = {"id": job_id, "log": str(path), "record": job_record(job_id, run, namespace)}
    report = log_dir / "hf_probe_sync.json"
    if report.exists():
        report.unlink()  # a report from an earlier run must not be read as this one's
    copied = run(["hf", "buckets", "cp", bucket_uri(bucket, REPORT_REMOTE_PATH), str(report)])
    saved["report"] = str(report) if copied.returncode == 0 and report.exists() else None
    (log_dir / "hf_probe_sync_jobs.json").write_text(json.dumps(saved, indent=2, default=str) + "\n", encoding="utf-8")
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bucket", required=True, help="<user>/<bucket>, mounted at /outputs; it must be private")
    parser.add_argument("--submit", action="store_true", help="submit both jobs (default: print them, send nothing)")
    parser.add_argument("--dry-run", action="store_true", help="the default; accepted so the intent can be stated")
    parser.add_argument(
        "--wait", action="store_true", help="with --submit: watch the jobs, cancel the server, save the logs"
    )
    parser.add_argument("--flavor-vllm", default="h200")
    parser.add_argument("--flavor-trainer", default="h200")
    parser.add_argument("--timeout", default=DEFAULT_TIMEOUT, help="each job's own time limit (default 1h)")
    parser.add_argument("--namespace", default=None, help="run the jobs under this namespace instead of the user's")
    parser.add_argument("--stage-dir", default=str(DEFAULT_STAGE), help="where --submit writes the code archive")
    parser.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR), help="where --wait saves logs and the report")
    parser.add_argument("--allow-dirty", action="store_true", help="submit although tracked files differ from HEAD")
    parser.add_argument("probe_args", nargs="*", help="extra arguments for probe-sync, after a --")
    return parser


def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv: Optional[Sequence[str]] = None, *, run: Runner = run_cli) -> int:
    args = build_parser().parse_args(argv)
    if args.submit and args.dry_run:
        raise SystemExit("--submit and --dry-run exclude each other")
    if args.wait and not args.submit:
        raise SystemExit("--wait needs --submit")
    try:
        check_bucket(args.bucket)
        parse_duration(args.timeout)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    archive = Path(args.stage_dir) / CODE_ARCHIVE_NAME
    common = {"timeout": args.timeout, "submit": args.submit, "namespace": args.namespace}
    vllm = vllm_job_command(flavor=args.flavor_vllm, **common)
    trainer = trainer_job_command(
        bucket=args.bucket, flavor=args.flavor_trainer, extra_probe_args=args.probe_args, **common
    )
    if not args.submit:
        print("# Dry run: nothing is uploaded and nothing is submitted. With --submit:")
        print(f"#   1. {args.bucket} is read back and must be private;")
        print(f"#   2. git archive HEAD is packed into {archive}")
        print(f"#      and copied to {bucket_uri(args.bucket, CODE_REMOTE_PATH)};")
        print("#   3. the two commands below are sent detached. --wait then cancels the server when the trainer ends.")
        print(f"# Report: {bucket_uri(args.bucket, REPORT_REMOTE_PATH)}")
        print("# Submit through this script, not by pasting into Git Bash: MSYS rewrites arguments such as")
        print("# HF_HOME=/tmp/hf into Windows paths before `hf` sees them. This script starts `hf` directly.")
        for command in (vllm, trainer):
            print(shlex.join(command))
        return 0

    if shutil.which("hf") is None:
        raise SystemExit("the `hf` CLI is not on PATH: uv tool install 'huggingface_hub>=1.8.0', then hf auth login")
    dirty = tracked_changes()
    if dirty and not args.allow_dirty:
        raise SystemExit(
            f"{len(dirty)} tracked file(s) differ from HEAD and would not be in the archive; commit first "
            f"(or --allow-dirty): {dirty[:5]}"
        )
    try:
        record = require_private_bucket(args.bucket, run)
        print(f"bucket {record.get('id', args.bucket)}: private")
        packed = build_checkout_archive(archive)
        print(f"packed {packed['files']} committed files, {packed['bytes']:,} bytes, sha256 {packed['sha256'][:16]}")
        print(f"uploaded to {upload_checkout(archive, args.bucket, run)}")
    except RuntimeError as error:
        print(f"stopped before any job was submitted: {error}")
        return 2

    names = (f"{NETWORK_GROUP}-vllm", f"{NETWORK_GROUP}-trainer")
    vllm_id = trainer_id = None
    submitted_utc = _utc()
    try:
        print(shlex.join(vllm))
        vllm_id = submit_job(vllm, run)
        print(f"vllm job {vllm_id}")
        print(shlex.join(trainer))
        trainer_id = submit_job(trainer, run)
        print(f"trainer job {trainer_id}")
    except RuntimeError as error:
        print(f"submission failed: {error}")
        # Whatever did start must not stay: by id where one was read, and by name for one that was not.
        started = [job_id for job_id in (vllm_id, trainer_id) if job_id]
        for job_id in dict.fromkeys(started + active_jobs_named(names, run, args.namespace)):
            print(f"cancel {job_id}: {'sent' if cancel_job(job_id, run, args.namespace) else 'not accepted'}")
        return 3

    if not args.wait:
        print(f"submitted {submitted_utc}. Report: {bucket_uri(args.bucket, REPORT_REMOTE_PATH)}")
        print(f"The server does not end by itself: hf jobs cancel {vllm_id}")
        return 0

    limit = parse_duration(args.timeout) + WAIT_SLACK_SECONDS
    outcome = wait_and_cleanup(trainer_id, vllm_id, timeout_seconds=limit, run=run, namespace=args.namespace)
    saved = collect_results(trainer_id, vllm_id, args.bucket, Path(args.log_dir), run=run, namespace=args.namespace)
    leftover = active_jobs_named(names, run, args.namespace)
    summary = {"submitted_utc": submitted_utc, "ended_utc": _utc(), **outcome, "still_active": leftover}
    print(json.dumps(summary, indent=2))
    print(f"logs and job records: {args.log_dir}; report: {saved['report'] or 'not written'}")
    if leftover:
        print(f"WARNING: still active after the cancel: {leftover}")
    return 0 if outcome["trainer_stage"] == "COMPLETED" and not leftover else 1


if __name__ == "__main__":
    sys.exit(main())
