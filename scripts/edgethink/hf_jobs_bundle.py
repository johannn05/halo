"""One Hugging Face job fed by a bundle of input files in the private bucket, with a hard dollar ceiling.

The job unpacks the committed checkout and its inputs from ``<remote>/_inputs/`` of the bucket onto its own disk,
runs one shell command and leaves what that command publishes under ``<remote>/``. The default is a dry run that
uploads and submits nothing. Used by the ECN auditor, the conventional W4 control and the depth-vs-breadth sentinel.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import hf_jobs_probe_sync as jobs  # noqa: E402
import hf_jobs_vllm as vllm_jobs  # noqa: E402

IO_DIR = "/tmp/bundle_io"
STAGING_GUARD_BYTES = int(82.5e9)


@dataclasses.dataclass(frozen=True)
class Bundle:
    """What one job is: its name, hardware, image, time limit, where it lives in the bucket and what it runs."""

    name: str
    flavor: str
    image: str
    timeout_minutes: int
    remote: str
    shell: str
    cap_dollars: float
    env: Mapping[str, str] = dataclasses.field(default_factory=dict)
    staged_bytes: int = 0
    # Secrets the job receives by name; hf reads each value from the local environment, never the command line.
    secrets: tuple[str, ...] = ("HF_TOKEN",)


def worst_case_dollars(bundle: Bundle) -> float:
    """What the job costs if it runs to its own time limit."""
    return bundle.timeout_minutes * vllm_jobs.DOLLARS_PER_HOUR[bundle.flavor] / 60.0


def require_within_cap(bundle: Bundle, spent_dollars: float = 0.0) -> float:
    """The worst-case total of ``bundle`` on top of ``spent_dollars``. Raises ``ValueError`` over the cap."""
    total = spent_dollars + worst_case_dollars(bundle)
    if total > bundle.cap_dollars + 1e-9:
        raise ValueError(
            f"{bundle.name}: ${spent_dollars:.2f} spent plus a ${worst_case_dollars(bundle):.2f} worst case is "
            f"${total:.2f}, over the ${bundle.cap_dollars:.2f} cap of its workstream"
        )
    return total


def require_staging_headroom(bucket_bytes: int, staged_bytes: int, guard: int = STAGING_GUARD_BYTES) -> int:
    """The bucket's size once the job has staged ``staged_bytes``. Raises ``ValueError`` at or over ``guard``."""
    peak = bucket_bytes + staged_bytes
    if peak >= guard:
        raise ValueError(
            f"the bucket would hold {peak / 1e9:.2f} GB ({bucket_bytes / 1e9:.2f} GB now, {staged_bytes / 1e9:.2f} "
            f"GB staged by the job), at or over the {guard / 1e9:.1f} GB guard"
        )
    return peak


def inputs_dir(bundle: Bundle) -> str:
    return f"{vllm_jobs.check_bucket_path(bundle.remote)}/_inputs"


def job_shell(bundle: Bundle) -> str:
    """Unpack the checkout and the inputs, then run the bundle's command with ``PYTHONPATH`` on the checkout."""
    source = f"{jobs.OUTPUT_MOUNT}/{inputs_dir(bundle)}"
    return (
        f"mkdir -p {jobs.REMOTE_REPO} {IO_DIR} && "
        f"tar -xzf {source}/{jobs.CODE_ARCHIVE_NAME} -C {jobs.REMOTE_REPO} && "
        f"cp -r {source}/. {IO_DIR}/ && cd {jobs.REMOTE_REPO} && "
        f"export PYTHONPATH={jobs.REMOTE_REPO}:/workspace && {bundle.shell}"
    )


def job_command(bundle: Bundle, bucket: str, *, submit: bool = False) -> list[str]:
    """``hf jobs run`` for ``bundle``: the one volume is the private bucket, the model cache stays on the job."""
    if bundle.flavor not in vllm_jobs.DOLLARS_PER_HOUR:
        raise ValueError(f"{bundle.flavor!r} has no listed price: {sorted(vllm_jobs.DOLLARS_PER_HOUR)}")
    environment = {"HF_HOME": "/tmp/hf", **bundle.env}
    return [
        "hf", "jobs", "run", "--detach" if submit else "--dry-run",
        "--name", bundle.name,
        "--flavor", bundle.flavor,
        "--timeout", f"{bundle.timeout_minutes}m",
        *(part for name in bundle.secrets for part in ("--secrets", name)),
        *(part for key, value in environment.items() for part in ("-e", f"{key}={value}")),
        "-v", f"{jobs.bucket_uri(bucket)}:{jobs.OUTPUT_MOUNT}",
        bundle.image,
        "--",
        "bash", "-lc", job_shell(bundle),
    ]  # fmt: skip


def describe(bundle: Bundle, bucket: str, uploads: Mapping[str, Path]) -> dict[str, Any]:
    """The dry-run record of a job: its command, its inputs and its cost at the time limit."""
    return {
        "name": bundle.name,
        "flavor": bundle.flavor,
        "image": bundle.image,
        "timeout_minutes": bundle.timeout_minutes,
        "worst_case_dollars": round(worst_case_dollars(bundle), 2),
        "cap_dollars": bundle.cap_dollars,
        "inputs": {name: str(path) for name, path in uploads.items()},
        "outputs": jobs.bucket_uri(bucket, bundle.remote),
        "staged_bytes": bundle.staged_bytes,
        "command": shlex.join(job_command(bundle, bucket)),
    }


def _upload(local: Path, destination: str, run_cli: jobs.Runner) -> None:
    verb = ["hf", "buckets", "sync"] if local.is_dir() else ["hf", "buckets", "cp"]
    result = run_cli([*verb, str(local), destination])
    if result.returncode != 0:
        raise RuntimeError(f"upload to {destination} failed (exit {result.returncode}): {result.stderr.strip()[:300]}")


def launch(
    bundle: Bundle,
    bucket: str,
    uploads: Mapping[str, Path],
    *,
    submit: bool = False,
    wait: bool = False,
    spent_dollars: float = 0.0,
    results: Sequence[str] = (),
    out_dir: Optional[Path] = None,
    log_dir: Path = jobs.DEFAULT_LOG_DIR,
    stage_dir: Path = jobs.DEFAULT_STAGE,
    run_cli: jobs.Runner = jobs.run_cli,
) -> dict[str, Any]:
    """Print the job (dry run) or upload its inputs and submit it; with ``wait`` watch it and fetch ``results``.

    Raises ``ValueError`` when the worst case crosses the cap or the staging guard, ``RuntimeError`` when the
    bucket is not private, a tracked file differs from ``HEAD`` or an upload fails. A file under ``reference/`` is
    never uploaded.
    """
    require_within_cap(bundle, spent_dollars)
    for path in uploads.values():
        if not Path(path).is_dir():
            vllm_jobs.require_uploadable(Path(path))
    record = describe(bundle, bucket, uploads)
    if not submit:
        return {**record, "submitted": False}
    if shutil.which("hf") is None:
        raise RuntimeError("the `hf` CLI is not on PATH")
    dirty = jobs.tracked_changes()
    if dirty:
        raise RuntimeError(f"{len(dirty)} tracked file(s) differ from HEAD and would not be in the archive: {dirty[:5]}")
    bucket_record = jobs.require_private_bucket(bucket, run_cli)
    require_staging_headroom(int(bucket_record.get("size") or 0), bundle.staged_bytes)
    archive_dir = stage_dir / f"{bundle.name}_{os.getpid()}"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_dir / jobs.CODE_ARCHIVE_NAME
    packed = jobs.build_checkout_archive(archive)
    try:
        for name, local in {jobs.CODE_ARCHIVE_NAME: archive, **uploads}.items():
            _upload(Path(local), jobs.bucket_uri(bucket, f"{inputs_dir(bundle)}/{name}"), run_cli)
    finally:
        shutil.rmtree(archive_dir, ignore_errors=True)
    job_id = jobs.submit_job(job_command(bundle, bucket, submit=True), run_cli)
    record |= {"submitted": True, "job_id": job_id, "code_sha256": packed["sha256"]}
    print(f"job {job_id} submitted ({bundle.name}); cancel: hf jobs cancel {job_id}", flush=True)
    if not wait:
        return record
    outcome = vllm_jobs.wait_for_job(
        job_id, timeout_seconds=bundle.timeout_minutes * 60 + jobs.WAIT_SLACK_SECONDS, run_cli=run_cli
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    logs = run_cli(["hf", "jobs", "logs", job_id])
    (log_dir / f"hf_{bundle.name}.log").write_text(logs.stdout, encoding="utf-8")
    job_record = jobs.job_record(job_id, run_cli)
    fetched = {}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in results:
            target = out_dir / name
            if target.exists():
                target.unlink()
            copied = run_cli(["hf", "buckets", "cp", jobs.bucket_uri(bucket, f"{bundle.remote}/{name}"), str(target)])
            fetched[name] = str(target) if copied.returncode == 0 and target.exists() else None
    record |= {**outcome, "cost": vllm_jobs.job_cost(job_record), "files": fetched,
               "still_active": vllm_jobs.active_jobs(run_cli)}  # fmt: skip
    (log_dir / f"hf_{bundle.name}.json").write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return record
