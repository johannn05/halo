"""The activation-weighted calibration on Hugging Face Jobs: moments, snaps, a teacher-KL probe and two served snaps.

    python scripts/edgethink/hf_jobs_act_calibration.py --bucket <user>/<bucket> --job act_full \
        --rows-dir artifacts/act_calibration/rows --requests artifacts/generation/snap_sweep/requests.jsonl \
        --sanity artifacts/generation/sanity.json                      # prints the job; --submit --wait runs it

``calibration_jobs`` of ``configs/edgethink/snap_sweep.json`` names, per job, the sweep variants that are snapped
and probed and those of them that are also served. One GPU job in Halo's vLLM image, the private bucket its only
mount: it fetches the stock model, collects the input moments of the 258 decoder linears on the calibration rows
(``activation_moments.py``), snaps every variant with them (``snap_by_kind.py``), scores all of them against the
teacher on the probe rows (``teacher_kl_probe.py``) and answers the requests with the served ones. The moments,
each searched variant's clipping factors and their SHA-256 go to ``calibration/<job>/`` of the bucket; a served
variant's completions go where the sweep puts them. No snapped checkpoint outlives the job.

A diagnostic: nothing here trains, and the active grid is not what the variants are on. The default is a dry run.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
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

REPO_ROOT = jobs.REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quantization.mixed_precision import SEARCHED_CALIBRATIONS  # noqa: E402

OUTPUT_MOUNT = jobs.OUTPUT_MOUNT
REMOTE_REPO = jobs.REMOTE_REPO
SCRIPTS = Path(__file__).resolve().parent
REMOTE_ROOT = "calibration"
WORK_DIR = "/tmp/act"
SNAPPED_ROOT = "/tmp/act_snapped"
CHECKPOINT_BYTES = 17 * 10**9  # room one BF16 checkpoint needs on the job's disk
ROW_FILES = ("calibration_rows.jsonl", "probe_rows.jsonl")
JOB_SCRIPTS = (
    "hf_jobs_act_calibration.py", "activation_moments.py", "snap_by_kind.py", "teacher_kl_probe.py",
    "modal_train_eval.py", "three_way_scorer.py",
)  # fmt: skip
MOMENT_FILES = ("activation_moments.safetensors", "moments_report.json")
CHECKSUMS_NAME = "checksums.json"

Command = Callable[[Sequence[str]], int]


def job_name(job: str) -> str:
    return f"edgethink-cal-{vllm_jobs.check_run_name(job)}"


def job_remote_dir(job: str) -> str:
    return f"{REMOTE_ROOT}/{vllm_jobs.check_run_name(job)}"


def searches(variant: dict[str, Any]) -> bool:
    """Whether a kind of the variant takes a clipped scale, so that it has clipping factors to save."""
    used = {variant["calibration"], *variant["calibration_by_kind"].values()}
    return bool(used & set(SEARCHED_CALIBRATIONS))


def build_plan(
    config: dict[str, Any], job: str, *, sanity: Sequence[dict[str, Any]], concurrency: int
) -> dict[str, Any]:
    """What the job reads: its variants in order as the sweep plans them, and which of them are served.

    Raises ``ValueError`` for a job the configuration does not name, a variant the sweep cannot plan or that
    serves the master weights unsnapped, variants of more than one source or of other suites than the
    configuration's, and a served variant that is not among the probed ones.
    """
    known = config.get("calibration_jobs", {})
    if job not in known:
        raise ValueError(f"{job!r} is not a calibration job; known: {sorted(known)}")
    spec = known[job]
    planned = sweep.build_plan(
        {**config, "jobs": {job: spec["probe"]}}, job, sanity=sanity, concurrency=concurrency, activation_moments=True
    )
    variants = planned["variants"]
    unsnapped = [variant["name"] for variant in variants if variant["bits"] is None]
    if unsnapped:
        raise ValueError(f"{unsnapped} serve master weights as they are: a calibration job snaps every variant")
    if len(planned["sources"]) != 1:
        raise ValueError(f"the variants of job {job} read {sorted(planned['sources'])}: one source is calibrated")
    stray = sorted(set(spec["serve"]) - {variant["name"] for variant in variants})
    if stray:
        raise ValueError(f"job {job} serves {stray}, which it does not snap")
    if spec["serve"] and planned["suites"] != list(config["suites"]):
        raise ValueError(f"job {job} serves variants of the suites {planned['suites']}, not the configuration's")
    return {
        "job": job,
        "remote_dir": job_remote_dir(job),
        "sweep_remote_dir": planned["remote_dir"],
        "default_bits": planned["default_bits"],
        "suites": planned["suites"],
        "sources": planned["sources"],
        "variants": variants,
        "serve": list(spec["serve"]),
        "calibration_rows": f"{WORK_DIR}/calibration_rows.jsonl",
        "probe_rows": f"{WORK_DIR}/probe_rows.jsonl",
        "requests": f"{WORK_DIR}/requests.jsonl",
        "sanity": list(sanity),
        "concurrency": int(concurrency),
    }


def calibration_files(plan: dict[str, Any]) -> list[str]:
    """The files a passed job leaves in its directory of the bucket for a later run to load."""
    factors = [f"{variant['name']}.clip_factors.safetensors" for variant in plan["variants"] if searches(variant)]
    return [MOMENT_FILES[0], *factors]


def report_files(plan: dict[str, Any]) -> list[str]:
    """The small files of a job's directory that are fetched to the workstation."""
    reports = [f"{variant['name']}.snap_report.json" for variant in plan["variants"]]
    return [*MOMENT_FILES, *reports, "probe_kl.json", CHECKSUMS_NAME, "summary.json"]


def uncommitted_job_scripts() -> list[str]:
    """The scripts a job runs that ``HEAD`` does not hold. The job's code is an archive of ``HEAD``."""
    listed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", "scripts/edgethink"], cwd=REPO_ROOT, capture_output=True,
        text=True, check=True,
    ).stdout.splitlines()  # fmt: skip
    return [name for name in JOB_SCRIPTS if f"scripts/edgethink/{name}" not in listed]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def publish_calibration(out: Path, remote: Path, names: Sequence[str]) -> dict[str, Any]:
    """Copy the calibration files to the bucket and read each back: its SHA-256 there must be the local one.

    Returns what ``checksums.json`` holds and writes it beside the files. Raises ``ValueError`` on a file that is
    missing or reads back differently.
    """
    remote.mkdir(parents=True, exist_ok=True)
    checksums: dict[str, Any] = {}
    for name in names:
        if not (out / name).exists():
            raise ValueError(f"{name} was not written")
        local = file_sha256(out / name)
        shutil.copyfile(out / name, remote / name)
        if file_sha256(remote / name) != local:
            raise ValueError(f"{name} reads back from the bucket with another SHA-256 than it was written with")
        checksums[name] = {"sha256": local, "bytes": (out / name).stat().st_size}
    (remote / CHECKSUMS_NAME).write_text(json.dumps(checksums, indent=2) + "\n", encoding="utf-8")
    return checksums


def _run(command: Sequence[str]) -> int:
    return subprocess.run(list(command)).returncode


def run_plan(
    plan: dict[str, Any],
    *,
    run: Command = _run,
    output_mount: Path = Path(OUTPUT_MOUNT),
    work_dir: Path = Path(WORK_DIR),
    snapped_root: Path = Path(SNAPPED_ROOT),
    source_root: Path = Path(sweep.SOURCE_ROOT),
    scripts: Path = SCRIPTS,
    python: str = "python3",
    fetch: Callable[[str, dict[str, Any], Path, Path], Path] = sweep.fetch_source,
    free_bytes: Callable[[Path], int] = lambda path: shutil.disk_usage(path).free,
) -> dict[str, Any]:
    """Run the job's steps in order, inside the job: moments, one snap per variant, the probe, the served ones.

    It stops at the first step that fails. Whatever the steps left is copied into the bucket either way, the
    calibration files with their checksums only when every step passed, and the snapped checkpoints are deleted.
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

    def snapped_dir(name: str) -> Path:
        return snapped_root / name

    needed = (len(plan["variants"]) + 2) * CHECKPOINT_BYTES
    summary["free_disk_bytes"] = free_bytes(work_dir)
    passed = summary["free_disk_bytes"] >= needed
    if not passed:
        summary["error"] = f"{summary['free_disk_bytes']:,} bytes are free, {needed:,} are needed"
        print(summary["error"], flush=True)
    else:
        try:
            (name, source), = plan["sources"].items()
            model = fetch(name, source, output_mount, source_root)
        except Exception as error:  # the summary must still be written, and say why
            summary["error"] = f"the source could not be fetched: {type(error).__name__}: {error}"[:500]
            print(summary["error"], flush=True)
            passed = False
    if passed:
        summary["source_seconds"] = round(time.monotonic() - started, 1)
        if snapped_root.exists():
            shutil.rmtree(snapped_root)
        passed = step("moments", [
            python, str(scripts / "activation_moments.py"), "--model", str(model), "--rows",
            plan["calibration_rows"], "--out", str(out),
        ])  # fmt: skip
        for variant in plan["variants"] if passed else []:
            name = variant["name"]
            by_kind = [f"{kind}={calibration}" for kind, calibration in variant["calibration_by_kind"].items()]
            factors = out / f"{name}.clip_factors.safetensors"
            passed = step(f"snap {name}", [
                python, str(scripts / "snap_by_kind.py"), "--source", str(model), "--out", str(snapped_dir(name)),
                "--default-bits", str(plan["default_bits"]), "--group-size", str(variant["group_size"]),
                "--calibration", variant["calibration"], "--activation-moments", str(out / MOMENT_FILES[0]),
                *(["--clip-factors-out", str(factors)] if searches(variant) else []),
                *(["--calibration-by-kind", *by_kind] if by_kind else []),
                "--bits", *[f"{kind}={bits}" for kind, bits in variant["bits"].items()],
            ])  # fmt: skip
            if (snapped_dir(name) / "snap_report.json").exists():
                shutil.copyfile(snapped_dir(name) / "snap_report.json", out / f"{name}.snap_report.json")
            if not passed:
                break
        if passed:
            students = [f"{variant['name']}={snapped_dir(variant['name'])}" for variant in plan["variants"]]
            passed = step("probe", [
                python, str(scripts / "teacher_kl_probe.py"), "--teacher", str(model), "--rows", plan["probe_rows"],
                "--out", str(out), "--student", *students,
            ])  # fmt: skip
        for name in plan["serve"] if passed else []:
            (out / name).mkdir(parents=True, exist_ok=True)
            description = {
                "model": str(snapped_dir(name)), "revision": None, "requests": plan["requests"],
                "out": str(out / name / "completions.jsonl"), "sanity": plan["sanity"],
                "concurrency": plan["concurrency"],
            }  # fmt: skip
            passed = step(f"serve {name}", [python, str(scripts / "modal_train_eval.py"), json.dumps(description)])
            if not passed:
                break
        if snapped_root.exists():
            shutil.rmtree(snapped_root)
    remote = output_mount / plan["remote_dir"]
    remote.mkdir(parents=True, exist_ok=True)
    for name in plan["serve"]:
        served = output_mount / plan["sweep_remote_dir"] / name
        for file in sweep.VARIANT_FILES:
            local = out / f"{name}.snap_report.json" if file == "snap_report.json" else out / name / file
            if local.exists() and (out / name).exists():
                served.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(local, served / file)
    for file in report_files(plan):
        if (out / file).exists():
            shutil.copyfile(out / file, remote / file)
    if passed:
        try:
            summary["checksums"] = publish_calibration(out, remote, calibration_files(plan))
        except ValueError as error:
            summary["error"], passed = str(error), False
            print(summary["error"], flush=True)
    summary["passed"] = passed
    summary["seconds"] = round(time.monotonic() - started, 1)
    (remote / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def job_shell_command(job: str) -> str:
    """What the job runs: unpack the committed checkout, fetch the rows, the requests and the plan, run the plan."""
    source = f"{OUTPUT_MOUNT}/{job_remote_dir(job)}/_inputs"
    files = " ".join(f"{source}/{name}" for name in (*ROW_FILES, "requests.jsonl", "plan.json"))
    return (
        f"mkdir -p {REMOTE_REPO} {WORK_DIR} && "
        f"tar -xzf {source}/{jobs.CODE_ARCHIVE_NAME} -C {REMOTE_REPO} && "
        f"cp {files} {WORK_DIR}/ && "
        f"python3 {REMOTE_REPO}/scripts/edgethink/hf_jobs_act_calibration.py --in-job {WORK_DIR}/plan.json"
    )


def job_command(*, bucket: str, job: str, flavor: str, timeout: str, submit: bool = False) -> list[str]:
    """``hf jobs run`` for one calibration job, in the user's own namespace: no ``--namespace`` is ever passed."""
    if jobs.parse_duration(timeout) > vllm_jobs.MAX_TIMEOUT_SECONDS:
        raise ValueError(f"--timeout {timeout} is above the two-hour limit of a calibration job")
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
    archive: Path, rows_dir: Path, requests: Path, plan: dict[str, Any], *, bucket: str, stage: Path,
    run_cli: jobs.Runner,
) -> list[str]:
    """Copy the code archive, the two row files, the requests and the plan into the job's directory of the bucket."""
    stage.mkdir(parents=True, exist_ok=True)
    planned = stage / f"cal_{plan['job']}_plan.json"
    planned.write_text(json.dumps(plan) + "\n", encoding="utf-8", newline="\n")
    files = [
        (archive, jobs.CODE_ARCHIVE_NAME), *((rows_dir / name, name) for name in ROW_FILES),
        (requests, "requests.jsonl"), (planned, "plan.json"),
    ]  # fmt: skip
    uploaded = []
    for local, name in files:
        destination = jobs.bucket_uri(bucket, f"{plan['remote_dir']}/_inputs/{name}")
        result = run_cli(["hf", "buckets", "cp", str(local), destination])
        if result.returncode != 0:
            detail = result.stderr.strip()[:300]
            raise RuntimeError(f"upload to {destination} failed (exit {result.returncode}): {detail}")
        uploaded.append(destination)
    return uploaded


def collect_results(
    job_id: str, plan: dict[str, Any], *, bucket: str, out_dir: Path, sweep_dir: Path, log_dir: Path,
    run_cli: jobs.Runner = jobs.run_cli,
) -> dict[str, Any]:
    """The job's log and record under ``log_dir``, its reports under ``out_dir`` and each served variant's files
    under ``sweep_dir``. The clipping factors stay in the bucket. Nothing raises."""
    log_dir.mkdir(parents=True, exist_ok=True)
    logs = run_cli(["hf", "jobs", "logs", job_id])
    log_path = log_dir / f"hf_cal_{plan['job']}.log"
    log_path.write_text(logs.stdout + (f"\n[stderr]\n{logs.stderr}" if logs.stderr.strip() else ""), encoding="utf-8")
    record = jobs.job_record(job_id, run_cli)
    saved: dict[str, Any] = {
        "id": job_id, "log": str(log_path), "record": record, "cost": vllm_jobs.job_cost(record), "files": {},
    }  # fmt: skip

    def fetch(remote: str, target: Path) -> Optional[str]:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()  # a file of an earlier run must not be read as this one's
        copied = run_cli(["hf", "buckets", "cp", jobs.bucket_uri(bucket, remote), str(target)])
        return str(target) if copied.returncode == 0 and target.exists() else None

    for file in report_files(plan):
        saved["files"][file] = fetch(f"{plan['remote_dir']}/{file}", out_dir / file)
    for name in plan["serve"]:
        for file in sweep.VARIANT_FILES:
            remote = f"{plan['sweep_remote_dir']}/{name}/{file}"
            saved["files"][f"{name}/{file}"] = fetch(remote, sweep_dir / name / file)
    summary = saved["files"]["summary.json"]
    saved["summary"] = json.loads(Path(summary).read_text(encoding="utf-8")) if summary else None
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--in-job", type=Path, default=None, help="inside the job: run this plan")
    parser.add_argument("--config", type=Path, default=sweep.DEFAULT_CONFIG)
    parser.add_argument("--bucket", default=None, help="<user>/<bucket>, mounted at /outputs; it must be private")
    parser.add_argument("--job", default=None, help="a calibration job of the configuration")
    parser.add_argument("--rows-dir", type=Path, default=None, help="directory of calibration_rows.py's two files")
    parser.add_argument("--requests", type=Path, default=None, help="local JSONL of rendered requests")
    parser.add_argument("--sanity", type=Path, default=None, help="local JSON list of prompts checked first")
    parser.add_argument("--concurrency", type=int, default=96)
    parser.add_argument("--flavor", default="rtx-pro-6000", choices=sorted(vllm_jobs.DOLLARS_PER_HOUR))
    parser.add_argument("--timeout", default="80m", help="the job's own time limit, at most 2h")
    parser.add_argument("--submit", action="store_true", help="upload and submit (default: print, send nothing)")
    parser.add_argument("--wait", action="store_true", help="with --submit: watch, clean up, collect the results")
    parser.add_argument("--out-dir", type=Path, default=None, help="where --wait puts the job's reports")
    parser.add_argument("--sweep-dir", type=Path, default=None, help="where --wait puts a served variant's files")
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
    if not (args.bucket and args.job and args.rows_dir and args.requests):
        raise SystemExit("--bucket, --job, --rows-dir and --requests are required")
    if args.wait and not args.submit:
        raise SystemExit("--wait needs --submit")
    config = sweep.load_config(args.config)
    try:
        jobs.check_bucket(args.bucket)
        requests = vllm_jobs.require_uploadable(args.requests)
        for name in ROW_FILES:
            vllm_jobs.require_uploadable(args.rows_dir / name)
        sanity = (
            json.loads(vllm_jobs.require_uploadable(args.sanity).read_text(encoding="utf-8")) if args.sanity else []
        )
        plan = build_plan(config, args.job, sanity=sanity, concurrency=args.concurrency)
        command = job_command(
            bucket=args.bucket, job=args.job, flavor=args.flavor, timeout=args.timeout, submit=args.submit
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if plan["serve"] and not sanity:
        raise SystemExit(f"job {args.job} answers requests: --sanity is required")
    lines = [line for line in requests.read_text(encoding="utf-8").splitlines() if line.strip()]
    asked = {json.loads(line)["id"].split("::", 1)[0] for line in lines}
    if asked != set(plan["suites"]):
        raise SystemExit(f"{requests} holds the suites {sorted(asked)}; job {args.job} answers {plan['suites']}")
    limit = jobs.parse_duration(args.timeout)
    ceiling = limit * vllm_jobs.DOLLARS_PER_HOUR[args.flavor] / 3600
    names = [variant["name"] for variant in plan["variants"]]
    print(f"job {args.job}: snaps and probes {len(names)} variants ({', '.join(names)}), serves {plan['serve']} on "
          f"{len(lines)} requests; {args.flavor} for at most {args.timeout}: ${ceiling:.2f}")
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
    archive = args.stage_dir / f"cal_{args.job}_{jobs.CODE_ARCHIVE_NAME}"
    try:
        record = jobs.require_private_bucket(args.bucket, run_cli)
        print(f"bucket {record.get('id', args.bucket)}: private")
        packed = jobs.build_checkout_archive(archive)
        print(f"packed {packed['files']} committed files, {packed['bytes']:,} bytes, sha256 {packed['sha256'][:16]}")
        for destination in upload_inputs(
            archive, args.rows_dir, requests, plan, bucket=args.bucket, stage=args.stage_dir, run_cli=run_cli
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
    out_dir = args.out_dir or REPO_ROOT / "artifacts" / "act_calibration" / args.job
    sweep_dir = args.sweep_dir or REPO_ROOT / "artifacts" / config["remote_dir"]
    saved = collect_results(
        job_id, plan, bucket=args.bucket, out_dir=out_dir, sweep_dir=sweep_dir, log_dir=args.log_dir, run_cli=run_cli
    )
    still_active = vllm_jobs.active_jobs(run_cli)
    passed = outcome["stage"] == "COMPLETED" and bool((saved["summary"] or {}).get("passed"))
    report = {
        "job": args.job, "name": name, "passed": passed, "submitted_utc": submitted_utc, "ended_utc": _utc(),
        "code_sha256": packed["sha256"], "requests": len(lines), "plan": plan, **outcome, **saved,
        "still_active": still_active,
    }  # fmt: skip
    report_path = args.log_dir / f"hf_cal_{args.job}.json"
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
