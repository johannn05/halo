"""A sweep of snapped checkpoints on Hugging Face Jobs: one GPU job snaps and serves several variants in turn.

    python scripts/edgethink/hf_jobs_snap_sweep.py --bucket <user>/edgethink-runs --job sweep1 \
        --requests artifacts/generation/snap_sweep/requests.jsonl
    ... --submit --wait                                    # uploads, runs, saves the log, leaves no job behind

``configs/edgethink/snap_sweep.json`` names the variants (a source of BF16 master weights and the bits each module
kind gets, or no bits to serve the master weights as they are; optionally a group size, a calibration, the kinds
that take another calibration and the suites it answers) and which of them a job runs. The requests file must hold
the job's suites. The job runs Halo's vLLM image with the private bucket as its only mount. For each variant it
writes the checkpoint to its own disk with ``snap_by_kind.py``, answers the requests file through the client of
``modal_train_eval.py``, copies the completions and the snap report into ``<remote_dir>/<variant>/`` of the bucket
and deletes the checkpoint. It stops at the first variant that fails.

A diagnostic: nothing here trains, and the active grid is not what the variants are on. The default is a dry run.
``--submit`` and ``--wait`` behave as in ``hf_jobs_vllm.py``, whose checks (a private bucket, nothing from
``reference/``, a time limit of at most two hours, no namespace) are reused.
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

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import hf_jobs_probe_sync as jobs  # noqa: E402
import hf_jobs_vllm as vllm_jobs  # noqa: E402

REPO_ROOT = jobs.REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quantization.mixed_precision import (  # noqa: E402
    resolve_bits_by_kind,
    resolve_calibration_by_kind,
    validate_diagnostic_grid,
)

DEFAULT_CONFIG = REPO_ROOT / "configs" / "edgethink" / "snap_sweep.json"
OUTPUT_MOUNT = jobs.OUTPUT_MOUNT
REMOTE_REPO = jobs.REMOTE_REPO
WORK_DIR = "/tmp/sweep"
SNAPPED_DIR = "/tmp/snapped_variant"
SOURCE_ROOT = "/tmp/sources"
VARIANT_FILES = ("completions.jsonl", "completions.summary.json", "completions.server.log", "snap_report.json")
HUB_PATTERNS = ("*.safetensors", "*.json", "*.jinja", "*.md")  # the files of a Hub source that are fetched

Command = Callable[[Sequence[str]], int]


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def job_name(job: str) -> str:
    return f"edgethink-sweep-{vllm_jobs.check_run_name(job)}"


def job_remote_dir(config: dict[str, Any], job: str) -> str:
    """Where a job's own files (code archive, requests, plan, summary) sit inside the bucket."""
    return f"{vllm_jobs.check_bucket_path(config['remote_dir'])}/_jobs/{vllm_jobs.check_run_name(job)}"


def build_plan(
    config: dict[str, Any], job: str, *, sanity: Sequence[dict[str, Any]], concurrency: int,
    activation_moments: bool = False,
) -> dict[str, Any]:
    """What the job reads: its variants in order, each with its source, bits, group size and calibrations.

    Every path is inside the job. Raises ``ValueError`` for a job or variant the configuration does not name, a
    source it cannot find, a grid or an assignment of calibrations the snap does not know, a job whose variants
    answer different suites, and, unless the job collects ``activation_moments``, a variant calibrated on them.
    """
    if job not in config["jobs"]:
        raise ValueError(f"{job!r} is not a job of the sweep; known: {sorted(config['jobs'])}")
    variants = []
    for name in config["jobs"][job]:
        vllm_jobs.check_bucket_path(name)
        if name not in config["variants"]:
            raise ValueError(f"job {job} names the variant {name!r}, which the sweep does not define")
        variant = config["variants"][name]
        if variant["source"] not in config["sources"]:
            raise ValueError(f"variant {name} reads the source {variant['source']!r}, which the sweep does not define")
        planned = {
            "name": name,
            "source": variant["source"],
            "bits": variant["bits"],
            "group_size": int(variant.get("group_size", config["group_size"])),
            "calibration": variant.get("calibration", "rtn"),
            "calibration_by_kind": dict(variant.get("calibration_by_kind", {})),
            "suites": list(variant.get("suites", config["suites"])),
        }
        if planned["bits"] is not None:
            resolve_bits_by_kind(planned["bits"], int(config["default_bits"]))
            validate_diagnostic_grid(planned["group_size"], planned["calibration"])
            calibrations = resolve_calibration_by_kind(planned["calibration_by_kind"], planned["calibration"])
            if "act" in calibrations.values() and not activation_moments:
                raise ValueError(
                    f"variant {name} is calibrated on activation moments, which a sweep job does not collect: "
                    "run it with hf_jobs_act_calibration.py"
                )
        variants.append(planned)
    suites = variants[0]["suites"]
    if any(variant["suites"] != suites for variant in variants):
        raise ValueError(f"the variants of job {job} answer different suites: one requests file serves a job")
    used = {variant["source"] for variant in variants}
    return {
        "job": job,
        "remote_dir": vllm_jobs.check_bucket_path(config["remote_dir"]),
        "default_bits": int(config["default_bits"]),
        "suites": suites,
        "sources": {name: source for name, source in config["sources"].items() if name in used},
        "variants": variants,
        "requests": f"{WORK_DIR}/requests.jsonl",
        "sanity": list(sanity),
        "concurrency": int(concurrency),
    }


def _run(command: Sequence[str]) -> int:
    return subprocess.run(list(command)).returncode


def fetch_source(name: str, source: dict[str, Any], output_mount: Path, source_root: Path) -> Path:
    """The source's directory on the job's disk: copied from the bucket, or downloaded at its pinned commit."""
    target = source_root / name
    if target.exists():
        return target
    if "bucket_path" in source:
        shutil.copytree(output_mount / vllm_jobs.check_bucket_path(source["bucket_path"]), target)
        return target
    from huggingface_hub import snapshot_download  # noqa: PLC0415  # in the job's image; not needed to submit

    snapshot_download(
        source["model"], revision=source["revision"], local_dir=str(target), allow_patterns=list(HUB_PATTERNS)
    )
    return target


def run_plan(
    plan: dict[str, Any],
    *,
    run: Command = _run,
    output_mount: Path = Path(OUTPUT_MOUNT),
    work_dir: Path = Path(WORK_DIR),
    snapped_dir: Path = Path(SNAPPED_DIR),
    source_root: Path = Path(SOURCE_ROOT),
    scripts: Path = SCRIPTS,
    python: str = "python3",
    fetch: Callable[[str, dict[str, Any], Path, Path], Path] = fetch_source,
) -> dict[str, Any]:
    """Run the job's variants in order, inside the job. Stops at the first variant that fails.

    A variant with bits is snapped to ``snapped_dir``, served from there and deleted; one without is served from
    its source directory. Each variant's files are copied into the bucket whether its client passed or not.
    """
    started = time.monotonic()
    results: list[dict[str, Any]] = []
    for variant in plan["variants"]:
        name, clock = variant["name"], time.monotonic()
        result: dict[str, Any] = {
            "name": name, "bits": variant["bits"], "group_size": variant["group_size"],
            "calibration": variant["calibration"], "calibration_by_kind": variant["calibration_by_kind"],
            "passed": False,
        }  # fmt: skip
        results.append(result)
        out = work_dir / name
        out.mkdir(parents=True, exist_ok=True)
        try:
            source = fetch(variant["source"], plan["sources"][variant["source"]], output_mount, source_root)
        except Exception as error:  # the summary must still be written, and say why
            result["error"] = f"the source could not be fetched: {type(error).__name__}: {error}"[:500]
            print(f"variant {name}: {result['error']}", flush=True)
            break
        result["source_seconds"] = round(time.monotonic() - clock, 1)
        model = source
        if variant["bits"] is not None:
            if snapped_dir.exists():
                shutil.rmtree(snapped_dir)
            by_kind = [f"{kind}={calibration}" for kind, calibration in variant["calibration_by_kind"].items()]
            snap = [
                python, str(scripts / "snap_by_kind.py"), "--source", str(source), "--out", str(snapped_dir),
                "--default-bits", str(plan["default_bits"]), "--group-size", str(variant["group_size"]),
                "--calibration", variant["calibration"],
                *(["--calibration-by-kind", *by_kind] if by_kind else []),
                "--bits", *[f"{kind}={bits}" for kind, bits in variant["bits"].items()],
            ]  # fmt: skip
            result["snap_exit"] = run(snap)
            if (snapped_dir / "snap_report.json").exists():
                shutil.copyfile(snapped_dir / "snap_report.json", out / "snap_report.json")
            model = snapped_dir
        if result.get("snap_exit", 0) == 0:
            description = {
                "model": str(model), "revision": None, "requests": plan["requests"],
                "out": str(out / "completions.jsonl"), "sanity": plan["sanity"], "concurrency": plan["concurrency"],
            }  # fmt: skip
            result["client_exit"] = run([python, str(scripts / "modal_train_eval.py"), json.dumps(description)])
            result["passed"] = result["client_exit"] == 0
        if snapped_dir.exists():
            shutil.rmtree(snapped_dir)
        remote = output_mount / plan["remote_dir"] / name
        remote.mkdir(parents=True, exist_ok=True)
        for file in VARIANT_FILES:
            if (out / file).exists():
                shutil.copyfile(out / file, remote / file)
        result["seconds"] = round(time.monotonic() - clock, 1)
        print(f"variant {name}: {'passed' if result['passed'] else 'FAILED'} in {result['seconds']} s", flush=True)
        if not result["passed"]:
            break
    summary = {
        "job": plan["job"],
        "passed": len(results) == len(plan["variants"]) and all(result["passed"] for result in results),
        "variants": results,
        "not_run": [variant["name"] for variant in plan["variants"][len(results):]],
        "seconds": round(time.monotonic() - started, 1),
    }
    target = output_mount / plan["remote_dir"] / "_jobs" / plan["job"] / "summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def sweep_shell_command(config: dict[str, Any], job: str) -> str:
    """What the job runs: unpack the committed checkout, fetch the requests and the plan, run the plan."""
    source = f"{OUTPUT_MOUNT}/{job_remote_dir(config, job)}"
    return (
        f"mkdir -p {REMOTE_REPO} {WORK_DIR} && "
        f"tar -xzf {source}/{jobs.CODE_ARCHIVE_NAME} -C {REMOTE_REPO} && "
        f"cp {source}/requests.jsonl {source}/plan.json {WORK_DIR}/ && "
        f"python3 {REMOTE_REPO}/scripts/edgethink/hf_jobs_snap_sweep.py --in-job {WORK_DIR}/plan.json"
    )


def sweep_job_command(
    config: dict[str, Any], *, bucket: str, job: str, flavor: str, timeout: str, submit: bool = False
) -> list[str]:
    """``hf jobs run`` for one sweep job, in the user's own namespace: no ``--namespace`` is ever passed."""
    if jobs.parse_duration(timeout) > vllm_jobs.MAX_TIMEOUT_SECONDS:
        raise ValueError(f"--timeout {timeout} is above the two-hour limit of a sweep job")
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
        "bash", "-lc", sweep_shell_command(config, job),
    ]  # fmt: skip


def upload_inputs(
    archive: Path, requests: Path, plan: dict[str, Any], *, config: dict[str, Any], bucket: str, stage: Path,
    run_cli: jobs.Runner,
) -> list[str]:
    """Copy the code archive, the requests and the plan into the job's directory of the bucket."""
    stage.mkdir(parents=True, exist_ok=True)
    planned = stage / f"{plan['job']}_plan.json"
    planned.write_text(json.dumps(plan) + "\n", encoding="utf-8", newline="\n")
    remote = job_remote_dir(config, plan["job"])
    uploaded = []
    for local, name in ((archive, jobs.CODE_ARCHIVE_NAME), (requests, "requests.jsonl"), (planned, "plan.json")):
        destination = jobs.bucket_uri(bucket, f"{remote}/{name}")
        result = run_cli(["hf", "buckets", "cp", str(local), destination])
        if result.returncode != 0:
            detail = result.stderr.strip()[:300]
            raise RuntimeError(f"upload to {destination} failed (exit {result.returncode}): {detail}")
        uploaded.append(destination)
    return uploaded


def collect_results(
    job_id: str, plan: dict[str, Any], *, config: dict[str, Any], bucket: str, out_dir: Path, log_dir: Path,
    run_cli: jobs.Runner = jobs.run_cli,
) -> dict[str, Any]:
    """The job's log and record under ``log_dir`` and each variant's files under ``out_dir``. Nothing raises."""
    log_dir.mkdir(parents=True, exist_ok=True)
    logs = run_cli(["hf", "jobs", "logs", job_id])
    log_path = log_dir / f"hf_sweep_{plan['job']}.log"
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

    for variant in plan["variants"]:
        name = variant["name"]
        saved["files"][name] = {
            file: fetch(f"{plan['remote_dir']}/{name}/{file}", out_dir / name / file)
            for file in VARIANT_FILES
            if file != "snap_report.json" or variant["bits"] is not None
        }
    summary = fetch(f"{job_remote_dir(config, plan['job'])}/summary.json", out_dir / "_jobs" / f"{plan['job']}.json")
    saved["summary"] = json.loads(Path(summary).read_text(encoding="utf-8")) if summary else None
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--in-job", type=Path, default=None, help="inside the job: run this plan")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bucket", default=None, help="<user>/<bucket>, mounted at /outputs; it must be private")
    parser.add_argument("--job", default=None, help="a job of the configuration")
    parser.add_argument("--requests", type=Path, default=None, help="local JSONL of rendered requests")
    parser.add_argument("--sanity", type=Path, default=None, help="local JSON list of prompts checked first")
    parser.add_argument("--concurrency", type=int, default=96)
    parser.add_argument("--flavor", default="rtx-pro-6000", choices=sorted(vllm_jobs.DOLLARS_PER_HOUR))
    parser.add_argument("--timeout", default=vllm_jobs.DEFAULT_TIMEOUT, help="the job's own time limit, at most 2h")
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
    if not (args.bucket and args.job and args.requests):
        raise SystemExit("--bucket, --job and --requests are required")
    if args.wait and not args.submit:
        raise SystemExit("--wait needs --submit")
    config = load_config(args.config)
    try:
        jobs.check_bucket(args.bucket)
        requests = vllm_jobs.require_uploadable(args.requests)
        sanity = (
            json.loads(vllm_jobs.require_uploadable(args.sanity).read_text(encoding="utf-8")) if args.sanity else []
        )
        plan = build_plan(config, args.job, sanity=sanity, concurrency=args.concurrency)
        command = sweep_job_command(
            config, bucket=args.bucket, job=args.job, flavor=args.flavor, timeout=args.timeout, submit=args.submit
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None
    lines = [line for line in requests.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows, asked = len(lines), {json.loads(line)["id"].split("::", 1)[0] for line in lines}
    if asked != set(plan["suites"]):
        raise SystemExit(f"{requests} holds the suites {sorted(asked)}; job {args.job} answers {plan['suites']}")
    limit = jobs.parse_duration(args.timeout)
    ceiling = limit * vllm_jobs.DOLLARS_PER_HOUR[args.flavor] / 3600
    names = [variant["name"] for variant in plan["variants"]]
    print(f"{len(names)} variants ({', '.join(names)}), {rows} requests each; {args.flavor} for at most "
          f"{args.timeout}: ${ceiling:.2f}")
    if not args.submit:
        print("# Dry run: nothing is uploaded and nothing is submitted.")
        print(shlex.join(command))
        return 0

    if shutil.which("hf") is None:
        raise SystemExit("the `hf` CLI is not on PATH: uv tool install 'huggingface_hub>=1.8.0', then hf auth login")
    dirty = jobs.tracked_changes()
    if dirty:
        raise SystemExit(f"{len(dirty)} tracked file(s) differ from HEAD and would not be in the archive: {dirty[:5]}")
    archive = args.stage_dir / f"{args.job}_{jobs.CODE_ARCHIVE_NAME}"
    try:
        record = jobs.require_private_bucket(args.bucket, run_cli)
        print(f"bucket {record.get('id', args.bucket)}: private")
        packed = jobs.build_checkout_archive(archive)
        print(f"packed {packed['files']} committed files, {packed['bytes']:,} bytes, sha256 {packed['sha256'][:16]}")
        for destination in upload_inputs(
            archive, requests, plan, config=config, bucket=args.bucket, stage=args.stage_dir, run_cli=run_cli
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
    out_dir = args.out_dir or REPO_ROOT / "artifacts" / config["remote_dir"]
    saved = collect_results(
        job_id, plan, config=config, bucket=args.bucket, out_dir=out_dir, log_dir=args.log_dir, run_cli=run_cli
    )
    still_active = vllm_jobs.active_jobs(run_cli)
    passed = outcome["stage"] == "COMPLETED" and bool((saved["summary"] or {}).get("passed"))
    report = {
        "job": args.job, "name": name, "passed": passed, "submitted_utc": submitted_utc, "ended_utc": _utc(),
        "code_sha256": packed["sha256"], "requests": rows, "plan": plan, **outcome, **saved,
        "still_active": still_active,
    }  # fmt: skip
    report_path = args.log_dir / f"hf_sweep_{args.job}.json"
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    brief = {key: report[key] for key in ("job", "passed", "stage", "reason", "cancelled", "cost", "still_active")}
    brief["variants"] = [
        {key: variant.get(key) for key in ("name", "passed", "seconds")}
        for variant in (saved["summary"] or {}).get("variants", [])
    ]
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
