"""Pack the #22F uniform-W3 anchor and the fixed-affine SFT sweep on Modal CPU Sandboxes, each on its Volume.

    python -m modal run scripts/edgethink/modal_pack_22f.py --gross-spend-usd <this workstream's Modal spend>
    python -m modal run scripts/edgethink/modal_pack_22f.py --job sweep-pack --volume <Volume> \
        --digests <target>=<decoder digest>,... --gross-spend-usd <spend>
    python -m modal run scripts/edgethink/modal_pack_22f.py --job sweep-stage --volume <Volume> \
        --targets <target>,... --bucket <user>/edgethink-runs --gross-spend-usd <spend>

The Sandbox runs the unmodified vLLM image, which holds compressed-tensors' packer. It reads the Arm B-350 affine W3
snapped export back to its codes under the calibrated scales and zero points, packs it with the INT8 PLE, verifies
the packed file, and only then copies it to a Volume directory that must not exist yet. A sweep checkpoint is
packed on the Volume its run wrote it to and nowhere else: a public-only arm's Sandbox never mounts the Volume
that holds the continuous decoder.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import deploy_bench_22f as bench  # noqa: E402
import modal_train_eval as base  # noqa: E402

try:
    import modal
except ImportError:
    modal = None

APP_NAME = "edgethink-22f-pack"
TARGET = "arm_b_affine_w3_ple_int8"
EXPORT_DIR = f"{base.VOLUME_ROOT}/checkpoints/pregate_21b2_arm_b_350_5c_nosmooth"
AFFINE_PARAMS = (
    f"{base.VOLUME_ROOT}/calibration/pregate_21b2/affine_params_arm_b_350_own_moments_5c_nosmooth.safetensors"
)
PACKED_DIR = f"{base.VOLUME_ROOT}/checkpoints/packed_22f_{TARGET}"
WORK_DIR = "/tmp/packed_22f"
REPORT_MARKER = "EDGETHINK_22F_REPORT: "
PACK_CPU = 4
PACK_MEMORY_MB = 32768
PACK_TIMEOUT_S = 18 * 60
# Modal's list prices for a Sandbox, per core-second and per GiB-second.
SANDBOX_USD_PER_CORE_SECOND = 0.00003942
SANDBOX_USD_PER_GIB_SECOND = 0.00000672
PACK_CAP_DOLLARS = 0.45
STAGE_COPY_RESERVE_DOLLARS = 0.25
WORKSTREAM_CAP_DOLLARS = 0.85

PUBLIC_VOLUME = "edgethink-public-23b"
# The Volume each sweep arm trained on; the public one holds no continuous decoder but those arms' own.
SWEEP_VOLUMES = {"orig": base.VOLUME_NAME, "centered": PUBLIC_VOLUME, "cpdi": PUBLIC_VOLUME}
SWEEP_JOBS = ("sweep-pack", "sweep-stage")
SWEEP_CAP_DOLLARS = 1.60
SWEEP_PACK_TIMEOUT_S = (4 * 60, 5 * 60)  # a Sandbox's start, then each checkpoint
STAGE_CPU = 2
STAGE_MEMORY_MB = 4096
STAGE_TIMEOUT_S = (3 * 60, 4 * 60)
STAGE_HUB_CLI = "huggingface_hub==2.5.0"
STAGE_SECRET = "edgethink-hf-token"
STAGED_FILES = ("model.safetensors", *bench.PACKED_AUX_FILES)


def worst_case_dollars() -> float:
    """What the pack costs when it runs to its timeout."""
    per_second = PACK_CPU * SANDBOX_USD_PER_CORE_SECOND + PACK_MEMORY_MB / 1024 * SANDBOX_USD_PER_GIB_SECOND
    return round(PACK_TIMEOUT_S * per_second, 4)


def require_budget(gross_spend_usd: float) -> dict[str, float]:
    """Raise ``SystemExit`` unless the pack's timeout and the later bucket copy fit under the workstream's cap."""
    if gross_spend_usd < 0.0:
        raise SystemExit("pass this workstream's gross Modal spend from `modal billing report` as --gross-spend-usd")
    worst = gross_spend_usd + worst_case_dollars() + STAGE_COPY_RESERVE_DOLLARS
    gate = {
        "gross_spend_usd": gross_spend_usd,
        "worst_case_gross_usd": round(worst, 4),
        "cap_usd": WORKSTREAM_CAP_DOLLARS,
    }
    if worst > WORKSTREAM_CAP_DOLLARS:
        raise SystemExit(f"the pack is refused by its budget gate: {gate}")
    return gate


def sandbox_dollars(timeout_s: int, cpu: float, memory_mb: int) -> float:
    """What a Sandbox costs at list price when it runs to ``timeout_s``."""
    per_second = cpu * SANDBOX_USD_PER_CORE_SECOND + memory_mb / 1024 * SANDBOX_USD_PER_GIB_SECOND
    return round(timeout_s * per_second, 4)


def require_sweep_budget(gross_spend_usd: float, worst_case_usd: float) -> dict[str, float]:
    """Raise ``SystemExit`` unless a sweep Sandbox run to its timeout stays under the sweep's Modal cap."""
    if gross_spend_usd < 0.0:
        raise SystemExit("pass the sweep's gross Modal spend from `modal billing report` as --gross-spend-usd")
    gate = {
        "gross_spend_usd": gross_spend_usd,
        "worst_case_gross_usd": round(gross_spend_usd + worst_case_usd, 4),
        "cap_usd": SWEEP_CAP_DOLLARS,
    }
    if gate["worst_case_gross_usd"] > SWEEP_CAP_DOLLARS:
        raise SystemExit(f"the sweep Sandbox is refused by its budget gate: {gate}")
    return gate


def require_volume(volume: str, targets: Sequence[str]) -> str:
    """``volume`` when it is the Volume every one of ``targets`` trained on. Raises ``ValueError`` otherwise."""
    if not targets or len(set(targets)) != len(targets):
        raise ValueError(f"name each sweep target once, got {list(targets)}")
    for target in targets:
        if target not in bench.SWEEP_TARGETS:
            raise ValueError(f"{target} is not a sweep target: {sorted(bench.SWEEP_TARGETS)}")
        home = SWEEP_VOLUMES[bench.SWEEP_TARGETS[target][0]]
        if home != volume:
            raise ValueError(f"{target} lives on the Volume {home}: it is packed and staged there, not on {volume}")
    return volume


def parse_digests(text: str) -> dict[str, str]:
    """``target=hex,target=hex`` as a mapping. Raises ``ValueError`` on a pair that is not a target and a digest."""
    digests: dict[str, str] = {}
    for pair in filter(None, (part.strip() for part in text.split(","))):
        name, _, digest = pair.partition("=")
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or name in digests:
            raise ValueError(f"{pair!r} is not <target>=<64 lowercase hex digits>, each target once")
        digests[name] = digest
    return digests


def sweep_checkpoint_dir(target: str) -> str:
    arm, step = bench.SWEEP_TARGETS[target]
    return f"{base.VOLUME_ROOT}/runs/affine_sft_23_{arm}/checkpoint-{step}"


def sweep_packed_dir(target: str) -> str:
    return f"{base.VOLUME_ROOT}/checkpoints/packed_23_{target}"


def sweep_pack_shell_command(digests: Mapping[str, str]) -> str:
    """Pack each target of ``digests`` (its expected decoder digest) in turn: pack and verify on the container's
    disk, copy to a Volume directory that must not exist yet, and check every copied file's digest there."""
    script = f"python3 -u {base.REMOTE_REPO}/scripts/edgethink/deploy_bench_22f.py"
    dump = "python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))))'"
    sums = "python3 -c 'import json,sys; print(json.dumps(dict(reversed(l.split()) for l in open(sys.argv[1]))))'"
    parts = ["set -euo pipefail"]
    parts += [f"test ! -e {sweep_packed_dir(target)}" for target in digests]
    for target, digest in digests.items():
        work, packed = f"/tmp/packed_23/{target}", sweep_packed_dir(target)
        parts += [
            "mkdir -p /tmp/packed_23",
            f"{script} pack-sweep --config {target} --checkpoint {sweep_checkpoint_dir(target)} "
            f"--anchor {PACKED_DIR} --stock {base.STOCK_SNAPSHOT} --expected-decoder-sha256 {digest} "
            f"--out-dir {work} --out {work}.pack_report.json",
            f"{script} verify-packed --config {target} --model {work} --anchor {PACKED_DIR} "
            f"--expected-decoder-sha256 {digest} --out {work}.verify_report.json",
            f"cp {work}.pack_report.json {work}/pack_report.json",
            f"cp {work}.verify_report.json {work}/verify_report.json",
            f"(cd {work} && sha256sum -- * > {work}.SHA256SUMS)",
            f"test ! -e {packed}", f"mkdir -p {packed}", f"cp {work}/* {packed}/", "sync",
            f"(cd {packed} && sha256sum -c {work}.SHA256SUMS)", f"cp {work}.SHA256SUMS {packed}/SHA256SUMS",
            f"echo -n '{REPORT_MARKER}{target}.pack_report.json '", f"{dump} {work}.pack_report.json",
            f"echo -n '{REPORT_MARKER}{target}.verify_report.json '", f"{dump} {work}.verify_report.json",
            f"echo -n '{REPORT_MARKER}{target}.SHA256SUMS '", f"{sums} {work}.SHA256SUMS",
            f"rm -rf {work}",
        ]  # fmt: skip
    return "; ".join(parts)


def stage_shell_command(bucket: str, targets: Sequence[str]) -> str:
    """Check each target's Volume copy against its ``SHA256SUMS``, then copy what a job serves to the bucket."""
    sums = "python3 -c 'import json,sys; print(json.dumps(dict(reversed(l.split()) for l in open(sys.argv[1]))))'"
    parts = ["set -euo pipefail"]
    for target in targets:
        packed = sweep_packed_dir(target)
        parts.append(f"(cd {packed} && sha256sum -c SHA256SUMS)")
        parts += [
            f"hf buckets cp {packed}/{name} hf://buckets/{bucket}/{bench.STAGING_PREFIX}/{target}_packed/{name}"
            for name in STAGED_FILES
        ]
        parts += [f"echo -n '{REPORT_MARKER}{target}.SHA256SUMS '", f"{sums} {packed}/SHA256SUMS"]
    return "; ".join(parts)


def pack_shell_command() -> str:
    """Pack and verify on the container's disk, then copy to ``PACKED_DIR`` and check every copied file's digest."""
    script = f"python3 -u {base.REMOTE_REPO}/scripts/edgethink/deploy_bench_22f.py"
    dump = "python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))))'"
    sums = "python3 -c 'import json,sys; print(json.dumps(dict(reversed(l.split()) for l in open(sys.argv[1]))))'"
    return (
        f"set -euo pipefail; test ! -e {PACKED_DIR}; "
        f"{script} pack --config {TARGET} --source {EXPORT_DIR} --affine-params {AFFINE_PARAMS} "
        f"--out-dir {WORK_DIR} --out {WORK_DIR}.pack_report.json; "
        f"{script} verify-packed --config {TARGET} --model {WORK_DIR} --affine-params {AFFINE_PARAMS} "
        f"--out {WORK_DIR}.verify_report.json; "
        f"cp {WORK_DIR}.pack_report.json {WORK_DIR}/pack_report.json; "
        f"cp {WORK_DIR}.verify_report.json {WORK_DIR}/verify_report.json; "
        f"(cd {WORK_DIR} && sha256sum -- * > {WORK_DIR}.SHA256SUMS); "
        f"test ! -e {PACKED_DIR}; mkdir -p {PACKED_DIR}; cp {WORK_DIR}/* {PACKED_DIR}/; sync; "
        f"(cd {PACKED_DIR} && sha256sum -c {WORK_DIR}.SHA256SUMS); cp {WORK_DIR}.SHA256SUMS {PACKED_DIR}/SHA256SUMS; "
        f"echo -n '{REPORT_MARKER}pack_report.json '; {dump} {WORK_DIR}.pack_report.json; "
        f"echo -n '{REPORT_MARKER}verify_report.json '; {dump} {WORK_DIR}.verify_report.json; "
        f"echo -n '{REPORT_MARKER}SHA256SUMS '; {sums} {WORK_DIR}.SHA256SUMS"
    )


def marked_reports(lines: Sequence[str]) -> dict[str, Any]:
    """Report name to its JSON, from the lines the Sandbox printed behind ``REPORT_MARKER``."""
    reports: dict[str, Any] = {}
    for line in lines:
        if line.startswith(REPORT_MARKER):
            name, _, body = line.removeprefix(REPORT_MARKER).partition(" ")
            reports[name] = json.loads(body)
    return reports


if modal is not None:
    _here = Path(__file__).resolve()
    _repo_root = _here.parents[2]
    app = modal.App(APP_NAME)

    def _run_sandbox(command: str, summary: dict[str, Any], out: Path, **options: Any) -> None:
        """Run ``command`` in a Sandbox of this app, save ``summary`` with what it printed, exit 1 on a failure."""
        started = time.monotonic()
        # A Sandbox of a looked-up app outlives a dropped connection; its timeout bounds what it can cost.
        sandbox = modal.Sandbox.create(
            "bash", "-lc", command, app=modal.App.lookup(APP_NAME, create_if_missing=True), **options
        )
        print(f"sandbox {sandbox.object_id} in app {APP_NAME} (timeout {options['timeout']} s)", flush=True)
        lines: list[str] = []
        for line in sandbox.stdout:
            lines.append(line.rstrip("\n"))
            if not line.startswith(REPORT_MARKER):
                print(line, end="", flush=True)
        sandbox.wait()
        errors = [line.rstrip("\n") for line in sandbox.stderr]
        code = sandbox.returncode
        summary |= {
            "app": APP_NAME,
            "sandbox": sandbox.object_id,
            "cpu": options["cpu"],
            "memory_mb": options["memory"],
            "timeout_s": options["timeout"],
            "returncode": code,
            "passed": code == 0,
            "reports": marked_reports(lines),
            "stderr_tail": errors[-40:],
            "local_wall_clock_seconds": round(time.monotonic() - started, 1),
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
        print("\n".join(errors[-40:]))
        print(json.dumps({k: v for k, v in summary.items() if k not in ("reports", "stderr_tail")}, indent=2))
        print(f"saved {out}")
        if code != 0:
            raise SystemExit(1)

    @app.local_entrypoint()
    def main(
        gross_spend_usd: float = -1.0, run_id: str = "", job: str = "anchor", volume: str = "", digests: str = "",
        targets: str = "", bucket: str = "",
    ) -> None:
        profile = base.require_profile()
        run_id = run_id or base.default_run_id()
        summary: dict[str, Any] = {"job": job, "run_id": run_id, "modal_profile": profile}
        packer = (
            modal.Image.from_registry(base.VLLM_IMAGE)
            .entrypoint([])
            .add_local_dir(str(_repo_root), remote_path=base.REMOTE_REPO, ignore=base.LOCAL_DIR_IGNORE)
        )
        if job == "anchor":
            summary |= {"job": "pack-anchor-w3", "budget_gate": require_budget(gross_spend_usd)}
            mounted = modal.Volume.from_name(base.VOLUME_NAME, create_if_missing=False, version=2)
            _run_sandbox(
                pack_shell_command(), summary | {"packed_dir": PACKED_DIR},
                _repo_root / "logs" / "22f" / "anchor_w3" / f"modal_pack_{run_id}.json",
                image=packer, cpu=PACK_CPU, memory=PACK_MEMORY_MB, volumes={base.VOLUME_ROOT: mounted},
                timeout=PACK_TIMEOUT_S,
            )  # fmt: skip
            return
        if job not in SWEEP_JOBS:
            raise SystemExit(f"--job must be anchor or one of {list(SWEEP_JOBS)}, got {job!r}")
        expected = parse_digests(digests)
        names = [name.strip() for name in targets.split(",") if name.strip()]
        if job == "sweep-pack":
            names = list(expected)
        mounted = modal.Volume.from_name(require_volume(volume, names), create_if_missing=False, version=2)
        out = _repo_root / "logs" / "23_cpdi" / "pack" / f"modal_{job}_{run_id}.json"
        summary |= {"volume": volume, "targets": names}
        summary["packed_dirs"] = {name: sweep_packed_dir(name) for name in names}
        if job == "sweep-pack":
            timeout = SWEEP_PACK_TIMEOUT_S[0] + SWEEP_PACK_TIMEOUT_S[1] * len(names)
            summary["budget_gate"] = require_sweep_budget(
                gross_spend_usd, sandbox_dollars(timeout, PACK_CPU, PACK_MEMORY_MB)
            )
            _run_sandbox(
                sweep_pack_shell_command(expected), summary, out, image=packer, cpu=PACK_CPU,
                memory=PACK_MEMORY_MB, volumes={base.VOLUME_ROOT: mounted}, timeout=timeout,
            )  # fmt: skip
            return
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", bucket):
            raise SystemExit("--bucket is <user>/<bucket>, the private bucket the jobs mount")
        timeout = STAGE_TIMEOUT_S[0] + STAGE_TIMEOUT_S[1] * len(names)
        summary |= {
            "bucket": bucket,
            "budget_gate": require_sweep_budget(gross_spend_usd, sandbox_dollars(timeout, STAGE_CPU, STAGE_MEMORY_MB)),
        }
        _run_sandbox(
            stage_shell_command(bucket, names), summary, out,
            image=modal.Image.debian_slim(python_version="3.12").pip_install(STAGE_HUB_CLI), cpu=STAGE_CPU,
            memory=STAGE_MEMORY_MB, volumes={base.VOLUME_ROOT: mounted}, timeout=timeout,
            secrets=[modal.Secret.from_name(STAGE_SECRET, required_keys=["HF_TOKEN"])],
        )  # fmt: skip
