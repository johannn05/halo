"""Run the Gate 1-2 probes on one Modal GPU, inside Halo's public 1.3.0 image.

    modal run scripts/edgethink/modal_gate12.py                       # H100, the four default steps
    modal run scripts/edgethink/modal_gate12.py --gpu H200
    modal run scripts/edgethink/modal_gate12.py --gpu B200 --steps check-env,probe-model
    modal run scripts/edgethink/modal_gate12.py::check_e4b_attn_meta    # CPU only, about a cent
    modal run scripts/edgethink/modal_gate12.py::check_e4b_push_meta    # CPU only: Halo's push, recorded

The image is Halo's own (``hopper-1.3.0`` for H100 and H200, ``blackwell-1.3.0`` for B200), unchanged: nothing is
installed into it by default. This checkout is added at ``/opt/edgethink`` (without ``.git``, logs or artifacts)
and put ahead of ``/workspace`` on ``PYTHONPATH``, so ``import halo`` resolves to the checkout's ``halo/``;
``check-env --container-runtime`` compares that tree with the image's and fails if they differ.

Reports go to the Modal Volume ``edgethink-runs`` under ``/mnt/halo/gate12/<run_id>/`` and, through the local
entrypoint, to ``logs/modal_gate12_<run_id>.json``. No region is pinned.

``probe-sync`` is not a step here: it needs a vLLM server beside the trainer, which Modal's recipes do not cover
(``human-docs/modal.md``). ``scripts/edgethink/hf_jobs_probe_sync.py`` builds that pair for Hugging Face Jobs.

The GPU type decides the image, and Modal reads both when this file is imported, before the entrypoint's arguments
are parsed. ``--gpu`` is therefore also read from ``sys.argv`` at import; ``EDGETHINK_MODAL_GPU`` does the same.
Other import-time settings, all optional:

``EDGETHINK_MODAL_HF_SECRET``   name of a Modal secret holding ``HF_TOKEN`` (the model is not gated; default none)
``EDGETHINK_MODAL_PIP``         ``whitehalo`` installs ``whitehalo==1.3.0``; ``legacy`` adds the two pins the legacy
                               Image Builder needs (``human-docs/modal.md``); default installs nothing
``EDGETHINK_MODAL_TIMEOUT_S``   function timeout in seconds (default 7200)
``EDGETHINK_MODAL_MEMORY_MB``   host memory reserved for the GPU function, in MiB (default 65536: ``probe-resume``
                               holds the model and a checkpoint of it in host memory while saving and loading)

``check_e4b_attn_meta`` is a second function in the same image without a GPU. It runs ``gate12_probe.py check-attn``:
the model is built from its config on the meta device under the per-tower attention dictionary, so the dictionary
is proven against the image's transformers before a GPU is rented.
"""

from __future__ import annotations

import datetime
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

# Keeps Modal's runtime apart from Halo's Python packages (human-docs/modal.md). Read when modal is imported.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

try:
    import modal
except ImportError:  # the command builders below are importable, and tested, without modal
    modal = None

APP_NAME = "edgethink-gate12"
VOLUME_NAME = "edgethink-runs"
VOLUME_ROOT = "/mnt/halo"
REMOTE_REPO = "/opt/edgethink"
HALO_WORKSPACE = "/workspace"
PROBE_SCRIPT = f"{REMOTE_REPO}/scripts/edgethink/gate12_probe.py"
MANIFEST_TEMPLATE = f"{REMOTE_REPO}/configs/edgethink/precision_manifest.json"
LOCAL_SCRATCH = "/tmp/edgethink_gate12"

HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
GPU_IMAGES = {"H100": HOPPER_IMAGE, "H200": HOPPER_IMAGE, "B200": BLACKWELL_IMAGE}
DEFAULT_GPU = "H100"
DEFAULT_MEMORY_MB = 65536
ATTN_META_STEP = "check-attn"
PUSH_META_STEP = "check-push"
META_STEPS = (ATTN_META_STEP, PUSH_META_STEP)
ATTN_META_TIMEOUT_S = 300
ATTN_META_REPORT_MARKER = "ATTN_META_REPORT_JSON: "
STDERR_TAIL_LINES = 60
DEFAULT_STEPS = ("check-env", "probe-model", "probe-resume", "check-packed")
KNOWN_STEPS = DEFAULT_STEPS
# Local-only paths stay off Modal: ``reference/`` holds the sealed benchmark problems and the probes read none of it.
LOCAL_DIR_IGNORE = [
    ".git", "logs", "artifacts", "reference", ".pytest_cache", "**/__pycache__", "**/*.pyc", "CLAUDE.local.md",
]
OPTIONAL_PACKAGES = ("sympy", "math_verify")
IMAGE_ENV = {
    "PYTHONPATH": f"{REMOTE_REPO}:{HALO_WORKSPACE}",
    "HALO_IN_CONTAINER": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "HF_HOME": f"{VOLUME_ROOT}/hf",
    "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
    "TMPDIR": f"{VOLUME_ROOT}/tmp",
    "HALO_DATA_ROOT": VOLUME_ROOT,
    "HALO_IMAGE_ROOT": HALO_WORKSPACE,
}
PIP_COMMANDS = {
    "": None,
    "whitehalo": "pip install 'whitehalo==1.3.0'",
    "legacy": "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'",
}

_HERE = Path(__file__).resolve()
# In the container Modal places this file under /root, where there is no checkout above it.
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 and (_HERE.parents[2] / "halo").is_dir() else Path(REMOTE_REPO)


def normalize_gpu(gpu: str) -> str:
    name = gpu.strip().upper()
    if name not in GPU_IMAGES:
        raise ValueError(f"--gpu must be one of {sorted(GPU_IMAGES)} (one GPU), got {gpu!r}")
    return name


def image_tag(gpu: str) -> str:
    return GPU_IMAGES[normalize_gpu(gpu)]


def gpu_from_argv(argv: Sequence[str], environ: Optional[dict[str, str]] = None) -> str:
    """The GPU type as ``--gpu X`` or ``--gpu=X`` on the command line, else ``EDGETHINK_MODAL_GPU``, else H100."""
    environ = os.environ if environ is None else environ
    chosen = environ.get("EDGETHINK_MODAL_GPU", DEFAULT_GPU)
    for index, argument in enumerate(argv):
        if argument == "--gpu" and index + 1 < len(argv):
            chosen = argv[index + 1]
        elif argument.startswith("--gpu="):
            chosen = argument.split("=", 1)[1]
    return normalize_gpu(chosen)


def parse_steps(steps: str) -> list[str]:
    """Comma-separated step names, in the order given. ``probe-sync`` and unknown names are refused."""
    names = [name.strip() for name in steps.split(",") if name.strip()]
    if not names:
        raise ValueError("--steps names no step")
    if "probe-sync" in names:
        raise ValueError(
            "probe-sync needs a vLLM server beside the trainer and does not run on Modal; "
            "see scripts/edgethink/hf_jobs_probe_sync.py"
        )
    unknown = [name for name in names if name not in KNOWN_STEPS]
    if unknown:
        raise ValueError(f"unknown step(s) {unknown}; known: {list(KNOWN_STEPS)}")
    if len(set(names)) != len(names):
        raise ValueError(f"a step is named twice: {names}")
    return names


def default_run_id(now: Optional[datetime.datetime] = None) -> str:
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return now.strftime("%Y%m%dT%H%M%SZ")


def run_dir(run_id: str) -> str:
    if not run_id or any(char in run_id for char in "/\\ ") or run_id.startswith("."):
        raise ValueError(f"run id {run_id!r} must be a plain name")
    return f"{VOLUME_ROOT}/gate12/{run_id}"


def step_command(step: str, run_id: str, python: str = "python") -> list[str]:
    """The probe command of one step, writing its report (and the manifest copy) into the run directory."""
    out = run_dir(run_id)
    manifest = f"{out}/precision_manifest.json"
    report = f"{out}/{step.replace('-', '_')}.json"
    base = [python, PROBE_SCRIPT, step, "--out", report]
    if step == "check-env":
        # The checkout is mounted without .git: the history checks are the local checkout's to pass.
        return base + ["--container-runtime", "--repo", REMOTE_REPO, "--image-root", HALO_WORKSPACE]
    if step == "probe-model":
        return base + ["--manifest", manifest]
    if step == "probe-resume":
        # A resumable checkpoint of the real model is tens of GB; it goes to the container's own disk.
        return base + ["--checkpoint", f"{LOCAL_SCRATCH}/probe_resume.pt"]
    if step == "check-packed":
        return base + ["--manifest", manifest, "--timebox-seconds", "600"]
    raise ValueError(f"unknown step {step!r}")


def image_plan(gpu: str, pip: str = "") -> dict[str, Any]:
    """Everything that defines the image, as plain data."""
    if pip not in PIP_COMMANDS:
        raise ValueError(f"EDGETHINK_MODAL_PIP must be one of {sorted(PIP_COMMANDS)}, got {pip!r}")
    return {
        "gpu": normalize_gpu(gpu),
        "registry_image": image_tag(gpu),
        "entrypoint": [],
        "run_commands": [PIP_COMMANDS[pip]] if PIP_COMMANDS[pip] else [],
        "env": dict(IMAGE_ENV),
        "local_dir": {"remote_path": REMOTE_REPO, "ignore": list(LOCAL_DIR_IGNORE)},
        "volume": {"name": VOLUME_NAME, "mount": VOLUME_ROOT, "version": 2},
        "memory_mb": memory_mb(),
    }


def _installed(distribution: str) -> Optional[str]:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def optional_package_report() -> dict[str, Any]:
    """Whether the optional math-grader backends are in this environment, and which one the grader would use."""
    report: dict[str, Any] = {name: _installed(name) for name in OPTIONAL_PACKAGES}
    try:
        from evaluation import active_math_grader_backend  # noqa: PLC0415

        report["active_math_grader_backend"] = active_math_grader_backend()
    except Exception as error:  # reported, not fatal: the probes do not grade answers
        report["active_math_grader_backend"] = f"unavailable: {type(error).__name__}: {error}"
    return report


def _tail(text: str, lines: int = 40) -> list[str]:
    return text.strip().splitlines()[-lines:]


def memory_mb(environ: Optional[dict[str, str]] = None) -> int:
    """Host memory to reserve for the GPU function, in MiB."""
    environ = os.environ if environ is None else environ
    value = int(environ.get("EDGETHINK_MODAL_MEMORY_MB", str(DEFAULT_MEMORY_MB)))
    if value < 1024:
        raise ValueError(f"EDGETHINK_MODAL_MEMORY_MB is in MiB and must be at least 1024, got {value}")
    return value


def run_probe_command(step: str, command: Sequence[str]) -> dict[str, Any]:
    """Run one probe command in the container, print its outcome, and return it with its JSON report."""
    step_started = time.monotonic()
    process = subprocess.run(list(command), cwd=REMOTE_REPO, capture_output=True, text=True)
    seconds = round(time.monotonic() - step_started, 1)
    report_path = Path(command[command.index("--out") + 1])
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
    print(f"[{'ok' if process.returncode == 0 else 'FAILED'}] {step}: exit {process.returncode}, {seconds} s")
    for line in _tail(process.stdout, 60):
        print(f"    {line}")
    if process.returncode != 0:
        for line in _tail(process.stderr, STDERR_TAIL_LINES):
            print(f"    stderr: {line}")
    return {
        "step": step,
        "command": list(command),
        "returncode": process.returncode,
        "seconds": seconds,
        "passed": process.returncode == 0,
        "report": report,
        "stdout_tail": _tail(process.stdout),
        "stderr_tail": _tail(process.stderr, STDERR_TAIL_LINES),
    }


def meta_command(step: str, run_id: str, python: str = "python") -> list[str]:
    if step not in META_STEPS:
        raise ValueError(f"unknown CPU step {step!r}; known: {list(META_STEPS)}")
    return [python, PROBE_SCRIPT, step, "--out", f"{run_dir(run_id)}/{step.replace('-', '_')}.json"]


def attn_meta_command(run_id: str, python: str = "python") -> list[str]:
    return meta_command(ATTN_META_STEP, run_id, python)


def run_attn_meta(run_id: str, step: str = ATTN_META_STEP) -> dict[str, Any]:
    """A CPU step (``check-attn`` or ``check-push``) in the container. Its whole report is printed on one marked
    line, since ``modal run`` of a function shows what the function prints and not what it returns."""
    started = time.monotonic()
    out = Path(run_dir(run_id))
    for directory in (out, Path(VOLUME_ROOT) / "hf", Path(VOLUME_ROOT) / "tmp"):
        directory.mkdir(parents=True, exist_ok=True)
    result = run_probe_command(step, meta_command(step, run_id, sys.executable))
    summary = {
        "run_id": run_id,
        "gpu": None,
        "image": HOPPER_IMAGE,
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_clock_seconds": round(time.monotonic() - started, 1),
        "passed": result["passed"],
        "steps": [result],
        "volume_path": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(ATTN_META_REPORT_MARKER + json.dumps(summary))
    print(f"{step} {'PASSED' if result['passed'] else 'FAILED'} in {summary['wall_clock_seconds']} s; {out}")
    return summary


def run_steps(steps: Sequence[str], run_id: str, gpu: str) -> dict[str, Any]:
    """Run the steps in order inside the container. A failed step does not stop the later ones."""
    started = time.monotonic()
    out = Path(run_dir(run_id))
    for directory in (out, Path(VOLUME_ROOT) / "hf" / "datasets", Path(VOLUME_ROOT) / "tmp", Path(LOCAL_SCRATCH)):
        directory.mkdir(parents=True, exist_ok=True)
    manifest = out / "precision_manifest.json"
    if not manifest.exists():
        shutil.copyfile(MANIFEST_TEMPLATE, manifest)

    results = [run_probe_command(step, step_command(step, run_id, sys.executable)) for step in steps]

    packages = optional_package_report()
    summary = {
        "run_id": run_id,
        "gpu": gpu,
        "image": image_tag(gpu),
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_clock_seconds": round(time.monotonic() - started, 1),
        "passed": all(result["passed"] for result in results),
        "steps": results,
        "optional_packages": packages,
        "precision_manifest": json.loads(manifest.read_text(encoding="utf-8")),
        "volume_path": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"sympy: {packages['sympy']}; math_verify: {packages['math_verify']}; "
          f"grader backend: {packages['active_math_grader_backend']}")
    print(f"{sum(r['passed'] for r in results)} of {len(results)} steps passed in "
          f"{summary['wall_clock_seconds']} s on {gpu}; reports in {out}")
    return summary


def summary_lines(summary: dict[str, Any]) -> list[str]:
    lines = [
        f"run {summary['run_id']} on {summary['gpu']} ({summary['image']}): "
        f"{'PASSED' if summary['passed'] else 'FAILED'} in {summary['wall_clock_seconds']} s"
    ]
    for result in summary["steps"]:
        report = result.get("report") or {}
        failed = [check["name"] for check in report.get("checks", []) if check.get("status") == "fail"]
        lines.append(
            f"  {result['step']}: exit {result['returncode']}, {result['seconds']} s"
            + (f", failed checks: {failed}" if failed else "")
        )
    packages = summary["optional_packages"]
    lines.append(
        f"  sympy {packages['sympy']}, math_verify {packages['math_verify']}, "
        f"grader backend {packages['active_math_grader_backend']}"
    )
    return lines


GPU = gpu_from_argv(sys.argv)

if modal is not None:
    _plan = image_plan(GPU, os.environ.get("EDGETHINK_MODAL_PIP", ""))
    image = modal.Image.from_registry(_plan["registry_image"]).entrypoint(_plan["entrypoint"])
    if _plan["run_commands"]:
        image = image.run_commands(*_plan["run_commands"])
    # The local directory goes last: Modal adds it when the container starts, so a change to the checkout does not
    # rebuild anything above it.
    image = image.env(_plan["env"]).add_local_dir(
        str(REPO_ROOT), remote_path=_plan["local_dir"]["remote_path"], ignore=_plan["local_dir"]["ignore"]
    )
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    _secret_name = os.environ.get("EDGETHINK_MODAL_HF_SECRET", "")
    app = modal.App(APP_NAME)

    @app.function(
        image=image,
        gpu=GPU,
        memory=_plan["memory_mb"],
        volumes={VOLUME_ROOT: volume},
        secrets=[modal.Secret.from_name(_secret_name)] if _secret_name else [],
        timeout=int(os.environ.get("EDGETHINK_MODAL_TIMEOUT_S", "7200")),
    )
    def gate12(steps: list[str], run_id: str, gpu: str) -> dict[str, Any]:
        try:
            return run_steps(steps, run_id, gpu)
        finally:
            volume.commit()

    @app.function(
        image=image,
        cpu=4,
        memory=16384,
        volumes={VOLUME_ROOT: volume},
        secrets=[modal.Secret.from_name(_secret_name)] if _secret_name else [],
        timeout=ATTN_META_TIMEOUT_S,
    )
    def check_e4b_attn_meta(run_id: str = "") -> dict[str, Any]:
        """No GPU. Fails, and ``modal run`` with it, unless the per-tower dictionary builds the model."""
        try:
            summary = run_attn_meta(run_id or f"{default_run_id()}_attn_meta")
        finally:
            volume.commit()
        if not summary["passed"]:
            raise RuntimeError("check-attn failed: see the checks printed above")
        return summary

    @app.function(
        image=image,
        cpu=4,
        memory=16384,
        volumes={VOLUME_ROOT: volume},
        secrets=[modal.Secret.from_name(_secret_name)] if _secret_name else [],
        timeout=ATTN_META_TIMEOUT_S,
    )
    def check_e4b_push_meta(run_id: str = "") -> dict[str, Any]:
        """No GPU. Halo's weight push over the wrapped model on the meta device, into a sender that records."""
        try:
            summary = run_attn_meta(run_id or f"{default_run_id()}_push_meta", PUSH_META_STEP)
        finally:
            volume.commit()
        if not summary["passed"]:
            raise RuntimeError("check-push failed: see the checks printed above")
        return summary

    @app.local_entrypoint()
    def main(gpu: str = DEFAULT_GPU, steps: str = ",".join(DEFAULT_STEPS), run_id: str = "", save_local: bool = True):
        if normalize_gpu(gpu) != GPU:
            raise SystemExit(f"--gpu {gpu} does not match the GPU this file was imported for ({GPU})")
        names = parse_steps(steps)
        run_id = run_id or default_run_id()
        run_dir(run_id)
        summary = gate12.remote(names, run_id, GPU)
        for line in summary_lines(summary):
            print(line)
        if save_local:
            path = REPO_ROOT / "logs" / f"modal_gate12_{run_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(f"saved {path}")
        if not summary["passed"]:
            raise SystemExit(1)
