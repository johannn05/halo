"""Wave G on Modal: the native hybrid QAT-SFT job of ``wave_g_train.py``, unchanged, on one H200 of ``edgethink-runs``.

    python scripts/edgethink/wave_g_train_modal.py plan --recipe configs/edgethink/wave_g_g1.yaml [--smoke-step 5]
    python scripts/edgethink/wave_g_train_modal.py launch --recipe <arm.yaml> --spent-dollars <Modal spend> [--wait]
    python scripts/edgethink/wave_g_train_modal.py verify-inputs ...   (inside the CPU check, before any GPU)
    python scripts/edgethink/wave_g_train_modal.py seal ...            (inside the GPU job, after the run)

The arm file, its checks, the start and digest wiring and the in-job orchestration (step-0 screen, real pause with a
full checkpoint, gate, exact resume, mobility, grad norms, exposure, staging) are ``wave_g_train``'s: this module
only moves them from an HF ``h200`` job to a Modal function. The start master is read from the Volume and its
SHA-256 checked against the Volume's ``checksums.json`` and the arm's pin on a CPU container before a GPU starts;
outputs go to ``runs/wave_g_<tag>/`` and nowhere else. ``launch`` refuses unless the plan has no problem; the
functions' fixed timeouts bound what a run can cost.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

SCRIPTS = Path(__file__).resolve().parent
REMOTE_SCRIPTS = "/opt/edgethink/scripts/edgethink"
for _entry in (str(SCRIPTS), REMOTE_SCRIPTS):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import hf_jobs_bundle as bundles  # noqa: E402
import modal_train_eval as base  # noqa: E402
import wave_g_train as g  # noqa: E402

try:
    import modal
except ImportError:  # the plan, the in-container commands and the tests do not need it
    modal = None

REPO_ROOT = g.REPO_ROOT
APP_NAME = "edgethink-wave-g-train"
RUNS_ROOT = "runs"
NAMESPACE_PREFIX = "wave_g_"
INPUTS, TRAIN, SMOKE = "inputs", "train", "smoke"
CHECKSUMS_FILE = "checksums.json"  # name -> {"sha256", "bytes"}, as modal_stage_bucket writes it
SCREEN_NAME = "screen.jsonl"
INPUTS_CHECK = "inputs_check.json"
# Where the Volume holds what an arm starts from: each recorded start master's folder (with its checksums.json) and
# the published affine grid the B200 pack staged (the grid has no checksums.json there; the arm's pin checks it).
VOLUME_MASTERS = {f"{g.wave_d.REMOTE_ROOT}/train/{g.control.DECODER_MASTER}": f"masters/{g.wave_d.REMOTE_ROOT}"}
VOLUME_AFFINE_PARAMS = {
    g.wave_d.AFFINE_PARAMS_REMOTE: "b200_smoke_23/inputs_h3_qat_23/affine_params_conv_w4_h3_affine.safetensors"
}
STOCK_SNAPSHOT = base.STOCK_SNAPSHOT

GPU = "H200"
CPU = 4.0
MEMORY_MB = base.GPU_MEMORY_MB
EPHEMERAL_DISK_MB = 256 * 1024  # two full checkpoints (~40 GB each), two master copies, the overlay scratch
# Modal's list prices per second, read on modal.com/pricing on 2026-12-07 (functions are billed at list price and
# are preemptible; ``retries=0`` makes a preempted run fail loud instead of restarting over its own outputs).
H200_USD_PER_SECOND = 0.001386
CORE_USD_PER_SECOND = 0.0000131
GIB_USD_PER_SECOND = 0.00000222
# What the three Prompt 23 H200 arms were billed per hour of GPU time ($10.45 for 1.95 h): GPU, CPU and memory.
MEASURED_USD_PER_HOUR = 5.35
# Container start and image pull before the job's own clock (not in Wave D's HF job time).
CONTAINER_START_SECONDS = 90.0
TRAIN_TIMEOUT_MINUTES = int(os.environ.get("EDGETHINK_WAVE_G_MODAL_TIMEOUT_MIN", "42"))
SMOKE_TIMEOUT_MINUTES = g.SMOKE_TIMEOUT_MINUTES
SMOKE_CAP_DOLLARS = 2.00
# Wave D's two HF smokes ($0.91 and $0.99 at $5.00/h): about 684 s of job time.
SMOKE_JOB_SECONDS = 684.0
CHECK_CPU = 4.0
CHECK_MEMORY_MB = 8192
CHECK_TIMEOUT_S = 10 * 60
# The owner's figure for the competition-funded Modal development balance; the $30 reserve and the $9 final
# validation are outside it.
MODAL_BALANCE_DOLLARS = 8.81
G0_RECIPE = "configs/edgethink/wave_g_g0.yaml"
G0_MATCHED_FIELDS = (
    "start_master_remote", "start_master_sha256", "grid_calibration_sha256", "step0_fake_quant_sha256",
    "affine_params_remote", "affine_params_sha256", "pause_step", "held_out_loss_steps", "deploy_target",
)  # fmt: skip
G0_UNMATCHED_REPORT = "g0_match_report.json"  # what match-g0 writes when no binning reaches 2%
LOG_DIR = REPO_ROOT / "logs" / "wave_g"


@dataclasses.dataclass(frozen=True)
class Layout:
    """The run's paths on the Volume, relative to it."""

    namespace: str
    inputs: str
    train: str
    smoke: str
    master: str
    checksums: str
    affine_params: str


def layout(run: g.RunSpec) -> Layout:
    """Where an arm reads and writes on the Volume. Raises ``ValueError`` for a start or grid the Volume does not
    hold, and for a tag that is not a plain name."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", run.tag):
        raise ValueError(f"tag {run.tag!r} is not a plain name")
    if run.start_master_remote not in VOLUME_MASTERS:
        raise ValueError(f"{run.start_master_remote} has no Volume copy: {sorted(VOLUME_MASTERS)}")
    if run.affine_params_remote not in VOLUME_AFFINE_PARAMS:
        raise ValueError(f"{run.affine_params_remote} has no Volume copy: {sorted(VOLUME_AFFINE_PARAMS)}")
    folder = VOLUME_MASTERS[run.start_master_remote]
    namespace = f"{RUNS_ROOT}/{NAMESPACE_PREFIX}{run.tag}"
    return Layout(
        namespace=namespace, inputs=f"{namespace}/{INPUTS}", train=f"{namespace}/{TRAIN}",
        smoke=f"{namespace}/{SMOKE}", master=f"{folder}/{g.control.DECODER_MASTER}",
        checksums=f"{folder}/{CHECKSUMS_FILE}", affine_params=VOLUME_AFFINE_PARAMS[run.affine_params_remote],
    )  # fmt: skip


def mounted(relative: str) -> str:
    return base.volume_path(relative)


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------


def usd_per_second(cpu: float = CPU, memory_mb: int = MEMORY_MB) -> float:
    """List price of the GPU function each second at its CPU and memory reservation."""
    return H200_USD_PER_SECOND + cpu * CORE_USD_PER_SECOND + memory_mb / 1024 * GIB_USD_PER_SECOND


def expected_seconds(steps: int, supervised_tokens: Optional[int], *, smoke: bool = False) -> float:
    """The function's expected life: ``wave_g_train``'s HF job model (Wave D's fixed time, per-step time scaled by
    supervised tokens per step, the mobility loads), or Wave D's smoke, plus the container start."""
    job = SMOKE_JOB_SECONDS if smoke else g.expected_training_seconds(steps, supervised_tokens)
    return job + CONTAINER_START_SECONDS


def budget(
    steps: int, supervised_tokens: Optional[int], cap_dollars: float, *, smoke: bool = False,
    timeout_minutes: Optional[int] = None, spent_dollars: float = 0.0, balance_dollars: float = MODAL_BALANCE_DOLLARS,
) -> tuple[dict[str, Any], list[str]]:  # fmt: skip
    """The timeout's worst case against the cap and the balance, and the expected time against the timeout."""
    minutes = timeout_minutes or (SMOKE_TIMEOUT_MINUTES if smoke else TRAIN_TIMEOUT_MINUTES)
    cap = SMOKE_CAP_DOLLARS if smoke else cap_dollars
    per_second = usd_per_second()
    timeout_s = minutes * 60
    expected = expected_seconds(steps, supervised_tokens, smoke=smoke)
    worst = round(timeout_s * per_second, 4)
    gate = {
        "gpu": GPU, "cpu": CPU, "memory_mb": MEMORY_MB, "usd_per_second_list": round(per_second, 7),
        "usd_per_hour_list": round(per_second * 3600, 3), "measured_usd_per_hour": MEASURED_USD_PER_HOUR,
        "timeout_minutes": minutes, "expected_seconds": round(expected, 1),
        "expected_dollars_list": round(expected * per_second, 2),
        "expected_dollars_measured_rate": round(expected * MEASURED_USD_PER_HOUR / 3600, 2),
        "worst_case_dollars": worst, "cap_dollars": cap, "spent_dollars": spent_dollars,
        "balance_dollars": balance_dollars,
    }  # fmt: skip
    problems = []
    if worst > cap + 1e-9:
        problems.append(f"a {minutes}-minute H200 function can cost ${worst:.2f}, over the ${cap:.2f} cap")
    if expected > g.TIMEOUT_HEADROOM * timeout_s:
        problems.append(
            f"expected {expected:.0f} s is over {g.TIMEOUT_HEADROOM:.0%} of the {minutes}-minute timeout: raise "
            "EDGETHINK_WAVE_G_MODAL_TIMEOUT_MIN and the arm's cap together"
        )
    if spent_dollars < 0:
        problems.append("--spent-dollars must be what Modal's billing report shows, not negative")
    elif spent_dollars + worst > balance_dollars + 1e-9:
        problems.append(
            f"spent ${spent_dollars:.2f} + worst case ${worst:.2f} is over the ${balance_dollars:.2f} Modal balance"
        )
    return gate, problems


# ---------------------------------------------------------------------------
# Checks of the plan
# ---------------------------------------------------------------------------


def _manifest(arm: g.Arm, repo: Path) -> dict[str, Any]:
    path = repo / arm.run.dataset_dir / g.MANIFEST_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _hf_only(problem: str) -> bool:
    """A ``check_arm`` refusal about the HF job's own limit and cap, which the Modal budget replaces."""
    return "h200 job can cost" in problem or "-minute limit; raise the limit and the cap" in problem


def g0_prespecification_problems(g1: g.Arm, g0: g.Arm, *, repo: Path = REPO_ROOT) -> list[str]:
    """Why G0 is not fixed against this G1: a different start, schedule or recipe, an unlocked or unbuilt G0, or a
    G0 matched to other G1 rows (replay ids, row count, supervised tokens)."""
    problems: list[str] = []
    if g0.run.arm != "g0":
        problems.append(f"{g0.path} is arm {g0.run.arm!r}, not g0")
    if dict(g0.halo) != dict(g1.halo) or dict(g0.edge) != dict(g1.edge):
        problems.append("G0's Halo keys or edgethink block differ from G1's: the optimizer, schedule and seed must match")
    for field in G0_MATCHED_FIELDS:
        if getattr(g0.run, field) != getattr(g1.run, field):
            problems.append(f"G0's {field} differs from G1's")
    if not g._is_sha256(g0.run.dataset_sha256):
        return [*problems, "G0 is not locked: run match-g0 on G1's rows.jsonl, pin its dataset_sha256 in the G0 arm "
                           "and commit it before G1 is launched"]  # fmt: skip
    problems += [f"G0: {problem}" for problem in g.dataset_problems(g0, repo=repo) if not _hf_only(problem)]
    manifest, g1_manifest = _manifest(g0, repo), _manifest(g1, repo)
    if not manifest.get("matched") or not manifest.get("identical_update_count"):
        problems.append("G0's manifest does not record a match with an identical update count")
    recorded = manifest.get("g1") or {}
    if (recorded.get("rows"), recorded.get("supervised_tokens")) != (
        g1_manifest.get("rows_train"), g1_manifest.get("supervised_tokens_train")
    ):
        problems.append("G0 was matched to other G1 rows (rows or supervised tokens differ from G1's manifest)")
    rows = {}
    for name, arm in (("g1", g1), ("g0", g0)):
        path = repo / arm.run.dataset_dir / g.ROWS_FILE
        rows[name] = g.read_jsonl(path) if path.is_file() else []
    replay = {name: sorted(str(row["id"]) for row in found if (row.get(g.RUN_KEY) or {}).get("kind") == "replay")
              for name, found in rows.items()}  # fmt: skip
    if replay["g1"] != replay["g0"]:
        problems.append("G0's replay rows are not G1's")
    return problems


def plan_record(
    arm: g.Arm, *, smoke_step: Optional[int] = None, spent_dollars: float = 0.0,
    balance_dollars: float = MODAL_BALANCE_DOLLARS, g0_arm: Optional[g.Arm] = None, no_g0_deviation: str = "",
    existing: Iterable[str] = (), timeout_minutes: Optional[int] = None, repo: Path = REPO_ROOT,
) -> dict[str, Any]:  # fmt: skip
    """The dry run of a Modal launch: what runs, from what, into where, at what cost, and every reason not to.

    ``existing`` lists the Volume paths already present under the run's namespace (the launch reads them)."""
    run, steps = arm.run, int(arm.halo["max_steps"])
    smoke = smoke_step is not None
    problems = [problem for problem in g.check_arm(arm, repo=repo) if not _hf_only(problem)]
    try:
        paths = layout(run)
    except ValueError as error:
        return {"arm": dataclasses.asdict(run), "problems": [*problems, str(error)], "launchable": False}
    if smoke and not 1 <= smoke_step <= steps - g.wave_d.SMOKE_RESUMED_STEPS:
        problems.append(f"--smoke-step {smoke_step} leaves no {g.wave_d.SMOKE_RESUMED_STEPS} steps to resume")
    manifest = _manifest(arm, repo)
    gate, over = budget(
        steps, manifest.get("supervised_tokens_train"), run.cap_dollars, smoke=smoke, timeout_minutes=timeout_minutes,
        spent_dollars=spent_dollars, balance_dollars=balance_dollars,
    )  # fmt: skip
    problems += over
    target = paths.smoke if smoke else paths.train
    taken = sorted(path for path in existing if path == target or path.startswith(f"{target}/"))
    if taken:
        problems.append(f"{target} already exists on the Volume ({taken[:3]}): a run never writes over another")
    if run.arm == "g1" and not smoke:
        if g0_arm is None:
            problems.append("no G0 arm was given: G0 must be fixed before G1 runs")
        elif no_g0_deviation:
            unmatched = repo / g0_arm.run.dataset_dir / G0_UNMATCHED_REPORT
            if g._is_sha256(g0_arm.run.dataset_sha256) or not (
                unmatched.is_file() and json.loads(unmatched.read_text(encoding="utf-8")).get("matched") is False
            ):
                problems.append(f"--no-g0-deviation needs an unlocked G0 and match-g0's {G0_UNMATCHED_REPORT} with "
                                "matched false: it records a G0 that could not be built, not a skipped one")  # fmt: skip
        else:
            problems += g0_prespecification_problems(arm, g0_arm, repo=repo)
    uploads = inputs_to_upload(arm, repo)
    problems += [f"upload {name} is missing: {path}" for name, path in uploads.items() if not Path(path).exists()]
    return {
        "stage": "smoke" if smoke else "train",
        "arm": dataclasses.asdict(run),
        "volume": base.VOLUME_NAME,
        "layout": dataclasses.asdict(paths),
        "image": base.HOPPER_IMAGE,
        "digests": g.digest_wiring(run),
        "budget": gate,
        "g0_deviation": no_g0_deviation or None,
        "check_commands": check_commands(arm, smoke=smoke),
        "train_commands": train_commands(arm, smoke_step=smoke_step),
        "problems": problems,
        "launchable": not problems,
    }


# ---------------------------------------------------------------------------
# What the containers run
# ---------------------------------------------------------------------------


def inputs_to_upload(arm: g.Arm, repo: Path = REPO_ROOT) -> dict[str, Path]:
    """Name under ``<namespace>/inputs/`` to local path: the Arrow dataset, its manifest and the screen."""
    folder = repo / arm.run.dataset_dir
    return {g.DATASET_DIR: folder / g.DATASET_DIR, "dataset_manifest.json": folder / g.MANIFEST_FILE,
            SCREEN_NAME: g.screen.SCREEN_FILE}  # fmt: skip


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def check_commands(arm: g.Arm, *, smoke: bool = False, python: str = "python") -> list[list[str]]:
    """The CPU container's one command: every input on the Volume against its pin, and the run's output folder
    empty, before a GPU starts."""
    paths = layout(arm.run)
    screen = g.screen.SCREEN_FILE
    return [[
        python, "-u", f"{base.REMOTE_REPO}/scripts/edgethink/wave_g_train_modal.py", "verify-inputs",
        "--recipe", g.recipe_argument(arm), "--master", mounted(paths.master), "--checksums", mounted(paths.checksums),
        "--affine-params", mounted(paths.affine_params), "--inputs", mounted(paths.inputs),
        "--screen-sha256", file_sha256(screen) if Path(screen).is_file() else "<missing>",
        "--publish-dir", mounted(paths.smoke if smoke else paths.train),
        "--out", mounted(f"{paths.inputs}/{SMOKE if smoke else TRAIN}_{INPUTS_CHECK}"),
    ]]  # fmt: skip


def train_commands(arm: g.Arm, *, smoke_step: Optional[int] = None, python: str = "python") -> list[list[str]]:
    """The GPU container's commands: the screen where the job reads it, ``wave_g_train.py train-job`` on the
    Volume's start, grid and stock snapshot into the run's folder, and the seal of what it staged."""
    paths = layout(arm.run)
    publish = mounted(paths.smoke if smoke_step is not None else paths.train)
    inputs = mounted(paths.inputs)
    job = [
        python, "-u", f"{base.REMOTE_REPO}/scripts/edgethink/wave_g_train.py", "train-job",
        "--recipe", g.recipe_argument(arm), "--dataset", f"{inputs}/{g.DATASET_DIR}",
        "--dataset-manifest", f"{inputs}/dataset_manifest.json", "--master", mounted(paths.master),
        "--affine-params", mounted(paths.affine_params), "--publish-dir", publish, "--stock", STOCK_SNAPSHOT,
        *(["--stop-at-step", str(int(smoke_step))] if smoke_step is not None else []),
    ]  # fmt: skip
    return [
        ["bash", "-c", f"mkdir -p {bundles.IO_DIR} && cp {inputs}/{SCREEN_NAME} {bundles.IO_DIR}/{SCREEN_NAME}"],
        job,
        [python, "-u", f"{base.REMOTE_REPO}/scripts/edgethink/wave_g_train_modal.py", "seal", "--publish-dir", publish],
    ]


def require_start_master(
    master: Path, checksums: Path, run: g.RunSpec, *, sha256: Callable[[Path], str] = file_sha256
) -> dict[str, Any]:
    """The Volume's start master, required to be the recorded one by its ``checksums.json``, the arm's pin, the
    driver's record and its own bytes. Raises ``RuntimeError`` otherwise."""
    recorded = g.START_MASTERS.get(run.start_master_remote)
    if recorded is None:
        raise RuntimeError(f"{run.start_master_remote} is not a recorded start master")
    if not checksums.is_file():
        raise RuntimeError(f"{checksums} is missing: the Volume copy of the start was never verified")
    entry = json.loads(checksums.read_text(encoding="utf-8")).get(g.control.DECODER_MASTER) or {}
    pins = {"checksums.json": entry.get("sha256"), "arm": run.start_master_sha256, "record": recorded.sha256}
    if len(set(pins.values())) != 1:
        raise RuntimeError(f"the start master's digests disagree: {pins}")
    size = master.stat().st_size if master.is_file() else None
    if size != recorded.bytes or entry.get("bytes") not in (None, recorded.bytes):
        raise RuntimeError(f"{master} is {size} bytes ({entry.get('bytes')} in checksums.json), not {recorded.bytes}")
    found = sha256(master)
    if found != recorded.sha256:
        raise RuntimeError(f"{master} hashes to {found}, checksums.json and the arm pin {recorded.sha256}")
    return {"file": str(master), "bytes": size, "sha256": found, "matches_checksums_json": True, "matches_arm": True}


def verify_inputs(args: argparse.Namespace, *, sha256: Callable[[Path], str] = file_sha256) -> int:
    """Inside the CPU container: the start master, the grid, the dataset and the screen against their pins, and an
    empty output folder. Writes the record; exit 1 on the first mismatch."""
    report: dict[str, Any] = {"passed": False}
    try:
        run = g.load_arm(REPO_ROOT / args.recipe).run
        inputs = Path(args.inputs)
        publish = Path(args.publish_dir)
        if publish.exists() and any(publish.iterdir()):
            raise RuntimeError(f"{publish} is not empty: a run never writes over another")
        report["start_master"] = require_start_master(Path(args.master), Path(args.checksums), run, sha256=sha256)
        grid = sha256(Path(args.affine_params))
        if grid != run.affine_params_sha256:
            raise RuntimeError(f"the affine grid hashes to {grid}, the arm pins {run.affine_params_sha256}")
        report["affine_params"] = {"file": args.affine_params, "sha256": grid}
        report["dataset"] = g.verify_dataset_dir(inputs / g.DATASET_DIR, run.dataset_sha256)
        manifest = json.loads((inputs / "dataset_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("dataset_sha256") != run.dataset_sha256:
            raise RuntimeError(f"the uploaded manifest is for {manifest.get('dataset_sha256')}, not {run.dataset_sha256}")
        screen = sha256(inputs / SCREEN_NAME)
        if screen != args.screen_sha256:
            raise RuntimeError(f"the uploaded screen hashes to {screen}, the local one to {args.screen_sha256}")
        report["screen_sha256"] = screen
        report["passed"] = True
    except Exception as error:  # noqa: BLE001 - the record must say why the check stopped
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["passed"] else 1


def seal(args: argparse.Namespace, *, sha256: Callable[[Path], str] = file_sha256) -> int:
    """Inside the GPU container, after the job: ``checksums.json`` beside the staged master and the train report,
    only when the job passed and the file on the Volume is the one it hashed, at the master's size."""
    publish = Path(args.publish_dir)
    report = json.loads((publish / "train_report.json").read_text(encoding="utf-8"))
    master = publish / g.control.DECODER_MASTER
    recorded = (report.get("decoder_master") or {}).get("sha256")
    size = next(iter(g.START_MASTERS.values())).bytes
    problems = [
        *([] if report.get("passed") else [f"the job did not pass: {report.get('error')}"]),
        *([] if master.is_file() and master.stat().st_size == size else [f"{master} is missing or not {size} bytes"]),
    ]
    if not problems and sha256(master) != recorded:
        problems.append(f"{master} is not the file the job hashed ({recorded})")
    if problems:
        print(json.dumps({"sealed": False, "problems": problems}, indent=2), flush=True)
        return 1
    sums = {name: {"sha256": sha256(publish / name), "bytes": (publish / name).stat().st_size}
            for name in (g.control.DECODER_MASTER, "train_report.json")}  # fmt: skip
    (publish / CHECKSUMS_FILE).write_text(json.dumps(sums, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sealed": True, "checksums": sums, "final_snap_sha256": report.get("final_snap_sha256")},
                     indent=2), flush=True)  # fmt: skip
    return 0


# ---------------------------------------------------------------------------
# Modal: the two functions and the launch
# ---------------------------------------------------------------------------


if modal is not None:
    _here = Path(__file__).resolve()
    _local = len(_here.parents) > 2 and (_here.parents[2] / "halo").is_dir()
    _repo_root = _here.parents[2] if _local else Path(base.REMOTE_REPO)
    trainer_image = modal.Image.from_registry(base.HOPPER_IMAGE).entrypoint([]).env(base.TRAINER_ENV)
    if _repo_root.is_dir():
        trainer_image = trainer_image.add_local_dir(
            str(_repo_root), remote_path=base.REMOTE_REPO, ignore=base.LOCAL_DIR_IGNORE
        )
    volume = modal.Volume.from_name(base.VOLUME_NAME, create_if_missing=False, version=2)
    app = modal.App(APP_NAME)

    @app.function(
        image=trainer_image, cpu=CHECK_CPU, memory=CHECK_MEMORY_MB, volumes={base.VOLUME_ROOT: volume},
        timeout=CHECK_TIMEOUT_S, retries=0,
    )
    def check_inputs(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()

    _GPU_OPTIONS = {"image": trainer_image, "gpu": GPU, "cpu": CPU, "memory": MEMORY_MB,
                    "ephemeral_disk": EPHEMERAL_DISK_MB, "volumes": {base.VOLUME_ROOT: volume}, "retries": 0}

    @app.function(**_GPU_OPTIONS, timeout=TRAIN_TIMEOUT_MINUTES * 60)
    def train_function(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()

    @app.function(**_GPU_OPTIONS, timeout=SMOKE_TIMEOUT_MINUTES * 60)
    def smoke_function(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()


def volume_entries(prefix: str) -> list[str]:
    """Every path under ``prefix`` of the Volume; empty when it does not exist."""
    mounted_volume = modal.Volume.from_name(base.VOLUME_NAME, create_if_missing=False, version=2)
    try:
        return [entry.path.lstrip("/") for entry in mounted_volume.listdir(prefix, recursive=True)]
    except (FileNotFoundError, modal.exception.NotFoundError):  # the namespace is new
        return []


def upload_inputs(arm: g.Arm, inputs: str) -> dict[str, str]:
    """Put the dataset folder, its manifest and the screen under ``inputs`` of the Volume; returns what went where."""
    sent: dict[str, str] = {}
    with volume.batch_upload(force=False) as batch:
        for name, local in inputs_to_upload(arm).items():
            remote = f"/{inputs}/{name}"
            if Path(local).is_dir():
                batch.put_directory(str(local), remote)
            else:
                batch.put_file(str(local), remote)
            sent[name] = remote
    return sent


def launch(args: argparse.Namespace) -> int:
    """Print the plan; with no problem, upload the inputs, run the CPU check and spawn the H200 job."""
    if modal is None:
        print("stopped: the modal package is not installed; nothing was started")
        return 2
    arm = g.load_arm(REPO_ROOT / args.recipe)
    paths = layout(arm.run)
    record = plan_record(
        arm, smoke_step=args.smoke_step, spent_dollars=args.spent_dollars, balance_dollars=args.balance_dollars,
        g0_arm=g.load_arm(REPO_ROOT / args.g0_recipe) if arm.run.arm == "g1" else None,
        no_g0_deviation=args.no_g0_deviation, existing=volume_entries(paths.namespace),
    )  # fmt: skip
    print(json.dumps(record, indent=2, default=str))
    if record["problems"]:
        print(f"stopped: refusing to launch: {record['problems']}")
        return 2
    record["modal_profile"] = base.require_profile()
    run_id = f"{NAMESPACE_PREFIX}{arm.run.tag}_{record['stage']}_{base.default_run_id()}"
    record["run_id"] = run_id
    if not volume_entries(paths.inputs):
        record["uploaded"] = upload_inputs(arm, paths.inputs)
    function = smoke_function if args.smoke_step is not None else train_function
    with modal.enable_output(), app.run(detach=True):
        checked = check_inputs.remote(record["check_commands"], run_id, "check_inputs")
        record["inputs_check"] = {key: checked.get(key) for key in ("passed", "steps")}
        if not checked.get("passed"):
            print(f"stopped: the input check failed: {checked.get('steps')}")
            _save(record)
            return 1
        call = function.spawn(record["train_commands"], run_id, record["stage"])
        record["function_call_id"] = call.object_id
        print(f"spawned {record['stage']} as {call.object_id} (app {APP_NAME}, detached)", flush=True)
        if args.wait:
            record["result"] = call.get()
    path = _save(record)
    print(f"saved {path}")
    return 0 if not args.wait or (record.get("result") or {}).get("passed") else 1


def _save(record: Mapping[str, Any]) -> Path:
    path = LOG_DIR / f"modal_{record['run_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def plan(args: argparse.Namespace) -> int:
    arm = g.load_arm(REPO_ROOT / args.recipe)
    record = plan_record(
        arm, smoke_step=args.smoke_step, spent_dollars=args.spent_dollars, balance_dollars=args.balance_dollars,
        g0_arm=g.load_arm(REPO_ROOT / args.g0_recipe) if arm.run.arm == "g1" else None,
        no_g0_deviation=args.no_g0_deviation,
    )  # fmt: skip
    print(json.dumps({**record, "submitted": False}, indent=2, default=str))
    print("# Dry run: nothing was uploaded or started; the Volume was not read. `launch` re-plans with it.")
    return 0 if record["launchable"] else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "launch"):
        command = commands.add_parser(name, help="dry run" if name == "plan" else "plan, check, spawn")
        command.add_argument("--recipe", required=True, help="the arm file, e.g. configs/edgethink/wave_g_g1.yaml")
        command.add_argument("--smoke-step", type=int, default=None, help="a smoke: pause here, resume two steps")
        command.add_argument("--spent-dollars", type=float, default=0.0, help="Modal spend so far on this balance")
        command.add_argument("--balance-dollars", type=float, default=MODAL_BALANCE_DOLLARS)
        command.add_argument("--g0-recipe", default=G0_RECIPE, help="the G0 arm a G1 launch requires locked")
        command.add_argument("--no-g0-deviation", default="", help="DEVIATIONS reference when match-g0 found no G0")
        if name == "launch":
            command.add_argument("--wait", action="store_true")
    checking = commands.add_parser("verify-inputs", help="inside the CPU container")
    for flag in ("--recipe", "--master", "--checksums", "--affine-params", "--inputs", "--screen-sha256",
                 "--publish-dir", "--out"):  # fmt: skip
        checking.add_argument(flag, required=True)
    sealing = commands.add_parser("seal", help="inside the GPU container, after the job")
    sealing.add_argument("--publish-dir", required=True)
    args = parser.parse_args(argv)
    handlers = {"plan": plan, "launch": launch, "verify-inputs": verify_inputs, "seal": seal}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
