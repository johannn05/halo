"""Dedicated Modal runner for #21B2 (Pre-Gate B, 2-step QAD smoke, 250-step recovery legs, Step-125 gate, pin+export).

    python -m modal run scripts/edgethink/modal_qad_21b2.py --job pregate-b
    python -m modal run scripts/edgethink/modal_qad_21b2.py --job gpu-smoke
    python -m modal run scripts/edgethink/modal_qad_21b2.py --job qad-train --stop-at-step 125 --run-gate
    python -m modal run scripts/edgethink/modal_qad_21b2.py --job qad-train --resume runs/qad_21b2_affine_w3/checkpoint-125
    python -m modal run scripts/edgethink/modal_qad_21b2.py --job pin-and-export --step 250

Uses its own Modal App name (``edgethink-21b2-qad``) for exact per-workstream billing attribution and enforces
strict server-side timeouts on every function (15m Pre-Gate B, 15m smoke, 30m train leg, 12m gate, 20m pin+export).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

SCRIPTS = Path(__file__).resolve().parent
REMOTE_SCRIPTS = "/opt/edgethink/scripts/edgethink"
for _entry in (str(SCRIPTS), REMOTE_SCRIPTS):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import modal_train_eval as base  # noqa: E402

try:
    import modal
except ImportError:
    modal = None

APP_NAME = "edgethink-21b2-qad"
RECIPE = "configs/edgethink/recipes/qad_w3_affine_21b2.yaml"
RUN_DIR = "runs/qad_21b2_affine_w3"
EXPORT_DIR = "checkpoints/qad_21b2_affine_w3_step250"
GATE_PROMPTS_VOLUME = f"{base.VOLUME_ROOT}/diagnostics_21a/gate175_prompts.jsonl"
PROBE_ROWS_VOLUME = f"{base.VOLUME_ROOT}/calibration/rows/probe_rows.jsonl"
CALIB_ROWS_VOLUME = f"{base.VOLUME_ROOT}/calibration/rows/calibration_rows.jsonl"
B1_MOMENTS_VOLUME = f"{base.VOLUME_ROOT}/calibration/act_full/activation_moments_b1_600.safetensors"

PREGATE_B_TIMEOUT_S = 15 * 60
SMOKE_TIMEOUT_S = 15 * 60
TRAIN_LEG_TIMEOUT_S = 30 * 60
GATE_TIMEOUT_S = 12 * 60
EXPORT_TIMEOUT_S = 20 * 60
JOBS = ("pregate-b", "gpu-smoke", "qad-train", "gate-step", "pin-and-export")


def pregate_b_commands(run_id: str, python: str = "python") -> list[list[str]]:
    return [[
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/pregate_21b2.py",
        "pregate-b-modal",
        "--calib-rows",
        CALIB_ROWS_VOLUME,
        "--probe-rows",
        PROBE_ROWS_VOLUME,
        "--b1-moments",
        B1_MOMENTS_VOLUME,
        "--out",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/pregate_b_modal.json",
    ]]


def gpu_smoke_commands(run_id: str, *, sets: str = "", python: str = "python") -> list[list[str]]:
    extra_sets: list[str] = []
    for item in filter(None, (part.strip() for part in sets.split(";"))):
        extra_sets += ["--set", item]
    return [[
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/train_qad_21b2.py",
        "gpu-smoke",
        "--recipe",
        f"{base.REMOTE_REPO}/{RECIPE}",
        *extra_sets,
        "--out",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/preflight_qad_smoke.json",
    ]]


def gate_step_commands(run_id: str, *, step: int = 125, python: str = "python") -> list[list[str]]:
    if step < 1:
        raise ValueError(f"--step must be >= 1, got {step}")
    ckpt = base.volume_path(f"{RUN_DIR}/checkpoint-{step}")
    return [[
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/train_qad_21b2.py",
        "gate-step",
        "--checkpoint",
        ckpt,
        "--recipe",
        f"{base.REMOTE_REPO}/{RECIPE}",
        "--prompts",
        GATE_PROMPTS_VOLUME,
        "--out",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/gate_step{step}.json",
    ]]


def qad_train_commands(
    run_id: str,
    *,
    stop_at_step: int = 0,
    resume: str = "",
    abort_jump: float = 0.25,
    abort_above: float = 0.0,
    run_gate: bool = False,
    sets: str = "",
    python: str = "python",
) -> list[list[str]]:
    stage = (f"to{stop_at_step}" if stop_at_step else "toend") + (f"_from{Path(resume).name}" if resume else "")
    settings: dict[str, Any] = {}
    if resume:
        settings["resume_from_checkpoint"] = base.volume_path(resume)
    for item in filter(None, (part.strip() for part in sets.split(";"))):
        key, sep, val = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--sets takes key=value pairs separated by ';', got {item!r}")
        settings[key] = base.yaml_value(val)
    cmd = [
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/train_qad_21b2.py",
        "train",
        f"{base.REMOTE_REPO}/{RECIPE}",
        "--smoke-metrics",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/qad_21b2_{stage}.json",
        *(["--stop-at-step", str(int(stop_at_step))] if stop_at_step else []),
        *(["--abort-if-eval-loss-above", repr(float(abort_above))] if abort_above else []),
        *(["--abort-if-eval-loss-jump-above", repr(float(abort_jump))] if abort_jump else []),
        *base._sets(settings),
    ]
    commands = [cmd]
    if run_gate:
        if not stop_at_step:
            raise ValueError("--run-gate requires --stop-at-step (e.g. 125)")
        commands += gate_step_commands(run_id, step=stop_at_step, python=python)
    return commands


def pin_and_export_commands(run_id: str, *, step: int = 250, python: str = "python") -> list[list[str]]:
    if step < 1:
        raise ValueError(f"--step must be >= 1, got {step}")
    src = base.volume_path(f"{RUN_DIR}/checkpoint-{step}")
    pinned = base.volume_path(f"{RUN_DIR}/pinned/checkpoint-{step}")
    export_out = base.volume_path(EXPORT_DIR)
    return [[
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/train_qad_21b2.py",
        "pin-and-export",
        "--checkpoint",
        src,
        "--pinned",
        pinned,
        "--export-dir",
        export_out,
        "--recipe",
        f"{base.REMOTE_REPO}/{RECIPE}",
        "--probe-rows",
        PROBE_ROWS_VOLUME,
        "--stock-dir",
        base.STOCK_SNAPSHOT,
        "--out",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/pin_export_step{step}.json",
    ]]


if modal is not None:
    if modal.is_local():
        base.require_profile()
    _here = Path(__file__).resolve()
    _local = len(_here.parents) > 2 and (_here.parents[2] / "halo").is_dir()
    _repo_root = _here.parents[2] if _local else Path(base.REMOTE_REPO)
    _gpu = os.environ.get("EDGETHINK_MODAL_GPU", base.DEFAULT_GPU)
    trainer_image = modal.Image.from_registry(base.HOPPER_IMAGE).entrypoint([]).env(base.TRAINER_ENV)
    if _repo_root.is_dir():
        trainer_image = trainer_image.add_local_dir(
            str(_repo_root), remote_path=base.REMOTE_REPO, ignore=base.LOCAL_DIR_IGNORE
        )
    volume = modal.Volume.from_name(base.VOLUME_NAME, create_if_missing=False, version=2)
    app = modal.App(APP_NAME)

    @app.function(
        image=trainer_image,
        gpu=_gpu,
        memory=base.GPU_MEMORY_MB,
        volumes={base.VOLUME_ROOT: volume},
        timeout=PREGATE_B_TIMEOUT_S,
    )
    def gpu_pregate_b(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()

    @app.function(
        image=trainer_image,
        gpu=_gpu,
        memory=base.GPU_MEMORY_MB,
        volumes={base.VOLUME_ROOT: volume},
        timeout=SMOKE_TIMEOUT_S,
    )
    def gpu_smoke(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()

    @app.function(
        image=trainer_image,
        gpu=_gpu,
        memory=base.GPU_MEMORY_MB,
        volumes={base.VOLUME_ROOT: volume},
        timeout=TRAIN_LEG_TIMEOUT_S,
    )
    def gpu_train_leg(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()

    @app.function(
        image=trainer_image,
        gpu=_gpu,
        memory=base.GPU_MEMORY_MB,
        volumes={base.VOLUME_ROOT: volume},
        timeout=GATE_TIMEOUT_S,
    )
    def gpu_gate(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()

    @app.function(
        image=trainer_image,
        gpu=_gpu,
        memory=base.GPU_MEMORY_MB,
        volumes={base.VOLUME_ROOT: volume},
        timeout=EXPORT_TIMEOUT_S,
    )
    def gpu_pin_export(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()

    @app.local_entrypoint()
    def main(
        job: str,
        run_id: str = "",
        stop_at_step: int = 0,
        resume: str = "",
        abort_jump: float = 0.25,
        abort_above: float = 0.0,
        run_gate: bool = False,
        sets: str = "",
        step: int = 250,
    ) -> None:
        if job not in JOBS:
            raise SystemExit(f"--job must be one of {list(JOBS)}, got {job!r}")
        profile = base.require_profile()
        run_id = run_id or base.default_run_id()
        started = time.monotonic()
        if job == "pregate-b":
            commands = pregate_b_commands(run_id)
            summary = gpu_pregate_b.remote(commands, run_id, job)
        elif job == "gpu-smoke":
            commands = gpu_smoke_commands(run_id, sets=sets)
            summary = gpu_smoke.remote(commands, run_id, job)
        elif job == "qad-train":
            commands = qad_train_commands(
                run_id,
                stop_at_step=stop_at_step,
                resume=resume,
                abort_jump=abort_jump,
                abort_above=abort_above,
                run_gate=run_gate,
                sets=sets,
            )
            summary = gpu_train_leg.remote(commands, run_id, job)
        elif job == "gate-step":
            commands = gate_step_commands(run_id, step=step)
            summary = gpu_gate.remote(commands, run_id, f"{job}_step{step}")
        else:
            commands = pin_and_export_commands(run_id, step=step)
            summary = gpu_pin_export.remote(commands, run_id, f"{job}_step{step}")

        summary |= {
            "job": job,
            "run_id": run_id,
            "modal_profile": profile,
            "gpu": _gpu,
            "local_wall_clock_seconds": round(time.monotonic() - started, 1),
        }
        out = _repo_root / "logs" / "21b2" / f"modal_21b2_{run_id}_{job}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
        brief = {k: v for k, v in summary.items() if k not in ("steps", "reports")}
        print(json.dumps(brief, indent=2, default=str))
        print(f"saved {out}")
        if not summary.get("passed"):
            raise SystemExit(1)
