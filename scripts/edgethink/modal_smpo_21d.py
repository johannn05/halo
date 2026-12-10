"""Dedicated Modal runner for Prompt #21D bounded SMPO polish from immutable Arm B-350.

    python -m modal run scripts/edgethink/modal_smpo_21d.py --job preflight-smoke
    python -m modal run scripts/edgethink/modal_smpo_21d.py --job smpo-train --stop-at-step 50 --run-gate
    python -m modal run scripts/edgethink/modal_smpo_21d.py --job smpo-train --resume runs/smpo_21d_arm_b_step350/checkpoint-50 --stop-at-step 100 --run-gate
    python -m modal run scripts/edgethink/modal_smpo_21d.py --job smpo-train --resume runs/smpo_21d_arm_b_step350/checkpoint-100
    python -m modal run scripts/edgethink/modal_smpo_21d.py --job pin-and-health --step 150

Uses its own Modal App name (``edgethink-21d-smpo``) for exact per-workstream billing attribution and enforces
explicit server-side timeouts on every function (15m preflight/smoke, 30m per training leg, 12m gate, 20m pin+health).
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

APP_NAME = "edgethink-21d-smpo"
SMPO_RECIPE = "configs/edgethink/recipes/smpo_arm_b_21d.yaml"
SMPO_RUN_DIR = "runs/smpo_21d_arm_b_step350"
B1_EXPLORATORY = "configs/edgethink/exploratory/pilot_b1_w4_attn_down_act.json"
ARM_B_REFERENCE = "runs/sft_21a_b1_shortest_natural/pinned/checkpoint-350"
B1_REFERENCE = "runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600"
GATE_PROMPTS_VOLUME = f"{base.VOLUME_ROOT}/diagnostics_21a/gate175_prompts.jsonl"

PREFLIGHT_TIMEOUT_S = 15 * 60
TRAIN_LEG_TIMEOUT_S = 30 * 60
GATE_TIMEOUT_S = 12 * 60
HEALTH_TIMEOUT_S = 20 * 60
JOBS = ("preflight-smoke", "smpo-train", "gate", "pin-and-health")


def preflight_smoke_commands(run_id: str, *, audit_n: int = 64, python: str = "python") -> list[list[str]]:
    return [[
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/smpo_21d_data.py",
        "preflight-smoke",
        "--audit-n",
        str(int(audit_n)),
        "--out",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/preflight_audit.json",
    ]]


def gate_commands(run_id: str, *, step: int, python: str = "python") -> list[list[str]]:
    if step < 1:
        raise ValueError(f"--step must be >= 1, got {step}")
    ckpt = base.volume_path(f"{SMPO_RUN_DIR}/checkpoint-{step}")
    return [[
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/smpo_21d_data.py",
        "gate",
        "--checkpoint",
        ckpt,
        "--prompts",
        GATE_PROMPTS_VOLUME,
        "--reference",
        base.volume_path(ARM_B_REFERENCE),
        "--exploratory-quantizer",
        f"{base.REMOTE_REPO}/{B1_EXPLORATORY}",
        "--out",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/gate_step{step}.json",
    ]]


def smpo_train_commands(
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
        f"{base.REMOTE_REPO}/scripts/edgethink/smpo_21d_data.py",
        "train",
        f"{base.REMOTE_REPO}/{SMPO_RECIPE}",
        "--smoke-metrics",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/smpo_21d_{stage}.json",
        *(["--stop-at-step", str(int(stop_at_step))] if stop_at_step else []),
        *(["--abort-if-eval-loss-above", repr(float(abort_above))] if abort_above else []),
        *(["--abort-if-eval-loss-jump-above", repr(float(abort_jump))] if abort_jump else []),
        *base._sets(settings),
    ]
    commands = [cmd]
    if run_gate:
        if not stop_at_step:
            raise ValueError("--run-gate requires --stop-at-step (e.g. 50 or 100)")
        commands += gate_commands(run_id, step=stop_at_step, python=python)
    return commands


def pin_and_health_commands(run_id: str, *, step: int = 150, python: str = "python") -> list[list[str]]:
    if step < 1:
        raise ValueError(f"--step must be >= 1, got {step}")
    src = f"{SMPO_RUN_DIR}/checkpoint-{step}"
    pinned = f"{SMPO_RUN_DIR}/pinned/checkpoint-{step}"
    export_out = f"checkpoints/smpo_21d_arm_b_step{step}"
    label = f"smpo_21d_arm_b_step{step}"
    commands = [
        *base.pin_checkpoint_commands(run_id, python, model=src, out=pinned),
        *base.checkpoint_health_commands(
            run_id,
            python,
            model=pinned,
            out=export_out,
            exploratory=B1_EXPLORATORY,
            label=label,
            reference=ARM_B_REFERENCE,
        ),
        # Also measure code flips from B1-600 explicitly per Prompt #21D §3.3.
        [
            python,
            f"{base.REMOTE_REPO}/scripts/edgethink/fixed_clip_health.py",
            "--checkpoint",
            base.volume_path(pinned),
            "--stock",
            base.volume_path(B1_REFERENCE),
            "--moments",
            f"{base.CALIBRATION_DIR}/act_full/activation_moments.safetensors",
            *base._exploratory(B1_EXPLORATORY),
            "--out",
            f"{base.VOLUME_ROOT}/train_eval/{run_id}/{label}_health_from_b1_600.json",
        ],
    ]
    return commands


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
        timeout=PREFLIGHT_TIMEOUT_S,
    )
    def gpu_preflight(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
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
        timeout=HEALTH_TIMEOUT_S,
    )
    def gpu_pin_health(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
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
        step: int = 150,
        audit_n: int = 64,
    ) -> None:
        if job not in JOBS:
            raise SystemExit(f"--job must be one of {list(JOBS)}, got {job!r}")
        profile = base.require_profile()
        run_id = run_id or base.default_run_id()
        started = time.monotonic()
        if job == "preflight-smoke":
            commands = preflight_smoke_commands(run_id, audit_n=audit_n)
            summary = gpu_preflight.remote(commands, run_id, job)
        elif job == "smpo-train":
            commands = smpo_train_commands(
                run_id,
                stop_at_step=stop_at_step,
                resume=resume,
                abort_jump=abort_jump,
                abort_above=abort_above,
                run_gate=run_gate,
                sets=sets,
            )
            summary = gpu_train_leg.remote(commands, run_id, job)
        elif job == "gate":
            commands = gate_commands(run_id, step=step)
            summary = gpu_gate.remote(commands, run_id, f"{job}_step{step}")
        else:
            commands = pin_and_health_commands(run_id, step=step)
            summary = gpu_pin_health.remote(commands, run_id, f"{job}_step{step}")
        summary |= {
            "job": job,
            "run_id": run_id,
            "modal_profile": profile,
            "gpu": _gpu,
            "local_wall_clock_seconds": round(time.monotonic() - started, 1),
        }
        out = _repo_root / "logs" / "21d" / f"modal_21d_{run_id}_{job}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
        brief = {k: v for k, v in summary.items() if k not in ("steps", "reports")}
        print(json.dumps(brief, indent=2, default=str))
        print(f"saved {out}")
        if not summary.get("passed"):
            raise SystemExit(1)
