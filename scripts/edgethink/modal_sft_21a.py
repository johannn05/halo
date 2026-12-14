"""Dedicated Modal runner for Prompt 21A matched SFT (imports shared helpers from ``modal_train_eval.py``).

    python -m modal run scripts/edgethink/modal_sft_21a.py --job vram-precheck
    python -m modal run scripts/edgethink/modal_sft_21a.py --job sft-train --arm random --stop-at-step 175 --run-gate175
    python -m modal run scripts/edgethink/modal_sft_21a.py --job sft-train --arm random --resume runs/sft_21a_b1_random_correct/checkpoint-175
    python -m modal run scripts/edgethink/modal_sft_21a.py --job pin-and-health --arm both

Uses its own Modal App name (``edgethink-21a-sft``) for exact per-workstream billing attribution and enforces explicit
server-side timeouts on every function (15 min precheck, 30 min per training leg, 20 min pin+export+health).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

SCRIPTS = Path(__file__).resolve().parent
REMOTE_SCRIPTS = "/opt/edgethink/scripts/edgethink"
for entry in (str(SCRIPTS), REMOTE_SCRIPTS):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import modal_train_eval as base  # noqa: E402

try:
    import modal
except ImportError:
    modal = None

APP_NAME = "edgethink-21a-sft"
SFT_RECIPES = {
    "random": "configs/edgethink/recipes/sft_b1_21a_random_correct.yaml",
    "shortest": "configs/edgethink/recipes/sft_b1_21a_shortest_natural.yaml",
}
SFT_RUN_DIRS = {
    "random": "runs/sft_21a_b1_random_correct",
    "shortest": "runs/sft_21a_b1_shortest_natural",
}
SFT_EXPORT_DIRS = {
    "random": "checkpoints/sft_21a_b1_random_correct_step350",
    "shortest": "checkpoints/sft_21a_b1_shortest_natural_step350",
}
B1_EXPLORATORY = "configs/edgethink/exploratory/pilot_b1_w4_attn_down_act.json"
B1_REFERENCE = "runs/pilot_b1_w4_attn_down_act/pinned/checkpoint-600"
GATE175_PROMPTS_VOLUME = f"{base.VOLUME_ROOT}/diagnostics_21a/gate175_prompts.jsonl"

PRECHECK_TIMEOUT_S = 15 * 60
TRAIN_LEG_TIMEOUT_S = 30 * 60
GATE175_TIMEOUT_S = 12 * 60
HEALTH_TIMEOUT_S = 20 * 60
JOBS = ("vram-precheck", "sft-train", "gate175", "pin-and-health")


def vram_precheck_commands(run_id: str, python: str = "python") -> list[list[str]]:
    return [[
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/sft_21a_gate_and_score.py",
        "vram-precheck",
        "--out",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/vram_precheck.json",
    ]]


def gate175_commands(run_id: str, arm: str, step: int = 175, python: str = "python") -> list[list[str]]:
    if arm not in SFT_RUN_DIRS:
        raise ValueError(f"arm must be one of {sorted(SFT_RUN_DIRS)}, got {arm!r}")
    ckpt = base.volume_path(f"{SFT_RUN_DIRS[arm]}/checkpoint-{step}")
    return [[
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/sft_21a_gate_and_score.py",
        "gate175",
        "--checkpoint",
        ckpt,
        "--prompts",
        GATE175_PROMPTS_VOLUME,
        "--exploratory-quantizer",
        f"{base.REMOTE_REPO}/{B1_EXPLORATORY}",
        "--out",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/gate175_{arm}.json",
    ]]


def sft_train_commands(
    run_id: str,
    arm: str,
    *,
    stop_at_step: int = 0,
    resume: str = "",
    abort_jump: float = 0.25,
    abort_above: float = 0.0,
    batch_fallback: bool = False,
    run_gate175: bool = False,
    python: str = "python",
) -> list[list[str]]:
    if arm not in SFT_RECIPES:
        raise ValueError(f"arm must be one of {sorted(SFT_RECIPES)}, got {arm!r}")
    recipe = SFT_RECIPES[arm]
    stage = (f"to{stop_at_step}" if stop_at_step else "toend") + (f"_from{Path(resume).name}" if resume else "")
    settings: dict[str, Any] = {}
    if resume:
        settings["resume_from_checkpoint"] = base.volume_path(resume)
    if batch_fallback:
        settings |= {
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "per_device_eval_batch_size": 1,
        }
    cmd = [
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/train_sft.py",
        f"{base.REMOTE_REPO}/{recipe}",
        "--smoke-metrics",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/sft_{arm}_{stage}.json",
        *(["--stop-at-step", str(int(stop_at_step))] if stop_at_step else []),
        *(["--abort-if-eval-loss-above", repr(float(abort_above))] if abort_above else []),
        *(["--abort-if-eval-loss-jump-above", repr(float(abort_jump))] if abort_jump else []),
        *base._sets(settings),
    ]
    commands = [cmd]
    if run_gate175:
        if not stop_at_step:
            raise ValueError("--run-gate175 requires --stop-at-step (e.g. 175)")
        commands += gate175_commands(run_id, arm, step=stop_at_step, python=python)
    return commands


def pin_and_health_commands(run_id: str, arm: str, step: int = 350, python: str = "python") -> list[list[str]]:
    arms = ("random", "shortest") if arm == "both" else (arm,)
    commands: list[list[str]] = []
    for member in arms:
        if member not in SFT_RUN_DIRS:
            raise ValueError(f"arm must be 'random', 'shortest', or 'both', got {arm!r}")
        src = f"{SFT_RUN_DIRS[member]}/checkpoint-{step}"
        pinned = f"{SFT_RUN_DIRS[member]}/pinned/checkpoint-{step}"
        export_out = SFT_EXPORT_DIRS[member]
        commands += base.pin_checkpoint_commands(run_id, python, model=src, out=pinned)
        commands += base.checkpoint_health_commands(
            run_id,
            python,
            model=pinned,
            out=export_out,
            exploratory=B1_EXPLORATORY,
            label=f"sft_21a_{member}_step{step}",
            reference=B1_REFERENCE,
        )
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
        image=trainer_image, gpu=_gpu, memory=base.GPU_MEMORY_MB, volumes={base.VOLUME_ROOT: volume},
        timeout=PRECHECK_TIMEOUT_S,
    )
    def gpu_precheck(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()

    @app.function(
        image=trainer_image, gpu=_gpu, memory=base.GPU_MEMORY_MB, volumes={base.VOLUME_ROOT: volume},
        timeout=TRAIN_LEG_TIMEOUT_S,
    )
    def gpu_train_leg(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()

    @app.function(
        image=trainer_image, gpu=_gpu, memory=base.GPU_MEMORY_MB, volumes={base.VOLUME_ROOT: volume},
        timeout=GATE175_TIMEOUT_S,
    )
    def gpu_gate175(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()

    @app.function(
        image=trainer_image, gpu=_gpu, memory=base.GPU_MEMORY_MB, volumes={base.VOLUME_ROOT: volume},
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
        arm: str = "random",
        run_id: str = "",
        stop_at_step: int = 0,
        resume: str = "",
        abort_jump: float = 0.25,
        abort_above: float = 0.0,
        batch_fallback: bool = False,
        run_gate175: bool = False,
        step: int = 350,
    ) -> None:
        if job not in JOBS:
            raise SystemExit(f"--job must be one of {list(JOBS)}, got {job!r}")
        profile = base.require_profile()
        run_id = run_id or base.default_run_id()
        started = time.monotonic()
        if job == "vram-precheck":
            commands = vram_precheck_commands(run_id)
            summary = gpu_precheck.remote(commands, run_id, job)
        elif job == "sft-train":
            commands = sft_train_commands(
                run_id,
                arm,
                stop_at_step=stop_at_step,
                resume=resume,
                abort_jump=abort_jump,
                abort_above=abort_above,
                batch_fallback=batch_fallback,
                run_gate175=run_gate175,
            )
            summary = gpu_train_leg.remote(commands, run_id, f"{job}_{arm}")
        elif job == "gate175":
            commands = gate175_commands(run_id, arm, step=175)
            summary = gpu_gate175.remote(commands, run_id, f"{job}_{arm}")
        else:
            commands = pin_and_health_commands(run_id, arm, step=step)
            summary = gpu_pin_health.remote(commands, run_id, f"{job}_{arm}")
        summary |= {
            "job": job,
            "arm": arm,
            "modal_profile": profile,
            "gpu": _gpu,
            "local_wall_clock_seconds": round(time.monotonic() - started, 1),
        }
        out = _repo_root / "logs" / "21a" / f"modal_21a_{run_id}_{job}_{arm}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
        brief = {k: v for k, v in summary.items() if k not in ("steps", "reports")}
        print(json.dumps(brief, indent=2, default=str))
        print(f"saved {out}")
        if not summary.get("passed"):
            raise SystemExit(1)
