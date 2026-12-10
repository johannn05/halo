"""Dedicated Modal runner for EdgeThink #21Q (Stage 0 CPU counterfactual, Arms A/B/C/D, KL probes).

    python -m modal run scripts/edgethink/modal_qep_21q.py --job stage0-cpu
    python -m modal run scripts/edgethink/modal_qep_21q.py --job train-arm --arm orig
    python -m modal run scripts/edgethink/modal_qep_21q.py --job probe-arms
    python -m modal run scripts/edgethink/modal_qep_21q.py --job preflight-arm-d --gross-spend-usd <live>
    python -m modal run scripts/edgethink/modal_qep_21q.py --job train-arm --arm centered_highlr --allow-arm-d
        --clean-output-dir --gross-spend-usd <live>
    python -m modal run scripts/edgethink/modal_qep_21q.py --job probe-arm-d --gross-spend-usd <live>

Uses dedicated Modal App name ``edgethink-21q-qep`` for exact per-workstream billing attribution and enforces
strict server-side timeouts. Every Arm D (``centered_highlr``) leg needs the explicit opt-in and the live gross
#21Q spend, and is refused when ``arm_d_budget_gate`` says it could cross the workstream's caps.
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
import qep_21q as qep  # noqa: E402

try:
    import modal
except ImportError:
    modal = None

APP_NAME = "edgethink-21q-qep"
JOBS: tuple[str, ...] = ("stage0-cpu", "train-arm", "probe-arms", "preflight-arm-d", "probe-arm-d")
STAGE0_CPU_CORES = 8
STAGE0_MEMORY_MB = 16384
STAGE0_TIMEOUT_S = 15 * 60
TRAIN_ARM_TIMEOUT_S = 25 * 60
PROBE_TIMEOUT_S = 15 * 60

QEP_GROSS_HARD_CAP_USD = 8.50
QEP_OPERATIONAL_ABORT_USD = 8.40
# Measured on this app: Arms B and C billed $1.3343 / 856.6 s and $1.3945 / 895.3 s of in-container wall clock.
BILLED_USD_PER_SECOND = 0.00156
BILLED_STARTUP_SECONDS = 15
# In launch order. Each leg's server-side timeout bounds its worst case; expected_s is its measured-run estimate.
ARM_D_LEGS: dict[str, dict[str, int]] = {
    "preflight-arm-d": {"timeout_s": 6 * 60, "expected_s": 180},
    "train-arm": {"timeout_s": 19 * 60, "expected_s": 880},
    "probe-arm-d": {"timeout_s": 270, "expected_s": 130},
}


def arm_d_budget_gate(job: str, gross_spend_usd: float) -> dict[str, Any]:
    """Decide whether an Arm D leg may launch at the live gross #21Q spend.

    The leg's full timeout must stay inside the hard cap, and the expected cost of this leg and every leg after
    it must stay inside the operational abort threshold.
    """
    if job not in ARM_D_LEGS:
        raise ValueError(f"job must be one of {list(ARM_D_LEGS)}, got {job!r}")
    if gross_spend_usd < 0.0:
        raise ValueError("pass the live gross #21Q Modal spend from `modal billing report` as --gross-spend-usd")
    order = list(ARM_D_LEGS)
    remaining = order[order.index(job):]

    def cost(seconds: int) -> float:
        return (seconds + BILLED_STARTUP_SECONDS) * BILLED_USD_PER_SECOND

    worst_case = gross_spend_usd + cost(ARM_D_LEGS[job]["timeout_s"])
    expected = gross_spend_usd + sum(cost(ARM_D_LEGS[leg]["expected_s"]) for leg in remaining)
    return {
        "job": job,
        "gross_spend_usd": gross_spend_usd,
        "timeout_s": ARM_D_LEGS[job]["timeout_s"],
        "worst_case_gross_usd": round(worst_case, 4),
        "expected_gross_after_remaining_legs_usd": round(expected, 4),
        "remaining_legs": remaining,
        "hard_cap_usd": QEP_GROSS_HARD_CAP_USD,
        "operational_abort_usd": QEP_OPERATIONAL_ABORT_USD,
        "allowed": worst_case <= QEP_GROSS_HARD_CAP_USD and expected <= QEP_OPERATIONAL_ABORT_USD,
    }


def stage0_cpu_commands(run_id: str, python: str = "python") -> list[list[str]]:
    out_dir = f"{base.VOLUME_ROOT}/train_eval/{run_id}"
    return [[
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/qep_21q.py",
        "stage0-counterfactual",
        "--out-json",
        f"{out_dir}/counterfactual_cpu.json",
        "--out-md",
        f"{out_dir}/counterfactual_cpu.md",
    ]]


def train_arm_commands(
    run_id: str,
    *,
    arm: str,
    clean_output_dir: bool = False,
    sets: str = "",
    python: str = "python",
    allow_arm_d: bool = False,
) -> list[list[str]]:
    qep.require_qep_arm(arm, allow_arm_d=allow_arm_d)
    extra_sets: list[str] = []
    for item in filter(None, (part.strip() for part in sets.split(";"))):
        extra_sets += ["--set", item]
    return [[
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/qep_21q.py",
        "train-arm",
        "--arm",
        arm,
        *(["--allow-arm-d"] if allow_arm_d else []),
        *(["--clean-output-dir"] if clean_output_dir else []),
        *extra_sets,
        "--out",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/qep_arm_{arm}.json",
    ]]


def probe_arms_commands(run_id: str, python: str = "python") -> list[list[str]]:
    return [[
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/qep_21q.py",
        "probe-arms",
        "--out",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/qep_probe_arms.json",
    ]]


def preflight_arm_d_commands(run_id: str, python: str = "python") -> list[list[str]]:
    return [[
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/qep_21q.py",
        "preflight-arm-d",
        "--out",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/qep_arm_d_preflight.json",
    ]]


def probe_arm_d_commands(run_id: str, python: str = "python") -> list[list[str]]:
    return [[
        python,
        f"{base.REMOTE_REPO}/scripts/edgethink/qep_21q.py",
        "probe-arms",
        "--incremental",
        "--out",
        f"{base.VOLUME_ROOT}/train_eval/{run_id}/qep_probe_arm_d.json",
    ]]


def _save_report(summary: dict[str, Any], report_name: str, out_path: Path) -> None:
    report = summary.get("reports", {}).get(report_name)
    if isinstance(report, dict):
        out_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")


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
        cpu=STAGE0_CPU_CORES,
        memory=STAGE0_MEMORY_MB,
        volumes={base.VOLUME_ROOT: volume},
        timeout=STAGE0_TIMEOUT_S,
    )
    def cpu_stage0(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            summary = base.run_commands(commands, run_id, label)
            md_path = Path(base.VOLUME_ROOT) / "train_eval" / run_id / "counterfactual_cpu.md"
            if md_path.is_file():
                summary["counterfactual_md"] = md_path.read_text(encoding="utf-8")
            return summary
        finally:
            volume.commit()

    @app.function(
        image=trainer_image,
        gpu=_gpu,
        memory=base.GPU_MEMORY_MB,
        volumes={base.VOLUME_ROOT: volume},
        timeout=TRAIN_ARM_TIMEOUT_S,
    )
    def gpu_train_arm(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()

    @app.function(
        image=trainer_image,
        gpu=_gpu,
        memory=base.GPU_MEMORY_MB,
        volumes={base.VOLUME_ROOT: volume},
        timeout=PROBE_TIMEOUT_S,
    )
    def gpu_probe_arms(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()

    def _run_and_commit(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            volume.commit()

    def _arm_d_function(job: str) -> Any:
        return app.function(
            image=trainer_image,
            gpu=_gpu,
            memory=base.GPU_MEMORY_MB,
            volumes={base.VOLUME_ROOT: volume},
            timeout=ARM_D_LEGS[job]["timeout_s"],
        )

    @_arm_d_function("preflight-arm-d")
    def gpu_preflight_arm_d(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        return _run_and_commit(commands, run_id, label)

    @_arm_d_function("train-arm")
    def gpu_train_arm_d(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        return _run_and_commit(commands, run_id, label)

    @_arm_d_function("probe-arm-d")
    def gpu_probe_arm_d(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        return _run_and_commit(commands, run_id, label)

    @app.local_entrypoint()
    def main(
        job: str,
        run_id: str = "",
        arm: str = "",
        clean_output_dir: bool = False,
        sets: str = "",
        allow_arm_d: bool = False,
        gross_spend_usd: float = -1.0,
    ) -> None:
        if job not in JOBS:
            raise SystemExit(f"--job must be one of {list(JOBS)}, got {job!r}")
        is_arm_d_leg = job in ("preflight-arm-d", "probe-arm-d") or arm == qep.ARM_D
        budget_gate = arm_d_budget_gate(job, gross_spend_usd) if is_arm_d_leg else None
        if budget_gate is not None:
            print(json.dumps(budget_gate, indent=2))
            if not budget_gate["allowed"]:
                raise SystemExit(f"Arm D leg {job!r} refused by the #21Q budget gate")
        profile = base.require_profile()
        run_id = run_id or base.default_run_id()
        started = time.monotonic()
        out_dir = _repo_root / "logs" / "21q"
        out_dir.mkdir(parents=True, exist_ok=True)

        if job == "stage0-cpu":
            commands = stage0_cpu_commands(run_id)
            summary = cpu_stage0.remote(commands, run_id, job)
            if isinstance(summary.get("reports", {}).get("counterfactual_cpu.json"), dict):
                (out_dir / "counterfactual_cpu.json").write_text(
                    json.dumps(summary["reports"]["counterfactual_cpu.json"], indent=2, default=str) + "\n",
                    encoding="utf-8",
                )
            if isinstance(summary.get("counterfactual_md"), str):
                (out_dir / "counterfactual_cpu.md").write_text(summary["counterfactual_md"], encoding="utf-8")
            label_suffix = job
        elif job == "train-arm":
            qep.require_qep_arm(arm, allow_arm_d=allow_arm_d)
            commands = train_arm_commands(
                run_id, arm=arm, clean_output_dir=clean_output_dir, sets=sets, allow_arm_d=allow_arm_d
            )
            train_function = gpu_train_arm_d if arm == qep.ARM_D else gpu_train_arm
            summary = train_function.remote(commands, run_id, f"{job}_{arm}")
            _save_report(summary, f"qep_arm_{arm}.json", out_dir / f"qep_arm_{arm}.json")
            _save_report(
                summary, f"qep_arm_{arm}_trainer_metrics.json", out_dir / f"qep_arm_{arm}_trainer_metrics.json"
            )
            label_suffix = f"{job}_{arm}"
        elif job == "preflight-arm-d":
            summary = gpu_preflight_arm_d.remote(preflight_arm_d_commands(run_id), run_id, job)
            _save_report(summary, "qep_arm_d_preflight.json", out_dir / "qep_arm_d_preflight.json")
            _save_report(
                summary,
                f"qep_arm_{qep.ARM_D}_trainer_metrics.json",
                out_dir / "qep_arm_d_preflight_trainer_metrics.json",
            )
            label_suffix = job
        elif job == "probe-arm-d":
            summary = gpu_probe_arm_d.remote(probe_arm_d_commands(run_id), run_id, job)
            _save_report(summary, "qep_probe_arm_d.json", out_dir / "qep_probe_arm_d.json")
            label_suffix = job
        else:
            commands = probe_arms_commands(run_id)
            summary = gpu_probe_arms.remote(commands, run_id, job)
            probe_rep = summary.get("reports", {}).get("qep_probe_arms.json")
            if isinstance(probe_rep, dict):
                (out_dir / "qep_probe_arms.json").write_text(
                    json.dumps(probe_rep, indent=2, default=str) + "\n", encoding="utf-8"
                )
            label_suffix = job

        summary |= {
            "job": job,
            "arm": arm or None,
            "run_id": run_id,
            "modal_profile": profile,
            "arm_d_budget_gate": budget_gate,
            "gpu": None if job == "stage0-cpu" else _gpu,
            "local_wall_clock_seconds": round(time.monotonic() - started, 1),
        }
        out = out_dir / f"modal_21q_{run_id}_{label_suffix}.json"
        compact = {k: v for k, v in summary.items() if k not in ("reports", "counterfactual_md")}
        out.write_text(json.dumps(compact, indent=2, default=str) + "\n", encoding="utf-8")
        brief = {k: v for k, v in compact.items() if k != "steps"}
        print(json.dumps(brief, indent=2, default=str))
        print(f"saved {out}")
        if not summary.get("passed"):
            raise SystemExit(1)
