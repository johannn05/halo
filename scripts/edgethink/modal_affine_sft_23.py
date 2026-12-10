"""Dedicated Modal runner for the Prompt 23 fixed-affine SFT arms (shared helpers from ``modal_train_eval.py``).

    python -m modal run scripts/edgethink/modal_affine_sft_23.py --job smoke --arm cpdi
    python -m modal run scripts/edgethink/modal_affine_sft_23.py --job train-arm --arm orig
    python -m modal run scripts/edgethink/modal_affine_sft_23.py --job train-arm --arm cpdi --shared-volume
    python -m modal run scripts/edgethink/modal_affine_sft_23.py --job pack --packed-dir checkpoints/NEW_DIR

Its own app (``edgethink-23-cpdi``) keeps the workstream's billing apart, and every function has a server-side
timeout. ``centered`` and ``cpdi`` refuse to start where the continuous decoder is mounted: set
``EDGETHINK_PUBLIC_VOLUME`` to a Volume staged by ``--job stage-public`` and they run on that Volume alone, or pass
``--shared-volume`` to run them beside the master with the check off, which the arm's record then shows.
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

APP_NAME = "edgethink-23-cpdi"
ARMS = ("orig", "centered", "cpdi")
PUBLIC_ONLY_ARMS = ("centered", "cpdi")
RECIPES = {arm: f"configs/edgethink/recipes/affine_sft_23_{arm}.yaml" for arm in ARMS}
RUN_DIRS = {arm: f"runs/affine_sft_23_{arm}" for arm in ARMS}
PUBLIC_VOLUME_ENV = "EDGETHINK_PUBLIC_VOLUME"
PUBLIC_STAGING_ROOT = "/mnt/public"

SNAPPED_EXPORT = "checkpoints/pregate_21b2_arm_b_350_5c_nosmooth"
AFFINE_PARAMS = "calibration/pregate_21b2/affine_params_arm_b_350_own_moments_5c_nosmooth.safetensors"
AFFINE_PARAMS_SHA256 = "fa79702f9adb653d1793e11673309a4f71c03be239f09e71924628f4dfb3efa7"
START_SNAP_SHA256 = "785d7c7eb72aea6afc5a8b56edde71062e504c94dc282f8aaa4ceeb9b881bbf6"
PACKED_DIR = "checkpoints/packed_22f_arm_b_affine_w3_ple_int8"  # the recipes' pack, with its SHA-256 pinned there
OWN_PACK_DIR = "checkpoints/affine_sft_23/packed_arm_b_350_5c_nosmooth"
STOCK_SNAPSHOT = "hf/hub/models--google--gemma-4-E4B-it/snapshots/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
# What a public-only arm reads, relative to the Volume: the stock snapshot, the rows and the pack.
PUBLIC_INPUTS = (STOCK_SNAPSHOT, "datasets/sft_efficiency_20a/shortest_natural_sft", PACKED_DIR)

SMOKE_STEPS = 5
SMOKE_TIMEOUT_S = 6 * 60
PACK_TIMEOUT_S = 12 * 60
STAGE_TIMEOUT_S = 20 * 60
TRAIN_ARM_TIMEOUT_S = 45 * 60
CPU_CORES = 8
CPU_MEMORY_MB = 32768
JOBS = ("pack", "smoke", "train-arm", "stage-public")


def _train_eval(run_id: str, name: str) -> str:
    return f"{base.VOLUME_ROOT}/train_eval/{run_id}/{name}"


def _affine_sets(settings: dict[str, Any]) -> list[str]:
    return [item for key, value in settings.items() for item in ("--affine-set", f"{key}={json.dumps(value)}")]


def pack_commands(
    run_id: str, source: str = SNAPPED_EXPORT, out_dir: str = OWN_PACK_DIR, python: str = "python"
) -> list[list[str]]:
    """Pack the decoder of ``source`` alone into ``out_dir``, both relative to the Volume, for a run that should
    not use the recipes' pack; an existing pack is kept. An arm takes it with ``packed_sha256`` and ``packed_dir``."""
    return [[
        python, f"{base.REMOTE_REPO}/scripts/edgethink/affine_sft.py", "snap-and-pack",
        "--source", base.volume_path(source),
        "--affine-params", base.volume_path(AFFINE_PARAMS),
        "--affine-params-sha256", AFFINE_PARAMS_SHA256,
        "--start-snap-sha256", START_SNAP_SHA256,
        "--out-dir", base.volume_path(out_dir),
        "--out", _train_eval(run_id, "snap_and_pack.json"),
    ]]  # fmt: skip


def _arm_command(
    run_id: str, arm: str, label: str, halo: dict[str, Any], affine: dict[str, Any], extra: list[str], python: str
) -> list[list[str]]:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {list(ARMS)}, got {arm!r}")
    # The launcher leaves the arm's parity record beside the metrics file, as <label>_arm.json.
    return [[
        python, f"{base.REMOTE_REPO}/scripts/edgethink/train_sft.py", f"{base.REMOTE_REPO}/{RECIPES[arm]}",
        "--smoke-metrics", _train_eval(run_id, f"{label}.json"),
        *extra, *base._sets(halo), *_affine_sets(affine),
    ]]  # fmt: skip


def _packed_overrides(arm: str, packed_sha256: str, packed_dir: str) -> dict[str, Any]:
    """The ``--affine-set`` values that point a public-only arm at another pack than its recipe's."""
    if not packed_sha256 and packed_dir == PACKED_DIR:
        return {}
    if arm not in PUBLIC_ONLY_ARMS:
        raise ValueError(f"arm {arm!r} reads no packed checkpoint")
    if not packed_sha256:
        raise ValueError(f"--packed-dir {packed_dir} needs --packed-sha256, the SHA-256 of its model.safetensors")
    return {"packed_checkpoint": base.volume_path(packed_dir), "packed_sha256": packed_sha256}


def smoke_commands(
    run_id: str, arm: str = "cpdi", packed_sha256: str = "", packed_dir: str = PACKED_DIR, python: str = "python"
) -> list[list[str]]:
    """Five steps of one arm on the full schedule with a checkpoint at the last one, nothing kept: the output
    goes to the container's disk, no evaluation runs, and a public-only arm runs beside the master."""
    halo = {
        "output_dir": f"{base.SCRATCH}/affine_sft_23_smoke_{arm}",
        "eval_strategy": "no",
        "eval_on_start": False,
    }
    affine = {"intermediate_checkpoint_step": None, **_packed_overrides(arm, packed_sha256, packed_dir)}
    if arm in PUBLIC_ONLY_ARMS:
        affine["isolated_from"] = []
    return _arm_command(
        run_id, arm, f"smoke_{arm}", halo, affine, ["--stop-at-step", str(SMOKE_STEPS)], python
    )


def train_arm_commands(
    run_id: str,
    arm: str,
    *,
    packed_sha256: str = "",
    packed_dir: str = PACKED_DIR,
    intermediate_step: int = 0,
    stop_at_step: int = 0,
    resume: str = "",
    abort_jump: float = 0.25,
    shared_volume: bool = False,
    python: str = "python",
) -> list[list[str]]:
    """One arm's 350-step run. ``intermediate_step`` replaces the recipe's intermediate checkpoint step, and
    ``shared_volume`` turns a public-only arm's isolation check off so it can run beside the master."""
    halo: dict[str, Any] = {}
    affine: dict[str, Any] = {}
    if resume:
        halo["resume_from_checkpoint"] = base.volume_path(resume)
    if intermediate_step:
        affine["intermediate_checkpoint_step"] = int(intermediate_step)
    affine |= _packed_overrides(arm, packed_sha256, packed_dir)
    if arm in PUBLIC_ONLY_ARMS:
        if shared_volume:
            affine["isolated_from"] = []
    elif shared_volume:
        raise ValueError("--shared-volume is for the public-only arms; 'orig' always runs beside its master")
    extra = [
        *(["--stop-at-step", str(int(stop_at_step))] if stop_at_step else []),
        *(["--abort-if-eval-loss-jump-above", repr(float(abort_jump))] if abort_jump else []),
    ]
    stage = (f"to{stop_at_step}" if stop_at_step else "toend") + (f"_from{Path(resume).name}" if resume else "")
    return _arm_command(run_id, arm, f"affine_sft_{arm}_{stage}", halo, affine, extra, python)


def stage_public_commands(run_id: str, source_root: str = base.VOLUME_ROOT) -> list[list[str]]:
    """Copy what a public-only arm reads from the Volume at ``source_root`` to the public one, and list it."""
    commands = []
    for relative in PUBLIC_INPUTS:
        target = f"{PUBLIC_STAGING_ROOT}/{relative}"
        commands += [
            ["mkdir", "-p", str(Path(target).parent.as_posix())],
            # -L: the snapshot's weights are links into a cache the public Volume does not hold.
            ["cp", "-rL", "--no-clobber", f"{source_root}/{relative}", str(Path(target).parent.as_posix())],
        ]
    packed = f"{PUBLIC_STAGING_ROOT}/{PACKED_DIR}/model.safetensors"
    commands.append(["sha256sum", packed])
    commands.append(["bash", "-c", f'test -z "$(find {PUBLIC_STAGING_ROOT} -xtype l -print -quit)"'])
    commands.append(["du", "-sh", *(f"{PUBLIC_STAGING_ROOT}/{relative}" for relative in PUBLIC_INPUTS)])
    return commands


def volume_for_arm(arm: str, public_volume: Optional[str], shared_volume: bool) -> str:
    """Which Volume an arm trains on: ``main`` or ``public``. A public-only arm with neither a public Volume nor
    ``shared_volume`` is refused here, before a GPU starts only to fail the arm's own isolation check."""
    if arm not in PUBLIC_ONLY_ARMS or shared_volume:
        return "main"
    if not public_volume:
        raise ValueError(
            f"arm {arm!r} may not see the continuous decoder: set {PUBLIC_VOLUME_ENV} to a Volume staged with "
            "--job stage-public, or pass --shared-volume to run it beside the master with the check off"
        )
    return "public"


if modal is not None:
    if modal.is_local():
        base.require_profile()
    _here = Path(__file__).resolve()
    _local = len(_here.parents) > 2 and (_here.parents[2] / "halo").is_dir()
    _repo_root = _here.parents[2] if _local else Path(base.REMOTE_REPO)
    _gpu = os.environ.get("EDGETHINK_MODAL_GPU", base.DEFAULT_GPU)
    _public_name = os.environ.get(PUBLIC_VOLUME_ENV, "")
    trainer_image = modal.Image.from_registry(base.HOPPER_IMAGE).entrypoint([]).env(
        {**base.TRAINER_ENV, PUBLIC_VOLUME_ENV: _public_name}
    )
    if _repo_root.is_dir():
        trainer_image = trainer_image.add_local_dir(
            str(_repo_root), remote_path=base.REMOTE_REPO, ignore=base.LOCAL_DIR_IGNORE
        )
    volume = modal.Volume.from_name(base.VOLUME_NAME, create_if_missing=False, version=2)
    app = modal.App(APP_NAME)

    def _run_and_commit(commands: list[list[str]], run_id: str, label: str, *volumes: Any) -> dict[str, Any]:
        try:
            return base.run_commands(commands, run_id, label)
        finally:
            for mounted in volumes:
                mounted.commit()

    @app.function(
        image=trainer_image, cpu=CPU_CORES, memory=CPU_MEMORY_MB, volumes={base.VOLUME_ROOT: volume},
        timeout=PACK_TIMEOUT_S,
    )
    def cpu_pack(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        return _run_and_commit(commands, run_id, label, volume)

    @app.function(
        image=trainer_image, gpu=_gpu, memory=base.GPU_MEMORY_MB, volumes={base.VOLUME_ROOT: volume},
        timeout=SMOKE_TIMEOUT_S,
    )
    def gpu_smoke(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        return _run_and_commit(commands, run_id, label, volume)

    @app.function(
        image=trainer_image, gpu=_gpu, memory=base.GPU_MEMORY_MB, volumes={base.VOLUME_ROOT: volume},
        timeout=TRAIN_ARM_TIMEOUT_S,
    )
    def gpu_train_arm(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        return _run_and_commit(commands, run_id, label, volume)

    if _public_name:
        public_volume = modal.Volume.from_name(_public_name, create_if_missing=True, version=2)

        @app.function(
            image=trainer_image, cpu=CPU_CORES, memory=CPU_MEMORY_MB,
            volumes={base.VOLUME_ROOT: volume, PUBLIC_STAGING_ROOT: public_volume}, timeout=STAGE_TIMEOUT_S,
        )
        def cpu_stage_public(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
            return _run_and_commit(commands, run_id, label, volume, public_volume)

        # The public Volume takes the main one's place, so a recipe's paths hold and the master is not mounted.
        @app.function(
            image=trainer_image, gpu=_gpu, memory=base.GPU_MEMORY_MB, volumes={base.VOLUME_ROOT: public_volume},
            timeout=TRAIN_ARM_TIMEOUT_S,
        )
        def gpu_train_arm_public(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
            return _run_and_commit(commands, run_id, label, public_volume)

    @app.local_entrypoint()
    def main(
        job: str,
        arm: str = "cpdi",
        run_id: str = "",
        packed_sha256: str = "",
        packed_dir: str = PACKED_DIR,
        source: str = SNAPPED_EXPORT,
        intermediate_step: int = 0,
        stop_at_step: int = 0,
        resume: str = "",
        abort_jump: float = 0.25,
        shared_volume: bool = False,
    ) -> None:
        if job not in JOBS:
            raise SystemExit(f"--job must be one of {list(JOBS)}, got {job!r}")
        profile = base.require_profile()
        run_id = run_id or base.default_run_id()
        started = time.monotonic()
        on_volume = "main"
        if job == "pack":
            out_dir = OWN_PACK_DIR if packed_dir == PACKED_DIR else packed_dir
            summary = cpu_pack.remote(pack_commands(run_id, source, out_dir), run_id, job)
        elif job == "smoke":
            commands = smoke_commands(run_id, arm, packed_sha256, packed_dir)
            summary = gpu_smoke.remote(commands, run_id, f"{job}_{arm}")
        elif job == "stage-public":
            if not _public_name:
                raise SystemExit(f"--job stage-public needs {PUBLIC_VOLUME_ENV}")
            summary = cpu_stage_public.remote(stage_public_commands(run_id), run_id, job)
        else:
            on_volume = volume_for_arm(arm, _public_name, shared_volume)
            commands = train_arm_commands(
                run_id, arm, packed_sha256=packed_sha256, packed_dir=packed_dir,
                intermediate_step=intermediate_step, stop_at_step=stop_at_step, resume=resume,
                abort_jump=abort_jump, shared_volume=shared_volume,
            )  # fmt: skip
            function = gpu_train_arm_public if on_volume == "public" else gpu_train_arm
            summary = function.remote(commands, run_id, f"{job}_{arm}")
        summary |= {
            "job": job,
            "arm": arm,
            "volume": _public_name if on_volume == "public" else base.VOLUME_NAME,
            "modal_profile": profile,
            "gpu": _gpu,
            "local_wall_clock_seconds": round(time.monotonic() - started, 1),
        }
        out = _repo_root / "logs" / "23_cpdi" / f"modal_23_{run_id}_{job}_{arm}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in summary.items() if key not in ("steps", "reports")}, indent=2))
        print(f"saved {out}")
        if not summary.get("passed"):
            raise SystemExit(1)
