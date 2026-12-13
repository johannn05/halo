"""Training smoke runs, exports and batched generation on Modal, inside Halo's public 1.3.0 images.

    modal run scripts/edgethink/modal_train_eval.py --job parse-recipes          # CPU: Halo's parser on the recipes
    modal run scripts/edgethink/modal_train_eval.py --job export-ptq             # CPU: zero-shot W3 checkpoint
    modal run scripts/edgethink/modal_train_eval.py --job qad-smoke              # one GPU: 2 steps, then a resume
    modal run scripts/edgethink/modal_train_eval.py --job grpo-preflight         # CPU: Halo's offline row path
    modal run scripts/edgethink/modal_train_eval.py --job grpo-smoke             # one GPU: 2 offline GRPO steps
    modal run scripts/edgethink/modal_train_eval.py --job vram-8192              # one GPU: peak memory at 8,192 tokens
    modal run --detach scripts/edgethink/modal_train_eval.py --job qad-train --stop-at-step 250
    modal run --detach scripts/edgethink/modal_train_eval.py --job qad-train \
        --resume runs/qad_w3_g64_v4_from838/checkpoint-500                       # one GPU: the rest of the epoch
    modal run scripts/edgethink/modal_train_eval.py --job export-ckpt \
        --model runs/qad_w3_g64_v4_from838/checkpoint-2051 --out checkpoints/qad_w3_g64_v4_epoch1   # CPU
    modal run scripts/edgethink/modal_train_eval.py --job export-ptq --out checkpoints/pilot_a_step0 \
        --exploratory configs/edgethink/exploratory/pilot_a_w3_g32_act.json      # CPU: step-0 parity of a pilot
    modal run scripts/edgethink/modal_train_eval.py --job precheck-resume \
        --exploratory configs/edgethink/exploratory/pilot_a_w3_g32_act.json --out runs/precheck_3a \
        --sets "learning_rate=6.0e-6;warmup_steps=40"                              # one GPU: 50 steps against 25 + 25
    modal run scripts/edgethink/modal_train_eval.py --job generate \
        --model google/gemma-4-E4B-it --requests generation/train_math/requests.jsonl \
        --out generation/train_math/completions.jsonl                            # one GPU: vLLM, in one container

Three functions share the Volume ``edgethink-runs`` at ``/mnt/halo`` and this checkout at ``/opt/edgethink``
(without ``.git``, ``logs/``, ``artifacts/`` and ``reference/``: the sealed benchmarks never leave this machine):

``cpu_job`` and ``gpu_job``
    Halo's ``hopper-1.3.0`` image, unchanged. They run a list of commands in order and stop at the first that
    fails. The GPU one reserves 64 GiB of host memory.

``generate`` (a Modal Sandbox, not a function)
    Halo's ``vllm-0.32.0-1.3.0`` image. This file runs there under the image's own ``python3``: it starts
    ``vllm serve``, waits for it, checks two prompts, answers a file of requests through ``/v1/completions`` and
    stops the server. The prompts in the file are already rendered text, made on a CPU with the hub chat template,
    so what the engine is asked is exactly what the tests tokenize; each request carries its token count, and the
    server's count is compared with it. A Sandbox because Modal's function runtime does not start in that image:
    its Python holds none of the Modal client's dependencies (the first attempt failed on ``import grpclib``).
    ``--job vllm-probe`` runs the same image without a GPU and prints what is in it.

Paths given to ``--requests``, ``--out`` and ``--model`` are relative to the Volume unless ``--model`` is a Hub id.
Files travel with ``modal volume put edgethink-runs <local> <remote>`` and ``modal volume get``.

The workspace is checked before anything is created: the active Modal profile must be ``johannabraham72``
(``EDGETHINK_MODAL_PROFILE`` names another on purpose).
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional, Sequence

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

try:
    import modal
except ImportError:  # the command builders below are importable, and tested, without modal
    modal = None

APP_NAME = "edgethink-train-eval"
EXPECTED_PROFILE = "johannabraham72"
VOLUME_NAME = "edgethink-runs"
VOLUME_ROOT = "/mnt/halo"
REMOTE_REPO = "/opt/edgethink"
HALO_WORKSPACE = "/workspace"
HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODEL_ID = "google/gemma-4-E4B-it"
MODEL_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
DEFAULT_GPU = "H200"
GPU_MEMORY_MB = 65536
SCRATCH = "/tmp/edgethink_smoke"  # checkpoints of a smoke run: the container's own disk, gone with it
LOCAL_DIR_IGNORE = [
    ".git", "logs", "artifacts", "reference", ".pytest_cache", "**/__pycache__", "**/*.pyc", "CLAUDE.local.md",
]
TRAINER_ENV = {
    "PYTHONPATH": f"{REMOTE_REPO}:{HALO_WORKSPACE}",
    "HALO_IN_CONTAINER": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "HF_HOME": f"{VOLUME_ROOT}/hf",
    "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
    "HALO_DATA_ROOT": VOLUME_ROOT,
}
VLLM_ENV = {"HF_HOME": f"{VOLUME_ROOT}/hf", "VLLM_SERVER_DEV_MODE": "0"}
VLLM_PORT = 8000
SERVED_NAME = "edgethink"
VLLM_MAX_MODEL_LEN = 16384
VLLM_GPU_MEMORY_UTILIZATION = "0.85"
SERVER_START_SECONDS = 1500
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}  # Gemma 4's own defaults (GenerationSettings)
MIN_TOKENS_PER_SECOND = 300.0  # a batched server far below this is not working as intended
JOBS = (
    "parse-recipes", "export-ptq", "export-ckpt", "compare-codes", "qad-smoke", "grpo-preflight", "grpo-smoke",
    "vram-8192", "vram-batch", "qad-train", "generate", "vllm-probe", "precheck-resume", "precheck-smoke",
    "checkpoint-health", "pin-checkpoint", "volume-usage", "verify-storage", "grpo-b1-smoke", "grpo-alignment",
    "grpo-train", "grpo-pilot", "grpo-gate", "qad-recipe", "snap-digest", "sft-check", "sft-smoke", "rep-prep",
)  # fmt: skip
# Halo's trainer image without a GPU
CPU_JOBS = (
    "parse-recipes", "export-ptq", "export-ckpt", "compare-codes", "grpo-preflight", "pin-checkpoint", "volume-usage",
    "verify-storage", "grpo-alignment", "snap-digest", "sft-check", "rep-prep",
)  # fmt: skip
SANDBOX_SCRIPT = "/root/edgethink_generate.py"
# Sandboxes belong to this persistent app, not to the app of the `modal run` that started them: an ephemeral app is
# stopped, with everything in it, when its client stops answering, and a dropped connection on the workstation ended
# the first generation at 2,213 of 2,516 requests. A sandbox here ends when its command ends or its timeout passes.
SANDBOX_APP_NAME = "edgethink-sandboxes"
GENERATE_TIMEOUT_S = 75 * 60
SUMMARY_MARKER = "EDGETHINK_GENERATE_SUMMARY: "
VLLM_PROBE_COMMAND = (
    "set -x; command -v python3 vllm; python3 --version; head -1 \"$(command -v vllm)\"; "
    "python3 -c 'import vllm, sys; print(\"vllm\", vllm.__version__, sys.executable)'; nvidia-smi -L || true"
)

QAD_RECIPE = "configs/edgethink/recipes/qad_w3_g64.yaml"
QAD_G128_RECIPE = "configs/edgethink/recipes/qad_w3_g128.yaml"  # the ablation grid
GRPO_B_RECIPE = "configs/edgethink/recipes/grpo_path_b_offline.yaml"
GRPO_B1_RECIPE = "configs/edgethink/recipes/grpo_path_b_b1_step600.yaml"
GRPO_PILOT_RECIPE = "configs/edgethink/recipes/grpo_path_b_b1_step600_pilot18b.yaml"
# Prompt 19: cached student-trajectory distillation from Pilot A step 974 and its matched continued-QAD control
OPD_RECIPES = {
    "opd": "configs/edgethink/recipes/opd_w3_g32_pilot_a974.yaml",
    "control": "configs/edgethink/recipes/qad_w3_g32_control_pilot_a974.yaml",
}
ZERO_SHOT_CHECKPOINT = "checkpoints/w3_ptq_g64"  # the active grid's; another group size has its own directory
MIX_DIR = f"{VOLUME_ROOT}/datasets/mix_75_25_v4"
V3_EPOCH1_RUN = f"{VOLUME_ROOT}/runs/qad_w3_g128_v3_5.0e-06_b2-0.999"  # g=128; its checkpoint-838 started Run A
QAD_RUN_ROOT = f"{VOLUME_ROOT}/runs/qad_w3_g64_v4"  # the output_dir of a learning-rate arm is this plus "_<rate>"
# What the exploratory pilots read on the Volume: the mix without repeated prompts, the stock model as the Hub
# cache holds it, and the calibration of the stock model (clipping factors, activation moments, probe rows).
PILOT_MIX_DIR = f"{VOLUME_ROOT}/datasets/mix_55_22_13_10_correct"
STOCK_SNAPSHOT = f"{VOLUME_ROOT}/hf/hub/models--google--gemma-4-E4B-it/snapshots/{MODEL_REVISION}"
CALIBRATION_DIR = f"{VOLUME_ROOT}/calibration"
GPU_TIMEOUT_SECONDS = 8 * 3600  # EDGETHINK_MODAL_GPU_TIMEOUT_S lowers it for a bounded night
VRAM_LIMIT_BYTES = 130 * 10**9  # the training GPU is an H200 (141 GB); a run reserving more than this is stopped
BATCH_VRAM_LIMIT_BYTES = 125 * 10**9  # the limit for micro-batches of more than one row


def yaml_value(text: str) -> Any:
    import yaml  # noqa: PLC0415

    return yaml.safe_load(text)


def learning_rate_tag(learning_rate: float) -> str:
    """``6e-05`` as ``6.0e-05``: one spelling for the directory of a learning rate."""
    return f"{float(learning_rate):.1e}"


def qad_run_dir(learning_rate: float, beta2: float = 0.0) -> str:
    """The output directory of an arm: the learning rate, and the Adam beta2 when the arm sets one."""
    suffix = f"_b2-{float(beta2):g}" if beta2 else ""
    return f"{QAD_RUN_ROOT}_{learning_rate_tag(learning_rate)}{suffix}"
# The sampled groups whose flagship rewards differ. Halo drops a group of equal rewards and refuses to start when
# that leaves a split empty, and with four groups the held-out split is a single group.
GRPO_SMOKE_FIXTURE = f"{MIX_DIR}/grpo_fixture_smoke.jsonl"


def default_run_id(now: Optional[datetime.datetime] = None) -> str:
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return now.strftime("%Y%m%dT%H%M%SZ")


def active_profile() -> str:
    result = subprocess.run([sys.executable, "-m", "modal", "profile", "current"], capture_output=True, text=True)
    return result.stdout.strip()


def require_profile(expected: Optional[str] = None, current: Optional[str] = None) -> str:
    """Stop unless the active Modal profile is the workspace this project's compute belongs to."""
    expected = expected or os.environ.get("EDGETHINK_MODAL_PROFILE", EXPECTED_PROFILE)
    current = active_profile() if current is None else current
    if current != expected:
        raise SystemExit(f"the active Modal profile is {current!r}, not {expected!r}: nothing was started")
    return current


def volume_path(relative: str) -> str:
    """A path given on the command line, under the Volume. Absolute paths and ``..`` are refused."""
    if not relative or relative.startswith(("/", "\\")) or ".." in Path(relative).parts or ":" in relative:
        raise ValueError(f"{relative!r} must be a path relative to the Volume")
    return f"{VOLUME_ROOT}/{Path(relative).as_posix()}"


def _sets(settings: dict[str, Any]) -> list[str]:
    return [item for key, value in settings.items() for item in ("--set", f"{key}={json.dumps(value)}")]


def parse_recipes_commands(run_id: str, python: str = "python") -> list[list[str]]:
    out = f"{VOLUME_ROOT}/train_eval/{run_id}/check_recipes.json"
    return [[python, f"{REMOTE_REPO}/scripts/edgethink/check_recipes.py", "--out", out]]


def _exploratory(config: str) -> list[str]:
    """The launcher flag for an exploratory quantizer file given relative to the checkout; nothing without one."""
    if not config:
        return []
    if config.startswith(("/", "\\")) or ".." in Path(config).parts or not config.endswith(".json"):
        raise ValueError(f"{config!r} must be a .json path relative to the checkout")
    return ["--exploratory-quantizer", f"{REMOTE_REPO}/{Path(config).as_posix()}"]


def export_ptq_commands(
    run_id: str, python: str = "python", out: str = ZERO_SHOT_CHECKPOINT, group_size: int = 0, exploratory: str = ""
) -> list[list[str]]:
    """The zero-shot checkpoint on the active grid, or on another group size in its own directory. With
    ``exploratory`` it is the stock model under that quantizer, which passes only on the reference snap."""
    grid = ["--group-size", str(int(group_size))] if group_size else []
    script = f"{REMOTE_REPO}/scripts/edgethink/export_w3_ptq.py"
    return [[python, script, "--out", volume_path(out), *grid, *_exploratory(exploratory)]]


def export_checkpoint_commands(
    run_id: str, python: str = "python", *, model: str, out: str, group_size: int = 0, exploratory: str = ""
) -> list[list[str]]:
    """Snap a training checkpoint's master weights to the W3 grid and write them as a servable checkpoint that
    carries the base model's configuration, tokenizer and chat template."""
    return [
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/export_w3_ptq.py", "--model", volume_path(model),
            "--aux-from", MODEL_ID, "--aux-revision", MODEL_REVISION, "--out", volume_path(out),
            *(["--group-size", str(int(group_size))] if group_size else []), *_exploratory(exploratory),
        ]
    ]


def compare_codes_commands(
    run_id: str, python: str = "python", *, model: str, out: str, group_size: int = 0
) -> list[list[str]]:
    """The share of W3 codes that differ between the zero-shot checkpoint and an exported one (a diagnostic).
    With another ``group_size`` both are read on that grid and the zero-shot one is ``w3_ptq_g<size>``."""
    first = f"checkpoints/w3_ptq_g{int(group_size)}" if group_size else ZERO_SHOT_CHECKPOINT
    return [
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/compare_w3_codes.py",
            "--first", volume_path(first), "--second", volume_path(model),
            "--out", f"{VOLUME_ROOT}/train_eval/{run_id}/{Path(out).name}",
            *(["--group-size", str(int(group_size))] if group_size else []),
        ]
    ]


def qad_train_commands(
    run_id: str,
    python: str = "python",
    *,
    stop_at_step: int = 0,
    resume: str = "",
    lr: float = 0.0,
    eval_steps: int = 0,
    save_steps: int = 0,
    eval_on_start: bool = False,
    beta2: float = 0.0,
    abort_above: float = 0.0,
    abort_at_step: int = 0,
    sets: str = "",
    group_size: int = 0,
    exploratory: str = "",
    record: str = "",
) -> list[list[str]]:
    """The distillation run of the recipe on the mix held on the Volume. ``stop_at_step`` ends it on that step's
    checkpoint with the full run's schedule; ``resume`` is a checkpoint under the Volume to continue from.
    ``lr`` runs an arm at another learning rate in its own output directory (``qad_run_dir``); ``eval_steps``,
    ``save_steps`` and ``eval_on_start`` change how often the run is measured and saved, not what it trains.
    ``exploratory`` is a quantizer file for a diagnostic run (``train_qad.py --exploratory-quantizer``); ``record``
    names the run's record when one job holds several runs."""
    # The directory form of the mix: its test split is explicit (the rows the v3 run held out).
    settings: dict[str, Any] = {"dataset": [f"{MIX_DIR}/dataset"]}
    if lr:
        settings |= {"learning_rate": float(lr), "output_dir": qad_run_dir(lr, beta2)}
    if beta2:
        settings["adam_beta2"] = float(beta2)
    if eval_steps:
        settings["eval_steps"] = int(eval_steps)
    if save_steps:
        settings["save_steps"] = int(save_steps)
    if eval_on_start:
        settings["eval_on_start"] = True
    if resume:
        settings["resume_from_checkpoint"] = volume_path(resume)
    for item in filter(None, (part.strip() for part in sets.split(";"))):
        # "key=value;key=value", each value YAML: what a run changes in the recipe beyond the options above.
        key, separator, value = item.partition("=")
        if not separator or not key:
            raise ValueError(f"--sets takes key=value pairs separated by ';', got {item!r}")
        settings[key] = yaml_value(value)
    stage = f"to{stop_at_step}" if stop_at_step else "toend"
    stage = f"{stage}_from{Path(resume).name.replace('checkpoint-', '')}" if resume else stage
    return [
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/train_qad.py", f"{REMOTE_REPO}/{QAD_RECIPE}",
            "--smoke-metrics", f"{VOLUME_ROOT}/train_eval/{run_id}/{record or 'qad_train_' + stage}.json",
            *(["--stop-at-step", str(int(stop_at_step))] if stop_at_step else []),
            *(["--abort-if-eval-loss-above", repr(float(abort_above))] if abort_above else []),
            *(["--abort-at-step", str(int(abort_at_step))] if abort_at_step else []),
            *(["--exploratory-group-size", str(int(group_size))] if group_size else []),
            *_exploratory(exploratory),
            *_sets(settings),
        ]
    ]


def pilot_sets(output_dir: str, sets: str = "") -> str:
    """The recipe changes every exploratory pilot shares, as ``qad_train_commands`` takes them: the stock model
    as the student, the mix without repeated prompts, its own output directory under the Volume, then ``sets``."""
    shared = {
        "model_name_or_path": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dataset": [f"{PILOT_MIX_DIR}/dataset"],
        "output_dir": volume_path(output_dir),
    }
    return ";".join([*(f"{key}={json.dumps(value)}" for key, value in shared.items()), *filter(None, [sets])])


def checkpoint_health_commands(
    run_id: str, python: str = "python", *, model: str, out: str, exploratory: str, label: str = "",
    reference: str = "",
) -> list[list[str]]:
    """What a pilot's checkpoint is measured by: its drift from the stock model under the pilot's quantizer, its
    snapped export, and on the held-out probe rows the KL from the BF16 teacher to master and snap and from the
    master to its snap. ``model`` is ``stock`` for step 0 (the export then also has to be the reference snap).
    ``reference``, a checkpoint under the Volume, adds the same drift measured from it: from a run's start."""
    scripts, report = f"{REMOTE_REPO}/scripts/edgethink", f"{VOLUME_ROOT}/train_eval/{run_id}"
    label = label or Path(out).name
    stock = model == "stock"
    master = STOCK_SNAPSHOT if stock else volume_path(model)
    health = [
        python, f"{scripts}/fixed_clip_health.py", "--checkpoint", master,
        "--moments", f"{CALIBRATION_DIR}/act_full/activation_moments.safetensors", *_exploratory(exploratory),
    ]
    export = (
        export_ptq_commands(run_id, python, out, exploratory=exploratory) if stock
        else export_checkpoint_commands(run_id, python, model=model, out=out, exploratory=exploratory)
    )
    rows = ["--rows", f"{CALIBRATION_DIR}/rows/probe_rows.jsonl"]
    return [
        [*health, "--stock", STOCK_SNAPSHOT, "--out", f"{report}/{label}_health.json"],
        *([[*health, "--stock", volume_path(reference), "--out", f"{report}/{label}_health_from_start.json"]]
          if reference else []),
        *export,
        [
            python, f"{scripts}/teacher_kl_probe.py", "--teacher", STOCK_SNAPSHOT, *rows,
            "--student", f"master={master}", f"snapped={volume_path(out)}", "--out", f"{report}/{label}_from_teacher",
        ],
        [
            python, f"{scripts}/teacher_kl_probe.py", "--teacher", master, *rows,
            "--student", f"snapped={volume_path(out)}", "--out", f"{report}/{label}_from_master",
        ],
    ]


def precheck_resume_commands(
    run_id: str, python: str = "python", *, out: str, exploratory: str, sets: str = "", boundary: int = 25,
    last: int = 50,
) -> list[list[str]]:
    """An uninterrupted run to ``last`` against the same run stopped at ``boundary`` and resumed by a fresh
    process, both on the pilot's full schedule; then their comparison, and the health of the uninterrupted run's
    two checkpoints. ``out`` is a directory under the Volume for the two runs and the exports."""
    scripts, report = f"{REMOTE_REPO}/scripts/edgethink", f"{VOLUME_ROOT}/train_eval/{run_id}"
    measured = f"save_steps={boundary};eval_steps={boundary};eval_on_start=true"

    def train(name: str, stop: int, resume: str = "") -> list[str]:
        return qad_train_commands(
            run_id, python, stop_at_step=stop, resume=resume, exploratory=exploratory,
            sets=pilot_sets(f"{out}/{name}", ";".join(filter(None, [sets, measured]))),
            record=f"{name}_to{stop}",
        )[0]

    commands = [
        train("uninterrupted", last),
        train("staged", boundary),
        train("staged", last, resume=f"{out}/staged/checkpoint-{boundary}"),
        [
            python, f"{scripts}/resume_parity.py",
            "--uninterrupted-records", f"{report}/uninterrupted_to{last}.json",
            "--staged-records", f"{report}/staged_to{boundary}.json", f"{report}/staged_to{last}.json",
            "--uninterrupted-dir", volume_path(f"{out}/uninterrupted"), "--staged-dir", volume_path(f"{out}/staged"),
            "--steps", str(boundary), str(last), "--out", f"{report}/resume_parity.json", *_exploratory(exploratory),
        ],
    ]
    for step in (boundary, last):
        commands += checkpoint_health_commands(
            run_id, python, model=f"{out}/uninterrupted/checkpoint-{step}", out=f"{out}/snapped_step{step}",
            exploratory=exploratory, label=f"step{step}",
        )
    return commands


def precheck_smoke_commands(
    run_id: str, python: str = "python", *, out: str, exploratory: str, sets: str = "", steps: int = 5
) -> list[list[str]]:
    """A few steps of a pilot on its own schedule with a held-out loss before and after, a checkpoint, and that
    checkpoint's health, export and probes (``checkpoint_health_commands``). ``out`` is a directory under the
    Volume for the run and the export."""
    measured = f"save_steps={steps};eval_steps={steps};eval_on_start=true"
    train = qad_train_commands(
        run_id, python, stop_at_step=steps, exploratory=exploratory, record=f"smoke_to{steps}",
        sets=pilot_sets(f"{out}/run", ";".join(filter(None, [sets, measured]))),
    )
    health = checkpoint_health_commands(
        run_id, python, model=f"{out}/run/checkpoint-{steps}", out=f"{out}/snapped_step{steps}",
        exploratory=exploratory, label=f"step{steps}",
    )
    return [*train, *health]


def pin_checkpoint_commands(run_id: str, python: str = "python", *, model: str, out: str) -> list[list[str]]:
    """Copy a checkpoint directory and its run's quantizer sidecar to ``out``, outside the trainer's rotation, and
    record the SHA-256 of every file of the copy. Refuses a destination that exists."""
    source, pinned = volume_path(model), volume_path(out)
    script = (
        f"set -euo pipefail; test -d {source}; test ! -e {pinned}; mkdir -p {Path(pinned).parent.as_posix()}; "
        f"cp -r {source} {pinned}; cp {Path(source).parent.as_posix()}/edgethink_quantizer.json {pinned}/; "
        f"cd {pinned}; sha256sum $(find . -type f ! -name pinned_sha256.txt | sort) | tee pinned_sha256.txt; "
        f"(cd {source} && sha256sum $(find . -type f | sort)) > /tmp/source_sha256.txt; "
        "grep -v edgethink_quantizer.json pinned_sha256.txt | diff - /tmp/source_sha256.txt && echo PINNED_IDENTICAL"
    )
    return [["bash", "-c", script]]


def volume_usage_commands(run_id: str, python: str = "python") -> list[list[str]]:
    """Bytes under each top-level directory of the Volume and the next level down, every training checkpoint
    directory, and every pinned copy's list of SHA-256. Reads only."""
    script = (
        f"cd {VOLUME_ROOT}; echo '== top'; du -sb -- */ | sort -k2; "
        "echo '== second'; du -b --max-depth=2 -- */ | sort -k2; "
        "echo '== checkpoints'; find . -type d -name 'checkpoint-*' | sort; "
        "echo '== pinned'; for f in $(find . -name pinned_sha256.txt | sort); do echo \"$f $(wc -l < $f)\"; done; "
        "echo '== checksums'; find . -name checksums.json | sort; "
        f"echo '== total'; du -sb {VOLUME_ROOT}"
    )
    return [["bash", "-c", script]]


def verify_storage_commands(run_id: str, python: str = "python", *, files: Sequence[str] = ()) -> list[list[str]]:
    """Every pinned checkpoint against its ``pinned_sha256.txt`` and its quantizer sidecar; the trainer's own copy of
    it, where one is left, file for file against the same list; and the SHA-256 of each of ``files``. Reads only;
    exits non-zero on any missing file or differing digest."""
    check = (
        'd="$1"; r="$(dirname "$(dirname "$d")")/$(basename "$d")"; l="/tmp/$(echo "$r" | tr / _).list"; '
        'test -f "$d/edgethink_quantizer.json" || { echo "MISSING_SIDECAR $d"; exit 1; }; '
        '(cd "$d" && sha256sum --quiet -c pinned_sha256.txt) || { echo "PINNED_FAILED $d"; exit 1; }; '
        'echo "PINNED_VERIFIED $d"; test -d "$r" || exit 0; '
        'grep -v edgethink_quantizer.json "$d/pinned_sha256.txt" > "$l"; '
        '(cd "$r" && sha256sum --quiet -c "$l") || { echo "DUPLICATE_DIFFERS $r"; exit 1; }; '
        'listed=$(wc -l < "$l"); held=$(cd "$r" && find . -type f | wc -l); '
        '[ "$listed" = "$held" ] || { echo "DUPLICATE_HOLDS_OTHER_FILES $r"; exit 1; }; echo "DUPLICATE_IDENTICAL $r"'
    )
    hashed = " ".join(volume_path(file) for file in files)
    script = (
        f"cd {VOLUME_ROOT}; find runs -path '*/pinned/checkpoint-*' -maxdepth 3 -type d | sort "
        f"| xargs -P 8 -I {{}} bash -c '{check}' _ {{}}; pinned=$?; "
        + (f"sha256sum {hashed} | sed 's/^/FILE_SHA256 /'; " if files else "")
        + 'echo "PINNED_EXIT $pinned"; exit $pinned'
    )
    return [["bash", "-c", script]]


def vram_8192_commands(run_id: str, python: str = "python") -> list[list[str]]:
    """Peak memory at the training length, for both trainers, on the longest rows there are.

    Distillation: the eight rows of the mix closest to 8,192 tokens, three planned steps of which two are taken
    (``--stop-at-step 2``, which also exercises the staged stop), an evaluation and a checkpoint after each step.
    Offline GRPO: two steps on the memory-probe groups, whose completions are 8,030 to 8,192 tokens long. Then
    the check of both records against the limit."""
    out, scratch = f"{VOLUME_ROOT}/train_eval/{run_id}", f"{SCRATCH}/{run_id}"
    qad = {
        **qad_smoke_settings(f"{scratch}/qad_vram", f"{MIX_DIR}/vram8192_qad.jsonl"),
        "max_steps": 3,
        "max_length": 8192,
        "eval_strategy": "steps",
        "eval_steps": 1,
        "per_device_eval_batch_size": 1,
    }
    grpo = {
        "model_name_or_path": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "output_dir": f"{scratch}/grpo_vram",
        "overwrite_output_dir": True,
        "max_steps": 2,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "warmup_steps": 0,
        "test_size": 0.25,
        "eval_strategy": "no",
        "generate_eval_examples": False,
        "save_strategy": "steps",
        "save_steps": 1000,
        "logging_steps": 1,
        "report_to": "none",
        "max_prompt_length": 1024,
        "max_completion_length": 8192,
    }
    return [
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/train_qad.py", f"{REMOTE_REPO}/{QAD_RECIPE}",
            "--smoke-metrics", f"{out}/vram_qad.json", "--stop-at-step", "2", *_sets(qad),
        ],
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/train_grpo.py", f"{REMOTE_REPO}/{GRPO_B_RECIPE}",
            "--arm", "flagship", "--path", "b", "--rollouts", f"{MIX_DIR}/vram8192_grpo.jsonl",
            "--smoke-metrics", f"{out}/vram_grpo.json", *_sets(grpo),
        ],
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/smoke_compare.py", "--memory-limit-bytes", str(VRAM_LIMIT_BYTES),
            "--records", f"{out}/vram_qad.json", f"{out}/vram_grpo.json", "--out", f"{out}/vram_check.json",
        ],
    ]


def vram_batch_commands(run_id: str, python: str = "python") -> list[list[str]]:
    """The check before Run A, on the g=128 ablation recipe: the weights of the v3 epoch-1 checkpoint as the
    starting point, 8 rows per micro-batch at the training length, and the held-out loss before the first step.

    The student is loaded from ``checkpoint-838`` as ``model_name_or_path`` (master weights, wrapped afresh, a new
    optimizer and schedule; not a resume). The dataset is the directory form with an explicit test split: its
    training rows are the mix's 16 rows closest to 8,192 tokens, its test rows the 137 rows the v3 run held out.
    So the record holds the peak memory of two 8-row steps, and a held-out loss that must be the v3 run's last one
    (0.196) if the weights load as they were trained. Then the 125 GB limit."""
    out, scratch = f"{VOLUME_ROOT}/train_eval/{run_id}", f"{SCRATCH}/{run_id}"
    settings = {
        **qad_smoke_settings(f"{scratch}/qad_batch8", f"{MIX_DIR}/check_dataset"),
        "model_name_or_path": f"{V3_EPOCH1_RUN}/checkpoint-838",
        "model_revision": None,
        "test_size": None,
        "max_length": 8192,
        "per_device_train_batch_size": 8,
        "eval_strategy": "steps",
        "eval_steps": 1000,
        "eval_on_start": True,
        "per_device_eval_batch_size": 4,
        "save_steps": 1000,
    }
    return [
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/train_qad.py", f"{REMOTE_REPO}/{QAD_G128_RECIPE}",
            "--smoke-metrics", f"{out}/vram_batch8.json", *_sets(settings),
        ],
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/smoke_compare.py",
            "--memory-limit-bytes", str(BATCH_VRAM_LIMIT_BYTES),
            "--records", f"{out}/vram_batch8.json", "--out", f"{out}/vram_check.json",
        ],
    ]


def qad_smoke_settings(output_dir: str, dataset: str) -> dict[str, Any]:
    """What a 2-step distillation smoke run changes in the recipe. Everything else is the recipe's own."""
    return {
        "dataset": [dataset],
        "output_dir": output_dir,
        "overwrite_output_dir": True,
        "max_steps": 2,
        "max_length": 4096,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "warmup_steps": 0,
        "test_size": 0.25,
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": 1,
        "save_total_limit": 4,
        "save_only_model": False,
        "logging_steps": 1,
        "report_to": "none",
    }


def qad_smoke_commands(run_id: str, python: str = "python") -> list[list[str]]:
    """Two steps with a checkpoint after each, then a fresh process resumed from the first checkpoint for the
    second step, then the comparison of the two second steps."""
    out, scratch = f"{VOLUME_ROOT}/train_eval/{run_id}", f"{SCRATCH}/{run_id}"
    launcher = [python, f"{REMOTE_REPO}/scripts/edgethink/train_qad.py", f"{REMOTE_REPO}/{QAD_RECIPE}"]
    dataset = f"{MIX_DIR}/smoke8.jsonl"
    first = qad_smoke_settings(f"{scratch}/qad_run", dataset)
    resumed = {**qad_smoke_settings(f"{scratch}/qad_resumed", dataset),
               "resume_from_checkpoint": f"{scratch}/qad_run/checkpoint-1"}
    return [
        [*launcher, "--smoke-metrics", f"{out}/qad_run.json", *_sets(first)],
        [*launcher, "--smoke-metrics", f"{out}/qad_resumed.json", *_sets(resumed)],
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/smoke_compare.py",
            "--first", f"{out}/qad_run.json", "--resumed", f"{out}/qad_resumed.json",
            "--first-checkpoint", f"{scratch}/qad_run/checkpoint-2",
            "--resumed-checkpoint", f"{scratch}/qad_resumed/checkpoint-2",
            "--out", f"{out}/qad_resume_comparison.json",
        ],
    ]


def grpo_smoke_commands(run_id: str, python: str = "python", *, preflight: bool = False) -> list[list[str]]:
    """Two offline GRPO steps on the fixture; with ``preflight``, the same recipe and settings through the
    launcher's CPU check of the row path instead (no model, no step)."""
    out, scratch = f"{VOLUME_ROOT}/train_eval/{run_id}", f"{SCRATCH}/{run_id}"
    settings = {
        "model_name_or_path": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "output_dir": f"{scratch}/grpo_b",
        "overwrite_output_dir": True,
        "max_steps": 2,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "warmup_steps": 0,
        "test_size": 0.25,
        "eval_strategy": "no",
        "generate_eval_examples": False,
        "save_strategy": "steps",
        "save_steps": 1000,
        "logging_steps": 1,
        "report_to": "none",
        "max_prompt_length": 1024,
        "max_completion_length": 4096,
    }
    return [
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/train_grpo.py", f"{REMOTE_REPO}/{GRPO_B_RECIPE}",
            "--arm", "flagship", "--path", "b", "--rollouts", GRPO_SMOKE_FIXTURE,
            *(["--preflight-data"] if preflight else []),
            "--smoke-metrics", f"{out}/{'grpo_b_preflight' if preflight else 'grpo_b'}.json", *_sets(settings),
        ]
    ]


def grpo_b1_smoke_commands(run_id: str, python: str = "python", *, rollouts: str) -> list[list[str]]:
    """Two offline GRPO steps of each arm on B1's recipe and ``rollouts`` (a file under the Volume), all written to
    the container's disk: the control saves both steps, a second process resumes it from step 1 to step 2, and
    the control's step-2 checkpoint is exported under B1's quantizer."""
    out, scratch = f"{VOLUME_ROOT}/train_eval/{run_id}", f"{SCRATCH}/{run_id}"
    settings = {
        "output_dir": f"{scratch}/run",
        "max_steps": 2,
        "warmup_steps": 0,
        "test_size": 0.1,  # ten of 100 groups: an evaluation split of degenerate groups only would stop the run
        "eval_strategy": "no",
        "generate_eval_examples": False,
        "save_strategy": "no",
        "logging_steps": 1,
        "report_to": "none",
    }

    def train(arm: str, record: str, **changes: Any) -> list[str]:
        return [
            python, f"{REMOTE_REPO}/scripts/edgethink/train_grpo.py", f"{REMOTE_REPO}/{GRPO_B1_RECIPE}",
            "--arm", arm, "--path", "b", "--rollouts", volume_path(rollouts),
            "--smoke-metrics", f"{out}/{record}.json", *_sets({**settings, **changes}),
        ]  # fmt: skip

    saved, resumed = f"{scratch}/run-control", f"{scratch}/resume-control"
    copy = (
        f"set -euo pipefail; mkdir -p {resumed}; cp -r {saved}/checkpoint-1 {resumed}/; "
        f"cp {saved}/edgethink_quantizer.json {resumed}/"
    )
    return [
        train("control", "control", save_strategy="steps", save_steps=1, save_total_limit=2),
        ["bash", "-c", copy],
        train(
            "control", "control_resumed",
            output_dir=f"{scratch}/resume", resume_from_checkpoint=f"{resumed}/checkpoint-1",
        ),  # fmt: skip
        train("flagship", "flagship"),
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/export_w3_ptq.py", "--model", f"{saved}/checkpoint-2",
            "--aux-from", MODEL_ID, "--aux-revision", MODEL_REVISION, "--out", f"{scratch}/export_control_step2",
            *_exploratory("configs/edgethink/exploratory/pilot_b1_w4_attn_down_act.json"),
        ],
    ]


# Round 1 on the locked B1 grid: the settings both arms share beyond the recipe (Prompt 18's ruling).
GRPO_ROUND1_SETTINGS = {
    "output_dir": f"{VOLUME_ROOT}/runs/grpo_b1_r1",
    "warmup_steps": 20,
    "save_strategy": "steps",
    "save_steps": 250,
    "save_total_limit": 2,
    "eval_strategy": "no",
    "generate_eval_examples": False,
    "logging_steps": 1,
    "report_to": "none",
}


def grpo_alignment_commands(
    run_id: str, python: str = "python", *, rollouts: str, completions: Sequence[str]
) -> list[list[str]]:
    """Halo's tokenization of every completion of ``rollouts`` against the engine's tokens in ``completions`` (files
    under the Volume), on B1's recipe; the report goes to ``train_eval/<run_id>/alignment.json``."""
    return [
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/train_grpo.py", f"{REMOTE_REPO}/{GRPO_B1_RECIPE}",
            "--arm", "control", "--path", "b", "--rollouts", volume_path(rollouts),
            "--smoke-metrics", f"{VOLUME_ROOT}/train_eval/{run_id}/alignment.json",
            "--token-alignment", *(volume_path(path) for path in completions),
        ]
    ]  # fmt: skip


def grpo_train_commands(
    run_id: str, python: str = "python", *, arm: str, rollouts: str, stop_at_step: int = 0, resume: str = "",
    sets: str = "", recipe: str = GRPO_B1_RECIPE, base: Optional[Mapping[str, Any]] = None,
) -> list[list[str]]:
    """One leg of offline GRPO on ``recipe``: ``base`` (``GRPO_ROUND1_SETTINGS`` when not given), then ``sets``
    (``key=value`` pairs split by ``;``), from ``resume`` (a checkpoint under the Volume) when given and up to
    ``stop_at_step`` when given."""
    settings = dict(GRPO_ROUND1_SETTINGS if base is None else base)
    for pair in filter(None, sets.split(";")):
        key, _, value = pair.partition("=")
        settings[key] = yaml_value(value)
    if resume:
        settings["resume_from_checkpoint"] = volume_path(resume)
    return [
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/train_grpo.py", f"{REMOTE_REPO}/{recipe}",
            "--arm", arm, "--path", "b", "--rollouts", volume_path(rollouts),
            "--smoke-metrics", f"{VOLUME_ROOT}/train_eval/{run_id}/{arm}.json",
            *(["--stop-at-step", str(int(stop_at_step))] if stop_at_step else []), *_sets(settings),
        ]
    ]  # fmt: skip


def qad_recipe_commands(
    run_id: str, python: str = "python", *, recipe: str, stop_at_step: int = 0, resume: str = "",
    abort_above: float = 0.0,
) -> list[list[str]]:
    """One leg of a distillation recipe that names its own dataset and output directory, unchanged but for
    ``resume`` (a checkpoint under the Volume); ``abort_above`` ends it on a held-out loss above that value."""
    stage = (f"to{stop_at_step}" if stop_at_step else "toend") + (f"_from{Path(resume).name}" if resume else "")
    return [
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/train_qad.py", f"{REMOTE_REPO}/{recipe}",
            "--smoke-metrics", f"{VOLUME_ROOT}/train_eval/{run_id}/{Path(recipe).stem}_{stage}.json",
            *(["--stop-at-step", str(int(stop_at_step))] if stop_at_step else []),
            *(["--abort-if-eval-loss-above", repr(float(abort_above))] if abort_above else []),
            *(_sets({"resume_from_checkpoint": volume_path(resume)}) if resume else []),
        ]
    ]  # fmt: skip


SFT_EFFICIENCY_DATASETS = ("random_correct_sft", "shortest_natural_sft")  # Prompt 20a's two matched mixes


def sft_check_commands(run_id: str, python: str = "python") -> list[list[str]]:
    """Every row of Prompt 20a's SFT mixes through Halo's own SFT preprocessing, on a CPU."""
    datasets = [f"{VOLUME_ROOT}/datasets/sft_efficiency_20a/{name}/dataset" for name in SFT_EFFICIENCY_DATASETS]
    return [[python, f"{REMOTE_REPO}/scripts/edgethink/sft_smpo_smoke.py", "check-datasets", "--datasets", *datasets,
             "--out", f"{VOLUME_ROOT}/train_eval/{run_id}/dataset_check.json"]]  # fmt: skip


def sft_smoke_commands(run_id: str, python: str = "python") -> list[list[str]]:
    """Prompt 20a's SFT and SMPO two-step smoke runs from B1 step 600, each in its own subprocess, scratch in /tmp."""
    return [[python, f"{REMOTE_REPO}/scripts/edgethink/sft_smpo_smoke.py", "run",
             "--data", f"{VOLUME_ROOT}/diagnostics_20a/smoke_data.jsonl",
             "--report", f"{VOLUME_ROOT}/train_eval/{run_id}/smoke_report.json"]]  # fmt: skip


def rep_prep_commands(run_id: str, python: str = "python") -> list[list[str]]:
    """Prompt 20b's read-only checks of B1's pinned checkpoints: non-target tensors and optimizer state."""
    return [[python, f"{REMOTE_REPO}/scripts/edgethink/w3_rep_screen.py", "prep",
             "--out", f"{VOLUME_ROOT}/train_eval/{run_id}/stage0_prep.json"]]  # fmt: skip


def snap_digest_commands(run_id: str, python: str = "python", *, model: str) -> list[list[str]]:
    """The snap digest of an existing export, read from its stored decoder linears on a CPU."""
    script = f"{REMOTE_REPO}/scripts/edgethink/export_w3_ptq.py"
    return [[python, script, "--out", volume_path(model), "--measure-only"]]


def grpo_gate_commands(
    run_id: str, python: str = "python", *, model: str, out: str, exploratory: str, label: str = ""
) -> list[list[str]]:
    """What the pilot's early-stop gate reads from a checkpoint besides its training log: the snapped export (which
    the behavioral probe then serves) and, on the held-out probe rows, the KL from the BF16 teacher to that snap."""
    label = label or Path(out).name
    return [
        *export_checkpoint_commands(run_id, python, model=model, out=out, exploratory=exploratory),
        [
            python, f"{REMOTE_REPO}/scripts/edgethink/teacher_kl_probe.py", "--teacher", STOCK_SNAPSHOT,
            "--rows", f"{CALIBRATION_DIR}/rows/probe_rows.jsonl", "--student", f"snapped={volume_path(out)}",
            "--out", f"{VOLUME_ROOT}/train_eval/{run_id}/{label}_from_teacher",
        ],
    ]


def grpo_preflight_commands(run_id: str, python: str = "python") -> list[list[str]]:
    return grpo_smoke_commands(run_id, python, preflight=True)


def job_commands(job: str, run_id: str, python: str = "python", **options: Any) -> list[list[str]]:
    """The commands of a job. ``options`` are the job's own: ``model`` and ``out`` for ``export-ckpt``,
    ``stop_at_step`` and ``resume`` for ``qad-train``."""
    builders = {
        "parse-recipes": parse_recipes_commands,
        "export-ptq": export_ptq_commands,
        "export-ckpt": export_checkpoint_commands,
        "compare-codes": compare_codes_commands,
        "vram-8192": vram_8192_commands,
        "precheck-resume": precheck_resume_commands,
        "precheck-smoke": precheck_smoke_commands,
        "checkpoint-health": checkpoint_health_commands,
        "pin-checkpoint": pin_checkpoint_commands,
        "volume-usage": volume_usage_commands,
        "verify-storage": verify_storage_commands,
        "vram-batch": vram_batch_commands,
        "qad-train": qad_train_commands,
        "qad-smoke": qad_smoke_commands,
        "grpo-preflight": grpo_preflight_commands,
        "grpo-smoke": grpo_smoke_commands,
        "grpo-b1-smoke": grpo_b1_smoke_commands,
        "grpo-alignment": grpo_alignment_commands,
        "grpo-train": grpo_train_commands,
        "grpo-pilot": grpo_train_commands,
        "grpo-gate": grpo_gate_commands,
        "qad-recipe": qad_recipe_commands,
        "snap-digest": snap_digest_commands,
        "sft-check": sft_check_commands,
        "sft-smoke": sft_smoke_commands,
        "rep-prep": rep_prep_commands,
    }
    if job not in builders:
        raise ValueError(f"{job!r} runs no command list; known: {sorted(builders)}")
    return builders[job](run_id, python, **options)


def remaining_commands(commands: Sequence[Sequence[str]], first: int = 1) -> list[list[str]]:
    """``commands`` from the ``first`` one on, counted from 1: the rest of a job whose earlier commands already
    left their outputs on the Volume. Raises ``SystemExit`` when ``first`` names no command."""
    if not 1 <= first <= len(commands):
        raise SystemExit(f"--first-command must be between 1 and {len(commands)}, got {first}")
    return [list(command) for command in commands[first - 1 :]]


def _tail(lines: Sequence[str], count: int = 120) -> list[str]:
    return list(lines[-count:])


def run_commands(commands: Sequence[Sequence[str]], run_id: str, label: str) -> dict[str, Any]:
    """Run the commands in order inside the container, streaming their output; stop at the first failure."""
    out = Path(VOLUME_ROOT) / "train_eval" / run_id
    for directory in (out, Path(VOLUME_ROOT) / "hf" / "datasets", Path(SCRATCH)):
        directory.mkdir(parents=True, exist_ok=True)
    started, steps = time.monotonic(), []
    with open(out / f"{label}.log", "w", encoding="utf-8") as log:
        for index, command in enumerate(commands):
            print(f"[{label} {index + 1}/{len(commands)}] {' '.join(command)}", flush=True)
            step_started, lines = time.monotonic(), []
            process = subprocess.Popen(
                list(command), cwd=REMOTE_REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                errors="replace",
            )
            for line in process.stdout:  # type: ignore[union-attr]
                lines.append(line.rstrip("\n"))
                log.write(line)
                print(line, end="", flush=True)
            returncode = process.wait()
            steps.append(
                {
                    "command": list(command),
                    "returncode": returncode,
                    "seconds": round(time.monotonic() - step_started, 1),
                    "passed": returncode == 0,
                    "output_tail": _tail(lines),
                }
            )
            print(f"[{'ok' if returncode == 0 else 'FAILED'}] exit {returncode}, {steps[-1]['seconds']} s", flush=True)
            if returncode != 0:
                break
    reports = {}
    for path in sorted(out.glob("*.json")):
        try:
            reports[path.name] = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            reports[path.name] = None
    summary = {
        "run_id": run_id,
        "label": label,
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_clock_seconds": round(time.monotonic() - started, 1),
        "passed": len(steps) == len(commands) and all(step["passed"] for step in steps),
        "commands_run": len(steps),
        "commands_planned": len(commands),
        "steps": steps,
        "reports": reports,
        "volume_path": str(out),
    }
    (out / f"{label}_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# vLLM: one server and its client in one container
# ---------------------------------------------------------------------------


def vllm_serve_command(model: str, revision: Optional[str] = None) -> list[str]:
    """``vllm serve`` for batched generation: BF16, a 16,384-token window, 85% of the GPU, no weight transfer."""
    command = [
        "vllm", "serve", model,
        "--port", str(VLLM_PORT),
        "--served-model-name", SERVED_NAME,
        "--dtype", "bfloat16",
        "--max-model-len", str(VLLM_MAX_MODEL_LEN),
        "--gpu-memory-utilization", VLLM_GPU_MEMORY_UTILIZATION,
        "--enable-prefix-caching",
    ]  # fmt: skip
    return command + (["--revision", revision] if revision else [])


def completion_body(request: dict[str, Any]) -> dict[str, Any]:
    """The ``/v1/completions`` body of one request. The prompt is rendered text that already holds ``<bos>``; a
    request's own ``logit_bias`` (token id to bias) is sent as it is."""
    room = VLLM_MAX_MODEL_LEN - int(request.get("prompt_tokens") or 0) - 8
    return {
        "model": SERVED_NAME,
        "prompt": request["prompt"],
        "max_tokens": max(1, min(int(request["max_tokens"]), room)),
        "seed": int(request.get("seed", 0)),
        "skip_special_tokens": False,
        "add_special_tokens": False,
        "return_token_ids": True,
        **SAMPLING,
        **({"logit_bias": dict(request["logit_bias"])} if request.get("logit_bias") else {}),
    }


def completion_record(request: dict[str, Any], payload: dict[str, Any], seconds: float) -> dict[str, Any]:
    choice, usage = payload["choices"][0], payload.get("usage") or {}
    expected = request.get("prompt_tokens")
    return {
        "id": request["id"],
        "text": choice.get("text", ""),
        "num_tokens": int(usage.get("completion_tokens", 0)),
        "finish_reason": choice.get("finish_reason"),
        "truncated": choice.get("finish_reason") == "length",
        "token_ids": choice.get("token_ids"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "prompt_tokens_match": None if expected is None else usage.get("prompt_tokens") == expected,
        "seconds": round(seconds, 2),
    }


def _post(path: str, body: dict[str, Any], timeout: float = 3600.0) -> dict[str, Any]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{VLLM_PORT}{path}", data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read().decode("utf-8"))


def _healthy() -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=5) as reply:
            return reply.status == 200
    except (urllib.error.URLError, OSError):
        return False


def answer(request: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    try:
        payload = _post("/v1/completions", completion_body(request))
        return completion_record(request, payload, time.monotonic() - started)
    except Exception as error:  # one failed request must not lose the others
        return {"id": request["id"], "error": f"{type(error).__name__}: {error}"[:500]}


def sanity_problems(records: Sequence[dict[str, Any]], requests: Sequence[dict[str, Any]]) -> list[str]:
    """What is wrong with the answers to the sanity prompts; empty when the server may be trusted with the file."""
    problems = []
    for record, request in zip(records, requests):
        where = f"sanity prompt {request['id']}"
        if "error" in record:
            problems.append(f"{where}: {record['error']}")
            continue
        if record["prompt_tokens_match"] is False:
            problems.append(
                f"{where}: the server counts {record['prompt_tokens']} prompt tokens, the local rendering "
                f"{request['prompt_tokens']}: the engine does not read the prompt as the tests tokenize it"
            )
        if not record["text"].strip() or record["num_tokens"] < 1:
            problems.append(f"{where}: empty completion")
        expected = request.get("expect")
        if expected and expected not in record["text"]:
            problems.append(f"{where}: {expected!r} is not in the answer {record['text'][-200:]!r}")
    return problems


def serve_and_generate(job: dict[str, Any]) -> dict[str, Any]:
    """Start the server, check it, answer the requests file, stop the server. Runs inside the vLLM container.

    Raises ``RuntimeError`` when a server answers on the port before this one is started: its weights, not this
    job's, would answer the requests.
    """
    if _healthy():
        raise RuntimeError(
            f"a server already answers on port {VLLM_PORT}: an earlier `vllm serve` is still running, and it would "
            f"answer for {job['model']}. Stop it before this job starts."
        )
    started = time.monotonic()
    out_path = Path(job["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    requests = [json.loads(line) for line in Path(job["requests"]).read_text(encoding="utf-8").splitlines() if line]
    summary: dict[str, Any] = {
        "model": job["model"], "revision": job.get("revision"), "requests": len(requests), "passed": False,
        "out": str(out_path),
    }
    server_log = out_path.with_suffix(".server.log")
    with open(server_log, "w", encoding="utf-8") as log:
        server = subprocess.Popen(
            vllm_serve_command(job["model"], job.get("revision")), stdout=log, stderr=subprocess.STDOUT
        )
        try:
            while not _healthy():
                if server.poll() is not None:
                    summary["error"] = f"vllm serve exited with {server.returncode} before it was ready"
                    return summary
                if time.monotonic() - started > SERVER_START_SECONDS:
                    summary["error"] = f"vllm serve was not ready after {SERVER_START_SECONDS} s"
                    return summary
                time.sleep(5)
            summary["server_ready_seconds"] = round(time.monotonic() - started, 1)
            print(f"server ready after {summary['server_ready_seconds']} s", flush=True)

            sanity = list(job.get("sanity") or [])
            checked = [answer(request) for request in sanity]
            summary["sanity"] = [{k: v for k, v in record.items() if k != "token_ids"} for record in checked]
            problems = sanity_problems(checked, sanity)
            if problems:
                summary["error"] = "; ".join(problems)
                return summary
            print(f"sanity check passed on {len(sanity)} prompts", flush=True)

            generation_started, done, tokens = time.monotonic(), 0, 0
            with ThreadPoolExecutor(max_workers=int(job.get("concurrency", 96))) as pool, open(
                out_path, "w", encoding="utf-8", newline="\n"
            ) as handle:
                for record in pool.map(answer, requests):
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    done += 1
                    tokens += int(record.get("num_tokens") or 0)
                    if done % 100 == 0 or done == len(requests):
                        elapsed = time.monotonic() - generation_started
                        print(f"{done}/{len(requests)} answered, {tokens:,} tokens, {tokens / elapsed:,.0f} tok/s",
                              flush=True)
            elapsed = time.monotonic() - generation_started
            records = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line]
            failed = [record for record in records if "error" in record]
            answered = [record for record in records if "error" not in record]
            summary |= {
                "generation_seconds": round(elapsed, 1),
                "completion_tokens": tokens,
                "tokens_per_second": round(tokens / elapsed, 1) if elapsed > 0 else None,
                "failed_requests": len(failed),
                "first_errors": [record["error"] for record in failed[:3]],
                "truncated": sum(bool(record["truncated"]) for record in answered),
                "prompt_token_mismatches": sum(record["prompt_tokens_match"] is False for record in answered),
                "with_token_ids": sum(record.get("token_ids") is not None for record in answered),
                "mean_completion_tokens": round(tokens / len(answered), 1) if answered else None,
            }
            slow = bool(requests) and summary["tokens_per_second"] is not None and (
                summary["tokens_per_second"] < MIN_TOKENS_PER_SECOND and elapsed > 120
            )
            summary["abnormally_slow"] = slow
            summary["passed"] = not failed and not slow and summary["prompt_token_mismatches"] == 0
            return summary
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
            summary["wall_clock_seconds"] = round(time.monotonic() - started, 1)
            out_path.with_suffix(".summary.json").write_text(
                json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
            )
            tail = server_log.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]
            if not summary["passed"]:
                summary["server_log_tail"] = tail
                print("\n".join(tail), flush=True)


def generate_job(model: str, revision: str, requests: str, out: str, sanity: Sequence[dict[str, Any]],
                 concurrency: int = 96) -> dict[str, Any]:
    """The job description ``vllm_generate`` takes. ``model`` is a Hub id or a checkpoint under the Volume."""
    hub = model.count("/") == 1 and not model.startswith(("checkpoints/", "train_eval/"))
    return {
        "model": model if hub else volume_path(model),
        "revision": (revision or None) if hub else None,
        "requests": volume_path(requests),
        "out": volume_path(out),
        "sanity": list(sanity),
        "concurrency": int(concurrency),
    }


if modal is not None:
    if modal.is_local():
        require_profile()
    # In the container Modal places this file under /root, where there is no checkout above it.
    _here = Path(__file__).resolve()
    _local = len(_here.parents) > 2 and (_here.parents[2] / "halo").is_dir()
    _repo_root = _here.parents[2] if _local else Path(REMOTE_REPO)
    _gpu = os.environ.get("EDGETHINK_MODAL_GPU", DEFAULT_GPU)
    trainer_image = modal.Image.from_registry(HOPPER_IMAGE).entrypoint([]).env(TRAINER_ENV)
    if _repo_root.is_dir():  # absent inside the vLLM container, which mounts no checkout
        trainer_image = trainer_image.add_local_dir(str(_repo_root), remote_path=REMOTE_REPO, ignore=LOCAL_DIR_IGNORE)
    # Used only for Sandboxes, which run the image's own python3: Modal's function runtime does not start in it.
    vllm_image = modal.Image.from_registry(VLLM_IMAGE).entrypoint([]).env(VLLM_ENV)
    if _local:
        vllm_image = vllm_image.add_local_file(str(_here), SANDBOX_SCRIPT)
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    app = modal.App(APP_NAME)

    @app.function(
        image=trainer_image, cpu=8, memory=GPU_MEMORY_MB, volumes={VOLUME_ROOT: volume},
        timeout=int(os.environ.get("EDGETHINK_MODAL_CPU_TIMEOUT_S", 3600)),
    )
    def cpu_job(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return run_commands(commands, run_id, label)
        finally:
            volume.commit()

    @app.function(
        image=trainer_image, gpu=_gpu, memory=GPU_MEMORY_MB, volumes={VOLUME_ROOT: volume},
        timeout=int(os.environ.get("EDGETHINK_MODAL_GPU_TIMEOUT_S", GPU_TIMEOUT_SECONDS)),
    )
    def gpu_job(commands: list[list[str]], run_id: str, label: str) -> dict[str, Any]:
        try:
            return run_commands(commands, run_id, label)
        finally:
            volume.commit()

    def run_in_vllm_sandbox(command: list[str], *, gpu: Optional[str], timeout: int) -> tuple[int, list[str]]:
        """Run a command in the vLLM image as a Sandbox, streaming its output. Returns the exit code and lines.

        The sandbox does not depend on this process: if the connection drops it runs on to its end, writes its
        files to the Volume and stops, and ``timeout`` bounds what it can cost. Only an interrupt from the keyboard
        terminates it.
        """
        sandbox_app = modal.App.lookup(SANDBOX_APP_NAME, create_if_missing=True)
        sandbox = modal.Sandbox.create(
            *command, app=sandbox_app, image=vllm_image, gpu=gpu, memory=GPU_MEMORY_MB if gpu else 8192,
            volumes={VOLUME_ROOT: volume}, timeout=timeout,
        )
        print(f"sandbox {sandbox.object_id} in app {SANDBOX_APP_NAME} (timeout {timeout} s)", flush=True)
        lines: list[str] = []
        try:
            for line in sandbox.stdout:
                lines.append(line.rstrip("\n"))
                if not line.startswith(SUMMARY_MARKER):
                    print(line, end="", flush=True)
            sandbox.wait()
            for line in sandbox.stderr:
                lines.append("stderr: " + line.rstrip("\n"))
            return int(sandbox.returncode or 0), lines
        except KeyboardInterrupt:
            sandbox.terminate()
            raise

    @app.local_entrypoint()
    def main(
        job: str,
        run_id: str = "",
        model: str = MODEL_ID,
        revision: str = MODEL_REVISION,
        requests: str = "",
        out: str = "",
        sanity: str = "",
        concurrency: int = 96,
        cpu: bool = False,
        stop_at_step: int = 0,
        resume: str = "",
        lr: float = 0.0,
        eval_steps: int = 0,
        save_steps: int = 0,
        eval_on_start: bool = False,
        beta2: float = 0.0,
        abort_above: float = 0.0,
        abort_at_step: int = 0,
        sets: str = "",
        group_size: int = 0,
        exploratory: str = "",
        label: str = "",
        first_command: int = 1,
        files: str = "",
        reference: str = "",
    ):
        if job not in JOBS:
            raise SystemExit(f"--job must be one of {list(JOBS)}, got {job!r}")
        profile = require_profile()
        if first_command > 1 and not run_id:
            raise SystemExit("--first-command needs --run-id: the later commands read the earlier ones' records")
        run_id = run_id or default_run_id()
        started = time.monotonic()
        if job == "vllm-probe":
            code, lines = run_in_vllm_sandbox(["bash", "-lc", VLLM_PROBE_COMMAND], gpu=None, timeout=600)
            summary = {"passed": code == 0, "returncode": code, "output": lines[-40:]}
        elif job == "generate":
            if not requests or not out:
                raise SystemExit("--job generate needs --requests and --out (paths under the Volume)")
            checks = json.loads(Path(sanity).read_text(encoding="utf-8")) if sanity else []
            description = generate_job(model, revision, requests, out, checks, concurrency)
            code, lines = run_in_vllm_sandbox(
                ["python3", SANDBOX_SCRIPT, json.dumps(description)], gpu=_gpu, timeout=GENERATE_TIMEOUT_S
            )
            marked = [line[len(SUMMARY_MARKER) :] for line in lines if line.startswith(SUMMARY_MARKER)]
            summary = json.loads(marked[-1]) if marked else {"passed": False, "error": "no summary was printed"}
            printed = [line for line in lines if not line.startswith(SUMMARY_MARKER)]
            summary |= {"returncode": code, "output_tail": printed[-40:]}
        else:
            on_cpu = cpu or job in CPU_JOBS
            runner = cpu_job if on_cpu else gpu_job
            options: dict[str, Any] = {}
            if job in ("export-ckpt", "compare-codes"):
                if not out or model == MODEL_ID:
                    raise SystemExit(f"--job {job} needs --model (a checkpoint under the Volume) and --out")
                options = {"model": model, "out": out, "group_size": group_size}
                if job == "export-ckpt":
                    options["exploratory"] = exploratory
            elif job == "export-ptq" and group_size:
                options = {"out": f"checkpoints/w3_ptq_g{group_size}", "group_size": group_size}
            elif job == "export-ptq" and exploratory:
                if not out:
                    raise SystemExit("--job export-ptq with --exploratory needs --out")
                options = {"out": out, "exploratory": exploratory}
            elif job in ("precheck-resume", "precheck-smoke"):
                if not out or not exploratory:
                    raise SystemExit(f"--job {job} needs --out (a directory) and --exploratory")
                options = {"out": out, "exploratory": exploratory, "sets": sets}
            elif job == "checkpoint-health":
                if not out or not exploratory or model == MODEL_ID:
                    raise SystemExit("--job checkpoint-health needs --model (or stock), --out and --exploratory")
                options = {
                    "model": model, "out": out, "exploratory": exploratory, "label": label, "reference": reference,
                }
            elif job == "pin-checkpoint":
                if not out or model == MODEL_ID:
                    raise SystemExit("--job pin-checkpoint needs --model (a checkpoint under the Volume) and --out")
                options = {"model": model, "out": out}
            elif job == "verify-storage":
                options = {"files": [file for file in files.split(",") if file]}
            elif job == "grpo-alignment":
                if not requests or not files:
                    raise SystemExit("--job grpo-alignment needs --requests (the groups) and --files (completions)")
                options = {"rollouts": requests, "completions": [file for file in files.split(",") if file]}
            elif job in ("grpo-train", "grpo-pilot"):
                if label not in ("control", "flagship") or not requests:
                    raise SystemExit(f"--job {job} needs --label control or flagship and --requests (the groups)")
                options = {
                    "arm": label, "rollouts": requests, "stop_at_step": stop_at_step, "resume": resume, "sets": sets,
                    **({"recipe": GRPO_PILOT_RECIPE, "base": {}} if job == "grpo-pilot" else {}),
                }
            elif job == "qad-recipe":
                if label not in OPD_RECIPES:
                    raise SystemExit(f"--job qad-recipe needs --label, one of {sorted(OPD_RECIPES)}")
                options = {
                    "recipe": OPD_RECIPES[label], "stop_at_step": stop_at_step, "resume": resume,
                    "abort_above": abort_above,
                }
            elif job == "snap-digest":
                if model == MODEL_ID:
                    raise SystemExit("--job snap-digest needs --model (an export under the Volume)")
                options = {"model": model}
            elif job == "grpo-gate":
                if not out or not exploratory or model == MODEL_ID:
                    raise SystemExit(
                        "--job grpo-gate needs --model (a checkpoint under the Volume), --out and --exploratory"
                    )
                options = {"model": model, "out": out, "exploratory": exploratory, "label": label}
            elif job == "grpo-b1-smoke":
                if not requests:
                    raise SystemExit("--job grpo-b1-smoke needs --requests: the rollout groups, under the Volume")
                options = {"rollouts": requests}
            elif job == "qad-train":
                options = {
                    "stop_at_step": stop_at_step, "resume": resume, "lr": lr, "eval_steps": eval_steps,
                    "save_steps": save_steps, "eval_on_start": eval_on_start, "beta2": beta2,
                    "abort_above": abort_above, "abort_at_step": abort_at_step, "sets": sets,
                    "group_size": group_size, "exploratory": exploratory,
                }
                if exploratory:
                    if not out:
                        raise SystemExit("--job qad-train with --exploratory needs --out (the run's directory)")
                    options["sets"] = pilot_sets(out, sets)
            commands = remaining_commands(job_commands(job, run_id, **options), first_command)
            summary = runner.remote(commands, run_id, job)
        on_gpu = job == "generate" or not (cpu or job in (*CPU_JOBS, "vllm-probe"))
        summary |= {
            "job": job,
            "modal_profile": profile,
            "gpu": _gpu if on_gpu else None,
            "first_command": first_command,
            "local_wall_clock_seconds": round(time.monotonic() - started, 1),
        }
        path = _repo_root / "logs" / f"modal_train_eval_{run_id}_{job}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
        brief = {key: value for key, value in summary.items() if key not in ("steps", "reports", "sanity")}
        print(json.dumps(brief, indent=2, default=str))
        print(f"saved {path}")
        if not summary.get("passed"):
            raise SystemExit(1)


def sandbox_main(argv: Sequence[str]) -> int:
    """Entry point inside the vLLM image: ``python3 edgethink_generate.py '<job as JSON>'``."""
    summary = serve_and_generate(json.loads(argv[0]))
    print(SUMMARY_MARKER + json.dumps(summary, default=str), flush=True)
    return 0 if summary.get("passed") else 1


if __name__ == "__main__":
    sys.exit(sandbox_main(sys.argv[1:]))
