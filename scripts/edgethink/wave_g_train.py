"""Wave G: native hybrid QAT-SFT of the post-Wave-D H3-QAT master on a G1 corrective mix or its G0 control.

    python scripts/edgethink/wave_g_train.py plan --recipe configs/edgethink/wave_g_g1.yaml           # dry run
    python scripts/edgethink/wave_g_train.py submit --recipe <arm.yaml> --bucket <user>/<bucket> --launch
    python scripts/edgethink/wave_g_train.py deploy --recipe <arm.yaml> --bucket <user>/<bucket> [--launch]
    python scripts/edgethink/wave_g_train.py build-g1 --components <spec.json> --steps 200 --out <dir>
    python scripts/edgethink/wave_g_train.py match-g0 --g1-dataset <dir>/rows.jsonl --out <dir>

Wave D's job (``h3_qat_23``) run from one arm file: the Wave D recipe keys with Wave G's values beside a ``wave_g``
block that pins the start master, the two step-0 digests, the dataset and the bucket folder. ``load_start`` checks
the affine grid's calibration binding (``1aa88e95``, the decoder the grid was searched on), ``start_hybrid`` the
step-0 fake-quantized digest of the start master (``441ddfb2``, the decoder H3-QAT-4 serves). Every launch is a dry
run until ``--launch``; a bucket guard keeps one Wave G master in the bucket at a time.
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import functools
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import conventional_w4_23 as control  # noqa: E402
import h3_qat_23 as wave_d  # noqa: E402
import h3_qat_screen as screen  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import launcher_common as common  # noqa: E402
import train_sft  # noqa: E402
import wave_g_protocol as protocol  # noqa: E402

RUN_KEY = "wave_g"
WORK = "/tmp/wave_g"
OUTPUT_ROOT = "wave_g_23"
# Folders of earlier lineages: a Wave G arm never writes under them.
PROTECTED_ROOTS = (wave_d.REMOTE_ROOT, control.REMOTE_ROOT)
LEARNING_RATE = 2.0e-6
# The Halo keys an arm may set apart from Wave D's recipe; every other key keeps Wave D's value.
CHANGED_KEYS = ("learning_rate", "max_steps", "warmup_steps", "eval_steps", "save_steps", "model_name_or_path",
                "output_dir")  # fmt: skip
MAX_RENDERED_TOKENS = 9216
EXPOSURE_TOLERANCE = 0.02
IN_RUN_EXPOSURE_TOLERANCE = 0.005
SHARE_TOLERANCE = 0.03
G0_BINS = (10, 20, 40)
G0_POOL_SALT = "wave_g|g0|"
G1_ORDER_SALT = "wave_g|new|"
REPLAY_SALT = "wave_g|replay|"
MATH_STRATUM, GENERAL_STRATUM = "math", "general"
STORED_COLUMNS = ("id", "category", "source", "messages", "tools")
DATASET_DIR = "dataset"
ROWS_FILE, HELDOUT_FILE, MANIFEST_FILE = "rows.jsonl", "heldout.jsonl", "manifest.json"
SHORTEST_NATURAL = control.DATASET
# Wave D's measured exposure and step time (docs/RUN_LOG.md, Wave D; protocol exposure.wave_d_measured).
WAVE_D_SUPERVISED_TOKENS_PER_STEP = 9563.7
# Two checkpoint loads for the W3/W4 code mobility (pause, end) over what Wave D's job did, measured nowhere yet.
MOBILITY_OVERHEAD_SECONDS = 120.0
TIMEOUT_HEADROOM = 0.9
SMOKE_TIMEOUT_MINUTES = 20
PAUSE_ONLY_TIMEOUT_MINUTES = 30
DEPLOY_TARGET = "h3_qat_ple_int4"
DEPLOY_CAP_DOLLARS = 2.00
BUCKET_GUARD_BYTES = int(80e9)  # operational stop for the bucket alone (hard guard 82.5 GB)
# The account's private storage (bucket plus private model repositories) refused uploads near 97 GB.
PRIVATE_STORAGE_GUARD_BYTES = int(95e9)
FALLBACK_REPO_BYTES = 5_914_469_108  # the private H3-QAT-4 fallback repository, outside the bucket
BUCKET_LINE = re.compile(r"\s*(\d+)\s+\S+\s+\S+\s+(\S+)$")
SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclasses.dataclass(frozen=True)
class StartMaster:
    """A decoder master an arm may start from, as the job that trained it recorded it."""

    sha256: str
    bytes: int
    step0_fake_quant_sha256: str
    record: str


START_MASTERS = {
    f"{wave_d.REMOTE_ROOT}/train/{control.DECODER_MASTER}": StartMaster(
        sha256="c109dac12f1c4f587287b9bad03594c80b38696b317ac5ca134e9e79e139bc34",
        bytes=7_780_467_752,
        step0_fake_quant_sha256="441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe",
        record="artifacts/h3_qat_23/train/train_report.json",
    ),
}
# The decoder Wave C searched the affine gate/up grid on: the grid file's calibration binding.
GRID_CALIBRATION_SHA256 = wave_d.STEP0_FAKE_QUANT_SHA256
MATCHED = {
    "g1": {
        "matched_to_g0": [
            "the start master, the affine grid file and the step-0 digest",
            "quantization policy (fixed affine W3 g=32 gate/up, live symmetric W4 g=64 attention/down), frozen "
            "BF16 PLE and every other frozen tensor",
            "AdamWBF16, learning rate 2.0e-6, cosine, warmup, weight decay 0, max_grad_norm 1.0, seed 42",
            "update count (max_steps x effective batch 8, one epoch of the same row count), the replay rows, "
            "supervised tokens within 2%",
            "pause, gate, exact resume, header masking, max_length 9,216, the h200 trainer image",
        ],
        "differs": "the non-replay rows: corrective rows (verified student successes, worked solutions)",
        "ple": "PLE is BF16 and frozen in training; the deployment packs it INT4 (training is decoder-grid aligned, "
               "not PLE aligned)",
    },
    "g0": {
        "matched_to_g1": "everything but the non-replay rows (see g1)",
        "differs": "the non-replay rows: shortest_natural_sft continuation rows by the pre-registered salted-hash "
                   "rule, length-matched per stratum",
        "ple": "PLE is BF16 and frozen in training; the deployment packs it INT4",
    },
}


@dataclasses.dataclass(frozen=True)
class RunSpec:
    """The ``wave_g`` block of an arm file: what the run starts from, trains on and writes to."""

    arm: str
    tag: str
    start_master_remote: str
    start_master_sha256: str
    grid_calibration_sha256: str
    step0_fake_quant_sha256: str
    affine_params_remote: str
    affine_params_sha256: str
    dataset_dir: str
    dataset_sha256: Optional[str]
    output_remote: str
    pause_step: int
    held_out_loss_steps: tuple[int, ...]
    cap_dollars: float
    timeout_minutes: int
    deploy_target: str


@dataclasses.dataclass(frozen=True)
class Arm:
    path: Path
    halo: Mapping[str, Any]
    edge: Mapping[str, Any]
    run: RunSpec


Measure = Callable[[Mapping[str, Any]], tuple[int, int]]


# ---------------------------------------------------------------------------
# The arm file
# ---------------------------------------------------------------------------


def load_arm(path: Path) -> Arm:
    """An arm file: Halo's keys, the ``edgethink`` block and the ``wave_g`` block, which Halo never sees.
    Raises ``ValueError`` on a missing block or a key the block does not know."""
    import yaml  # noqa: PLC0415 - PyYAML is in the image and on the host; importing this module must not need it

    recipe = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(recipe, dict) or not isinstance(recipe.get(RUN_KEY), dict):
        raise ValueError(f"{path} has no {RUN_KEY} block")
    block = dict(recipe.pop(RUN_KEY))
    fields = {field.name for field in dataclasses.fields(RunSpec)}
    if set(block) != fields:
        raise ValueError(f"{path}: {RUN_KEY} keys differ from {sorted(fields)}: {sorted(set(block) ^ fields)}")
    block["held_out_loss_steps"] = tuple(int(step) for step in block["held_out_loss_steps"])
    halo, edge = common.split_recipe(recipe)
    return Arm(Path(path), halo, edge, RunSpec(**block))


def expected_held_out_steps(steps: int, eval_steps: int, pause: int) -> tuple[int, ...]:
    """Where the held-out loss is read: on start, every ``eval_steps`` and at the forced evaluation of the pause."""
    return tuple(sorted({*range(0, steps + 1, eval_steps), pause}))


def expected_training_seconds(steps: int, supervised_tokens: Optional[int] = None) -> float:
    """Wave D's fixed job time, the per-step time scaled by supervised tokens per step, and the mobility loads."""
    ratio = 1.0 if not supervised_tokens else supervised_tokens / steps / WAVE_D_SUPERVISED_TOKENS_PER_STEP
    return protocol.training_seconds(steps, ratio) + MOBILITY_OVERHEAD_SECONDS


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def check_arm(arm: Arm, *, repo: Path = REPO_ROOT) -> list[str]:
    """Why an arm must not run: a recipe that is not Wave D's apart from Wave G's values, a schedule off the
    protocol's rule, a start or grid that is not the pinned one, an output folder outside ``wave_g_23/<tag>``, a
    dataset that is missing, unhashed or not the one built, a job its time limit or cap cannot hold."""
    problems: list[str] = []
    run, halo = arm.run, arm.halo
    base, base_edge = common.load_recipe(repo / wave_d.RECIPE)
    if set(halo) != set(base):
        problems.append(f"Halo keys differ from Wave D's recipe: {sorted(set(halo) ^ set(base))}")
    for key in sorted(set(base) & set(halo) - set(CHANGED_KEYS)):
        if halo[key] != base[key]:
            problems.append(f"{key} is {halo[key]!r}, Wave D's recipe has {base[key]!r}")
    if dict(arm.edge) != base_edge:
        problems.append("the edgethink block is not Wave D's")
    if halo.get("learning_rate") != LEARNING_RATE:
        problems.append(f"learning_rate is {halo.get('learning_rate')!r}, Wave G's is {LEARNING_RATE}")
    steps = int(halo.get("max_steps", 0))
    try:
        rule = protocol.schedule(steps)
    except ValueError as error:
        problems.append(str(error))
        rule = None
    if rule is not None:
        for key in ("warmup_steps", "save_steps", "eval_steps"):
            if halo.get(key) != rule[key]:
                problems.append(f"{key} is {halo.get(key)!r}, the protocol gives {rule[key]} at {steps} steps")
        if run.pause_step != rule["pause_step"]:
            problems.append(f"pause_step is {run.pause_step}, the protocol gives {rule['pause_step']}")
        wanted = expected_held_out_steps(steps, rule["eval_steps"], rule["pause_step"])
        if run.held_out_loss_steps != wanted:
            problems.append(f"held_out_loss_steps are {list(run.held_out_loss_steps)}, the schedule gives {list(wanted)}")
    master = START_MASTERS.get(run.start_master_remote)
    if master is None:
        problems.append(f"{run.start_master_remote} is not a recorded start master: {sorted(START_MASTERS)}")
    else:
        if run.start_master_sha256 != master.sha256:
            problems.append(
                f"start_master_sha256 {run.start_master_sha256} is the wrong master hash: {run.start_master_remote} "
                f"is {master.sha256}"
            )
        if run.step0_fake_quant_sha256 != master.step0_fake_quant_sha256:
            problems.append(
                f"step0_fake_quant_sha256 {run.step0_fake_quant_sha256} is not what the start master fake-quantizes "
                f"to ({master.step0_fake_quant_sha256})"
            )
    if run.grid_calibration_sha256 != GRID_CALIBRATION_SHA256:
        problems.append(f"grid_calibration_sha256 is not the grid file's binding {GRID_CALIBRATION_SHA256}")
    if run.affine_params_remote != wave_d.AFFINE_PARAMS_REMOTE or run.affine_params_sha256 != wave_d.AFFINE_PARAMS_SHA256:
        problems.append(f"the affine grid is not {wave_d.AFFINE_PARAMS_REMOTE} at {wave_d.AFFINE_PARAMS_SHA256}")
    master_folder = run.start_master_remote.rsplit("/", 1)[0]
    if any(run.output_remote == root or run.output_remote.startswith(f"{root}/") for root in PROTECTED_ROOTS):
        problems.append(f"output_remote {run.output_remote} is inside an earlier lineage's folder {PROTECTED_ROOTS}")
    if run.output_remote == master_folder or master_folder.startswith(f"{run.output_remote}/"):
        problems.append(f"output_remote {run.output_remote} would write over the start master's folder")
    if not run.tag.isidentifier() or run.output_remote != f"{OUTPUT_ROOT}/{run.tag}":
        problems.append(f"output_remote must be {OUTPUT_ROOT}/<tag> with a plain tag, got {run.output_remote}")
    if run.arm not in MATCHED:
        problems.append(f"arm {run.arm!r} is not one of {sorted(MATCHED)}")
    if run.deploy_target != DEPLOY_TARGET:
        problems.append(f"deploy_target is {run.deploy_target}, Wave G serves {DEPLOY_TARGET}")
    worst = run.timeout_minutes * jobs_dollars_per_hour("h200") / 60.0
    if worst > run.cap_dollars + 1e-9:
        problems.append(f"a {run.timeout_minutes}-minute h200 job can cost ${worst:.2f}, over the ${run.cap_dollars:.2f} cap")
    problems += dataset_problems(arm, repo=repo)
    return problems


def jobs_dollars_per_hour(flavor: str) -> float:
    return float(bundles.vllm_jobs.DOLLARS_PER_HOUR[flavor])


def dataset_problems(arm: Arm, *, repo: Path = REPO_ROOT) -> list[str]:
    """Why the arm's dataset cannot be trained on as pinned; reads only the built folder's JSONL files."""
    run = arm.run
    if not _is_sha256(run.dataset_sha256):
        return [f"dataset_sha256 is missing ({run.dataset_sha256!r}): lock the data and record its SHA-256"]
    folder = repo / run.dataset_dir
    if not (folder / MANIFEST_FILE).is_file() or not (folder / DATASET_DIR).is_dir():
        return [f"{run.dataset_dir} holds no built dataset ({MANIFEST_FILE} and {DATASET_DIR}/)"]
    problems = []
    manifest = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
    train, heldout = read_jsonl(folder / ROWS_FILE), read_jsonl(folder / HELDOUT_FILE)
    found = dataset_sha256(train, heldout)
    if found != run.dataset_sha256 or manifest.get("dataset_sha256") != run.dataset_sha256:
        problems.append(f"{run.dataset_dir} is {found} (manifest {manifest.get('dataset_sha256')}), the arm pins "
                        f"{run.dataset_sha256}")  # fmt: skip
    steps = int(arm.halo["max_steps"])
    if len(train) != protocol.EFFECTIVE_BATCH * steps:
        problems.append(f"{len(train)} training rows, one epoch of {steps} steps is {protocol.EFFECTIVE_BATCH * steps}")
    seconds = expected_training_seconds(steps, manifest.get("supervised_tokens_train"))
    if seconds > TIMEOUT_HEADROOM * run.timeout_minutes * 60:
        problems.append(
            f"expected {seconds:.0f} s at {manifest.get('supervised_tokens_train')} supervised tokens: over "
            f"{TIMEOUT_HEADROOM:.0%} of the {run.timeout_minutes}-minute limit; raise the limit and the cap"
        )
    return problems


def digest_wiring(run: RunSpec) -> dict[str, Any]:
    """Which check reads which digest: the grid file's calibration binding and the start's step-0 digest differ."""
    return {
        "load_start.reference_sha256 (affine grid calibration binding)": run.grid_calibration_sha256,
        "start_hybrid.reference_sha256 (step-0 fake-quantized decoder of the start master)":
            run.step0_fake_quant_sha256,
        "load_start.master_sha256": run.start_master_sha256,
        "load_start.params_sha256": run.affine_params_sha256,
    }  # fmt: skip


def load_arm_start(
    run: RunSpec, master: Path, params: Path, *, shapes: Optional[Mapping[str, tuple[int, int]]] = None
) -> wave_d.HybridStart:
    """Wave D's ``load_start`` on the arm's master, grid file and grid calibration binding."""
    return wave_d.load_start(
        master, params, master_sha256=run.start_master_sha256, params_sha256=run.affine_params_sha256,
        reference_sha256=run.grid_calibration_sha256, shapes=shapes,
    )  # fmt: skip


def arm_start_model(run: RunSpec) -> Callable[..., dict[str, Any]]:
    """Wave D's ``start_hybrid`` requiring the start master's step-0 digest; a resume passes its own digest."""
    return functools.partial(wave_d.start_hybrid, reference_sha256=run.step0_fake_quant_sha256)


# ---------------------------------------------------------------------------
# Rows, their exposure and the dataset folder
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def salted_order(salt: str, row_id: str) -> str:
    return hashlib.sha256(f"{salt}{row_id}".encode("utf-8")).hexdigest()


def stored_row(row: Mapping[str, Any], category: Optional[str] = None) -> dict[str, Any]:
    """The row in Halo's flat format (``messages`` and ``tools`` as JSON text); a conversation row is converted as
    ``finalize_training_mix.to_halo_row`` does."""
    if isinstance(row.get("messages"), str):
        stored = {key: row.get(key) for key in STORED_COLUMNS}
    else:
        import finalize_training_mix as finalize  # noqa: PLC0415 - loads the tokenizer module

        stored = finalize.to_halo_row(row)
    if category is not None:
        stored["category"] = category
    return stored


def canonical(row: Mapping[str, Any]) -> str:
    return json.dumps({key: row.get(key) for key in STORED_COLUMNS}, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))  # fmt: skip


def row_sha256(row: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical(row).encode("utf-8")).hexdigest()


def dataset_sha256(train: Sequence[Mapping[str, Any]], heldout: Sequence[Mapping[str, Any]]) -> str:
    """SHA-256 of the stored columns of both splits in order: equal for the JSONL files and the Arrow dataset."""
    digest = hashlib.sha256()
    for split, rows in (("train", train), ("test", heldout)):
        digest.update(f"#{split}\n".encode("utf-8"))
        for row in rows:
            digest.update((canonical(row) + "\n").encode("utf-8"))
    return digest.hexdigest()


def halo_measure(tokenizer: Any = None) -> Measure:
    """``(rendered tokens, supervised tokens)`` of a stored row as Halo trains it: the pinned training template, the
    completion spans from each ``<|turn>model\\n`` through ``<turn|>`` with tool replies masked, and the three header
    tokens masked as the HeaderMaskingCollator does. The in-run ``num_unmasked_output_tokens_seen`` cross-checks it."""
    import finalize_training_mix as finalize  # noqa: PLC0415 - loads the tokenizer module
    import token_balanced_mix as mixer  # noqa: PLC0415
    from evaluation.gemma4_tokenizer import load_gemma4_tokenizer  # noqa: PLC0415

    tokenizer = tokenizer or load_gemma4_tokenizer()
    template = finalize.train_template_text()
    tokens = mixer.Gemma4MaskTokens.from_tokenizer(tokenizer, thinking_off_prefix=None)

    def measure(row: Mapping[str, Any]) -> tuple[int, int]:
        ids = finalize.render_as_halo(tokenizer, row, template)
        labels = mixer.build_gemma4_multiturn_assistant_mask(ids, tokens)
        return len(ids), sum(label != mixer.IGNORE_INDEX for label in labels)

    return measure


def load_rows(path: Path, split: str = "train") -> list[dict[str, Any]]:
    """Rows of a ``.jsonl`` file or of one split of a ``datasets`` folder."""
    path = Path(path)
    if path.is_dir():
        import datasets  # noqa: PLC0415

        return [dict(row) for row in datasets.load_from_disk(str(path))[split]]
    return read_jsonl(path)


def is_api_target(row: Mapping[str, Any], component: Mapping[str, Any]) -> bool:
    """A row whose target text an external API generated and nobody rewrote: quarantined pending licence."""
    provenance = row.get("provenance") or {}
    return bool(component.get("api_generated_targets")) or bool(provenance.get("api_generated_target"))


def write_dataset(out: Path, train: Sequence[Mapping[str, Any]], heldout: Sequence[Mapping[str, Any]],
                  report: Mapping[str, Any]) -> dict[str, Any]:  # fmt: skip
    """``rows.jsonl`` (stored columns plus the ``wave_g`` record of each row), ``heldout.jsonl``, the Arrow dataset
    Halo loads (``dataset/``, stored columns only) and ``manifest.json``; returns the manifest."""
    import datasets  # noqa: PLC0415

    stored_train = [{key: row.get(key) for key in STORED_COLUMNS} for row in train]
    stored_heldout = [{key: row.get(key) for key in STORED_COLUMNS} for row in heldout]
    write_jsonl(out / ROWS_FILE, train)
    write_jsonl(out / HELDOUT_FILE, stored_heldout)
    features = datasets.Features({key: datasets.Value("string") for key in STORED_COLUMNS})
    target = out / DATASET_DIR
    if target.exists():
        shutil.rmtree(target)
    datasets.DatasetDict({
        "train": datasets.Dataset.from_list(stored_train, features=features),
        "test": datasets.Dataset.from_list(stored_heldout, features=features),
    }).save_to_disk(str(target))  # fmt: skip
    manifest = {**report, "dataset_sha256": dataset_sha256(stored_train, stored_heldout),
                "rows_train": len(stored_train), "rows_heldout": len(stored_heldout)}  # fmt: skip
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_dataset_dir(folder: Path, expected: Optional[str]) -> dict[str, Any]:
    """The Arrow dataset the job trains on, required to hash to the arm's pin. Raises ``RuntimeError`` otherwise."""
    train, heldout = load_rows(folder, "train"), load_rows(folder, "test")
    found = dataset_sha256(train, heldout)
    if found != expected:
        raise RuntimeError(f"the uploaded dataset is {found}, the arm pins {expected}")
    return {"dataset_sha256": found, "rows_train": len(train), "rows_heldout": len(heldout)}


# ---------------------------------------------------------------------------
# G1: the corrective mix by supervised-token share
# ---------------------------------------------------------------------------


def _prefix_rows(prefix: Sequence[int], target: float) -> int:
    """Rows of a component, in its order, until its supervised tokens reach ``target``; all of them when short."""
    return min(bisect.bisect_left(prefix, target), len(prefix) - 1)


def eligible_rows(
    component: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], measure: Measure, *, allow_api_targets: bool,
    salt: str, taken: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:  # fmt: skip
    """The component's rows a run may train on, in salted-hash order, with their exposure; and what was excluded:
    API targets (quarantine), rows over 9,216 rendered tokens (Halo would drop them silently), repeated ids."""
    excluded = {"quarantined_api_targets": 0, "over_max_length": 0, "duplicate_id": 0, "category_filtered": 0}
    categories = component.get("categories")
    kept = []
    for row in rows:
        if categories and row.get("category") not in categories:
            excluded["category_filtered"] += 1
            continue
        if str(row["id"]) in taken:
            excluded["duplicate_id"] += 1
            continue
        if is_api_target(row, component) and not allow_api_targets:
            excluded["quarantined_api_targets"] += 1
            continue
        stored = stored_row(row, None if component["kind"] == "replay" else component["name"])
        rendered, supervised = measure(stored)
        if rendered > MAX_RENDERED_TOKENS:
            excluded["over_max_length"] += 1
            continue
        taken.add(str(row["id"]))
        meta = {"component": component["name"], "kind": component["kind"], "rendered_tokens": rendered,
                "supervised_tokens": supervised, "stratum": component.get("g0_stratum"),
                "api_generated_target": is_api_target(row, component), "sha256": row_sha256(stored)}  # fmt: skip
        kept.append({**stored, RUN_KEY: meta})
    kept.sort(key=lambda row: salted_order(salt, row["id"]))
    return kept, excluded


def build_g1(
    spec: Mapping[str, Any], steps: int, measure: Measure, *, allow_api_targets: bool = False,
    load: Callable[[Path], list[dict[str, Any]]] = load_rows,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:  # fmt: skip
    """One epoch of ``8 * steps`` rows at the spec's supervised-token shares; the rows and the report.

    Each component is read in salted-hash order and cut where its tokens reach ``share * T``; ``T`` is the largest
    budget whose cuts hold at most the epoch's rows, and the replay component supplies the few rows left. Nothing is
    padded or repeated: a component that runs out is reported short. ``report["problems"]`` says why the mix is not
    trainable as the protocol reads it."""
    components = list(spec["components"])
    shares = {component["name"]: float(component["target_share"]) for component in components}
    if abs(sum(shares.values()) - 1.0) > 1e-6:
        raise ValueError(f"target shares add to {sum(shares.values())}, not 1")
    replay = [component for component in components if component["kind"] == "replay"]
    if len(replay) != 1:
        raise ValueError("the spec needs exactly one replay component")
    for component in components:
        if component["kind"] not in ("new", "replay"):
            raise ValueError(f"{component['name']}: kind is new or replay, not {component['kind']!r}")
        if component["kind"] == "new" and component.get("g0_stratum") not in (MATH_STRATUM, GENERAL_STRATUM):
            raise ValueError(f"{component['name']}: g0_stratum must be {MATH_STRATUM} or {GENERAL_STRATUM}")
    rows_wanted = protocol.EFFECTIVE_BATCH * steps
    taken: set[str] = set()
    ordered, excluded = {}, {}
    for component in components:
        salt = REPLAY_SALT if component["kind"] == "replay" else G1_ORDER_SALT
        ordered[component["name"]], excluded[component["name"]] = eligible_rows(
            component, load(REPO_ROOT / component["path"]), measure, allow_api_targets=allow_api_targets,
            salt=salt, taken=taken,
        )  # fmt: skip
    prefix = {}
    for name, rows in ordered.items():
        sums = [0]
        for row in rows:
            sums.append(sums[-1] + row[RUN_KEY]["supervised_tokens"])
        prefix[name] = sums

    def cuts(budget: float) -> dict[str, int]:
        return {name: _prefix_rows(prefix[name], shares[name] * budget) for name in ordered}

    high = max(prefix[name][-1] / shares[name] for name in ordered if shares[name] > 0) + 1
    low = 0.0
    if sum(cuts(high).values()) <= rows_wanted:
        low = high
    else:
        for _ in range(200):
            middle = (low + high) / 2
            low, high = (middle, high) if sum(cuts(middle).values()) <= rows_wanted else (low, middle)
    taken_rows = cuts(low)
    replay_name = replay[0]["name"]
    fill = rows_wanted - sum(taken_rows.values())
    taken_rows[replay_name] = min(len(ordered[replay_name]), taken_rows[replay_name] + fill)
    selected = [row for name in ordered for row in ordered[name][: taken_rows[name]]]
    new_names = frozenset(component["name"] for component in components if component["kind"] == "new")
    report = mix_report(selected, shares, excluded, ordered, rows_wanted, steps, new_names)
    return selected, report


def mix_report(
    selected: Sequence[Mapping[str, Any]], shares: Mapping[str, float], excluded: Mapping[str, Mapping[str, int]],
    ordered: Mapping[str, Sequence[Any]], rows_wanted: int, steps: int, new_names: frozenset[str],
) -> dict[str, Any]:  # fmt: skip
    """Counts and supervised-token shares per component, the row hashes, and the problems: a share off its target
    by more than 0.03, a row count that is not one epoch, fewer eligible verified new rows than the data gate."""
    total = sum(row[RUN_KEY]["supervised_tokens"] for row in selected)
    components, problems = {}, []
    for name, share in shares.items():
        mine = [row for row in selected if row[RUN_KEY]["component"] == name]
        tokens = sum(row[RUN_KEY]["supervised_tokens"] for row in mine)
        actual = tokens / total if total else 0.0
        short = len(mine) == len(ordered[name]) and len(ordered[name]) > 0 and actual < share - SHARE_TOLERANCE
        components[name] = {
            "rows": len(mine), "supervised_tokens": tokens, "share_of_supervised_tokens": round(actual, 5),
            "target_share": share, "share_of_rows": round(len(mine) / max(1, len(selected)), 5),
            "rendered_tokens": sum(row[RUN_KEY]["rendered_tokens"] for row in mine),
            "eligible_rows": len(ordered[name]), "excluded": dict(excluded[name]), "short": short,
            "api_generated_targets": sum(row[RUN_KEY]["api_generated_target"] for row in mine),
        }  # fmt: skip
        if abs(actual - share) > SHARE_TOLERANCE:
            problems.append(f"{name}: {actual:.3f} of supervised tokens against a target of {share:.3f}"
                            + (" (ran out of eligible rows; nothing is padded)" if short else ""))  # fmt: skip
    new_rows = sum(row[RUN_KEY]["kind"] != "replay" for row in selected)
    eligible_new = sum(len(rows) for name, rows in ordered.items() if name in new_names)
    if len(selected) != rows_wanted:
        problems.append(f"{len(selected)} rows, one epoch of {steps} steps needs {rows_wanted}")
    if eligible_new < protocol.MIN_NEW_ROWS:
        problems.append(f"{eligible_new} eligible verified new rows, under the {protocol.MIN_NEW_ROWS}-row data gate: "
                        "G1 is not run")  # fmt: skip
    return {
        "steps": steps, "rows": len(selected), "rows_wanted": rows_wanted, "new_rows": new_rows,
        "eligible_new_rows": eligible_new,
        "supervised_tokens_train": total, "supervised_tokens_per_step": round(total / steps, 1),
        "components": components, "row_sha256": [row[RUN_KEY]["sha256"] for row in selected],
        "max_rendered_tokens": MAX_RENDERED_TOKENS, "problems": problems,
    }  # fmt: skip


# ---------------------------------------------------------------------------
# G0: the exposure-matched continuation control
# ---------------------------------------------------------------------------


def pool_stratum(row: Mapping[str, Any]) -> str:
    return MATH_STRATUM if row.get("category") == MATH_STRATUM else GENERAL_STRATUM


def match_g0(
    g1_rows: Sequence[Mapping[str, Any]], pool: Sequence[Mapping[str, Any]], measure: Measure, *,
    tolerance: float = EXPOSURE_TOLERANCE, bins: Sequence[int] = G0_BINS,
) -> tuple[Optional[list[dict[str, Any]]], dict[str, Any]]:  # fmt: skip
    """G0 for the G1 rows: the same replay rows, and per new row the first unused pool row in
    ``sha256('wave_g|g0|' + id)`` order from the same stratum and supervised-token quantile bin (10, then 20, then 40
    bins, nearest bin when one runs dry). ``(rows, report)``; rows are ``None`` when no binning brings total
    supervised tokens within ``tolerance`` (record a deviation, do not run)."""
    unrecorded = [str(row.get("id")) for row in g1_rows if not isinstance(row.get(RUN_KEY), Mapping)]
    if unrecorded:
        raise ValueError(
            f"{len(unrecorded)} G1 rows carry no {RUN_KEY!r} record (first {unrecorded[:3]}): match-g0 reads the "
            "rows.jsonl build-g1 wrote, not a raw messages file; run build-g1 on it first"
        )
    replay = [dict(row) for row in g1_rows if row[RUN_KEY]["kind"] == "replay"]
    new = sorted((row for row in g1_rows if row[RUN_KEY]["kind"] != "replay"),
                 key=lambda row: salted_order(G0_POOL_SALT, row["id"]))  # fmt: skip
    used_ids = {str(row["id"]) for row in g1_rows}
    candidates: dict[str, list[dict[str, Any]]] = {}
    oversize = 0
    for row in sorted(pool, key=lambda row: salted_order(G0_POOL_SALT, str(row["id"]))):
        if str(row["id"]) in used_ids:
            continue
        stored = stored_row(row)
        rendered, supervised = measure(stored)
        if rendered > MAX_RENDERED_TOKENS:
            oversize += 1
            continue
        meta = {"component": "g0_continuation", "kind": "new", "stratum": pool_stratum(stored),
                "rendered_tokens": rendered, "supervised_tokens": supervised, "api_generated_target": False,
                "sha256": row_sha256(stored)}  # fmt: skip
        candidates.setdefault(pool_stratum(stored), []).append({**stored, RUN_KEY: meta})
    g1_tokens = sum(row[RUN_KEY]["supervised_tokens"] for row in g1_rows)
    attempts = []
    for count in bins:
        chosen = _match_once(new, candidates, count)
        if chosen is None:
            attempts.append({"bins": count, "matched": False, "reason": "a stratum ran out of pool rows"})
            continue
        rows, fallbacks = chosen
        g0_tokens = sum(row[RUN_KEY]["supervised_tokens"] for row in [*replay, *rows])
        difference = (g0_tokens - g1_tokens) / g1_tokens if g1_tokens else 0.0
        attempts.append({"bins": count, "matched": abs(difference) <= tolerance, "g0_supervised_tokens": g0_tokens,
                         "relative_difference": round(difference, 5), "nearest_bin_fallbacks": fallbacks})  # fmt: skip
        if abs(difference) <= tolerance:
            g0 = [*replay, *rows]
            return g0, g0_report(g1_rows, g0, attempts, oversize, tolerance)
    return None, g0_report(g1_rows, None, attempts, oversize, tolerance)


def _match_once(
    new: Sequence[Mapping[str, Any]], candidates: Mapping[str, Sequence[Mapping[str, Any]]], count: int
) -> Optional[tuple[list[dict[str, Any]], int]]:
    chosen, fallbacks = [], 0
    for stratum in sorted({row[RUN_KEY]["stratum"] for row in new}):
        mine = [row for row in new if row[RUN_KEY]["stratum"] == stratum]
        values = sorted(row[RUN_KEY]["supervised_tokens"] for row in mine)
        edges = [values[(index * len(values)) // count] for index in range(1, count)]
        by_bin: dict[int, list[Mapping[str, Any]]] = {}
        for row in candidates.get(stratum, ()):
            by_bin.setdefault(bisect.bisect_right(edges, row[RUN_KEY]["supervised_tokens"]), []).append(row)
        cursor = {key: 0 for key in by_bin}
        for row in mine:
            home = bisect.bisect_right(edges, row[RUN_KEY]["supervised_tokens"])
            order = sorted((key for key in by_bin if cursor[key] < len(by_bin[key])), key=lambda k: (abs(k - home), k))
            if not order:
                return None
            key = order[0]
            fallbacks += key != home
            picked = by_bin[key][cursor[key]]
            cursor[key] += 1
            chosen.append({**picked, RUN_KEY: {**picked[RUN_KEY], "matched_to": row["id"]}})
    return chosen, fallbacks


def g0_report(
    g1_rows: Sequence[Mapping[str, Any]], g0_rows: Optional[Sequence[Mapping[str, Any]]], attempts: list[dict],
    oversize: int, tolerance: float,
) -> dict[str, Any]:  # fmt: skip
    def exposure(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        by_stratum: dict[str, int] = {}
        for row in rows:
            key = "replay" if row[RUN_KEY]["kind"] == "replay" else str(row[RUN_KEY]["stratum"])
            by_stratum[key] = by_stratum.get(key, 0) + row[RUN_KEY]["supervised_tokens"]
        return {"rows": len(rows), "supervised_tokens": sum(by_stratum.values()), "by_stratum": by_stratum}

    report: dict[str, Any] = {
        "rule": "same replay ids; per new G1 row the first unused shortest_natural_sft train row in "
                "sha256('wave_g|g0|' + id) order from its stratum and supervised-token quantile bin",
        "tolerance": tolerance, "attempts": attempts, "pool_rows_over_max_length": oversize,
        "g1": exposure(g1_rows), "matched": g0_rows is not None,
    }  # fmt: skip
    if g0_rows is None:
        report["deviation"] = "no binning brought supervised tokens within tolerance: record the deviation, do not run"
        return report
    report["g0"] = exposure(g0_rows)
    report["identical_update_count"] = len(g0_rows) == len(g1_rows)
    report["identical_replay_ids"] = sorted(r["id"] for r in g1_rows if r[RUN_KEY]["kind"] == "replay") == sorted(
        r["id"] for r in g0_rows if r[RUN_KEY]["kind"] == "replay"
    )
    report["row_sha256"] = [row[RUN_KEY]["sha256"] for row in g0_rows]
    return report


# ---------------------------------------------------------------------------
# Inside the job: W3 and W4 code mobility
# ---------------------------------------------------------------------------


def code_mobility(
    start: Mapping[str, Any], end: Mapping[str, Any], scales: Mapping[str, Any], zero_points: Mapping[str, Any],
    *, bits: int, group_size: int, device: str = "cpu",
) -> dict[str, dict[str, Any]]:  # fmt: skip
    """How far two sets of decoder masters (keyed ``<path>.weight``) sit apart on the run's grids, W3 and W4 apart:
    fixed-affine gate/up INT3 codes under the published scales and zero points; live W4 codes and BF16 group scales.
    Raises ``ValueError`` when the two do not hold the same layers."""
    import torch  # noqa: PLC0415

    from quantization.affine_ste import affine_quantize_to_codes  # noqa: PLC0415
    from quantization.ste import SCALE_CLAMP_MIN, snap_weight  # noqa: PLC0415

    if sorted(start) != sorted(end):
        raise ValueError(f"{len(start)} masters before, {len(end)} after: not the same layers")
    w3 = {"layers": 0, "codes": 0, "codes_changed": 0, "layers_with_a_changed_code": 0}
    w4 = {"layers": 0, "codes": 0, "codes_changed": 0, "groups": 0, "groups_changed": 0,
          "layers_with_a_changed_group": 0}  # fmt: skip
    with torch.no_grad():
        for key in sorted(start):
            path, before, after = key.removesuffix(".weight"), start[key].to(device), end[key].to(device)
            if path in scales:
                scale, zero = scales[path].to(device), zero_points[path].to(device)
                changed = int((affine_quantize_to_codes(before, scale, zero)
                               != affine_quantize_to_codes(after, scale, zero)).sum())  # fmt: skip
                w3["layers"] += 1
                w3["codes"] += before.numel()
                w3["codes_changed"] += changed
                w3["layers_with_a_changed_code"] += changed > 0
                continue
            first = snap_weight(before, bits, group_size, SCALE_CLAMP_MIN)
            second = snap_weight(after, bits, group_size, SCALE_CLAMP_MIN)
            groups = int((first.scales.to(torch.bfloat16) != second.scales.to(torch.bfloat16)).sum())
            w4["layers"] += 1
            w4["codes"] += before.numel()
            w4["codes_changed"] += int((first.codes != second.codes).sum())
            w4["groups"] += first.scales.numel()
            w4["groups_changed"] += groups
            w4["layers_with_a_changed_group"] += groups > 0
    w3["fraction_changed"] = w3["codes_changed"] / w3["codes"] if w3["codes"] else 0.0
    w4["fraction_codes_changed"] = w4["codes_changed"] / w4["codes"] if w4["codes"] else 0.0
    w4["fraction_groups_changed"] = w4["groups_changed"] / w4["groups"] if w4["groups"] else 0.0
    return {"w3_fixed_affine": w3, "w4_live": w4}


def _grid() -> dict[str, Any]:
    from quantization.fixed_clip import load_exploratory_quantizer  # noqa: PLC0415

    spec = load_exploratory_quantizer(REPO_ROOT / control.QUANTIZER_FILE)
    return {"bits": spec["default_bits"], "group_size": spec["group_size"]}


def checkpoint_mobility(checkpoint: Path, start: wave_d.HybridStart, device: str) -> dict[str, Any]:
    """Code mobility of a checkpoint's decoder masters from the start's."""
    tensors = control._load_safetensors(checkpoint)
    masters = control.decoder_masters(tensors, sorted(start.master))
    return code_mobility(start.master, masters, start.scales, start.zero_points, device=device, **_grid())


# ---------------------------------------------------------------------------
# Inside the job: one stage, the screen, the whole run
# ---------------------------------------------------------------------------


def _write_json(path: Path, body: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2, default=str) + "\n", encoding="utf-8")


def _device() -> Optional[str]:
    import torch  # noqa: PLC0415

    return "cuda:0" if torch.cuda.is_available() else None


def stage_job(args: argparse.Namespace) -> int:
    """One run of Halo's SFT script on the arm's start: to ``--stop-at-step``, or from ``--resume`` onward."""
    from quantization import hybrid_affine  # noqa: PLC0415
    from quantization.fixed_clip import load_exploratory_quantizer  # noqa: PLC0415

    started = time.monotonic()
    report: dict[str, Any] = {"passed": False, "resumed_from": args.resume, "stop_at_step": args.stop_at_step}
    try:
        arm = load_arm(REPO_ROOT / args.recipe)
        halo, edge = dict(arm.halo), dict(arm.edge)
        sets = [f"model_name_or_path={args.stock}", f"dataset=[{args.dataset}]", f"output_dir={args.output_dir}"]
        resumed = None
        if args.resume:
            resumed = json.loads((Path(args.resume) / wave_d.STAGE_RECORD).read_text(encoding="utf-8"))
            sets.append(f"resume_from_checkpoint={args.resume}")
        common.apply_sets(halo, sets)
        plan = train_sft.validate_sft_recipe(halo, edge)
        start = load_arm_start(arm.run, Path(args.master), Path(args.affine_params))
        state = wave_d.run_training(
            halo, plan, load_exploratory_quantizer(REPO_ROOT / control.QUANTIZER_FILE), start,
            smoke_metrics=Path(args.metrics), stop_at_step=args.stop_at_step, resumed=resumed,
            resume_from=args.resume, start_model=arm_start_model(arm.run),
        )  # fmt: skip
        report |= {key: state.get(key) for key in (
            "step0_snap_sha256", "hybrid", "final_step", "final_checkpoint", "stopped_at_step", "aborted",
            "header_masking_stats", "sidecar",
        )}  # fmt: skip
        report |= state.get("hybrid_run", {})
        report["fake_quant_sha256"] = hybrid_affine.hybrid_snap_sha256(state["model"], _device())
        report["affine_buffers"] = hybrid_affine.affine_buffers_equal(state["model"], start.scales, start.zero_points)
        smoke = state.get("smoke") or {}
        report["peak_reserved_bytes"] = max((step["peak_reserved"] or 0 for step in smoke.get("steps") or []),
                                            default=None)  # fmt: skip
        logs = smoke.get("logs") or []
        report["learning_rates"] = {str(e["step"]): e["learning_rate"] for e in logs if "learning_rate" in e}
        report["scheduled_learning_rates"] = {
            step: wave_d.scheduled_learning_rate(int(step), halo) for step in report["learning_rates"]
        }
        report["grad_norms"] = {str(e["step"]): e["grad_norm"] for e in logs if "grad_norm" in e}
        seen = [e["num_unmasked_output_tokens_seen"] for e in logs if "num_unmasked_output_tokens_seen" in e]
        report["unmasked_tokens_seen"] = seen[-1] if seen else None
        expected_end = args.stop_at_step or int(halo["max_steps"])
        wrapped = report["affine_buffers"]["fixed_affine_layers"]
        problems = [
            *([f"aborted: {state['aborted']}"] if state.get("aborted") else []),
            *([] if state.get("final_checkpoint") else ["no final checkpoint"]),
            *([] if state.get("final_step") == expected_end else [f"ended on step {state.get('final_step')}"]),
            *([] if report["affine_buffers"]["identical_to_given"] == wrapped else ["an affine buffer changed"]),
            *([] if report.get("gradients") else ["no gradient was recorded"]),
        ]
        if problems:
            raise RuntimeError("; ".join(problems))
        checkpoint = Path(state["final_checkpoint"])
        _write_json(checkpoint / wave_d.STAGE_RECORD, {"step": state["final_step"],
                                                       "fake_quant_sha256": report["fake_quant_sha256"]})  # fmt: skip
        shutil.copy2(state["sidecar"], checkpoint / common.QUANTIZER_SIDECAR)
        report["passed"] = True
    except Exception as error:  # noqa: BLE001 - the record must say why the stage stopped
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
    finally:
        report["seconds"] = round(time.monotonic() - started, 1)
        _write_json(Path(args.out), report)
    return 0 if report["passed"] else 1


def screen_job(args: argparse.Namespace) -> int:
    """Wave D's screen on the arm's start (step 0) or on ``--checkpoint``'s masters."""
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    from evaluation.generation import render_prompt  # noqa: PLC0415
    from integrations.halo.runtime_patch import gemma4_attn_implementation  # noqa: PLC0415
    from quantization import hybrid_affine  # noqa: PLC0415
    from quantization.fixed_clip import apply_exploratory_quantizer, load_exploratory_quantizer  # noqa: PLC0415

    started = time.monotonic()
    caps = {"math": args.max_new_tokens_math or screen.SCREEN_MAX_NEW_TOKENS["math"],
            "mcq": args.max_new_tokens_mcq or screen.SCREEN_MAX_NEW_TOKENS["mcq"]}  # fmt: skip
    report: dict[str, Any] = {"passed": False, "checkpoint": args.checkpoint, "thinking": screen.SCREEN_THINKING,
                              "max_new_tokens": caps}  # fmt: skip
    try:
        run = load_arm(REPO_ROOT / args.recipe).run
        items = screen.evenly_spaced(
            screen.load_screen(Path(args.screen)), {"math": args.limit_math, "mcq": args.limit_mcq}
        )
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        config = transformers.AutoConfig.from_pretrained(args.stock)
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.stock)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            args.stock, attn_implementation=gemma4_attn_implementation(config, "sdpa"), dtype=torch.bfloat16
        )
        common.wrap_student(model, common.QUANTIZER)
        apply_exploratory_quantizer(model, load_exploratory_quantizer(REPO_ROOT / control.QUANTIZER_FILE))
        model = model.to(device).eval()
        start = load_arm_start(run, Path(args.master), Path(args.affine_params))
        report["hybrid"] = arm_start_model(run)(model, start, device=device)
        if args.checkpoint:
            recorded = json.loads((Path(args.checkpoint) / wave_d.STAGE_RECORD).read_text(encoding="utf-8"))
            report["checkpoint_load"] = wave_d.load_checkpoint_masters(model, Path(args.checkpoint), start)
            report["step"] = recorded["step"]
        else:
            recorded, report["step"] = {"fake_quant_sha256": report["hybrid"]["step0_fake_quant_sha256"]}, 0
        report["fake_quant_sha256"] = hybrid_affine.hybrid_snap_sha256(model, device)
        if report["fake_quant_sha256"] != recorded["fake_quant_sha256"]:
            raise RuntimeError(
                f"the screened model fake-quantizes to {report['fake_quant_sha256']}, its training stage ended on "
                f"{recorded['fake_quant_sha256']}"
            )
        hybrid_affine.freeze_hybrid_layers(model)
        report["load_seconds"] = round(time.monotonic() - started, 1)
        completions: dict[str, dict[str, Any]] = {}
        for suite, cap in caps.items():
            asked = [item for item in items if item["suite"] == suite]
            prompts = [render_prompt(tokenizer, screen.screen_request(item)) for item in asked]
            answered = screen.generate_greedy(model, tokenizer, prompts, cap)
            completions |= {item["id"]: completion for item, completion in zip(asked, answered, strict=True)}
        report |= screen.score_screen(items, [completions[item["id"]] for item in items])
        report["generation_seconds"] = round(time.monotonic() - started - report["load_seconds"], 1)
        report["passed"] = True
    except Exception as error:  # noqa: BLE001 - the record must say why the screen stopped
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
    finally:
        report["seconds"] = round(time.monotonic() - started, 1)
        _write_json(Path(args.out), report)
    return 0 if report["passed"] else 1


def run_child(command: str, arguments: Sequence[str], out: Path) -> dict[str, Any]:
    """One sub-command of this script in its own process; its record. ``RuntimeError`` when it did not pass."""
    child = subprocess.run(
        [sys.executable, "-u", str(Path(__file__).resolve()), command, *arguments, "--out", str(out)], check=False
    )
    body = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    if child.returncode != 0 or not body.get("passed"):
        raise RuntimeError(f"{command} exited with {child.returncode}: {body.get('error')}")
    return body


def exposure_check(stages: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any], smoke: bool) -> dict[str, Any]:
    """The in-run supervised tokens (the counter restarts on resume, so stages are summed) against the offline
    count of the epoch; flagged off by more than 0.5% on a full run."""
    seen = [stage.get("unmasked_tokens_seen") for stage in stages]
    total = sum(value for value in seen if value is not None)
    expected = manifest.get("supervised_tokens_train")
    record: dict[str, Any] = {"in_run_by_stage": seen, "in_run": total, "offline": expected}
    if smoke or not expected or None in seen:
        record["within_tolerance"] = None
        return record
    record["relative_difference"] = (total - expected) / expected
    record["within_tolerance"] = abs(record["relative_difference"]) <= IN_RUN_EXPOSURE_TOLERANCE
    return record


def train_job(args: argparse.Namespace) -> int:
    """Inside the ``h200`` job: screen step 0, train to the pause, measure mobility, screen, gate, resume, stage."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    started = time.monotonic()
    arm = load_arm(REPO_ROOT / args.recipe)
    run = arm.run
    smoke = args.stop_at_step is not None
    stop_at_pause = bool(getattr(args, "stop_at_pause", False))
    if smoke and stop_at_pause:
        raise RuntimeError("--stop-at-step and --stop-at-pause are mutually exclusive")
    total = int(arm.halo["max_steps"])
    pause = args.stop_at_step if smoke else run.pause_step
    work, publish, io_dir = Path(WORK), Path(args.publish_dir), Path(bundles.IO_DIR)
    out = work / "out"
    out.mkdir(parents=True, exist_ok=True)
    publish.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "stage": f"wave_g_{run.arm}_train", "arm": run.arm, "tag": run.tag, "smoke": smoke,
        "stop_at_pause": stop_at_pause, "stopped_at_pause": False,
        "matched": MATCHED[run.arm], "passed": False, "recipe": args.recipe, "digests": digest_wiring(run),
        "schedule": {"total_steps": total, "pause_step": pause,
                     "held_out_loss_steps": None if smoke else list(run.held_out_loss_steps),
                     "resumed_steps_of_a_smoke": wave_d.SMOKE_RESUMED_STEPS if smoke else None},
        "gate_constants": screen.GATE, "gate_applied": not smoke,
        "screen": {"thinking": screen.SCREEN_THINKING,
                   "max_new_tokens": wave_d.SMOKE_MAX_NEW_TOKENS if smoke else screen.SCREEN_MAX_NEW_TOKENS,
                   "counts": wave_d.SMOKE_SCREEN if smoke else screen.SCREEN_COUNTS, "seed": screen.SCREEN_SEED},
    }  # fmt: skip

    def save() -> None:
        report["seconds"] = round(time.monotonic() - started, 1)
        _write_json(out / "train_report.json", report)
        for entry in out.iterdir():
            shutil.copy2(entry, publish / entry.name)

    try:
        if publish.resolve() == Path(args.master).resolve().parent:
            raise RuntimeError(f"{publish} is the start master's folder: the run would overwrite its start")
        report["dataset"] = verify_dataset_dir(Path(args.dataset), run.dataset_sha256)
        manifest = json.loads(Path(args.dataset_manifest).read_text(encoding="utf-8"))
        if manifest.get("dataset_sha256") != run.dataset_sha256:
            raise RuntimeError(f"the dataset manifest is for {manifest.get('dataset_sha256')}, not {run.dataset_sha256}")
        stock = Path(args.stock) if getattr(args, "stock", None) else Path(
            snapshot_download(jobs.MODEL_ID, revision=jobs.MODEL_REVISION, local_dir=str(work / "stock"))
        )
        master, params = work / "start_master.safetensors", work / Path(args.affine_params).name
        shutil.copy2(args.master, master)
        shutil.copy2(args.affine_params, params)
        start = load_arm_start(run, master, params)
        report["start"] = dict(start.binding)
        shared = ["--recipe", args.recipe, "--stock", str(stock), "--master", str(master),
                  "--affine-params", str(params)]  # fmt: skip
        screening = [*shared, "--screen", str(io_dir / "screen.jsonl")]
        if smoke:
            screening += ["--max-new-tokens-math", str(wave_d.SMOKE_MAX_NEW_TOKENS["math"]),
                          "--max-new-tokens-mcq", str(wave_d.SMOKE_MAX_NEW_TOKENS["mcq"]),
                          "--limit-math", str(wave_d.SMOKE_SCREEN["math"]),
                          "--limit-mcq", str(wave_d.SMOKE_SCREEN["mcq"])]  # fmt: skip
        training = [*shared, "--dataset", args.dataset, "--output-dir", str(work / "run")]

        baseline = run_child("screen-job", screening, out / "screen_step0.json")
        report["step0_fake_quant_sha256"] = baseline["fake_quant_sha256"]
        unusable = screen.baseline_problems(baseline)
        report["screen"]["step0_problems"] = unusable
        save()
        if unusable and not smoke:
            raise RuntimeError(f"the step-0 screen cannot gate the run: {unusable}")

        first = run_child(
            "stage-job",
            [*training, "--stop-at-step", str(pause), "--metrics", str(out / "trainer_metrics_stage1.json")],
            out / "stage1.json",
        )
        report["mobility_at_pause"] = checkpoint_mobility(Path(first["final_checkpoint"]), start, _device() or "cpu")
        save()
        paused = run_child("screen-job", [*screening, "--checkpoint", first["final_checkpoint"]],
                           out / f"screen_step{pause}.json")  # fmt: skip
        report["gate"] = screen.evaluate_gate(
            wave_d.gate_inputs(baseline, wave_d.held_out_loss_at(first, 0)),
            wave_d.gate_inputs(paused, wave_d.held_out_loss_at(first, pause)),
        )
        report["stopped_by_gate"] = report["gate_applied"] and report["gate"]["decision"] == "stop"
        report["stopped_at_pause"] = stop_at_pause and (not report["stopped_by_gate"])
        save()

        last = first
        if not report["stopped_by_gate"] and not stop_at_pause:
            resuming = [*training, "--resume", first["final_checkpoint"],
                        "--metrics", str(out / "trainer_metrics_stage2.json")]  # fmt: skip
            if smoke:
                resuming += ["--stop-at-step", str(pause + wave_d.SMOKE_RESUMED_STEPS)]
            last = run_child("stage-job", resuming, out / "stage2.json")
            report["resume"] = {
                **last["resumed"],
                "held_out_loss_at_pause_before": wave_d.held_out_loss_at(first, pause),
                "held_out_loss_at_pause_after_resume": wave_d.held_out_loss_at(last, pause),
            }
            shutil.rmtree(first["final_checkpoint"], ignore_errors=True)
        report["final_step"] = last["final_step"]
        stages = [first] if last is first else [first, last]
        report["held_out_loss_by_step"] = {
            str(entry["step"]): entry["eval_loss"] for stage in stages for entry in stage["eval_losses"]
        }
        report["gradients"] = [stage["gradients"] for stage in stages]
        norms = {step: value for stage in stages for step, value in stage.get("grad_norms", {}).items()}
        report["grad_norms"] = {"by_step": norms, "max": max(norms.values(), default=None),
                                "non_finite": sum(not math.isfinite(value) for value in norms.values())}  # fmt: skip
        report["peak_reserved_bytes"] = max(stage["peak_reserved_bytes"] or 0 for stage in stages)
        report["exposure"] = exposure_check(stages, manifest, smoke or stop_at_pause)
        report |= wave_d.stage_master(Path(last["final_checkpoint"]), last, start, stock, work, publish)
        report["mobility_final"] = code_mobility(
            start.master, load_file(str(work / control.DECODER_MASTER)), start.scales, start.zero_points,
            device=_device() or "cpu", **_grid(),
        )  # fmt: skip
        losses = report["held_out_loss_by_step"]
        report["health"] = {
            "held_out_loss_end_not_above_step0": None if smoke else losses.get(str(last["final_step"]), math.inf)
            <= losses.get("0", -math.inf),
            "grad_norms_finite": report["grad_norms"]["non_finite"] == 0,
            "exposure_within_0_5pct": report["exposure"]["within_tolerance"],
        }  # fmt: skip
        report["passed"] = True
    except Exception as error:  # noqa: BLE001 - the record must say why the job stopped
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
    finally:
        save()
    if args.bucket:
        files = {entry.name: entry for entry in out.iterdir() if entry.is_file()}
        if report["passed"]:
            files[control.DECODER_MASTER] = work / control.DECODER_MASTER
        try:
            report["published"] = wave_d.confirm_published(files, args.bucket, args.remote)
        except (RuntimeError, OSError) as error:
            report["passed"], report["error"] = False, f"{type(error).__name__}: {error}"[:2000]
        _write_json(out / wave_d.PUBLISHED_RECORD, {key: report.get(key) for key in ("passed", "published", "error")})
        subprocess.run(
            ["hf", "buckets", "cp", str(out / wave_d.PUBLISHED_RECORD),
             f"hf://buckets/{args.bucket}/{args.remote}/{wave_d.PUBLISHED_RECORD}"],
            check=False,
        )  # fmt: skip
    print(json.dumps({k: v for k, v in report.items() if k != "matched"}, indent=2, default=str), flush=True)
    return 0 if report["passed"] else 1


# ---------------------------------------------------------------------------
# Workstation: jobs, the bucket guard, plan and launch
# ---------------------------------------------------------------------------


def recipe_argument(arm: Arm) -> str:
    return Path(arm.path).resolve().relative_to(REPO_ROOT).as_posix()


def train_bundle(
    arm: Arm, *, bucket: Optional[str] = None, stop_at_step: Optional[int] = None, stop_at_pause: bool = False
) -> bundles.Bundle:
    """The arm's training job, with ``stop_at_step`` for a smoke into ``<output>/smoke``, or ``stop_at_pause`` to run
    full step-0 and pause-step screens and stop cleanly at ``run.pause_step`` without resuming stage 2."""
    run, total = arm.run, int(arm.halo["max_steps"])
    smoke = stop_at_step is not None
    if smoke and stop_at_pause:
        raise ValueError("--stop-at-step and --stop-at-pause are mutually exclusive")
    if smoke and not 1 <= stop_at_step <= total - wave_d.SMOKE_RESUMED_STEPS:
        raise ValueError(f"--stop-at-step {stop_at_step} leaves no {wave_d.SMOKE_RESUMED_STEPS} steps to resume")
    remote = f"{run.output_remote}/{'smoke' if smoke else 'train'}"
    mount, io_dir = jobs.OUTPUT_MOUNT, bundles.IO_DIR
    extra = f" --stop-at-step {int(stop_at_step)}" if smoke else (" --stop-at-pause" if stop_at_pause else "")
    extra += f" --bucket {bucket} --remote {remote}" if bucket else ""
    timeout_minutes = (
        SMOKE_TIMEOUT_MINUTES
        if smoke
        else (min(run.timeout_minutes, PAUSE_ONLY_TIMEOUT_MINUTES) if stop_at_pause else run.timeout_minutes)
    )
    return bundles.Bundle(
        name=f"edgethink-wave-g-{run.tag.replace('_', '-')}-{'smoke' if smoke else 'train'}", flavor="h200",
        image=jobs.TRAINER_IMAGE, timeout_minutes=timeout_minutes,
        remote=remote, cap_dollars=run.cap_dollars, staged_bytes=control.DECODER_MASTER_BYTES,
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        shell=(
            f"python -u scripts/edgethink/wave_g_train.py train-job --recipe {recipe_argument(arm)} "
            f"--dataset {io_dir}/dataset --dataset-manifest {io_dir}/dataset_manifest.json "
            f"--master {mount}/{run.start_master_remote} --affine-params {mount}/{run.affine_params_remote} "
            f"--publish-dir {mount}/{remote}{extra}"
        ),
    )  # fmt: skip


def train_uploads(arm: Arm, repo: Path = REPO_ROOT) -> dict[str, Path]:
    folder = repo / arm.run.dataset_dir
    return {"dataset": folder / DATASET_DIR, "dataset_manifest.json": folder / MANIFEST_FILE,
            "screen.jsonl": screen.SCREEN_FILE}  # fmt: skip


def bucket_files(bucket: str, run: Callable[..., Any] = subprocess.run) -> dict[str, int]:
    """Every file the Hub lists in ``bucket`` (``hf buckets ls -R``, which tracks deletions, unlike ``info``)."""
    listed = run(["hf", "buckets", "ls", "-R", f"{bucket}/"], capture_output=True, text=True, check=False)
    if listed.returncode != 0:
        raise RuntimeError(f"hf buckets ls -R {bucket} failed: {listed.stderr.strip()[:300]}")
    files: dict[str, int] = {}
    for line in listed.stdout.splitlines():
        found = BUCKET_LINE.match(line)
        if found:
            files[found.group(2).split(f"{bucket}/", 1)[-1].lstrip("/")] = int(found.group(1))
    return files


def require_bucket_room(
    spec: RunSpec, files: Mapping[str, int], *, other_private_bytes: int = FALLBACK_REPO_BYTES,
    guard: int = BUCKET_GUARD_BYTES, private_guard: int = PRIVATE_STORAGE_GUARD_BYTES,
) -> dict[str, Any]:  # fmt: skip
    """One Wave G master at a time, the start master listed at its size, room for the new master in the bucket
    under the bucket's own guard, and room in the account's private storage (bucket plus the fallback repository)
    under its separate guard. Raises ``ValueError`` otherwise."""
    start = START_MASTERS[spec.start_master_remote]
    if files.get(spec.start_master_remote) != start.bytes:
        raise ValueError(f"{spec.start_master_remote} is not listed at {start.bytes} bytes: the start is missing")
    others = sorted(path for path in files if path.startswith(f"{OUTPUT_ROOT}/") and path.endswith(control.DECODER_MASTER))
    if others:
        raise ValueError(
            f"the bucket already holds a Wave G master ({others}): copy it to the Modal Volume, confirm its SHA-256 "
            "there and remove it before the next arm"
        )
    used = sum(files.values())
    peak = used + control.DECODER_MASTER_BYTES
    if peak >= guard:
        raise ValueError(
            f"the bucket would reach {peak / 1e9:.2f} GB (now {used / 1e9:.2f} GB, new master "
            f"{control.DECODER_MASTER_BYTES / 1e9:.2f} GB), at or over its {guard / 1e9:.1f} GB guard: free "
            f"{(peak - guard) / 1e9 + 0.01:.2f} GB first"
        )
    private_peak = peak + other_private_bytes
    if private_peak >= private_guard:
        raise ValueError(
            f"private storage would reach {private_peak / 1e9:.2f} GB (bucket {peak / 1e9:.2f} GB, other private "
            f"repositories {other_private_bytes / 1e9:.2f} GB), at or over its {private_guard / 1e9:.1f} GB guard"
        )
    return {"bucket_bytes": used, "peak_bytes": peak, "guard_bytes": guard, "other_private_bytes": other_private_bytes,
            "private_peak_bytes": private_peak, "private_guard_bytes": private_guard}  # fmt: skip


def plan_record(
    arm: Arm, bucket: str, stop_at_step: Optional[int] = None, *, stop_at_pause: bool = False, repo: Path = REPO_ROOT
) -> dict[str, Any]:
    """The dry run of the arm's training job: what it runs, from what, into where, at what cost, and why not yet."""
    problems = check_arm(arm, repo=repo)
    bundle = train_bundle(arm, bucket=bucket, stop_at_step=stop_at_step, stop_at_pause=stop_at_pause)
    uploads = train_uploads(arm, repo)
    missing = sorted(name for name, path in uploads.items() if not Path(path).exists())
    problems += [f"upload {name} is missing: {uploads[name]}" for name in missing]
    halo_base, _ = common.load_recipe(repo / wave_d.RECIPE)
    return {
        "arm": dataclasses.asdict(arm.run),
        "changed_from_wave_d": {key: [halo_base.get(key), arm.halo.get(key)] for key in CHANGED_KEYS
                                if arm.halo.get(key) != halo_base.get(key)},  # fmt: skip
        "digests": digest_wiring(arm.run),
        "expected_training_seconds": round(
            expected_training_seconds(arm.run.pause_step if stop_at_pause else int(arm.halo["max_steps"])), 1
        ),
        "stop_at_pause": stop_at_pause,
        "job": bundles.describe(bundle, bucket, {k: v for k, v in uploads.items() if k not in missing}),
        "problems": problems,
        "launchable": not problems,
    }


def submit(args: argparse.Namespace) -> int:
    """Print the plan; with ``--launch`` and no problem, check the bucket and submit the job."""
    try:
        arm = load_arm(REPO_ROOT / args.recipe)
        stop_at_pause = bool(getattr(args, "stop_at_pause", False))
        record = plan_record(arm, args.bucket, args.stop_at_step, stop_at_pause=stop_at_pause)
        if not (args.launch and args.command == "submit"):
            print(json.dumps({**record, "submitted": False}, indent=2, default=str))
            return 0 if record["launchable"] else 1
        if record["problems"]:
            raise ValueError(f"refusing to launch: {record['problems']}")
        if args.stop_at_step is None:
            record["bucket"] = require_bucket_room(arm.run, bucket_files(args.bucket))
        bundle = train_bundle(arm, bucket=args.bucket, stop_at_step=args.stop_at_step, stop_at_pause=stop_at_pause)
        results = ("train_report.json", "screen_step0.json", "stage1.json", wave_d.PUBLISHED_RECORD)
        if not stop_at_pause:
            results = ("train_report.json", "screen_step0.json", "stage1.json", "stage2.json", wave_d.PUBLISHED_RECORD)
        record["launch"] = bundles.launch(
            bundle, args.bucket, train_uploads(arm), submit=True, wait=args.wait, spent_dollars=args.spent_dollars,
            results=results,
            out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )  # fmt: skip
    except (ValueError, RuntimeError, OSError) as error:
        print(f"stopped: {error}")
        return 2
    print(json.dumps(record, indent=2, default=str))
    return 0


def deploy_bundle(
    arm: Arm, *, eval_seeds: Sequence[int] = (0,), persist_private_repo: Optional[str] = None,
    remove_archived_bucket_master: Optional[str] = None,
) -> bundles.Bundle:
    """Wave C's ``eval`` job on the arm's staged master: pack, ``verify-packed`` against the run's final
    fake-quantized digest, probe, the frozen queue and the serving trials, into ``<output>/deploy/``."""
    import h3_affine_23 as wave_c  # noqa: PLC0415 - needs torch and the deployment stack

    run = arm.run
    targets = wave_c.require_targets("eval", [run.deploy_target])
    if not wave_c.serves_qat_master(targets):
        raise ValueError(f"{run.deploy_target} is not a target of a hybrid QAT master: {list(wave_c.QAT_TARGETS)}")
    bundle = wave_c.job_bundle(
        "eval", targets, run_tag=run.tag, eval_seeds=eval_seeds, persist_private_repo=persist_private_repo,
        remove_archived_bucket_master=remove_archived_bucket_master,
    )
    mount = jobs.OUTPUT_MOUNT
    remote = f"{run.output_remote}/deploy/{wave_c.run_name('eval', targets, run.tag)}"
    shell = bundle.shell
    for old, new in (
        (f"--train-dir {mount}/{wave_c.QAT_REMOTE_ROOT}/train ", f"--train-dir {mount}/{run.output_remote}/train "),
        (f"--publish-dir {mount}/{bundle.remote} ", f"--publish-dir {mount}/{remote} "),
    ):
        if shell.count(old) != 1:
            raise RuntimeError(f"Wave C's job no longer reads {old.strip()!r} once: its command changed")
        shell = shell.replace(old, new)
    return dataclasses.replace(
        bundle, name=f"edgethink-wave-g-{run.tag.replace('_', '-')}-deploy", remote=remote, shell=shell,
        cap_dollars=DEPLOY_CAP_DOLLARS,
    )  # fmt: skip


def deploy(args: argparse.Namespace) -> int:
    """Print the deploy job; with ``--launch`` submit it."""
    import h3_affine_23 as wave_c  # noqa: PLC0415 - needs torch and the deployment stack

    try:
        arm = load_arm(REPO_ROOT / args.recipe)
        bundle = deploy_bundle(
            arm, eval_seeds=args.eval_seed or (0,), persist_private_repo=args.persist_private_repo,
            remove_archived_bucket_master=getattr(args, "remove_archived_bucket_master", None),
        )
        results = ("report.json", *(f"{arm.run.deploy_target}_{part}.json" for part in ("pack", "reference")))
        record = bundles.launch(
            bundle, args.bucket, wave_c.job_uploads(collect=False, eval_seeds=args.eval_seed or (0,)),
            submit=args.launch, wait=args.wait, spent_dollars=args.spent_dollars, results=results,
            out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )  # fmt: skip
    except (ValueError, RuntimeError, OSError) as error:
        print(f"stopped: {error}")
        return 2
    print(json.dumps(record, indent=2, default=str))
    return 0


# ---------------------------------------------------------------------------
# Workstation: data
# ---------------------------------------------------------------------------


def heldout_rows(path: Path = SHORTEST_NATURAL) -> list[dict[str, Any]]:
    """Wave D's held-out rows (the ``test`` split of ``shortest_natural_sft``), identical for G1 and G0."""
    return [stored_row(row) for row in load_rows(path, "test")]


def build_g1_command(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.components).read_text(encoding="utf-8"))
    spec = spec.get("g1_components", spec)
    rows, report = build_g1(spec, args.steps, halo_measure(), allow_api_targets=args.allow_api_targets)
    report["allow_api_targets"] = args.allow_api_targets
    manifest = write_dataset(Path(args.out), rows, heldout_rows(), report)
    print(json.dumps({k: v for k, v in manifest.items() if k != "row_sha256"}, indent=2))
    return 0 if not manifest["problems"] else 1


def match_g0_command(args: argparse.Namespace) -> int:
    g1_rows = read_jsonl(Path(args.g1_dataset))
    pool = load_rows(Path(args.pool), "train")
    rows, report = match_g0(g1_rows, pool, halo_measure())
    report["steps"] = len(g1_rows) // protocol.EFFECTIVE_BATCH
    if rows is None:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "g0_match_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "row_sha256"}, indent=2))
        return 1
    report["supervised_tokens_train"] = report["g0"]["supervised_tokens"]
    manifest = write_dataset(Path(args.out), rows, heldout_rows(), report)
    print(json.dumps({k: v for k, v in manifest.items() if k != "row_sha256"}, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "submit"):
        launching = commands.add_parser(name, help="dry run; submit only with --launch")
        launching.add_argument("--recipe", required=True, help="the arm file, e.g. configs/edgethink/wave_g_g1.yaml")
        launching.add_argument("--bucket", default="<user>/<bucket>")
        launching.add_argument("--stop-at-step", type=int, default=None, help="a smoke: pause here, resume briefly")
        launching.add_argument(
            "--stop-at-pause",
            action="store_true",
            default=False,
            help="run full step-0 and pause-step screens, stage pause master, and skip stage 2 (non-smoke)",
        )
        launching.add_argument("--spent-dollars", type=float, default=0.0)
        launching.add_argument("--wait", action="store_true")
        launching.add_argument("--launch", action="store_true", default=False, help="actually submit the job")
    deploying = commands.add_parser("deploy", help="the deploy job of a trained arm; dry run without --launch")
    deploying.add_argument("--recipe", required=True)
    deploying.add_argument("--bucket", required=True)
    deploying.add_argument("--eval-seed", action="append", type=int, default=[])
    deploying.add_argument(
        "--persist-private-repo",
        default=None,
        help="optional private HF model repo (<owner>/<repo>) to persist the verified packed checkpoint + SHA256SUMS",
    )
    deploying.add_argument(
        "--remove-archived-bucket-master",
        default=None,
        help="optional <bucket>:<remote_path>:<sha256> to remove verified Modal-archived bucket master before private repo upload",
    )
    deploying.add_argument("--spent-dollars", type=float, default=0.0)
    deploying.add_argument("--wait", action="store_true")
    deploying.add_argument("--launch", action="store_true", default=False)
    building = commands.add_parser("build-g1", help="assemble G1 from components at supervised-token shares")
    building.add_argument("--components", required=True, help="a JSON spec, or a file holding one as g1_components")
    building.add_argument("--steps", type=int, required=True, choices=sorted(range(150, 201, 10)))
    building.add_argument("--out", required=True)
    building.add_argument("--allow-api-targets", action="store_true", help="train on quarantined API targets")
    matching = commands.add_parser("match-g0", help="build G0 matched to a G1 dataset in supervised tokens")
    matching.add_argument("--g1-dataset", required=True, help="the G1 rows.jsonl build-g1 wrote")
    matching.add_argument("--pool", default=str(SHORTEST_NATURAL))
    matching.add_argument("--out", required=True)
    running = commands.add_parser("train-job", help="inside the h200 job")
    running.add_argument("--recipe", required=True)
    running.add_argument("--dataset", required=True)
    running.add_argument("--dataset-manifest", required=True)
    running.add_argument("--master", required=True)
    running.add_argument("--affine-params", required=True)
    running.add_argument("--publish-dir", required=True)
    running.add_argument("--stop-at-step", type=int, default=None)
    running.add_argument("--stop-at-pause", action="store_true", default=False)
    running.add_argument("--bucket", default=None)
    running.add_argument("--remote", default=None)
    running.add_argument("--stock", default=None, help="a local snapshot of the pinned stock model (the Modal "
                         "Volume's); the Hub snapshot when omitted")
    staging = commands.add_parser("stage-job", help="inside the job: one run of Halo's SFT script")
    staging.add_argument("--dataset", required=True)
    staging.add_argument("--output-dir", required=True)
    staging.add_argument("--metrics", required=True)
    staging.add_argument("--stop-at-step", type=int, default=None)
    staging.add_argument("--resume", default=None)
    screening = commands.add_parser("screen-job", help="inside the job: answer the screen")
    screening.add_argument("--screen", required=True)
    screening.add_argument("--checkpoint", default=None)
    screening.add_argument("--limit-math", type=int, default=None)
    screening.add_argument("--limit-mcq", type=int, default=None)
    screening.add_argument("--max-new-tokens-math", type=int, default=None)
    screening.add_argument("--max-new-tokens-mcq", type=int, default=None)
    for command in (staging, screening):
        command.add_argument("--recipe", required=True)
        command.add_argument("--stock", required=True)
        command.add_argument("--master", required=True)
        command.add_argument("--affine-params", required=True)
        command.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    handlers = {"plan": submit, "submit": submit, "deploy": deploy, "build-g1": build_g1_command,
                "match-g0": match_g0_command, "train-job": train_job, "stage-job": stage_job,
                "screen-job": screen_job}  # fmt: skip
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
