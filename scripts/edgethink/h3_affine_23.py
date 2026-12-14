"""Wave C: the conventional-W4 master served with affine INT3 gate/up (Humming) over its trained W4 attention and
down (Marlin), its uniform affine W3 and its W4 decoder under an INT4 PLE.

    python scripts/edgethink/h3_affine_23.py export-config --out <file> [--base64]         # for the CPU preflight
    python scripts/edgethink/h3_affine_23.py submit --stage smoke --bucket <user>/<bucket>          # dry run
    python scripts/edgethink/h3_affine_23.py submit --stage eval --bucket <user>/<bucket> \
        --target conv_w4_h3_affine_ple_int8 --moments-sha256 <hex> --spent-dollars <spent> --submit --wait

One Hugging Face job per run (``rtx-pro-6000``, the vLLM image). It checks the staged decoder master against the
training record, lays it over the stock snapshot and collects the activation moments of that model once: a later
run names their SHA-256 and reads the published file. Each target is then packed on the job's disk, required to be
its reference grid tensor for tensor (``deploy_bench_22f.py verify-reference``) and probed for its live dispatch;
the ``eval`` stage adds the frozen seed-0 queue and the serving trials. No packed checkpoint is staged.

A target of the H3-Affine hybrid QAT-SFT master (``h3_qat_23``) runs through the same parts from that run's bucket
folder. Its gate/up grid is the published affine parameters it trained on, so it collects no moments, and its
reference is the training job's final fake-quantized digest, which the packed decoder must dequantize to.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import functools
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import activation_moments  # noqa: E402
import combined_deploy_21c3 as c3  # noqa: E402
import conventional_w4_23 as control  # noqa: E402
import deploy_bench_22f as bench  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import humming_int3_probe_21c1 as c1  # noqa: E402
import ple_probe_21c2 as ple  # noqa: E402
import pregate_21b2 as pregate  # noqa: E402

REMOTE_ROOT = f"{control.REMOTE_ROOT}/wave_c"
CALIBRATION_REMOTE = f"{REMOTE_ROOT}/calibration"
MOMENTS_FILE = "activation_moments_conv_w4.safetensors"
# The training rows the Arm B-350 moments were collected on (``pregate_21b2``): 172 rows, 219,878 tokens.
CALIBRATION_ROWS = REPO_ROOT / "artifacts" / "act_calibration" / "rows" / "calibration_rows.jsonl"
# The 8-prompt parity record of stock BF16 (#22F), the reference of ``parity_against_stock_bf16``.
STOCK_PARITY = bench.LOG_DIR / "bench" / "stock_controls" / "stock_bf16.json"
WORK = "/tmp/wave_c"
HF_CAP_DOLLARS = 4.00
TARGETS = tuple(sorted(
    name for name, target in bench.TARGETS.items()
    if target.decoder and bench.DECODERS[target.decoder].source == bench.CONV_W4_MASTER
))  # fmt: skip
QAT_TARGETS = tuple(sorted(
    name for name, target in bench.TARGETS.items()
    if target.decoder and bench.DECODERS[target.decoder].source == bench.H3_QAT_MASTER
))  # fmt: skip
QAT_REMOTE_ROOT = "h3_qat_23"
AFFINE_PARAMS_FILE = "affine_params_conv_w4_h3_affine.safetensors"
SMOKE_TARGET = "conv_w4_h3_affine_ple_int8"
EVAL_SEEDS = (0,)
FROZEN_SEEDS = (0, 1, 2)
# Wave E, candidate confirmation: runs of the frozen request seeds beyond the first.
CONFIRMATION_CAP_DOLLARS = 4.50
STAGES = {
    "pack": ("pack", "reference"),
    "smoke": ("pack", "reference", "probe"),
    "eval": ("pack", "reference", "probe", "eval", "bench"),
}
PERSIST_EXPORT_BYTES = int(6.2e9)  # exported packed checkpoint (~5.92 GB) written to --persist-dir
# Minutes a job is given for its setup, the moments and each part of a target, over the measured #22F times.
SETUP_MINUTES = 6
MOMENTS_MINUTES = 3
PART_MINUTES = {"pack": 3, "reference": 3, "probe": 5, "eval": 8, "bench": 10}
MOMENTS_TIMEOUT_SECONDS = 300
REFERENCE_TIMEOUT_SECONDS = 360
UPLOAD_JOIN_SECONDS = 600.0
MOMENTS_BYTES = int(4e6)
PRIVATE_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
SERVED_MEMBERS = {
    "gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"),
    "down_proj": ("mlp.down_proj",),
    "qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "o_proj": ("self_attn.o_proj",),
}
VLLM_CLASSES = {
    "gate_up_proj": "MergedColumnParallelLinear", "down_proj": "RowParallelLinear", "qkv_proj": "QKVParallelLinear",
    "o_proj": "RowParallelLinear",
}  # fmt: skip


def searches_affine_grid(name: str) -> bool:
    """Whether a target's affine grid is searched in the job, on activation moments, and published by it."""
    decoder = bench.DECODERS[bench.TARGETS[name].decoder]
    return decoder.affine and decoder.fixed_affine_sha256 is None


def needs_moments(targets: Sequence[str]) -> bool:
    return any(searches_affine_grid(name) for name in targets)


def serves_qat_master(targets: Sequence[str]) -> bool:
    return any(name in QAT_TARGETS for name in targets)


def require_targets(stage: str, targets: Sequence[str]) -> tuple[str, ...]:
    """The targets of a run: the smoke's default is the hybrid with an INT8 PLE. Raises ``ValueError`` on an
    unknown or repeated target, on an ``eval`` or ``pack`` run that names none and on targets of two masters."""
    chosen = tuple(targets) or ((SMOKE_TARGET,) if stage == "smoke" else ())
    if not chosen:
        raise ValueError(f"name what the {stage} run serves with --target: {list(TARGETS)}")
    unknown = [name for name in chosen if name not in (*TARGETS, *QAT_TARGETS)]
    if unknown or len(set(chosen)) != len(chosen):
        raise ValueError(f"each target once, from {[*TARGETS, *QAT_TARGETS]}: got {list(chosen)}")
    if serves_qat_master(chosen) and not all(name in QAT_TARGETS for name in chosen):
        raise ValueError(f"one run serves one master: {list(chosen)} name two")
    return chosen


def require_eval_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    """The request seeds of a run, each once and one of the frozen ones. Raises ``ValueError`` otherwise."""
    chosen = tuple(int(seed) for seed in seeds)
    if not chosen or len(set(chosen)) != len(chosen) or any(seed not in FROZEN_SEEDS for seed in chosen):
        raise ValueError(f"each request seed once, from {list(FROZEN_SEEDS)}: got {list(chosen)}")
    return chosen


def stage_parts(stage: str, bench_trials: bool = True) -> tuple[str, ...]:
    return tuple(part for part in STAGES[stage] if bench_trials or part != "bench")


def timeout_minutes(
    stage: str, targets: Sequence[str], *, collect: bool, bench_trials: bool = True, evals: int = 1
) -> int:
    """The job's time limit: the setup, the moments when it collects them, and every part of every target, the
    evaluation once per request seed."""
    parts = stage_parts(stage, bench_trials)
    per_target = sum(PART_MINUTES[part] * (evals if part == "eval" else 1) for part in parts)
    return SETUP_MINUTES + (MOMENTS_MINUTES if collect else 0) + per_target * len(targets)


def run_name(stage: str, targets: Sequence[str], run_tag: Optional[str] = None) -> str:
    """The bucket folder of a run under ``REMOTE_ROOT``. Raises ``ValueError`` on a tag that is not a plain name."""
    if run_tag is None:
        return "__".join([stage, *(name.removeprefix("conv_w4_") for name in targets)])
    if not run_tag.isidentifier():
        raise ValueError(f"--run-tag {run_tag!r} is not a plain name")
    return f"{stage}_{run_tag}"


def published_bytes(targets: Sequence[str], *, collect: bool) -> int:
    """What a run adds to the bucket's calibration folder: the moments it collects and, per affine decoder, BF16
    scales and int8 zero points of every group."""
    modules = bench.load_modules()
    affine = {
        bench.TARGETS[name].decoder: 3 * bench.theoretical_accounting(name, modules)["zero_point_elems"]
        for name in targets
        if searches_affine_grid(name)
    }
    return sum(affine.values()) + (MOMENTS_BYTES if collect else 0)


def validate_private_repo(repo_id: Optional[str]) -> Optional[str]:
    """Validate an optional ``owner/repo`` identifier for private packed-checkpoint persistence."""
    if repo_id is None:
        return None
    if not PRIVATE_REPO_RE.fullmatch(repo_id):
        raise ValueError(f"--persist-private-repo must be <owner>/<repo>, got {repo_id!r}")
    return repo_id


def sha256sums(folder: Path) -> dict[str, str]:
    """SHA-256 digest of every file directly inside ``folder`` (excluding ``SHA256SUMS`` itself)."""
    sums: dict[str, str] = {}
    for path in sorted(p for p in folder.iterdir() if p.is_file() and p.name != "SHA256SUMS"):
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
        sums[path.name] = digest.hexdigest()
    return sums


def persist_private_checkpoint(
    model_dir: Path,
    repo_id: str,
    record: dict[str, Any],
    *,
    commit_message: str = "Packed checkpoint (verified private persistence)",
) -> None:
    """Upload a verified packed checkpoint directory and its ``SHA256SUMS`` to a private HF model repository.

    Refuses any repository that is not strictly private; never creates or uploads to a public repository.
    """
    from huggingface_hub import HfApi  # noqa: PLC0415

    started = time.monotonic()
    try:
        validate_private_repo(repo_id)
        sums = sha256sums(model_dir)
        (model_dir / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sums.items()), encoding="utf-8")
        api = HfApi()
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        if not api.repo_info(repo_id, repo_type="model").private:
            raise RuntimeError(f"{repo_id} is not private: nothing uploaded")
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(model_dir),
            commit_message=commit_message,
        )
        record.update({"repo": repo_id, "private": True, "uploaded": True, "sha256sums": sums})
    except Exception as error:  # noqa: BLE001 - persistence failure is recorded without masking eval results
        record.update({"repo": repo_id, "uploaded": False, "error": f"{type(error).__name__}: {error}"[:1000]})
    record["seconds"] = round(time.monotonic() - started, 1)


def remove_verified_archived_bucket_master(
    spec: str,
    verified_master_sha256: str,
    record: dict[str, Any],
) -> bool:
    """Remove a Modal-archived redundant master from a private HF bucket ONLY when its SHA-256 matches the
    verified trained master. Fail-closed: returns False (without raising) so callers skip private-repo persistence
    rather than crossing the 95 GB account storage guard."""
    parts = spec.split(":")
    if len(parts) != 3 or not all(parts) or not re.fullmatch(r"[0-9a-f]{64}", parts[2]):
        record.update({"spec": spec, "removed": False, "error": "invalid spec; expected <bucket>:<remote_path>:<sha256>"})
        return False
    bucket, remote_path, expected_sha = parts[0], parts[1].lstrip("/"), parts[2]
    if verified_master_sha256 != expected_sha:
        record.update({
            "bucket": bucket, "remote_path": remote_path, "removed": False,
            "error": f"verified master sha {verified_master_sha256} != expected {expected_sha}",
        })
        return False
    uri = f"hf://buckets/{bucket}/{remote_path}"
    try:
        res = subprocess.run(["hf", "buckets", "rm", "-y", uri], capture_output=True, text=True, check=False)
        if res.returncode == 0:
            record.update({"bucket": bucket, "remote_path": remote_path, "sha256": expected_sha, "removed": True, "method": "hf_cli"})
            return True
        from huggingface_hub import HfApi  # noqa: PLC0415

        HfApi().batch_bucket_files(bucket, delete=[remote_path])
        record.update({"bucket": bucket, "remote_path": remote_path, "sha256": expected_sha, "removed": True, "method": "hf_api"})
        return True
    except Exception as error:  # noqa: BLE001
        record.update({"bucket": bucket, "remote_path": remote_path, "removed": False, "error": f"{type(error).__name__}: {error}"[:600]})
        return False


def job_bundle(
    stage: str,
    targets: Sequence[str],
    *,
    moments_sha256: Optional[str] = None,
    bench_trials: bool = True,
    run_tag: Optional[str] = None,
    eval_seeds: Sequence[int] = EVAL_SEEDS,
    persist_private_repo: Optional[str] = None,
    persist_dir: Optional[str] = None,
    remove_archived_bucket_master: Optional[str] = None,
    affine_params_sha256: Optional[str] = None,
    step0_sha256: Optional[str] = None,
) -> bundles.Bundle:
    """The job of one run. A run of other request seeds than the first is a confirmation run, under its own cap.
    Raises ``ValueError`` when ``moments_sha256`` is not a SHA-256 or no target reads it."""
    seeds = require_eval_seeds(eval_seeds)
    confirmation = seeds != EVAL_SEEDS
    persist_repo = validate_private_repo(persist_private_repo)
    if persist_repo is not None and len(targets) != 1:
        raise ValueError("--persist-private-repo requires exactly one target")
    if affine_params_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", affine_params_sha256):
        raise ValueError("--affine-params-sha256 must be a 64-character lowercase hex SHA-256")
    if step0_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", step0_sha256):
        raise ValueError("--step0-sha256 must be a 64-character lowercase hex SHA-256")
    affine = needs_moments(targets)
    if moments_sha256 is not None and (not affine or not re.fullmatch(r"[0-9a-f]{64}", moments_sha256)):
        raise ValueError("--moments-sha256 is the SHA-256 of the published moments, for a run with an affine target")
    collect = affine and moments_sha256 is None
    minutes = timeout_minutes(stage, targets, collect=collect, bench_trials=bench_trials, evals=len(seeds))
    mount = jobs.OUTPUT_MOUNT
    qat = serves_qat_master(targets)
    remote = f"{f'{QAT_REMOTE_ROOT}/deploy' if qat else REMOTE_ROOT}/{run_name(stage, targets, run_tag)}"
    train_remote = f"{QAT_REMOTE_ROOT if qat else control.REMOTE_ROOT}/train"
    shell = (
        f"python3 -u scripts/edgethink/h3_affine_23.py run-job --stage {stage} "
        + "".join(f"--target {name} " for name in targets)
        + f"--train-dir {mount}/{train_remote} --calibration-dir {mount}/{CALIBRATION_REMOTE} "
        f"--publish-dir {mount}/{remote} --budget-seconds {minutes * 60 - 120}"
        + ("" if bench_trials else " --no-bench")
        + (f" --moments-sha256 {moments_sha256}" if moments_sha256 else "")
        + ("".join(f" --eval-seed {seed}" for seed in seeds) if confirmation else "")
        + (f" --persist-private-repo {persist_repo}" if persist_repo else "")
        + (f" --persist-dir {persist_dir}" if persist_dir else "")
        + (f" --remove-archived-bucket-master {remove_archived_bucket_master}" if remove_archived_bucket_master else "")
        + (f" --affine-params-sha256 {affine_params_sha256}" if affine_params_sha256 else "")
        + (f" --step0-sha256 {step0_sha256}" if step0_sha256 else "")
    )
    return bundles.Bundle(
        name=f"edgethink-23c-{stage}", flavor=c3.FLAVOR, image=jobs.VLLM_IMAGE, timeout_minutes=minutes,
        remote=remote, cap_dollars=CONFIRMATION_CAP_DOLLARS if confirmation else HF_CAP_DOLLARS,
        staged_bytes=published_bytes(targets, collect=collect) + (PERSIST_EXPORT_BYTES if persist_dir else 0),
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"}, shell=shell,
    )  # fmt: skip


def job_uploads(
    *,
    collect: bool,
    eval_seeds: Sequence[int] = EVAL_SEEDS,
    calibration_rows: Optional[Path] = None,
    stage: str = "smoke",
) -> dict[str, Path]:
    """Inputs uploaded to the job's ``_inputs/`` folder.

    In ``stage == "pack"`` (calibration/packing/cryptographic verification/export only), no evaluation or probe
    artifacts from ``logs/22f/`` or ``artifacts/generation/`` are required; only the SHA-256-verified calibration
    rows are uploaded when ``collect`` is True. In ``smoke`` and ``eval`` stages, the frozen queues, serving
    prompts, sanity prompts, and stock BF16 parity reference are uploaded as before."""
    parts = STAGES[stage]
    needs_serve = any(part in parts for part in ("probe", "eval", "bench"))
    uploads: dict[str, Path] = {}
    if needs_serve:
        uploads = {**control.deploy_uploads(), "stock_bf16_parity.json": STOCK_PARITY}
        labels = [f"seed{seed}" for seed in require_eval_seeds(eval_seeds)]
        frozen = bench.frozen_inputs(labels)
        uploads |= {f"requests_{label}.jsonl": frozen[f"requests_{label}.jsonl"] for label in labels}
    if collect:
        cal_path = Path(calibration_rows) if calibration_rows is not None else CALIBRATION_ROWS
        c1.verify_sha256(cal_path, pregate.EXPECTED_CALIB_ROWS_SHA256, "the activation calibration rows")
        uploads["calibration_rows.jsonl"] = cal_path
    return uploads


def preflight_config(name: str) -> dict[str, Any]:
    """What ``h3_affine_vllm_preflight.py`` reads inside the vLLM image: the target's ``quantization_config`` and,
    for one served module of each kind, its unfused members and the scheme and kernel it must resolve to."""
    modules = bench.load_modules()
    b1_spec = bench.load_b1_spec()
    target = bench.TARGETS[name]
    decoder = bench.DECODERS[target.decoder]
    quantization = bench.build_quantization_config(name, modules, b1_spec=b1_spec)
    by_path = {str(module["path"]): module for module in modules}
    layer = "model.language_model.layers.0"
    probes = []
    for served, members in SERVED_MEMBERS.items():
        paths = [f"{layer}.{member}" for member in members]
        rule = bench.DECODERS[bench.layer_decoder(target.decoder, paths[0])]
        probes.append({
            "label": served,
            "members": paths,
            "vllm_class": VLLM_CLASSES[served],
            "in_features": int(by_path[paths[0]]["weight_shape"][1]),
            "out_features": sum(int(by_path[path]["weight_shape"][0]) for path in paths),
            "expected": {
                "groups": sorted({group for path in paths for group in bench.claiming_groups(quantization, path)}),
                "num_bits": bench.grid_bits(target.decoder, paths[0], b1_spec),
                "symmetric": not rule.affine,
                "group_size": rule.group_size,
                "strategy": "group",
                "kernel": decoder.kernels[served],
            },
        })  # fmt: skip
    ple_weights = c3.PLE_SCHEME_SPECS[target.ple]["weights"]
    probes.append({
        "label": "embed_tokens_per_layer",
        "members": [ple.PLE_MODULE_PATH],
        "vllm_class": "VocabParallelEmbedding",
        "expected": {
            "groups": bench.claiming_groups(
                quantization, ple.PLE_MODULE_PATH, str(by_path[ple.PLE_MODULE_PATH]["class_name"])
            ),
            **{key: ple_weights[key] for key in ("num_bits", "symmetric", "group_size", "strategy")},
            "method": "CompressedTensorsEmbeddingWNA16Int",
        },
    })  # fmt: skip
    return {
        "target": name,
        "quantization_config": quantization,
        "packed_modules_mapping": {
            served: [member.rsplit(".", 1)[-1] for member in members]
            for served, members in SERVED_MEMBERS.items()
            if len(members) > 1
        },
        "probes": probes,
        "decoder_paths": [str(module["path"]) for module in modules if module["quantized"]],
        "expected_kernel_histogram": bench.expected_kernel_histogram(target.decoder),
    }


# ---------------------------------------------------------------------------
# Inside the job
# ---------------------------------------------------------------------------


def publish_once(local: Path, published: Path) -> dict[str, Any]:
    """Copy ``local`` to ``published`` unless a file is there, and say whether the two are the same bytes."""
    digest = c1.file_sha256(local)
    record = {"file": str(published), "bytes": local.stat().st_size, "sha256": digest}
    if published.exists():
        return {**record, "already_published": True, "identical_to_published": c1.file_sha256(published) == digest}
    published.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local, published)
    return {**record, "already_published": False, "identical_to_published": True}


def fetch_published_moments(calibration: Path, work: Path, expected_sha256: Optional[str]) -> Optional[Path]:
    """The published moments, copied to the job's disk, when ``expected_sha256`` names them; else ``None``.

    Raises ``RuntimeError`` when moments are published and the run was not told to read them: two collections
    would put the targets on two calibrations. Raises ``ValueError`` when the file is not the named one.
    """
    published = calibration / MOMENTS_FILE
    if expected_sha256 is None:
        if published.exists():
            raise RuntimeError(f"{published} exists: name its SHA-256 with --moments-sha256 to quantize with it")
        return None
    work.mkdir(parents=True, exist_ok=True)
    local = work / MOMENTS_FILE
    shutil.copy2(published, local)
    c1.verify_sha256(local, expected_sha256, "the conventional-W4 activation moments")
    return local


def collect_moments(source: Path, rows: Path, calibration: Path, work: Path, out: Path) -> tuple[Path, dict[str, Any]]:
    """Collect the moments of the model in ``source`` on ``rows`` as #21B2 did for Arm B-350, and publish them.

    Raises ``ValueError`` when ``rows`` are not the pinned calibration rows and ``RuntimeError`` when the
    collection fails.
    """
    c1.verify_sha256(rows, pregate.EXPECTED_CALIB_ROWS_SHA256, "the activation calibration rows")
    child = c3._child(
        [sys.executable, "-u", str(SCRIPTS / "activation_moments.py"), "--model", str(source), "--rows", str(rows),
         "--out", str(work / "moments")],
        out / "moments.log",
        MOMENTS_TIMEOUT_SECONDS,
    )  # fmt: skip
    described_file = work / "moments" / "moments_report.json"
    if child["returncode"] != 0 or not described_file.exists():
        raise RuntimeError(f"the moments collection exited with {child['returncode']}: {child['tail'][-3:]}")
    described = json.loads(described_file.read_text(encoding="utf-8"))
    shutil.copy2(described_file, out / "moments_report.json")
    local = work / "moments" / activation_moments.MOMENTS_NAME
    published = publish_once(local, calibration / MOMENTS_FILE)
    kept = ("rows", "positions", "rows_sha256", "layers", "load_seconds", "forward_seconds")
    return local, {"reused": False, **published, **{key: described[key] for key in kept}}


def check_reference(
    model_dir: Path,
    *,
    name: str,
    source: Path,
    moments: Optional[Path],
    trained_snap_sha256: str,
    calibration: Path,
    work: Path,
    out: Path,
    record: dict[str, Any],
    remaining: Callable[[], float],
    publish: Callable[[], None],
) -> Optional[str]:
    """The implementation-parity gate of one packed target; a verdict when it does not pass, else ``None``.

    The affine parameters of the reference are published once per decoder: a later run whose parameters differ
    from the published ones fails, since its grid is not the one the earlier target was served on.
    """
    if remaining() < bench.PART_RESERVE_SECONDS["parity"]:
        return "SKIPPED_BUDGET"
    decoder = bench.TARGETS[name].decoder
    reference_json = out / f"{name}_reference.json"
    params = work / f"affine_params_{decoder}.safetensors"
    command = [
        sys.executable, "-u", str(SCRIPTS / "deploy_bench_22f.py"), "verify-reference", "--config", name,
        "--model", str(model_dir), "--source", str(source), "--trained-snap-sha256", trained_snap_sha256,
        "--affine-params-out", str(params), "--out", str(reference_json),
    ]  # fmt: skip
    if bench.DECODERS[decoder].affine:
        command += ["--moments", str(moments)]
    child = c3._child(command, out / f"{name}_reference.log", REFERENCE_TIMEOUT_SECONDS)
    body = json.loads(reference_json.read_text(encoding="utf-8")) if reference_json.exists() else {}
    record["reference"] = {**body, "child": child}
    passed = child["returncode"] == 0 and body.get("passed") is True
    if passed and body.get("affine_params"):
        record["reference"]["affine_params_published"] = publish_once(params, calibration / params.name)
    params.unlink(missing_ok=True)
    publish()
    if not passed:
        return "FAILED_AT_REFERENCE"
    if not record["reference"].get("affine_params_published", {}).get("identical_to_published", True):
        return "AFFINE_PARAMS_DIFFER_FROM_PUBLISHED"
    return None


def check_trained_digest(
    model_dir: Path,
    *,
    name: str,
    affine_params: Path,
    trained_snap_sha256: str,
    out: Path,
    record: dict[str, Any],
    remaining: Callable[[], float],
    publish: Callable[[], None],
    affine_params_sha256: Optional[str] = None,
    step0_sha256: Optional[str] = None,
) -> Optional[str]:
    """The gate of one packed target of the QAT master; a verdict when it does not pass, else ``None``.

    The packed decoder must dequantize to the digest the training job ended on, with gate/up on the published
    scales and zero points byte for byte (``deploy_bench_22f.py verify-packed``).
    """
    if remaining() < bench.PART_RESERVE_SECONDS["parity"]:
        return "SKIPPED_BUDGET"
    reference_json = out / f"{name}_reference.json"
    command = [
        sys.executable, "-u", str(SCRIPTS / "deploy_bench_22f.py"), "verify-packed", "--config", name,
        "--model", str(model_dir), "--affine-params", str(affine_params),
        "--expected-decoder-sha256", trained_snap_sha256, "--out", str(reference_json),
    ]  # fmt: skip
    if affine_params_sha256:
        command += ["--affine-params-sha256", affine_params_sha256]
    if step0_sha256:
        command += ["--step0-sha256", step0_sha256]
    child = c3._child(command, out / f"{name}_reference.log", REFERENCE_TIMEOUT_SECONDS)
    body = json.loads(reference_json.read_text(encoding="utf-8")) if reference_json.exists() else {}
    record["reference"] = {**body, "child": child}
    publish()
    return None if child["returncode"] == 0 and body.get("passed") is True else "FAILED_AT_REFERENCE"


def evidence(record: Mapping[str, Any], moments: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """What identifies a served target afterwards, each value measured in the job from the files it wrote."""
    pack, reference, gate = (record.get(part) or {} for part in ("pack", "reference", "gate"))
    affine = reference.get("affine_params") or {}
    return {
        "serialized_checkpoint_bytes": pack.get("serialized_checkpoint_bytes"),
        "model_safetensors_sha256": reference.get("model_safetensors_sha256"),
        "reference_decoder_linear_sha256": (
            reference.get("reference_decoder_linear_sha256") or reference.get("expected_decoder_linear_sha256")
        ),
        "numerical_decoder_bpw": pack.get("numerical_decoder_bpw"),
        "physical_decoder_bpw": pack.get("physical_decoder_bpw"),
        "moments_sha256": (moments or {}).get("sha256") if affine else None,
        "affine_params_sha256": affine.get("sha256"),
        "affine_params_bytes": affine.get("bytes"),
        "resident_weights_gib": gate.get("weights_gib"),
        "decoder_kernels": gate.get("decoder_kernels"),
    }


def run_job(args: argparse.Namespace) -> int:
    """Inside the ``rtx-pro-6000`` job: verify and overlay the master, settle the moments, then run every target
    through its parts, publishing ``report.json`` after each."""
    started = time.monotonic()
    work, out, io_dir = Path(WORK), Path(WORK) / "out", Path(bundles.IO_DIR)
    publish_dir, calibration = Path(args.publish_dir), Path(args.calibration_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = require_targets(args.stage, args.target)
    parts = stage_parts(args.stage, not args.no_bench)
    report: dict[str, Any] = {
        "stage": f"wave_c_{args.stage}", "targets": list(targets), "parts": list(parts),
        "budget_seconds": args.budget_seconds, "steps": [], "evidence": {}, "passed": False,
    }  # fmt: skip

    def remaining() -> float:
        return float(args.budget_seconds) - (time.monotonic() - started)

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)

    try:
        affine = needs_moments(targets)
        moments = fetch_published_moments(calibration, work, args.moments_sha256) if affine else None
        source, trained = control.overlay_source(Path(args.train_dir), work)
        report["master"] = {**trained["decoder_master"], "verified": True,
                            "trained_snap_sha256": trained["final_snap_sha256"]}  # fmt: skip
        qat = serves_qat_master(targets)
        if qat:
            report["master"] |= {key: trained.get(key) for key in ("final_step", "stopped_by_gate")}
            shutil.copy2(calibration / AFFINE_PARAMS_FILE, work / AFFINE_PARAMS_FILE)
        if moments is not None:
            report["moments"] = {"reused": True, "file": str(calibration / MOMENTS_FILE),
                                 "bytes": moments.stat().st_size, "sha256": args.moments_sha256}  # fmt: skip
        elif affine:
            cal_rows_path = (
                Path(args.calibration_rows)
                if getattr(args, "calibration_rows", None) is not None
                else io_dir / "calibration_rows.jsonl"
            )
            moments, report["moments"] = collect_moments(source, cal_rows_path, calibration, work, out)
        publish()
        needs_serve = any(part in parts for part in ("probe", "eval", "bench"))
        labels = tuple(f"seed{seed}" for seed in require_eval_seeds(args.eval_seed or EVAL_SEEDS)) if needs_serve else ()
        affine_override = getattr(args, "affine_params_sha256", None)
        step0_override = getattr(args, "step0_sha256", None)
        plan = {
            "moments": None if moments is None else str(moments),
            "affine_params": str(work / AFFINE_PARAMS_FILE) if qat else None,
            "affine_params_sha256": affine_override,
            "step0_sha256": step0_override,
            "requests": {label: str(io_dir / f"requests_{label}.jsonl") for label in labels},
            "serving": {"plain": str(io_dir / "serving_requests.jsonl")} if needs_serve else {},
            "sanity": json.loads((io_dir / "sanity.json").read_text(encoding="utf-8")) if needs_serve else {},
            "concurrency": bench.EVAL_CONCURRENCY,
        }
        prompts_file = (
            c3._prepare_prompts_bundle(io_dir / "requests_seed0.jsonl", out)
            if needs_serve
            else out / "unused_prompts.json"
        )
        sources = {bench.H3_QAT_MASTER if qat else bench.CONV_W4_MASTER: source}
        for name in targets:
            step = dataclasses.asdict(bench.Step(
                name, probe="probe" in parts, evals=labels if "eval" in parts else (),
                bench="plain" if "bench" in parts else None,
                parity_refs=((bench.TARGETS[name].parity_key, str(io_dir / "stock_bf16_parity.json")),)
                if "probe" in parts
                else (),
            ))  # fmt: skip
            record: dict[str, Any] = {"target": name, "step": step}
            report["steps"].append(record)
            gate = functools.partial(
                check_reference, name=name, source=source, moments=moments,
                trained_snap_sha256=trained["final_snap_sha256"], calibration=calibration, work=work, out=out,
                record=record, remaining=remaining, publish=publish,
            )  # fmt: skip
            if qat:
                gate = functools.partial(
                    check_trained_digest, name=name, affine_params=work / AFFINE_PARAMS_FILE,
                    trained_snap_sha256=trained["final_snap_sha256"], out=out, record=record, remaining=remaining,
                    publish=publish, affine_params_sha256=affine_override, step0_sha256=step0_override,
                )  # fmt: skip
            persist_repo = validate_private_repo(getattr(args, "persist_private_repo", None))
            persist_dir_raw = getattr(args, "persist_dir", None)
            remove_master_spec = getattr(args, "remove_archived_bucket_master", None)
            uploader_holder: list[threading.Thread] = []

            def after_pack_hook(model_dir: Path, _gate: Callable[[Path], Optional[str]] = gate, _name: str = name,
                                _record: dict[str, Any] = record) -> Optional[str]:
                verdict = _gate(model_dir)
                if verdict is not None:
                    return verdict
                if persist_dir_raw:
                    dest = Path(persist_dir_raw) / _name
                    if dest.exists():
                        shutil.rmtree(dest)
                    shutil.copytree(model_dir, dest)
                    _record["persisted_dir"] = str(dest)
                    publish()
                if remove_master_spec:
                    _record["bucket_master_removal"] = {}
                    removed = remove_verified_archived_bucket_master(
                        remove_master_spec, str(report["master"].get("sha256") or ""), _record["bucket_master_removal"]
                    )
                    publish()
                    if not removed:
                        _record["private_repo"] = {
                            "repo": persist_repo, "uploaded": False,
                            "error": "skipped private repo persistence because archived bucket master removal failed (95 GB guard)",
                        }
                        publish()
                        return None
                if persist_repo is not None:
                    _record["private_repo"] = {"repo": persist_repo, "private": True}
                    thread = threading.Thread(
                        target=persist_private_checkpoint,
                        args=(model_dir, persist_repo, _record["private_repo"]),
                        kwargs={"commit_message": f"{_name} verified packed checkpoint"},
                        daemon=True,
                    )
                    uploader_holder.append(thread)
                    thread.start()
                    publish()
                return None

            def before_cleanup_hook(_model_dir: Path, _record: dict[str, Any] = record) -> None:
                if uploader_holder:
                    thread = uploader_holder[0]
                    thread.join(timeout=max(0.0, min(UPLOAD_JOIN_SECONDS, remaining())))
                    _record.setdefault("private_repo", {})["finished"] = not thread.is_alive()
                    publish()

            record["verdict"] = bench._run_step(
                step, plan, record, work=work, out=out, sources=sources, prompts_file=prompts_file,
                remaining=remaining, publish=publish, after_pack=after_pack_hook,
                before_cleanup=before_cleanup_hook if persist_repo is not None else None,
            )  # fmt: skip
            report["evidence"][name] = evidence(record, report.get("moments"))
            publish()
        report["passed"] = all(record["verdict"] == "COMPLETED" for record in report["steps"])
    except Exception as error:  # noqa: BLE001 - the record must say why the job stopped
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
        report["traceback"] = traceback.format_exc()[-2000:]
    finally:
        for scratch in ("source", "stock", "moments"):
            shutil.rmtree(work / scratch, ignore_errors=True)
        (work / AFFINE_PARAMS_FILE).unlink(missing_ok=True)
        publish()
    print(json.dumps({key: report.get(key) for key in ("stage", "passed", "error", "evidence")}, indent=2), flush=True)
    return 0 if report["passed"] else 1


# ---------------------------------------------------------------------------
# Workstation
# ---------------------------------------------------------------------------


def submit(args: argparse.Namespace) -> int:
    try:
        targets = require_targets(args.stage, args.target)
        bundle = job_bundle(
            args.stage, targets, moments_sha256=args.moments_sha256, bench_trials=not args.no_bench,
            run_tag=args.run_tag, eval_seeds=args.eval_seed or EVAL_SEEDS,
            persist_private_repo=args.persist_private_repo,
            persist_dir=getattr(args, "persist_dir", None),
            remove_archived_bucket_master=getattr(args, "remove_archived_bucket_master", None),
            affine_params_sha256=getattr(args, "affine_params_sha256", None),
            step0_sha256=getattr(args, "step0_sha256", None),
        )  # fmt: skip
        collect = needs_moments(targets) and args.moments_sha256 is None
        results = ("report.json", *(f"{name}_{part}.json" for name in targets for part in ("pack", "reference")))
        cal_rows_arg = getattr(args, "calibration_rows", None)
        upload_kwargs: dict[str, Any] = {"collect": collect, "eval_seeds": args.eval_seed or EVAL_SEEDS}
        if args.stage == "pack":
            upload_kwargs["stage"] = "pack"
        if cal_rows_arg is not None:
            upload_kwargs["calibration_rows"] = cal_rows_arg
        record = bundles.launch(
            bundle, args.bucket,
            job_uploads(**upload_kwargs),
            submit=args.submit, wait=args.wait,
            spent_dollars=args.spent_dollars, results=results,
            out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )  # fmt: skip
    except (ValueError, RuntimeError, OSError) as error:
        print(f"stopped: {error}")
        return 2
    parts = stage_parts(args.stage, not args.no_bench)
    print(json.dumps({**record, "targets": list(targets), "parts": list(parts),
                      "collects_moments": collect}, indent=2, default=str))  # fmt: skip
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    exporting = commands.add_parser("export-config", help="write what the CPU preflight reads in the vLLM image")
    exporting.add_argument("--target", default=SMOKE_TARGET, choices=TARGETS)
    exporting.add_argument("--out", type=Path, required=True)
    exporting.add_argument("--base64", action="store_true", help="base64 of the gzipped JSON, for an env var")
    submitting = commands.add_parser("submit", help="print a run (dry run) or upload its inputs and submit it")
    submitting.add_argument("--bucket", required=True)
    submitting.add_argument("--submit", action="store_true")
    submitting.add_argument("--wait", action="store_true")
    submitting.add_argument("--spent-dollars", type=float, default=0.0, help="HF dollars Wave C already spent")
    submitting.add_argument("--run-tag", default=None, help="a plain name for the run's bucket folder")
    running = commands.add_parser("run-job", help="inside the rtx-pro-6000 job")
    running.add_argument("--train-dir", required=True)
    running.add_argument("--calibration-dir", required=True)
    running.add_argument("--publish-dir", required=True)
    running.add_argument("--budget-seconds", type=float, required=True)
    running.add_argument("--calibration-rows", type=Path, default=None, help="optional path to tokenized calibration_rows.jsonl (default: /tmp/bundle_io/calibration_rows.jsonl)")
    for command in (submitting, running):
        command.add_argument("--stage", required=True, choices=sorted(STAGES))
        command.add_argument(
            "--target", action="append", default=[], choices=(*TARGETS, *QAT_TARGETS), help="repeat per target"
        )
        command.add_argument("--moments-sha256", default=None, help="read the published moments of this SHA-256")
        command.add_argument("--no-bench", action="store_true", help="eval stage without the serving trials")
        command.add_argument(
            "--eval-seed", action="append", type=int, default=[], help="a frozen request seed; repeat (default 0)"
        )
        command.add_argument(
            "--persist-private-repo",
            default=None,
            help="optional private HF model repo (<owner>/<repo>) to persist the verified packed checkpoint + SHA256SUMS",
        )
        command.add_argument(
            "--persist-dir",
            default=None,
            help="optional directory (e.g. under /outputs/h3_qat_23/export) to persist the verified packed checkpoint",
        )
        command.add_argument(
            "--remove-archived-bucket-master",
            default=None,
            help="optional <bucket>:<remote_path>:<sha256> to remove Modal-archived bucket master after verify-packed and before private repo upload",
        )
        command.add_argument(
            "--affine-params-sha256",
            default=None,
            help="override Stage-2 affine params SHA-256 for fresh Stage-4 packing/verification",
        )
        command.add_argument(
            "--step0-sha256",
            default=None,
            help="override Stage-2 step-0 snapped decoder SHA-256 for fresh Stage-4 packing/verification",
        )
    submitting.add_argument(
        "--calibration-rows",
        type=Path,
        default=None,
        help="optional path to tokenized calibration_rows.jsonl for Stage-2 moment collection",
    )
    args = parser.parse_args(argv)
    if args.command == "export-config":
        text = json.dumps(preflight_config(args.target), indent=2) + "\n"
        if args.base64:
            text = base64.b64encode(gzip.compress(text.encode("utf-8"), mtime=0)).decode("ascii")
        args.out.write_text(text, encoding="utf-8", newline="\n")
        print(f"{args.target}: {args.out} ({args.out.stat().st_size} bytes)")
        return 0
    return submit(args) if args.command == "submit" else run_job(args)


if __name__ == "__main__":
    sys.exit(main())
