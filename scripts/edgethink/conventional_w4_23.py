"""Conventional W4 control: shortest-natural SFT from stock Gemma 4 E4B on the plain symmetric W4 g=64 grid, then
W4 Marlin + INT8 PLE deployment and the frozen 710-prompt evaluation.

    python scripts/edgethink/conventional_w4_23.py submit --stage train --bucket <user>/<bucket>            # dry run
    python scripts/edgethink/conventional_w4_23.py submit --stage train --bucket <user>/<bucket> --submit --wait
    python scripts/edgethink/conventional_w4_23.py submit --stage deploy --bucket <user>/<bucket> --submit --wait

Two Hugging Face jobs. ``train`` (``h200``, Halo's Hopper image) runs Halo's own SFT script through
``train_sft``'s patches, with the decoder linears on the grid of
``configs/edgethink/exploratory/conventional_w4_g64.json``; before the first step the wrapped stock model must snap
to the digest #22F's ``stock_w4`` pack served. It stages only the 258 trained decoder master weights. ``deploy``
(``rtx-pro-6000``, the vLLM image) lays them over the stock snapshot and reuses #22F's ``stock_w4_marlin_ple_int8``
pack, evaluation and serving benchmark unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import launcher_common as common  # noqa: E402
import train_sft  # noqa: E402

RECIPE = "configs/edgethink/controls/sft_stock_w4_23_shortest_natural.yaml"
QUANTIZER_FILE = "configs/edgethink/exploratory/conventional_w4_g64.json"
MODULE_MANIFEST = "manifests/gemma4_module_manifest.json"
DATASET = REPO_ROOT / "artifacts" / "sft_efficiency_20a" / "shortest_natural_sft" / "dataset"
LOG_DIR_22F = REPO_ROOT / "logs" / "22f"
GENERATION_DIR = REPO_ROOT / "artifacts" / "generation"
DEPLOY_TARGET = "stock_w4_marlin_ple_int8"
REMOTE_ROOT = "conv_w4_23"
DECODER_MASTER = "decoder_master.safetensors"
WORK = "/tmp/conv_w4"
HF_CAP_DOLLARS = 7.00
TRAIN_TIMEOUT_MINUTES = 55
DEPLOY_TIMEOUT_MINUTES = 45
DECODER_MASTER_BYTES = int(7.9e9)  # 3,890,216,960 BF16 weights
MATCHED = {
    "matched_to_the_uniform_w3_arms": [
        "the training rows and held-out rows (shortest_natural_sft), the completion-only loss and the masked "
        "assistant header",
        "the optimizer, schedule and seed of the Prompt 21A shortest-natural recipe",
        "the frozen 710-prompt seed-0 queue, the serving benchmark and the INT8 PLE deployment",
    ],
    "not_matched": [
        "the start: stock Gemma 4 E4B, where the W3 arms start from a checkpoint with earlier quantized training "
        "(Pilot B1 step 600 and what followed)",
        "the grid: symmetric W4 g=64 with live absmax scales, where the W3 arms hold a fixed affine W3 g=32 grid",
        "the provider and GPU of training (one HF H200 against Modal H200)",
    ],
    "reading": "a Pareto point for a conventional recipe at 4 bits, not an isolated effect of the bit width: "
    "lineage and grid change together with it",
}


def run_training(
    halo: Mapping[str, Any],
    plan: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    module: Any = None,
    enable_attn: Optional[Callable[[], Any]] = None,
    smoke_metrics: Optional[Path] = None,
    stop_at_step: Optional[int] = None,
    apply: Optional[Callable[..., Any]] = None,
    verify_snap: Optional[Callable[..., str]] = None,
) -> dict[str, Any]:
    """Halo's SFT script on a fresh stock model moved to ``spec``'s grid; returns the run's state.

    ``train_sft.run_halo_script`` with one difference: the loader is ``launcher_common.exploratory_loader`` on a
    fresh start, which raises unless the wrapped stock weights snap to ``spec``'s reference digest. ``module``,
    ``enable_attn``, ``apply`` and ``verify_snap`` are stand-ins for tests.
    """
    state: dict[str, Any] = {}
    common.enable_per_tower_attention(state, enable_attn)
    script = plan["halo_script"]
    if module is None:
        module = common.load_script_module(common.halo_script(script), "edgethink_halo_sft_conventional_w4")
    sidecar = (Path(plan["output_dir"]), {"stage": plan["stage"], "exploratory": spec["name"]})
    staged = common.staged_runner(state, stop_at_step)
    recorder = common.smoke_recorder(Path(smoke_metrics), state) if smoke_metrics is not None else None
    masking: dict[str, Any] = {}
    patches = {
        "load_policy_model": lambda original: common.exploratory_loader(
            common.wrapping_loader(original, plan["quantizer"], state), spec, state, sidecar,
            apply=apply, verify_snap=verify_snap,
        ),
        "run_trainer": lambda original: recorder(staged(original)) if recorder else staged(original),
        "_flat_text_collator": lambda original: train_sft.header_masking_sft_collator(original, masking),
    }  # fmt: skip
    common.run_patched_script(module, [str(common.write_halo_config(halo))], patches, script_name=script)
    if "collator" not in masking:
        raise RuntimeError(f"{script} never called _flat_text_collator: the assistant header was not masked")
    state["header_masking_stats"] = dict(masking["collator"].stats)
    return state


def decoder_weight_keys(manifest: Path = REPO_ROOT / MODULE_MANIFEST) -> list[str]:
    """The state-dict key of every quantized decoder linear's weight, from the module manifest."""
    modules = json.loads(manifest.read_text(encoding="utf-8"))["modules"]
    return [f"{module['path']}.weight" for module in modules if module["quantized"]]


def decoder_masters(tensors: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    """The decoder master weights of a trained checkpoint. Raises ``ValueError`` when one is missing."""
    missing = [key for key in keys if key not in tensors]
    if missing:
        raise ValueError(f"{len(missing)} decoder weights are not in the checkpoint, e.g. {missing[:3]}")
    return {key: tensors[key] for key in keys}


def require_frozen_rest(
    tensors: Mapping[str, Any], stock: Mapping[str, Any], keys: Sequence[str], same: Callable[[Any, Any], bool]
) -> int:
    """How many tensors outside ``keys`` the checkpoint shares, unchanged, with the stock model.

    Raises ``ValueError`` when the checkpoint holds a tensor outside ``keys`` that the stock model lacks or holds
    differently: the stock snapshot under the staged decoder would then not be the trained model.
    """
    wanted = set(keys)
    rest = [key for key in tensors if key not in wanted]
    changed = sorted(key for key in rest if key not in stock or not same(tensors[key], stock[key]))
    if changed:
        raise ValueError(
            f"{len(changed)} tensors outside the decoder linears are not the stock ones, e.g. {changed[:3]}: "
            "the decoder alone is not the trained model"
        )
    return len(rest)


def overlay_tensors(stock: Mapping[str, Any], decoder: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    """``stock`` with exactly ``keys`` replaced from ``decoder``. Raises ``ValueError`` on any other set of keys
    or on a changed shape or dtype."""
    if sorted(decoder) != sorted(keys):
        raise ValueError(f"the staged file holds {len(decoder)} tensors, expected the {len(keys)} decoder weights")
    for key in keys:
        if key not in stock or stock[key].shape != decoder[key].shape or stock[key].dtype != decoder[key].dtype:
            raise ValueError(f"{key}: not a stock tensor of the same shape and dtype")
    return {**stock, **{key: decoder[key] for key in keys}}


def _load_safetensors(directory: Path) -> dict[str, Any]:
    from safetensors import safe_open  # noqa: PLC0415

    tensors: dict[str, Any] = {}
    for weights in sorted(directory.glob("*.safetensors")):
        with safe_open(str(weights), framework="pt") as handle:
            tensors.update({key: handle.get_tensor(key) for key in handle.keys()})  # noqa: SIM118 - not a mapping
    return tensors


def _same_bytes(left: Any, right: Any) -> bool:
    import torch  # noqa: PLC0415

    return left.dtype == right.dtype and left.shape == right.shape and bool(torch.equal(left, right))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def train_job(args: argparse.Namespace) -> int:
    """Inside the ``h200`` job: download stock, train, check and stage the decoder masters, publish the record."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    from quantization.fixed_clip import load_exploratory_quantizer, wrapped_snap_sha256  # noqa: PLC0415

    started = time.monotonic()
    work, publish = Path(WORK), Path(args.publish_dir)
    publish.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"stage": "conventional_w4_train", "matched": MATCHED, "passed": False}
    try:
        stock = Path(snapshot_download(jobs.MODEL_ID, revision=jobs.MODEL_REVISION, local_dir=str(work / "stock")))
        halo, edge = common.load_recipe(REPO_ROOT / RECIPE)
        common.apply_sets(halo, [f"model_name_or_path={stock}", f"dataset=[{args.dataset}]",
                                 f"output_dir={work / 'run'}", *args.set])  # fmt: skip
        plan = train_sft.validate_sft_recipe(halo, edge)
        spec = load_exploratory_quantizer(REPO_ROOT / QUANTIZER_FILE)
        state = run_training(halo, plan, spec, smoke_metrics=work / "trainer_metrics.json",
                             stop_at_step=args.stop_at_step)  # fmt: skip
        report |= {key: state.get(key) for key in (
            "step0_snap_sha256", "final_step", "final_checkpoint", "stopped_at_step", "aborted",
            "header_masking_stats", "sidecar",
        )}  # fmt: skip
        report["final_snap_sha256"] = wrapped_snap_sha256(state["model"], "cuda:0")
        if state.get("aborted") or not state.get("final_checkpoint"):
            raise RuntimeError(f"training ended without a final checkpoint: {state.get('aborted')}")
        checkpoint, keys = _load_safetensors(Path(state["final_checkpoint"])), decoder_weight_keys()
        decoder = decoder_masters(checkpoint, keys)
        save_file(decoder, str(work / DECODER_MASTER), metadata={"format": "pt"})
        shutil.copy2(work / DECODER_MASTER, publish / DECODER_MASTER)
        report["decoder_master"] = {
            "file": DECODER_MASTER, "tensors": len(decoder), "bytes": (work / DECODER_MASTER).stat().st_size,
            "sha256": _file_sha256(work / DECODER_MASTER),
        }  # fmt: skip
        # Staged first: a failed check below then costs a diagnosis, not the trained weights.
        report["frozen_tensors_equal_to_stock"] = require_frozen_rest(
            checkpoint, _load_safetensors(stock), keys, _same_bytes
        )
        report["passed"] = True
    except Exception as error:  # noqa: BLE001 - the record must say why the job stopped
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
    finally:
        report["seconds"] = round(time.monotonic() - started, 1)
        metrics = work / "trainer_metrics.json"
        if metrics.exists():
            shutil.copy2(metrics, publish / metrics.name)
        (publish / "train_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "matched"}, indent=2, default=str), flush=True)
    return 0 if report["passed"] else 1


def overlay_source(train_dir: Path, work: Path) -> tuple[Path, dict[str, Any]]:
    """The stock snapshot under the staged decoder master, written to ``work/source``, and the training record.

    Raises ``RuntimeError``, before anything is downloaded, when that record does not say it passed or the staged
    file is not the one the training job hashed.
    """
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    trained = json.loads((train_dir / "train_report.json").read_text(encoding="utf-8"))
    if not trained.get("passed"):
        raise RuntimeError("the training job's record does not say it passed")
    staged = train_dir / DECODER_MASTER
    if _file_sha256(staged) != trained["decoder_master"]["sha256"]:
        raise RuntimeError(f"{staged} is not the file the training job hashed")
    stock = Path(snapshot_download(jobs.MODEL_ID, revision=jobs.MODEL_REVISION, local_dir=str(work / "stock")))
    source = work / "source"
    source.mkdir(parents=True, exist_ok=True)
    merged = overlay_tensors(_load_safetensors(stock), load_file(str(staged)), decoder_weight_keys())
    save_file(merged, str(source / "model.safetensors"), metadata={"format": "pt"})
    for extra in stock.iterdir():
        if extra.is_file() and extra.suffix != ".safetensors":
            shutil.copy2(extra, source / extra.name)
    return source, trained


def deploy_job(args: argparse.Namespace) -> int:
    """Inside the ``rtx-pro-6000`` job: overlay, pack, check the served digest, evaluate and benchmark."""
    import combined_deploy_21c3 as c3  # noqa: PLC0415
    import deploy_bench_22f as bench  # noqa: PLC0415

    started = time.monotonic()
    work, out, publish, io_dir = Path(WORK), Path(WORK) / "out", Path(args.publish_dir), Path(bundles.IO_DIR)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"stage": "conventional_w4_deploy", "target": DEPLOY_TARGET, "passed": False}

    def save() -> None:
        report["seconds"] = round(time.monotonic() - started, 1)
        (out / "deploy_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish)

    try:
        source, trained = overlay_source(Path(args.train_dir), work)
        model_dir, pack_json = work / DEPLOY_TARGET, out / "pack.json"
        packed = subprocess.run(
            [sys.executable, "-u", str(SCRIPTS / "deploy_bench_22f.py"), "pack", "--config", DEPLOY_TARGET,
             "--source", str(source), "--out-dir", str(model_dir), "--out", str(pack_json)],
            check=False,
        )  # fmt: skip
        if packed.returncode != 0 or not pack_json.exists():
            raise RuntimeError(f"the pack exited with {packed.returncode}")
        report["pack"] = json.loads(pack_json.read_text(encoding="utf-8"))
        served = report["pack"]["served_decoder_linear_sha256"]
        if served != trained["final_snap_sha256"]:
            raise RuntimeError(
                f"the pack serves decoder {served}, training ended on {trained['final_snap_sha256']}: the packed "
                "model is not the trained one"
            )
        save()
        sanity = json.loads((io_dir / "sanity.json").read_text(encoding="utf-8"))
        report["eval"] = c3.run_vllm_eval(
            model_dir, io_dir / "requests_seed0.jsonl", sanity, out, f"{DEPLOY_TARGET}_conv_w4_seed0",
            concurrency=bench.EVAL_CONCURRENCY,
        )
        save()
        if not report["eval"].get("passed"):
            raise RuntimeError(f"the evaluation did not pass: {report['eval'].get('error')}")
        budget = args.budget_seconds - (time.monotonic() - started) - bench.PART_RESERVE_SECONDS["pack"]
        report["serving"] = bench.run_serving_bench(
            model_dir, io_dir / "serving_requests.jsonl", sanity, out, f"{DEPLOY_TARGET}_conv_w4_plain",
            concurrencies=bench.SERVING_CONCURRENCIES, deadline=time.monotonic() + budget,
        )
        report["passed"] = bool(report["serving"].get("complete"))
    except Exception as error:  # noqa: BLE001 - the record must say why the job stopped
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
    finally:
        shutil.rmtree(work / "source", ignore_errors=True)
        save()
    print(json.dumps({k: report.get(k) for k in ("stage", "passed", "error", "seconds")}, indent=2), flush=True)
    return 0 if report["passed"] else 1


def train_bundle(sets: Sequence[str] = (), stop_at_step: Optional[int] = None) -> bundles.Bundle:
    extra = "".join(f" --set {json.dumps(item)}" for item in sets)
    extra += f" --stop-at-step {int(stop_at_step)}" if stop_at_step else ""
    return bundles.Bundle(
        name="edgethink-conv-w4-train", flavor="h200", image=jobs.TRAINER_IMAGE,
        timeout_minutes=TRAIN_TIMEOUT_MINUTES, remote=f"{REMOTE_ROOT}/train", cap_dollars=HF_CAP_DOLLARS,
        staged_bytes=DECODER_MASTER_BYTES,
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        shell=(
            f"python -u scripts/edgethink/conventional_w4_23.py train-job --dataset {bundles.IO_DIR}/dataset "
            f"--publish-dir {jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}/train{extra}"
        ),
    )  # fmt: skip


def deploy_bundle() -> bundles.Bundle:
    return bundles.Bundle(
        name="edgethink-conv-w4-deploy", flavor="rtx-pro-6000", image=jobs.VLLM_IMAGE,
        timeout_minutes=DEPLOY_TIMEOUT_MINUTES, remote=f"{REMOTE_ROOT}/deploy", cap_dollars=HF_CAP_DOLLARS,
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
        shell=(
            f"python3 -u scripts/edgethink/conventional_w4_23.py deploy-job "
            f"--train-dir {jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}/train "
            f"--publish-dir {jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}/deploy "
            f"--budget-seconds {DEPLOY_TIMEOUT_MINUTES * 60 - 120}"
        ),
    )  # fmt: skip


def deploy_uploads() -> dict[str, Path]:
    """The frozen seed-0 queue, the serving prompts and the sanity prompts of #22F, each checked against its
    frozen SHA-256. Raises ``ValueError`` on a file that is not the frozen one."""
    requests = json.loads((LOG_DIR_22F / "frozen_requests_710_manifest.json").read_text(encoding="utf-8"))
    serving = json.loads((LOG_DIR_22F / "frozen_serving_manifest.json").read_text(encoding="utf-8"))
    pinned = {"requests_seed0.jsonl": requests["seeds"]["0"], "serving_requests.jsonl": serving["prompt_set"]["plain"]}
    files = {}
    for name, facts in pinned.items():
        path = Path(facts["path"]) if Path(facts["path"]).is_absolute() else REPO_ROOT / facts["path"]
        if _file_sha256(path) != facts["sha256"]:
            raise ValueError(f"{path} is not the frozen file ({facts['sha256']})")
        files[name] = path
    return {**files, "sanity.json": GENERATION_DIR / "sanity.json"}


def submit(args: argparse.Namespace) -> int:
    if args.stage == "train":
        dataset_arg = getattr(args, "dataset", None)
        dataset_path = Path(dataset_arg) if dataset_arg else DATASET
        if dataset_arg is not None and not (dataset_path / "dataset_dict.json").is_file():
            print(f"stopped: --dataset {dataset_path} does not contain dataset_dict.json (reconstruct Arrow dataset first)")
            return 2
        bundle, uploads = train_bundle(args.set, args.stop_at_step), {"dataset": dataset_path}
        results: tuple[str, ...] = ("train_report.json", "trainer_metrics.json")
    else:
        bundle, uploads, results = deploy_bundle(), deploy_uploads(), ("deploy_report.json", "pack.json")
    try:
        record = bundles.launch(
            bundle, args.bucket, uploads, submit=args.submit, wait=args.wait, spent_dollars=args.spent_dollars,
            results=results, out_dir=REPO_ROOT / "artifacts" / REMOTE_ROOT / args.stage,
        )
    except (ValueError, RuntimeError) as error:
        print(f"stopped: {error}")
        return 2
    print(json.dumps({**record, "matched": MATCHED}, indent=2, default=str))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    submitting = commands.add_parser("submit", help="print a job (dry run) or upload its inputs and submit it")
    submitting.add_argument("--stage", required=True, choices=("train", "deploy"))
    submitting.add_argument("--bucket", required=True)
    submitting.add_argument("--submit", action="store_true")
    submitting.add_argument("--wait", action="store_true")
    submitting.add_argument("--spent-dollars", type=float, default=0.0, help="HF dollars this control already spent")
    submitting.add_argument("--set", action="append", default=[], help="key=value changing the recipe's Halo part")
    submitting.add_argument("--stop-at-step", type=int, default=None, help="a bounded smoke of the training job")
    submitting.add_argument("--dataset", type=Path, default=None, help="optional path to reconstructed Arrow DatasetDict (default: artifacts/sft_efficiency_20a/shortest_natural_sft/dataset)")
    training = commands.add_parser("train-job", help="inside the h200 job")
    training.add_argument("--dataset", required=True)
    training.add_argument("--publish-dir", required=True)
    training.add_argument("--set", action="append", default=[])
    training.add_argument("--stop-at-step", type=int, default=None)
    deploying = commands.add_parser("deploy-job", help="inside the rtx-pro-6000 job")
    deploying.add_argument("--train-dir", required=True)
    deploying.add_argument("--publish-dir", required=True)
    deploying.add_argument("--budget-seconds", type=float, required=True)
    args = parser.parse_args(argv)
    if args.command == "submit":
        return submit(args)
    return train_job(args) if args.command == "train-job" else deploy_job(args)


if __name__ == "__main__":
    sys.exit(main())
