"""H3-Affine hybrid QAT-SFT: recover the conventional-W4 master under the grids its hybrid deployment serves, with a
behavioral gate at a real pause, then deploy the result on those grids.

    python scripts/edgethink/h3_qat_screen.py build                                              # once, local data
    python scripts/edgethink/h3_qat_23.py submit --stage train --bucket <user>/<bucket> --stop-at-step 5   # smoke
    python scripts/edgethink/h3_qat_23.py submit --stage train --bucket <user>/<bucket> --spent-dollars <spent>
    python scripts/edgethink/h3_qat_23.py submit --stage deploy --bucket <user>/<bucket> --spent-dollars <spent>

Every ``submit`` is a dry run until ``--submit``. ``train`` (``h200``, Halo's Hopper image) lays the conventional-W4
decoder master over the stock weights, puts gate/up on the fixed affine W3 g=32 parameters Wave C published and
leaves attention/down on the live symmetric W4 g=64 grid; before any step the 258 fake-quantized weights must be the
decoder Wave C served as ``conv_w4_h3_affine``. Halo's own SFT script then trains to the pause step and writes a
full checkpoint, a screen answers on that checkpoint, a fixed gate reads it against the same screen at step 0, and
on ``continue`` a second run of the script resumes from the checkpoint to the last step. The job stages the 258
trained master weights. ``deploy`` is Wave C's job (``h3_affine_23``) on that master.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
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

import conventional_w4_23 as control  # noqa: E402
import h3_qat_screen as screen  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import launcher_common as common  # noqa: E402
import train_sft  # noqa: E402

RECIPE = "configs/edgethink/controls/sft_h3_qat_23_shortest_natural.yaml"
REMOTE_ROOT = "h3_qat_23"
WORK = "/tmp/h3_qat"
MASTER_REMOTE = f"{control.REMOTE_ROOT}/train/{control.DECODER_MASTER}"
MASTER_SHA256 = "acb4226fb2416cbc4b5748367d495876765b3a37fb28c3cda50af6d7b18c9b55"
AFFINE_PARAMS_REMOTE = f"{control.REMOTE_ROOT}/wave_c/calibration/affine_params_conv_w4_h3_affine.safetensors"
AFFINE_PARAMS_SHA256 = "3049efa31c09ab22df4f730dbdecd90fe020cbcb9cd14d419d2aab4e4f7784bc"
# The decoder Wave C served as ``conv_w4_h3_affine``: what the wrapped model must compute with before any step.
STEP0_FAKE_QUANT_SHA256 = "1aa88e9575c47ebdd778115b381e4c9f38a57161d37adb0ee8a28359cd108adb"
TOTAL_STEPS = 250
PAUSE_STEP = 125
HELD_OUT_LOSS_STEPS = (0, 50, 100, 125, 150, 200, 250)
SMOKE_RESUMED_STEPS = 2
SMOKE_SCREEN = {"math": 8, "mcq": 16}
SMOKE_MAX_NEW_TOKENS = {"math": 384, "mcq": 192}
GRADIENT_RECORDS = 4
STAGE_RECORD = "edgethink_h3_qat_stage.json"
PUBLISHED_RECORD = "published.json"
PUBLISH_WAIT_SECONDS = 120.0
PUBLISH_POLL_SECONDS = 15.0
DEPLOY_TARGET = "h3_qat_ple_int8"
HF_CAP_DOLLARS = 5.00
TRAIN_TIMEOUT_MINUTES = 58
SMOKE_TIMEOUT_MINUTES = 20
MATCHED = {
    "matched_to_the_conventional_w4_control": [
        "the training rows and held-out rows (shortest_natural_sft), the completion-only loss and the masked "
        "assistant header",
        "the optimizer, learning rate, warmup, batch and seed of its recipe; weight decay 0",
        "the attention and down grid: symmetric W4 g=64 with live absmax scales",
    ],
    "not_matched": [
        "the start: the conventional-W4 master, itself 350 steps from stock",
        "the gate/up grid: affine W3 g=32 on scales and zero points fixed for the whole run",
        "the horizon: 250 steps on a 250-step cosine, in two runs of Halo's script around the pause",
    ],
    "reading": "a recovery run for the hybrid deployment of one master, not a comparison of grids",
}


@dataclasses.dataclass(frozen=True)
class HybridStart:
    """What the run starts from: the decoder masters by ``<path>.weight`` and the fixed gate/up grid by path."""

    master: Mapping[str, Any]
    scales: Mapping[str, Any]
    zero_points: Mapping[str, Any]
    binding: Mapping[str, Any]


# ---------------------------------------------------------------------------
# Pure pieces
# ---------------------------------------------------------------------------


def scheduled_learning_rate(step: int, halo: Mapping[str, Any]) -> float:
    """The learning rate the recipe's warmup and cosine give after ``step`` optimizer steps."""
    warmup, total = int(halo["warmup_steps"]), int(halo["max_steps"])
    if step < warmup:
        return float(halo["learning_rate"]) * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return float(halo["learning_rate"]) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def held_out_loss_at(stage: Mapping[str, Any], step: int) -> Optional[float]:
    """The held-out loss a stage record holds for ``step``; the last one when it evaluated there twice."""
    found = [entry["eval_loss"] for entry in stage.get("eval_losses", []) if entry["step"] == step]
    return found[-1] if found else None


def gate_inputs(screened: Mapping[str, Any], held_out_loss: Optional[float]) -> dict[str, Any]:
    return {**{name: screened.get(name) for name in screen.GATE_INPUTS}, "held_out_loss": held_out_loss}


def count_changed_scale_groups(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, int]:
    """How many live-grid scale groups differ between two sets of BF16 group scales keyed alike, and in how many
    layers. Raises ``ValueError`` when the two do not hold the same layers."""
    if sorted(before) != sorted(after):
        raise ValueError(f"{len(before)} layers before, {len(after)} after: not the same set")
    changed = {key: int((before[key] != after[key]).sum()) for key in before}
    return {
        "layers": len(before),
        "groups": sum(int(before[key].numel()) for key in before),
        "groups_changed": sum(changed.values()),
        "layers_with_a_changed_group": sum(count > 0 for count in changed.values()),
    }


def affine_shapes(manifest: Path = REPO_ROOT / control.MODULE_MANIFEST) -> dict[str, tuple[int, int]]:
    """``path -> (rows, groups)`` of every decoder linear the run holds on the fixed affine grid."""
    from quantization.affine_ste import AFFINE_GROUP_SIZE  # noqa: PLC0415
    from quantization.hybrid_affine import FIXED_AFFINE_KINDS  # noqa: PLC0415

    modules = json.loads(manifest.read_text(encoding="utf-8"))["modules"]
    return {
        str(module["path"]): (int(module["weight_shape"][0]), int(module["weight_shape"][1]) // AFFINE_GROUP_SIZE)
        for module in modules
        if module["quantized"] and str(module["path"]).rsplit(".", 1)[-1] in FIXED_AFFINE_KINDS
    }


# ---------------------------------------------------------------------------
# The hybrid start
# ---------------------------------------------------------------------------


def load_start(
    master_file: Path,
    params_file: Path,
    *,
    master_sha256: str = MASTER_SHA256,
    params_sha256: str = AFFINE_PARAMS_SHA256,
    reference_sha256: str = STEP0_FAKE_QUANT_SHA256,
    shapes: Optional[Mapping[str, tuple[int, int]]] = None,
) -> HybridStart:
    """The decoder master and the published affine parameters, each required to be the pinned file.

    Raises ``ValueError`` when a file is another one, when the parameters do not cover exactly the gate/up layers
    at their group shapes, and when they were not calibrated with the snap ``reference_sha256``.
    """
    from safetensors.torch import load_file  # noqa: PLC0415

    from quantization.affine_ste import verify_affine_params  # noqa: PLC0415

    found = control._file_sha256(master_file)
    if found != master_sha256:
        raise ValueError(f"{master_file} is {found}, not the decoder master {master_sha256}")
    scales, zero_points, binding = verify_affine_params(
        params_file, params_sha256, dict(shapes if shapes is not None else affine_shapes())
    )
    if binding["reference_snapped_decoder_linear_sha256"] != reference_sha256:
        raise ValueError(f"{params_file} was calibrated with another snap than {reference_sha256}")
    return HybridStart(
        load_file(str(master_file)), scales, zero_points,
        {"master_sha256": found, "affine_params": {**binding, "file": Path(params_file).name}},
    )  # fmt: skip


def start_hybrid(
    model: Any,
    start: HybridStart,
    *,
    reference_sha256: str = STEP0_FAKE_QUANT_SHA256,
    device: Optional[str] = None,
    overlay: bool = True,
) -> dict[str, Any]:
    """Lay ``start``'s masters over the wrapped decoder linears of ``model``, move gate/up to the fixed affine grid
    and require the fake-quantized weights of all of them to be the reference decoder.

    Without ``overlay`` the model already holds a checkpoint's masters, which are kept: ``reference_sha256`` is
    then the digest that checkpoint's stage ended on. Raises ``ValueError`` when the masters are not exactly the
    wrapped layers' weights in shape and dtype, and when the digest differs: nothing is trained or screened on a
    model that is not the served hybrid or the checkpoint.
    """
    import torch  # noqa: PLC0415

    from quantization import hybrid_affine  # noqa: PLC0415

    layers = dict(hybrid_affine.named_hybrid_layers(model))
    if {f"{name}.weight" for name in layers} != set(start.master):
        raise ValueError(f"the model wraps {len(layers)} linears, the master holds {len(start.master)} other weights")
    with torch.no_grad():
        for name, layer in layers.items():
            tensor = start.master[f"{name}.weight"]
            if tensor.shape != layer.weight.shape or tensor.dtype != layer.weight.dtype:
                raise ValueError(f"{name}: the master is {tuple(tensor.shape)} {tensor.dtype}, not the layer's")
            if overlay:
                layer.weight.copy_(tensor.to(layer.weight.device))
    counts = hybrid_affine.apply_fixed_affine(model, start.scales, start.zero_points)
    digest = hybrid_affine.hybrid_snap_sha256(model, device)
    if digest != reference_sha256:
        raise ValueError(
            f"the wrapped model fake-quantizes to {digest}, the {'served hybrid decoder' if overlay else 'checkpoint'} "
            f"is {reference_sha256}: the master, the affine parameters or the arithmetic are not those of the reference"
        )
    key = "step0_fake_quant_sha256" if overlay else "resumed_fake_quant_sha256"
    return {key: digest, **counts, "quantizer_kind": hybrid_affine.HYBRID_QUANTIZER_KIND}


def hybrid_loader(
    load: Callable[..., Any],
    start: HybridStart,
    state: dict[str, Any],
    start_model: Callable[..., dict[str, Any]],
    resumed: Optional[Mapping[str, Any]] = None,
    reference_sha256: Optional[str] = None,
) -> Callable[..., Any]:
    """``load`` (the wrapping and exploratory loaders, which leave every layer on live W4) followed by the hybrid
    start; the quantizer sidecar then also records the fixed grid and the step-0 digest. With ``resumed`` Halo
    has loaded the checkpoint's weights: they are kept and must fake-quantize to the digest its stage ended on."""

    def loaded(*args: Any, **kwargs: Any) -> Any:
        import torch  # noqa: PLC0415

        result = load(*args, **kwargs)
        device = "cuda:0" if torch.cuda.is_available() else None
        if resumed is None:
            if reference_sha256 is not None:
                state["hybrid"] = start_model(
                    state["model"], start, device=device, reference_sha256=reference_sha256
                )
            else:
                state["hybrid"] = start_model(state["model"], start, device=device)
        else:
            state["hybrid"] = start_model(
                state["model"], start, device=device, overlay=False, reference_sha256=resumed["fake_quant_sha256"]
            )
        sidecar = Path(state["sidecar"])
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        payload["hybrid"] = {**state["hybrid"], **dict(start.binding)}
        sidecar.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
        return result

    return loaded


def hybrid_observer(
    *, evaluate_at: Optional[int] = None, resumed: Optional[Mapping[str, Any]] = None
) -> train_sft.Observer:
    """An observer for ``train_sft.observed_runner`` that records what the run did to ``state["hybrid_run"]``.

    Before each of the first optimizer steps it counts the wrapped layers a finite, non-zero gradient reached and
    ends the run when that is not all of them. It records every held-out loss and asks for an evaluation at
    ``evaluate_at``. With ``resumed`` (``{"step", "fake_quant_sha256"}`` of the checkpoint) the run must begin on
    that step with those fake-quantized weights: ``RuntimeError`` otherwise.
    """

    def observe(trainer: Any, state: dict[str, Any]) -> None:
        import torch  # noqa: PLC0415
        import transformers  # noqa: PLC0415

        from quantization import hybrid_affine  # noqa: PLC0415

        record = state.setdefault("hybrid_run", {"gradients": [], "eval_losses": []})
        device = "cuda:0" if torch.cuda.is_available() else None

        class Hybrid(transformers.TrainerCallback):
            def on_train_begin(self, args, trainer_state, control, **kw):
                record["train_begin_step"] = int(trainer_state.global_step)
                if resumed is None:
                    return
                digest = hybrid_affine.hybrid_snap_sha256(state["model"], device)
                record["resumed"] = {"step": record["train_begin_step"], "fake_quant_sha256": digest,
                                     "checkpoint": dict(resumed)}  # fmt: skip
                if record["train_begin_step"] != resumed["step"] or digest != resumed["fake_quant_sha256"]:
                    raise RuntimeError(
                        f"the resumed run begins on step {record['train_begin_step']} with fake-quantized weights "
                        f"{digest}; its checkpoint is step {resumed['step']} with {resumed['fake_quant_sha256']}"
                    )

            def on_pre_optimizer_step(self, args, trainer_state, control, model=None, **kw):
                if len(record["gradients"]) < GRADIENT_RECORDS:
                    counts = hybrid_affine.hybrid_gradient_counts(model if model is not None else state["model"])
                    record["gradients"].append({"step": int(trainer_state.global_step) + 1, **counts})
                    if counts["finite_and_nonzero"] != counts["wrapped"]:
                        control.should_training_stop = True
                        state.setdefault(
                            "aborted",
                            f"step {int(trainer_state.global_step) + 1}: a finite non-zero gradient reached "
                            f"{counts['finite_and_nonzero']} of {counts['wrapped']} wrapped layers",
                        )
                return control

            def on_step_end(self, args, trainer_state, control, **kw):
                if evaluate_at is not None and trainer_state.global_step == evaluate_at:
                    control.should_evaluate = True
                return control

            def on_evaluate(self, args, trainer_state, control, metrics=None, **kw):
                record["eval_losses"].append(
                    {"step": int(trainer_state.global_step), "eval_loss": (metrics or {}).get("eval_loss")}
                )
                return control

        trainer.add_callback(Hybrid())

    return observe


def run_training(
    halo: Mapping[str, Any],
    plan: Mapping[str, Any],
    spec: Mapping[str, Any],
    start: HybridStart,
    *,
    module: Any = None,
    enable_attn: Optional[Callable[[], Any]] = None,
    smoke_metrics: Optional[Path] = None,
    stop_at_step: Optional[int] = None,
    resumed: Optional[Mapping[str, Any]] = None,
    resume_from: Optional[str] = None,
    apply: Optional[Callable[..., Any]] = None,
    verify_snap: Optional[Callable[..., str]] = None,
    start_model: Callable[..., dict[str, Any]] = start_hybrid,
    reference_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """Halo's SFT script on the hybrid start; returns the run's state.

    ``conventional_w4_23.run_training`` with the hybrid start after its loader and the hybrid observer around the
    trainer. On a resume (``resume_from``, the checkpoint directory, with its stage record ``resumed``) Halo loads
    the checkpoint's weights: the loaders check its quantizer sidecar in place of the stock snap and keep its
    masters. ``module``, ``enable_attn``, ``apply``,
    ``verify_snap`` and ``start_model`` are stand-ins for tests.
    """
    state: dict[str, Any] = {}
    common.enable_per_tower_attention(state, enable_attn)
    script = plan["halo_script"]
    if module is None:
        module = common.load_script_module(common.halo_script(script), "edgethink_halo_sft_h3_qat")
    sidecar = (Path(plan["output_dir"]), {"stage": plan["stage"], "exploratory": spec["name"]})
    staged = common.staged_runner(state, stop_at_step)
    observed = train_sft.observed_runner(state, [hybrid_observer(evaluate_at=stop_at_step, resumed=resumed)])
    recorder = common.smoke_recorder(Path(smoke_metrics), state) if smoke_metrics is not None else None
    masking: dict[str, Any] = {}
    patches = {
        "load_policy_model": lambda original: hybrid_loader(
            common.exploratory_loader(
                common.wrapping_loader(original, plan["quantizer"], state), spec, state, sidecar, resume_from,
                apply=apply, verify_snap=verify_snap,
            ),
            start, state, start_model, resumed if resume_from else None, reference_sha256=reference_sha256,
        ),
        "run_trainer": lambda original: (
            recorder(staged(observed(original))) if recorder else staged(observed(original))
        ),
        "_flat_text_collator": lambda original: train_sft.header_masking_sft_collator(original, masking),
    }  # fmt: skip
    common.run_patched_script(module, [str(common.write_halo_config(halo))], patches, script_name=script)
    if "collator" not in masking:
        raise RuntimeError(f"{script} never called _flat_text_collator: the assistant header was not masked")
    state["header_masking_stats"] = dict(masking["collator"].stats)
    return state


# ---------------------------------------------------------------------------
# Inside the job: one stage of training
# ---------------------------------------------------------------------------


def _write_json(path: Path, body: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2, default=str) + "\n", encoding="utf-8")


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _require_sha256_override(flag: str, value: str) -> str:
    """Validate an explicit fresh-retraining SHA-256 override so verification can never be weakened or bypassed."""
    cleaned = str(value).strip().lower()
    if not _SHA256_RE.match(cleaned):
        raise ValueError(f"{flag} must be a 64-character lowercase hex SHA-256 digest, got {value!r}")
    return cleaned


def _load_start_from_args(master_file: Path, params_file: Path, args: argparse.Namespace) -> HybridStart:
    """Call ``load_start`` with historical pins by default, or verified 64-hex fresh-retraining overrides."""
    overrides: dict[str, str] = {}
    if getattr(args, "master_sha256", None) is not None:
        overrides["master_sha256"] = _require_sha256_override("--master-sha256", args.master_sha256)
    if getattr(args, "affine_params_sha256", None) is not None:
        overrides["params_sha256"] = _require_sha256_override("--affine-params-sha256", args.affine_params_sha256)
    if getattr(args, "step0_sha256", None) is not None:
        overrides["reference_sha256"] = _require_sha256_override("--step0-sha256", args.step0_sha256)
    return load_start(master_file, params_file, **overrides) if overrides else load_start(master_file, params_file)


def stage_job(args: argparse.Namespace) -> int:
    """One run of Halo's SFT script: from the hybrid start to ``--stop-at-step``, or from ``--resume`` onward."""
    import torch  # noqa: PLC0415

    from quantization import hybrid_affine  # noqa: PLC0415
    from quantization.fixed_clip import load_exploratory_quantizer  # noqa: PLC0415

    started = time.monotonic()
    report: dict[str, Any] = {"passed": False, "resumed_from": args.resume, "stop_at_step": args.stop_at_step}
    try:
        halo, edge = common.load_recipe(REPO_ROOT / RECIPE)
        sets = [f"model_name_or_path={args.stock}", f"dataset=[{args.dataset}]", f"output_dir={args.output_dir}"]
        resumed = None
        if args.resume:
            resumed = json.loads((Path(args.resume) / STAGE_RECORD).read_text(encoding="utf-8"))
            sets.append(f"resume_from_checkpoint={args.resume}")
        common.apply_sets(halo, [*sets, *args.set])
        plan = train_sft.validate_sft_recipe(halo, edge)
        start = _load_start_from_args(Path(args.master), Path(args.affine_params), args)
        state = run_training(
            halo, plan, load_exploratory_quantizer(REPO_ROOT / control.QUANTIZER_FILE), start,
            smoke_metrics=Path(args.metrics), stop_at_step=args.stop_at_step, resumed=resumed,
            resume_from=args.resume, reference_sha256=getattr(args, "step0_sha256", None),
        )  # fmt: skip
        report |= {key: state.get(key) for key in (
            "step0_snap_sha256", "hybrid", "final_step", "final_checkpoint", "stopped_at_step", "aborted",
            "header_masking_stats", "sidecar",
        )}  # fmt: skip
        report |= state.get("hybrid_run", {})
        report["fake_quant_sha256"] = hybrid_affine.hybrid_snap_sha256(
            state["model"], "cuda:0" if torch.cuda.is_available() else None
        )
        report["affine_buffers"] = hybrid_affine.affine_buffers_equal(state["model"], start.scales, start.zero_points)
        steps = (state.get("smoke") or {}).get("steps") or []
        report["peak_reserved_bytes"] = max((step["peak_reserved"] or 0 for step in steps), default=None)
        report["learning_rates"] = {
            str(entry["step"]): entry["learning_rate"]
            for entry in (state.get("smoke") or {}).get("logs", [])
            if "learning_rate" in entry
        }
        report["scheduled_learning_rates"] = {
            step: scheduled_learning_rate(int(step), halo) for step in report["learning_rates"]
        }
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
        _write_json(checkpoint / STAGE_RECORD, {"step": state["final_step"],
                                                "fake_quant_sha256": report["fake_quant_sha256"]})  # fmt: skip
        shutil.copy2(state["sidecar"], checkpoint / common.QUANTIZER_SIDECAR)
        report["checkpoint_files"] = {
            entry.name: entry.stat().st_size for entry in sorted(checkpoint.iterdir()) if entry.is_file()
        }
        report["passed"] = True
    except Exception as error:  # noqa: BLE001 - the record must say why the stage stopped
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
    finally:
        report["seconds"] = round(time.monotonic() - started, 1)
        _write_json(Path(args.out), report)
    return 0 if report["passed"] else 1


# ---------------------------------------------------------------------------
# Inside the job: the screen
# ---------------------------------------------------------------------------


def load_checkpoint_masters(model: Any, checkpoint: Path, start: HybridStart) -> dict[str, Any]:
    """Copy a checkpoint's decoder masters into the hybrid model built from the stock weights.

    Raises ``ValueError`` when the checkpoint's affine buffers are not the published ones, or when it holds any
    other tensor the stock model lacks or holds differently: the screened model would not be the checkpoint.
    """
    import torch  # noqa: PLC0415

    from quantization import affine_ste, hybrid_affine  # noqa: PLC0415

    buffers = affine_ste.verify_checkpoint_buffers_unchanged(checkpoint, start.scales, start.zero_points)
    tensors = control._load_safetensors(checkpoint)
    layers = dict(hybrid_affine.named_hybrid_layers(model))
    masters = control.decoder_masters(tensors, [f"{name}.weight" for name in layers])
    suffixes = (affine_ste.AFFINE_SCALES_SUFFIX, affine_ste.AFFINE_ZP_SUFFIX)
    live = model.state_dict()
    rest = [key for key in tensors if key not in masters and not key.endswith(suffixes)]
    changed = sorted(key for key in rest if key not in live or not control._same_bytes(tensors[key], live[key].cpu()))
    if changed:
        raise ValueError(f"{len(changed)} checkpoint tensors outside the decoder are not stock's: {changed[:3]}")
    with torch.no_grad():
        for name, layer in layers.items():
            layer.weight.copy_(masters[f"{name}.weight"].to(layer.weight.device))
    return {"affine_buffers": buffers, "frozen_tensors_equal_to_stock": len(rest), "decoder_masters": len(masters)}


def screen_job(args: argparse.Namespace) -> int:
    """Answer the screen with the fake-quantized hybrid model: the step-0 model, or ``--checkpoint``'s."""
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
        start = _load_start_from_args(Path(args.master), Path(args.affine_params), args)
        step0_override = getattr(args, "step0_sha256", None)
        report["hybrid"] = (
            start_hybrid(model, start, device=device, reference_sha256=step0_override)
            if step0_override
            else start_hybrid(model, start, device=device)
        )
        if args.checkpoint:
            recorded = json.loads((Path(args.checkpoint) / STAGE_RECORD).read_text(encoding="utf-8"))
            report["checkpoint_load"] = load_checkpoint_masters(model, Path(args.checkpoint), start)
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


# ---------------------------------------------------------------------------
# Inside the job: the whole run
# ---------------------------------------------------------------------------


def run_child(command: str, arguments: Sequence[str], out: Path) -> dict[str, Any]:
    """Run one sub-command of this script in its own process and return the record it wrote to ``out``.

    Raises ``RuntimeError`` when the process fails or its record does not say it passed.
    """
    child = subprocess.run(
        [sys.executable, "-u", str(Path(__file__).resolve()), command, *arguments, "--out", str(out)], check=False
    )
    body = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    if child.returncode != 0 or not body.get("passed"):
        raise RuntimeError(f"{command} exited with {child.returncode}: {body.get('error')}")
    return body


def stage_master(
    checkpoint: Path, stage: Mapping[str, Any], start: HybridStart, stock: Path, work: Path, publish: Path
) -> dict[str, Any]:
    """Extract the 258 decoder masters of ``checkpoint``, stage them and return what was verified about them.

    Raises ``ValueError`` or ``RuntimeError`` when an affine buffer is not the published one, when the staged
    masters do not fake-quantize to the digest ``stage`` ended on, or when a tensor outside the decoder linears is
    not the stock one. The file is staged before the last of these checks.
    """
    import torch  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    from quantization import affine_ste, hybrid_affine  # noqa: PLC0415
    from quantization.fixed_clip import load_exploratory_quantizer  # noqa: PLC0415

    facts: dict[str, Any] = {
        "affine_buffers": affine_ste.verify_checkpoint_buffers_unchanged(checkpoint, start.scales, start.zero_points)
    }
    tensors, keys = control._load_safetensors(checkpoint), control.decoder_weight_keys()
    decoder = control.decoder_masters(tensors, keys)
    spec = load_exploratory_quantizer(REPO_ROOT / control.QUANTIZER_FILE)
    grid = {"bits": spec["default_bits"], "group_size": spec["group_size"]}
    grid["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
    digest, scales = hybrid_affine.snap_hybrid_masters(decoder, start.scales, start.zero_points, **grid)
    if digest != stage["fake_quant_sha256"]:
        raise RuntimeError(
            f"the checkpoint's masters fake-quantize to {digest}, the run ended on {stage['fake_quant_sha256']}"
        )
    facts["final_snap_sha256"] = digest
    facts["w4_scale_groups"] = count_changed_scale_groups(
        hybrid_affine.snap_hybrid_masters(start.master, start.scales, start.zero_points, **grid)[1], scales
    )
    save_file(decoder, str(work / control.DECODER_MASTER), metadata={"format": "pt"})
    shutil.copy2(work / control.DECODER_MASTER, publish / control.DECODER_MASTER)
    facts["decoder_master"] = {
        "file": control.DECODER_MASTER, "tensors": len(decoder),
        "bytes": (work / control.DECODER_MASTER).stat().st_size,
        "sha256": control._file_sha256(work / control.DECODER_MASTER),
    }  # fmt: skip
    suffixes = (affine_ste.AFFINE_SCALES_SUFFIX, affine_ste.AFFINE_ZP_SUFFIX)
    facts["frozen_tensors_equal_to_stock"] = control.require_frozen_rest(
        {key: tensor for key, tensor in tensors.items() if not key.endswith(suffixes)},
        control._load_safetensors(stock), keys, control._same_bytes,
    )  # fmt: skip
    return facts


def bucket_listing(bucket: str, remote: str, run: Callable[..., Any] = subprocess.run) -> dict[str, int]:
    """File name to size of what the Hub lists directly under ``remote`` of ``bucket``; empty when it lists none."""
    listed = run(["hf", "buckets", "ls", f"{bucket}/{remote}/"], capture_output=True, text=True, check=False)
    sizes: dict[str, int] = {}
    for line in listed.stdout.splitlines() if listed.returncode == 0 else ():
        found = re.match(r"\s*(\d+)\s+\S+\s+\S+\s+(\S+)$", line)
        if found:
            sizes[found.group(2).rsplit("/", 1)[-1]] = int(found.group(1))
    return sizes


def confirm_published(
    files: Mapping[str, Path],
    bucket: str,
    remote: str,
    *,
    wait_seconds: float = PUBLISH_WAIT_SECONDS,
    run: Callable[..., Any] = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Require the Hub to list every file of ``files`` (name to the job's own copy) under ``remote`` at its size.

    The job's bucket mount uploads in the background and a job that ended has lost files it had not delivered:
    one the Hub does not list after ``wait_seconds`` is uploaded directly. Raises ``RuntimeError`` when a file is
    still not listed at its size afterwards.
    """
    wanted = {name: Path(path).stat().st_size for name, path in files.items()}

    def missing() -> list[str]:
        listed = bucket_listing(bucket, remote, run)
        return sorted(name for name, size in wanted.items() if listed.get(name) != size)

    waited = 0.0
    while missing() and waited < wait_seconds:
        sleep(PUBLISH_POLL_SECONDS)
        waited += PUBLISH_POLL_SECONDS
    uploaded = missing()
    for name in uploaded:
        run(["hf", "buckets", "cp", str(files[name]), f"hf://buckets/{bucket}/{remote}/{name}"], check=False)
    still = missing()
    if still:
        raise RuntimeError(f"the Hub does not list {still} under {bucket}/{remote} at their sizes")
    return {"files": wanted, "waited_seconds": waited, "uploaded_directly": uploaded}


def train_job(args: argparse.Namespace) -> int:
    """Inside the ``h200`` job: screen step 0, train to the pause, screen the checkpoint, gate, resume, stage."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    started = time.monotonic()
    smoke = args.stop_at_step is not None
    pause = args.stop_at_step if smoke else PAUSE_STEP
    work, out, publish, io_dir = Path(WORK), Path(WORK) / "out", Path(args.publish_dir), Path(bundles.IO_DIR)
    out.mkdir(parents=True, exist_ok=True)
    publish.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "stage": "h3_qat_train", "smoke": smoke, "matched": MATCHED, "passed": False,
        "schedule": {"total_steps": TOTAL_STEPS, "pause_step": pause,
                     "held_out_loss_steps": None if smoke else HELD_OUT_LOSS_STEPS,
                     "resumed_steps_of_a_smoke": SMOKE_RESUMED_STEPS if smoke else None},
        "gate_constants": screen.GATE, "gate_applied": not smoke,
        "screen": {"thinking": screen.SCREEN_THINKING,
                   "max_new_tokens": SMOKE_MAX_NEW_TOKENS if smoke else screen.SCREEN_MAX_NEW_TOKENS,
                   "counts": SMOKE_SCREEN if smoke else screen.SCREEN_COUNTS, "seed": screen.SCREEN_SEED},
    }  # fmt: skip

    def save() -> None:
        report["seconds"] = round(time.monotonic() - started, 1)
        _write_json(out / "train_report.json", report)
        for entry in out.iterdir():
            shutil.copy2(entry, publish / entry.name)

    try:
        stock = Path(snapshot_download(jobs.MODEL_ID, revision=jobs.MODEL_REVISION, local_dir=str(work / "stock")))
        master, params = work / "start_master.safetensors", work / Path(args.affine_params).name
        shutil.copy2(args.master, master)
        shutil.copy2(args.affine_params, params)
        start = _load_start_from_args(master, params, args)
        report["start"] = dict(start.binding)
        shared = ["--stock", str(stock), "--master", str(master), "--affine-params", str(params)]
        for flag, attr in (
            ("--master-sha256", "master_sha256"),
            ("--affine-params-sha256", "affine_params_sha256"),
            ("--step0-sha256", "step0_sha256"),
        ):
            val = getattr(args, attr, None)
            if val:
                shared += [flag, str(val)]
        screen_file = Path(args.screen) if getattr(args, "screen", None) else io_dir / "screen.jsonl"
        screening = [*shared, "--screen", str(screen_file)]
        if smoke:
            screening += ["--max-new-tokens-math", str(SMOKE_MAX_NEW_TOKENS["math"]),
                          "--max-new-tokens-mcq", str(SMOKE_MAX_NEW_TOKENS["mcq"]),
                          "--limit-math", str(SMOKE_SCREEN["math"]), "--limit-mcq", str(SMOKE_SCREEN["mcq"])]  # fmt: skip
        training = [*shared, "--dataset", args.dataset, "--output-dir", str(work / "run"),
                    *(part for item in args.set for part in ("--set", item))]  # fmt: skip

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
        save()
        paused = run_child("screen-job", [*screening, "--checkpoint", first["final_checkpoint"]],
                           out / f"screen_step{pause}.json")  # fmt: skip
        report["gate"] = screen.evaluate_gate(
            gate_inputs(baseline, held_out_loss_at(first, 0)), gate_inputs(paused, held_out_loss_at(first, pause))
        )
        report["stopped_by_gate"] = report["gate_applied"] and report["gate"]["decision"] == "stop"
        save()

        last = first
        if not report["stopped_by_gate"]:
            resuming = [*training, "--resume", first["final_checkpoint"],
                        "--metrics", str(out / "trainer_metrics_stage2.json")]  # fmt: skip
            if smoke:
                resuming += ["--stop-at-step", str(pause + SMOKE_RESUMED_STEPS)]
            last = run_child("stage-job", resuming, out / "stage2.json")
            report["resume"] = {
                **last["resumed"],
                "held_out_loss_at_pause_before": held_out_loss_at(first, pause),
                "held_out_loss_at_pause_after_resume": held_out_loss_at(last, pause),
            }
            # The pause checkpoint is done with; its space goes to the staged master.
            shutil.rmtree(first["final_checkpoint"], ignore_errors=True)
        report["final_step"] = last["final_step"]
        stages = [first] if last is first else [first, last]
        report["held_out_loss_by_step"] = {
            str(entry["step"]): entry["eval_loss"] for stage in stages for entry in stage["eval_losses"]
        }
        report["gradients"] = [stage["gradients"] for stage in stages]
        report["peak_reserved_bytes"] = max(stage["peak_reserved_bytes"] or 0 for stage in stages)
        report |= stage_master(Path(last["final_checkpoint"]), last, start, stock, work, publish)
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
            report["published"] = confirm_published(files, args.bucket, args.remote)
        except (RuntimeError, OSError) as error:
            report["passed"], report["error"] = False, f"{type(error).__name__}: {error}"[:2000]
        _write_json(out / PUBLISHED_RECORD, {key: report.get(key) for key in ("passed", "published", "error")})
        subprocess.run(
            ["hf", "buckets", "cp", str(out / PUBLISHED_RECORD),
             f"hf://buckets/{args.bucket}/{args.remote}/{PUBLISHED_RECORD}"],
            check=False,
        )  # fmt: skip
    print(json.dumps({k: v for k, v in report.items() if k != "matched"}, indent=2, default=str), flush=True)
    return 0 if report["passed"] else 1


# ---------------------------------------------------------------------------
# Workstation
# ---------------------------------------------------------------------------


def train_bundle(
    sets: Sequence[str] = (),
    stop_at_step: Optional[int] = None,
    bucket: Optional[str] = None,
    *,
    master_sha256: Optional[str] = None,
    affine_params_sha256: Optional[str] = None,
    step0_sha256: Optional[str] = None,
) -> bundles.Bundle:
    """The training job, or with ``stop_at_step`` its smoke: the same path with the pause at that step, a couple
    of resumed steps, a screen subset and its own bucket folder. Raises ``ValueError`` on a pause that leaves no
    step to resume."""
    smoke = stop_at_step is not None
    if smoke and not 1 <= stop_at_step <= TOTAL_STEPS - SMOKE_RESUMED_STEPS:
        raise ValueError(f"--stop-at-step {stop_at_step} leaves no {SMOKE_RESUMED_STEPS} steps to resume")
    remote = f"{REMOTE_ROOT}/{'smoke' if smoke else 'train'}"
    extra = "".join(f" --set {json.dumps(item)}" for item in sets)
    extra += f" --stop-at-step {int(stop_at_step)}" if smoke else ""
    extra += f" --bucket {bucket} --remote {remote}" if bucket else ""
    if master_sha256 is not None:
        extra += f" --master-sha256 {_require_sha256_override('--master-sha256', master_sha256)}"
    if affine_params_sha256 is not None:
        extra += f" --affine-params-sha256 {_require_sha256_override('--affine-params-sha256', affine_params_sha256)}"
    if step0_sha256 is not None:
        extra += f" --step0-sha256 {_require_sha256_override('--step0-sha256', step0_sha256)}"
    mount = jobs.OUTPUT_MOUNT
    return bundles.Bundle(
        name=f"edgethink-h3-qat-{'smoke' if smoke else 'train'}", flavor="h200", image=jobs.TRAINER_IMAGE,
        timeout_minutes=SMOKE_TIMEOUT_MINUTES if smoke else TRAIN_TIMEOUT_MINUTES, remote=remote,
        cap_dollars=HF_CAP_DOLLARS, staged_bytes=control.DECODER_MASTER_BYTES,
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        shell=(
            f"python -u scripts/edgethink/h3_qat_23.py train-job --dataset {bundles.IO_DIR}/dataset "
            f"--master {mount}/{MASTER_REMOTE} --affine-params {mount}/{AFFINE_PARAMS_REMOTE} "
            f"--publish-dir {mount}/{remote}{extra}"
        ),
    )  # fmt: skip


def deploy_bundle(
    target: str = DEPLOY_TARGET, *, bench_trials: bool = True, run_tag: Optional[str] = None
) -> tuple[bundles.Bundle, dict[str, Path], tuple[str, ...]]:
    """Wave C's ``eval`` job on the staged master, under this workstream's cap: the bundle, its uploads and the
    result files to fetch."""
    import h3_affine_23 as wave_c  # noqa: PLC0415 - needs torch and the deployment stack

    targets = wave_c.require_targets("eval", [target])
    if not wave_c.serves_qat_master(targets):
        raise ValueError(f"{target} is not a target of this run's master: {list(wave_c.QAT_TARGETS)}")
    bundle = wave_c.job_bundle("eval", targets, bench_trials=bench_trials, run_tag=run_tag)
    bundle = dataclasses.replace(bundle, name="edgethink-h3-qat-deploy", cap_dollars=HF_CAP_DOLLARS)
    results = ("report.json", *(f"{target}_{part}.json" for part in ("pack", "reference")))
    return bundle, wave_c.job_uploads(collect=False), results


def submit(args: argparse.Namespace) -> int:
    try:
        if args.stage == "train":
            bundle = train_bundle(
                args.set,
                args.stop_at_step,
                args.bucket,
                master_sha256=getattr(args, "master_sha256", None),
                affine_params_sha256=getattr(args, "affine_params_sha256", None),
                step0_sha256=getattr(args, "step0_sha256", None),
            )
            dataset_arg = getattr(args, "dataset", None)
            dataset_path = Path(dataset_arg) if dataset_arg else control.DATASET
            if dataset_arg is not None and not (dataset_path / "dataset_dict.json").is_file():
                raise ValueError(
                    f"--dataset {dataset_path} does not contain dataset_dict.json (reconstruct Arrow dataset first)"
                )
            screen_arg = getattr(args, "screen", None)
            screen_path = Path(screen_arg) if screen_arg is not None else screen.SCREEN_FILE
            if screen_arg is not None:
                screen.load_screen(screen_path)
            else:
                screen.load_screen()
            uploads = {"dataset": dataset_path, "screen.jsonl": screen_path}
            results: tuple[str, ...] = (
                "train_report.json", "screen_step0.json", "stage1.json", "stage2.json",
                "trainer_metrics_stage1.json", "trainer_metrics_stage2.json", PUBLISHED_RECORD,
            )  # fmt: skip
        else:
            bundle, uploads, results = deploy_bundle(args.target, bench_trials=not args.no_bench, run_tag=args.run_tag)
        record = bundles.launch(
            bundle, args.bucket, uploads, submit=args.submit, wait=args.wait, spent_dollars=args.spent_dollars,
            results=results, out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )
    except (ValueError, RuntimeError, OSError) as error:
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
    submitting.add_argument("--spent-dollars", type=float, default=0.0, help="HF dollars this run already spent")
    submitting.add_argument("--set", action="append", default=[], help="key=value changing the recipe's Halo part")
    submitting.add_argument("--stop-at-step", type=int, default=None, help="the smoke: pause here, resume briefly")
    submitting.add_argument("--target", default=DEPLOY_TARGET, help="what the deploy stage serves")
    submitting.add_argument("--no-bench", action="store_true", help="deploy without the serving trials")
    submitting.add_argument("--run-tag", default=None, help="a plain name for the deploy run's bucket folder")
    submitting.add_argument("--master-sha256", default=None, help="override Stage-1 decoder master SHA-256 for a fresh retraining run")
    submitting.add_argument("--affine-params-sha256", default=None, help="override Stage-2 affine params SHA-256 for a fresh retraining run")
    submitting.add_argument("--step0-sha256", default=None, help="override Stage-2 step-0 snapped decoder SHA-256 for a fresh retraining run")
    submitting.add_argument("--dataset", type=Path, default=None, help="optional path to reconstructed Arrow DatasetDict")
    submitting.add_argument("--screen", type=Path, default=None, help="optional path to step-125 behavioral screen JSONL")
    running = commands.add_parser("train-job", help="inside the h200 job")
    running.add_argument("--dataset", required=True)
    running.add_argument("--master", required=True)
    running.add_argument("--affine-params", required=True)
    running.add_argument("--publish-dir", required=True)
    running.add_argument("--set", action="append", default=[])
    running.add_argument("--stop-at-step", type=int, default=None)
    running.add_argument("--bucket", default=None, help="the bucket behind the mount, to confirm what it holds")
    running.add_argument("--remote", default=None, help="the publish directory's path in that bucket")
    running.add_argument("--master-sha256", default=None)
    running.add_argument("--affine-params-sha256", default=None)
    running.add_argument("--step0-sha256", default=None)
    running.add_argument("--screen", type=Path, default=None, help="optional path to step-125 screen.jsonl (default: /tmp/bundle_io/screen.jsonl)")
    staging = commands.add_parser("stage-job", help="inside the job: one run of Halo's SFT script")
    staging.add_argument("--dataset", required=True)
    staging.add_argument("--output-dir", required=True)
    staging.add_argument("--metrics", required=True)
    staging.add_argument("--set", action="append", default=[])
    staging.add_argument("--stop-at-step", type=int, default=None)
    staging.add_argument("--resume", default=None, help="the checkpoint directory to resume from")
    screening = commands.add_parser("screen-job", help="inside the job: answer the screen")
    screening.add_argument("--screen", required=True)
    screening.add_argument("--checkpoint", default=None)
    screening.add_argument("--limit-math", type=int, default=None)
    screening.add_argument("--limit-mcq", type=int, default=None)
    screening.add_argument("--max-new-tokens-math", type=int, default=None, help="a smoke's shorter cap")
    screening.add_argument("--max-new-tokens-mcq", type=int, default=None)
    for command in (staging, screening):
        command.add_argument("--stock", required=True)
        command.add_argument("--master", required=True)
        command.add_argument("--affine-params", required=True)
        command.add_argument("--out", required=True)
        command.add_argument("--master-sha256", default=None)
        command.add_argument("--affine-params-sha256", default=None)
        command.add_argument("--step0-sha256", default=None)
    args = parser.parse_args(argv)
    handlers = {"submit": submit, "train-job": train_job, "stage-job": stage_job, "screen-job": screen_job}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
