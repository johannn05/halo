"""Shared pieces of the EdgeThink training launchers.

A launcher runs one of Halo's own training scripts, unchanged on disk, with a few of the names that script
imported replaced at runtime: the model loader is followed by the W3 wrapper, and so on. A recipe is a Halo
config plus one ``edgethink:`` block of our settings. Halo refuses a config key it does not declare, so the block
is split off and Halo is handed the rest.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODEL_ID = "google/gemma-4-E4B-it"
EDGETHINK_KEY = "edgethink"
# The quantizer of docs/preregistration.md section 2 with the group size of the amendment's section 9 (64, was
# 128). A recipe may restate these values; it may not change them.
QUANTIZER = {
    "bits": 3,
    "group_size": 64,
    "allowed_target_prefixes": ["model.language_model"],
    "expected_wrapped_linears": 258,
}
# The pre-registered group size, kept so the W3 g=128 runs of the ablation ladder stay reproducible. Only a
# distillation recipe may ask for it, and a run on it is labelled wherever it writes.
ABLATION_GROUP_SIZES = (128,)
QUANTIZER_SIDECAR = "edgethink_quantizer.json"
STEP0_SNAP_KEY = "step0_snapped_decoder_linear_sha256"
# A run that starts from a checkpoint of an exploratory run (GRPO from a pilot, or a later distillation stage)
START_KEYS = ("exploratory_quantizer", "start_checkpoint", "start_snap_sha256")
START_SNAP_KEY = "start_snapped_decoder_linear_sha256"


class RecipeError(ValueError):
    """A recipe that does not satisfy what its stage requires. The message lists every problem."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def load_recipe(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(Halo config, edgethink block)`` of a recipe file."""
    import yaml  # noqa: PLC0415 - PyYAML ships with the Halo image; importing this module must not need it

    recipe = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(recipe, dict):
        raise RecipeError([f"{path} is not a mapping"])
    return split_recipe(recipe)


def split_recipe(recipe: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    edge = recipe.get(EDGETHINK_KEY) or {}
    if not isinstance(edge, dict):
        raise RecipeError([f"the {EDGETHINK_KEY} block must be a mapping"])
    return {key: value for key, value in recipe.items() if key != EDGETHINK_KEY}, dict(edge)


def quantizer_settings(edge: Mapping[str, Any], *, allow_ablation: bool = False) -> dict[str, Any]:
    """The quantizer a recipe asks for, which has to be the active W3 g=64 grid on the 258 decoder linears.
    With ``allow_ablation`` the group size may also be one of ``ABLATION_GROUP_SIZES``."""
    asked = dict(edge.get("quantizer") or {})
    ablation = allow_ablation and asked.get("group_size") in ABLATION_GROUP_SIZES
    wanted = {**QUANTIZER, "group_size": asked["group_size"]} if ablation else dict(QUANTIZER)
    different = {key: value for key, value in asked.items() if key in wanted and value != wanted[key]}
    unknown = sorted(set(asked) - set(QUANTIZER))
    problems = [
        f"quantizer.{key} is {value!r}, the frozen value is {QUANTIZER[key]!r}" for key, value in different.items()
    ]
    problems += [f"quantizer.{key} is not a quantizer setting" for key in unknown]
    if problems:
        raise RecipeError(problems)
    return wanted


def off_grid_label(quantizer: Mapping[str, Any]) -> Optional[str]:
    """What a run on another group size than the active one is called wherever it writes; ``None`` on the grid."""
    size, active = quantizer["group_size"], QUANTIZER["group_size"]
    if size == active:
        return None
    kind = "the pre-registered ablation grid" if size in ABLATION_GROUP_SIZES else "a diagnostic"
    return f"group_size {size}: {kind}, not the active W3 g={active} grid"


def check_values(
    config: Mapping[str, Any], required: Mapping[str, Any], *, where: str = ""
) -> list[str]:
    """One problem per required key that is missing or holds another value. A callable requirement is a predicate
    with its description in ``__doc__``."""
    problems = []
    for key, wanted in required.items():
        if key not in config:
            problems.append(f"{where}{key} is not set")
        elif callable(wanted):
            if not wanted(config[key]):
                problems.append(f"{where}{key} is {config[key]!r}: {wanted.__doc__}")
        elif config[key] != wanted or type(config[key]) is not type(wanted):
            problems.append(f"{where}{key} is {config[key]!r}, required {wanted!r}")
    return problems


def wrap_student(model: Any, quantizer: Mapping[str, Any] = QUANTIZER) -> dict[str, Any]:
    """Wrap the decoder linears to the W3 grid and require the exact layer count and a clean manifest."""
    from quantization import wrap_decoder_linears  # noqa: PLC0415

    manifest = wrap_decoder_linears(
        model,
        bits=quantizer["bits"],
        group_size=quantizer["group_size"],
        allowed_target_prefixes=tuple(quantizer["allowed_target_prefixes"]),
    )
    wrapped, violations = manifest["wrap"]["num_wrapped_modules"], manifest["summary"]["violations"]
    if wrapped != quantizer["expected_wrapped_linears"] or violations:
        raise RuntimeError(
            f"wrapped {wrapped} decoder linears with {len(violations)} manifest violations; "
            f"expected exactly {quantizer['expected_wrapped_linears']} and none"
        )
    return manifest


def wrapping_loader(
    original: Callable[..., Any],
    quantizer: Mapping[str, Any],
    state: dict[str, Any],
    sidecar: Optional[tuple[Path, Mapping[str, Any]]] = None,
) -> Callable[..., Any]:
    """Halo's model loader, followed by the W3 wrapper.

    Works for a loader that returns ``(model, tokenizer)`` and for one that returns an object with ``.model`` and
    ``.tokenizer``. The wrapped model, the tokenizer and the wrap manifest are left in ``state`` for later patches.

    ``sidecar`` is ``(output_dir, extra)``: the quantizer sidecar is written there once the model is loaded and
    wrapped. Not earlier: Halo refuses to start a run in an output directory that is not empty, and checks that
    before it loads a model. A sidecar written at launch stopped the first Gate 4 run at that check.
    """

    def load(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        # Halo's distillation loader returns a named tuple of four fields (PolicyLoad: model, processing_class,
        # tokenizer, is_vlm); its GRPO loader returns a plain (model, tokenizer) pair.
        if hasattr(result, "model"):
            model, tokenizer = result.model, getattr(result, "tokenizer", None)
        else:
            model, tokenizer = result[0], result[1]
        state["manifest"] = wrap_student(model, quantizer)
        state["model"], state["tokenizer"] = model, tokenizer
        if sidecar is not None:
            state["sidecar"] = str(write_quantizer_sidecar(Path(sidecar[0]), quantizer, dict(sidecar[1])))
        return result

    return load


def apply_sets(halo: dict[str, Any], sets: Sequence[str]) -> dict[str, Any]:
    """Apply ``key=value`` settings to the Halo part of a recipe, the value read as YAML.

    Halo's own command line cannot set every key (``dataset`` is one it refuses), so a smoke run or a pilot changes
    the recipe itself, before it is validated and written out, and the plan printed at launch shows the result.
    """
    import yaml  # noqa: PLC0415

    for item in sets:
        key, separator, text = item.partition("=")
        if not separator or not key.strip():
            raise RecipeError([f"--set takes key=value, got {item!r}"])
        if key.strip() == EDGETHINK_KEY:
            raise RecipeError([f"--set cannot change the {EDGETHINK_KEY} block"])
        halo[key.strip()] = yaml.safe_load(text)
    return halo


def _layer_gradients(model: Any) -> dict[str, int]:
    """How many wrapped master weights hold a gradient, a finite one, and one that is not all zero."""
    import torch  # noqa: PLC0415

    from quantization import STEQuantizedLinear  # noqa: PLC0415

    layers = [module for module in model.modules() if isinstance(module, STEQuantizedLinear)]
    grads = [layer.weight.grad for layer in layers]
    present = [grad for grad in grads if grad is not None]
    return {
        "wrapped": len(layers),
        "with_gradient": len(present),
        "finite": sum(bool(torch.isfinite(grad).all()) for grad in present),
        "nonzero": sum(bool(grad.ne(0).any()) for grad in present),
    }


def _module_facts(module: Any) -> Optional[dict[str, Any]]:
    """Class, wrapped-layer count, trainable parameters and dtype of a model the trainer holds."""
    if module is None or not hasattr(module, "parameters"):
        return None
    from quantization import STEQuantizedLinear  # noqa: PLC0415

    parameters = list(module.parameters())
    return {
        "class": type(module).__name__,
        "wrapped_linears": sum(isinstance(child, STEQuantizedLinear) for child in module.modules()),
        "parameters": sum(parameter.numel() for parameter in parameters),
        "trainable_parameters": sum(parameter.numel() for parameter in parameters if parameter.requires_grad),
        "dtypes": sorted({str(parameter.dtype) for parameter in parameters}),
        "training_mode": bool(getattr(module, "training", False)),
    }


def smoke_recorder(path: Path, state: dict[str, Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """A replacement for a Halo script's ``run_trainer`` that measures the run and writes what it saw to ``path``.

    It adds one callback to the trainer and changes nothing else. Recorded: the trainer, optimizer and model
    classes, the frozen teacher if the trainer has one, per step the wall-clock time and the peak allocated and
    reserved GPU memory, before each optimizer step how many wrapped layers hold a finite and a non-zero gradient,
    and every log line the trainer emits. The file is written even when the run raises.
    """

    def factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def run(trainer: Any, *args: Any, **kwargs: Any) -> Any:
            import torch  # noqa: PLC0415
            import transformers  # noqa: PLC0415

            record: dict[str, Any] = {"steps": [], "gradients": [], "logs": [], "error": None}

            class Recorder(transformers.TrainerCallback):
                def on_train_begin(self, args, trainer_state, control, **kw):
                    record["train_started"] = time.monotonic()
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()

                def on_step_begin(self, args, trainer_state, control, **kw):
                    record["_step_started"] = time.monotonic()

                def on_pre_optimizer_step(self, args, trainer_state, control, model=None, **kw):
                    if model is not None and len(record["gradients"]) < 8:
                        record["gradients"].append({"step": trainer_state.global_step + 1, **_layer_gradients(model)})

                def on_step_end(self, args, trainer_state, control, **kw):
                    now = time.monotonic()
                    cuda = torch.cuda.is_available()
                    record["steps"].append(
                        {
                            "step": trainer_state.global_step,
                            "seconds": round(now - record.get("_step_started", now), 3),
                            "seconds_since_train_begin": round(now - record["train_started"], 3),
                            "peak_allocated": int(torch.cuda.max_memory_allocated()) if cuda else None,
                            "peak_reserved": int(torch.cuda.max_memory_reserved()) if cuda else None,
                        }
                    )

                def on_log(self, args, trainer_state, control, logs=None, **kw):
                    record["logs"].append({"step": trainer_state.global_step, **dict(logs or {})})

            trainer.add_callback(Recorder())
            record["trainer_class"] = type(trainer).__name__
            record["student"] = _module_facts(getattr(trainer, "model", None))
            record["teacher"] = _module_facts(getattr(trainer, "teacher_model", None))
            started = time.monotonic()
            try:
                return original(trainer, *args, **kwargs)
            except BaseException as error:
                record["error"] = f"{type(error).__name__}: {error}"[:2000]
                raise
            finally:
                optimizer = getattr(trainer, "optimizer", None)
                record["optimizer_class"] = (
                    None if optimizer is None else f"{type(optimizer).__module__}.{type(optimizer).__name__}"
                )
                record["run_seconds"] = round(time.monotonic() - started, 3)
                record["global_step"] = int(getattr(getattr(trainer, "state", None), "global_step", -1))
                record["manifest_wrapped"] = (state.get("manifest") or {}).get("wrap", {}).get("num_wrapped_modules")
                for key in ("stopped_at_step", "stopped_without_checkpoint", "final_checkpoint", "final_step",
                            "aborted"):
                    record[key] = state.get(key)
                history = getattr(getattr(trainer, "state", None), "log_history", None)
                record["log_history_entries"] = len(history) if history is not None else None
                record["max_steps"] = int(getattr(getattr(trainer, "state", None), "max_steps", -1))
                advantages = state.get("advantages")
                if advantages is not None:
                    record["advantages"] = {
                        "class": type(advantages).__name__,
                        "calls": int(getattr(advantages, "calls", -1)),
                        "divisor": float(advantages.divisor),
                        "batch_std": float(advantages.batch_std),
                    }
                    record["advantages_check"] = state.get("advantages_check")
                if torch.cuda.is_available():
                    record["device"] = torch.cuda.get_device_name(0)
                    record["device_total_memory"] = int(torch.cuda.get_device_properties(0).total_memory)
                record.pop("_step_started", None)
                record.pop("train_started", None)
                state["smoke"] = record
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")

        return run

    return factory


EVAL_BASELINE_FILE = "edgethink_eval_baseline.json"


def staged_runner(
    state: dict[str, Any],
    stop_at_step: Optional[int] = None,
    abort_above_eval_loss: Optional[float] = None,
    abort_at_step: Optional[int] = None,
    abort_eval_loss_jump: Optional[float] = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """A replacement for a Halo script's ``run_trainer`` for a run made in stages.

    ``stop_at_step`` ends training right after the checkpoint of that step is written. Nothing else about the run
    changes: the trainer still plans the whole schedule, so the learning rate at every step is the one the full
    run has there, and a later run resumed from that checkpoint continues the same curve. (``max_steps`` would
    instead compress the schedule into the stage and decay the rate to zero at its end.) The trainer is told to save
    at that step whatever its ``save_steps``: a resumed trainer keeps the save cadence of its checkpoint.

    A run that reaches its last step leaves its final weights on disk: the trainer's own ``checkpoint-<step>`` when
    it wrote one, otherwise ``final-step-<step>`` written here. ``state`` receives ``stopped_at_step`` and
    ``final_checkpoint``.

    Every run is also guarded: a training or held-out loss that is not finite ends it, and so does a held-out
    loss above ``abort_above_eval_loss`` when that is given (the loss of the untrained student: a run that is
    worse than no training is not continued). With ``abort_at_step`` the threshold is applied at that step's
    evaluation alone. With ``abort_eval_loss_jump`` the step-0 held-out loss is recorded beside the run
    (``edgethink_eval_baseline.json``, reloaded on resume) and any later evaluation above
    ``step0_eval_loss + abort_eval_loss_jump`` ends the run. ``state["aborted"]`` then says why.
    """

    def factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def run(trainer: Any, *args: Any, **kwargs: Any) -> Any:
            import transformers  # noqa: PLC0415

            arguments = trainer.args
            baseline_path = Path(arguments.output_dir) / EVAL_BASELINE_FILE
            if abort_eval_loss_jump is not None and baseline_path.is_file():
                recorded = json.loads(baseline_path.read_text(encoding="utf-8"))
                if isinstance(recorded.get("step0_eval_loss"), (int, float)):
                    state["step0_eval_loss"] = float(recorded["step0_eval_loss"])

            class Guard(transformers.TrainerCallback):
                def _abort(self, control, trainer_state, reason):
                    control.should_training_stop = True
                    state.setdefault("aborted", f"step {int(trainer_state.global_step)}: {reason}")
                    return control

                def on_log(self, args, trainer_state, control, logs=None, **kw):
                    loss = (logs or {}).get("loss")
                    if isinstance(loss, (int, float)) and not math.isfinite(loss):
                        return self._abort(control, trainer_state, f"training loss is {loss}")
                    return control

                def on_evaluate(self, args, trainer_state, control, metrics=None, **kw):
                    loss = (metrics or {}).get("eval_loss")
                    if isinstance(loss, (int, float)):
                        if not math.isfinite(loss):
                            return self._abort(control, trainer_state, f"held-out loss is {loss}")
                        step = int(trainer_state.global_step)
                        if step == 0 and "step0_eval_loss" not in state:
                            state["step0_eval_loss"] = float(loss)
                            if abort_eval_loss_jump is not None:
                                baseline_path.parent.mkdir(parents=True, exist_ok=True)
                                baseline_path.write_text(
                                    json.dumps({"step0_eval_loss": float(loss), "step": 0}, indent=2) + "\n",
                                    encoding="utf-8",
                                )
                        checked = abort_at_step is None or step == abort_at_step
                        if abort_above_eval_loss is not None and checked and loss > abort_above_eval_loss:
                            return self._abort(
                                control, trainer_state,
                                f"held-out loss {loss:.4f} is above {abort_above_eval_loss:.4f}",
                            )
                        if (
                            abort_eval_loss_jump is not None
                            and step > 0
                            and checked
                            and isinstance(state.get("step0_eval_loss"), (int, float))
                            and loss > state["step0_eval_loss"] + abort_eval_loss_jump
                        ):
                            limit = state["step0_eval_loss"] + abort_eval_loss_jump
                            return self._abort(
                                control, trainer_state,
                                f"held-out loss {loss:.4f} jumped above step-0 baseline "
                                f"{state['step0_eval_loss']:.4f} + {abort_eval_loss_jump:.4f} ({limit:.4f})",
                            )
                    return control

            trainer.add_callback(Guard())
            if stop_at_step is not None:
                strategy = getattr(arguments.save_strategy, "value", arguments.save_strategy)
                save_steps = int(arguments.save_steps or 0)
                if stop_at_step < 1 or strategy != "steps" or save_steps < 1:
                    raise RecipeError(
                        [
                            f"--stop-at-step {stop_at_step} needs a step of at least 1 and save_strategy: steps "
                            f"(save_strategy {strategy!r}, save_steps {save_steps}): the run stops on the "
                            "checkpoint of that step"
                        ]
                    )

                class StopAtStep(transformers.TrainerCallback):
                    def on_save(self, args, trainer_state, control, **kw):
                        if trainer_state.global_step >= stop_at_step:
                            control.should_training_stop = True
                            state["stopped_at_step"] = int(trainer_state.global_step)
                        return control

                    def on_step_end(self, args, trainer_state, control, **kw):
                        if trainer_state.global_step == stop_at_step:
                            control.should_save = True
                        # Never reached when the checkpoint of stop_at_step is written; a run must not go on
                        # for a whole epoch because a trainer skipped that save.
                        if trainer_state.global_step > stop_at_step:
                            control.should_training_stop = True
                            state["stopped_at_step"] = int(trainer_state.global_step)
                            state["stopped_without_checkpoint"] = True
                        return control

                trainer.add_callback(StopAtStep())
            result = original(trainer, *args, **kwargs)
            step = int(getattr(getattr(trainer, "state", None), "global_step", 0))
            output_dir = Path(arguments.output_dir)
            checkpoint = output_dir / f"checkpoint-{step}"
            aborted = state.get("aborted") is not None
            if state.get("stopped_at_step") is None and not aborted and step > 0 and not checkpoint.is_dir():
                checkpoint = output_dir / f"final-step-{step}"
                trainer.save_model(str(checkpoint))
            state["final_checkpoint"] = str(checkpoint) if checkpoint.is_dir() else None
            state["final_step"] = step
            return result

        return run

    return factory


PER_TOWER_ATTENTION_PATCH = "enable_gemma4_audio_eager_attn (per-tower attention for E4B)"


def enable_per_tower_attention(state: dict[str, Any], enable: Optional[Callable[[], Any]] = None) -> None:
    """Make Halo's loaders build E4B with per-tower attention (``integrations.halo.enable_gemma4_audio_eager_attn``)
    before a Halo script loads a model, and leave what was done in ``state``. ``enable`` is for tests."""
    if enable is None:
        from integrations.halo import enable_gemma4_audio_eager_attn as enable  # noqa: PLC0415
    state["gemma4_attn"] = enable()


def write_halo_config(halo_config: Mapping[str, Any], directory: Optional[Path] = None) -> Path:
    """The Halo part of a recipe as a YAML file of its own, in a fresh directory outside the repository."""
    import yaml  # noqa: PLC0415

    directory = Path(directory) if directory is not None else Path(tempfile.mkdtemp(prefix="edgethink_recipe_"))
    directory.mkdir(parents=True, exist_ok=True)
    config = dict(halo_config)
    template = config.get("chat_template")
    if isinstance(template, str) and template.endswith((".jinja", ".jinja2", ".j2")):
        # A checkout made with core.autocrlf holds the template with CRLF line endings, and every line break
        # of a chat template is part of the prompt. Halo is handed a copy with LF endings.
        source = Path(template) if Path(template).is_absolute() else REPO_ROOT / template
        if not source.is_file():
            raise RecipeError([f"chat_template {template!r} is not a file in this checkout"])
        text = source.read_bytes().decode("utf-8").replace("\r\n", "\n")
        if "\r" in text:
            raise RecipeError([f"chat_template {template!r} holds a bare carriage return"])
        copy = directory / f"chat_template{source.suffix}"
        copy.write_bytes(text.encode("utf-8"))
        config["chat_template"] = str(copy)
    path = directory / "halo_config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def write_quantizer_sidecar(
    output_dir: Path, quantizer: Mapping[str, Any], extra: Optional[Mapping[str, Any]] = None
) -> Path:
    """Record the quantizer beside the checkpoints: a master-weight checkpoint alone does not say how it is snapped."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / QUANTIZER_SIDECAR
    payload = {"checkpoint_weights": "bf16_master_shadow", "quantizer": dict(quantizer), **dict(extra or {})}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def exploratory_quantizer_record(binding: Mapping[str, Any]) -> dict[str, Any]:
    """The quantizer block of an exploratory run's sidecar: the locked targets under the run's own grid and scale
    policy (``quantization.fixed_clip.apply_exploratory_quantizer``)."""
    targets = {key: QUANTIZER[key] for key in ("allowed_target_prefixes", "expected_wrapped_linears")}
    return {**targets, **dict(binding)}


def find_checkpoint_sidecar(checkpoint: Path) -> Optional[Path]:
    """The quantizer sidecar of a checkpoint: in its own directory (a pinned copy) or its run's, else ``None``."""
    for directory in (Path(checkpoint), Path(checkpoint).parent):
        if (directory / QUANTIZER_SIDECAR).is_file():
            return directory / QUANTIZER_SIDECAR
    return None


def reject_exploratory_checkpoint(checkpoint: Path) -> None:
    """Raises ``ValueError`` for a checkpoint whose sidecar records an exploratory quantizer.

    For the locked path: weights trained under another grid or scale policy are not snapped, resumed or labelled
    as the active grid's. A directory without a sidecar, or one that is no directory, passes.
    """
    sidecar = find_checkpoint_sidecar(checkpoint)
    if sidecar is None:
        return
    name = (json.loads(sidecar.read_text(encoding="utf-8")).get("quantizer") or {}).get("exploratory")
    if name:
        raise ValueError(
            f"{sidecar} records the exploratory quantizer {name!r}: {checkpoint} is read only with "
            "--exploratory-quantizer and that quantizer's file"
        )


def verify_recorded_quantizer(directory: Path, quantizer: Mapping[str, Any], *, required: bool) -> bool:
    """Whether ``directory`` holds a quantizer sidecar; one that is there must record ``quantizer`` exactly.

    Raises ``ValueError`` when the sidecar records another quantizer, and when ``required`` and there is none: a
    checkpoint that does not say how it is snapped is not resumed or exported under an exploratory quantizer.
    """
    from quantization.fixed_clip import verify_quantizer_binding  # noqa: PLC0415

    path = Path(directory) / QUANTIZER_SIDECAR
    if not path.is_file():
        if required:
            raise ValueError(f"{path} is missing: the checkpoints beside it do not say how they are snapped")
        return False
    recorded = json.loads(path.read_text(encoding="utf-8")).get("quantizer")
    if not isinstance(recorded, dict):
        raise ValueError(f"{path} holds no quantizer block")
    verify_quantizer_binding(recorded, quantizer, str(path))
    return True


def require_reference_start(sidecar: Path, spec: Mapping[str, Any]) -> str:
    """The step-0 snap digest ``sidecar`` records, which must be the reference digest of ``spec``.

    Raises ``ValueError`` otherwise: a resumed model holds trained weights, so its run's record is all that says
    the run began on the snap its clipping factors were calibrated for.
    """
    recorded = json.loads(Path(sidecar).read_text(encoding="utf-8")).get(STEP0_SNAP_KEY)
    reference = spec["reference_snapped_decoder_linear_sha256"]
    if not recorded or recorded != reference:
        raise ValueError(
            f"{sidecar} records a start on the snap {recorded}, the reference snap of {spec['name']} is "
            f"{reference}: a run is resumed only under the quantizer whose calibration it started on"
        )
    return recorded


def exploratory_loader(
    load: Callable[..., Any],
    spec: Mapping[str, Any],
    state: dict[str, Any],
    sidecar: tuple[Path, Mapping[str, Any]],
    resume_from: Any = None,
    *,
    apply: Optional[Callable[..., Any]] = None,
    verify_snap: Optional[Callable[..., str]] = None,
) -> Callable[..., Any]:
    """``load`` (``:func:`wrapping_loader``` without a sidecar) followed by the exploratory quantizer.

    The wrapped model is moved to ``spec``'s grid and scale policy. A fresh run holds the stock weights and must
    then snap to the reference digest ``spec`` records, before any step. A run from a checkpoint of this quantizer
    (``resume_from``: a resume, or a later stage such as GRPO) holds trained weights, so the sidecar beside that
    checkpoint must record this quantizer and a start on that digest (``require_reference_start``). The sidecar is
    written to ``sidecar[0]`` afterwards; one already there must record this quantizer. ``apply`` and
    ``verify_snap`` stand in for ``quantization.fixed_clip`` in tests.
    """

    def loaded(*args: Any, **kwargs: Any) -> Any:
        import torch  # noqa: PLC0415

        from quantization import fixed_clip  # noqa: PLC0415

        result = load(*args, **kwargs)
        binding = (apply or fixed_clip.apply_exploratory_quantizer)(state["model"], spec)
        quantizer = exploratory_quantizer_record(binding)
        output_dir = Path(sidecar[0])
        if resume_from:
            # A pinned copy of a checkpoint carries its run's sidecar inside it.
            checkpoint = output_dir / "checkpoint" if resume_from is True else Path(str(resume_from))
            recorded = find_checkpoint_sidecar(checkpoint)
            source = checkpoint.parent if recorded is None else recorded.parent
            verify_recorded_quantizer(source, quantizer, required=True)
            state["step0_snap_sha256"] = require_reference_start(source / QUANTIZER_SIDECAR, spec)
        else:
            device = "cuda:0" if torch.cuda.is_available() else None
            verify = verify_snap or fixed_clip.verify_reference_snap
            state["step0_snap_sha256"] = verify(state["model"], spec, device)
        verify_recorded_quantizer(output_dir, quantizer, required=False)
        extra = {**dict(sidecar[1]), STEP0_SNAP_KEY: state["step0_snap_sha256"]}
        state["sidecar"] = str(write_quantizer_sidecar(output_dir, quantizer, extra))
        state["exploratory_quantizer"] = quantizer
        return result

    return loaded


def start_settings(halo: Mapping[str, Any], edge: Mapping[str, Any], problems: list[str]) -> dict[str, Any]:
    """The exploratory quantizer and start checkpoint of a recipe, or ``{}`` when it names none. Appends to
    ``problems`` when the three keys are not given together, the quantizer file does not load, the start checkpoint
    is not ``model_name_or_path`` or the digest is not a SHA-256."""
    given = {key: edge.get(key) for key in START_KEYS if edge.get(key) is not None}
    if not given:
        return {}
    if len(given) != len(START_KEYS):
        problems.append(f"edgethink needs all of {list(START_KEYS)} or none, got {sorted(given)}")
        return {}
    from quantization.fixed_clip import load_exploratory_quantizer  # noqa: PLC0415

    try:
        spec = load_exploratory_quantizer(Path(given["exploratory_quantizer"]))
    except (OSError, ValueError) as error:
        problems.append(f"edgethink.exploratory_quantizer: {error}")
        return {}
    if halo.get("model_name_or_path") != given["start_checkpoint"]:
        problems.append(
            f"model_name_or_path {halo.get('model_name_or_path')!r} is not edgethink.start_checkpoint "
            f"{given['start_checkpoint']!r}: the run must start from the checkpoint whose snap it records"
        )
    if not (isinstance(given["start_snap_sha256"], str) and re.fullmatch("[0-9a-f]{64}", given["start_snap_sha256"])):
        problems.append("edgethink.start_snap_sha256 must be a SHA-256 in lower-case hexadecimal")
    return {**given, "exploratory": spec["name"]}


def start_snap_loader(
    load: Callable[..., Any],
    state: dict[str, Any],
    expected: str,
    *,
    resume_from: Optional[str] = None,
    exploratory: Optional[str] = None,
    digest: Optional[Callable[..., str]] = None,
) -> Callable[..., Any]:
    """``load`` followed by the snap digest of the wrapped model, which must be ``expected`` on a fresh start.

    A resume is not compared, as Halo may load the resumed checkpoint's weights as the policy: the sidecar of
    ``resume_from`` must instead record the quantizer ``exploratory`` and a start on ``expected``. ``digest`` stands
    in for ``quantization.fixed_clip.wrapped_snap_sha256`` in tests.
    """

    def loaded(*args: Any, **kwargs: Any) -> Any:
        import torch  # noqa: PLC0415

        from quantization import fixed_clip  # noqa: PLC0415

        if resume_from:
            sidecar = find_checkpoint_sidecar(Path(resume_from))
            recorded = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar else {}
            if (recorded.get("quantizer") or {}).get("exploratory") != exploratory or (
                recorded.get(START_SNAP_KEY) != expected
            ):
                raise ValueError(
                    f"{resume_from} is not a checkpoint of this run: its sidecar must record the quantizer "
                    f"{exploratory!r} and the start snap {expected}"
                )
        result = load(*args, **kwargs)
        device = "cuda:0" if torch.cuda.is_available() else None
        live = (digest or fixed_clip.wrapped_snap_sha256)(state["model"], device)
        state["start_snap_sha256"] = live
        if resume_from:
            state["start_snap_check"] = "not compared: a resume may load its checkpoint's weights"
        elif live != expected:
            raise ValueError(
                f"the wrapped start checkpoint snaps to {live}, its export snapped to {expected}: a run starts only "
                "from the weights the evaluated snap came from"
            )
        else:
            state["start_snap_check"] = "equal to the start checkpoint's snap"
        return result

    return loaded


def start_checkpoint_loader(
    load: Callable[..., Any],
    quantizer: Mapping[str, Any],
    spec: Mapping[str, Any],
    state: dict[str, Any],
    sidecar: tuple[Path, Mapping[str, Any]],
    start: Mapping[str, Any],
    resume_from: Any = None,
) -> Callable[..., Any]:
    """``load`` wrapped (``wrapping_loader``), moved to ``spec``'s grid from the start checkpoint of ``start``
    (``start_settings``), whose sidecar must record ``spec`` (``exploratory_loader``), and checked against that
    checkpoint's export snap (``start_snap_loader``). ``resume_from`` must lie under ``sidecar[0]``, the run's own
    output directory; the run's sidecar records the start checkpoint and its snap."""
    output_dir, extra = sidecar
    if resume_from and Path(output_dir).resolve() not in Path(str(resume_from)).resolve().parents:
        raise ValueError(f"{resume_from} is not a checkpoint of {output_dir}: a run resumes only from its own")
    extra = {**dict(extra), "start_checkpoint": start["start_checkpoint"], START_SNAP_KEY: start["start_snap_sha256"]}
    wrapped = exploratory_loader(
        wrapping_loader(load, quantizer, state), spec, state, (output_dir, extra), start["start_checkpoint"]
    )
    return start_snap_loader(
        wrapped, state, start["start_snap_sha256"], resume_from=resume_from and str(resume_from),
        exploratory=spec["name"],
    )  # fmt: skip


def load_script_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_patched_script(
    module: Any, argv: Sequence[str], patches: Mapping[str, Callable[[Any], Any]], *, script_name: str = "script"
) -> None:
    """Call a Halo training script's ``main`` with some of its module-level names replaced.

    Each patch maps a name the script imported to ``factory(original) -> replacement``. A name the script does not
    have is an error: it means Halo's script changed and the patch would silently do nothing. ``sys.argv`` is set
    for the script's own argument parser and restored afterwards; the names are restored as well.
    """
    missing = [name for name in patches if not hasattr(module, name)]
    if missing or not callable(getattr(module, "main", None)):
        raise RuntimeError(f"{script_name} has no {missing or ['main']}: the launcher's patches do not fit this Halo")
    originals = {name: getattr(module, name) for name in patches}
    saved_argv = sys.argv
    try:
        for name, factory in patches.items():
            setattr(module, name, factory(originals[name]))
        sys.argv = [script_name, *argv]
        teardown = getattr(module, "with_distributed_teardown", None)
        (teardown(module.main) if callable(teardown) else module.main)()
    finally:
        sys.argv = saved_argv
        for name, original in originals.items():
            setattr(module, name, original)


def halo_script(relative: str) -> Path:
    path = REPO_ROOT / relative
    if not path.exists():
        raise RuntimeError(f"Halo's {relative} is not in this checkout")
    return path
