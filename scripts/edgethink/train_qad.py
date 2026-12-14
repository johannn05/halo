"""Quantization-aware distillation of the W3 student from the BF16 teacher (Gate 4, and the Path C safety net).

    python scripts/edgethink/train_qad.py configs/edgethink/recipes/qad_w3_g64.yaml --dry-run-config
    python scripts/edgethink/train_qad.py configs/edgethink/recipes/qad_w3_g64.yaml [-- --max_steps=50]
    python scripts/edgethink/train_qad.py configs/edgethink/recipes/qad_w3_g64.yaml --mode cached_teacher

Two modes, chosen by ``edgethink.mode`` or ``--mode``:

``halo_trainer``
    Halo's own ``scripts/training/distillation/teacher_distill.py`` and ``DistributedTeacherDistillationTrainer``,
    with one name replaced at runtime: the student loader is followed by ``wrap_decoder_linears`` on
    ``model.language_model`` (exactly 258 linears, no manifest violation). The teacher is loaded by Halo, frozen
    and unwrapped. The recipe must ask for the chunked loss, ``distill_loss: kl_divergence`` and ``distill_topk: 64``.
    Nothing under ``halo/`` is edited.

``cached_teacher``
    A single-GPU loop over a teacher cache (``data.teacher_cache``) with ``objectives.chunked_qad_loss``, our
    ``AdamWBF16`` and resumable checkpoints. It does not use Halo's trainer; whether a stage trained this way
    satisfies the competition's "trained with Halo" rule is not settled, so it is the fallback, not the default.

Checkpoints are resumable in both modes: BF16 master weights with optimizer, schedule and RNG state, and the
quantizer settings in ``edgethink_quantizer.json`` beside them. A recipe with ``save_only_model: true`` is refused.

``--exploratory-quantizer <file>`` (``halo_trainer`` mode) trains a diagnostic on another quantizer than the
recipe's: bits by module kind, group size 32, clipping factors fixed from a calibration file
(``quantization/fixed_clip.py``). The recipe and the manifest stay on the locked grid; the run's sidecar binds the
file by SHA-256, and a resume under any other quantizer is refused.

``--dry-run-config`` validates the recipe and prints the plan without loading a model; it runs on a CPU.
Neither training mode has been run on the real model.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import launcher_common as common  # noqa: E402

TEACHER_DISTILL_SCRIPT = "scripts/training/distillation/teacher_distill.py"
MODES = ("halo_trainer", "cached_teacher")
REQUIRED_HALO = {
    "use_chunked_distillation_loss": True,
    "distill_loss": "kl_divergence",  # Halo's name for forward KL(teacher || student)
    "distill_topk": 64,
    "save_only_model": False,
    "attn_implementation": "sdpa",
}


def validate_qad_recipe(halo: Mapping[str, Any], edge: Mapping[str, Any], mode: str) -> dict[str, Any]:
    """Check a QAD recipe and return the plan. Raises :class:`launcher_common.RecipeError` listing every problem."""
    problems = []
    if edge.get("stage") != "qad":
        problems.append(f"edgethink.stage is {edge.get('stage')!r}, this launcher runs stage 'qad'")
    if mode not in MODES:
        problems.append(f"mode is {mode!r}, expected one of {list(MODES)}")
    try:
        quantizer = common.quantizer_settings(edge, allow_ablation=True)
    except common.RecipeError as error:
        problems += error.problems
        quantizer = dict(common.QUANTIZER)
    for key in ("model_name_or_path", "teacher_model", "output_dir"):
        if not halo.get(key):
            problems.append(f"{key} is not set")
    if halo.get("use_peft"):
        problems.append("use_peft is set: QAD trains the master weights of the wrapped linears, not an adapter")
    if halo.get("lowp_precision") not in (None, "bf16"):
        problems.append("lowp_precision is set: Halo's low-precision kernels are not the W3 quantizer")
    if halo.get("save_strategy") == "no":
        problems.append("save_strategy is 'no': a QAD run must be resumable")
    if mode == "halo_trainer":
        problems += common.check_values(halo, REQUIRED_HALO)
    cached = dict(edge.get("cached_teacher") or {})
    if mode == "cached_teacher":
        for key in ("cache_dir", "steps", "learning_rate", "save_every"):
            if cached.get(key) in (None, ""):
                problems.append(f"edgethink.cached_teacher.{key} is not set")
    start = common.start_settings(halo, edge, problems)
    if start and mode != "halo_trainer":
        problems.append("a start checkpoint is run in halo_trainer mode only")
    if problems:
        raise common.RecipeError(problems)
    label = common.off_grid_label(quantizer)
    return {
        "stage": "qad",
        "mode": mode,
        "student": halo["model_name_or_path"],
        "teacher": halo["teacher_model"],
        "quantizer": quantizer,
        **({"exploratory": label} if label else {}),
        "output_dir": halo["output_dir"],
        "halo_script": TEACHER_DISTILL_SCRIPT if mode == "halo_trainer" else None,
        "runtime_patches": (
            [common.PER_TOWER_ATTENTION_PATCH, "load_policy_model -> wrap_decoder_linears"]
            if mode == "halo_trainer"
            else []
        ),
        "loss": (
            "chunked top-64 forward KL" if mode == "halo_trainer" else "objectives.chunked_qad_loss on cached top-k"
        ),
        "resumable": True,
        "cached_teacher": cached if mode == "cached_teacher" else None,
        **start,
    }


def run_halo_trainer(
    halo: Mapping[str, Any],
    plan: Mapping[str, Any],
    overrides: Sequence[str],
    *,
    module: Any = None,
    enable_attn: Optional[Callable[[], Any]] = None,
    smoke_metrics: Optional[Path] = None,
    stop_at_step: Optional[int] = None,
    abort_above_eval_loss: Optional[float] = None,
    abort_at_step: Optional[int] = None,
) -> dict[str, Any]:
    """Run Halo's teacher-distillation script with the student wrapped after its load. Needs the Halo image.
    ``module`` is that script, loaded, and ``enable_attn`` the per-tower attention switch; tests pass stand-ins.
    ``smoke_metrics`` also measures the run (``launcher_common.smoke_recorder``) and writes what it saw there.
    ``stop_at_step`` ends the run on the checkpoint of that step with the full run's learning-rate schedule
    (``launcher_common.staged_runner``); a later run resumes from it with ``resume_from_checkpoint``."""
    state: dict[str, Any] = {}
    common.enable_per_tower_attention(state, enable_attn)  # the student and the frozen teacher both load E4B
    config_path = common.write_halo_config(halo)
    if module is None:
        script = common.halo_script(TEACHER_DISTILL_SCRIPT)
        module = common.load_script_module(script, "edgethink_halo_teacher_distill")
    extra = {"stage": "qad", "mode": plan["mode"]}
    if plan.get("exploratory"):
        extra["exploratory"] = plan["exploratory"]
    sidecar = (Path(plan["output_dir"]), extra)  # written once the model is loaded
    spec = plan.get("exploratory_quantizer")
    if plan.get("start_checkpoint"):
        patches = {
            "load_policy_model": lambda original: common.start_checkpoint_loader(
                original, plan["quantizer"], spec, state, sidecar, plan, halo.get("resume_from_checkpoint")
            )
        }
    elif spec is None:
        resume_from = halo.get("resume_from_checkpoint")
        if resume_from:
            common.reject_exploratory_checkpoint(
                Path(plan["output_dir"]) / "checkpoint" if resume_from is True else Path(str(resume_from))
            )
        patches = {
            "load_policy_model": lambda original: common.wrapping_loader(original, plan["quantizer"], state, sidecar)
        }
    else:
        patches = {
            "load_policy_model": lambda original: common.exploratory_loader(
                common.wrapping_loader(original, plan["quantizer"], state), spec, state, sidecar,
                halo.get("resume_from_checkpoint"),
            )
        }
    staged = common.staged_runner(state, stop_at_step, abort_above_eval_loss, abort_at_step)
    if smoke_metrics is not None:
        recorder = common.smoke_recorder(Path(smoke_metrics), state)
        patches["run_trainer"] = lambda original: recorder(staged(original))  # the record holds the stage's end
    else:
        patches["run_trainer"] = staged
    common.run_patched_script(module, [str(config_path), *overrides], patches, script_name=TEACHER_DISTILL_SCRIPT)
    return state


def load_exploratory_spec(path: Path) -> dict[str, Any]:
    """The exploratory quantizer of a configuration file (``quantization.fixed_clip.load_exploratory_quantizer``)."""
    from quantization.fixed_clip import load_exploratory_quantizer  # noqa: PLC0415

    return load_exploratory_quantizer(path)


def trace_order(num_traces: int, step: int, seed: int) -> int:
    """The trace trained at ``step``: a fresh seeded permutation per epoch, derived from the step counter alone."""
    epoch, position = divmod(step, num_traces)
    order = list(range(num_traces))
    random.Random(f"{seed}:{epoch}").shuffle(order)
    return order[position]


def run_cached_teacher_qad(
    adapter: Any,
    reader: Any,
    out_dir: Path,
    *,
    steps: int,
    learning_rate: float,
    save_every: int,
    seed: int = 0,
    chunk_size: int = 256,
    resume_from: Optional[Path] = None,
    quantizer: Mapping[str, Any] = common.QUANTIZER,
) -> dict[str, Any]:
    """Train a wrapped model on cached teacher top-k distributions, one trace per step, with resumable checkpoints.

    ``adapter`` exposes ``model``, ``hidden_fn(input_ids, attention_mask)``, ``lm_head`` and ``softcap`` (the
    interface of ``gate12_probe.ProbeModel``) and is already wrapped. A checkpoint holds the master weights and
    the optimizer, schedule and RNG state; resuming from it continues bit for bit.
    """
    import torch  # noqa: PLC0415

    from objectives import chunked_qad_loss  # noqa: PLC0415
    from quantization import (  # noqa: PLC0415
        AdamWBF16,
        build_cosine_warmup_scheduler,
        load_training_checkpoint,
        save_training_checkpoint,
    )

    if steps < 1 or save_every < 1 or len(reader) < 1:
        raise ValueError("steps and save_every must be positive, and the teacher cache must hold a trace")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = next(adapter.model.parameters()).device
    optimizer = AdamWBF16([p for p in adapter.model.parameters() if p.requires_grad], lr=learning_rate, seed=seed)
    scheduler = build_cosine_warmup_scheduler(optimizer, total_steps=steps)
    start = 0
    if resume_from is not None:
        restored = load_training_checkpoint(resume_from, model=adapter.model, optimizer=optimizer, scheduler=scheduler)
        start = int(restored["step"])
    common.write_quantizer_sidecar(out_dir, quantizer, {"stage": "qad", "mode": "cached_teacher"})

    losses, saved = [], []
    for step in range(start, steps):
        trace = reader.get_trace(trace_order(len(reader), step, seed))
        input_ids = trace["token_ids"].to(device=device, dtype=torch.long).unsqueeze(0)
        hidden = adapter.hidden_fn(input_ids, torch.ones_like(input_ids))
        loss = chunked_qad_loss(
            hidden,
            input_ids[:, 1:],
            trace["completion_mask"].to(device=device, dtype=torch.bool).unsqueeze(0),
            adapter.lm_head,
            teacher_topk_logprobs=trace["topk_logprobs"].to(device=device, dtype=torch.float32).unsqueeze(0),
            teacher_topk_indices=trace["topk_indices"].to(device=device, dtype=torch.long).unsqueeze(0),
            final_norm=None,
            softcap=adapter.softcap,
            chunk_size=chunk_size,
        )
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if (step + 1) % save_every == 0 or step + 1 == steps:
            path = out_dir / f"qad_step_{step + 1}.pt"
            save_training_checkpoint(
                path,
                model=adapter.model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step + 1,
                version_id=step + 1,
                arm_name="qad_cached_teacher",
                bits=quantizer["bits"],
                group_size=quantizer["group_size"],
            )
            saved.append(str(path))
    return {"first_step": start, "last_step": steps, "losses": losses, "checkpoints": saved}


def run_cached_mode(plan: Mapping[str, Any], resume_from: Optional[Path]) -> dict[str, Any]:
    """The cached-teacher loop on the real model. Needs a GPU; not run here."""
    from data import TeacherCacheReader  # noqa: PLC0415

    probe = common.load_script_module(SCRIPTS / "gate12_probe.py", "edgethink_gate12_probe")
    cached = plan["cached_teacher"]
    reader = TeacherCacheReader(cached["cache_dir"])
    reader.verify_checksums()
    adapter = probe.load_real_probe_model(plan["student"], cached.get("revision") or probe.MODEL_REVISION, "cuda:0")
    common.wrap_student(adapter.model, plan["quantizer"])
    return run_cached_teacher_qad(
        adapter,
        reader,
        Path(plan["output_dir"]),
        steps=int(cached["steps"]),
        learning_rate=float(cached["learning_rate"]),
        save_every=int(cached["save_every"]),
        seed=int(cached.get("seed", 0)),
        resume_from=resume_from,
        quantizer=plan["quantizer"],
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--mode", choices=MODES, default=None, help="overrides edgethink.mode")
    parser.add_argument("--dry-run-config", action="store_true", help="validate the recipe and print the plan")
    parser.add_argument("--resume-from", type=Path, default=None, help="cached_teacher mode: checkpoint to continue")
    parser.add_argument("--set", action="append", default=[], help="key=value (YAML) changing the recipe's Halo part")
    parser.add_argument("--smoke-metrics", type=Path, default=None, help="measure the run and write a JSON record")
    parser.add_argument(
        "--stop-at-step", type=int, default=None,
        help="halo_trainer mode: stop right after the checkpoint of this step, keeping the full run's schedule",
    )  # fmt: skip
    parser.add_argument(
        "--abort-if-eval-loss-above", type=float, default=None,
        help="halo_trainer mode: end the run when a held-out loss is above this (the untrained student's)",
    )  # fmt: skip
    parser.add_argument("--abort-at-step", type=int, default=None, help="apply that threshold at this step only")
    parser.add_argument(
        "--exploratory-group-size", type=int, default=None,
        help="a diagnostic run on another quantizer group size than the recipe's; never a candidate",
    )  # fmt: skip
    parser.add_argument(
        "--exploratory-quantizer", type=Path, default=None,
        help="a diagnostic run on the quantizer of this file (bits by kind, group size, fixed clipping factors)",
    )  # fmt: skip
    parser.add_argument("overrides", nargs="*", help="after --: overrides handed to Halo's script")
    args = parser.parse_args(argv)

    halo, edge = common.load_recipe(args.recipe)
    mode = args.mode or edge.get("mode") or "halo_trainer"
    try:
        common.apply_sets(halo, args.set)
        plan = validate_qad_recipe(halo, edge, mode)
    except common.RecipeError as error:
        for problem in error.problems:
            print(f"recipe problem: {problem}")
        return 2
    if args.exploratory_group_size is not None:
        # The recipe and the manifest stay on their grid; this run is labelled wherever it writes.
        if mode != "halo_trainer" or args.exploratory_group_size < 1:
            print("recipe problem: --exploratory-group-size needs halo_trainer mode and a positive size")
            return 2
        plan["quantizer"] = {**plan["quantizer"], "group_size": args.exploratory_group_size}
        plan.pop("exploratory", None)
        label = common.off_grid_label(plan["quantizer"])
        if label:
            plan["exploratory"] = label
    if plan.get("start_checkpoint"):
        # The start checkpoint's own run fixed the quantizer: the recipe names it, not the command line.
        if args.exploratory_quantizer is not None or args.exploratory_group_size is not None:
            print("recipe problem: a recipe with edgethink.start_checkpoint takes no --exploratory-* option")
            return 2
        plan["exploratory_quantizer"] = load_exploratory_spec(Path(plan["exploratory_quantizer"]))
        plan["exploratory"] = f"{plan['exploratory']}: from {plan['start_checkpoint']}, not the active grid"
    if args.exploratory_quantizer is not None:
        problems = []
        if mode != "halo_trainer" or args.exploratory_group_size is not None:
            problems.append("--exploratory-quantizer needs halo_trainer mode and no --exploratory-group-size")
        try:
            spec = load_exploratory_spec(args.exploratory_quantizer)
        except (OSError, ValueError) as error:
            problems.append(f"--exploratory-quantizer: {error}")
        else:
            # The clipping factors were calibrated on the stock weights: a run under them starts there.
            bound = {"model_name_or_path": spec["stock_model"], "model_revision": spec["stock_revision"]}
            for key, wanted in bound.items():
                if halo.get(key) != wanted:
                    problems.append(f"{key} is {halo.get(key)!r}, the exploratory quantizer binds {wanted!r}")
            plan["exploratory_quantizer"] = spec
            plan["exploratory"] = f"{spec['name']}: {spec['status']}, not the active grid"
        if problems:
            for problem in problems:
                print(f"recipe problem: {problem}")
            return 2
    print(json.dumps(plan, indent=2))
    if args.dry_run_config:
        print("dry run: the recipe is valid; nothing was loaded")
        return 0
    if mode == "halo_trainer":
        state = run_halo_trainer(
            halo, plan, args.overrides, smoke_metrics=args.smoke_metrics, stop_at_step=args.stop_at_step,
            abort_above_eval_loss=args.abort_if_eval_loss_above, abort_at_step=args.abort_at_step,
        )
        if state.get("aborted"):
            print(f"ABORTED at {state['aborted']}")
            return 1
        print(f"wrapped {state['manifest']['wrap']['num_wrapped_modules']} decoder linears; training finished")
        stopped = state.get("stopped_at_step")
        print(f"stopped at step {stopped} by --stop-at-step" if stopped else f"ran to step {state.get('final_step')}")
        print(f"final checkpoint: {state.get('final_checkpoint')}")
        if state.get("stopped_without_checkpoint"):
            print("the trainer wrote no checkpoint at the stop step")
            return 1
    else:
        result = run_cached_mode(plan, args.resume_from)
        print(f"steps {result['first_step']}-{result['last_step']}, checkpoints {result['checkpoints']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
