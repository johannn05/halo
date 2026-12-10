"""Supervised fine-tuning of the wrapped student through Halo's own SFT script (Prompt 20a).

    python scripts/edgethink/train_sft.py configs/edgethink/recipes/sft_b1_step600_smoke.yaml --dry-run-config
    python scripts/edgethink/train_sft.py RECIPE --set 'dataset=[rows.jsonl]' --stop-at-step 2 --smoke-metrics m.json

Halo's ``scripts/training/sft.py`` and ``DistributedSFTTrainer``, unchanged on disk, with two names replaced at
runtime: ``load_policy_model`` is followed by the W3 wrapper (and, for a recipe naming a start checkpoint, the
exploratory quantizer of that checkpoint and the check of its export snap, as ``train_grpo.py`` path B does), and
``run_trainer`` by the staged runner (``launcher_common.staged_runner``) and optionally the smoke recorder. Halo
renders and masks the rows itself: completion-only loss after ``assistant_message_template``, the pinned training
template, rows over ``max_length`` dropped. A recipe with ``edgethink.mask_assistant_header: true`` replaces a third
name, ``_flat_text_collator``, so the structural header of each assistant turn carries no loss
(:func:`header_masking_sft_collator`). A recipe with an ``edgethink.affine_sft`` block trains on the fixed
affine W3 grid instead, from one of three step-0 masters (``affine_sft.py``; ``--affine-set`` changes that block).
``train_smpo.py`` runs Halo's SMPO script through the same pieces.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import launcher_common as common  # noqa: E402
import train_grpo  # noqa: E402

SFT_SCRIPT = "scripts/training/sft.py"
TRAIN_TEMPLATE = "configs/edgethink/gemma4_edgethink_train.jinja"
GEMMA4_MODEL_TURN = "<|turn>model\n"
MASK_HEADER_KEY = "mask_assistant_header"
AFFINE_SFT_KEY = "affine_sft"
AFFINE_SMOKE_FILE = "edgethink_affine_sft_run.json"
MASKABLE_COLLATOR = "DataCollatorForCompletionOnlyLM"
MASK_HEADER_PATCH = "_flat_text_collator -> HeaderMaskingCollator (the assistant turn header carries no loss)"
# Settings every Halo-trained stage of this project shares: the pinned template, sdpa attention, the BF16-moment
# AdamW and checkpoints that resume.
REQUIRED_SHARED = {
    "chat_template": TRAIN_TEMPLATE,
    "force_chat_template": True,
    "attn_implementation": "sdpa",
    "bf16_optimizer": True,
    "save_only_model": False,
    "padding_free": False,
}
REQUIRED_SFT = {
    **REQUIRED_SHARED,
    "train_on_completions_only": True,
    "assistant_message_template": GEMMA4_MODEL_TURN,
    "conversation_field": "messages",
    "packing": False,
    "use_liger_kernel": False,  # the model's own head, which applies final_logit_softcapping, computes the loss
}

Observer = Callable[[Any, dict], Optional[Callable[[], None]]]


def validate_recipe(
    halo: Mapping[str, Any], edge: Mapping[str, Any], *, stage: str, required: Mapping[str, Any], script: str
) -> dict[str, Any]:
    """Check a recipe for one of Halo's training scripts and return the plan. Raises
    :class:`launcher_common.RecipeError` listing every problem."""
    problems = []
    if edge.get("stage") != stage:
        problems.append(f"edgethink.stage is {edge.get('stage')!r}, this launcher runs stage {stage!r}")
    try:
        quantizer = common.quantizer_settings(edge)
    except common.RecipeError as error:
        problems += error.problems
        quantizer = dict(common.QUANTIZER)
    for key in ("model_name_or_path", "output_dir"):
        if not halo.get(key):
            problems.append(f"{key} is not set")
    if halo.get("use_peft"):
        problems.append(f"use_peft is set: {stage} trains the master weights of the wrapped linears, not an adapter")
    if halo.get("lowp_precision") not in (None, "bf16"):
        problems.append("lowp_precision is set: Halo's low-precision kernels are not the W3 quantizer")
    if halo.get("save_strategy") == "no":
        problems.append(f"save_strategy is 'no': a {stage} run must be resumable")
    problems += common.check_values(halo, required)
    start = common.start_settings(halo, edge, problems)
    if problems:
        raise common.RecipeError(problems)
    return {
        "stage": stage,
        "quantizer": quantizer,
        "student": halo["model_name_or_path"],
        "output_dir": halo["output_dir"],
        "halo_script": script,
        "runtime_patches": [
            common.PER_TOWER_ATTENTION_PATCH,
            "load_policy_model -> wrap_decoder_linears"
            + (", the exploratory quantizer and the start snap check" if start else ""),
            "run_trainer -> the staged runner (stop step, non-finite guard)",
        ],
        **start,
    }


def validate_sft_recipe(halo: Mapping[str, Any], edge: Mapping[str, Any]) -> dict[str, Any]:
    """The SFT plan; ``edgethink.mask_assistant_header`` (a boolean, absent means off) adds the collator patch,
    and an ``edgethink.affine_sft`` block makes it the plan of a fixed-affine arm."""
    mask_header = edge.get(MASK_HEADER_KEY, False)
    if not isinstance(mask_header, bool):
        raise common.RecipeError([f"edgethink.{MASK_HEADER_KEY} is {mask_header!r}, it must be true or false"])
    if AFFINE_SFT_KEY in edge:
        import affine_sft  # noqa: PLC0415 - needs torch

        plan = affine_sft.validate_recipe(halo, edge, required=REQUIRED_SFT, script=SFT_SCRIPT)
    else:
        plan = validate_recipe(halo, edge, stage="sft", required=REQUIRED_SFT, script=SFT_SCRIPT)
    if mask_header:
        plan[MASK_HEADER_KEY] = True
        plan["runtime_patches"] = [*plan["runtime_patches"], MASK_HEADER_PATCH]
    return plan


def header_masking_sft_collator(original: Callable[..., Any], holder: dict[str, Any]) -> Callable[..., Any]:
    """Patch factory for ``sft._flat_text_collator``: the collator Halo builds, wrapped so the three header tokens
    that open every supervised assistant span are ignored by the loss. The wrapper lands in ``holder["collator"]``.

    Raises when the collator does not mask completions, when the tokenizer splits the header differently, and when
    the loader uses worker processes, whose copies of the wrapper would keep the masking counts to themselves."""
    from train_qad_21b2 import GEMMA4_MODEL_HEADER_IDS, HeaderMaskingCollator  # noqa: PLC0415 - needs torch

    def build(args: Any, sft_config: Any, tokenizer: Any, *rest: Any, masks_completions: bool, **kwargs: Any) -> Any:
        if not masks_completions:
            raise RuntimeError(
                f"edgethink.{MASK_HEADER_KEY} needs the completion-only collator, and Halo's script asked for one "
                "that trains on every token; turn the setting off for this recipe"
            )
        workers = getattr(sft_config, "dataloader_num_workers", 0)
        if workers:
            raise RuntimeError(
                f"edgethink.{MASK_HEADER_KEY} counts masked headers in the collator, and dataloader_num_workers is "
                f"{workers}: set it to 0 so the counts stay in this process"
            )
        encoded = list(tokenizer.encode(GEMMA4_MODEL_TURN, add_special_tokens=False))
        if encoded != list(GEMMA4_MODEL_HEADER_IDS):
            raise ValueError(
                f"the tokenizer encodes {GEMMA4_MODEL_TURN!r} as {encoded}, the header mask expects "
                f"{list(GEMMA4_MODEL_HEADER_IDS)}"
            )
        base = original(args, sft_config, tokenizer, *rest, masks_completions=masks_completions, **kwargs)
        if type(base).__name__ != MASKABLE_COLLATOR:
            # Halo's packing and context-parallel guards test the collator's class, which the wrapper hides.
            raise RuntimeError(
                f"edgethink.{MASK_HEADER_KEY} wraps {MASKABLE_COLLATOR} only, and Halo's script built "
                f"{type(base).__name__}"
            )
        holder["collator"] = HeaderMaskingCollator(base, header_ids=GEMMA4_MODEL_HEADER_IDS)
        return holder["collator"]

    return build


def observed_runner(state: dict[str, Any], observers: Sequence[Observer]) -> Callable[..., Any]:
    """A ``run_trainer`` factory calling each observer with ``(trainer, state)`` before training; the finishers the
    observers return run afterwards, in reverse order, also when training raises."""

    def factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def run(trainer: Any, *args: Any, **kwargs: Any) -> Any:
            finishers = [finish for finish in (observe(trainer, state) for observe in observers) if finish]
            try:
                return original(trainer, *args, **kwargs)
            finally:
                for finish in reversed(finishers):
                    finish()

        return run

    return factory


def run_halo_script(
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
    abort_eval_loss_jump: Optional[float] = None,
    observers: Sequence[Observer] = (),
) -> dict[str, Any]:
    """Run the Halo script of ``plan`` with the student wrapped after its load. Needs the Halo image; ``module`` and
    ``enable_attn`` are stand-ins for tests. ``observers`` see the trainer before it trains (:func:`observed_runner`).
    Returns the run's state: the wrap manifest, the start snap check, the final checkpoint, what the observers
    left there and, for a plan that masks the assistant header, ``header_masking_stats``. A fixed-affine arm is
    always measured, and leaves its parity record in ``arm_report`` and, given ``smoke_metrics``, in a file beside
    that one (``<name>_arm.json``)."""
    state: dict[str, Any] = {}
    affine = arm_report_copy = None
    if plan.get(AFFINE_SFT_KEY):
        import affine_sft as affine  # noqa: PLC0415 - needs torch

        observers = [*observers, affine.parity_observer(plan)]
        if smoke_metrics is not None:
            arm_report_copy = Path(smoke_metrics).with_name(f"{Path(smoke_metrics).stem}_arm.json")
        smoke_metrics = smoke_metrics or Path(plan["output_dir"]) / AFFINE_SMOKE_FILE
    common.enable_per_tower_attention(state, enable_attn)
    script = plan["halo_script"]
    if module is None:
        module = common.load_script_module(common.halo_script(script), f"edgethink_halo_{plan['stage']}")
    spec = None
    if plan.get("start_checkpoint"):
        from quantization.fixed_clip import load_exploratory_quantizer  # noqa: PLC0415

        spec = load_exploratory_quantizer(Path(plan["exploratory_quantizer"]))
    sidecar = (Path(plan["output_dir"]), {"stage": plan["stage"]})  # written once the model is loaded
    observed = observed_runner(state, observers)
    staged = common.staged_runner(
        state, stop_at_step, abort_above_eval_loss, abort_at_step, abort_eval_loss_jump
    )
    if affine is not None:
        recorder = affine.qad21b2.affine_smoke_recorder(Path(smoke_metrics), state)
    else:
        recorder = common.smoke_recorder(Path(smoke_metrics), state) if smoke_metrics is not None else None
    patches = {
        "load_policy_model": lambda loader: (
            affine.arm_loader(loader, halo, plan, state)
            if affine is not None
            else train_grpo.policy_loader(loader, halo, plan, spec, state, sidecar)
        ),
        "run_trainer": lambda original: (
            recorder(observed(staged(original))) if recorder else observed(staged(original))
        ),
    }
    masking: dict[str, Any] = {}
    if plan.get(MASK_HEADER_KEY):
        patches["_flat_text_collator"] = lambda original: header_masking_sft_collator(original, masking)
    common.run_patched_script(module, [str(common.write_halo_config(halo)), *overrides], patches, script_name=script)
    if plan.get(MASK_HEADER_KEY):
        if "collator" not in masking:
            raise RuntimeError(
                f"edgethink.{MASK_HEADER_KEY} is set and {script} never called _flat_text_collator: the rows took "
                "a route this launcher does not mask"
            )
        state["header_masking_stats"] = dict(masking["collator"].stats)
    if affine is not None:
        state["arm_report"] = affine.build_arm_report(plan, state, arm_report_copy)
    return state


def report_run(state: Mapping[str, Any]) -> int:
    """Print how a run ended; non-zero when it aborted or stopped without its checkpoint."""
    if state.get("aborted"):
        print(f"ABORTED at {state['aborted']}")
        return 1
    print(f"wrapped {state['manifest']['wrap']['num_wrapped_modules']} decoder linears; training finished")
    stopped = state.get("stopped_at_step")
    print(f"stopped at step {stopped} by --stop-at-step" if stopped else f"ran to step {state.get('final_step')}")
    print(f"final checkpoint: {state.get('final_checkpoint')}")
    masking = state.get("header_masking_stats")
    if masking is not None:
        print(f"assistant headers masked: {json.dumps(masking)}")
        if not masking["headers_masked"] or masking["headers_masked"] != masking["spans_checked"]:
            print("a supervised span did not open with the assistant header: the mask and the template disagree")
            return 1
    if state.get("stopped_without_checkpoint"):
        print("the trainer wrote no checkpoint at the stop step")
        return 1
    arm = state.get("arm_report")
    if arm is not None:
        print(f"arm {arm['arm']}: step-0 deployed decoder {arm['step0_snap_sha256']}, checkpoints audited "
              f"{sorted(arm['checkpoints'], key=int)}, own invariants {'hold' if arm['passed'] else 'FAILED'}")
        if not arm["passed"]:
            return 1
    return 0


def apply_affine_sets(edge: dict[str, Any], sets: Sequence[str]) -> None:
    """Apply ``key=value`` settings (the value read as YAML) to the recipe's ``edgethink.affine_sft`` block, which
    must be there: an input pinned only once it exists, such as ``packed_sha256``, is given at launch."""
    if not sets:
        return
    import yaml  # noqa: PLC0415

    block = edge.get(AFFINE_SFT_KEY)
    if not isinstance(block, dict):
        raise common.RecipeError([f"--affine-set needs a recipe with an edgethink.{AFFINE_SFT_KEY} block"])
    for item in sets:
        key, separator, text = item.partition("=")
        if not separator or not key:
            raise common.RecipeError([f"--affine-set {item!r} is not key=value"])
        block[key] = yaml.safe_load(text)


def launcher_main(
    argv: Optional[Sequence[str]],
    validate: Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]],
    description: str,
) -> int:
    """The command line both this launcher and ``train_smpo.py`` take."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--dry-run-config", action="store_true", help="validate the recipe and print the plan")
    parser.add_argument("--set", action="append", default=[], help="key=value (YAML) changing the recipe's Halo part")
    parser.add_argument(
        "--affine-set", action="append", default=[],
        help=f"key=value (YAML) changing the recipe's edgethink.{AFFINE_SFT_KEY} block",
    )
    parser.add_argument("--smoke-metrics", type=Path, default=None, help="measure the run and write a JSON record")
    parser.add_argument("--stop-at-step", type=int, default=None, help="end on the checkpoint of this step")
    parser.add_argument(
        "--abort-if-eval-loss-above", type=float, default=None,
        help="end the run when a held-out loss is above this absolute threshold",
    )
    parser.add_argument("--abort-at-step", type=int, default=None, help="apply the eval-loss guard at this step only")
    parser.add_argument(
        "--abort-if-eval-loss-jump-above", type=float, default=None,
        help="end the run when a held-out loss exceeds step-0 eval_loss + this margin",
    )
    parser.add_argument("overrides", nargs="*", help="after --: overrides handed to Halo's script")
    args = parser.parse_args(argv)

    halo, edge = common.load_recipe(args.recipe)
    try:
        common.apply_sets(halo, args.set)
        apply_affine_sets(edge, args.affine_set)
        plan = validate(halo, edge)
    except common.RecipeError as error:
        for problem in error.problems:
            print(f"recipe problem: {problem}")
        return 2
    print(json.dumps(plan, indent=2))
    if args.dry_run_config:
        print("dry run: the recipe is valid; nothing was loaded")
        return 0
    state = run_halo_script(
        halo,
        plan,
        args.overrides,
        smoke_metrics=args.smoke_metrics,
        stop_at_step=args.stop_at_step,
        abort_above_eval_loss=args.abort_if_eval_loss_above,
        abort_at_step=args.abort_at_step,
        abort_eval_loss_jump=args.abort_if_eval_loss_jump_above,
    )
    return report_run(state)


def main(argv: Optional[Sequence[str]] = None) -> int:
    return launcher_main(argv, validate_sft_recipe, __doc__.splitlines()[0])


if __name__ == "__main__":
    sys.exit(main())
