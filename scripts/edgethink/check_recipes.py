"""Parse every training recipe with Halo's own argument parser, without loading a model or starting a run.

    python scripts/edgethink/check_recipes.py [--out report.json] [recipe.yaml ...]

For each recipe the ``edgethink:`` block is taken off and the rest is given to the parser of the Halo script the
recipe is for, built over the dataclasses that script itself passes to ``parse_script_args`` (read from the
script's source, as Halo's ``tests/cpu/config/test_examples_parse.py`` does). Halo's parser raises on an unknown
key, a value outside a field's choices and a failed field validator, so a recipe that parses here has no key Halo
does not know. What parsing does not cover (collator, tokenizer and trainer checks) is the smoke run's to find.

Needs Halo: run it inside the Halo image. Without a GPU, ``bf16`` support is reported as present for the parse,
as Halo's own test does.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import launcher_common as common  # noqa: E402

RECIPES_DIR = REPO_ROOT / "configs" / "edgethink" / "recipes"
TEACHER_DISTILL_SCRIPT = "scripts/training/distillation/teacher_distill.py"
ONLINE_SCRIPT = "scripts/training/grpo/online.py"
OFFLINE_SCRIPT = "scripts/training/grpo/offline.py"
# Fields worth reading back from a parsed recipe: what the path lock and the prompt alignment depend on.
REPORTED_FIELDS = (
    "model_name_or_path", "teacher_model", "attn_implementation", "chat_template", "force_chat_template",
    "tools_field", "conversation_field", "assistant_message_template", "train_on_completions_only",
    "distill_loss", "distill_topk", "use_chunked_distillation_loss", "kl_beta", "use_chunked_grpo_logprobs",
    "advantage_method", "loss_type", "bf16", "bf16_optimizer", "optim", "max_length", "max_prompt_length",
    "max_completion_length", "gradient_checkpointing", "save_only_model", "use_liger_kernel",
)


def halo_script_for(edge: dict[str, Any]) -> str:
    stage, path = edge.get("stage"), edge.get("path")
    if stage == "qad":
        return TEACHER_DISTILL_SCRIPT
    if stage == "grpo" and path in ("a", "b"):
        return ONLINE_SCRIPT if path == "a" else OFFLINE_SCRIPT
    raise ValueError(f"no Halo script for edgethink.stage={stage!r}, path={path!r}")


def parser_for(script: str) -> Any:
    """Halo's parser over the dataclasses ``script`` hands to its own ``parse_script_args(...)`` call."""
    from halo.configs.parser import HaloArgumentParser  # noqa: PLC0415

    path = common.halo_script(script)
    module = common.load_script_module(path, "edgethink_parse_" + Path(script).stem)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "parse_script_args":
            return HaloArgumentParser(tuple(getattr(module, argument.id) for argument in node.args))
    raise RuntimeError(f"{script} calls no parse_script_args: the recipe check does not fit this Halo")


def _report_bf16_as_supported() -> bool:
    """Without a GPU, tell ``TrainingArguments`` that bf16 is available, as on a training host."""
    import torch  # noqa: PLC0415
    import transformers.training_args  # noqa: PLC0415

    if torch.cuda.is_available():
        return False
    transformers.training_args.is_torch_bf16_gpu_available = lambda: True
    return True


def check_recipe(path: Path) -> dict[str, Any]:
    entry: dict[str, Any] = {"recipe": path.name, "parsed": False}
    try:
        halo, edge = common.load_recipe(path)
        entry["halo_script"] = script = halo_script_for(edge)
        entry["keys"] = sorted(halo)
        parser = parser_for(script)
        config = common.write_halo_config(halo, Path(tempfile.mkdtemp(prefix="edgethink_check_")))
        parsed = parser.parse_dict(parser.load_values([str(config)]))
        entry["parsed"] = True
        entry["dataclasses"] = [type(item).__name__ for item in parsed]
        values = {}
        for name in REPORTED_FIELDS:
            for item in parsed:
                if hasattr(item, name):
                    values[name] = getattr(item, name)
                    break
        entry["values"] = values
        entry["revision_fields"] = sorted(
            {name for item in parsed for name in vars(item) if "revision" in name and not name.startswith("_")}
        )
    except Exception as error:  # the finding: which key or value Halo refuses
        entry["error"] = f"{type(error).__name__}: {error}"[:3000]
    return entry


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recipes", nargs="*", type=Path, help="default: every recipe under configs/edgethink/recipes")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    recipes = args.recipes or sorted(RECIPES_DIR.glob("*.yaml"))
    assumed = _report_bf16_as_supported()
    results = [check_recipe(Path(recipe)) for recipe in recipes]
    for entry in results:
        status = "PASS" if entry["parsed"] else "FAIL"
        print(f"[{status}] {entry['recipe']} -> {entry.get('halo_script')}: "
              + (json.dumps(entry["values"], default=str) if entry["parsed"] else entry.get("error", "")))
    report = {"passed": all(entry["parsed"] for entry in results), "bf16_assumed_without_gpu": assumed,
              "recipes": results}
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"report: {args.out}")
    print(f"-- {sum(entry['parsed'] for entry in results)} of {len(results)} recipes parse")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
