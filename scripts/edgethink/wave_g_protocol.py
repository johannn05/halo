"""Wave G protocol checks (CPU, no GPU, nothing launched): the G1/G0 recipe rules, where Halo 1.3.0 declares each
recipe key, the vLLM memory lines of the logged runs and the cost arithmetic of ``configs/edgethink/wave_g_protocol.json``.

    python scripts/edgethink/wave_g_protocol.py check      # prints the problems; exit 1 when there is one
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = REPO_ROOT / "configs" / "edgethink" / "wave_g_protocol.json"
SOLVER_SPEC = REPO_ROOT / "configs" / "edgethink" / "wave_g_solver_spec.json"
WAVE_D_RECIPE = REPO_ROOT / "configs" / "edgethink" / "controls" / "sft_h3_qat_23_shortest_natural.yaml"
HALO_CONFIGS = REPO_ROOT / "halo" / "configs"
EDGETHINK_KEY = "edgethink"

# Wave D's measured basis (docs/RUN_LOG.md "Wave D"; artifacts/h3_qat_23/train/*.json).
WAVE_D_JOB_SECONDS = 1952.0
WAVE_D_JOB_DOLLARS = 2.71
WAVE_D_STAGE_SECONDS = (671.2, 652.8)
WAVE_D_STEPS = 250
RTX_DOLLARS_PER_HOUR = 2.75

MIN_STEPS, MAX_STEPS = 150, 200
MIN_NEW_ROWS = 600
MIN_REPLAY_SHARE = 0.4
EFFECTIVE_BATCH = 8
WARMUP_AT_200 = 15

VLLM_ARGS = re.compile(r"non-default args: (\{.*\})")
VLLM_MNBT = re.compile(r"Chunked prefill is enabled with max_num_batched_tokens=(\d+)")
VLLM_LOADING = re.compile(r"Model loading took ([0-9.]+) GiB memory")


def h200_dollars_per_hour() -> float:
    return WAVE_D_JOB_DOLLARS / WAVE_D_JOB_SECONDS * 3600.0


def steps_for(new_rows: int) -> int:
    """Optimizer steps for ``new_rows`` verified G1 rows: 10 x round(new_rows / 40), held to [150, 200].
    Raises ``ValueError`` under the data gate (600 rows): G1 is then not run, never padded."""
    if new_rows < MIN_NEW_ROWS:
        raise ValueError(f"{new_rows} verified rows is under the {MIN_NEW_ROWS}-row data gate: G1 is not run")
    return min(MAX_STEPS, max(MIN_STEPS, 10 * math.floor(new_rows / 40 + 0.5)))


def schedule(steps: int) -> dict[str, int]:
    """Warmup, pause, evaluation and save cadence of a ``steps``-step run (one epoch of ``8 * steps`` rows)."""
    if steps % 10 or not MIN_STEPS <= steps <= MAX_STEPS:
        raise ValueError(f"{steps} steps: the protocol allows multiples of 10 in [{MIN_STEPS}, {MAX_STEPS}]")
    return {
        "max_steps": steps,
        "warmup_steps": math.floor(WARMUP_AT_200 * steps / MAX_STEPS + 0.5),
        "pause_step": steps // 2,
        "save_steps": steps // 2,
        "eval_steps": steps // 5,
        "rows_per_epoch": EFFECTIVE_BATCH * steps,
    }


def composition(new_rows: int) -> dict[str, int]:
    """G1 rows by kind for ``new_rows`` verified rows: the new rows (cut to the replay floor in hash order) and the
    matched replay that fills one epoch."""
    steps = steps_for(new_rows)
    total = EFFECTIVE_BATCH * steps
    kept = min(new_rows, math.floor(total * (1 - MIN_REPLAY_SHARE)))
    return {"steps": steps, "total_rows": total, "new_rows_used": kept, "replay_rows": total - kept}


def training_seconds(steps: int, tokens_per_step_ratio: float = 1.0) -> float:
    """Wave D's fixed job overhead plus its per-step time, scaled by steps and supervised tokens per step."""
    fixed = WAVE_D_JOB_SECONDS - sum(WAVE_D_STAGE_SECONDS)
    return fixed + steps * sum(WAVE_D_STAGE_SECONDS) / WAVE_D_STEPS * tokens_per_step_ratio


def training_dollars(steps: int, tokens_per_step_ratio: float = 1.0) -> float:
    return round(training_seconds(steps, tokens_per_step_ratio) * h200_dollars_per_hour() / 3600.0, 2)


def rtx_dollars(seconds: float) -> float:
    return round(seconds * RTX_DOLLARS_PER_HOUR / 3600.0, 2)


def halo_config(base: Mapping[str, Any], steps: int, *, learning_rate: float) -> dict[str, Any]:
    """The Halo keys of a Wave G run: Wave D's recipe with the learning rate and the step-dependent fields changed."""
    plan = schedule(steps)
    return {
        **base,
        "learning_rate": learning_rate,
        **{key: plan[key] for key in ("max_steps", "warmup_steps", "save_steps", "eval_steps")},
    }


def load_wave_d_recipe(path: Path = WAVE_D_RECIPE) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(Halo keys, edgethink block)`` of the Wave D recipe."""
    import yaml  # noqa: PLC0415 - PyYAML is present on the host and in the image; the module imports without it

    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {k: v for k, v in recipe.items() if k != EDGETHINK_KEY}, dict(recipe.get(EDGETHINK_KEY) or {})


def _dataclass_fields(tree: ast.Module) -> dict[str, tuple[list[str], set[str]]]:
    found: dict[str, tuple[list[str], set[str]]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = [b.id if isinstance(b, ast.Name) else ast.unparse(b) for b in node.bases]
            names = {
                item.target.id
                for item in node.body
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
                and "ClassVar" not in ast.unparse(item.annotation)
            }
            found[node.name] = (bases, names)
    return found


def halo_declared_fields(configs: Path = HALO_CONFIGS) -> dict[str, set[str]]:
    """Every class under ``halo/configs`` with the fields it and its bases declare there (read from source, so no
    torch, TRL or transformers import); bases outside ``halo/configs`` (TRL's ``ModelConfig``) add nothing."""
    classes: dict[str, tuple[list[str], set[str]]] = {}
    for source in sorted(configs.glob("*.py")):
        classes.update(_dataclass_fields(ast.parse(source.read_text(encoding="utf-8"))))

    def resolve(name: str, seen: frozenset[str] = frozenset()) -> set[str]:
        if name not in classes or name in seen:
            return set()
        bases, names = classes[name]
        return set(names).union(*(resolve(base, seen | {name}) for base in bases))

    return {name: resolve(name) for name in classes}


def parse_vllm_log(text: str) -> list[dict[str, Any]]:
    """One record per engine start in a vLLM log: its non-default args, ``max_num_batched_tokens`` and the GiB of
    ``Model loading took``, in order."""
    starts: list[dict[str, Any]] = []
    for line in text.splitlines():
        if match := VLLM_ARGS.search(line):
            body = re.sub(r"<[^>]*>", "None", match.group(1))
            starts.append({"args": ast.literal_eval(body), "max_num_batched_tokens": None, "model_loading_gib": None})
        elif starts and (match := VLLM_MNBT.search(line)):
            starts[-1]["max_num_batched_tokens"] = int(match.group(1))
        elif starts and (match := VLLM_LOADING.search(line)):
            starts[-1]["model_loading_gib"] = float(match.group(1))
    return starts


def check(protocol: Mapping[str, Any], *, repo: Path = REPO_ROOT) -> list[str]:
    """Problems with the protocol: a recipe key Halo does not declare where the protocol says it does, a value that
    is not the rule's, a cost that does not add up."""
    problems: list[str] = []
    base, edge = load_wave_d_recipe(repo / "configs/edgethink/controls/sft_h3_qat_23_shortest_natural.yaml")
    declared = halo_declared_fields(repo / "halo/configs")
    fields = protocol["g1"]["halo_config"]["fields"]
    if set(fields) != set(base):
        problems.append(f"fields differ from the Wave D recipe: {sorted(set(fields) ^ set(base))}")
    for key, entry in fields.items():
        owner = entry["declared_by"]
        if owner.startswith("halo:") and key not in declared.get(owner.split(":", 1)[1], set()):
            problems.append(f"{key}: {owner} does not declare it")
        if not owner.startswith("halo:") and key not in base:
            problems.append(f"{key}: declared upstream ({owner}) and not accepted by a Halo 1.3.0 run")
    for steps in protocol["g1"]["schedule_by_steps"]:
        expected = schedule(int(steps))
        given = protocol["g1"]["schedule_by_steps"][steps]
        if {k: given[k] for k in expected} != expected:
            problems.append(f"schedule for {steps} steps is {given}, the rule gives {expected}")
    if protocol["g1"]["edgethink_block"] != edge:
        problems.append("the edgethink block is not Wave D's")
    for arm in ("g1", "g0"):
        cost = protocol["costs"]["items"][f"{arm}_training_200_steps"]
        if abs(cost["dollars"] - training_dollars(200)) > 0.005:
            problems.append(f"{arm} training cost {cost['dollars']} is not {training_dollars(200)}")
    total = round(sum(item["dollars"] for item in protocol["costs"]["items"].values() if item.get("in_total")), 2)
    if abs(total - protocol["costs"]["total_dollars"]) > 0.005:
        problems.append(f"costs add to {total}, the protocol says {protocol['costs']['total_dollars']}")
    return problems


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["check"])
    parser.parse_args(argv)
    problems = check(json.loads(PROTOCOL.read_text(encoding="utf-8")))
    print(json.dumps({"problems": problems}, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
