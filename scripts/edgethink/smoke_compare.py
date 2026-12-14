"""Compare a 2-step run with the same run resumed from its step-1 checkpoint.

    python scripts/edgethink/smoke_compare.py --first run.json --resumed resumed.json \
        --first-checkpoint run/checkpoint-2 --resumed-checkpoint resumed/checkpoint-2 --out comparison.json

``--first`` and ``--resumed`` are the records ``--smoke-metrics`` wrote. The resumed run started in a fresh process
from ``checkpoint-1`` and took the second step alone. Compared: the loss the two runs logged at step 2, and the
weight files of the two ``checkpoint-2`` directories, byte for byte (SHA-256 of every ``*.safetensors``).

Identical weight files mean the resume is exact: optimizer state, schedule and the optimizer's rounding noise all
came back. Files that differ while the losses agree mean the step was taken from the right state with different
rounding noise; that is reported as such, not as a pass of the exact check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

LOSS_KEYS = ("loss", "distillation_loss", "train_loss")


def step_losses(record: dict[str, Any]) -> dict[int, dict[str, float]]:
    """Per step, the loss values the trainer logged."""
    losses: dict[int, dict[str, float]] = {}
    for entry in record.get("logs", []):
        found = {key: float(entry[key]) for key in LOSS_KEYS if isinstance(entry.get(key), (int, float))}
        if found and "train_runtime" not in entry:
            losses.setdefault(int(entry["step"]), {}).update(found)
    return losses


def weight_digests(checkpoint: Path) -> dict[str, str]:
    digests = {}
    for path in sorted(checkpoint.glob("*.safetensors")):
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
        digests[path.name] = digest.hexdigest()
    return digests


def compare(first: dict[str, Any], resumed: dict[str, Any], first_weights: dict[str, str],
            resumed_weights: dict[str, str], step: int = 2) -> dict[str, Any]:
    first_loss, resumed_loss = step_losses(first).get(step, {}), step_losses(resumed).get(step, {})
    shared = sorted(set(first_loss) & set(resumed_loss))
    gaps = {key: abs(first_loss[key] - resumed_loss[key]) for key in shared}
    weights_identical = bool(first_weights) and first_weights == resumed_weights
    losses_identical = bool(shared) and all(gap == 0.0 for gap in gaps.values())
    return {
        "step": step,
        "first_run_losses": first_loss,
        "resumed_run_losses": resumed_loss,
        "loss_abs_difference": gaps,
        "losses_identical": losses_identical,
        "weight_files": sorted(first_weights),
        "weights_identical": weights_identical,
        "first_weight_sha256": first_weights,
        "resumed_weight_sha256": resumed_weights,
        "resumed_global_step": resumed.get("global_step"),
        "resumed_steps_taken": [entry["step"] for entry in resumed.get("steps", [])],
        "optimizer_class": {"first": first.get("optimizer_class"), "resumed": resumed.get("optimizer_class")},
        "resume_exact": weights_identical and losses_identical,
        "resume_clean": bool(shared) and resumed.get("global_step") == step and resumed.get("error") is None,
    }


def memory_check(records: Sequence[Mapping[str, Any]], limit_bytes: int) -> dict[str, Any]:
    """Peak memory and step time of measured runs against a limit on the reserved memory.

    A run passes when it finished without an error, took at least two steps, kept every loss finite and reserved
    no more than ``limit_bytes`` at its peak. The steady-state step time is that of the steps after the first,
    which includes the compile.
    """
    runs = []
    for record in records:
        steps = record.get("steps") or []
        losses = [log["loss"] for log in record.get("logs") or [] if "loss" in log]
        eval_losses = [log["eval_loss"] for log in record.get("logs") or [] if "eval_loss" in log]
        reserved = max((step["peak_reserved"] or 0 for step in steps), default=0)
        allocated = max((step["peak_allocated"] or 0 for step in steps), default=0)
        later = [step["seconds"] for step in steps[1:]]
        finite = all(isinstance(v, (int, float)) and math.isfinite(v) for v in [*losses, *eval_losses])
        runs.append(
            {
                "trainer": record.get("trainer_class"),
                "optimizer": record.get("optimizer_class"),
                "error": record.get("error"),
                "steps": len(steps),
                "stopped_at_step": record.get("stopped_at_step"),
                "max_steps": record.get("max_steps"),
                "learning_rates": [log["learning_rate"] for log in record.get("logs") or [] if "learning_rate" in log],
                "losses": losses,
                "eval_losses": eval_losses,
                "losses_finite": finite and bool(losses),
                "peak_allocated_bytes": allocated,
                "peak_reserved_bytes": reserved,
                "device_total_memory_bytes": record.get("device_total_memory"),
                "first_step_seconds": steps[0]["seconds"] if steps else None,
                "steady_state_step_seconds": sum(later) / len(later) if later else None,
                "within_limit": 0 < reserved <= limit_bytes,
                "passed": bool(
                    record.get("error") is None and len(steps) >= 2 and finite and losses
                    and 0 < reserved <= limit_bytes
                ),
            }
        )
    return {"limit_bytes": limit_bytes, "runs": runs, "passed": bool(runs) and all(run["passed"] for run in runs)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", type=Path, default=None)
    parser.add_argument("--resumed", type=Path, default=None)
    parser.add_argument("--first-checkpoint", type=Path, default=None)
    parser.add_argument("--resumed-checkpoint", type=Path, default=None)
    parser.add_argument("--records", type=Path, nargs="+", default=None, help="run records for --memory-limit-bytes")
    parser.add_argument("--memory-limit-bytes", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.records is not None:
        if args.memory_limit_bytes is None:
            parser.error("--records needs --memory-limit-bytes")
        result = memory_check(
            [json.loads(path.read_text(encoding="utf-8")) for path in args.records], args.memory_limit_bytes
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1
    if None in (args.first, args.resumed, args.first_checkpoint, args.resumed_checkpoint):
        parser.error("a resume comparison needs --first, --resumed, --first-checkpoint and --resumed-checkpoint")
    result = compare(
        json.loads(args.first.read_text(encoding="utf-8")),
        json.loads(args.resumed.read_text(encoding="utf-8")),
        weight_digests(args.first_checkpoint),
        weight_digests(args.resumed_checkpoint),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if not key.endswith("sha256")}, indent=2))
    # The run itself is the test of a clean resume; whether it is also exact is a measurement, not a gate.
    return 0 if result["resume_clean"] else 1


if __name__ == "__main__":
    sys.exit(main())
