"""Compare an uninterrupted run with the same run made in two processes, the second resumed from a checkpoint.

    python scripts/edgethink/resume_parity.py --uninterrupted-records a.json --staged-records b1.json b2.json \
        --uninterrupted-dir runs/a --staged-dir runs/b --steps 25 50 --out parity.json \
        [--exploratory-quantizer configs/edgethink/exploratory/pilot_a_w3_g32_act.json]

The records are those ``--smoke-metrics`` wrote. Both runs plan the same schedule; the staged one stops at the first
of ``--steps`` and a fresh process resumes it to the second. Compared at every step: the logged loss, learning rate
and gradient norm. Compared at both steps: every file of the two ``checkpoint-<step>`` directories by SHA-256, the
tensors of a file that differs (master weights, optimizer state), and with a quantizer file the snapped weights.

The two runs agree at the first step only as far as two fresh processes agree on this GPU, so that difference is the
yardstick for the second: ``resume_bit_exact`` needs identical files at both, and what differs is reported as it is.
A run that is not bit-exact passes only inside ``LOSS_TOLERANCE``: the loss after the resume no further from the
uninterrupted run's than a few times the two fresh processes were, and the held-out loss at the last step as close.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import fixed_clip_health as health  # noqa: E402

from quantization import fixed_clip, mixed_precision  # noqa: E402
from quantization.ste import SCALE_CLAMP_MIN, snap_weight  # noqa: E402

LOGGED = ("loss", "learning_rate", "grad_norm")
TORCH_STATE_SUFFIXES = (".pt", ".pth", ".bin")
STATE_SUFFIXES = (".safetensors", *TORCH_STATE_SUFFIXES)  # weights, optimizer, schedule, RNG: what a resume restores
LOSS_TOLERANCE = 0.01  # nats: the floor of what two runs of one schedule may differ by and still be one run
NOISE_MULTIPLE = 4.0  # of the largest loss difference before the resume, when that is above the floor
SKIPPED_FILES = ("training_args.bin",)  # holds the output directory, which differs between the two runs by design


def step_logs(records: Sequence[Mapping[str, Any]]) -> dict[int, dict[str, float]]:
    """Per training step, what the trainer logged, over the records of one run in order (a later record wins)."""
    logs: dict[int, dict[str, float]] = {}
    for record in records:
        for entry in record.get("logs", []):
            found = {key: float(entry[key]) for key in LOGGED if isinstance(entry.get(key), (int, float))}
            if "loss" in found and "train_runtime" not in entry:
                logs[int(entry["step"])] = found
    return logs


def eval_losses(records: Sequence[Mapping[str, Any]]) -> dict[int, float]:
    return {
        int(entry["step"]): float(entry["eval_loss"])
        for record in records for entry in record.get("logs", []) if isinstance(entry.get("eval_loss"), (int, float))
    }


def compare_logs(first: Mapping[int, Mapping[str, float]], second: Mapping[int, Mapping[str, float]],
                 boundary: int, last: int) -> dict[str, Any]:
    """Differences of the logged values, before and after ``boundary`` (the step the staged run resumed from)."""
    steps = list(range(1, last + 1))
    missing = [step for step in steps if step not in first or step not in second]
    result: dict[str, Any] = {"steps_compared": len(steps) - len(missing), "steps_missing_a_log": missing}
    values = [value for logs in (first, second) for entry in logs.values() for value in entry.values()]
    result["every_logged_value_finite"] = bool(values) and all(math.isfinite(value) for value in values)
    for key in LOGGED:
        gaps = {
            step: abs(first[step][key] - second[step][key])
            for step in steps if step not in missing and key in first[step] and key in second[step]
        }
        differing = sorted(step for step, gap in gaps.items() if gap != 0.0)
        result[key] = {
            "identical_at_every_step": bool(gaps) and not differing,
            "first_differing_step": differing[0] if differing else None,
            "max_abs_difference_to_the_boundary": max((g for s, g in gaps.items() if s <= boundary), default=None),
            "max_abs_difference_after_the_boundary": max((g for s, g in gaps.items() if s > boundary), default=None),
        }
    return result


def file_digests(directory: Path) -> dict[str, str]:
    digests = {}
    for path in sorted(Path(directory).iterdir()):
        if path.is_file() and path.name not in SKIPPED_FILES:
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 24), b""):
                    digest.update(block)
            digests[path.name] = digest.hexdigest()
    return digests


def flatten_tensors(value: Any, prefix: str = "") -> dict[str, Tensor]:
    """Every tensor inside nested dictionaries, lists and tuples, keyed by its path."""
    if isinstance(value, Tensor):
        return {prefix or "tensor": value}
    found: dict[str, Tensor] = {}
    if isinstance(value, Mapping):
        for key, item in value.items():
            found.update(flatten_tensors(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.update(flatten_tensors(item, f"{prefix}[{index}]"))
    return found


def compare_tensors(first: Mapping[str, Tensor], second: Mapping[str, Tensor]) -> dict[str, Any]:
    """How two sets of named tensors differ: names, elements that differ, and the largest absolute difference."""
    shared = sorted(set(first) & set(second))
    elements = differing = tensors_differing = 0
    largest = 0.0
    for key in shared:
        a, b = first[key], second[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            tensors_differing += 1
            continue
        unequal = a != b
        count = int(unequal.sum())
        elements += a.numel()
        differing += count
        tensors_differing += int(count > 0)
        if count and a.is_floating_point():
            largest = max(largest, float((a.double() - b.double()).abs().max()))
    return {
        "tensors": len(shared),
        "names_only_in_one": sorted(set(first) ^ set(second))[:5],
        "tensors_differing": tensors_differing,
        "share_of_elements_differing": differing / elements if elements else 0.0,
        "max_abs_difference": largest,
    }


def compare_checkpoints(
    first: Path, second: Path, spec: Optional[Mapping[str, Any]] = None, paths: Sequence[str] = (),
    device: str = "cpu",
) -> dict[str, Any]:
    """The files of two checkpoint directories by SHA-256; tensors of those that differ; with ``spec`` the snaps."""
    a, b = file_digests(first), file_digests(second)
    differing = sorted(name for name in set(a) | set(b) if a.get(name) != b.get(name))
    result: dict[str, Any] = {
        "files": sorted(set(a) | set(b)),
        "files_differing": differing,
        "every_state_file_identical": bool(a) and not [name for name in differing if name.endswith(STATE_SUFFIXES)],
        "tensors_of_differing_files": {},
    }
    for name in differing:
        if name not in a or name not in b:
            result["tensors_of_differing_files"][name] = "in one checkpoint only"
        elif name.endswith(TORCH_STATE_SUFFIXES):
            states = [torch.load(folder / name, map_location="cpu", weights_only=False) for folder in (first, second)]
            result["tensors_of_differing_files"][name] = compare_tensors(*(flatten_tensors(state) for state in states))
        elif name.endswith(".safetensors"):
            from safetensors.torch import load_file  # noqa: PLC0415

            result["tensors_of_differing_files"][name] = compare_tensors(
                load_file(str(first / name)), load_file(str(second / name))
            )
    if spec is not None:
        result["snapped"] = compare_snaps(first, second, spec, paths, device)
    return result


def compare_snaps(
    first: Path, second: Path, spec: Mapping[str, Any], paths: Sequence[str], device: str
) -> dict[str, Any]:
    """Layers and codes that differ between the snaps of two checkpoints' master weights under ``spec``."""
    policies, group_size = spec["scale_policy_by_kind"], spec["group_size"]
    keys = [f"{path}.weight" for path in paths]
    layers_differing = codes_differing = codes = 0
    with contextlib.ExitStack() as stack:
        a, b = health.open_weights(stack, first, keys), health.open_weights(stack, second, keys)
        fixed = [path for path in paths if policies[mixed_precision.module_kind(path)] == fixed_clip.SCALE_POLICIES[1]]
        indices, table = {}, None
        if fixed:
            shapes = {}
            for path in fixed:
                rows, columns = a[f"{path}.weight"].get_slice(f"{path}.weight").get_shape()
                shapes[path] = (rows, columns // group_size)
            indices, binding = fixed_clip.verify_clip_factors(spec, shapes)
            table = torch.tensor(binding["factors"], dtype=torch.float32, device=device)
        for path, key in zip(paths, keys):
            bits = spec["bits_by_kind"][mixed_precision.module_kind(path)]
            factors = table[indices[path].to(device=device, dtype=torch.int64)] if path in indices else None
            left = snap_weight(a[key].get_tensor(key).to(device), bits, group_size, SCALE_CLAMP_MIN, factors, True)
            right = snap_weight(b[key].get_tensor(key).to(device), bits, group_size, SCALE_CLAMP_MIN, factors, True)
            unequal = int((left.codes != right.codes).sum())
            same = unequal == 0 and torch.equal(left.scales, right.scales)
            layers_differing += int(not same)
            codes_differing += unequal
            codes += left.codes.numel()
    return {
        "layers": len(paths),
        "layers_differing": layers_differing,
        "share_of_codes_differing": codes_differing / codes,
        "every_snapped_tensor_identical": layers_differing == 0,
    }


def gradient_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The wrapped-layer gradients the records hold (the first optimizer steps of each process)."""
    entries = [entry for record in records for entry in record.get("gradients", [])]
    return {
        "optimizer_steps_inspected": [entry["step"] for entry in entries],
        "every_wrapped_layer_held_a_finite_gradient": bool(entries) and all(
            entry["wrapped"] == entry["with_gradient"] == entry["finite"] for entry in entries
        ),
        "fewest_layers_with_a_nonzero_gradient": min((entry["nonzero"] for entry in entries), default=None),
        "wrapped_layers": entries[0]["wrapped"] if entries else None,
    }


def compare_runs(
    uninterrupted: Sequence[Mapping[str, Any]], staged: Sequence[Mapping[str, Any]], uninterrupted_dir: Path,
    staged_dir: Path, steps: Sequence[int], spec: Optional[Mapping[str, Any]] = None, paths: Sequence[str] = (),
    device: str = "cpu",
) -> dict[str, Any]:
    boundary, last = steps
    logs = compare_logs(step_logs(uninterrupted), step_logs(staged), boundary, last)
    checkpoints = {
        str(step): compare_checkpoints(
            uninterrupted_dir / f"checkpoint-{step}", staged_dir / f"checkpoint-{step}", spec, paths, device
        )
        for step in steps
    }
    resumed = staged[-1]
    taken = [entry["step"] for entry in resumed.get("steps", [])]
    errors = [record.get("error") for record in (*uninterrupted, *staged) if record.get("error")]
    continuity = {
        "resumed_process_took_steps": [taken[0], taken[-1]] if taken else None,
        "resumed_process_ended_at": resumed.get("global_step"),
        "planned_steps": sorted({record.get("max_steps") for record in (*uninterrupted, *staged)}),
        "errors": errors,
    }
    continuity["clean"] = bool(
        taken and taken[0] == boundary + 1 and taken[-1] == last and resumed.get("global_step") == last
        and len(continuity["planned_steps"]) == 1 and not errors
    )
    gradients = gradient_summary([*uninterrupted, *staged])
    bit_exact = all(checkpoints[str(step)]["every_state_file_identical"] for step in steps) and all(
        logs[key]["identical_at_every_step"] for key in LOGGED
    )
    before = logs["loss"]["max_abs_difference_to_the_boundary"]
    after = logs["loss"]["max_abs_difference_after_the_boundary"]
    allowed = max(LOSS_TOLERANCE, NOISE_MULTIPLE * (before or 0.0))
    held_out = [eval_losses(run).get(last) for run in (uninterrupted, staged)]
    held_out_gap = None if None in held_out else abs(held_out[0] - held_out[1])
    within_tolerance = bool(
        after is not None and after <= allowed and held_out_gap is not None and held_out_gap <= LOSS_TOLERANCE
    )
    return {
        "steps": list(steps),
        "logs": logs,
        "held_out_loss": {"uninterrupted": eval_losses(uninterrupted), "staged": eval_losses(staged)},
        "checkpoints": checkpoints,
        "continuity": continuity,
        "gradients": gradients,
        "learning_rate_identical_at_every_step": logs["learning_rate"]["identical_at_every_step"],
        "two_fresh_processes_agree_bit_for_bit_at_the_boundary": (
            checkpoints[str(boundary)]["every_state_file_identical"]
        ),
        "resume_bit_exact": bit_exact,
        "tolerance": {
            "loss_difference_allowed_after_the_boundary": allowed,
            "held_out_loss_difference_at_the_last_step": held_out_gap,
            "held_out_loss_difference_allowed": LOSS_TOLERANCE,
            "within_tolerance": within_tolerance,
        },
        "passed": bool(
            continuity["clean"] and logs["every_logged_value_finite"] and not logs["steps_missing_a_log"]
            and logs["learning_rate"]["identical_at_every_step"]
            and gradients["every_wrapped_layer_held_a_finite_gradient"]
            and (bit_exact or within_tolerance)
        ),
        "passed_means": (
            "the resumed process continued at the next step on the same schedule with finite losses and gradients, "
            "and the two runs are bit-identical (resume_bit_exact) or differ inside the stated tolerance"
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--uninterrupted-records", type=Path, nargs="+", required=True)
    parser.add_argument("--staged-records", type=Path, nargs="+", required=True)
    parser.add_argument("--uninterrupted-dir", type=Path, required=True)
    parser.add_argument("--staged-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs=2, required=True, help="the resume step and the last step")
    parser.add_argument("--exploratory-quantizer", type=Path, default=None)
    parser.add_argument("--module-manifest", type=Path, default=health.MODULE_MANIFEST)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:0")
    args = parser.parse_args(argv)
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    def read(files: Sequence[Path]) -> list[dict[str, Any]]:
        return [json.loads(path.read_text(encoding="utf-8")) for path in files]

    spec, paths = None, []
    if args.exploratory_quantizer is not None:
        spec = fixed_clip.load_exploratory_quantizer(args.exploratory_quantizer)
        manifest = json.loads(args.module_manifest.read_text(encoding="utf-8"))
        paths = [module["path"] for module in manifest["modules"] if module["quantized"]]
    result = compare_runs(
        read(args.uninterrupted_records), read(args.staged_records), args.uninterrupted_dir, args.staged_dir,
        args.steps, spec, paths, device,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    brief = {key: value for key, value in result.items() if key not in ("checkpoints", "held_out_loss")}
    print(json.dumps(brief, indent=2, default=str))
    for step, entry in result["checkpoints"].items():
        print(f"checkpoint-{step}: differing files {entry['files_differing']}; snapped {entry.get('snapped')}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
