"""How far a run under an exploratory quantizer has moved from the stock model it was calibrated on.

    python scripts/edgethink/fixed_clip_health.py --stock <dir> --checkpoint <dir> --out health.json \
        --exploratory-quantizer configs/edgethink/exploratory/pilot_a_w3_g32_act.json [--moments <file>]

``--stock`` and ``--checkpoint`` hold BF16 master weights as ``*.safetensors`` files. Each decoder linear of both is
snapped under the quantizer of the file; the clipping factors are fixed, so a group's scale follows its live absmax.
Reported per module kind and over all layers: the share of weights beyond their scale's range (and of those the
quantizer clamps: a BF16 scale rounded down leaves a weight beyond it that still rounds to the outermost code), the
mean ratio of a
group's absmax to the stock group's, the snap's relative squared error (with ``--moments`` also weighted by each
input channel's mean squared activation: the layer's output error if its inputs were uncorrelated), the share of
codes and of scales that differ from the stock snap, and how far the master weights moved. A diagnostic.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch
from safetensors import safe_open
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from quantization import fixed_clip, mixed_precision  # noqa: E402
from quantization.ste import SCALE_CLAMP_MIN, TARGET_MODULES, quantization_levels, snap_weight  # noqa: E402

MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"
COUNTS = (
    "weights", "groups", "beyond_scale", "stock_beyond_scale", "clamped", "stock_clamped", "codes_changed",
    "scales_changed", "live_groups",
)  # fmt: skip
SUMS = (
    "absmax_ratio", "squared_error", "weight_squared_norm", "weighted_squared_error", "weighted_squared_norm",
    "master_squared_change", "stock_squared_norm",
)  # fmt: skip


def measure_layer(
    stock: Tensor, master: Tensor, bits: int, group_size: int, factors: Optional[Tensor], moments: Optional[Tensor]
) -> dict[str, float]:
    """Counts and float64 sums for one layer: ``stock`` and ``master`` are its weight before and after training.

    ``factors`` is the float32 clipping factor of every group, or ``None`` on a dynamic absmax scale.
    """
    _, q_max = quantization_levels(bits)
    before = snap_weight(stock, bits, group_size, SCALE_CLAMP_MIN, factors, True)
    after = snap_weight(master, bits, group_size, SCALE_CLAMP_MIN, factors, True)

    def beyond(weight: Tensor, scales: Tensor) -> tuple[int, int]:
        expanded = scales.to(torch.float32).repeat_interleave(group_size, dim=1)
        magnitude = weight.to(torch.float32).abs()
        clamped = torch.round(magnitude / expanded) > q_max
        return int((magnitude > q_max * expanded).sum()), int(clamped.sum())

    def absmax(weight: Tensor) -> Tensor:
        return weight.to(torch.float32).abs().unflatten(1, (-1, group_size)).amax(dim=-1).to(torch.float64)

    stock_absmax, master_absmax = absmax(stock), absmax(master)
    live = stock_absmax > 0
    change = (master.to(torch.float32) - stock.to(torch.float32)).square().sum(dtype=torch.float64)
    measured = {
        "weights": master.numel(),
        "groups": after.scales.numel(),
        "beyond_scale": beyond(master, after.scales)[0],
        "stock_beyond_scale": beyond(stock, before.scales)[0],
        "clamped": beyond(master, after.scales)[1],
        "stock_clamped": beyond(stock, before.scales)[1],
        "codes_changed": int((after.codes != before.codes).sum()),
        "scales_changed": int((after.scales != before.scales).sum()),
        "live_groups": int(live.sum()),
        "absmax_ratio": float((master_absmax[live] / stock_absmax[live]).sum()),
        "master_squared_change": float(change),
        "stock_squared_norm": float(stock.to(torch.float32).square().sum(dtype=torch.float64)),
        "weighted_squared_error": 0.0,
        "weighted_squared_norm": 0.0,
    }
    return {**measured, **mixed_precision.measure_snap_error(master, after.snapped_weight, moments)}


def summarize(layers: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """Shares and ratios over the layers of :func:`measure_layer`, each layer weighing by its weights or groups."""
    total = {key: sum(layer[key] for layer in layers) for key in (*COUNTS, *SUMS)}
    weighted = total["weighted_squared_norm"]
    return {
        "layers": len(layers),
        "share_of_weights_beyond_their_scale": total["beyond_scale"] / total["weights"],
        "stock_share_of_weights_beyond_their_scale": total["stock_beyond_scale"] / total["weights"],
        "share_of_weights_clamped_to_the_outermost_code": total["clamped"] / total["weights"],
        "stock_share_of_weights_clamped_to_the_outermost_code": total["stock_clamped"] / total["weights"],
        "mean_absmax_ratio_to_stock": total["absmax_ratio"] / total["live_groups"],
        "relative_squared_error_of_the_snap": total["squared_error"] / total["weight_squared_norm"],
        "relative_activation_weighted_error_of_the_snap": (
            total["weighted_squared_error"] / weighted if weighted else None
        ),
        "share_of_codes_changed_from_stock": total["codes_changed"] / total["weights"],
        "share_of_scales_changed_from_stock": total["scales_changed"] / total["groups"],
        "relative_squared_change_of_the_master_weights": total["master_squared_change"] / total["stock_squared_norm"],
    }


def open_weights(stack: contextlib.ExitStack, directory: Path, keys: Sequence[str]) -> dict[str, Any]:
    """Each of ``keys`` mapped to the open ``*.safetensors`` file of ``directory`` that holds it.

    Raises ``ValueError`` when a key is in no file of the directory.
    """
    holders: dict[str, Any] = {}
    for file in sorted(Path(directory).glob("*.safetensors")):
        handle = stack.enter_context(safe_open(str(file), framework="pt"))
        holders.update({key: handle for key in handle.keys()})
    missing = [key for key in keys if key not in holders]
    if missing:
        raise ValueError(f"{directory} holds no {missing[0]} ({len(missing)} of {len(keys)} tensors are missing)")
    return {key: holders[key] for key in keys}


def measure(
    stock: Path, checkpoint: Path, spec: Mapping[str, Any], paths: Sequence[str],
    moments: Optional[Mapping[str, Tensor]], device: str,
) -> dict[str, Any]:
    """The health of ``checkpoint`` against ``stock`` under ``spec``, per kind and over the layers at ``paths``."""
    policies, group_size = spec["scale_policy_by_kind"], spec["group_size"]
    by_kind: dict[str, list[dict[str, float]]] = {}
    indices: dict[str, Tensor] = {}
    table = None
    keys = [f"{path}.weight" for path in paths]
    with contextlib.ExitStack() as stack:
        before, after = open_weights(stack, stock, keys), open_weights(stack, checkpoint, keys)
        fixed = [path for path in paths if policies[mixed_precision.module_kind(path)] == fixed_clip.SCALE_POLICIES[1]]
        if fixed:
            shapes = {}
            for path in fixed:
                rows, columns = before[f"{path}.weight"].get_slice(f"{path}.weight").get_shape()
                shapes[path] = (rows, columns // group_size)
            indices, binding = fixed_clip.verify_clip_factors(spec, shapes)
            table = torch.tensor(binding["factors"], dtype=torch.float32, device=device)
        for path, key in zip(paths, keys):
            kind = mixed_precision.module_kind(path)
            factors = table[indices[path].to(device=device, dtype=torch.int64)] if path in indices else None
            by_kind.setdefault(kind, []).append(
                measure_layer(
                    before[key].get_tensor(key).to(device), after[key].get_tensor(key).to(device),
                    spec["bits_by_kind"][kind], group_size, factors,
                    None if moments is None else moments[path].to(device),
                )
            )
    return {
        "all": summarize([layer for kind in TARGET_MODULES for layer in by_kind.get(kind, [])]),
        "by_kind": {kind: summarize(by_kind[kind]) for kind in TARGET_MODULES if kind in by_kind},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--exploratory-quantizer", type=Path, required=True)
    parser.add_argument("--moments", type=Path, default=None, help="activation_moments.safetensors of the stock model")
    parser.add_argument("--module-manifest", type=Path, default=MODULE_MANIFEST)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:0")
    args = parser.parse_args(argv)
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    started = time.monotonic()
    spec = fixed_clip.load_exploratory_quantizer(args.exploratory_quantizer)
    manifest = json.loads(args.module_manifest.read_text(encoding="utf-8"))
    paths = [module["path"] for module in manifest["modules"] if module["quantized"]]
    moments = None if args.moments is None else mixed_precision.load_channel_weights(args.moments, paths)
    report = {
        "what": "a checkpoint's master weights against the stock model's, both snapped under the same quantizer",
        "exploratory": spec["name"],
        "stock": str(args.stock),
        "checkpoint": str(args.checkpoint),
        "group_size": spec["group_size"],
        "bits_by_kind": spec["bits_by_kind"],
        "scale_policy_by_kind": spec["scale_policy_by_kind"],
        "weighted_by": None if moments is None else "the mean squared input of each channel",
        **measure(args.stock, args.checkpoint, spec, paths, moments, device),
    }
    report["seconds"] = round(time.monotonic() - started, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"exploratory": spec["name"], "checkpoint": str(args.checkpoint), **report["all"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
