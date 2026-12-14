#!/usr/bin/env python3
"""How far training moved a W3 checkpoint: the share of 3-bit codes that differ between two exported checkpoints.

    python scripts/edgethink/compare_w3_codes.py --first /mnt/halo/checkpoints/w3_ptq_g64 \\
        --second /mnt/halo/checkpoints/qad_w3_g64_v4_epoch1 --out codes.json

Both directories hold ``model.safetensors`` with the 258 decoder linears snapped to the W3 grid
(``export_w3_ptq.py``). For each of those layers (``manifests/gemma4_module_manifest.json``, ``wrap.wrapped_paths``)
the weights of both files are read back into codes with the project's own ``quantize_to_codes`` and compared.
A code that moved by one level and a code that moved by more are counted apart; so are the per-group scales that
changed. Runs on a CPU, one layer in memory at a time. A diagnostic: it decides nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import launcher_common as common  # noqa: E402

MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"


def compare_layer(first: Any, second: Any, bits: int, group_size: int) -> dict[str, int]:
    """Counts for one layer's two weight tensors, each already on the grid."""
    from quantization import quantize_to_codes  # noqa: PLC0415

    codes_a, scales_a = quantize_to_codes(first, bits=bits, group_size=group_size)
    codes_b, scales_b = quantize_to_codes(second, bits=bits, group_size=group_size)
    moved = (codes_a.to(int) - codes_b.to(int)).abs()
    return {
        "codes": int(moved.numel()),
        "codes_changed": int((moved > 0).sum()),
        "codes_changed_by_one_level": int((moved == 1).sum()),
        "codes_changed_by_more": int((moved > 1).sum()),
        "groups": int(scales_a.numel()),
        "group_scales_changed": int((scales_a != scales_b).sum()),
    }


def compare(first: Path, second: Path, paths: Sequence[str], bits: int, group_size: int) -> dict[str, Any]:
    from safetensors import safe_open  # noqa: PLC0415

    totals: dict[str, int] = {}
    layers = []
    with safe_open(str(first / "model.safetensors"), framework="pt") as a, safe_open(
        str(second / "model.safetensors"), framework="pt"
    ) as b:
        for path in paths:
            counts = compare_layer(a.get_tensor(f"{path}.weight"), b.get_tensor(f"{path}.weight"), bits, group_size)
            layers.append({"path": path, **counts, "share_changed": counts["codes_changed"] / counts["codes"]})
            for key, value in counts.items():
                totals[key] = totals.get(key, 0) + value
    shares = sorted(layer["share_changed"] for layer in layers)
    by_kind: dict[str, list[float]] = {}
    for layer in layers:
        by_kind.setdefault(layer["path"].rsplit(".", 1)[-1], []).append(layer["share_changed"])
    return {
        "first": str(first),
        "second": str(second),
        "layers": len(layers),
        **totals,
        "share_of_codes_changed": totals["codes_changed"] / totals["codes"],
        "share_of_codes_changed_by_more_than_one_level": totals["codes_changed_by_more"] / totals["codes"],
        "share_of_group_scales_changed": totals["group_scales_changed"] / totals["groups"],
        "per_layer_share_changed": {"min": shares[0], "median": shares[len(shares) // 2], "max": shares[-1]},
        "mean_share_changed_by_module_kind": {kind: sum(v) / len(v) for kind, v in sorted(by_kind.items())},
        "least_and_most_changed_layers": [
            {"path": layer["path"], "share_changed": layer["share_changed"]}
            for layer in sorted(layers, key=lambda layer: layer["share_changed"])[:3]
            + sorted(layers, key=lambda layer: layer["share_changed"])[-3:]
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group-size", type=int, default=None, help="for checkpoints on another grid")
    args = parser.parse_args(argv)
    paths = json.loads(MODULE_MANIFEST.read_text(encoding="utf-8"))["wrap"]["wrapped_paths"]
    if len(paths) != common.QUANTIZER["expected_wrapped_linears"]:
        raise SystemExit(f"the module manifest lists {len(paths)} wrapped layers, not the expected number")
    group_size = args.group_size or common.QUANTIZER["group_size"]
    result = compare(args.first, args.second, paths, common.QUANTIZER["bits"], group_size)
    result["group_size"] = group_size
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
