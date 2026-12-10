"""Write a diagnostic checkpoint with each kind of decoder linear snapped to its own bit width.

    python scripts/edgethink/snap_by_kind.py --source <master weights> --out /tmp/snapped_variant \
        --bits attention=4 down_proj=4

``--source`` is a directory of BF16 master weights (``*.safetensors`` with the configuration and tokenizer files
beside them). The 258 decoder linears of the module manifest are snapped at ``--group-size``: a kind or group
named in ``--bits`` at that width, the others at ``--default-bits``. ``--calibration mse`` picks each group's
scale by a clipping search in place of its absmax, and ``act`` runs that search with every input channel weighted
by its mean squared activation, read from ``--activation-moments`` (``activation_moments.py``);
``--calibration-by-kind gate_proj=mse up_proj=mse`` gives the kinds or groups it names their own calibration.
``--clip-factors-out`` saves the factor every group of a searched layer took. Every other tensor is written as it
was read. The directory loads like the base model; ``snap_report.json`` in it says what each kind got, how far
the snapped weights are from the master weights and what the assignment would weigh packed, in all and against
the active grid.

A diagnostic only: the active grid and its export (``export_w3_ptq.py``) do not pass through here. It needs torch
and safetensors, not Halo, so it runs in the vLLM image.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import launcher_common as common  # noqa: E402
from quantization.mixed_precision import (  # noqa: E402
    CALIBRATIONS,
    DIAGNOSTIC_GROUP_SIZES,
    SNAP_REPORT_NAME,
    load_channel_weights,
    plan_mixed_precision,
    snap_checkpoint_by_kind,
)

DEFAULT_MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"


def parse_bits(pairs: Sequence[str]) -> dict[str, int]:
    """``["attention=4", "down_proj=4"]`` as an assignment. Raises ``ValueError`` on anything else."""
    assignment: dict[str, int] = {}
    for pair in pairs:
        name, separator, bits = pair.partition("=")
        if not name or not separator or not bits.isdigit():
            raise ValueError(f"--bits takes <kind or group>=<bits>, got {pair!r}")
        if assignment.get(name, int(bits)) != int(bits):
            raise ValueError(f"{name} is given {assignment[name]} bits and {bits} bits")
        assignment[name] = int(bits)
    return assignment


def parse_calibrations(pairs: Sequence[str]) -> dict[str, str]:
    """``["gate_proj=mse", "up_proj=mse"]`` as an assignment. Raises ``ValueError`` on anything else."""
    assignment: dict[str, str] = {}
    for pair in pairs:
        name, separator, calibration = pair.partition("=")
        if not name or not separator or calibration not in CALIBRATIONS:
            choices = "|".join(CALIBRATIONS)
            raise ValueError(f"--calibration-by-kind takes <kind or group>=<{choices}>, got {pair!r}")
        if assignment.get(name, calibration) != calibration:
            raise ValueError(f"{name} is given {assignment[name]} and {calibration}")
        assignment[name] = calibration
    return assignment


def snap(
    source: Path,
    out: Path,
    assignment: dict[str, int],
    *,
    default_bits: int,
    group_size: int,
    calibration: str = "rtn",
    calibration_by_kind: Optional[Mapping[str, str]] = None,
    activation_moments: Optional[Path] = None,
    clip_factors_out: Optional[Path] = None,
    module_manifest: Path = DEFAULT_MODULE_MANIFEST,
    device: str = "cpu",
) -> dict[str, Any]:
    """Snap ``source`` to ``out`` and add to the report what the assignment weighs packed.

    Raises ``ValueError`` when the manifest does not list as many decoder linears as the quantizer wraps or
    ``activation_moments`` lacks one of them.
    """
    started = time.monotonic()
    modules = json.loads(module_manifest.read_text(encoding="utf-8"))["modules"]
    targets = [module["path"] for module in modules if module.get("quantized")]
    expected = common.QUANTIZER["expected_wrapped_linears"]
    if len(targets) != expected:
        raise ValueError(f"{module_manifest} lists {len(targets)} decoder linears, the quantizer wraps {expected}")
    moments = None if activation_moments is None else load_channel_weights(activation_moments, targets)
    report = snap_checkpoint_by_kind(
        source, out, targets, assignment, default_bits=default_bits, group_size=group_size,
        calibration=calibration, calibration_by_kind=calibration_by_kind, channel_weights=moments,
        clip_factors_out=clip_factors_out, device=device,
    )  # fmt: skip
    plan = plan_mixed_precision(modules, assignment, default_bits=default_bits, group_size=group_size)
    active = plan_mixed_precision(
        modules, {}, default_bits=common.QUANTIZER["bits"], group_size=common.QUANTIZER["group_size"]
    )
    report |= {
        "assignment": assignment,
        "effective_bpw_decoder_linear": plan["decoder_linear"]["bpw"],
        "decoder_linear_packed_bytes": plan["decoder_linear"]["bytes"],
        "added_packed_bytes": plan["decoder_linear"]["bytes"] - active["decoder_linear"]["bytes"],
        "activation_moments": None if activation_moments is None else str(activation_moments),
        "device": device,
        "seconds": round(time.monotonic() - started, 1),
    }
    (out / SNAP_REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="directory of BF16 master weights")
    parser.add_argument("--out", type=Path, required=True, help="a new or empty directory")
    parser.add_argument("--bits", nargs="*", default=[], metavar="KIND=BITS", help="e.g. attention=4 down_proj=4")
    parser.add_argument("--default-bits", type=int, default=common.QUANTIZER["bits"])
    parser.add_argument(
        "--group-size", type=int, default=common.QUANTIZER["group_size"], choices=DIAGNOSTIC_GROUP_SIZES
    )
    parser.add_argument(
        "--calibration", default="rtn", choices=CALIBRATIONS,
        help="mse: a clipped scale per group; act: the same search weighted by --activation-moments",
    )  # fmt: skip
    parser.add_argument(
        "--calibration-by-kind", nargs="*", default=[], metavar="KIND=CALIBRATION",
        help="kinds or groups that take another calibration than --calibration, e.g. gate_proj=mse up_proj=mse",
    )  # fmt: skip
    parser.add_argument(
        "--activation-moments", type=Path, default=None,
        help="mean squared input of every decoder linear's channels: weights of act, and of the reported errors",
    )  # fmt: skip
    parser.add_argument("--clip-factors-out", type=Path, default=None, help="a file for the factor of each group")
    parser.add_argument("--module-manifest", type=Path, default=DEFAULT_MODULE_MANIFEST)
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:0")
    args = parser.parse_args(argv)
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    try:
        report = snap(
            args.source, args.out, parse_bits(args.bits), default_bits=args.default_bits,
            group_size=args.group_size, calibration=args.calibration,
            calibration_by_kind=parse_calibrations(args.calibration_by_kind),
            activation_moments=args.activation_moments, clip_factors_out=args.clip_factors_out,
            module_manifest=args.module_manifest, device=device,
        )
    except ValueError as error:
        print(f"NOT snapped: {error}")
        return 1
    left_out = ("copied_files", "calibration_search", "snap_error")
    brief = {key: value for key, value in report.items() if key not in left_out}
    print(json.dumps(brief, indent=2))
    if "calibration_search" in report:
        print(json.dumps({"calibration_search": report["calibration_search"]["all"]}, indent=2))
    print(json.dumps({"snap_error": report["snap_error"]["all"]}, indent=2))
    print(f"snapped to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
