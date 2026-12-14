"""Write a checkpoint whose 258 decoder linears sit on the W3 grid, as an ordinary BF16 checkpoint.

    python scripts/edgethink/export_w3_ptq.py --out /mnt/halo/checkpoints/w3_ptq_g64
    python scripts/edgethink/export_w3_ptq.py --model <master-weight checkpoint> --out <dir>

Zero-shot post-training quantization (the default, from ``google/gemma-4-E4B-it``) and the export of a trained
master-weight checkpoint are the same operation: load, wrap the decoder linears, replace every master weight by
its snapped weight ``codes * scales``, save. The result has the base model's architecture, parameter names and
dtype, so an engine loads it as it loads the base model; nothing about it is packed (the packed-runtime verdict
stays ``token_efficiency_only``).

Beside the weights the directory gets every non-weight file of the base repository (tokenizer, chat template,
processor and generation configs), ``edgethink_quantizer.json`` saying what the weights are, and
``export_report.json`` with the checks: 258 of 258 layers wrapped, each saved weight exactly on its grid, and the
parameter names unchanged by the wrap.

``--exploratory-quantizer <file>`` snaps on a diagnostic run's quantizer instead (bits by module kind, group size
32, clipping factors fixed from a calibration file; ``quantization/fixed_clip.py``). The stock model must then snap
to the reference digest the file records, and a training checkpoint must sit beside a sidecar that records the
same quantizer; otherwise nothing is written.

Needs the Halo image (the model loads through Halo's loader with per-tower attention); a GPU is optional.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import gate12_probe as probe  # noqa: E402
import launcher_common as common  # noqa: E402

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".msgpack", ".h5")


def snap_wrapped_layers(model: Any, digest: bool = False) -> dict[str, Any]:
    """Replace each wrapped master weight by its snapped weight ``codes * scales``, in place.

    Checked per layer: the codes lie in ``[-3, 3]`` (the layer's own range at another bit width), the stored
    weight is the snapped weight bit for bit, and no group holds more than seven distinct values. Also counted,
    without deciding anything: the layers whose stored weight snaps to itself again under a dynamic absmax scale
    (BF16 rounding of the scales can move a second snap by one unit; a clipped scale is not a fixed point).
    With ``digest`` the result also holds one SHA-256 over the snapped weights
    (``quantization.fixed_clip.wrapped_snap_sha256``, taken before anything is replaced) and the share of weights
    beyond their scale's range.
    """
    import torch  # noqa: PLC0415

    from quantization import snap_weight  # noqa: PLC0415

    layers = probe.wrapped_layers(model)
    changed = on_grid = fixed_point = saturated = weights = 0
    snap_sha256 = None
    if digest:
        from quantization.fixed_clip import wrapped_snap_sha256  # noqa: PLC0415

        snap_sha256 = wrapped_snap_sha256(model)
    with torch.no_grad():
        for layer in layers.values():
            snap = layer.snap_to_grid()
            if digest:
                bound = (2 ** (layer.bits - 1) - 1) * snap.scales.float().repeat_interleave(layer.group_size, dim=1)
                saturated += int((layer.weight.float().abs() > bound).sum())
                weights += layer.weight.numel()
            snapped = snap.snapped_weight.to(layer.weight.dtype)
            changed += int(not torch.equal(snapped, layer.weight))
            layer.weight.copy_(snapped)
            groups = layer.weight.reshape(layer.weight.shape[0], -1, layer.group_size)
            ordered = groups.float().sort(dim=-1).values
            distinct = 1 + (ordered[..., 1:] != ordered[..., :-1]).sum(dim=-1)
            levels = 2 ** layer.bits - 1
            ok = int(snap.codes.abs().max()) <= levels // 2 and int(distinct.max()) <= levels
            on_grid += int(ok and torch.equal(layer.weight, snapped))
            again = snap_weight(
                layer.weight, layer.bits, layer.group_size, layer.scale_clamp_min, exploratory=layer.exploratory
            ).snapped_weight
            fixed_point += int(torch.equal(again.to(layer.weight.dtype), layer.weight))
    result = {
        "wrapped": len(layers),
        "changed_by_snapping": changed,
        "exactly_on_grid": on_grid,
        "snaps_to_itself_again": fixed_point,
    }
    if digest:
        result["snapped_decoder_linear_sha256"] = snap_sha256
        result["share_of_weights_beyond_their_scale"] = saturated / weights
    return result


def copy_auxiliary_files(model_id: str, revision: Optional[str], out: Path) -> list[str]:
    """Every file of the base repository that is not a weight file, so an engine finds what it found there."""
    source = Path(model_id)
    if not source.is_dir():
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        weights = [f"*{suffix}" for suffix in WEIGHT_SUFFIXES]
        source = Path(snapshot_download(model_id, revision=revision, ignore_patterns=weights))
    copied = []
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        hidden = relative.parts[0].startswith(".")
        skip = path.suffix in WEIGHT_SUFFIXES or hidden or relative.name.endswith(".index.json")
        if path.is_file() and not skip:
            # Overwrites what save_pretrained wrote (config.json included): the architecture is the base model's,
            # and an engine should read the configuration it reads for the base model.
            (out / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out / relative)
            copied.append(relative.as_posix())
    return copied


def export(
    model_id: str,
    revision: Optional[str],
    out: Path,
    device: str,
    aux_from: Optional[str] = None,
    aux_revision: Optional[str] = None,
    group_size: Optional[int] = None,
    exploratory: Optional[Path] = None,
) -> dict[str, Any]:
    """``aux_from`` names where the non-weight files come from when ``model_id`` is a training checkpoint: its
    directory holds the optimizer state and the training chat template, and the exported checkpoint should
    carry the base model's configuration, tokenizer and chat template instead.

    ``exploratory`` is the configuration file of an exploratory quantizer. The export then passes only if the
    stock model snaps to the file's reference digest, or the training checkpoint's run sidecar (in the checkpoint
    directory or its parent) records exactly this quantizer. Raises ``ValueError`` on a sidecar that is missing
    or records another, with ``group_size`` given as well, and without ``exploratory`` for a checkpoint whose
    sidecar records an exploratory quantizer."""
    import torch  # noqa: PLC0415

    started = time.monotonic()
    if exploratory is None and Path(model_id).is_dir():
        common.reject_exploratory_checkpoint(Path(model_id))
    model, notes = probe.load_real_model(model_id, revision)
    names_before = sorted(model.state_dict())
    if device != "cpu":
        model.to(device)
    from quantization import wrap_decoder_linears  # noqa: PLC0415

    # The active grid, or the same 258 layers on the group size asked for.
    quantizer = {**common.QUANTIZER, **({"group_size": group_size} if group_size is not None else {})}
    manifest = wrap_decoder_linears(
        model, bits=quantizer["bits"], group_size=quantizer["group_size"],
        allowed_target_prefixes=tuple(quantizer["allowed_target_prefixes"]),
    )
    binding = None
    if exploratory is not None:
        if group_size is not None:
            raise ValueError("--group-size and --exploratory-quantizer are two different diagnostics: give one")
        from quantization import fixed_clip  # noqa: PLC0415

        spec = fixed_clip.load_exploratory_quantizer(exploratory)
        quantizer = common.exploratory_quantizer_record(fixed_clip.apply_exploratory_quantizer(model, spec))
        binding = {"is_stock": (model_id, revision) == (spec["stock_model"], spec["stock_revision"])}
        if not binding["is_stock"]:
            sidecar = common.find_checkpoint_sidecar(Path(model_id))
            beside = Path(model_id) if sidecar is None else sidecar.parent
            common.verify_recorded_quantizer(beside, quantizer, required=True)
            binding["sidecar_verified"] = str(sidecar)
    snapped = snap_wrapped_layers(model, digest=exploratory is not None)
    names_after = sorted(model.state_dict())
    report: dict[str, Any] = {
        "source_model": model_id,
        "source_revision": revision,
        "loader": notes.get("loader"),
        "tower_attention": notes.get("tower_attention"),
        "wrapped_linears": manifest["wrap"]["num_wrapped_modules"],
        "manifest_violations": len(manifest["summary"]["violations"]),
        **snapped,
        "parameter_names_unchanged_by_wrap": names_before == names_after,
        "num_tensors": len(names_after),
        "dtypes": sorted({str(parameter.dtype) for parameter in model.parameters()}),
    }
    expected = probe.EXPECTED_WRAPPED_LINEARS
    report["passed"] = bool(
        report["wrapped_linears"] == expected == snapped["wrapped"] == snapped["exactly_on_grid"]
        and report["manifest_violations"] == 0
        and report["parameter_names_unchanged_by_wrap"]
    )
    if binding is not None:
        report["exploratory"] = {"name": spec["name"], **binding}
        if binding["is_stock"]:
            reference = spec["reference_snapped_decoder_linear_sha256"]
            report["exploratory"]["matches_the_reference_snap"] = snapped["snapped_decoder_linear_sha256"] == reference
            report["passed"] = report["passed"] and report["exploratory"]["matches_the_reference_snap"]
    if not report["passed"]:
        return report  # nothing is written for a model that is not what it should be
    out.mkdir(parents=True, exist_ok=True)
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.save_pretrained(out, safe_serialization=True)
    report["auxiliary_files_from"] = aux_from or model_id
    report["auxiliary_files"] = copy_auxiliary_files(aux_from or model_id, aux_revision if aux_from else revision, out)
    report["group_size"] = quantizer["group_size"]
    report["off_grid"] = common.off_grid_label(quantizer) if binding is None else f"exploratory: {spec['name']}"
    sidecar = common.write_quantizer_sidecar(out, quantizer, {"stage": "export", "source_model": model_id})
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["checkpoint_weights"] = "bf16_snapped_to_grid"
    payload["packed"] = False
    sidecar.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    report["files"] = sorted(path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file())
    report["weight_bytes"] = sum(path.stat().st_size for path in out.rglob("*.safetensors"))
    report["seconds"] = round(time.monotonic() - started, 1)
    (out / "export_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=probe.MODEL_ID, help="Hub id or a local master-weight checkpoint")
    parser.add_argument("--revision", default=None, help="default: the pinned revision for the default model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:0")
    parser.add_argument("--aux-from", default=None, help="Hub id whose non-weight files the export carries")
    parser.add_argument("--aux-revision", default=None)
    parser.add_argument("--group-size", type=int, default=None, help="another group size than the active grid's")
    parser.add_argument("--exploratory-quantizer", type=Path, default=None, help="a diagnostic run's quantizer file")
    parser.add_argument(
        "--measure-only", action="store_true",
        help="--out names an existing export: print the snap digest of its stored decoder linears, write nothing",
    )  # fmt: skip
    args = parser.parse_args(argv)
    if args.measure_only:
        from quantization.fixed_clip import stored_snap_sha256  # noqa: PLC0415

        paths = json.loads(MODULE_MANIFEST.read_text(encoding="utf-8"))["wrap"]["wrapped_paths"]
        digest = stored_snap_sha256(args.out, paths)
        print(json.dumps({"export": str(args.out), "decoder_linears": len(paths),
                          "snapped_decoder_linear_sha256": digest}))  # fmt: skip
        return 0
    import torch  # noqa: PLC0415

    revision = args.revision or (probe.MODEL_REVISION if args.model == probe.MODEL_ID else None)
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    report = export(
        args.model, revision, args.out, device, args.aux_from, args.aux_revision, args.group_size,
        args.exploratory_quantizer,
    )
    print(json.dumps({key: value for key, value in report.items() if key not in ("files", "auxiliary_files")},
                     indent=2, default=str))
    print(f"{'exported to ' + str(args.out) if report['passed'] else 'NOT exported: the checks failed'}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
