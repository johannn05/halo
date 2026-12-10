"""Bits per weight of compressed-tensors checkpoints on the Hub against the grids of this project, from metadata.

    python scripts/edgethink/precision_audit.py fetch --out artifacts/precision_audit/hub_metadata.json
    python scripts/edgethink/precision_audit.py table --metadata artifacts/precision_audit/hub_metadata.json \
        --out artifacts/precision_audit/audit.json

``fetch`` reads the file list, the safetensors headers of every weight file, the model card's metadata and
``config.json`` of each checkpoint of :data:`HUB_CHECKPOINTS` and of the stock model: names, dtypes, shapes and
byte counts, no weight. ``table`` counts, for those checkpoints and for each grid of this project, the packed bits
of the quantized linears and the BF16 bits of everything else, at three scopes: the 258 decoder linears this
project quantizes, the text model, and the model with its vision and audio towers. A tied output embedding is
counted once at every scope; the bytes the weight files really hold are given beside it. A Hub checkpoint's counts
include its buffers (layer scalars, clipping ranges), which the module manifest omits.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from huggingface_hub import HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import hf_jobs_probe_sync as jobs  # noqa: E402
from quantization.mixed_precision import plan_mixed_precision  # noqa: E402
from quantization.ste import MULTIMODAL_COMPONENTS  # noqa: E402

GOOGLE_W4_REPO = "google/gemma-4-E4B-it-qat-w4a16-ct"
GOOGLE_W4_REVISION = "6cd26aaa2357fb2bad8c51699a7558a4d1a965bb"
GOOGLE_W4_LABEL = "Google W4 QAT"
QUASAR_W4_REPO = "QUASAR-QAT/gemma-4-E4B-it-QUASAR-W4A16-G64"
QUASAR_W4_REVISION = "2847dd018aec5d82a823c0d9ce3ceff609c17f9a"
QUASAR_W4_LABEL = "QUASAR W4 QAT g=64"
# metadata key -> (label of its row, repository, pinned commit): the packed checkpoints of the audit, in row order.
HUB_CHECKPOINTS: dict[str, tuple[str, str, str]] = {
    "google_w4": (GOOGLE_W4_LABEL, GOOGLE_W4_REPO, GOOGLE_W4_REVISION),
    "quasar_w4": (QUASAR_W4_LABEL, QUASAR_W4_REPO, QUASAR_W4_REVISION),
}
DEFAULT_MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"
DTYPE_BITS = {"BF16": 16, "F16": 16, "F32": 32, "I8": 8, "I32": 32, "I64": 64}
WEIGHT_FILE_SUFFIX = ".safetensors"
PACKED_SUFFIX, SCALE_SUFFIX, SHAPE_SUFFIX = ".weight_packed", ".weight_scale", ".weight_shape"
PACKED_SUFFIXES = (PACKED_SUFFIX, SCALE_SUFFIX, SHAPE_SUFFIX)
ZERO_POINT_SUFFIX = ".weight_zero_point"
PACKED_FORMAT = "pack-quantized"
CARD_FIELDS = ("license", "license_link", "license_name", "base_model", "base_model_relation", "quantized_by")
TIED_OUTPUT_EMBEDDING = "lm_head.weight"  # tied to the input embedding: one tensor in the model, however it is saved
# label -> (bits per module kind or group, group size); every other decoder linear is at three bits.
PROJECT_GRIDS: dict[str, tuple[dict[str, int], int]] = {
    "W3 g=128": ({}, 128),
    "W3 g=64": ({}, 64),
    "W3 g=32": ({}, 32),
    "w4_o_down": ({"o_proj": 4, "down_proj": 4}, 64),
    "w4_attn_down": ({"attention": 4, "down_proj": 4}, 64),
    "w4_mlp": ({"mlp": 4}, 64),
    "W4 g=64": ({"attention": 4, "mlp": 4}, 64),
}
ACTIVE_GRID = "W3 g=64"


def merge_shard_headers(shards: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, dict[str, Any]]:
    """One table of tensors from the headers of several weight files, keyed by file name.

    Raises ``ValueError`` when two files hold a tensor of the same name.
    """
    tensors: dict[str, dict[str, Any]] = {}
    owner: dict[str, str] = {}
    for file in sorted(shards):
        for name, tensor in shards[file].items():
            if name in tensors:
                raise ValueError(f"{name} is in {owner[name]} and in {file}")
            tensors[name], owner[name] = dict(tensor), file
    return tensors


def fetch_hub_metadata(repo: str, revision: str) -> dict[str, Any]:
    """File sizes, the tensor headers of every weight file, the card's metadata and ``config.json`` of one Hub
    checkpoint. No weight is downloaded."""
    api = HfApi()
    info = api.model_info(repo, revision=revision, files_metadata=True)
    headers = api.get_safetensors_metadata(repo, revision=info.sha)
    shards = {
        file: {
            name: {
                "dtype": tensor.dtype, "shape": list(tensor.shape),
                "bytes": tensor.data_offsets[1] - tensor.data_offsets[0],
            }  # fmt: skip
            for name, tensor in header.tensors.items()
        }
        for file, header in headers.files_metadata.items()
    }
    config = json.loads(Path(hf_hub_download(repo, "config.json", revision=info.sha)).read_text(encoding="utf-8"))
    card = info.card_data.to_dict() if info.card_data else {}
    return {
        "repo": repo,
        "sha": info.sha,
        "files": {sibling.rfilename: sibling.size for sibling in info.siblings},
        "tensors_per_weight_file": {file: len(tensors) for file, tensors in shards.items()},
        "tensors": merge_shard_headers(shards),
        "card": {field: card.get(field) for field in CARD_FIELDS},
        "config": config,
    }


def resolve_weight_scheme(scheme: Mapping[str, Any]) -> dict[str, Any]:
    """The one weight scheme of a compressed-tensors ``quantization_config``, as its first config group states it.

    Raises ``ValueError`` on what this audit cannot count: another method or format than pack-quantized, a
    quantized activation or KV cache, weights that are not symmetric static integers with one scale per group,
    and config groups that differ in bits or group size.
    """
    if scheme.get("quant_method") != "compressed-tensors" or scheme.get("format") != PACKED_FORMAT:
        found = f"{scheme.get('quant_method')!r}, format {scheme.get('format')!r}"
        raise ValueError(f"the audit reads compressed-tensors {PACKED_FORMAT} checkpoints, got {found}")
    if scheme.get("kv_cache_scheme") is not None:
        raise ValueError("the checkpoint quantizes its KV cache: the audit counts weights only")
    groups = scheme.get("config_groups") or {}
    if not groups:
        raise ValueError("the quantization_config names no config group")
    grids = set()
    for name, group in groups.items():
        if group.get("format", PACKED_FORMAT) != PACKED_FORMAT:
            raise ValueError(f"config group {name} is {group['format']!r}, not {PACKED_FORMAT}")
        if group.get("input_activations") is not None or group.get("output_activations") is not None:
            raise ValueError(f"config group {name} quantizes activations: the audit counts weights only")
        weights = group.get("weights") or {}
        expected = {"type": "int", "symmetric": True, "strategy": "group"}
        wrong = {key: weights.get(key) for key, value in expected.items() if weights.get(key) != value}
        if wrong or weights.get("dynamic"):
            raise ValueError(f"config group {name}: weights must be {expected} and static, got {wrong or 'dynamic'}")
        bits, group_size = weights.get("num_bits"), weights.get("group_size")
        if not (isinstance(bits, int) and isinstance(group_size, int) and bits > 0 and group_size > 0):
            raise ValueError(f"config group {name}: num_bits {bits!r} and group_size {group_size!r} are not counts")
        grids.add((bits, group_size))
    if len(grids) != 1:
        raise ValueError(f"the config groups are on different grids (bits, group size): {sorted(grids)}")
    return dict(next(iter(groups.values()))["weights"])


def _scope(name: str) -> str:
    return "multimodal" if any(part in MULTIMODAL_COMPONENTS for part in name.split(".")) else "text"


def checkpoint_census(tensors: Mapping[str, Mapping[str, Any]], *, group_size: Optional[int] = None) -> dict[str, Any]:
    """Parameters and bits of a checkpoint from its tensor headers, with packed linears read as what they encode.

    A packed linear is ``<path>.weight_packed`` (int32 words of codes), ``<path>.weight_scale`` (one scale per
    group) and ``<path>.weight_shape``; its parameters are the scales times ``group_size`` and its bits the code
    bits of those parameters plus the scales as stored. Everything else counts its elements at its dtype. The
    tied output embedding is left out when the input embedding is in the file. Raises ``ValueError`` on a packed
    linear whose words do not hold a whole number of bits per parameter and on a stored zero point, which this
    count has no place for.
    """
    packed = sorted(name[: -len(PACKED_SUFFIX)] for name in tensors if name.endswith(PACKED_SUFFIX))
    if packed and group_size is None:
        raise ValueError("the checkpoint holds packed linears: their group size is needed")
    zero_points = sorted(name for name in tensors if name.endswith(ZERO_POINT_SUFFIX))
    if zero_points:
        raise ValueError(f"{len(zero_points)} zero points are stored, e.g. {zero_points[0]}: not a symmetric grid")
    modules = {}
    for path in packed:
        words, scales = tensors[path + PACKED_SUFFIX], tensors[path + SCALE_SUFFIX]
        params = math.prod(scales["shape"]) * group_size
        code_bits, remainder = divmod(math.prod(words["shape"]) * DTYPE_BITS[words["dtype"]], params)
        if remainder or words["shape"][0] != scales["shape"][0]:
            raise ValueError(f"{path}: {words['shape']} packed words do not encode {params} weights")
        scale_bits = math.prod(scales["shape"]) * DTYPE_BITS[scales["dtype"]]
        modules[path] = {
            "shape": [scales["shape"][0], params // scales["shape"][0]],
            "params": params,
            "code_bits": code_bits,
            "scale_dtype": scales["dtype"],
            "bits": code_bits * params + scale_bits,
            "serialized_bytes": sum(tensors[path + suffix]["bytes"] for suffix in PACKED_SUFFIXES),
        }
    packed_tensors = {path + suffix for path in packed for suffix in PACKED_SUFFIXES}
    tied_twice = TIED_OUTPUT_EMBEDDING in tensors and any(name.endswith("embed_tokens.weight") for name in tensors)
    plain = {"text": {"params": 0, "bits": 0}, "multimodal": {"params": 0, "bits": 0}}
    for name, tensor in tensors.items():
        if name in packed_tensors or (tied_twice and name == TIED_OUTPUT_EMBEDDING):
            continue
        entry = plain[_scope(name)]
        entry["params"] += math.prod(tensor["shape"])
        entry["bits"] += math.prod(tensor["shape"]) * DTYPE_BITS[tensor["dtype"]]
    return {
        "tensors": len(tensors),
        "serialized_tensor_bytes": sum(tensor["bytes"] for tensor in tensors.values()),
        "packed_modules": modules,
        "plain": plain,
        "tied_output_embedding_stored_twice_bytes": tensors[TIED_OUTPUT_EMBEDDING]["bytes"] if tied_twice else 0,
    }


def _size(bits: int, params: int) -> dict[str, Any]:
    return {"params": params, "bpw": bits / params, "bytes": math.ceil(bits / 8)}


def _kind_counts(paths: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in paths:
        kind = path.rsplit(".", 1)[-1]
        counts[kind] = counts.get(kind, 0) + 1
    return dict(sorted(counts.items()))


def weight_file_bytes(files: Mapping[str, Optional[int]]) -> dict[str, int]:
    """How many weight files a file list holds and their bytes together. Raises ``ValueError`` when it holds none."""
    sizes = [int(size) for name, size in files.items() if name.endswith(WEIGHT_FILE_SUFFIX)]
    if not sizes:
        raise ValueError(f"the file list holds no {WEIGHT_FILE_SUFFIX} file")
    return {"weight_files": len(sizes), "model_safetensors_bytes": sum(sizes)}


def packed_checkpoint_row(census: Mapping[str, Any], decoder_linears: Sequence[str]) -> dict[str, Any]:
    """A packed checkpoint at the three scopes; the first scope is restricted to ``decoder_linears``.

    Raises ``ValueError`` when one of ``decoder_linears`` is not packed in the checkpoint.
    """
    modules = census["packed_modules"]
    missing = sorted(set(decoder_linears) - set(modules))
    if missing:
        raise ValueError(f"{len(missing)} decoder linears are not packed in the checkpoint, e.g. {missing[0]}")
    common = [modules[path] for path in decoder_linears]
    others = sorted(set(modules) - set(decoder_linears))
    packed_bits = sum(module["bits"] for module in modules.values())
    packed_params = sum(module["params"] for module in modules.values())
    text, multimodal = census["plain"]["text"], census["plain"]["multimodal"]
    text_bits, text_params = packed_bits + text["bits"], packed_params + text["params"]
    return {
        "quantized_modules": len(modules),
        "quantized_params": packed_params,
        "quantized_bits_per_weight": packed_bits / packed_params,
        "quantized_kinds": _kind_counts(list(modules)),
        "quantized_beyond_the_decoder_linears": {
            "modules": len(others), "params": sum(modules[path]["params"] for path in others),
            "kinds": _kind_counts(others),
        },  # fmt: skip
        "code_bits": sorted({module["code_bits"] for module in modules.values()}),
        "scale_dtypes": sorted({module["scale_dtype"] for module in modules.values()}),
        "decoder_linear": _size(sum(module["bits"] for module in common), sum(module["params"] for module in common)),
        "text_only": _size(text_bits, text_params),
        "multimodal": _size(text_bits + multimodal["bits"], text_params + multimodal["params"]),
    }


def project_rows(modules: Sequence[Mapping[str, Any]], summary: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """BF16 and every grid of :data:`PROJECT_GRIDS` at the three scopes, from the module manifest."""
    frozen = {key: summary[key] for key in ("text_frozen_params", "multimodal_frozen_params")}
    decoder = summary["decoder_linear_params"]
    text = decoder + frozen["text_frozen_params"]
    everything = text + frozen["multimodal_frozen_params"]
    rows: dict[str, dict[str, Any]] = {
        "BF16": {
            "quantized_modules": 0, "quantized_params": 0, "group_size": None, "bits_by_kind": None,
            "decoder_linear": _size(16 * decoder, decoder), "text_only": _size(16 * text, text),
            "multimodal": _size(16 * everything, everything),
        }  # fmt: skip
    }
    for label, (bits, group_size) in PROJECT_GRIDS.items():
        plan = plan_mixed_precision(modules, bits, default_bits=3, group_size=group_size, **frozen)
        rows[label] = {
            "quantized_modules": sum(kind["layers"] for kind in plan["kinds"].values()),
            "quantized_params": decoder,
            "group_size": group_size,
            "bits_by_kind": plan["bits_by_kind"],
            **{scope: plan[scope] for scope in ("decoder_linear", "text_only", "multimodal")},
        }
    return rows


def describe_packed_checkpoint(
    checkpoint: Mapping[str, Any], stock: Mapping[str, Any], decoder_linears: Sequence[str]
) -> dict[str, Any]:
    """One packed Hub checkpoint: what its configuration says, its row of the table and what its files hold.

    Raises ``ValueError`` on a scheme :func:`resolve_weight_scheme` refuses, on headers that do not hold the
    configuration's bits per code at its group size, and on a decoder linear the checkpoint does not pack.
    """
    scheme = checkpoint["config"]["quantization_config"]
    weights = resolve_weight_scheme(scheme)
    census = checkpoint_census(checkpoint["tensors"], group_size=weights["group_size"])
    row = packed_checkpoint_row(census, decoder_linears)
    if row["code_bits"] != [weights["num_bits"]]:
        raise ValueError(
            f"{checkpoint['repo']}: at group size {weights['group_size']} the headers hold {row['code_bits']} bits "
            f"per code, the configuration says {weights['num_bits']}"
        )
    packed = census["packed_modules"]
    stock_names = set(stock["tensors"])
    plain = set(checkpoint["tensors"]) - {path + suffix for path in packed for suffix in PACKED_SUFFIXES}
    absent = sorted(stock_names - plain - {f"{path}.weight" for path in packed})
    added = sorted(plain - stock_names - {TIED_OUTPUT_EMBEDDING})
    stored = weight_file_bytes(checkpoint["files"])
    row["serialized_weight_file_bytes"] = stored["model_safetensors_bytes"]
    return {
        "described": {
            "repo": checkpoint["repo"],
            "sha": checkpoint["sha"],
            "card": checkpoint.get("card"),
            "quantization_config": {
                key: scheme.get(key) for key in ("quant_method", "format", "quantization_status", "version")
            },
            "config_groups": len(scheme["config_groups"]),
            "weights": weights,
            "ignored_modules": len(scheme.get("ignore", [])),
            "zero_points_stored": any(name.endswith(ZERO_POINT_SUFFIX) for name in checkpoint["tensors"]),
            "packed_shapes_are_the_stock_shapes": all(
                stock["tensors"].get(f"{path}.weight", {}).get("shape") == module["shape"]
                for path, module in packed.items()
            ),
            "decoder_linears_all_packed": len(set(decoder_linears) & set(packed)),
            "stock_tensors_absent": {"n": len(absent), "kinds": _kind_counts([n.rsplit(".", 1)[0] for n in absent])},
            "tensors_the_stock_file_lacks": {"n": len(added), "kinds": _kind_counts(added)},
        },
        "row": row,
        "serialized": {
            **stored,
            "tensor_bytes": census["serialized_tensor_bytes"],
            "packed_linears_bytes": sum(module["serialized_bytes"] for module in packed.values()),
            "tied_output_embedding_stored_twice_bytes": census["tied_output_embedding_stored_twice_bytes"],
            "headers_and_padding_bytes": stored["model_safetensors_bytes"] - census["serialized_tensor_bytes"],
            "bits_per_parameter_as_stored": 8 * stored["model_safetensors_bytes"] / row["multimodal"]["params"],
        },
    }


def build_audit(metadata: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The audit of every checkpoint of :data:`HUB_CHECKPOINTS` that ``metadata`` holds, against this project's
    grids and ``metadata["stock"]``'s file. Raises ``ValueError`` when it holds none of them."""
    stock = metadata["stock"]
    present = [key for key in HUB_CHECKPOINTS if key in metadata]
    if not present:
        raise ValueError(f"the metadata holds none of {sorted(HUB_CHECKPOINTS)}")
    decoder_linears = [module["path"] for module in manifest["modules"] if module.get("quantized")]
    summary = manifest["summary"]
    stock_census = checkpoint_census(stock["tensors"])
    stock_stored = weight_file_bytes(stock["files"])
    packed = {key: describe_packed_checkpoint(metadata[key], stock, decoder_linears) for key in present}
    ours = project_rows(manifest["modules"], summary)
    bf16 = ours.pop("BF16")
    bf16["serialized_weight_file_bytes"] = stock_stored["model_safetensors_bytes"]
    rows = {"BF16": bf16, **{HUB_CHECKPOINTS[key][0]: packed[key]["row"] for key in present}, **ours}
    active = rows[ACTIVE_GRID]
    for entry in rows.values():
        entry["decoder_linear_bytes_against_the_active_grid"] = (
            entry["decoder_linear"]["bytes"] - active["decoder_linear"]["bytes"]
        )
        entry["multimodal_bytes_against_the_active_grid"] = (
            entry["multimodal"]["bytes"] - active["multimodal"]["bytes"]
        )
    return {
        **{key: packed[key]["described"] for key in present},
        "decoder_linears": {"modules": len(decoder_linears), "params": summary["decoder_linear_params"]},
        **{
            f"{key}_elements_beyond_the_manifest": {
                scope: packed[key]["row"][scope]["params"] - bf16[scope]["params"]
                for scope in ("decoder_linear", "text_only", "multimodal")
            }
            for key in present
        },
        "rows": rows,
        "serialized": {
            **{key: packed[key]["serialized"] for key in present},
            "stock_bf16": {
                **stock_stored,
                "tensor_bytes": stock_census["serialized_tensor_bytes"],
                "params_in_the_file": sum(scope["params"] for scope in stock_census["plain"].values()),
            },
        },
    }


def markdown(audit: Mapping[str, Any]) -> str:
    lines = [
        "| Checkpoint or grid | Quantized linears | Quantized weights | bpw, 258 decoder linears | Packed MB, same "
        "258 | MB against `W3 g=64` | bpw, text model | bpw, with vision and audio | Packed MB, whole model "
        "| Weight files on the Hub, MB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in audit["rows"].items():
        stored = row.get("serialized_weight_file_bytes")
        lines.append(
            f"| {label} | {row['quantized_modules']} | {row['quantized_params']:,} "
            f"| {row['decoder_linear']['bpw']:.3f} | {row['decoder_linear']['bytes'] / 1e6:,.1f} "
            f"| {row['decoder_linear_bytes_against_the_active_grid'] / 1e6:+,.1f} | {row['text_only']['bpw']:.3f} "
            f"| {row['multimodal']['bpw']:.3f} | {row['multimodal']['bytes'] / 1e6:,.1f} "
            f"| {'' if stored is None else format(stored / 1e6, ',.1f')} |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="read the checkpoints' metadata from the Hub")
    fetch.add_argument("--out", type=Path, required=True)
    table = commands.add_parser("table", help="the audit, from fetched metadata")
    table.add_argument("--metadata", type=Path, required=True)
    table.add_argument("--module-manifest", type=Path, default=DEFAULT_MODULE_MANIFEST)
    table.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        metadata = {key: fetch_hub_metadata(repo, revision) for key, (_, repo, revision) in HUB_CHECKPOINTS.items()}
        metadata["stock"] = fetch_hub_metadata(jobs.MODEL_ID, jobs.MODEL_REVISION)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(metadata, indent=1) + "\n", encoding="utf-8")
        print({label: (entry["sha"][:8], len(entry["tensors"])) for label, entry in metadata.items()})
        return 0
    audit = build_audit(
        json.loads(args.metadata.read_text(encoding="utf-8")),
        json.loads(args.module_manifest.read_text(encoding="utf-8")),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(markdown(audit))
    print(json.dumps({key: audit[key] for key in (*HUB_CHECKPOINTS, "serialized") if key in audit}, indent=2))
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
