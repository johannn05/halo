"""Prompt 20a, A5: where Gemma 4 E4B's bytes sit, and whether vLLM 0.32 could serve native 3-bit linears or
quantized embeddings from Halo's pinned vLLM image.

    python scripts/edgethink/deployment_audit.py inventory
    python scripts/edgethink/deployment_audit.py vllm-inspect
    # ... the script run on a CPU-only Hugging Face job, its log saved to logs/20a/vllm_inspect.log ...
    python scripts/edgethink/deployment_audit.py feasibility --inspect-log logs/20a/vllm_inspect.log

``inventory`` reads only the safetensors header of the pinned base model (a range request, no weights). Resident
GPU bytes are estimates, anchored on the measured vLLM load of the snapped B1 export (Prompt 16).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import yaml
from huggingface_hub import get_safetensors_metadata

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import hf_jobs_probe_sync  # noqa: E402
from evaluation.gemma4_tokenizer import GEMMA4_MODEL_ID, GEMMA4_MODEL_REVISION  # noqa: E402

OUT_DIR = REPO_ROOT / "artifacts" / "diagnostics_20a"
LOG_DIR = REPO_ROOT / "logs" / "20a"
MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"
SUBMISSION = REPO_ROOT / "competition" / "submission.yaml"
AGENTS = REPO_ROOT / "AGENTS.md"
VLLM_IMAGE = hf_jobs_probe_sync.VLLM_IMAGE
GROUPS = ("attention_projections", "mlp_projections", "embed_tokens", "per_layer_embeddings", "per_layer_projections",
          "norms", "vision_tower", "audio_tower", "other")  # fmt: skip
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I64": 8, "U8": 1, "I8": 1, "BOOL": 1}
GIB = 2**30
# Prompt 16 (docs/RUN_LOG.md, artifacts/packed_probe/b1_step600/*.log), vLLM 0.32.0 on one RTX PRO 6000.
MEASURED_VLLM_LOAD = {
    "snapped_bf16_export": {"checkpoint_bytes": 15_882_477_500, "model_loading_gib": 15.36},
    "w3_codes_in_w4_words_g64": {"checkpoint_bytes": 10_168_791_300, "model_loading_gib": 10.07},
    "source": "vLLM log line 'Model loading took ... GiB memory', artifacts/packed_probe/b1_step600/",
}
# Storage bits per weight of a packed group-quantized tensor with one BF16 scale per group.
PACKED_FORMATS = {"w4_g64": 4 + 16 / 64, "w4_g32": 4 + 16 / 32, "w3_g64": 3 + 16 / 64, "w3_g32": 3 + 16 / 32}
_ATTENTION = re.compile(r"\.self_attn\.[qkvo]_proj\.")
_MLP = re.compile(r"\.mlp\.(?:gate|up|down)_proj\.")
_NORM = re.compile(r"norm\.weight$")
_PLE_PROJECTION = re.compile(r"\.(?:per_layer_model_projection|per_layer_input_gate|per_layer_projection)\.weight$")
_KV_PROJECTION = re.compile(r"\.layers\.(\d+)\.self_attn\.[kv]_proj\.weight$")
_FACT = re.compile(r"^FACT (\S+) = (.*)$")


def tensor_group(name: str) -> str:
    if name.startswith(("model.vision_tower.", "model.embed_vision.")):
        return "vision_tower"
    if name.startswith(("model.audio_tower.", "model.embed_audio.")):
        return "audio_tower"
    if name == "model.language_model.embed_tokens.weight":
        return "embed_tokens"
    if name == "model.language_model.embed_tokens_per_layer.weight":
        return "per_layer_embeddings"
    if _NORM.search(name):
        return "norms"
    if _PLE_PROJECTION.search(name):
        return "per_layer_projections"
    if _ATTENTION.search(name):
        return "attention_projections"
    if _MLP.search(name):
        return "mlp_projections"
    return "other"


def fetch_header(model_id: str = GEMMA4_MODEL_ID, revision: str = GEMMA4_MODEL_REVISION) -> dict[str, dict]:
    """``{tensor name: {dtype, shape, bytes, file}}`` from the safetensors header(s) alone."""
    metadata = get_safetensors_metadata(model_id, revision=revision)
    tensors = {}
    for file_name, header in metadata.files_metadata.items():
        for name, info in header.tensors.items():
            start, end = info.data_offsets
            tensors[name] = {"dtype": info.dtype, "shape": list(info.shape), "bytes": end - start, "file": file_name}
    return tensors


def _numel(shape: Sequence[int]) -> int:
    count = 1
    for size in shape:
        count *= size
    return count


def inventory(
    tensors: Mapping[str, Mapping[str, Any]], manifest: Mapping[str, Any], tied_lm_head: bool = True
) -> dict[str, Any]:
    """Parameters, dtypes and bytes per group, the checkpoint's tensors the loaded model has no module for, and
    estimated resident bytes under vLLM. Raises when a tensor's byte span disagrees with its dtype and shape."""
    groups: dict[str, dict[str, Any]] = {g: {"tensors": 0, "params": 0, "bytes": 0, "dtypes": {}} for g in GROUPS}
    for name, info in sorted(tensors.items()):
        params = _numel(info["shape"])
        if params * DTYPE_BYTES[info["dtype"]] != info["bytes"]:
            raise ValueError(f"{name}: {info['bytes']} bytes on disk for {params} x {info['dtype']}")
        row = groups[tensor_group(name)]
        row["tensors"] += 1
        row["params"] += params
        row["bytes"] += info["bytes"]
        row["dtypes"][info["dtype"]] = row["dtypes"].get(info["dtype"], 0) + params
    kv_shared = set(manifest["architecture"]["kv_shared_layer_indices"])
    unused = [n for n in tensors if (m := _KV_PROJECTION.search(n)) and int(m.group(1)) in kv_shared]
    unused_params = sum(_numel(tensors[n]["shape"]) for n in unused)
    unused_bytes = sum(int(tensors[n]["bytes"]) for n in unused)
    by_component: dict[str, int] = defaultdict(int)
    for module in manifest["modules"]:
        by_component[module["component"]] += int(module["param_count"] or 0)
    total_params = sum(row["params"] for row in groups.values())
    total_bytes = sum(row["bytes"] for row in groups.values())
    ple = {
        name: {"shape": tensors[name]["shape"], "dtype": tensors[name]["dtype"], "bytes": tensors[name]["bytes"]}
        for name in sorted(tensors)
        if tensor_group(name) in ("per_layer_embeddings", "per_layer_projections")
        and ".layers." not in name
    }  # fmt: skip
    per_layer_ple = sorted({re.sub(r"\.layers\.\d+\.", ".layers.N.", n) for n in tensors
                            if tensor_group(n) == "per_layer_projections" and ".layers." in n})  # fmt: skip
    resident = {group: row["bytes"] for group, row in groups.items()}
    resident["attention_projections"] -= unused_bytes
    return {
        "model": {"id": GEMMA4_MODEL_ID, "revision": GEMMA4_MODEL_REVISION},
        "source": "safetensors header only (huggingface_hub.get_safetensors_metadata): no weight was downloaded",
        "lm_head": "tied to embed_tokens: the checkpoint holds no lm_head tensor, so it is counted once"
        if tied_lm_head and not any(name.endswith("lm_head.weight") for name in tensors) else "own tensor",
        "groups": groups,
        "totals": {"tensors": len(tensors), "params": total_params, "bytes": total_bytes,
                   "gib": total_bytes / GIB},  # fmt: skip
        "per_layer_embedding_tensors": {"shared": ple, "per_layer_patterns": per_layer_ple},
        "kv_shared_layers": {
            "layers": sorted(kv_shared),
            "k_v_projection_tensors_in_checkpoint": len(unused),
            "params": unused_params,
            "bytes": unused_bytes,
            "note": "layers that reuse an earlier layer's keys and values carry k_proj/v_proj in the checkpoint "
            "but the loaded model has no module for them (module manifest); the snapped exports drop them",
        },
        "module_manifest": {
            "total_params": manifest["summary"]["total_params"],
            "params_by_component": dict(by_component),
            "checkpoint_minus_manifest_params": total_params - manifest["summary"]["total_params"],
            "explained_by_kv_shared_projections": unused_params,
        },
        "resident_gpu_estimate_bf16": {
            "status": "estimate",
            "bytes_by_group": resident,
            "total_bytes": sum(resident.values()),
            "total_gib": sum(resident.values()) / GIB,
            "assumes": "vLLM keeps every tensor in BF16 on the GPU, embed_tokens once (tied lm_head), the "
            "per-layer embedding table on the GPU, the vision and audio towers loaded (the serve command passes no "
            "--limit-mm-per-prompt and the Prompt 16 log profiles the encoder cache), and no kv-shared k/v",
            "measured": MEASURED_VLLM_LOAD,
            "unexplained_note": "vLLM reported 15.36 GiB for a 14.79 GiB checkpoint: the gap (buffers, padding) "
            "is not attributed to a group",
        },
        "packed_size_estimates_bytes": {
            name: {group: round(groups[group]["params"] * bits / 8) for group in
                   ("attention_projections", "mlp_projections", "embed_tokens", "per_layer_embeddings")}
            for name, bits in PACKED_FORMATS.items()
        },  # fmt: skip
    }


INSPECT_SCRIPT = r"""#!/usr/bin/env bash
# Prompt 20a A5: what vLLM and compressed-tensors in Halo's vLLM image do with 3-bit weights and with quantized
# embeddings. Read-only: reads and imports the installed packages, loads no model, needs no GPU and no token.
# Output is capped at 400 KB; FACT lines are what `deployment_audit.py feasibility` parses.
#
# What it has to settle for Prompt 16's failure (native W3 refused at load: `assert param_data.shape ==
# loaded_weight.shape` in vllm/model_executor/parameter.py load_merged_column_weight, while loading the merged
# gate_up_proj under HummingLinearKernel):
#   1. the packed width compressed-tensors writes for num_bits=3 (pack_to_int32) against the width vLLM's
#      CompressedTensorsWNA16.create_weights allocates (its pack factor), for in_features 2560 and 10240;
#   2. whether HummingLinearKernel (or any mixed-precision kernel) accepts 3-bit weights at group 32 and 64;
#   3. how load_merged_column_weight and the packed-parameter helpers adjust a shard for packing.
set -u
python3 - <<'PY' 2>&1 | head -c 400000
import importlib, importlib.metadata as metadata, importlib.util, inspect, re, traceback
from pathlib import Path

MAX_LINES = 160


def section(name):
    print(f"\n=== SECTION {name} ===", flush=True)


def fact(key, value):
    print(f"FACT {key} = {value}", flush=True)


def version(dist):
    try:
        return metadata.version(dist)
    except Exception as error:
        return f"absent ({error!r})"


def package_root(name):
    spec = importlib.util.find_spec(name)
    return Path(list(spec.submodule_search_locations)[0]) if spec and spec.submodule_search_locations else None


def module_name(path, root):
    return ".".join(path.relative_to(root.parent).with_suffix("").parts)


def find_definition(root, pattern):
    regex = re.compile(pattern)
    for path in sorted(root.rglob("*.py")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                return path, number
    return None, None


def grep(root, pattern, files="*.py", context=1, limit=40):
    regex, shown = re.compile(pattern), 0
    for path in sorted(root.rglob(files)):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for number, line in enumerate(lines, 1):
            if regex.search(line):
                print(f"--- {path}:{number}")
                for index in range(max(0, number - 1 - context), min(len(lines), number + context)):
                    print(f"{index + 1:6d}| {lines[index]}")
                shown += 1
                if shown >= limit:
                    print(f"... stopped after {limit} matches")
                    return shown
    return shown


def print_lines(path, start, count=MAX_LINES):
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    for index in range(max(0, start - 1), min(len(lines), start - 1 + count)):
        print(f"{index + 1:6d}| {lines[index]}")


def show(obj, label, limit=MAX_LINES):
    try:
        lines, start = inspect.getsourcelines(obj)
        fact(f"source.{label}", f"{inspect.getsourcefile(obj)}:{start}")
        for offset, line in enumerate(lines[:limit]):
            print(f"{start + offset:6d}| {line.rstrip()}")
        if len(lines) > limit:
            print(f"... {len(lines) - limit} more lines")
    except Exception as error:
        fact(f"source_error.{label}", repr(error))


def load(path, root):
    try:
        return importlib.import_module(module_name(path, root))
    except Exception as error:
        fact(f"import_error.{module_name(path, root)}", repr(error).replace("\n", " ")[:300])
        return None


section("versions")
for dist in ("vllm", "compressed-tensors", "torch", "transformers"):
    fact(f"version.{dist.replace('-', '_')}", version(dist))
for dist in metadata.distributions():
    name = (dist.metadata["Name"] or "").lower()
    if "humming" in name or "marlin" in name or "machete" in name:
        fact(f"distribution.{name}", dist.version)

VLLM = package_root("vllm")
CT = package_root("compressed_tensors")
fact("path.vllm", VLLM)
fact("path.compressed_tensors", CT)
if VLLM is None or CT is None:
    fact("inspection.complete", False)
    raise SystemExit("vllm or compressed_tensors is not installed here: run this inside the vLLM image")

section("humming_kernel")
path, line = find_definition(VLLM, r"^class HummingLinearKernel\b")
fact("humming.found", f"{path}:{line}" if path else "none")
humming = None
if path:
    module = load(path, VLLM)
    humming = getattr(module, "HummingLinearKernel", None) if module else None
    if humming is not None:
        for method in ("can_implement", "get_min_capability", "create_weights", "process_weights_after_loading",
                       "apply_weights"):
            if method in vars(humming):
                show(getattr(humming, method), f"HummingLinearKernel.{method}")
    else:
        print_lines(path, line, 260)
print("--- humming mentions outside the kernel file")
grep(VLLM, r"[Hh]umming", context=0, limit=40)

section("kernel_selection")
path, line = find_definition(VLLM, r"^def choose_mp_linear_kernel\b")
fact("choose_mp_linear_kernel.found", f"{path}:{line}" if path else "none")
choose = None
if path:
    selection = load(path, VLLM)
    choose = getattr(selection, "choose_mp_linear_kernel", None) if selection else None
    if choose is not None:
        show(choose, "choose_mp_linear_kernel")
    grep(path.parent, r"_POSSIBLE_KERNELS|Kernel,$|Kernel\]", files=path.name, context=0, limit=40)

section("three_bit_probes")
try:
    import torch
    from vllm.scalar_type import scalar_types

    fact("scalar_types.with_3_bits", sorted(n for n in dir(scalar_types) if re.match(r"u?int3", n)))
    config_path, _ = find_definition(VLLM, r"^class MPLinearLayerConfig\b")
    config_module = load(config_path, VLLM) if config_path else None
    MPLinearLayerConfig = getattr(config_module, "MPLinearLayerConfig", None)
    if MPLinearLayerConfig is not None:
        show(MPLinearLayerConfig, "MPLinearLayerConfig", 40)
    kernels = getattr(importlib.import_module(choose.__module__), "_POSSIBLE_KERNELS", []) if choose else []
    if isinstance(kernels, dict):
        kernels = [k for values in kernels.values() for k in values]
    kernels = list(dict.fromkeys(kernels))
    fact("kernels.possible", [getattr(k, "__name__", str(k)) for k in kernels])
    weight_types = {n: getattr(scalar_types, n) for n in dir(scalar_types) if re.match(r"uint[34]b\d+$", n)}
    for type_name, weight_type in weight_types.items():
        for group in (32, 64, 128):
            for full in ((2560, 20480), (10240, 2560)):
                try:
                    config = MPLinearLayerConfig(
                        full_weight_shape=full, partition_weight_shape=full, weight_type=weight_type,
                        act_type=torch.bfloat16, group_size=group, zero_points=False, has_g_idx=False)
                except Exception as error:
                    fact(f"config_error.{type_name}.g{group}", repr(error)[:200])
                    continue
                for kernel in kernels:
                    try:
                        verdict = kernel.can_implement(config)
                    except Exception as error:
                        verdict = f"raised {error!r}"[:200]
                    key = f"can_implement.{kernel.__name__}.{type_name}.g{group}.in{full[0]}"
                    fact(key, str(verdict).replace("\n", " ")[:300])
except Exception:
    traceback.print_exc(limit=3)

section("compressed_tensors_wna16")
path, line = find_definition(VLLM, r"^class CompressedTensorsWNA16\b")
fact("wna16.found", f"{path}:{line}" if path else "none")
if path:
    grep(path.parent, r"WNA16_SUPPORTED|pack_factor|packed_factor|num_bits", files=path.name, context=0, limit=40)
    module = load(path, VLLM)
    wna16 = getattr(module, "CompressedTensorsWNA16", None) if module else None
    if module is not None:
        fact("wna16.supported_bits", getattr(module, "WNA16_SUPPORTED_BITS", "not defined"))
        fact("wna16.supported_types", getattr(module, "WNA16_SUPPORTED_TYPES_MAP", "not defined"))
    if wna16 is not None:
        show(wna16.create_weights, "CompressedTensorsWNA16.create_weights")

section("merged_column_loading")
path, line = find_definition(VLLM, r"def load_merged_column_weight\b")
fact("load_merged_column_weight.found", f"{path}:{line}" if path else "none")
if path:
    print_lines(path, line, 60)
    grep(path.parent, r"def _adjust_shard_indexes_for_packing|def adjust_shard_indexes_for_packing|packed_factor",
         files=path.name, context=2, limit=20)
path, line = find_definition(VLLM, r"def weight_loader_v2\b")
if path:
    fact("weight_loader_v2.found", f"{path}:{line}")
    grep(path.parent, r"class MergedColumnParallelLinear|def weight_loader_v2", files=path.name, context=0, limit=10)

section("compressed_tensors_packing")
try:
    import torch

    holder = None
    for found in sorted(CT.rglob("*.py")):
        if "def pack_to_int32" in found.read_text(encoding="utf-8", errors="replace"):
            holder = load(found, CT)
            if holder is not None and hasattr(holder, "pack_to_int32"):
                break
    if holder is None:
        fact("ct.pack_to_int32", "not found")
    else:
        show(holder.pack_to_int32, "pack_to_int32", 80)
        for bits in (3, 4):
            for columns in (2560, 10240):
                codes = torch.zeros((4, columns), dtype=torch.int8)
                try:
                    packed = holder.pack_to_int32(codes, bits)
                    fact(f"ct.pack_shape.bits{bits}.in{columns}", tuple(packed.shape))
                except Exception as error:
                    fact(f"ct.pack_shape.bits{bits}.in{columns}", f"raised {error!r}"[:200])
                fact(f"pack_factor_formula_shape.bits{bits}.in{columns}", (4, columns // (32 // bits)))
except Exception:
    traceback.print_exc(limit=3)

section("embedding_quantization")
embedding = VLLM / "model_executor" / "layers" / "vocab_parallel_embedding.py"
fact("embedding.file", embedding if embedding.exists() else "absent")
if embedding.exists():
    grep(embedding.parent, r"quant_method|UnquantizedEmbeddingMethod|quant_config|def embedding\b",
         files=embedding.name, context=1, limit=40)
for path in sorted(VLLM.rglob("compressed_tensors.py")):
    text = path.read_text(encoding="utf-8", errors="replace")
    fact(f"embedding.mentions_in.{path.relative_to(VLLM)}", len(re.findall(r"VocabParallelEmbedding|ParallelLMHead",
                                                                          text)))
    grep(path.parent, r"VocabParallelEmbedding|ParallelLMHead|UnquantizedEmbedding", files=path.name, context=2,
         limit=20)
for name in ("gemma4.py", "gemma4_mm.py"):
    for path in sorted((VLLM / "model_executor" / "models").glob(name)):
        print(f"--- {path}")
        grep(path.parent, r"embed_tokens_per_layer|per_layer_model_projection|VocabParallelEmbedding|ParallelLMHead"
             r"|kv_shared|num_kv_shared|limit_per_prompt|language_model_only|vision_tower|audio_tower",
             files=name, context=1, limit=50)

section("done")
fact("inspection.complete", True)
PY
"""


def humming_block(facts: Mapping[str, str]) -> dict[str, Any]:
    """What the inspection log says about native 3-bit serving; ``None`` where a fact is missing."""
    prefix = "can_implement."
    can = {key.removeprefix(prefix): value for key, value in facts.items() if key.startswith(prefix)}
    shapes = {}
    for bits in (3, 4):
        for columns in (2560, 10240):
            written = facts.get(f"ct.pack_shape.bits{bits}.in{columns}")
            expected = facts.get(f"pack_factor_formula_shape.bits{bits}.in{columns}")
            shapes[f"bits{bits}.in{columns}"] = {
                "compressed_tensors_writes": written, "width_at_32_div_bits_per_word": expected,
                "agree": None if written is None or expected is None else written == expected,
            }  # fmt: skip

    def accepts(group: int) -> Optional[bool]:
        verdicts = [v for k, v in can.items() if k.startswith("HummingLinearKernel.uint3") and f".g{group}." in k]
        return None if not verdicts else all(v.startswith("(True") or v == "True" for v in verdicts)

    return {
        "status": "inspected",
        "versions": {k.removeprefix("version."): v for k, v in facts.items() if k.startswith("version.")},
        "humming_kernel": facts.get("humming.found"),
        "possible_kernels": facts.get("kernels.possible"),
        "three_bit_scalar_types": facts.get("scalar_types.with_3_bits"),
        "wna16_supported_bits": facts.get("wna16.supported_bits"),
        "humming_accepts_w3_g32": accepts(32),
        "humming_accepts_w3_g64": accepts(64),
        "can_implement": can,
        "packed_shapes": shapes,
        "packed_shapes_note": "compressed-tensors' packed width against the width of 32 // num_bits codes per word; "
        "the width vLLM actually allocates is in CompressedTensorsWNA16.create_weights and the Humming kernel's "
        "source, read by hand",
        "load_merged_column_weight": facts.get("load_merged_column_weight.found"),
        "prompt16_error": "assert param_data.shape == loaded_weight.shape in load_merged_column_weight (merged "
        "gate_up_proj, HummingLinearKernel, compressed-tensors 0.17 packing ten 3-bit codes per int32)",
        "read_by_hand": "sections humming_kernel, compressed_tensors_wna16 and merged_column_loading of the log",
    }


def embedding_block(facts: Mapping[str, str]) -> dict[str, Any]:
    mentions = {k.removeprefix("embedding.mentions_in."): int(v) for k, v in facts.items()
                if k.startswith("embedding.mentions_in.")}  # fmt: skip
    return {
        "status": "inspected",
        "vocab_parallel_embedding_file": facts.get("embedding.file"),
        "compressed_tensors_config_mentions_of_embedding_layers": mentions,
        "compressed_tensors_may_quantize_embeddings": any(mentions.values()) if mentions else None,
        "read_by_hand": "section embedding_quantization: whether VocabParallelEmbedding takes a quant method from "
        "compressed-tensors, and whether gemma4.py builds embed_tokens_per_layer with quant_config (only then "
        "would a quantized per-layer table reduce resident memory)",
    }


def parse_inspection(text: str) -> dict[str, str]:
    """The ``FACT key = value`` lines of an inspection log; a later line overrides an earlier one."""
    return {m.group(1): m.group(2) for line in text.splitlines() if (m := _FACT.match(line.strip()))}


def compliance(submission: Mapping[str, Any], agents_sha256: str, submission_sha256: str) -> dict[str, Any]:
    return {
        "track": submission.get("track"),
        "base_commit": submission.get("base_commit"),
        "builds_on": submission.get("builds_on"),
        "rules": {
            "runtime_installs": "none: the rerun installs nothing and a change to pyproject.toml or uv.lock is not "
            "installed; a serving path must run on the public Halo images as shipped",
            "setup_time": "the rerun has 30 minutes apart from retraining and evaluating a model; run.command runs "
            "at least twice on each side, so it must finish in a few minutes, model download included",
            "tokens_and_network": "no token, nothing uploaded; download only public models and data; "
            "--report_to=none",
            "single_node": "one node, 1 to 8 GPUs; H100, H200, B200, B300 or RTX 6000 PRO, ranked per type",
            "builds_on": "every reused published work is named in builds_on; ask the participant, do not guess",
            "licensing": "changes to Halo are under the Halo License; separate code is Apache-2.0; a trained model "
            "follows its base model's license (README, License; Competition Terms)",
            "repository": "no file over 10 MB, changed files under 100 MB with history; no symlinks, submodules or "
            "secrets",
        },
        "implication": "a native-3-bit or quantized-embedding serving path counts only if the pinned vLLM image "
        "serves it unmodified: no patched vLLM, no pip install at run time",
        "sources_sha256": {"AGENTS.md": agents_sha256, "competition/submission.yaml": submission_sha256},
    }


def feasibility(inspect_log: Optional[Path]) -> dict[str, Any]:
    submission = yaml.safe_load(SUBMISSION.read_text(encoding="utf-8"))
    digest = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (AGENTS, SUBMISSION)}
    report: dict[str, Any] = {"compliance": compliance(submission, digest[AGENTS], digest[SUBMISSION])}
    if inspect_log is None or not inspect_log.exists():
        pending = {"status": "pending inspection", "inspect_log": None if inspect_log is None else str(inspect_log),
                   "run": "the vllm_inspect.sh job, then feasibility --inspect-log <its log>"}  # fmt: skip
        report["humming_int3"] = dict(pending)
        report["embedding_quantization"] = dict(pending)
        return report
    facts = parse_inspection(inspect_log.read_text(encoding="utf-8", errors="replace"))
    report["inspect_log"] = {"path": str(inspect_log), "facts": len(facts),
                             "complete": facts.get("inspection.complete") == "True"}  # fmt: skip
    report["humming_int3"] = humming_block(facts)
    report["embedding_quantization"] = embedding_block(facts)
    return report


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inventory")
    commands.add_parser("vllm-inspect")
    check = commands.add_parser("feasibility")
    check.add_argument("--inspect-log", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.command == "inventory":
        manifest = json.loads(MODULE_MANIFEST.read_text(encoding="utf-8"))
        report = inventory(fetch_header(), manifest)
        _write_json(LOG_DIR / "ple_tensor_inventory.json", report)
        print(json.dumps({"totals": report["totals"], "groups": report["groups"]}, indent=2))
    elif args.command == "vllm-inspect":
        path = OUT_DIR / "vllm_inspect.sh"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(INSPECT_SCRIPT, encoding="utf-8", newline="\n")
        print(f"{path}\nhf jobs run --detach --flavor cpu-basic --timeout 20m {VLLM_IMAGE} -- bash -c "
              f"\"$(cat {path.relative_to(REPO_ROOT).as_posix()})\"")
    else:
        report = feasibility(args.inspect_log)
        _write_json(LOG_DIR / "deployment_feasibility.json", report)
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
