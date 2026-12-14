"""Whether vLLM serves a pilot's snap from a packed compressed-tensors checkpoint, and how close it comes to it.

    python scripts/edgethink/packed_probe.py submit --bucket <user>/<bucket> --run <name> \
        --master checkpoints/<master> --snapped checkpoints/<export> --clip-factors calibration/<file> \
        --exploratory-quantizer configs/edgethink/exploratory/<pilot>.json \
        --requests artifacts/generation/retention/requests.jsonl          # prints the job; --submit --wait runs it

One GPU job in Halo's vLLM image, the private bucket its only mount (``run``). ``pack`` recomputes the codes and
BF16 scales of the 258 decoder linears from the master weights under the pilot's quantizer; they must dequantize
to the snapped export byte for byte. They are packed with compressed-tensors' own packer in two ways:
``w3_in_w4`` puts every layer in 4-bit words (the W3 layers' codes, within -3..3, inside them) and
``native_w3_w4`` gives the W3 layers 3-bit words in a second config group. ``serve`` loads the snapped BF16 export
and each packed checkpoint in turn in unmodified vLLM: log-probabilities on 8 prompts, memory, the kernel vLLM
chose and throughput on 32. A refusal is recorded as a result. The packed checkpoints stay in the job's /tmp and
are deleted; only the reports leave it. No custom kernel.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import pkgutil
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import fixed_clip_health  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import hf_jobs_vllm as vllm_jobs  # noqa: E402
from quantization import fixed_clip, mixed_precision  # noqa: E402
from quantization.ste import SCALE_CLAMP_MIN, snap_weight  # noqa: E402

MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"
REPRESENTATIONS = ("w3_in_w4", "native_w3_w4")
CONTAINER_BITS = 4  # w3_in_w4: every layer in the 4-bit words QUASAR's checkpoint uses
SUITES = ("dev_math", "ifeval", "mmlu_pro_non_math", "bfcl_tool_use")
PARITY_PER_SUITE, THROUGHPUT_PER_SUITE = 2, 8
PARITY_NEW_TOKENS, THROUGHPUT_MAX_TOKENS = 16, 1024
TOP_LOGPROBS = 20
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}  # Gemma 4's defaults, as in every evaluation
MAX_MODEL_LEN, GPU_MEMORY_UTILIZATION = 16384, 0.85  # the evaluation server's settings
PACK_TIMEOUT_SECONDS, SERVE_TIMEOUT_SECONDS = 1200, 600  # with the copy, under the job's hour
WORK_DIR = "/tmp/packed_probe"
LOG_PATTERNS = {
    "kernel": re.compile(r"[A-Za-z0-9_]*(?:Marlin|Machete|Exllama|Conch|Allspark|Cutlass|Bitblas)[A-Za-z0-9_]*Kernel"),
    "weights_gib": re.compile(r"Model loading took ([\d.]+) GiB"),
    "kv_cache_gib": re.compile(r"Available KV cache memory: ([\d.]+) GiB"),
    "kv_cache_tokens": re.compile(r"GPU KV cache size: ([\d,]+) tokens"),
}


def ignore_list(modules: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every linear and embedding the probe leaves in BF16, under each name vLLM or the checkpoint may give it.

    From the module manifest: the unquantized ``Linear`` and embedding modules, as written and without the leading
    ``model.``, a language-model module also as ``language_model.model.<rest>``, and the output head as
    ``model.lm_head`` and ``language_model.lm_head``.
    """
    names: set[str] = set()
    for module in modules:
        if module["quantized"] or module["class_name"] not in ("Linear", "Gemma4TextScaledWordEmbedding"):
            continue
        path = module["path"]
        bare = path.removeprefix("model.")
        names |= {path, bare}
        if bare.startswith("language_model."):
            names.add("language_model.model." + bare.removeprefix("language_model."))
        if path == "lm_head":
            names |= {"model.lm_head", "language_model.lm_head"}
    return sorted(names)


def _weights(bits: int, group_size: int) -> dict[str, Any]:
    """The fields of a weight scheme as the checkpoint vLLM 0.32 already served unmodified (QUASAR's) writes them."""
    return {
        "actorder": None, "block_structure": None, "dynamic": False, "group_size": group_size, "num_bits": bits,
        "observer": "memoryless_minmax", "observer_kwargs": {}, "scale_dtype": None, "strategy": "group",
        "symmetric": True, "type": "int", "zp_dtype": None,
    }  # fmt: skip


def layer_bits(representation: str, spec: Mapping[str, Any], path: str) -> int:
    """The width of the words a layer's codes are packed into under ``representation``."""
    if representation == "w3_in_w4":
        return CONTAINER_BITS
    if representation == "native_w3_w4":
        return int(spec["bits_by_kind"][mixed_precision.module_kind(path)])
    raise ValueError(f"unknown representation {representation!r}, expected one of {list(REPRESENTATIONS)}")


def quantization_config(
    representation: str, spec: Mapping[str, Any], paths: Sequence[str], ignore: Sequence[str]
) -> dict[str, Any]:
    """The ``quantization_config`` of ``config.json``: one config group per word width, each naming its kinds."""
    kinds_by_bits: dict[int, set[str]] = {}
    for path in paths:
        kinds_by_bits.setdefault(layer_bits(representation, spec, path), set()).add(mixed_precision.module_kind(path))
    groups = {}
    for index, bits in enumerate(sorted(kinds_by_bits, reverse=True)):
        kinds = "|".join(sorted(kinds_by_bits[bits]))
        targets = ["Linear"] if len(kinds_by_bits) == 1 else [f"re:.*\\.({kinds})$"]
        groups[f"group_{index}"] = {
            "targets": targets, "weights": _weights(bits, spec["group_size"]), "input_activations": None,
            "output_activations": None, "format": "pack-quantized",
        }  # fmt: skip
    return {
        "quant_method": "compressed-tensors", "format": "pack-quantized", "quantization_status": "compressed",
        "config_groups": groups, "ignore": list(ignore), "kv_cache_scheme": None, "global_compression_ratio": None,
    }  # fmt: skip


def probe_prompts(requests: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The first ``PARITY_PER_SUITE`` requests of each suite for parity and the first ``THROUGHPUT_PER_SUITE``
    for throughput, in the order of the frozen file."""
    chosen: dict[str, list[dict[str, Any]]] = {"parity": [], "throughput": []}
    for suite in SUITES:
        rows = [dict(row) for row in requests if str(row["id"]).startswith(f"{suite}::")]
        chosen["parity"] += rows[:PARITY_PER_SUITE]
        chosen["throughput"] += rows[:THROUGHPUT_PER_SUITE]
    return chosen


def compare_logprobs(reference: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]) -> dict:
    """Log-probability parity of two ``serve`` parity records, position by position over the prompts and the
    greedy continuation: the top token's agreement and the absolute difference on the tokens both list."""
    differences, agree, positions, same_continuation = [], 0, 0, 0
    for ours, theirs in zip(reference, candidate):
        if ours["id"] != theirs["id"]:
            raise ValueError(f"the parity records are not in the same order: {ours['id']} and {theirs['id']}")
        same_continuation += ours["greedy_token_ids"] == theirs["greedy_token_ids"]
        steps = list(zip(ours["prompt_logprobs"], theirs["prompt_logprobs"]))
        if ours["greedy_token_ids"] == theirs["greedy_token_ids"]:
            steps += list(zip(ours["greedy_logprobs"], theirs["greedy_logprobs"]))
        for left, right in steps:
            if not left or not right:
                continue
            positions += 1
            agree += max(left, key=left.get) == max(right, key=right.get)
            differences += [abs(left[token] - right[token]) for token in left.keys() & right.keys()]
    return {
        "prompts": len(reference),
        "positions": positions,
        "top1_agreement": agree / positions if positions else None,
        "same_greedy_continuation": same_continuation,
        "logprob_abs_difference": {
            "compared": len(differences),
            "mean": statistics.fmean(differences) if differences else None,
            "max": max(differences, default=None),
        },
    }


def log_facts(text: str) -> dict[str, Any]:
    """What vLLM's own log says about the kernels it chose, the weights' memory and the KV cache."""
    kernels = sorted(set(LOG_PATTERNS["kernel"].findall(text)))
    facts: dict[str, Any] = {"kernels_named": kernels}
    for key in ("weights_gib", "kv_cache_gib"):
        found = LOG_PATTERNS[key].findall(text)
        facts[key] = float(found[-1]) if found else None
    tokens = LOG_PATTERNS["kv_cache_tokens"].findall(text)
    facts["kv_cache_tokens"] = int(tokens[-1].replace(",", "")) if tokens else None
    errors = [line for line in text.splitlines() if re.search(r"(Error|Exception|Unsupported|not supported)", line)]
    facts["error_lines"] = errors[-8:]
    return facts


# --- inside the job ---------------------------------------------------------------------------------------------


def _packer() -> tuple[Callable[..., torch.Tensor], Callable[..., torch.Tensor], str]:
    """compressed-tensors' own ``pack_to_int32`` and ``unpack_from_int32``, wherever this release keeps them.

    Raises ``ImportError`` when the package is absent or defines neither pair.
    """
    import compressed_tensors  # noqa: PLC0415 - in the vLLM image only

    for found in pkgutil.walk_packages(compressed_tensors.__path__, "compressed_tensors."):
        try:
            module = importlib.import_module(found.name)
        except Exception:  # noqa: BLE001, S112 - a submodule that needs an absent extra is not the packer
            continue
        if callable(getattr(module, "pack_to_int32", None)) and callable(getattr(module, "unpack_from_int32", None)):
            return module.pack_to_int32, module.unpack_from_int32, f"{compressed_tensors.__version__} {found.name}"
    version = compressed_tensors.__version__
    raise ImportError(f"compressed_tensors {version} defines no pack_to_int32 and unpack_from_int32")


def _equal_bytes(left: torch.Tensor, right: torch.Tensor) -> bool:
    return torch.equal(left.view(torch.int16), right.view(torch.int16))


def pack(args: argparse.Namespace) -> int:
    """Codes from the master weights, checked against the export, packed both ways and written to ``args.work``.

    Exits 1 when a layer's snap differs from the export's: the packed weights would not be the evaluated model.
    """
    pack_to_int32, unpack_from_int32, version = _packer()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    spec = fixed_clip.load_exploratory_quantizer(args.exploratory_quantizer)
    spec["clip_factors"]["file"] = str(args.clip_factors)  # the same bytes at the bucket's path; checked below
    modules = json.loads(MODULE_MANIFEST.read_text(encoding="utf-8"))["modules"]
    paths = [module["path"] for module in modules if module["quantized"]]
    keys = [f"{path}.weight" for path in paths]
    group_size = spec["group_size"]
    packed: dict[str, dict[str, torch.Tensor]] = {name: {} for name in REPRESENTATIONS}
    refused: dict[str, str] = {}
    checks = {"snap_equals_export": 0, "fp16_scales_changed": 0, "fp16_weights_changed": 0, "scales": 0,
              "params": 0, "params_on_three_bit_levels": 0, "code_bits": 0}  # fmt: skip
    words = {name: {"bits": 0, "unpacks_to_codes": 0, "dequantizes_to_export": 0} for name in REPRESENTATIONS}
    with contextlib.ExitStack() as stack:
        masters = fixed_clip_health.open_weights(stack, args.master, keys)
        exported = fixed_clip_health.open_weights(stack, args.snapped, keys)
        policies = spec["scale_policy_by_kind"]
        fixed = [p for p in paths if policies[mixed_precision.module_kind(p)] == fixed_clip.SCALE_POLICIES[1]]
        shapes = {}
        for path in fixed:
            rows, columns = masters[f"{path}.weight"].get_slice(f"{path}.weight").get_shape()
            shapes[path] = (rows, columns // group_size)
        indices, binding = fixed_clip.verify_clip_factors(spec, shapes)
        table = torch.tensor(binding["factors"], dtype=torch.float32, device=device)
        for path, key in zip(paths, keys):
            bits = int(spec["bits_by_kind"][mixed_precision.module_kind(path)])
            factors = table[indices[path].to(device=device, dtype=torch.int64)] if path in indices else None
            master = masters[key].get_tensor(key).to(device)
            export = exported[key].get_tensor(key).to(device)
            snap = snap_weight(master, bits, group_size, SCALE_CLAMP_MIN, factors, True)
            checks["snap_equals_export"] += _equal_bytes(snap.snapped_weight, export)
            scales = snap.scales.to(torch.bfloat16)
            expanded = scales.repeat_interleave(group_size, dim=1)
            half = (snap.codes.to(torch.float16) * expanded.to(torch.float16)).to(torch.bfloat16)
            checks["fp16_scales_changed"] += int((scales.to(torch.float16).to(torch.bfloat16) != scales).sum())
            checks["fp16_weights_changed"] += int((half != export).sum())
            checks["scales"] += snap.scales.numel()
            checks["params"] += snap.codes.numel()
            checks["code_bits"] += bits * snap.codes.numel()
            checks["params_on_three_bit_levels"] += snap.codes.numel() if bits == 3 else 0
            for name in REPRESENTATIONS:
                if name in refused:
                    continue
                width = layer_bits(name, spec, path)
                try:
                    word = pack_to_int32(snap.codes, width)
                    back = unpack_from_int32(word, width, torch.Size(snap.codes.shape)).to(snap.codes.device)
                except Exception as error:  # noqa: BLE001 - a width the packer refuses is a result
                    refused[name] = f"{type(error).__name__}: {error}"
                    continue
                words[name]["unpacks_to_codes"] += torch.equal(back.to(torch.int8), snap.codes)
                words[name]["dequantizes_to_export"] += _equal_bytes(back.to(torch.bfloat16) * expanded, export)
                words[name]["bits"] += word.numel() * 32 + snap.scales.numel() * 16
                packed[name][f"{path}.weight_packed"] = word.cpu()
                packed[name][f"{path}.weight_scale"] = snap.scales.to(torch.bfloat16).cpu()
                packed[name][f"{path}.weight_shape"] = torch.tensor(list(snap.codes.shape), dtype=torch.int64)
        decoder = set(keys)
        rest = {}
        for file in sorted(Path(args.snapped).glob("*.safetensors")):
            with safe_open(str(file), framework="pt") as handle:
                rest.update({name: handle.get_tensor(name) for name in handle.keys() if name not in decoder})
    config = json.loads((Path(args.snapped) / "config.json").read_text(encoding="utf-8"))
    ignore = ignore_list(modules)
    report: dict[str, Any] = {
        "compressed_tensors": version, "layers": len(paths), "checks": checks, "ignore_entries": len(ignore),
        "numerical_bits_per_weight": (checks["code_bits"] + checks["scales"] * 16) / checks["params"],
        "share_of_weights_on_three_bit_levels": checks["params_on_three_bit_levels"] / checks["params"],
        "snapped_export_bytes": sum(f.stat().st_size for f in Path(args.snapped).glob("*.safetensors")),
        "representations": {},
    }  # fmt: skip
    for name in REPRESENTATIONS:
        entry: dict[str, Any] = {"refused_at_packing": refused.get(name)}
        if name not in refused:
            out = Path(args.work) / name
            out.mkdir(parents=True, exist_ok=True)
            save_file({**rest, **packed[name]}, str(out / "model.safetensors"), metadata={"format": "pt"})
            for aux in Path(args.snapped).iterdir():
                if aux.is_file() and not aux.name.endswith(".safetensors") and aux.name != "config.json":
                    shutil.copy2(aux, out / aux.name)
            config_out = {**config, "quantization_config": quantization_config(name, spec, paths, ignore)}
            (out / "config.json").write_text(json.dumps(config_out, indent=2) + "\n", encoding="utf-8")
            entry |= {
                "dir": str(out),
                "model_safetensors_bytes": (out / "model.safetensors").stat().st_size,
                "packed_linear_bytes": sum(
                    t.numel() * t.element_size() for k, t in packed[name].items() if not k.endswith("_shape")
                ),
                **words[name],
                "storage_bits_per_weight": words[name]["bits"] / checks["params"],
            }
        report["representations"][name] = entry
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "representations"}, indent=2))
    return 0 if checks["snap_equals_export"] == len(paths) else 1


def _logprob_table(entry: Any) -> dict[int, float]:
    return {int(token): float(value.logprob) for token, value in (entry or {}).items()}


def serve(args: argparse.Namespace) -> int:
    """Load one checkpoint in vLLM; parity records on the parity prompts and throughput on the others."""
    from vllm import LLM, SamplingParams  # noqa: PLC0415 - in the vLLM image only

    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    started = time.monotonic()
    llm = LLM(
        model=str(args.model), dtype="bfloat16", max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION, seed=0, enable_prefix_caching=False,
    )  # fmt: skip
    load_seconds = time.monotonic() - started
    memory = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()  # fmt: skip
    tokenizer = llm.get_tokenizer()

    def tokens(row: Mapping[str, Any]) -> dict[str, Any]:
        return {"prompt_token_ids": tokenizer.encode(row["prompt"], add_special_tokens=False)}

    greedy = SamplingParams(
        temperature=0.0, max_tokens=PARITY_NEW_TOKENS, logprobs=TOP_LOGPROBS, prompt_logprobs=TOP_LOGPROBS
    )
    parity = []
    for row, output in zip(prompts["parity"], llm.generate([tokens(r) for r in prompts["parity"]], greedy)):
        completion = output.outputs[0]
        parity.append({
            "id": row["id"],
            "prompt_logprobs": [_logprob_table(entry) for entry in (output.prompt_logprobs or [])[1:]],
            "greedy_token_ids": list(completion.token_ids),
            "greedy_logprobs": [_logprob_table(entry) for entry in (completion.logprobs or [])],
        })  # fmt: skip
    sampled = [
        SamplingParams(**SAMPLING, max_tokens=THROUGHPUT_MAX_TOKENS, seed=int(row["seed"]))
        for row in prompts["throughput"]
    ]
    started = time.monotonic()
    outputs = llm.generate([tokens(r) for r in prompts["throughput"]], sampled)
    seconds = time.monotonic() - started
    generated = sum(len(output.outputs[0].token_ids) for output in outputs)
    result = {
        "model": str(args.model), "load_seconds": load_seconds, "nvidia_smi_used_total_mib": memory,
        "parity": parity,
        "throughput": {"prompts": len(outputs), "max_tokens": THROUGHPUT_MAX_TOKENS, "completion_tokens": generated,
                       "seconds": seconds, "tokens_per_second": generated / seconds},
    }  # fmt: skip
    Path(args.out).write_text(json.dumps(result) + "\n", encoding="utf-8")
    return 0


def _child(command: Sequence[str], log: Path, timeout: int) -> dict[str, Any]:
    """Run ``command`` in its own process group, which is killed whole on a timeout: vLLM's engine process would
    otherwise keep its GPU memory and fail the next load."""
    started = time.monotonic()
    with open(log, "w", encoding="utf-8") as handle:
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode: Optional[int] = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            returncode = None
    text = log.read_text(encoding="utf-8", errors="replace")
    return {"returncode": returncode, "seconds": round(time.monotonic() - started, 1), "log": str(log),
            "tail": text.splitlines()[-25:], **log_facts(text)}  # fmt: skip


def _gpu_memory_used() -> str:
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()  # fmt: skip


def run(args: argparse.Namespace) -> int:
    """The whole probe inside the job: pack, serve the export and each packed checkpoint, compare, clean up.

    Every file of ``args.out_dir`` is copied to ``args.publish_dir`` after each step, so a job that runs out of
    time keeps what it measured.
    """
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    work, out = Path(WORK_DIR), Path(args.out_dir)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"job": job}

    def publish() -> None:
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        args.publish_dir.mkdir(parents=True, exist_ok=True)
        for file in out.iterdir():
            shutil.copy2(file, args.publish_dir / file.name)

    try:
        report["compressed_tensors"] = _packer()[2]
    except ImportError as error:
        report["packer_missing"] = f"{type(error).__name__}: {error}"
        publish()
        return 1
    lines = Path(job["requests"]).read_text(encoding="utf-8").splitlines()
    prompts = probe_prompts([json.loads(line) for line in lines if line.strip()])
    (out / "prompts.json").write_text(json.dumps(prompts) + "\n", encoding="utf-8")
    me = [sys.executable, str(Path(__file__).resolve())]
    snapped = work / "snapped_bf16"  # served from the job's disk, as every evaluation job serves its checkpoint
    started = time.monotonic()
    shutil.copytree(job["snapped"], snapped)
    report["snapped_copy_seconds"] = round(time.monotonic() - started, 1)
    report["pack"] = _child(
        [*me, "pack", "--master", job["master"], "--snapped", str(snapped), "--clip-factors", job["clip_factors"],
         "--exploratory-quantizer", str(REPO_ROOT / job["exploratory_quantizer"]), "--work", str(work),
         "--out", str(out / "pack.json")],
        out / "pack.log", PACK_TIMEOUT_SECONDS,
    )  # fmt: skip
    packing = json.loads((out / "pack.json").read_text(encoding="utf-8")) if (out / "pack.json").exists() else {}
    report["packing"] = packing
    publish()
    served: dict[str, Any] = {}
    report["served"] = served
    candidates = {"snapped_bf16": snapped}
    for name, entry in (packing.get("representations") or {}).items():
        if entry.get("dir"):
            candidates[name] = Path(entry["dir"])
    for name, model in candidates.items():
        record = out / f"{name}.json"
        before = _gpu_memory_used()
        result = _child(
            [*me, "serve", "--model", str(model), "--prompts", str(out / "prompts.json"), "--out", str(record)],
            out / f"{name}.log", SERVE_TIMEOUT_SECONDS,
        )
        result["gpu_memory_used_before_mib"] = before
        body = json.loads(record.read_text(encoding="utf-8")) if record.exists() else None
        result["served"] = body
        if name != "snapped_bf16":
            shutil.rmtree(model, ignore_errors=True)  # a packed checkpoint lives only as long as its check
            result["deleted"] = not model.exists()
        served[name] = result
        reference = (served["snapped_bf16"].get("served") or {}).get("parity")
        if body and reference and name != "snapped_bf16":
            result["parity_against_snapped_bf16"] = compare_logprobs(reference, body["parity"])
        publish()
    for name, result in served.items():
        body = result.get("served")
        if body:
            result["served"] = {**body, "parity": f"{len(body['parity'])} records in {name}.json"}
    shutil.rmtree(work, ignore_errors=True)
    report["temporary_checkpoints_deleted"] = not work.exists()
    publish()
    passed = report["pack"]["returncode"] == 0 and bool((served["snapped_bf16"].get("served") or {}))
    print(json.dumps({"passed": passed, "served": {k: v["returncode"] for k, v in served.items()}}, indent=2))
    return 0 if passed else 1


# --- on the workstation -----------------------------------------------------------------------------------------


def remote_dir(run: str) -> str:
    return f"packed_probe/{vllm_jobs.check_run_name(run)}"


def job_shell_command(run: str) -> str:
    """Unpack the committed checkout, run the probe, copy its reports to the bucket, end with its exit code."""
    source = f"{jobs.OUTPUT_MOUNT}/{remote_dir(run)}"
    archive = f"{jobs.OUTPUT_MOUNT}/{jobs.CODE_REMOTE_PATH}"
    return (
        f"mkdir -p {jobs.REMOTE_REPO} && tar -xzf {archive} -C {jobs.REMOTE_REPO} && "
        f"python3 {jobs.REMOTE_REPO}/scripts/edgethink/packed_probe.py run --job {source}/job.json "
        f"--out-dir /tmp/packed_probe_report --publish-dir {source}"
    )


def job_command(*, bucket: str, run: str, flavor: str, timeout: str, submit: bool) -> list[str]:
    if jobs.parse_duration(timeout) > vllm_jobs.MAX_TIMEOUT_SECONDS:
        raise ValueError(f"--timeout {timeout} is above the two-hour limit of a GPU job")
    return [
        "hf", "jobs", "run", "--detach" if submit else "--dry-run", "--name", f"edgethink-packed-{run}",
        "--flavor", flavor, "--timeout", timeout, "--secrets", "HF_TOKEN", "-e", "HF_HOME=/tmp/hf",
        "-v", f"{jobs.bucket_uri(bucket)}:{jobs.OUTPUT_MOUNT}", jobs.VLLM_IMAGE, "--",
        "bash", "-lc", job_shell_command(run),
    ]  # fmt: skip


def job_description(args: argparse.Namespace) -> dict[str, Any]:
    mount = jobs.OUTPUT_MOUNT
    return {
        "master": f"{mount}/{vllm_jobs.check_bucket_path(args.master)}",
        "snapped": f"{mount}/{vllm_jobs.check_bucket_path(args.snapped)}",
        "clip_factors": f"{mount}/{vllm_jobs.check_bucket_path(args.clip_factors)}",
        "exploratory_quantizer": Path(args.exploratory_quantizer).as_posix(),
        "requests": f"{mount}/{remote_dir(args.run)}/requests.jsonl",
    }


RESULT_FILES = ("report.json", "pack.json", "pack.log", "snapped_bf16.log", "w3_in_w4.log", "native_w3_w4.log",
                "snapped_bf16.json", "w3_in_w4.json", "native_w3_w4.json")  # fmt: skip


def submit(args: argparse.Namespace) -> int:
    jobs.check_bucket(args.bucket)
    requests = vllm_jobs.require_uploadable(args.requests)
    command = job_command(bucket=args.bucket, run=args.run, flavor=args.flavor, timeout=args.timeout,
                          submit=args.submit)  # fmt: skip
    description = job_description(args)
    print(json.dumps(description, indent=2))
    if not args.submit:
        print(shlex.join(command))
        return 0
    dirty = jobs.tracked_changes()
    if dirty:
        raise SystemExit(f"{len(dirty)} tracked file(s) differ from HEAD and would not be in the archive: {dirty[:5]}")
    needed = ["scripts/edgethink/packed_probe.py", Path(args.exploratory_quantizer).as_posix()]
    if subprocess.run(["git", "ls-files", "--error-unmatch", *needed], cwd=REPO_ROOT, capture_output=True).returncode:
        raise SystemExit(f"{needed} must be committed: the job runs the committed checkout")
    record = jobs.require_private_bucket(args.bucket)
    print(f"bucket {record.get('id', args.bucket)}: private")
    stage = args.stage_dir
    stage.mkdir(parents=True, exist_ok=True)
    packed = jobs.build_checkout_archive(stage / jobs.CODE_ARCHIVE_NAME)
    described = stage / f"packed_{args.run}_job.json"
    described.write_text(json.dumps(description) + "\n", encoding="utf-8", newline="\n")
    for local, remote in ((stage / jobs.CODE_ARCHIVE_NAME, jobs.CODE_REMOTE_PATH),
                          (requests, f"{remote_dir(args.run)}/requests.jsonl"),
                          (described, f"{remote_dir(args.run)}/job.json")):  # fmt: skip
        copied = jobs.run_cli(["hf", "buckets", "cp", str(local), jobs.bucket_uri(args.bucket, remote)])
        if copied.returncode != 0:
            raise SystemExit(f"upload of {local} failed: {copied.stderr.strip()[:300]}")
    job_id = jobs.submit_job(command)
    print(f"job {job_id} submitted", flush=True)
    if not args.wait:
        return 0
    limit = jobs.parse_duration(args.timeout) + jobs.WAIT_SLACK_SECONDS
    outcome = vllm_jobs.wait_for_job(job_id, timeout_seconds=limit)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in RESULT_FILES:
        target = args.out_dir / name
        copied = jobs.run_cli(["hf", "buckets", "cp", jobs.bucket_uri(args.bucket, f"{remote_dir(args.run)}/{name}"),
                               str(target)])  # fmt: skip
        files[name] = str(target) if copied.returncode == 0 and target.exists() else None
    logs = jobs.run_cli(["hf", "jobs", "logs", job_id])
    (args.log_dir / f"hf_packed_probe_{args.run}.log").write_text(logs.stdout, encoding="utf-8")
    job_record = jobs.job_record(job_id)
    saved = {"run": args.run, "id": job_id, "code_sha256": packed["sha256"], **outcome, "files": files,
             "cost": vllm_jobs.job_cost(job_record), "still_active": vllm_jobs.active_jobs()}  # fmt: skip
    path = args.log_dir / f"hf_packed_probe_{args.run}.json"
    path.write_text(json.dumps(saved, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: saved[k] for k in ("run", "stage", "reason", "cost", "still_active")}, indent=2, default=str))
    return 0 if outcome["stage"] == "COMPLETED" else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("submit")
    sub.add_argument("--bucket", required=True)
    sub.add_argument("--run", required=True)
    for name in ("--master", "--snapped", "--clip-factors", "--exploratory-quantizer"):
        sub.add_argument(name, required=True)
    sub.add_argument("--requests", type=Path, required=True)
    sub.add_argument("--flavor", default="rtx-pro-6000", choices=sorted(vllm_jobs.DOLLARS_PER_HOUR))
    sub.add_argument("--timeout", default="60m")
    sub.add_argument("--submit", action="store_true")
    sub.add_argument("--wait", action="store_true")
    sub.add_argument("--stage-dir", type=Path, default=jobs.DEFAULT_STAGE)
    sub.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts" / "packed_probe")
    sub.add_argument("--log-dir", type=Path, default=jobs.DEFAULT_LOG_DIR)
    inside = commands.add_parser("run")
    inside.add_argument("--job", type=Path, required=True)
    inside.add_argument("--out-dir", type=Path, required=True)
    inside.add_argument("--publish-dir", type=Path, required=True, help="the run's directory on the bucket's mount")
    packer = commands.add_parser("pack")
    for name in ("--master", "--snapped", "--clip-factors", "--exploratory-quantizer", "--work", "--out"):
        packer.add_argument(name, type=Path, required=True)
    server = commands.add_parser("serve")
    for name in ("--model", "--prompts", "--out"):
        server.add_argument(name, type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "submit" and args.wait and not args.submit:
        raise SystemExit("--wait needs --submit")
    return {"submit": submit, "run": run, "pack": pack, "serve": serve}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
