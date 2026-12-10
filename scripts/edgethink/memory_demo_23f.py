"""Allocation-constrained serving of H3-QAT-4 on one RTX PRO 6000 (HF Jobs): vLLM held to a fixed number of GiB.

    python scripts/edgethink/memory_demo_23f.py submit --spent-dollars <spend> [--launch]
    python scripts/edgethink/memory_demo_23f.py run-job ...          (inside the job)
    python scripts/edgethink/memory_demo_23f.py probe ...            (child of run-job, one vLLM engine)

The job packs ``h3_qat_ple_int4`` from the bucket master on the published affine parameters, requires the served
decoder digest and file of every earlier deployment, then starts vLLM once per budget with ``gpu_memory_utilization``
set to that budget's share of the card. It reports resident weights, sampled device memory, the KV cache vLLM
reserves and the concurrency it admits. The card is a 96 GB part held to a budget: this is not a run on an 8 or
12 GB consumer GPU, whose bandwidth, clocks and driver overhead differ.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import combined_deploy_21c3 as c3  # noqa: E402
import conventional_w4_23 as control  # noqa: E402
import h3_affine_23 as wave_c  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import humming_int3_probe_21c1 as c1  # noqa: E402

TARGET = "h3_qat_ple_int4"
# The file every earlier deployment of the target served (Wave D, Wave E, the B200 smoke).
EXPECTED_MODEL_SHA256 = "83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3"
EXPECTED_DECODER_SHA256 = "441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe"
# (budget in GiB, max_model_len): the larger budget first, at the evaluation server's context.
BUDGETS = ((12.0, 16384), (8.0, 4096))
# A small-device scheduler: fewer sequences and a smaller prefill chunk than the evaluation server's defaults.
MAX_NUM_SEQS = 32
MAX_NUM_BATCHED_TOKENS = 4096
CAP_DOLLARS = 0.60
TIMEOUT_MINUTES = 12
STRICT_PEAK_CAP_DOLLARS = 0.46
STRICT_PEAK_TIMEOUT_MINUTES = 10  # 10m * $2.75/h = $0.4583 worst <= $0.46 HF cap
H3_QAT_4_HUB_REPO = "johannn05/edgethink-h3-qat-4-fallback"
GIB = 1024**3
MIB = 1024**2
STRICT_PEAK_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "tag": "strict_12gib_cudagraph",
        "budget_gib": 12.0,
        "max_model_len": 16384,
        "kv_cache_memory_bytes": 4 * GIB,
        "max_num_batched_tokens": 1024,
        "max_num_seqs": 16,
        "enforce_eager": False,
        "cudagraph_capture_sizes": [1, 2, 4, 8],
    },
    {
        "tag": "strict_8gib_cudagraph",
        "budget_gib": 8.0,
        "max_model_len": 4096,
        "kv_cache_memory_bytes": 512 * MIB,
        "max_num_batched_tokens": 1024,
        "max_num_seqs": 8,
        "enforce_eager": False,
        "cudagraph_capture_sizes": [1, 2, 4, 8],
    },
    {
        "tag": "strict_8gib_eager",
        "budget_gib": 8.0,
        "max_model_len": 4096,
        "kv_cache_memory_bytes": 512 * MIB,
        "max_num_batched_tokens": 1024,
        "max_num_seqs": 8,
        "enforce_eager": True,
        "cudagraph_capture_sizes": [],
    },
)
WORK = "/tmp/memory_demo_23f"
REMOTE_ROOT = "memory_demo_23f"
PROBE_TIMEOUT_SECONDS = 300
PACK_TIMEOUT_SECONDS = 300
# The shortest probe worth starting: load and both trials at the RTX PRO 6000's measured pace.
PROBE_RESERVE_SECONDS = 200
PROMPTS = (
    "Explain why the sum of two odd integers is even.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Summarize the causes of the French Revolution in three sentences.",
    "A train travels 120 km in 1.5 hours. What is its average speed in m/s?",
)
LOG_PATTERNS = {
    "model_loading_gib": re.compile(r"Model loading took ([\d.]+) GiB"),
    "available_kv_gib": re.compile(r"Available KV cache memory: ([\d.]+) GiB"),
    "max_concurrency": re.compile(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x"),
    "vllm_consumed_gib": re.compile(r"Actual usage is ([\d.]+) GiB for consumed memory"),
    "vllm_peak_activation_gib": re.compile(r"([\d.]+) GiB for peak activation"),
    "vllm_cudagraph_gib": re.compile(r"([\d.]+) GiB for CUDAGraph memory"),
}


def utilization(budget_gib: float, total_bytes: int) -> float:
    """``gpu_memory_utilization`` for a budget. Raises ``ValueError`` on a budget the card cannot give."""
    share = budget_gib * GIB / total_bytes
    if not 0.0 < share < 1.0:
        raise ValueError(f"a {budget_gib} GiB budget is not a share of a {total_bytes / GIB:.1f} GiB card")
    return share


def serving_facts(text: str) -> dict[str, Any]:
    """What vLLM's log says about one engine: kernels, weights and KV cache, plus the concurrency it admits."""
    facts = c1.log_facts(text)
    for key in ("model_loading_gib", "available_kv_gib", "vllm_consumed_gib", "vllm_peak_activation_gib", "vllm_cudagraph_gib"):
        found = LOG_PATTERNS[key].findall(text)
        facts[key] = float(found[-1]) if found else None
    concurrency = LOG_PATTERNS["max_concurrency"].findall(text)
    facts["max_concurrency"] = (
        {"tokens_per_request": int(concurrency[-1][0].replace(",", "")), "requests": float(concurrency[-1][1])}
        if concurrency
        else None
    )
    return facts


def device_used_mib() -> Optional[int]:
    """Memory in use on GPU 0 by every process, from ``nvidia-smi`` (no CUDA context of its own)."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    return int(result.stdout.strip()) if result.returncode == 0 and result.stdout.strip() else None


class PeakSampler:
    """The largest device memory ``nvidia-smi`` reports while the block runs, sampled every ``period`` s."""

    def __init__(self, period: float = 0.25) -> None:
        self.period, self.peak_mib, self._stop = period, 0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "PeakSampler":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_mib = max(self.peak_mib, device_used_mib() or 0)
            self._stop.wait(self.period)


def probe(args: argparse.Namespace) -> int:
    """One vLLM engine at one budget: load, a warmed ``c=1`` decode trial and an offered ``c=32`` trial."""
    import dataclasses  # noqa: PLC0415
    import os  # noqa: PLC0415
    from vllm import EngineArgs, LLM, SamplingParams  # noqa: PLC0415 - the vLLM image only

    total = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    total_bytes = int(total) * 1024**2
    share = utilization(args.budget_gib, total_bytes)
    max_num_seqs = int(getattr(args, "max_num_seqs", None) or MAX_NUM_SEQS)
    max_num_batched_tokens = int(getattr(args, "max_num_batched_tokens", None) or MAX_NUM_BATCHED_TOKENS)
    kv_cache_memory_bytes = getattr(args, "kv_cache_memory_bytes", None)
    enforce_eager = bool(getattr(args, "enforce_eager", False))
    cg_raw = getattr(args, "cudagraph_capture_sizes", None)
    cg_sizes = [int(x) for x in cg_raw.split(",") if x.strip()] if cg_raw else None

    engine_fields = {f.name for f in dataclasses.fields(EngineArgs)}
    llm_kwargs: dict[str, Any] = {
        "model": str(args.model),
        "dtype": "bfloat16",
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": share,
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_num_batched_tokens,
        "seed": 0,
        "enable_prefix_caching": False,
        "enforce_eager": enforce_eager,
    }
    kv_flag_used = "gpu_memory_utilization"
    if kv_cache_memory_bytes is not None:
        if "kv_cache_memory_bytes" in engine_fields:
            llm_kwargs["kv_cache_memory_bytes"] = int(kv_cache_memory_bytes)
            kv_flag_used = "kv_cache_memory_bytes"
        elif "kv_cache_memory" in engine_fields:
            llm_kwargs["kv_cache_memory"] = int(kv_cache_memory_bytes)
            kv_flag_used = "kv_cache_memory"
    if cg_sizes and (not enforce_eager) and "compilation_config" in engine_fields:
        llm_kwargs["compilation_config"] = {"cudagraph_capture_sizes": cg_sizes}

    target_budget_mib = int(round(args.budget_gib * 1024))
    record: dict[str, Any] = {
        "budget_gib": args.budget_gib,
        "target_budget_mib": target_budget_mib,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": share,
        "kv_cache_memory_bytes": kv_cache_memory_bytes,
        "kv_flag_used": kv_flag_used,
        "enforce_eager": enforce_eager,
        "cudagraph_capture_sizes": cg_sizes,
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "card_total_gib": round(total_bytes / GIB, 2),
        "idle_used_mib": device_used_mib(),
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_num_batched_tokens,
    }
    out = Path(args.out)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    started = time.monotonic()
    try:
        with PeakSampler() as load_peak:
            llm = LLM(**llm_kwargs)
    except Exception as error:  # noqa: BLE001 - capture peak VRAM & error even on startup OOM
        record |= {
            "load_seconds": round(time.monotonic() - started, 1),
            "loaded_used_mib": device_used_mib(),
            "load_peak_used_mib": load_peak.peak_mib,
            "actual_overall_peak_used_mib": load_peak.peak_mib,
            "within_target_budget_mib": False,
            "error": f"{type(error).__name__}: {error}"[:1000],
        }
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        raise
    record |= {"load_seconds": round(time.monotonic() - started, 1), "loaded_used_mib": device_used_mib(),
               "load_peak_used_mib": load_peak.peak_mib}  # fmt: skip
    tokenizer = llm.get_tokenizer()
    texts = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in PROMPTS
    ]
    llm.generate(texts[:1], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
    single = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)
    latencies = []
    with PeakSampler() as c1_peak:
        for text in texts:
            begun = time.perf_counter()
            result = llm.generate([text], single, use_tqdm=False)[0].outputs[0]
            latencies.append(1000.0 * (time.perf_counter() - begun) / len(result.token_ids))
    record["c1_ms_per_token"] = {
        "per_prompt": [round(x, 3) for x in latencies],
        "median": round(sorted(latencies)[len(latencies) // 2], 3),
        "peak_used_mib": c1_peak.peak_mib,
    }
    batch = SamplingParams(temperature=0.0, max_tokens=1024, ignore_eos=True)
    offered = [texts[i % len(texts)] for i in range(32)]
    with PeakSampler() as run_peak:
        begun = time.perf_counter()
        outputs = llm.generate(offered, batch, use_tqdm=False)
        seconds = time.perf_counter() - begun
    tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    completed = sum(1 for o in outputs if o.outputs[0].text is not None)
    overall_peak = max(load_peak.peak_mib, c1_peak.peak_mib, run_peak.peak_mib)
    record["offered_c32"] = {
        "requests": len(offered),
        "completed_requests": completed,
        "completion_rate": round(completed / len(offered), 4),
        "completion_tokens": tokens,
        "seconds": round(seconds, 3),
        "tokens_per_second": round(tokens / seconds, 1),
        "peak_used_mib": run_peak.peak_mib,
    }
    record["actual_overall_peak_used_mib"] = overall_peak
    record["actual_overall_peak_used_gib"] = round(overall_peak / 1024.0, 4)
    record["within_target_budget_mib"] = overall_peak <= target_budget_mib
    record["headroom_mib"] = target_budget_mib - overall_peak
    record["finite_text"] = completed == len(offered)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


def pack_target(train_dir: Path, calibration: Path, work: Path, out: Path) -> tuple[Path, dict[str, Any]]:
    """The target packed from the staged master and checked against the digest and file it has always served.
    Raises ``RuntimeError`` on a failed pack or a file that is not that one."""
    source, trained = control.overlay_source(train_dir, work)
    if trained["final_snap_sha256"] != EXPECTED_DECODER_SHA256:
        raise RuntimeError(f"the staged master's trained digest is {trained['final_snap_sha256']}")
    affine = work / wave_c.AFFINE_PARAMS_FILE
    shutil.copy2(calibration / wave_c.AFFINE_PARAMS_FILE, affine)
    model_dir = work / TARGET
    bench = str(SCRIPTS / "deploy_bench_22f.py")
    steps = {
        "pack": [bench, "pack", "--config", TARGET, "--source", str(source), "--affine-params", str(affine),
                 "--out-dir", str(model_dir), "--out", str(out / "pack.json")],
        "verify": [bench, "verify-packed", "--config", TARGET, "--model", str(model_dir), "--affine-params",
                   str(affine), "--expected-decoder-sha256", EXPECTED_DECODER_SHA256, "--out", str(out / "verify.json")],
    }  # fmt: skip
    record: dict[str, Any] = {}
    for name, command in steps.items():
        record[name] = c3._child([sys.executable, "-u", *command], out / f"{name}.log", PACK_TIMEOUT_SECONDS)
        if record[name]["returncode"] != 0:
            raise RuntimeError(f"{name} exited {record[name]['returncode']}")
        if name == "pack":
            shutil.rmtree(source, ignore_errors=True)
    verified = json.loads((out / "verify.json").read_text(encoding="utf-8"))
    record["verified"] = {key: verified.get(key) for key in (
        "passed", "model_safetensors_sha256", "model_safetensors_bytes", "served_decoder_linear_sha256")}  # fmt: skip
    if not verified.get("passed") or verified.get("model_safetensors_sha256") != EXPECTED_MODEL_SHA256:
        raise RuntimeError(f"the packed file is not the served one: {record['verified']}")
    return model_dir, record


def fetch_hub_model(repo_id: str, revision: Optional[str], work: Path) -> tuple[Path, dict[str, Any]]:
    """Download a pinned Hugging Face Hub checkpoint to ephemeral ``work/hub_model`` and record its safetensors size."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    started = time.monotonic()
    local_dir = work / "hub_model"
    snapshot_download(repo_id, revision=revision, local_dir=str(local_dir))
    safetensors = sorted(local_dir.glob("*.safetensors"))
    total_bytes = sum(p.stat().st_size for p in safetensors)
    return local_dir, {
        "repo_id": repo_id,
        "revision": revision,
        "safetensors_files": {p.name: p.stat().st_size for p in safetensors},
        "serialized_checkpoint_bytes": total_bytes,
        "download_seconds": round(time.monotonic() - started, 1),
    }


def run_job(args: argparse.Namespace) -> int:
    """Inside the job: pack (or fetch a Hub comparator) and run one vLLM engine per budget while the budget lasts."""
    started = time.monotonic()
    work, out, publish_dir = Path(WORK), Path(WORK) / "out", Path(args.publish_dir)
    out.mkdir(parents=True, exist_ok=True)
    hub_model = getattr(args, "hub_model", None)
    hub_revision = getattr(args, "hub_revision", None)
    strict_peak = bool(getattr(args, "strict_peak_profile", False))
    target_label = hub_model or TARGET
    profiles = (
        list(STRICT_PEAK_PROFILES)
        if strict_peak
        else [{"tag": f"budget_{int(b)}gib", "budget_gib": b, "max_model_len": ctx} for b, ctx in BUDGETS]
    )
    report: dict[str, Any] = {
        "target": target_label, "hub_revision": hub_revision,
        "strict_peak_profile": strict_peak,
        "profiles": profiles,
        "budgets": [list(b) for b in BUDGETS], "budget_seconds": args.budget_seconds,
        "label": "allocation-constrained on a 96 GB RTX PRO 6000, not an 8 or 12 GB consumer GPU",
        "probes": {}, "passed": False,
    }  # fmt: skip

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)

    try:
        if hub_model:
            model_dir, report["hub_download"] = fetch_hub_model(hub_model, hub_revision, work)
            if hub_model == H3_QAT_4_HUB_REPO:
                got_sha = c1.file_sha256(model_dir / "model.safetensors")
                report["hub_download"]["model_safetensors_sha256"] = got_sha
                if got_sha != EXPECTED_MODEL_SHA256:
                    raise RuntimeError(f"H3-QAT-4 model.safetensors sha {got_sha} != {EXPECTED_MODEL_SHA256}")
        else:
            model_dir, report["pack"] = pack_target(Path(args.train_dir), Path(args.calibration_dir), work, out)
        publish()
        reserve_s = 120 if strict_peak else PROBE_RESERVE_SECONDS
        for prof in profiles:
            tag = str(prof["tag"])
            if args.budget_seconds - (time.monotonic() - started) < reserve_s:
                report["probes"][tag] = {"verdict": "SKIPPED_BUDGET"}
                continue
            body_path = out / f"{tag}.json"
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()), "probe",
                "--model", str(model_dir),
                "--budget-gib", str(prof["budget_gib"]),
                "--max-model-len", str(prof["max_model_len"]),
                "--out", str(body_path),
            ]
            if prof.get("kv_cache_memory_bytes") is not None:
                cmd.extend(["--kv-cache-memory-bytes", str(prof["kv_cache_memory_bytes"])])
            if prof.get("max_num_batched_tokens") is not None:
                cmd.extend(["--max-num-batched-tokens", str(prof["max_num_batched_tokens"])])
            if prof.get("max_num_seqs") is not None:
                cmd.extend(["--max-num-seqs", str(prof["max_num_seqs"])])
            if prof.get("enforce_eager"):
                cmd.append("--enforce-eager")
            if prof.get("cudagraph_capture_sizes"):
                cmd.extend(["--cudagraph-capture-sizes", ",".join(str(x) for x in prof["cudagraph_capture_sizes"])])
            child = c3._child(cmd, out / f"{tag}.log", PROBE_TIMEOUT_SECONDS)
            text = (out / f"{tag}.log").read_text(encoding="utf-8", errors="replace")
            body = json.loads(body_path.read_text(encoding="utf-8")) if body_path.exists() else {}
            report["probes"][tag] = {
                **body, **serving_facts(text), "returncode": child["returncode"], "seconds": child["seconds"],
                "verdict": "COMPLETED" if child["returncode"] == 0 else "FAILED", "tail": child["tail"][-20:],
            }  # fmt: skip
            publish()
        report["all_probes_executed"] = all(
            report["probes"].get(str(p["tag"]), {}).get("verdict") in ("COMPLETED", "FAILED")
            for p in profiles
        )
        report["passed"] = (
            report["all_probes_executed"] if (hub_model or strict_peak)
            else any(p.get("verdict") == "COMPLETED" for p in report["probes"].values())
        )
    except Exception as error:  # noqa: BLE001 - the record must say why the job stopped
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
        report["traceback"] = traceback.format_exc()[-2000:]
    finally:
        for scratch in (TARGET, "hub_model", "source", "stock"):
            shutil.rmtree(work / scratch, ignore_errors=True)
        publish()
    print(json.dumps({key: report.get(key) for key in ("passed", "error")}, indent=2), flush=True)
    return 0 if report["passed"] else 1


def job_bundle(
    run_tag: str,
    *,
    hub_model: Optional[str] = None,
    hub_revision: Optional[str] = None,
    strict_peak_profile: bool = False,
) -> bundles.Bundle:
    """The one job: its time limit bounds its cost under the cap."""
    if not run_tag.isidentifier():
        raise ValueError(f"--run-tag {run_tag!r} is not a plain name")
    mount, remote = jobs.OUTPUT_MOUNT, f"{REMOTE_ROOT}/{run_tag}"
    timeout_minutes = STRICT_PEAK_TIMEOUT_MINUTES if strict_peak_profile else TIMEOUT_MINUTES
    cap_dollars = STRICT_PEAK_CAP_DOLLARS if strict_peak_profile else CAP_DOLLARS
    strict_flag = " --strict-peak-profile" if strict_peak_profile else ""
    env: dict[str, str] = {"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"}
    if strict_peak_profile:
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    effective_hub = hub_model or (H3_QAT_4_HUB_REPO if strict_peak_profile else None)
    if effective_hub:
        rev_arg = f" --hub-revision {hub_revision}" if hub_revision else ""
        shell = (
            f"python3 -u scripts/edgethink/memory_demo_23f.py run-job "
            f"--hub-model {effective_hub}{rev_arg}{strict_flag} "
            f"--publish-dir {mount}/{remote} --budget-seconds {timeout_minutes * 60 - 60}"
        )
        name = f"edgethink-23f-mem-{run_tag}".replace("_", "-")
    else:
        shell = (
            f"python3 -u scripts/edgethink/memory_demo_23f.py run-job "
            f"--train-dir {mount}/{wave_c.QAT_REMOTE_ROOT}/train --calibration-dir {mount}/{wave_c.CALIBRATION_REMOTE} "
            f"--publish-dir {mount}/{remote} --budget-seconds {timeout_minutes * 60 - 60}"
        )
        name = "edgethink-23f-memory-demo"
    return bundles.Bundle(
        name=name, flavor=c3.FLAVOR, image=jobs.VLLM_IMAGE, timeout_minutes=timeout_minutes,
        remote=remote, cap_dollars=cap_dollars, env=env, shell=shell,
    )  # fmt: skip


def submit(args: argparse.Namespace) -> int:
    bundle = job_bundle(
        args.run_tag,
        hub_model=args.hub_model,
        hub_revision=args.hub_revision,
        strict_peak_profile=args.strict_peak_profile,
    )
    results = (
        ("report.json", *(f"{p['tag']}.log" for p in STRICT_PEAK_PROFILES))
        if args.strict_peak_profile
        else ("report.json", "budget_12gib.log", "budget_8gib.log")
    )
    try:
        record = bundles.launch(
            bundle, args.bucket, {}, submit=args.launch, wait=args.wait, spent_dollars=args.spent_dollars,
            results=results,
            out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )
    except (ValueError, RuntimeError, OSError) as error:
        print(f"stopped: {error}")
        return 2
    print(json.dumps(record, indent=2, default=str))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    submitting = commands.add_parser("submit", help="print the job, or launch it with --launch")
    submitting.add_argument("--bucket", default="johannn05/edgethink-runs")
    submitting.add_argument("--run-tag", default="h3qat4_run1")
    submitting.add_argument("--hub-model", default=None, help="optional HF Hub comparator repo ID")
    submitting.add_argument("--hub-revision", default=None, help="optional pinned HF Hub revision")
    submitting.add_argument("--strict-peak-profile", action="store_true", default=False)
    submitting.add_argument("--spent-dollars", type=float, required=True, help="this line's HF spend so far")
    submitting.add_argument("--launch", action="store_true")
    submitting.add_argument("--wait", action="store_true")
    running = commands.add_parser("run-job")
    running.add_argument("--train-dir", default=None)
    running.add_argument("--calibration-dir", default=None)
    running.add_argument("--hub-model", default=None)
    running.add_argument("--hub-revision", default=None)
    running.add_argument("--strict-peak-profile", action="store_true", default=False)
    running.add_argument("--publish-dir", required=True)
    running.add_argument("--budget-seconds", type=float, required=True)
    probing = commands.add_parser("probe")
    probing.add_argument("--model", required=True)
    probing.add_argument("--budget-gib", type=float, required=True)
    probing.add_argument("--max-model-len", type=int, required=True)
    probing.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    probing.add_argument("--max-num-batched-tokens", type=int, default=None)
    probing.add_argument("--max-num-seqs", type=int, default=None)
    probing.add_argument("--enforce-eager", action="store_true", default=False)
    probing.add_argument("--cudagraph-capture-sizes", default=None)
    probing.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    return {"submit": submit, "run-job": run_job, "probe": probe}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
