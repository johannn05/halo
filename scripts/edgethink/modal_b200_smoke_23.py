"""A bounded B200 compatibility smoke of the lead deployment candidate and the Arm B fallbacks, on Modal.

    python scripts/edgethink/modal_b200_smoke_23.py pack --gross-spend-usd <spend> --gpu-usd-per-hour <price> \
        --affine-params <local copy of the published affine parameters> [--submit]
    python scripts/edgethink/modal_b200_smoke_23.py smoke --gross-spend-usd <spend> --gpu-usd-per-hour <price> \
        [--submit]
    python -m modal volume get edgethink-runs b200_smoke_23/<run id> artifacts/b200_smoke_23/
    python scripts/edgethink/modal_b200_smoke_23.py compare --b200-dir artifacts/b200_smoke_23/<run id>

``pack`` packs each target on a CPU Sandbox of the unmodified vLLM image onto the Volume: an Arm B target from
the snapped export there, the lead candidate from the Volume's stock snapshot under its trained decoder master, on
the published affine parameters ``--submit`` uploads once their SHA-256 is checked. ``smoke`` serves the
packed targets on one B200 Sandbox of the same image: GPU facts, the packed file against its pack, the live
dispatch probe, then the deterministic parity record, the report written to the Volume after every part. Both
print their plan and launch nothing without ``--submit``; a Sandbox's timeout is what bounds its cost. ``compare``
contrasts the downloaded records with the ones measured on the RTX PRO 6000.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import torch

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import combined_deploy_21c3 as c3  # noqa: E402
import conventional_w4_23 as control  # noqa: E402
import deploy_bench_22f as bench  # noqa: E402
import h3_affine_23 as wave_c  # noqa: E402
import humming_int3_probe_21c1 as c1  # noqa: E402
import modal_pack_22f as runner  # noqa: E402
import modal_train_eval as base  # noqa: E402
import packed_probe  # noqa: E402

try:
    import modal
except ImportError:  # the plan, the in-Sandbox driver and the tests do not need it
    modal = None

APP_NAME = "edgethink-23e-b200-smoke"
GPU = "B200"
# The lead candidate first: what is left of the budget after it goes to the next.
TARGETS = ("h3_qat_ple_int4", "arm_b_mixed_w3w4_ple_int4", "arm_b_marlin_ple_int8")
PARTS = ("probe", "parity")
CAP_DOLLARS = 1.50
# Modal's list price of a B200, read on modal.com/pricing on 2026-12-07; --gpu-usd-per-hour confirms it at launch.
B200_USD_PER_SECOND = 0.002081
SMOKE_CPU = 4.0
SMOKE_MEMORY_MB = 32768
# Of a Sandbox's lifetime: the container's start before the driver's clock and the last publish after it.
SMOKE_OVERHEAD_SECONDS = 30
SMOKE_MAX_TIMEOUT_S = 16 * 60
GPU_FACTS_TIMEOUT_SECONDS = 90
CHILD_MARGIN_SECONDS = 10
PART_RESERVE_SECONDS = {
    "fetch": bench.PART_RESERVE_SECONDS["pack"],
    "probe": bench.PART_RESERVE_SECONDS["probe"],
    "parity": bench.PART_RESERVE_SECONDS["parity"],
}
# The shortest smoke worth its start: the lead candidate copied, verified and probed.
SMOKE_MIN_TIMEOUT_S = SMOKE_OVERHEAD_SECONDS + PART_RESERVE_SECONDS["fetch"] + PART_RESERVE_SECONDS["probe"]
# The slowest of each part on the RTX PRO 6000 (#22F and Wave A4 jobs); the GPU facts are an estimate.
RTX_PART_SECONDS = {"gpu_facts": 20, "fetch": 45, "probe": 222, "parity": 177}
SOURCE_DIR = f"{base.VOLUME_ROOT}/{c3.ARM_B_SNAPPED_BUCKET}"
REMOTE_ROOT = "b200_smoke_23"
WORK_DIR = "/tmp/b200_smoke_23"
REQUESTS_NAME = "requests_seed0.jsonl"
PACKED_BYTES = {
    "h3_qat_ple_int4": 5914469108, "arm_b_mixed_w3w4_ple_int4": 5709721828, "arm_b_marlin_ple_int8": 7394259172,
}  # fmt: skip
# The packed file of the same target on the RTX PRO 6000 jobs: a pack that differs from it is reported, not refused.
RTX_PACKED_SHA256 = {"h3_qat_ple_int4": "83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3"}
# A target of ``bench.H3_QAT_MASTER`` is packed from the stock snapshot under the trained decoder master: the
# master's Volume directory, the decoder digest its training ended on, and where ``pack --submit`` puts the
# training record and the published affine parameters.
MASTER_DIR = f"{base.VOLUME_ROOT}/masters/{wave_c.QAT_REMOTE_ROOT}"
TRAINED_DECODER_SHA256 = "441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe"
MASTER_INPUTS = f"{REMOTE_ROOT}/inputs_{wave_c.QAT_REMOTE_ROOT}"
AFFINE_PARAMS = f"{base.VOLUME_ROOT}/{MASTER_INPUTS}/{wave_c.AFFINE_PARAMS_FILE}"
TRAIN_REPORT_NAME = "train_report.json"
TRAIN_REPORT = REPO_ROOT / "artifacts" / wave_c.QAT_REMOTE_ROOT / "train" / TRAIN_REPORT_NAME
# What the overlay adds to a pack: the 16 GB snapshot and the master read from the Volume, the merged file
# written, and both held in memory while it is serialized.
OVERLAY_TIMEOUT_S = 8 * 60
OVERLAY_MEMORY_MB = 40960
# The 16-prompt RTX record a target is compared with when it has none of its own: the same decoder, INT8 PLE.
RTX_PARITY_STAND_IN = {"arm_b_mixed_w3w4_ple_int4": "arm_b_mixed_w3w4_ple_int8"}
RTX_PARITY_DIR = REPO_ROOT / "artifacts" / "deploy_22f" / "parity"
# The serve-probe of the same target on the RTX PRO 6000, its 8 parity prompts included.
RTX_PROBES = {
    "h3_qat_ple_int4": (
        REPO_ROOT / "artifacts" / wave_c.QAT_REMOTE_ROOT / "deploy" / "eval__h3_qat_ple_int4" / "h3_qat_ple_int4.json"
    ),
    "arm_b_mixed_w3w4_ple_int4": REPO_ROOT / "logs" / "22f" / "bench" / "hybrid_int4" / "arm_b_mixed_w3w4_ple_int4.json",
}
LOG_DIR = REPO_ROOT / "logs" / "23e"

Launcher = Callable[..., dict[str, Any]]


# ---------------------------------------------------------------------------
# Budget and plan
# ---------------------------------------------------------------------------


def require_targets(names: Sequence[str]) -> list[str]:
    """``names`` when each is a smoke target named once. Raises ``ValueError`` otherwise."""
    if not names or len(set(names)) != len(names) or any(name not in TARGETS for name in names):
        raise ValueError(f"name each target once, of {list(TARGETS)}: got {list(names)}")
    return list(names)


def require_parts(names: Sequence[str]) -> list[str]:
    """``names`` in the order the smoke runs them. Raises ``ValueError`` on one that is not a part."""
    if not names or any(name not in PARTS for name in names):
        raise ValueError(f"--parts takes {list(PARTS)}, got {list(names)}")
    return [part for part in PARTS if part in names]


def packed_dir(target: str) -> str:
    return f"{base.VOLUME_ROOT}/checkpoints/packed_23e_{target}"


def on_volume(path: str) -> str:
    """``path`` of a Sandbox's mount as the Volume names it."""
    return path.removeprefix(f"{base.VOLUME_ROOT}/")


def uses_trained_master(target: str) -> bool:
    """Whether ``target`` is packed from the stock snapshot under the trained decoder master."""
    return bench.DECODERS[bench.TARGETS[target].decoder].source == bench.H3_QAT_MASTER


def verify_arguments(target: str) -> list[str]:
    """What ``verify-packed`` takes beside the model: for a trained master, the published grid and its digest."""
    if not uses_trained_master(target):
        return []
    return ["--affine-params", AFFINE_PARAMS, "--expected-decoder-sha256", TRAINED_DECODER_SHA256]


def same_file_as_rtx(target: str, sha256: Optional[str]) -> Optional[bool]:
    """Whether a packed file of this digest is the RTX PRO 6000 jobs'; ``None`` where either is unknown."""
    return None if sha256 is None or target not in RTX_PACKED_SHA256 else sha256 == RTX_PACKED_SHA256[target]


def smoke_usd_per_second(gpu_usd_per_hour: float) -> float:
    """What the B200 Sandbox costs each second at its CPU and memory limits."""
    return (
        gpu_usd_per_hour / 3600.0
        + SMOKE_CPU * runner.SANDBOX_USD_PER_CORE_SECOND
        + SMOKE_MEMORY_MB / 1024 * runner.SANDBOX_USD_PER_GIB_SECOND
    )


def smoke_budget(gross_spend_usd: float, gpu_usd_per_hour: float, timeout_s: Optional[int] = None) -> dict[str, Any]:
    """The B200 Sandbox's timeout and what it costs when it runs to it; the longest the cap leaves when
    ``timeout_s`` is not given.

    Raises ``SystemExit`` when the spend or the price is not a usable number, when the worst case passes the cap
    and when the timeout is too short for the lead candidate's probe.
    """
    if gross_spend_usd < 0.0 or not gpu_usd_per_hour > 0.0:
        raise SystemExit("give this smoke's gross Modal spend and Modal's B200 price per hour as positive numbers")
    per_second = smoke_usd_per_second(gpu_usd_per_hour)
    longest = int((CAP_DOLLARS - gross_spend_usd) / per_second)
    timeout = min(SMOKE_MAX_TIMEOUT_S, longest) if timeout_s is None else int(timeout_s)
    worst = gross_spend_usd + timeout * per_second
    gate = {
        "gpu": GPU,
        "gpu_usd_per_hour": gpu_usd_per_hour,
        "usd_per_second": round(per_second, 7),
        "gross_spend_usd": gross_spend_usd,
        "timeout_s": timeout,
        "min_timeout_s": SMOKE_MIN_TIMEOUT_S,
        "worst_case_usd": round(timeout * per_second, 4),
        "worst_case_gross_usd": round(worst, 4),
        "cap_usd": CAP_DOLLARS,
    }
    if worst > CAP_DOLLARS or timeout < SMOKE_MIN_TIMEOUT_S:
        raise SystemExit(f"the B200 smoke is refused by its budget gate: {gate}")
    return gate


def pack_budget(gross_spend_usd: float, targets: Sequence[str], gpu_usd_per_hour: float) -> dict[str, Any]:
    """The CPU pack's timeout and worst case. Raises ``SystemExit`` unless the cap still holds the shortest
    B200 smoke after it."""
    if gross_spend_usd < 0.0 or not gpu_usd_per_hour > 0.0:
        raise SystemExit("give this smoke's gross Modal spend and Modal's B200 price per hour as positive numbers")
    overlaid = sum(uses_trained_master(target) for target in targets)
    timeout = (
        runner.SWEEP_PACK_TIMEOUT_S[0] + runner.SWEEP_PACK_TIMEOUT_S[1] * len(targets) + OVERLAY_TIMEOUT_S * overlaid
    )
    memory = OVERLAY_MEMORY_MB if overlaid else runner.PACK_MEMORY_MB
    worst = runner.sandbox_dollars(timeout, runner.PACK_CPU, memory)
    reserve = SMOKE_MIN_TIMEOUT_S * smoke_usd_per_second(gpu_usd_per_hour)
    gate = {
        "gross_spend_usd": gross_spend_usd,
        "timeout_s": timeout,
        "memory_mb": memory,
        "worst_case_usd": worst,
        "shortest_smoke_reserve_usd": round(reserve, 4),
        "worst_case_gross_usd": round(gross_spend_usd + worst + reserve, 4),
        "cap_usd": CAP_DOLLARS,
    }
    if gross_spend_usd + worst + reserve > CAP_DOLLARS:
        raise SystemExit(f"the pack is refused by its budget gate: {gate}")
    return gate


def expected_parts(budget_seconds: float, targets: Sequence[str], parts: Sequence[str]) -> dict[str, dict[str, str]]:
    """Which parts the Sandbox would run if each took its RTX PRO 6000 time: the skip rule of ``run_target``."""
    left = budget_seconds - RTX_PART_SECONDS["gpu_facts"]
    expected: dict[str, dict[str, str]] = {}
    for target in targets:
        expected[target] = {}
        for part in ("fetch", *parts):
            if left < PART_RESERVE_SECONDS[part]:
                expected[target][part] = "SKIPPED_BUDGET"
                break
            expected[target][part] = "RUNS"
            left -= RTX_PART_SECONDS[part]
    return expected


def remote_run_dir(run_id: str) -> str:
    """The run's directory, relative to the Volume. Raises ``ValueError`` on a run id that is not a plain name."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError(f"--run-id {run_id!r} is not a plain name")
    return f"{REMOTE_ROOT}/{run_id}"


def build_plan(
    run_id: str, targets: Sequence[str], parts: Sequence[str], gate: Mapping[str, Any], requests_sha256: str
) -> dict[str, Any]:
    """``plan.json`` of one smoke: every path as the Sandbox sees it."""
    run_dir = f"{base.VOLUME_ROOT}/{remote_run_dir(run_id)}"
    return {
        "smoke": APP_NAME,
        "run_id": run_id,
        "gpu_requested": GPU,
        "image": base.VLLM_IMAGE,
        "targets": require_targets(targets),
        "parts": require_parts(parts),
        "budget_seconds": int(gate["timeout_s"]) - SMOKE_OVERHEAD_SECONDS,
        "requests": f"{run_dir}/inputs/{REQUESTS_NAME}",
        "requests_sha256": requests_sha256,
        "packed": {target: packed_dir(target) for target in targets},
        "publish_dir": run_dir,
        "sync_mount": base.VOLUME_ROOT,
    }


def frozen_requests(log_dir: Path = bench.LOG_DIR) -> tuple[Path, str]:
    """The frozen seed-0 request file and its SHA-256. Raises ``SystemExit`` when it is not the frozen file."""
    path = bench.frozen_inputs(("seed0",), log_dir)[REQUESTS_NAME]
    return path, c1.file_sha256(path)


def pack_shell_command(targets: Sequence[str]) -> str:
    """Pack and verify each target on the container's disk, copy it to a Volume directory that must not exist
    yet and check every copied file's digest there.

    A trained master is first laid over the Volume's stock snapshot, which the overlay reads through a link with
    the Hub switched off, so that nothing is downloaded and nothing written to the Volume's cache.
    """
    python = f"python3 -u {base.REMOTE_REPO}/scripts/edgethink"
    script = f"{python}/deploy_bench_22f.py"
    dump = "python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))))'"
    parts = ["set -euo pipefail"]
    parts += [f"test ! -e {packed_dir(target)}" for target in targets]
    for target in targets:
        work, packed = f"{WORK_DIR}/{target}", packed_dir(target)
        source, grid, cleanup = SOURCE_DIR, "", []
        parts.append(f"mkdir -p {WORK_DIR}")
        if uses_trained_master(target):
            master = f"{WORK_DIR}/{bench.H3_QAT_MASTER}"
            source, grid, cleanup = f"{master}/source", f" --affine-params {AFFINE_PARAMS}", [f"rm -rf {master}"]
            parts += [
                f"mkdir -p {master}/train",
                f"ln -s {MASTER_DIR}/{control.DECODER_MASTER} {master}/train/{control.DECODER_MASTER}",
                f"cp {base.VOLUME_ROOT}/{MASTER_INPUTS}/{TRAIN_REPORT_NAME} {master}/train/{TRAIN_REPORT_NAME}",
                f"ln -s {base.STOCK_SNAPSHOT} {master}/stock",
                f"HF_HUB_OFFLINE=1 {python}/modal_b200_smoke_23.py overlay --train-dir {master}/train "
                f"--work {master}",
            ]
        verify = "".join(f" {word}" for word in verify_arguments(target))
        parts += [
            f"{script} pack --config {target} --source {source}{grid} --out-dir {work} "
            f"--out {work}.pack_report.json",
            *cleanup,
            f"{script} verify-packed --config {target} --model {work}{verify} --out {work}.verify_report.json",
            f"test $(stat -c %s {work}/model.safetensors) -eq {PACKED_BYTES[target]}",
            f"cp {work}.pack_report.json {work}/pack_report.json",
            f"cp {work}.verify_report.json {work}/verify_report.json",
            f"(cd {work} && sha256sum -- * > {work}.SHA256SUMS)",
            f"test ! -e {packed}", f"mkdir -p {packed}", f"cp {work}/* {packed}/", "sync",
            f"(cd {packed} && sha256sum -c {work}.SHA256SUMS)", f"cp {work}.SHA256SUMS {packed}/SHA256SUMS",
            f"echo -n '{runner.REPORT_MARKER}{target}.pack_report.json '", f"{dump} {work}.pack_report.json",
            f"echo -n '{runner.REPORT_MARKER}{target}.verify_report.json '", f"{dump} {work}.verify_report.json",
            f"rm -rf {work}",
        ]  # fmt: skip
    return "; ".join(parts)


def smoke_shell_command(run_id: str) -> str:
    run_dir = f"{base.VOLUME_ROOT}/{remote_run_dir(run_id)}"
    return (
        f"set -euo pipefail; python3 -u {base.REMOTE_REPO}/scripts/edgethink/modal_b200_smoke_23.py run "
        f"--plan {run_dir}/inputs/plan.json --out-dir {WORK_DIR}_out --started-epoch $(date +%s)"
    )


# ---------------------------------------------------------------------------
# Inside the B200 Sandbox
# ---------------------------------------------------------------------------


def gpu_facts(args: argparse.Namespace) -> int:
    """Write the GPU's name and compute capability and how this image's vLLM ranks Humming on it."""
    listed = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    facts: dict[str, Any] = {
        "nvidia_smi": listed.stdout.strip() or listed.stderr.strip(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if facts["cuda_available"]:
        major, minor = torch.cuda.get_device_capability(0)
        built_for = torch.cuda.get_arch_list()
        facts |= {
            "device_name": torch.cuda.get_device_name(0),
            "compute_capability": [major, minor],
            "torch_arch_list": built_for,
            "torch_built_for_this_arch": f"sm_{major}{minor}" in built_for,
            "total_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        }
        try:
            import vllm  # noqa: PLC0415 - in the vLLM image only
            from vllm.model_executor.layers.quantization.utils.humming import priority  # noqa: PLC0415

            facts |= {
                "vllm": vllm.__version__,
                "prefers_humming": bool(priority.prefers_humming(major * 10 + minor)),
                "prefers_humming_source": inspect.getsource(priority.prefers_humming),
            }
        except Exception as error:  # noqa: BLE001 - a fact that cannot be read is reported, not fatal
            facts["humming_priority_error"] = f"{type(error).__name__}: {error}"
    Path(args.out).write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    return 0


def overlay(args: argparse.Namespace) -> int:
    """Inside the pack Sandbox: write the stock snapshot linked at ``args.work/stock`` under the trained decoder
    master to ``args.work/source`` and print the master's record.

    Raises ``RuntimeError`` unless the Hub is switched off (a download would write through the link), a snapshot
    is linked and the training record ends on ``TRAINED_DECODER_SHA256``.
    """
    started = time.monotonic()
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("overlay runs with HF_HUB_OFFLINE=1: a reachable Hub would download through work/stock")
    stock = args.work / "stock"
    if not any(stock.glob("*.safetensors")):
        raise RuntimeError(f"{stock} holds no stock weights: link the Volume's snapshot there before the overlay")
    source, trained = control.overlay_source(args.train_dir, args.work)
    if trained["final_snap_sha256"] != TRAINED_DECODER_SHA256:
        raise RuntimeError(
            f"the training record ends on decoder {trained['final_snap_sha256']}, not on {TRAINED_DECODER_SHA256}"
        )
    report = {
        **trained["decoder_master"],
        "trained_snap_sha256": trained["final_snap_sha256"],
        "stock": str(stock.resolve()),
        "source": str(source),
        "seconds": round(time.monotonic() - started, 1),
    }
    print(f"{runner.REPORT_MARKER}overlay_report.json {json.dumps(report)}", flush=True)
    return 0


def listed_sha256(sums: Path, name: str) -> Optional[str]:
    """The digest ``sha256sum`` wrote for ``name`` in ``sums``; ``None`` when the file or the line is missing."""
    if not sums.is_file():
        return None
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, _, listed = line.partition(" ")
        if listed.strip().lstrip("*") == name:
            return digest
    return None


def smoke_checks(name: str, served: Mapping[str, Any]) -> dict[str, Any]:
    """What the smoke reads off one serve-probe: load, live dispatch, finite generation, memory and speed.

    ``passed`` is the load, the dispatch and the generation. The #22F gate's parity against a BF16-PLE record
    and its resident-drop threshold are reported by ``compare`` and ``vram_drop_ok``, not required here.
    """
    gate = bench.evaluate_dispatch(served, name)
    body = served.get("served") or {}
    gpu = body.get("gpu_inspect") or {}
    latency, throughput = body.get("single_request_latency") or {}, body.get("throughput") or {}
    generated = sum(int(row.get("tokens") or 0) for row in latency.get("records") or [])
    generated += int(throughput.get("completion_tokens") or 0)
    checks = {
        "load_ok": bool(gate["returncode_ok"] and gate["rpc_ok"]),
        "expected_decoder_kernels": dict(bench.DECODERS[bench.TARGETS[name].decoder].kernels),
        "decoder_kernels": gate["decoder_kernels"],
        "decoder_kernel_ok": gate["decoder_kernel_ok"],
        "linear_kernel_histogram": gpu.get("linear_kernel_histogram"),
        "histogram_ok": gate["histogram_ok"],
        "ple_quant_method": (gpu.get("ple_module") or {}).get("quant_method"),
        "ple_dispatch_ok": gate["ple_dispatch_ok"],
        "embed_tokens_unquantized_ok": gate["embed_tokens_unquantized_ok"],
        "non_decoder_unquantized_ok": gate["non_decoder_unquantized_ok"],
        "dispatch_ok": gate["dispatch_ok"],
        "finite_ok": bool(body) and not body.get("has_non_finite_logprob"),
        "generated_tokens": generated,
        "weights_gib": gate["weights_gib"],
        "vram_drop_gib": gate["vram_drop_gib"],
        "vram_drop_ok": gate["vram_drop_ok"],
        "peak_cuda_allocated_gib": (body.get("post_gen_cuda") or {}).get("torch_cuda_max_memory_allocated_gib"),
        "nvidia_smi_used_total_mib": body.get("nvidia_smi_used_total_mib"),
        "load_seconds": body.get("load_seconds"),
        "c1_median_ms_per_token": latency.get("median_ms_per_token"),
        "batch32_tokens_per_second": throughput.get("tokens_per_second"),
    }
    checks["passed"] = bool(
        checks["load_ok"] and checks["dispatch_ok"] and checks["finite_ok"] and generated > 0
    )
    return checks


def _child_timeout(limit: int, remaining: Callable[[], float]) -> int:
    return int(max(1, min(limit, remaining() - CHILD_MARGIN_SECONDS)))


def _read_json(path: Path) -> Optional[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run_target(
    name: str,
    plan: Mapping[str, Any],
    record: dict[str, Any],
    *,
    work: Path,
    out: Path,
    prompts_file: Path,
    remaining: Callable[[], float],
    publish: Callable[[], None],
) -> str:
    """Run one target's parts in order and return its verdict; each part's own status goes to ``record["parts"]``.

    A part is skipped, and the target ended, when less than its reserve is left of the budget. A probe that
    loads with another dispatch than expected does not stop the parity record.
    """
    statuses: dict[str, str] = record.setdefault("parts", {})
    me = [sys.executable, "-u"]
    packed, model_dir = Path(plan["packed"][name]), work / name

    def skipped(part: str) -> bool:
        if remaining() >= PART_RESERVE_SECONDS[part]:
            return False
        statuses[part] = "SKIPPED_BUDGET"
        return True

    if skipped("fetch"):
        return "SKIPPED_BUDGET"
    if not (packed / "model.safetensors").is_file():
        statuses["fetch"] = "NOT_PACKED"
        return "NOT_PACKED"
    try:
        started = time.monotonic()
        shutil.copytree(packed, model_dir)
        copy_seconds = round(time.monotonic() - started, 1)
        verify_json = out / f"{name}_verify.json"
        child = c3._child(
            [*me, str(bench.SCRIPTS / "deploy_bench_22f.py"), "verify-packed", "--config", name,
             "--model", str(model_dir), *verify_arguments(name), "--out", str(verify_json)],
            out / f"{name}_verify.log",
            _child_timeout(bench.FETCH_PACKED_TIMEOUT_SECONDS, remaining),
        )  # fmt: skip
        verified = _read_json(verify_json) or {}
        at_pack = listed_sha256(packed / "SHA256SUMS", "model.safetensors")
        record["packed"] = {
            "packed_from": str(packed),
            "copy_seconds": copy_seconds,
            "model_safetensors_sha256_at_pack": at_pack,
            "expected_model_safetensors_bytes": PACKED_BYTES[name],
            "same_file_as_rtx": same_file_as_rtx(name, verified.get("model_safetensors_sha256")),
            "verify": {**verified, "child": child},
            "passed": bool(
                child["returncode"] == 0 and verified.get("passed") and at_pack is not None
                and verified.get("model_safetensors_sha256") == at_pack
                and verified.get("model_safetensors_bytes") == PACKED_BYTES[name]
            ),
        }  # fmt: skip
        statuses["fetch"] = "OK" if record["packed"]["passed"] else "FAILED"
        publish()
        if not record["packed"]["passed"]:
            return "FAILED_AT_VERIFY"

        if "probe" in plan["parts"]:
            if skipped("probe"):
                return "SKIPPED_BUDGET"
            probe_json = out / f"{name}.json"
            child = c3._child(
                [*me, str(c3.SCRIPTS / "combined_deploy_21c3.py"), "serve-probe", "--model", str(model_dir),
                 "--prompts", str(prompts_file), "--out", str(probe_json)],
                out / f"{name}.log",
                _child_timeout(c3.SERVE_PROBE_TIMEOUT_SECONDS, remaining),
            )  # fmt: skip
            served = {**child, "served": _read_json(probe_json)}
            record["serve_probe"] = c3._compact_served_entry(served, name)
            record["checks"] = smoke_checks(name, served)
            if not record["checks"]["load_ok"]:
                statuses["probe"] = "FAILED_AT_LOAD"
            elif not record["checks"]["dispatch_ok"]:
                statuses["probe"] = "DISPATCH_DIFFERS"
            else:
                statuses["probe"] = "OK" if record["checks"]["passed"] else "GENERATION_FAILED"
            publish()
            if statuses["probe"] == "FAILED_AT_LOAD":
                return "FAILED_AT_LOAD"

        if "parity" in plan["parts"]:
            if skipped("parity"):
                return "SKIPPED_BUDGET"
            parity_json = out / f"{name}.parity.json"
            child = c3._child(
                [*me, str(bench.SCRIPTS / "deploy_bench_22f.py"), "parity-probe", "--model", str(model_dir),
                 "--requests", plan["requests"], "--out", str(parity_json)],
                out / f"{name}.parity.log",
                _child_timeout(bench.PARITY_PROBE_TIMEOUT_SECONDS, remaining),
            )  # fmt: skip
            body = _read_json(parity_json) or {}
            passed = child["returncode"] == 0 and body.get("has_non_finite_logprob") is False
            record["parity_probe"] = {
                **{key: child[key] for key in ("returncode", "seconds")},
                **{key: body.get(key) for key in ("prompts", "load_seconds", "has_non_finite_logprob")},
                **({} if passed else {key: child[key] for key in ("tail", "error_lines")}),
            }
            statuses["parity"] = "OK" if passed else "FAILED"
            publish()
        failed = next((f"{part.upper()}_{status}" for part, status in statuses.items() if status != "OK"), None)
        return failed or "COMPLETED"
    finally:
        shutil.rmtree(model_dir, ignore_errors=True)


def run_smoke(args: argparse.Namespace) -> int:
    """Run ``plan.json`` in the Sandbox, writing ``report.json`` to the Volume and printing it after every part.

    The budget runs from ``args.started_epoch``, taken before this process and its imports started.
    """
    started = time.monotonic() - max(0.0, time.time() - args.started_epoch)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    work, out, publish_dir = Path(WORK_DIR), Path(args.out_dir), Path(plan["publish_dir"])
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        **{key: plan[key] for key in ("smoke", "run_id", "gpu_requested", "image", "parts", "budget_seconds")},
        "started_utc": bench._utc(),
        "gpu_facts": None,
        "targets": [],
        "tmp_cleaned": False,
    }

    def remaining() -> float:
        return float(plan["budget_seconds"]) - (time.monotonic() - started)

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        text = json.dumps(report, indent=2, default=str)
        (out / "report.json").write_text(text + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)
        if plan.get("sync_mount"):  # a Sandbox's writes reach the Volume for good when its mount is synced
            report["volume_sync_returncode"] = subprocess.run(["sync", plan["sync_mount"]], check=False).returncode
        print(f"{runner.REPORT_MARKER}report.json {json.dumps(report, default=str)}", flush=True)

    try:
        c1.verify_sha256(Path(plan["requests"]), plan["requests_sha256"], "the frozen seed-0 request file")
        facts_json = out / "gpu_facts.json"
        child = c3._child(
            [sys.executable, "-u", str(Path(__file__).resolve()), "gpu-facts", "--out", str(facts_json)],
            out / "gpu_facts.log",
            _child_timeout(GPU_FACTS_TIMEOUT_SECONDS, remaining),
        )
        report["gpu_facts"] = _read_json(facts_json) or {"error": child["tail"]}
        publish()
        prompts_file = c3._prepare_prompts_bundle(Path(plan["requests"]), out)
        for name in plan["targets"]:
            record: dict[str, Any] = {"target": name}
            report["targets"].append(record)
            record["verdict"] = run_target(
                name, plan, record, work=work, out=out, prompts_file=prompts_file, remaining=remaining,
                publish=publish,
            )  # fmt: skip
            publish()
        return 0 if all(record["verdict"] == "COMPLETED" for record in report["targets"]) else 1
    except Exception as error:  # noqa: BLE001 - the report must say why the smoke stopped
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()[-2000:]
        return 1
    finally:
        shutil.rmtree(work, ignore_errors=True)
        report["tmp_cleaned"] = not work.exists()
        report["ended_utc"] = bench._utc()
        publish()


# ---------------------------------------------------------------------------
# Workstation: launch and comparison
# ---------------------------------------------------------------------------


def launch_sandbox(
    command: str, *, uploads: Mapping[str, Path], required: Optional[Mapping[str, str]] = None, **options: Any
) -> dict[str, Any]:
    """Put ``uploads`` (Volume path to local file) on the Volume, run ``command`` in a Sandbox of the unmodified
    vLLM image with this checkout, and return what it printed.

    A Sandbox stopped by its timeout is reported (``timed_out``), with the reports it printed until then.
    Raises ``SystemExit`` when a ``required`` Volume path (to what puts it there) is missing, before anything
    is uploaded or started.
    """
    if modal is None:
        raise SystemExit("the modal package is not installed: nothing was started")
    volume = modal.Volume.from_name(base.VOLUME_NAME, create_if_missing=False, version=2)
    for entry, remedy in (required or {}).items():
        parent = entry.rsplit("/", 1)[0]
        if entry not in {listed.path for listed in volume.listdir(parent)}:
            raise SystemExit(f"{entry} is not on the Volume {base.VOLUME_NAME}: {remedy}")
    if uploads:
        with volume.batch_upload(force=True) as batch:
            for remote, local in uploads.items():
                batch.put_file(str(local), f"/{remote}")
    image = (
        modal.Image.from_registry(base.VLLM_IMAGE)
        .entrypoint([])
        .add_local_dir(str(REPO_ROOT), remote_path=base.REMOTE_REPO, ignore=base.LOCAL_DIR_IGNORE)
    )
    started = time.monotonic()
    # A Sandbox of a looked-up app outlives a dropped connection; its timeout bounds what it can cost.
    sandbox = modal.Sandbox.create(
        "bash", "-lc", command, app=modal.App.lookup(APP_NAME, create_if_missing=True), image=image,
        volumes={base.VOLUME_ROOT: volume}, **options,
    )  # fmt: skip
    print(f"sandbox {sandbox.object_id} in app {APP_NAME} (timeout {options['timeout']} s)", flush=True)
    lines: list[str] = []
    timed_out = False
    try:
        for line in sandbox.stdout:
            lines.append(line.rstrip("\n"))
            if not line.startswith(runner.REPORT_MARKER):
                print(line, end="", flush=True)
        sandbox.wait(raise_on_termination=False)
    except modal.exception.SandboxTimeoutError:
        timed_out = True
    except KeyboardInterrupt:
        sandbox.terminate()
        raise
    errors = [line.rstrip("\n") for line in sandbox.stderr]
    return {
        "app": APP_NAME,
        "sandbox": sandbox.object_id,
        "returncode": sandbox.returncode,
        "timed_out": timed_out,
        "reports": runner.marked_reports(lines),
        "stderr_tail": errors[-40:],
        "local_wall_clock_seconds": round(time.monotonic() - started, 1),
    }


def _save(summary: Mapping[str, Any], stage: str, log_dir: Path) -> Path:
    path = log_dir / f"modal_b200_{stage}_{summary['run_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def _gpu_price(args: argparse.Namespace) -> float:
    """The confirmed B200 price. Raises ``SystemExit`` on a launch that does not name it."""
    if args.gpu_usd_per_hour is None and args.submit:
        raise SystemExit(
            f"--submit needs --gpu-usd-per-hour: Modal's B200 price today (modal.com/pricing); "
            f"{B200_USD_PER_SECOND * 3600:.2f} was listed when this was written"
        )
    return B200_USD_PER_SECOND * 3600 if args.gpu_usd_per_hour is None else args.gpu_usd_per_hour


def _gross_spend(args: argparse.Namespace) -> float:
    if args.gross_spend_usd is None and args.submit:
        raise SystemExit(f"--submit needs --gross-spend-usd: what `modal billing report` shows for {APP_NAME}")
    return 0.0 if args.gross_spend_usd is None else args.gross_spend_usd


def verify_master_inputs(affine_params: Optional[Path], train_report: Path) -> dict[str, Path]:
    """Volume path to local file of what the pack of a trained master reads beside the master.

    Raises ``SystemExit`` unless ``affine_params`` is the published file and ``train_report`` the record of a
    passed training that ended on ``TRAINED_DECODER_SHA256``.
    """
    published = f"{wave_c.CALIBRATION_REMOTE}/{wave_c.AFFINE_PARAMS_FILE}"
    if affine_params is None or not affine_params.is_file():
        raise SystemExit(
            f"--submit needs --affine-params, a local copy of the published affine parameters: "
            f"hf buckets cp hf://buckets/<user>/<bucket>/{published} <local file>"
        )
    actual = c1.file_sha256(affine_params)
    if actual != bench.CONV_W4_H3_AFFINE_PARAMS_SHA256:
        raise SystemExit(
            f"{affine_params} has SHA-256 {actual}, the published {published} has "
            f"{bench.CONV_W4_H3_AFFINE_PARAMS_SHA256}"
        )
    if not train_report.is_file():
        raise SystemExit(f"--train-report {train_report} is missing: the training job's {TRAIN_REPORT_NAME}")
    trained = json.loads(train_report.read_text(encoding="utf-8"))
    if not trained.get("passed") or trained.get("final_snap_sha256") != TRAINED_DECODER_SHA256:
        raise SystemExit(f"{train_report} is not the record of a passed training ending on {TRAINED_DECODER_SHA256}")
    return {
        f"{MASTER_INPUTS}/{wave_c.AFFINE_PARAMS_FILE}": affine_params,
        f"{MASTER_INPUTS}/{TRAIN_REPORT_NAME}": train_report,
    }


def submit_pack(args: argparse.Namespace, launch: Launcher = launch_sandbox) -> int:
    """Print the CPU pack's plan; with ``--submit`` check and upload what a trained master's pack reads, run it
    and save what it reported, with whether each packed file is the RTX PRO 6000 jobs'."""
    targets = require_targets(args.targets)
    gate = pack_budget(_gross_spend(args), targets, _gpu_price(args))
    overlaid = any(uses_trained_master(target) for target in targets)
    master = f"{MASTER_DIR}/{control.DECODER_MASTER}"
    summary: dict[str, Any] = {
        "stage": "pack",
        "run_id": args.run_id or base.default_run_id(),
        "targets": targets,
        "source": {
            target: f"{base.STOCK_SNAPSHOT} under {master}" if uses_trained_master(target) else SOURCE_DIR
            for target in targets
        },
        "packed_dirs": {target: packed_dir(target) for target in targets},
        "sandbox": {"cpu": runner.PACK_CPU, "memory_mb": gate["memory_mb"], "timeout_s": gate["timeout_s"]},
        "budget_gate": gate,
        "command": pack_shell_command(targets),
    }
    print(json.dumps(summary, indent=2))
    if not args.submit:
        print("# Dry run: nothing was checked, uploaded or started. Add --submit to pack.")
        return 0
    uploads: dict[str, Path] = {}
    required: dict[str, str] = {}
    if overlaid:
        uploads = verify_master_inputs(args.affine_params, args.train_report)
        required = {
            on_volume(master): "stage the trained decoder master there",
            on_volume(base.STOCK_SNAPSHOT): f"cache {base.MODEL_ID} at that revision in the Volume's hf directory",
        }
    summary["modal_profile"] = base.require_profile()
    summary |= launch(
        summary["command"], uploads=uploads, required=required, cpu=runner.PACK_CPU, memory=gate["memory_mb"],
        timeout=gate["timeout_s"],
    )  # fmt: skip
    summary["same_file_as_rtx"] = {
        target: same_file_as_rtx(
            target, (summary["reports"].get(f"{target}.verify_report.json") or {}).get("model_safetensors_sha256")
        )
        for target in targets
    }
    print(json.dumps({"same_file_as_rtx": summary["same_file_as_rtx"]}))
    print(f"saved {_save(summary, 'pack', args.log_dir)}")
    return 0 if summary["returncode"] == 0 else 1


def submit_smoke(args: argparse.Namespace, launch: Launcher = launch_sandbox) -> int:
    """Print the B200 smoke's plan; with ``--submit`` upload its inputs, run it and save its last report."""
    targets, parts = require_targets(args.targets), require_parts(args.parts)
    gate = smoke_budget(_gross_spend(args), _gpu_price(args), args.timeout_seconds)
    run_id = args.run_id or base.default_run_id()
    requests_path, requests_sha256 = (None, "<checked at --submit>")
    if args.submit:
        requests_path, requests_sha256 = frozen_requests(args.frozen_log_dir)
    plan = build_plan(run_id, targets, parts, gate, requests_sha256)
    summary: dict[str, Any] = {
        "stage": "smoke",
        "run_id": run_id,
        "sandbox": {"gpu": GPU, "cpu": SMOKE_CPU, "memory_mb": SMOKE_MEMORY_MB, "timeout_s": gate["timeout_s"]},
        "budget_gate": gate,
        "part_reserve_seconds": PART_RESERVE_SECONDS,
        "rtx_part_seconds": RTX_PART_SECONDS,
        "expected_at_rtx_speed": expected_parts(plan["budget_seconds"], targets, parts),
        "plan": plan,
        "command": smoke_shell_command(run_id),
        "fetch": f"python -m modal volume get {base.VOLUME_NAME} {remote_run_dir(run_id)} artifacts/{REMOTE_ROOT}/",
    }
    print(json.dumps(summary, indent=2))
    if not args.submit:
        print("# Dry run: nothing was uploaded or started. Add --submit to run the smoke.")
        return 0
    summary["modal_profile"] = base.require_profile()
    stage = args.log_dir / f"plan_{run_id}.json"
    stage.parent.mkdir(parents=True, exist_ok=True)
    stage.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
    inputs = f"{remote_run_dir(run_id)}/inputs"
    summary |= launch(
        summary["command"],
        uploads={f"{inputs}/{REQUESTS_NAME}": requests_path, f"{inputs}/plan.json": stage},
        required={
            on_volume(path): "run `pack` first"
            for path in (packed_dir(targets[0]), *([AFFINE_PARAMS] if uses_trained_master(targets[0]) else []))
        },
        gpu=GPU, cpu=(SMOKE_CPU, SMOKE_CPU), memory=(SMOKE_MEMORY_MB, SMOKE_MEMORY_MB),
        timeout=gate["timeout_s"], env={**base.VLLM_ENV, "VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
    )  # fmt: skip
    print(f"saved {_save(summary, 'smoke', args.log_dir)}")
    report = summary["reports"].get("report.json") or {}
    print(json.dumps({record["target"]: record.get("verdict") for record in report.get("targets", [])}, indent=2))
    return 0 if summary["returncode"] == 0 else 1


def rtx_parity_record(target: str, rtx_dir: Path) -> Optional[tuple[Path, bool]]:
    """The RTX PRO 6000 parity record to hold ``target`` against and whether it is the target's own."""
    own = rtx_dir / f"{target}.parity.json"
    if own.is_file():
        return own, True
    stand_in = rtx_dir / f"{RTX_PARITY_STAND_IN.get(target, target)}.parity.json"
    return (stand_in, False) if stand_in.is_file() else None


def compare_target(
    target: str, b200_dir: Path, rtx_parity_dir: Path, rtx_probe: Optional[Path]
) -> dict[str, Any]:
    """A target's B200 records against the RTX PRO 6000's: the 16-prompt parity record with ``parity_contrast``
    and the serve-probe's 8 parity prompts with ``compare_logprobs``, each where both sides exist."""
    result: dict[str, Any] = {"target": target}
    candidate, found = b200_dir / f"{target}.parity.json", rtx_parity_record(target, rtx_parity_dir)
    if candidate.is_file() and found is not None:
        reference, own = found
        ours, theirs = (json.loads(path.read_text(encoding="utf-8")) for path in (reference, candidate))
        result["parity_probe"] = {
            "reference": str(reference),
            "candidate": str(candidate),
            "like_with_like": own,
            "has_non_finite_logprob": bool(ours["has_non_finite_logprob"] or theirs["has_non_finite_logprob"]),
            **bench.parity_contrast(ours["parity"], theirs["parity"]),
        }
    probe = b200_dir / f"{target}.json"
    if probe.is_file() and rtx_probe is not None and rtx_probe.is_file():
        ours, theirs = (json.loads(path.read_text(encoding="utf-8")) for path in (rtx_probe, probe))
        result["serve_probe_parity"] = {
            "reference": str(rtx_probe),
            "candidate": str(probe),
            "like_with_like": True,
            "has_non_finite_logprob": bool(ours["has_non_finite_logprob"] or theirs["has_non_finite_logprob"]),
            **packed_probe.compare_logprobs(ours["parity"], theirs["parity"]),
        }
    return result


def compare(args: argparse.Namespace) -> int:
    """Workstation: contrast the downloaded B200 records with the RTX PRO 6000's and print the agreement."""
    probes = dict(RTX_PROBES)
    for pair in args.rtx_probe or ():
        name, _, path = pair.partition("=")
        probes[require_targets([name])[0]] = Path(path)
    results = [
        compare_target(target, args.b200_dir, args.rtx_parity_dir, probes.get(target)) for target in TARGETS
    ]
    out = args.out or args.b200_dir / "rtx_contrast.json"
    out.write_text(json.dumps({"b200_dir": str(args.b200_dir), "targets": results}, indent=2) + "\n", encoding="utf-8")
    compared = 0
    for result in results:
        if "parity_probe" in result:
            record = result["parity_probe"]
            kind = "the same target" if record["like_with_like"] else "another PLE precision (not like with like)"
            print(
                f"{result['target']} parity-probe against {kind}: top-1 agreement "
                f"{record['top1_agreement']:.4f} over {record['aligned_positions']} aligned positions, mean abs "
                f"log-prob difference {record['mean_abs_logprob_difference_on_reference_top1']:.4f}"
            )
            compared += 1
        if "serve_probe_parity" in result:
            record = result["serve_probe_parity"]
            print(
                f"{result['target']} serve-probe against the same target: top-1 agreement "
                f"{record['top1_agreement']:.4f} over {record['positions']} positions, mean abs log-prob "
                f"difference {record['logprob_abs_difference']['mean']:.4f}"
            )
            compared += 1
    print(f"saved {out}")
    if not compared:
        print(f"no B200 record in {args.b200_dir} has an RTX PRO 6000 record to compare with")
        return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def launching(name: str, text: str, targets: Sequence[str]) -> argparse.ArgumentParser:
        stage = commands.add_parser(name, help=text)
        stage.add_argument("--targets", nargs="+", default=list(targets), choices=TARGETS)
        stage.add_argument("--gross-spend-usd", type=float, default=None, help="this smoke's Modal spend so far")
        stage.add_argument("--gpu-usd-per-hour", type=float, default=None, help="Modal's B200 price, confirmed")
        stage.add_argument("--run-id", default="")
        stage.add_argument("--log-dir", type=Path, default=LOG_DIR)
        stage.add_argument("--submit", action="store_true")
        return stage

    # The cap does not hold every target's pack before the shortest smoke: the lead candidate's is the default.
    packing = launching("pack", "pack the targets onto the Volume on a CPU Sandbox", TARGETS[:1])
    packing.add_argument("--affine-params", type=Path, default=None, help="the published affine parameters, local")
    packing.add_argument("--train-report", type=Path, default=TRAIN_REPORT, help="the trained master's record")
    smoking = launching("smoke", "serve the packed targets on one B200 Sandbox", TARGETS)
    smoking.add_argument("--parts", nargs="+", default=list(PARTS), choices=PARTS)
    smoking.add_argument("--timeout-seconds", type=int, default=None, help="default: the longest the cap leaves")
    smoking.add_argument("--frozen-log-dir", type=Path, default=bench.LOG_DIR, help="where the frozen manifests are")

    comparing = commands.add_parser("compare", help="contrast downloaded B200 records with the RTX PRO 6000's")
    comparing.add_argument("--b200-dir", type=Path, required=True)
    comparing.add_argument("--rtx-parity-dir", type=Path, default=RTX_PARITY_DIR)
    comparing.add_argument("--rtx-probe", action="append", help="<target>=<serve-probe JSON of that target>")
    comparing.add_argument("--out", type=Path, default=None)

    running = commands.add_parser("run", help="inside the Sandbox: run plan.json")
    running.add_argument("--plan", type=Path, required=True)
    running.add_argument("--out-dir", type=Path, required=True)
    running.add_argument("--started-epoch", type=float, required=True, help="`date +%%s` when the command started")

    facts = commands.add_parser("gpu-facts", help="inside the Sandbox: the GPU and vLLM's Humming priority on it")
    facts.add_argument("--out", type=Path, required=True)

    overlaying = commands.add_parser("overlay", help="inside the pack Sandbox: stock under the trained master")
    overlaying.add_argument("--train-dir", type=Path, required=True)
    overlaying.add_argument("--work", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "pack":
        return submit_pack(args)
    if args.command == "smoke":
        return submit_smoke(args)
    if args.command == "compare":
        return compare(args)
    if args.command == "gpu-facts":
        return gpu_facts(args)
    if args.command == "overlay":
        return overlay(args)
    return run_smoke(args)


if __name__ == "__main__":
    sys.exit(main())
