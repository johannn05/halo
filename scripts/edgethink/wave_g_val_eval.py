"""Wave G validation_160_v2 evaluation planner, runner, and local transfer-gate scorer.

    python scripts/edgethink/wave_g_val_eval.py plan --arm incumbent --spent-dollars 0.0
    python scripts/edgethink/wave_g_val_eval.py plan --recipe configs/edgethink/wave_g_g1_curated.yaml --spent-dollars 0.0
    python scripts/edgethink/wave_g_val_eval.py score --items artifacts/wave_g2/validation_160_v2.jsonl \
        --incumbent <incumbent.completions.jsonl> --candidate <g1.completions.jsonl> [--g0 <g0.completions.jsonl>]

Dry-run by default; submits an HF RTX PRO 6000 job only with ``--launch`` and within the hard
``$0.75`` standalone cap (14-minute timeout = ``$0.64`` worst case, ``~640 s`` / ``$0.49`` expected).
Scoring runs locally via ``wave_g_verify.verify_answer_v2`` and checks the registered transfer gate:
G1 - incumbent >= +3 of 160, neither stratum (math 80, quantitative STEM 80) down by >2, and
G1 - G0 >= 0 when G0 completions are provided.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import hf_jobs_vllm as vllm_jobs  # noqa: E402
import wave_g_train as gtrain  # noqa: E402

BUCKET = "johannn05/edgethink-runs"
FLAVOR = "rtx-pro-6000"
WORK = "/tmp/wave_g_val"
ITEMS_INPUT = "validation_160_v2.jsonl"
REQUESTS_INPUT = "validation_160_v2_requests.jsonl"
DEFAULT_ITEMS = REPO_ROOT / "artifacts" / "wave_g2" / ITEMS_INPUT
DEFAULT_REQUESTS = REPO_ROOT / "artifacts" / "wave_g2" / REQUESTS_INPUT

TIMEOUT_MINUTES = 14
SHUTDOWN_BUFFER_SECONDS = 90
CAP_DOLLARS = 0.75
EXPECTED_SECONDS = 640.0
CONCURRENCY = 96
EXPECTED_ITEM_COUNT = 160
MAX_TOKENS = {"stem": 4096, "math": 6144}
SEED_BASE = 9_300_000

TRANSFER_MIN_OVERALL_GAIN = 3
TRANSFER_MAX_STRATUM_DROP = 2
TARGET = "h3_qat_ple_int4"
PACK_TIMEOUT_SECONDS = 360
EXPECTED_PACKED_BYTES = 5_914_469_108
INCUMBENT_DECODER_SHA256 = "441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe"
INCUMBENT_MODEL_SHA256 = "83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_validation_pool(
    items: Sequence[Mapping[str, Any]], requests: Sequence[Mapping[str, Any]]
) -> dict[str, int]:
    """Validate 1:1 parity, exact 160-item size, per-stratum token caps, and seed range."""
    if len(items) != EXPECTED_ITEM_COUNT or len(requests) != EXPECTED_ITEM_COUNT:
        raise ValueError(
            f"validation_160_v2 requires {EXPECTED_ITEM_COUNT} items and requests, "
            f"got {len(items)} items and {len(requests)} requests"
        )
    by_id = {str(item["id"]): item for item in items}
    req_ids = [str(req["id"]) for req in requests]
    if len(by_id) != EXPECTED_ITEM_COUNT or len(set(req_ids)) != EXPECTED_ITEM_COUNT or set(req_ids) != set(by_id):
        raise ValueError("items and requests must hold the exact same 160 unique IDs")
    for idx, req in enumerate(requests):
        item = by_id[str(req["id"])]
        stratum = str(item["stratum"])
        if stratum not in MAX_TOKENS:
            raise ValueError(f"{req['id']}: unknown stratum {stratum!r}")
        if int(req["max_tokens"]) != MAX_TOKENS[stratum]:
            raise ValueError(f"{req['id']}: max_tokens {req['max_tokens']} != {MAX_TOKENS[stratum]} for {stratum}")
        expected_seed = SEED_BASE + idx
        if int(req.get("seed", -1)) != expected_seed:
            raise ValueError(f"{req['id']}: seed {req.get('seed')} != registered {expected_seed}")
    return dict(Counter(str(item["stratum"]) for item in items))


def worst_case_dollars(timeout_minutes: int = TIMEOUT_MINUTES) -> float:
    return round(timeout_minutes * float(vllm_jobs.DOLLARS_PER_HOUR[FLAVOR]) / 60.0, 4)


def expected_dollars(seconds: float = EXPECTED_SECONDS) -> float:
    return round(seconds * float(vllm_jobs.DOLLARS_PER_HOUR[FLAVOR]) / 3600.0, 4)


def resolve_target(
    *, arm: Optional[str] = None, recipe: Optional[Path] = None
) -> tuple[str, str, str]:
    """Return ``(tag, train_remote_dir, publish_remote_dir)`` for incumbent or a Wave G arm."""
    import h3_affine_23 as wave_c  # noqa: PLC0415

    if recipe is not None:
        loaded = gtrain.load_arm(recipe)
        tag = loaded.run.tag
        return tag, f"{loaded.run.output_remote}/train", f"{loaded.run.output_remote}/validation_160_v2"
    if arm == "incumbent":
        return "h3_qat_4_incumbent", f"{wave_c.QAT_REMOTE_ROOT}/train", "wave_g_23/incumbent/validation_160_v2"
    raise ValueError("specify either --arm incumbent or --recipe <wave_g_arm.yaml>")


def job_bundle(
    *,
    tag: str,
    train_remote: str,
    publish_remote: str,
    requests_sha256: str,
    items_sha256: str,
    expected_decoder_sha256: Optional[str] = None,
    expected_model_sha256: Optional[str] = None,
    packed_repo_id: Optional[str] = None,
    timeout_minutes: int = TIMEOUT_MINUTES,
    cap_dollars: float = CAP_DOLLARS,
) -> bundles.Bundle:
    import h3_affine_23 as wave_c  # noqa: PLC0415

    if not tag.isidentifier():
        raise ValueError(f"target tag must be a plain identifier, got {tag!r}")
    if packed_repo_id is not None and not expected_model_sha256:
        raise ValueError("--packed-repo-id requires --expected-model-sha256 for fail-closed integrity verification")
    worst = worst_case_dollars(timeout_minutes)
    if worst > cap_dollars + 1e-9:
        raise ValueError(f"{timeout_minutes}m worst case ${worst:.2f} exceeds cap ${cap_dollars:.2f}")
    mount = jobs.OUTPUT_MOUNT
    budget = timeout_minutes * 60 - SHUTDOWN_BUFFER_SECONDS
    shell = (
        f"python3 -u scripts/edgethink/wave_g_val_eval.py run-job "
        f"--train-dir {mount}/{train_remote} "
        f"--calibration-dir {mount}/{wave_c.CALIBRATION_REMOTE} "
        f"--publish-dir {mount}/{publish_remote} "
        f"--budget-seconds {budget} "
        f"--requests-sha256 {requests_sha256} --items-sha256 {items_sha256}"
        + (f" --packed-repo-id {packed_repo_id}" if packed_repo_id else "")
        + (f" --expected-decoder-sha256 {expected_decoder_sha256}" if expected_decoder_sha256 else "")
        + (f" --expected-model-sha256 {expected_model_sha256}" if expected_model_sha256 else "")
    )
    return bundles.Bundle(
        name=f"edgethink-val160v2-{tag}".replace("_", "-"),
        flavor=FLAVOR,
        image=jobs.VLLM_IMAGE,
        timeout_minutes=timeout_minutes,
        remote=publish_remote,
        cap_dollars=cap_dollars,
        staged_bytes=int(5e6),
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
        shell=shell,
    )


def score_completions(
    items: Sequence[Mapping[str, Any]],
    completions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score one completion per validation_160_v2 item locally using ``wave_g_verify.verify_answer_v2``."""
    import wave_g_verify as verify  # noqa: PLC0415

    by_id = {str(row["id"]): row for row in completions}
    missing = [str(item["id"]) for item in items if str(item["id"]) not in by_id]
    if missing:
        raise ValueError(f"missing {len(missing)} completion(s), first: {missing[:3]}")

    overall_correct = 0
    failed_requests = 0
    truncated = 0
    by_stratum: dict[str, dict[str, int]] = {}
    by_domain: dict[str, dict[str, int]] = {}
    per_item: dict[str, dict[str, Any]] = {}

    for item in items:
        qid = str(item["id"])
        rec = by_id[qid]
        stratum = str(item["stratum"])
        domain = str(item.get("domain") or stratum)
        by_stratum.setdefault(stratum, {"n": 0, "correct": 0})
        by_domain.setdefault(domain, {"n": 0, "correct": 0})
        by_stratum[stratum]["n"] += 1
        by_domain[domain]["n"] += 1

        if "error" in rec or not isinstance(rec.get("text"), str):
            failed_requests += 1
            per_item[qid] = {"correct": False, "reason": "request_failed", "extracted": None}
            continue
        if rec.get("truncated"):
            truncated += 1
        verdict = verify.verify_answer_v2(item, rec["text"])
        ok = bool(verdict.get("correct"))
        if ok:
            overall_correct += 1
            by_stratum[stratum]["correct"] += 1
            by_domain[domain]["correct"] += 1
        per_item[qid] = {
            "correct": ok,
            "reason": verdict.get("reason"),
            "extracted": verdict.get("extracted"),
        }

    return {
        "n": len(items),
        "correct": overall_correct,
        "accuracy": round(overall_correct / max(1, len(items)), 5),
        "failed_requests": failed_requests,
        "truncated": truncated,
        "by_stratum": by_stratum,
        "by_domain": by_domain,
        "per_item": per_item,
    }


def evaluate_transfer_gate(
    incumbent: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    g0: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate the registered ``validation_160_v2`` behavioral transfer gate."""
    overall_diff = int(candidate["correct"]) - int(incumbent["correct"])
    stratum_diffs = {
        stratum: int(candidate["by_stratum"][stratum]["correct"]) - int(incumbent["by_stratum"][stratum]["correct"])
        for stratum in sorted(incumbent["by_stratum"])
    }
    checks = {
        "overall_gain_at_least_3": overall_diff >= TRANSFER_MIN_OVERALL_GAIN,
        "no_stratum_drop_over_2": all(diff >= -TRANSFER_MAX_STRATUM_DROP for diff in stratum_diffs.values()),
        "zero_failed_requests": int(candidate["failed_requests"]) == 0 and int(incumbent["failed_requests"]) == 0,
    }
    g0_diff = None
    if g0 is not None:
        g0_diff = int(candidate["correct"]) - int(g0["correct"])
        checks["candidate_at_least_g0"] = g0_diff >= 0
    return {
        "passed": all(checks.values()),
        "overall_diff_vs_incumbent": overall_diff,
        "stratum_diffs_vs_incumbent": stratum_diffs,
        "overall_diff_vs_g0": g0_diff,
        "checks": checks,
    }


def pack_from_train_dir(
    train_dir: Path,
    calibration: Path,
    work: Path,
    out: Path,
    *,
    expected_decoder_sha256: Optional[str] = None,
    expected_model_sha256: Optional[str] = None,
) -> tuple[Path, dict[str, Any]]:
    """Overlay the staged master in ``train_dir`` over stock, pack ``h3_qat_ple_int4``, and run ``verify-packed``
    against the training record's ``final_snap_sha256`` (plus optional pinned hashes for the incumbent)."""
    import combined_deploy_21c3 as c3  # noqa: PLC0415
    import conventional_w4_23 as control  # noqa: PLC0415
    import h3_affine_23 as wave_c  # noqa: PLC0415

    source, trained = control.overlay_source(train_dir, work)
    trained_snap = str(trained["final_snap_sha256"])
    if expected_decoder_sha256 is not None and trained_snap != expected_decoder_sha256:
        raise RuntimeError(f"staged master final_snap_sha256 is {trained_snap}, expected {expected_decoder_sha256}")
    affine = work / wave_c.AFFINE_PARAMS_FILE
    shutil.copy2(calibration / wave_c.AFFINE_PARAMS_FILE, affine)
    model_dir = work / TARGET
    bench = str(SCRIPTS / "deploy_bench_22f.py")
    steps = {
        "pack": [bench, "pack", "--config", TARGET, "--source", str(source), "--affine-params", str(affine),
                 "--out-dir", str(model_dir), "--out", str(out / "pack.json")],
        "verify": [bench, "verify-packed", "--config", TARGET, "--model", str(model_dir), "--affine-params",
                   str(affine), "--expected-decoder-sha256", trained_snap, "--out", str(out / "verify.json")],
    }  # fmt: skip
    record: dict[str, Any] = {"trained_snap_sha256": trained_snap}
    for name, command in steps.items():
        record[name] = c3._child([sys.executable, "-u", *command], out / f"{name}.log", PACK_TIMEOUT_SECONDS)
        if record[name]["returncode"] != 0:
            raise RuntimeError(f"{name} exited {record[name]['returncode']}")
        if name == "pack":
            shutil.rmtree(source, ignore_errors=True)
    verified = json.loads((out / "verify.json").read_text(encoding="utf-8"))
    record["verified"] = {
        key: verified.get(key)
        for key in ("passed", "model_safetensors_sha256", "model_safetensors_bytes", "served_decoder_linear_sha256")
    }
    if not verified.get("passed") or verified.get("served_decoder_linear_sha256") != trained_snap:
        raise RuntimeError(f"verify-packed failed or mismatched trained digest: {record['verified']}")
    if int(verified.get("model_safetensors_bytes") or 0) != EXPECTED_PACKED_BYTES:
        raise RuntimeError(f"packed bytes {verified.get('model_safetensors_bytes')} != {EXPECTED_PACKED_BYTES}")
    if expected_model_sha256 is not None and verified.get("model_safetensors_sha256") != expected_model_sha256:
        raise RuntimeError(
            f"packed model SHA-256 {verified.get('model_safetensors_sha256')} != {expected_model_sha256}"
        )
    return model_dir, record


def load_verified_packed_repo(
    packed_repo_id: str,
    work: Path,
    *,
    expected_model_sha256: str,
) -> tuple[Path, dict[str, Any]]:
    """Download a pre-verified private packed HF checkpoint and verify exact bytes + SHA-256 fail-closed."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    if not expected_model_sha256:
        raise ValueError("load_verified_packed_repo requires expected_model_sha256")
    model_dir = work / TARGET
    snapshot_download(packed_repo_id, local_dir=str(model_dir))
    weights = model_dir / "model.safetensors"
    if not weights.is_file():
        raise RuntimeError(f"packed repo {packed_repo_id!r} missing model.safetensors")
    size_bytes = weights.stat().st_size
    if size_bytes != EXPECTED_PACKED_BYTES:
        raise RuntimeError(f"packed repo bytes {size_bytes} != {EXPECTED_PACKED_BYTES}")
    h = hashlib.sha256()
    with weights.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    actual_sha = h.hexdigest()
    if actual_sha != expected_model_sha256:
        raise RuntimeError(f"packed repo SHA-256 {actual_sha} != {expected_model_sha256}")
    return model_dir, {
        "source": "packed_repo",
        "packed_repo_id": packed_repo_id,
        "verified": {
            "passed": True,
            "model_safetensors_sha256": actual_sha,
            "model_safetensors_bytes": size_bytes,
        },
    }


def run_job(args: argparse.Namespace) -> int:
    """Inside the HF RTX PRO 6000 job: pack, verify digest, serve once, generate 160 samples."""
    import combined_deploy_21c3 as c3  # noqa: PLC0415
    import humming_int3_probe_21c1 as c1  # noqa: PLC0415
    import modal_train_eval as modal_eval  # noqa: PLC0415

    started = time.monotonic()
    work, io_dir = Path(WORK), Path(bundles.IO_DIR)
    out, publish_dir = work / "out", Path(args.publish_dir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "stage": "wave_g_validation_160_v2",
        "budget_seconds": args.budget_seconds,
        "passed": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)

    server: Optional[subprocess.Popen] = None
    try:
        c1.verify_sha256(io_dir / REQUESTS_INPUT, args.requests_sha256, "validation_160_v2 requests")
        c1.verify_sha256(io_dir / ITEMS_INPUT, args.items_sha256, "validation_160_v2 items")
        items = [json.loads(line) for line in (io_dir / ITEMS_INPUT).read_text(encoding="utf-8").splitlines() if line.strip()]
        requests = [json.loads(line) for line in (io_dir / REQUESTS_INPUT).read_text(encoding="utf-8").splitlines() if line.strip()]
        report["strata"] = require_validation_pool(items, requests)
        if args.packed_repo_id:
            model_dir, report["pack"] = load_verified_packed_repo(
                args.packed_repo_id,
                work,
                expected_model_sha256=str(args.expected_model_sha256 or ""),
            )
        else:
            model_dir, report["pack"] = pack_from_train_dir(
                Path(args.train_dir),
                Path(args.calibration_dir),
                work,
                out,
                expected_decoder_sha256=args.expected_decoder_sha256,
                expected_model_sha256=args.expected_model_sha256,
            )
        publish()

        log = open(out / "server.log", "w", encoding="utf-8")
        server = subprocess.Popen(modal_eval.vllm_serve_command(str(model_dir)), stdout=log, stderr=subprocess.STDOUT)
        while not modal_eval._healthy():
            if server.poll() is not None or time.monotonic() - started > args.budget_seconds / 2:
                raise RuntimeError("vllm serve did not become ready")
            time.sleep(5)
        report["server_ready_seconds"] = round(time.monotonic() - started, 1)
        report["server"] = c1.log_facts((out / "server.log").read_text(encoding="utf-8", errors="replace"))
        publish()

        gen_start = time.monotonic()
        tokens = 0
        comp_path = out / "validation_160_v2.completions.jsonl"
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool, open(
            comp_path, "w", encoding="utf-8", newline="\n"
        ) as handle:
            for rec in pool.map(modal_eval.answer, [dict(r) for r in requests]):
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                tokens += int(rec.get("num_tokens") or 0)
        gen_secs = time.monotonic() - gen_start
        records = [json.loads(line) for line in comp_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        report["generation"] = {
            "requests": len(requests),
            "completion_tokens": tokens,
            "seconds": round(gen_secs, 1),
            "tokens_per_second": round(tokens / max(gen_secs, 1e-3), 1),
            "failed": sum("error" in r for r in records),
        }
        report["passed"] = report["generation"]["failed"] == 0
    except Exception as error:  # noqa: BLE001
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
        report["traceback"] = traceback.format_exc()[-2000:]
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
            if (out / "server.log").exists():
                report["server"] = {
                    **report.get("server", {}),
                    **c1.log_facts((out / "server.log").read_text(encoding="utf-8", errors="replace")),
                }
        for scratch in ("source", "stock", TARGET):
            shutil.rmtree(work / scratch, ignore_errors=True)
        publish()
    return 0 if report["passed"] else 1


def plan_command(args: argparse.Namespace) -> int:
    try:
        items_path, req_path = Path(args.items), Path(args.requests)
        items = [json.loads(line) for line in items_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        requests = [json.loads(line) for line in req_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        strata = require_validation_pool(items, requests)
        tag, train_remote, publish_remote = resolve_target(
            arm=args.arm, recipe=Path(args.recipe) if args.recipe else None
        )
        incumbent_pin = args.arm == "incumbent" and args.recipe is None
        bundle = job_bundle(
            tag=tag,
            train_remote=train_remote,
            publish_remote=publish_remote,
            requests_sha256=sha256_file(req_path),
            items_sha256=sha256_file(items_path),
            expected_decoder_sha256=INCUMBENT_DECODER_SHA256 if incumbent_pin else None,
            expected_model_sha256=args.expected_model_sha256 or (INCUMBENT_MODEL_SHA256 if incumbent_pin else None),
            packed_repo_id=args.packed_repo_id,
        )
        record = bundles.launch(
            bundle,
            args.bucket,
            {REQUESTS_INPUT: req_path, ITEMS_INPUT: items_path},
            submit=args.launch,
            wait=args.wait,
            spent_dollars=args.spent_dollars,
            results=("report.json", "validation_160_v2.completions.jsonl"),
            out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )
    except (ValueError, RuntimeError, OSError) as error:
        print(f"stopped: {error}")
        return 2
    print(
        json.dumps(
            {
                **record,
                "target_tag": tag,
                "strata": strata,
                "expected_dollars": expected_dollars(),
                "worst_case_dollars": worst_case_dollars(),
            },
            indent=2,
            default=str,
        )
    )
    return 0


def score_command(args: argparse.Namespace) -> int:
    items = [json.loads(line) for line in Path(args.items).read_text(encoding="utf-8").splitlines() if line.strip()]
    inc = [json.loads(line) for line in Path(args.incumbent).read_text(encoding="utf-8").splitlines() if line.strip()]
    cand = [json.loads(line) for line in Path(args.candidate).read_text(encoding="utf-8").splitlines() if line.strip()]
    inc_score = score_completions(items, inc)
    cand_score = score_completions(items, cand)
    g0_score = None
    if args.g0:
        g0_rows = [json.loads(line) for line in Path(args.g0).read_text(encoding="utf-8").splitlines() if line.strip()]
        g0_score = score_completions(items, g0_rows)
    gate = evaluate_transfer_gate(inc_score, cand_score, g0=g0_score)
    payload = {
        "incumbent": {k: v for k, v in inc_score.items() if k != "per_item"},
        "candidate": {k: v for k, v in cand_score.items() if k != "per_item"},
        "g0": None if g0_score is None else {k: v for k, v in g0_score.items() if k != "per_item"},
        "transfer_gate": gate,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if gate["passed"] else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="dry run; submits only with --launch")
    p_plan.add_argument("--arm", choices=("incumbent",), default=None)
    p_plan.add_argument("--recipe", default=None, help="Wave G arm YAML, e.g. configs/edgethink/wave_g_g1_curated.yaml")
    p_plan.add_argument("--items", default=str(DEFAULT_ITEMS))
    p_plan.add_argument("--requests", default=str(DEFAULT_REQUESTS))
    p_plan.add_argument("--bucket", default=BUCKET)
    p_plan.add_argument("--packed-repo-id", default=None, help="Load pre-verified packed private HF repo directly (requires --expected-model-sha256)")
    p_plan.add_argument("--expected-model-sha256", default=None, help="Pin expected packed model.safetensors SHA-256")
    p_plan.add_argument("--spent-dollars", type=float, default=0.0)
    p_plan.add_argument("--launch", action="store_true")
    p_plan.add_argument("--wait", action="store_true")

    p_score = sub.add_parser("score", help="score incumbent vs candidate locally via verify_answer_v2")
    p_score.add_argument("--items", default=str(DEFAULT_ITEMS))
    p_score.add_argument("--incumbent", required=True)
    p_score.add_argument("--candidate", required=True)
    p_score.add_argument("--g0", default=None)
    p_score.add_argument("--out", default=None)

    p_run = sub.add_parser("run-job", help="inside the HF RTX PRO 6000 job")
    for flag in ("--train-dir", "--calibration-dir", "--publish-dir", "--requests-sha256", "--items-sha256"):
        p_run.add_argument(flag, required=True)
    p_run.add_argument("--packed-repo-id", default=None)
    p_run.add_argument("--expected-decoder-sha256", default=None)
    p_run.add_argument("--expected-model-sha256", default=None)
    p_run.add_argument("--budget-seconds", type=float, required=True)

    args = parser.parse_args(argv)
    if args.command == "plan":
        return plan_command(args)
    if args.command == "score":
        return score_command(args)
    return run_job(args)


if __name__ == "__main__":
    raise SystemExit(main())
