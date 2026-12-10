"""G0 v5 multi-seed confirmation & matched H3-QAT-4 validation_160_v2 seed-1 runner and scorer.

    # Dry-run plans (no cloud spend unless --launch is passed):
    python scripts/edgethink/wave_g_confirm_eval.py plan-g0 --spent-dollars 0.0
    python scripts/edgethink/wave_g_confirm_eval.py plan-incumbent-val --spent-dollars 0.0

    # Local paired 3-seed Frozen 710 + 2-seed validation_160_v2 scoring & locked gate check:
    python scripts/edgethink/wave_g_confirm_eval.py score --out logs/wave_g_curated/g0_v5_confirm_summary.json

Batches G0 v5 Frozen 710 seeds 1 & 2 and validation_160_v2 seed 1 inside ONE unmodified
vllm serve session (eliminating redundant model downloads and startups) while preserving
exact request files, decoding settings, seed semantics, and fail-closed packed SHA-256 pins.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
import traceback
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
import wave_g_val_eval as val_eval  # noqa: E402

BUCKET = "johannn05/edgethink-runs"
FLAVOR = "rtx-pro-6000"
WORK = "/tmp/wave_g_confirm"
CONCURRENCY = 96
SHUTDOWN_BUFFER_SECONDS = 90

G0_REPO_ID = "johannn05/edgethink-g0-cur1-packed"
G0_PACKED_SHA256 = "85c3304d576f11b5abdd83bcb12e5a1e97e6bc7be703a50e9058eae15f8b94ff"
H3_REPO_ID = "johannn05/edgethink-h3-qat-4-fallback"
H3_PACKED_SHA256 = "83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3"
EXPECTED_PACKED_BYTES = val_eval.EXPECTED_PACKED_BYTES

G0_TIMEOUT_MINUTES = 26       # $1.1917 worst-case on rtx-pro-6000
H3_VAL_TIMEOUT_MINUTES = 10   # $0.4583 worst-case on rtx-pro-6000 (sum $1.6500 <= $1.75 cap)
WORKSTREAM_CAP_DOLLARS = 1.75

SEED1_VAL_BASE = 9_400_000
F710_REQ_SEED1 = REPO_ROOT / "artifacts" / "generation" / "retention_seed1" / "requests.jsonl"
F710_REQ_SEED2 = REPO_ROOT / "artifacts" / "generation" / "retention_seed2" / "requests.jsonl"
VAL_ITEMS = REPO_ROOT / "artifacts" / "wave_g2" / "validation_160_v2.jsonl"
VAL_REQ_SEED1 = REPO_ROOT / "artifacts" / "wave_g2" / "validation_160_v2_requests_seed1.jsonl"
SANITY_FILE = REPO_ROOT / "artifacts" / "generation" / "sanity.json"

G0_REMOTE = "wave_g_23/g0_cur1/confirm_eval"
H3_VAL_REMOTE = "wave_g_23/incumbent/validation_160_v2_seed1"

MMLU_STEM_SUBJECTS = frozenset({"biology", "chemistry", "computer science", "engineering", "health", "physics"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_val_seed1_pool(items: Sequence[Mapping[str, Any]], requests: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Validate 1:1 parity, exact 160-item size, per-stratum max_tokens, and seed-1 range (9,400,000 + idx)."""
    if len(items) != val_eval.EXPECTED_ITEM_COUNT or len(requests) != val_eval.EXPECTED_ITEM_COUNT:
        raise ValueError(f"expected 160 items/requests, got {len(items)}/{len(requests)}")
    by_id = {str(it["id"]): it for it in items}
    req_ids = [str(r["id"]) for r in requests]
    if len(by_id) != 160 or len(set(req_ids)) != 160 or set(req_ids) != set(by_id):
        raise ValueError("items and requests ID mismatch")
    counts: dict[str, int] = {}
    for idx, req in enumerate(requests):
        st = str(by_id[str(req["id"])]["stratum"])
        counts[st] = counts.get(st, 0) + 1
        if int(req["max_tokens"]) != val_eval.MAX_TOKENS[st]:
            raise ValueError(f"{req['id']}: max_tokens {req['max_tokens']} != {val_eval.MAX_TOKENS[st]}")
        expected_seed = SEED1_VAL_BASE + idx
        if int(req.get("seed", -1)) != expected_seed:
            raise ValueError(f"{req['id']}: seed {req.get('seed')} != {expected_seed}")
    return counts


def g0_confirm_bundle(
    *,
    f710_seed1_sha256: str,
    f710_seed2_sha256: str,
    val_items_sha256: str,
    val_seed1_sha256: str,
    sanity_sha256: str,
    timeout_minutes: int = G0_TIMEOUT_MINUTES,
    cap_dollars: float = WORKSTREAM_CAP_DOLLARS,
) -> bundles.Bundle:
    worst = timeout_minutes * float(vllm_jobs.DOLLARS_PER_HOUR[FLAVOR]) / 60.0
    if worst > cap_dollars + 1e-9:
        raise ValueError(f"g0 confirm {timeout_minutes}m worst-case ${worst:.2f} > cap ${cap_dollars:.2f}")
    mount = jobs.OUTPUT_MOUNT
    budget = timeout_minutes * 60 - SHUTDOWN_BUFFER_SECONDS
    shell = (
        f"python3 -u scripts/edgethink/wave_g_confirm_eval.py run-g0-job "
        f"--packed-repo-id {G0_REPO_ID} --expected-model-sha256 {G0_PACKED_SHA256} "
        f"--publish-dir {mount}/{G0_REMOTE} --budget-seconds {budget} "
        f"--f710-seed1-sha256 {f710_seed1_sha256} --f710-seed2-sha256 {f710_seed2_sha256} "
        f"--val-items-sha256 {val_items_sha256} --val-seed1-sha256 {val_seed1_sha256} "
        f"--sanity-sha256 {sanity_sha256}"
    )
    return bundles.Bundle(
        name="edgethink-g0-v5-confirm",
        flavor=FLAVOR,
        image=jobs.VLLM_IMAGE,
        timeout_minutes=timeout_minutes,
        remote=G0_REMOTE,
        cap_dollars=cap_dollars,
        staged_bytes=int(10e6),
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
        shell=shell,
    )


def incumbent_val_seed1_bundle(
    *,
    val_items_sha256: str,
    val_seed1_sha256: str,
    sanity_sha256: str,
    timeout_minutes: int = H3_VAL_TIMEOUT_MINUTES,
    cap_dollars: float = WORKSTREAM_CAP_DOLLARS,
) -> bundles.Bundle:
    worst = timeout_minutes * float(vllm_jobs.DOLLARS_PER_HOUR[FLAVOR]) / 60.0
    if worst > cap_dollars + 1e-9:
        raise ValueError(f"incumbent val160 seed1 {timeout_minutes}m worst-case ${worst:.2f} > cap ${cap_dollars:.2f}")
    mount = jobs.OUTPUT_MOUNT
    budget = timeout_minutes * 60 - SHUTDOWN_BUFFER_SECONDS
    shell = (
        f"python3 -u scripts/edgethink/wave_g_confirm_eval.py run-val-job "
        f"--packed-repo-id {H3_REPO_ID} --expected-model-sha256 {H3_PACKED_SHA256} "
        f"--publish-dir {mount}/{H3_VAL_REMOTE} --budget-seconds {budget} "
        f"--val-items-sha256 {val_items_sha256} --val-seed1-sha256 {val_seed1_sha256} "
        f"--sanity-sha256 {sanity_sha256}"
    )
    return bundles.Bundle(
        name="edgethink-h3-qat-4-val160-s1",
        flavor=FLAVOR,
        image=jobs.VLLM_IMAGE,
        timeout_minutes=timeout_minutes,
        remote=H3_VAL_REMOTE,
        cap_dollars=cap_dollars,
        staged_bytes=int(5e6),
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
        shell=shell,
    )


def _run_queue_on_live_server(
    requests: Sequence[Mapping[str, Any]],
    out_jsonl: Path,
    tag: str,
    modal_eval: Any,
) -> dict[str, Any]:
    t0, done, tokens = time.monotonic(), 0, 0
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool, open(out_jsonl, "w", encoding="utf-8", newline="\n") as fh:
        for rec in pool.map(modal_eval.answer, [dict(r) for r in requests]):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done += 1
            tokens += int(rec.get("num_tokens") or 0)
            if done % 100 == 0 or done == len(requests):
                dt = time.monotonic() - t0
                print(f"[{tag}] {done}/{len(requests)} answered, {tokens:,} tok, {tokens / max(dt, 1e-3):,.0f} tok/s", flush=True)
    dt = time.monotonic() - t0
    records = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    failed = [r for r in records if "error" in r]
    answered = [r for r in records if "error" not in r]
    mismatches = sum(r.get("prompt_tokens_match") is False for r in answered)
    empty = sum(not str(r.get("text") or "").strip() for r in answered)
    return {
        "tag": tag,
        "requests": len(requests),
        "generation_seconds": round(dt, 1),
        "completion_tokens": tokens,
        "tokens_per_second": round(tokens / max(dt, 1e-3), 1),
        "failed_requests": len(failed),
        "first_errors": [r["error"] for r in failed[:3]],
        "empty_completions": empty,
        "truncated": sum(bool(r.get("truncated")) for r in answered),
        "prompt_token_mismatches": mismatches,
        "completions_file": out_jsonl.name,
        "passed": not failed and mismatches == 0 and empty == 0 and len(answered) == len(requests),
    }


def _serve_and_execute(
    *,
    stage_name: str,
    packed_repo_id: str,
    expected_model_sha256: str,
    publish_dir: Path,
    budget_seconds: float,
    sanity_path: Path,
    queues: Sequence[tuple[str, list[dict[str, Any]], str]],
) -> int:
    import combined_deploy_21c3 as c3  # noqa: PLC0415
    import humming_int3_probe_21c1 as c1  # noqa: PLC0415
    import modal_train_eval as modal_eval  # noqa: PLC0415

    started = time.monotonic()
    work, out = Path(WORK), Path(WORK) / "out"
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "stage": stage_name,
        "packed_repo_id": packed_repo_id,
        "expected_model_sha256": expected_model_sha256,
        "budget_seconds": budget_seconds,
        "queues": {},
        "passed": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)

    server: Optional[subprocess.Popen] = None
    try:
        model_dir, report["pack"] = val_eval.load_verified_packed_repo(
            packed_repo_id, work, expected_model_sha256=expected_model_sha256
        )
        publish()

        sanity = json.loads(sanity_path.read_text(encoding="utf-8"))
        log_fh = open(out / "server.log", "w", encoding="utf-8")
        server = subprocess.Popen(modal_eval.vllm_serve_command(str(model_dir), None), stdout=log_fh, stderr=subprocess.STDOUT)
        while not modal_eval._healthy():
            if server.poll() is not None or time.monotonic() - started > min(600.0, budget_seconds * 0.5):
                raise RuntimeError("vllm serve did not become ready")
            time.sleep(5)
        report["server_ready_seconds"] = round(time.monotonic() - started, 1)
        report["server"] = c1.log_facts((out / "server.log").read_text(encoding="utf-8", errors="replace"))
        checked = [modal_eval.answer(dict(req)) for req in sanity]
        report["sanity"] = [{k: v for k, v in rec.items() if k != "token_ids"} for rec in checked]
        problems = modal_eval.sanity_problems(checked, list(sanity))
        if problems:
            raise RuntimeError(f"sanity failed: {'; '.join(problems)}")
        publish()

        all_ok = True
        for key, reqs, filename in queues:
            q_res = _run_queue_on_live_server(reqs, out / filename, key, modal_eval)
            report["queues"][key] = q_res
            all_ok = all_ok and bool(q_res["passed"])
            publish()
        report["passed"] = all_ok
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
        shutil.rmtree(work / val_eval.TARGET, ignore_errors=True)
        publish()
    return 0 if report["passed"] else 1


def run_g0_job(args: argparse.Namespace) -> int:
    import humming_int3_probe_21c1 as c1  # noqa: PLC0415

    io_dir = Path(bundles.IO_DIR)
    c1.verify_sha256(io_dir / "requests_seed1.jsonl", args.f710_seed1_sha256, "Frozen 710 seed1")
    c1.verify_sha256(io_dir / "requests_seed2.jsonl", args.f710_seed2_sha256, "Frozen 710 seed2")
    c1.verify_sha256(io_dir / "validation_160_v2.jsonl", args.val_items_sha256, "val160_v2 items")
    c1.verify_sha256(io_dir / "validation_160_v2_requests_seed1.jsonl", args.val_seed1_sha256, "val160_v2 seed1")
    c1.verify_sha256(io_dir / "sanity.json", args.sanity_sha256, "sanity")

    f710_s1 = [json.loads(l) for l in (io_dir / "requests_seed1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    f710_s2 = [json.loads(l) for l in (io_dir / "requests_seed2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_items = [json.loads(l) for l in (io_dir / "validation_160_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_s1 = [json.loads(l) for l in (io_dir / "validation_160_v2_requests_seed1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    verify_val_seed1_pool(val_items, val_s1)
    assert len(f710_s1) == 710 and len(f710_s2) == 710

    return _serve_and_execute(
        stage_name="g0_v5_confirm_batched",
        packed_repo_id=args.packed_repo_id,
        expected_model_sha256=args.expected_model_sha256,
        publish_dir=Path(args.publish_dir),
        budget_seconds=args.budget_seconds,
        sanity_path=io_dir / "sanity.json",
        queues=[
            ("g0_f710_seed1", f710_s1, "g0_frozen710_seed1.completions.jsonl"),
            ("g0_f710_seed2", f710_s2, "g0_frozen710_seed2.completions.jsonl"),
            ("g0_val160_seed1", val_s1, "g0_val160_v2_seed1.completions.jsonl"),
        ],
    )


def run_val_job(args: argparse.Namespace) -> int:
    import humming_int3_probe_21c1 as c1  # noqa: PLC0415

    io_dir = Path(bundles.IO_DIR)
    c1.verify_sha256(io_dir / "validation_160_v2.jsonl", args.val_items_sha256, "val160_v2 items")
    c1.verify_sha256(io_dir / "validation_160_v2_requests_seed1.jsonl", args.val_seed1_sha256, "val160_v2 seed1")
    c1.verify_sha256(io_dir / "sanity.json", args.sanity_sha256, "sanity")

    val_items = [json.loads(l) for l in (io_dir / "validation_160_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_s1 = [json.loads(l) for l in (io_dir / "validation_160_v2_requests_seed1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    verify_val_seed1_pool(val_items, val_s1)

    return _serve_and_execute(
        stage_name="h3_qat_4_val160_seed1",
        packed_repo_id=args.packed_repo_id,
        expected_model_sha256=args.expected_model_sha256,
        publish_dir=Path(args.publish_dir),
        budget_seconds=args.budget_seconds,
        sanity_path=io_dir / "sanity.json",
        queues=[("h3_val160_seed1", val_s1, "h3_val160_v2_seed1.completions.jsonl")],
    )


def _cluster_paired_stats(
    g0_by_seed: Sequence[Mapping[str, int]],
    h3_by_seed: Sequence[Mapping[str, int]],
    item_ids: Sequence[str],
    *,
    resamples: int = 10000,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Problem-clustered paired inference accounting for repeated seeds on the same problems."""
    n_seeds = len(g0_by_seed)
    assert n_seeds == len(h3_by_seed) and n_seeds >= 1
    n_items = len(item_ids)
    g0_means = [sum(g0_by_seed[s][i] for s in range(n_seeds)) / n_seeds for i in item_ids]
    h3_means = [sum(h3_by_seed[s][i] for s in range(n_seeds)) / n_seeds for i in item_ids]
    diffs = [g - h for g, h in zip(g0_means, h3_means)]
    obs_g0 = sum(g0_means) / n_items
    obs_h3 = sum(h3_means) / n_items
    obs_diff = obs_g0 - obs_h3

    rng = random.Random(seed)
    boots = []
    for _ in range(resamples):
        s = sum(diffs[rng.randrange(n_items)] for _ in range(n_items)) / n_items
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * resamples)]
    hi = boots[min(resamples - 1, int(0.975 * resamples))]

    # Exact paired sign-flip randomization test on cluster means {d_i}
    rng_p = random.Random(seed + 1)
    extreme = 0
    obs_abs = abs(obs_diff)
    for _ in range(resamples):
        val = sum((d if rng_p.random() < 0.5 else -d) for d in diffs) / n_items
        if abs(val) >= obs_abs - 1e-12:
            extreme += 1
    p_rand = (extreme + 1) / (resamples + 1)

    return {
        "n_problems": n_items,
        "n_seeds": n_seeds,
        "n_item_seeds": n_items * n_seeds,
        "g0_correct_total": sum(sum(g0_by_seed[s][i] for i in item_ids) for s in range(n_seeds)),
        "h3_correct_total": sum(sum(h3_by_seed[s][i] for i in item_ids) for s in range(n_seeds)),
        "net_correct_total": sum(sum(g0_by_seed[s][i] - h3_by_seed[s][i] for i in item_ids) for s in range(n_seeds)),
        "g0_acc_pct": round(100.0 * obs_g0, 2),
        "h3_acc_pct": round(100.0 * obs_h3, 2),
        "diff_pp": round(100.0 * obs_diff, 2),
        "ci95_pp": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "cluster_randomization_p": round(p_rand, 5),
        "per_seed_g0_pct": [round(100.0 * sum(g0_by_seed[s][i] for i in item_ids) / n_items, 2) for s in range(n_seeds)],
        "per_seed_h3_pct": [round(100.0 * sum(h3_by_seed[s][i] for i in item_ids) / n_items, 2) for s in range(n_seeds)],
        "per_seed_diff_pp": [
            round(100.0 * sum(g0_by_seed[s][i] - h3_by_seed[s][i] for i in item_ids) / n_items, 2)
            for s in range(n_seeds)
        ],
    }


def evaluate_locked_confirmation_gates(
    f710: Mapping[str, Any],
    val160: Mapping[str, Any],
    efficiency: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate the pre-registered locked confirmation gates from docs/G0_V5_CONFIRMATION_PROTOCOL.md."""
    dm_s = f710["dev_math_strict"]
    dm_r = f710["dev_math_relaxed"]
    mm = f710["mmlu_pro_non_math"]
    mm_stem = f710["mmlu_pro_stem"]
    ife = f710["ifeval"]
    bfcl = f710["bfcl_tool_use"]
    v_all = val160["overall"]
    v_math = val160["math"]
    v_stem = val160["stem"]

    gate_a = {
        "dev_math_strict_mean_ge_55_44": dm_s["g0_acc_pct"] >= 55.44,
        "dev_math_strict_each_seed_ge_53_33": all(x >= 53.33 for x in dm_s["per_seed_g0_pct"]),
        "dev_math_relaxed_mean_ge_55_67": dm_r["g0_acc_pct"] >= 55.67,
        "mmlu_pro_mean_ge_63_08": mm["g0_acc_pct"] >= 63.08,
        "mmlu_pro_stem_drop_le_1_50pp": mm_stem["diff_pp"] >= -1.50,
        "ifeval_mean_ge_81_13": ife["g0_acc_pct"] >= 81.13,
        "ifeval_each_seed_ge_78_00": all(x >= 78.00 for x in ife["per_seed_g0_pct"]),
        "bfcl_mean_ge_87_25": bfcl["g0_acc_pct"] >= 87.25,
    }
    gate_b = {
        "relaxed_tpc_le_6682": efficiency["g0_dm_relaxed_tpc"] <= 6682.0,
        "truncation_pct_le_10_00": efficiency["g0_dm_truncation_pct"] <= 10.00,
    }
    ci_positive = v_all["ci95_pp"][0] > 0.0
    fallback_clear = v_all["diff_pp"] >= 3.00 and dm_r["diff_pp"] >= 1.00
    gate_c = {
        "val160_pooled_gain_ge_2_50pp": v_all["diff_pp"] >= 2.50,
        "val160_positive_both_seeds": all(d > 0.0 for d in v_all["per_seed_diff_pp"]),
        "val160_math_drop_le_1_25pp": v_math["diff_pp"] >= -1.25,
        "val160_stem_drop_le_1_25pp": v_stem["diff_pp"] >= -1.25,
        "val160_statistically_non_inconclusive": ci_positive or fallback_clear,
    }
    passed = all(gate_a.values()) and all(gate_b.values()) and all(gate_c.values())
    return {
        "gate_a_retention": gate_a,
        "gate_b_efficiency": gate_b,
        "gate_c_capability": gate_c,
        "gate_a_passed": all(gate_a.values()),
        "gate_b_passed": all(gate_b.values()),
        "gate_c_passed": all(gate_c.values()),
        "passed_all_locked_gates": passed,
        "recommendation": "RECOMMEND_G0_V5_CANDIDATE_FOR_OWNER_PROMOTION" if passed else "RETAIN_H3_QAT_4_FLAGSHIP",
    }


def score_command(args: argparse.Namespace) -> int:
    import eac_offline_audit as eac  # noqa: PLC0415
    import run_retention_eval as rre  # noqa: PLC0415
    from evaluation.general_retention import score_dev_math  # noqa: PLC0415

    # Ensure G0 seeds 1 & 2 are scored via run_retention_eval if raw completions exist
    confirm_dir = REPO_ROOT / "artifacts" / G0_REMOTE
    for seed in (1, 2):
        scored_dir = REPO_ROOT / "artifacts" / "wave_g_23" / "g0_cur1" / f"seed{seed}_scored"
        raw_comp = confirm_dir / f"g0_frozen710_seed{seed}.completions.jsonl"
        if not (scored_dir / "reports.json").is_file():
            if not raw_comp.is_file():
                raise FileNotFoundError(f"missing {raw_comp}")
            rc = rre.main(["--completions-from", str(raw_comp), "--label", f"g0_cur1_seed{seed}", "--seed", str(seed), "--out", str(scored_dir)])
            if rc != 0:
                raise RuntimeError(f"run_retention_eval failed for g0 seed {seed} (rc={rc})")

    suites = rre.load_suites(rre.DEFAULT_SUITES_DIR)
    dm_items = suites["dev_math"]
    dm_ids = [str(it["id"]) for it in dm_items]
    dm_ordered = [{**it, "thinking": True} for it in dm_items]
    mm_items = suites["mmlu_pro_non_math"]
    mm_ids = [str(it["id"]) for it in mm_items]
    mm_stem_ids = [str(it["id"]) for it in mm_items if str(it.get("category", it.get("subject", ""))).lower() in MMLU_STEM_SUBJECTS]
    ife_ids = [str(it["id"]) for it in suites["ifeval"]]
    bfcl_ids = [str(it["id"]) for it in suites["bfcl_tool_use"]]

    def load_f710_arm(dirs: Sequence[Path]) -> tuple[dict[str, list[dict[str, int]]], dict[str, Any]]:
        out: dict[str, list[dict[str, int]]] = {
            "dev_math_strict": [], "dev_math_relaxed": [], "mmlu_pro_non_math": [], "ifeval": [], "bfcl_tool_use": []
        }
        tot_tok, tot_trunc, tot_strict, tot_relaxed, per_seed_eff = 0, 0, 0, 0, []
        for s_idx, sdir in enumerate(dirs):
            reps = json.loads((sdir / "reports.json").read_text(encoding="utf-8"))
            comps = [json.loads(l) for l in (sdir / "completions_dev_math.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            cmap = {str(c["id"]): c for c in comps}
            c_ord = [{"id": i, "text": str(cmap[i]["text"]), "num_tokens": int(cmap[i]["num_tokens"])} for i in dm_ids]
            dm_rep = score_dev_math(dm_ordered, c_ord, enforce_size=False)
            s_map, r_map = {}, {}
            s_tok, s_trunc, s_s, s_r = 0, 0, 0, 0
            for iid, item, row in zip(dm_ids, dm_ordered, dm_rep["items"], strict=True):
                rec = cmap[iid]
                s_tok += int(rec["num_tokens"])
                s_trunc += int(bool(rec["truncated"]))
                strict = bool(row["correct"])
                unboxed_ans = not row["valid_format"] and not bool(rec["truncated"])
                relaxed = strict or (unboxed_ans and eac.unboxed.relaxed_match(str(rec["text"]), str(item["answer"])) is not None)
                s_map[iid] = int(strict)
                r_map[iid] = int(relaxed)
                s_s += int(strict)
                s_r += int(relaxed)
            out["dev_math_strict"].append(s_map)
            out["dev_math_relaxed"].append(r_map)
            out["mmlu_pro_non_math"].append({str(r["id"]): int(bool(r["correct"])) for r in reps["mmlu_pro_non_math"]["items"]})
            out["ifeval"].append({str(r["id"]): int(bool(r.get("strict_follow", r.get("correct")))) for r in reps["ifeval"]["items"]})
            out["bfcl_tool_use"].append({str(r["id"]): int(bool(r["correct"])) for r in reps["bfcl_tool_use"]["items"]})
            tot_tok += s_tok
            tot_trunc += s_trunc
            tot_strict += s_s
            tot_relaxed += s_r
            per_seed_eff.append({
                "seed": s_idx,
                "mean_tokens": round(s_tok / len(dm_ids), 1),
                "strict_tpc": round(s_tok / max(1, s_s), 1),
                "relaxed_tpc": round(s_tok / max(1, s_r), 1),
                "truncation_count": s_trunc,
                "truncation_pct": round(100.0 * s_trunc / len(dm_ids), 2),
            })
        eff = {
            "dm_mean_tokens": round(tot_tok / (len(dm_ids) * len(dirs)), 1),
            "dm_strict_tpc": round(tot_tok / max(1, tot_strict), 1),
            "dm_relaxed_tpc": round(tot_tok / max(1, tot_relaxed), 1),
            "dm_truncation_total": tot_trunc,
            "dm_truncation_pct": round(100.0 * tot_trunc / (len(dm_ids) * len(dirs)), 2),
            "per_seed": per_seed_eff,
        }
        return out, eff

    g0_dirs = [REPO_ROOT / "artifacts" / "wave_g_23" / "g0_cur1" / f"seed{s}_scored" for s in (0, 1, 2)]
    h3_dirs = [REPO_ROOT / "artifacts" / "deploy_22f" / f"h3_qat_ple_int4_seed{s}" for s in (0, 1, 2)]
    g0_f710, g0_eff = load_f710_arm(g0_dirs)
    h3_f710, h3_eff = load_f710_arm(h3_dirs)

    f710_stats = {
        "dev_math_strict": _cluster_paired_stats(g0_f710["dev_math_strict"], h3_f710["dev_math_strict"], dm_ids),
        "dev_math_relaxed": _cluster_paired_stats(g0_f710["dev_math_relaxed"], h3_f710["dev_math_relaxed"], dm_ids),
        "mmlu_pro_non_math": _cluster_paired_stats(g0_f710["mmlu_pro_non_math"], h3_f710["mmlu_pro_non_math"], mm_ids),
        "mmlu_pro_stem": _cluster_paired_stats(g0_f710["mmlu_pro_non_math"], h3_f710["mmlu_pro_non_math"], mm_stem_ids),
        "ifeval": _cluster_paired_stats(g0_f710["ifeval"], h3_f710["ifeval"], ife_ids),
        "bfcl_tool_use": _cluster_paired_stats(g0_f710["bfcl_tool_use"], h3_f710["bfcl_tool_use"], bfcl_ids),
    }

    # Matched 2-seed validation_160_v2
    val_items = [json.loads(l) for l in VAL_ITEMS.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_ids = [str(it["id"]) for it in val_items]
    val_math_ids = [str(it["id"]) for it in val_items if it["stratum"] == "math"]
    val_stem_ids = [str(it["id"]) for it in val_items if it["stratum"] == "stem"]

    val_files = {
        "g0_s0": REPO_ROOT / "artifacts" / "wave_g_23" / "g0_cur1" / "validation_160_v2" / "validation_160_v2.completions.jsonl",
        "g0_s1": confirm_dir / "g0_val160_v2_seed1.completions.jsonl",
        "h3_s0": REPO_ROOT / "artifacts" / "wave_g_23" / "incumbent" / "validation_160_v2" / "validation_160_v2.completions.jsonl",
        "h3_s1": REPO_ROOT / "artifacts" / H3_VAL_REMOTE / "h3_val160_v2_seed1.completions.jsonl",
    }
    scored_val = {}
    val_tokens = {}
    for k, p in val_files.items():
        comps = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        sc = val_eval.score_completions(val_items, comps)
        scored_val[k] = {iid: int(bool(sc["per_item"][iid]["correct"])) for iid in val_ids}
        val_tokens[k] = {
            "mean_tokens": round(sum(int(c.get("num_tokens") or 0) for c in comps) / len(val_ids), 1),
            "truncated": sc["truncated"],
            "failed_requests": sc["failed_requests"],
        }
    g0_v = [scored_val["g0_s0"], scored_val["g0_s1"]]
    h3_v = [scored_val["h3_s0"], scored_val["h3_s1"]]
    val160_stats = {
        "overall": _cluster_paired_stats(g0_v, h3_v, val_ids),
        "math": _cluster_paired_stats(g0_v, h3_v, val_math_ids),
        "stem": _cluster_paired_stats(g0_v, h3_v, val_stem_ids),
        "telemetry": val_tokens,
    }
    efficiency = {
        "g0_dm_mean_tokens": g0_eff["dm_mean_tokens"],
        "h3_dm_mean_tokens": h3_eff["dm_mean_tokens"],
        "g0_dm_strict_tpc": g0_eff["dm_strict_tpc"],
        "h3_dm_strict_tpc": h3_eff["dm_strict_tpc"],
        "g0_dm_relaxed_tpc": g0_eff["dm_relaxed_tpc"],
        "h3_dm_relaxed_tpc": h3_eff["dm_relaxed_tpc"],
        "g0_dm_truncation_pct": g0_eff["dm_truncation_pct"],
        "h3_dm_truncation_pct": h3_eff["dm_truncation_pct"],
        "g0_per_seed": g0_eff["per_seed"],
        "h3_per_seed": h3_eff["per_seed"],
    }
    gates = evaluate_locked_confirmation_gates(f710_stats, val160_stats, efficiency)
    payload = {
        "schema_version": "g0_v5_confirm_summary_v1",
        "models": {
            "g0_v5": {"repo": G0_REPO_ID, "packed_sha256": G0_PACKED_SHA256},
            "h3_qat_4": {"repo": H3_REPO_ID, "packed_sha256": H3_PACKED_SHA256},
        },
        "frozen_710_3seed": f710_stats,
        "validation_160_v2_2seed": val160_stats,
        "efficiency": efficiency,
        "locked_gates": gates,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


def plan_g0_command(args: argparse.Namespace) -> int:
    val_items = [json.loads(l) for l in VAL_ITEMS.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_s1 = [json.loads(l) for l in VAL_REQ_SEED1.read_text(encoding="utf-8").splitlines() if l.strip()]
    verify_val_seed1_pool(val_items, val_s1)
    bundle = g0_confirm_bundle(
        f710_seed1_sha256=sha256_file(F710_REQ_SEED1),
        f710_seed2_sha256=sha256_file(F710_REQ_SEED2),
        val_items_sha256=sha256_file(VAL_ITEMS),
        val_seed1_sha256=sha256_file(VAL_REQ_SEED1),
        sanity_sha256=sha256_file(SANITY_FILE),
        timeout_minutes=args.timeout_minutes,
    )
    uploads = {
        "requests_seed1.jsonl": F710_REQ_SEED1,
        "requests_seed2.jsonl": F710_REQ_SEED2,
        "validation_160_v2.jsonl": VAL_ITEMS,
        "validation_160_v2_requests_seed1.jsonl": VAL_REQ_SEED1,
        "sanity.json": SANITY_FILE,
    }
    results = (
        "report.json",
        "g0_frozen710_seed1.completions.jsonl",
        "g0_frozen710_seed2.completions.jsonl",
        "g0_val160_v2_seed1.completions.jsonl",
    )
    try:
        rec = bundles.launch(
            bundle, args.bucket, uploads, submit=args.launch, wait=args.wait,
            spent_dollars=args.spent_dollars, results=results, out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )
    except (ValueError, RuntimeError, OSError) as err:
        print(f"stopped: {err}")
        return 2
    print(json.dumps(rec, indent=2, default=str))
    return 0


def plan_incumbent_val_command(args: argparse.Namespace) -> int:
    val_items = [json.loads(l) for l in VAL_ITEMS.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_s1 = [json.loads(l) for l in VAL_REQ_SEED1.read_text(encoding="utf-8").splitlines() if l.strip()]
    verify_val_seed1_pool(val_items, val_s1)
    bundle = incumbent_val_seed1_bundle(
        val_items_sha256=sha256_file(VAL_ITEMS),
        val_seed1_sha256=sha256_file(VAL_REQ_SEED1),
        sanity_sha256=sha256_file(SANITY_FILE),
        timeout_minutes=args.timeout_minutes,
    )
    uploads = {
        "validation_160_v2.jsonl": VAL_ITEMS,
        "validation_160_v2_requests_seed1.jsonl": VAL_REQ_SEED1,
        "sanity.json": SANITY_FILE,
    }
    results = ("report.json", "h3_val160_v2_seed1.completions.jsonl")
    try:
        rec = bundles.launch(
            bundle, args.bucket, uploads, submit=args.launch, wait=args.wait,
            spent_dollars=args.spent_dollars, results=results, out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )
    except (ValueError, RuntimeError, OSError) as err:
        print(f"stopped: {err}")
        return 2
    print(json.dumps(rec, indent=2, default=str))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    for name, default_to in (("plan-g0", G0_TIMEOUT_MINUTES), ("plan-incumbent-val", H3_VAL_TIMEOUT_MINUTES)):
        p = sub.add_parser(name)
        p.add_argument("--bucket", default=BUCKET)
        p.add_argument("--timeout-minutes", type=int, default=default_to)
        p.add_argument("--spent-dollars", type=float, default=0.0)
        p.add_argument("--launch", action="store_true")
        p.add_argument("--wait", action="store_true")

    rg = sub.add_parser("run-g0-job")
    for flag in (
        "--packed-repo-id", "--expected-model-sha256", "--publish-dir",
        "--f710-seed1-sha256", "--f710-seed2-sha256", "--val-items-sha256", "--val-seed1-sha256", "--sanity-sha256",
    ):
        rg.add_argument(flag, required=True)
    rg.add_argument("--budget-seconds", type=float, required=True)

    rv = sub.add_parser("run-val-job")
    for flag in ("--packed-repo-id", "--expected-model-sha256", "--publish-dir", "--val-items-sha256", "--val-seed1-sha256", "--sanity-sha256"):
        rv.add_argument(flag, required=True)
    rv.add_argument("--budget-seconds", type=float, required=True)

    sc = sub.add_parser("score")
    sc.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    if args.command == "plan-g0":
        return plan_g0_command(args)
    if args.command == "plan-incumbent-val":
        return plan_incumbent_val_command(args)
    if args.command == "run-g0-job":
        return run_g0_job(args)
    if args.command == "run-val-job":
        return run_val_job(args)
    return score_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
