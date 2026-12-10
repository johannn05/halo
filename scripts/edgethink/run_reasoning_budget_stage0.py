"""EdgeThink Wave 2 Item B: Forced Reasoning-Budget Stage 0 Diagnostic (50 dev_math items, 6 matched conditions).

Tests H3-QAT-4 on HF ``rtx-pro-6000`` (``13m`` timeout = ``$0.5958`` worst <= ``$0.64`` hard cap) across
six matched ``/v1/chat/completions`` conditions with ``--reasoning-parser gemma4`` (Model Runner V2):
  1. ``b1024_concise_cutoff_a``  — concise-answer prompt, max_tokens=1024, no thinking_token_budget (matched control)
  2. ``b1024_concise_closure_b`` — IDENTICAL concise-answer prompt, max_tokens=1024, thinking_token_budget=768 (R=256)
  3. ``b2048_cutoff_a``          — standard prompt, max_tokens=2048, no thinking_token_budget (matched control)
  4. ``b2048_closure_b``         — standard prompt, max_tokens=2048, thinking_token_budget=1536 (R=512)
  5. ``b4096_cutoff_a``          — standard prompt, max_tokens=4096, no thinking_token_budget (matched control)
  6. ``b4096_closure_b``         — standard prompt, max_tokens=4096, thinking_token_budget=3584 (R=512)

Stage 1 Gate (evaluated strictly against the matched hard-cutoff control on all 50 items):
  - At least ``+3`` net strict correct answers out of 50 (``>= +6.0 pp``), AND
  - Post-closure truncation rate ``<= 35%`` (``<= 17/50``).

No automatic Stage 1 launch. Zero gold answers uploaded.

    python scripts/edgethink/run_reasoning_budget_stage0.py plan --bucket johannn05/edgethink-runs
    python scripts/edgethink/run_reasoning_budget_stage0.py submit --bucket johannn05/edgethink-runs --spent-dollars 0.0 --launch
    python scripts/edgethink/run_reasoning_budget_stage0.py score --results-dir artifacts/reasoning_budget_w2/stage0_run1 --out logs/reasoning_budget/w2_rb_stage0_summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics as _stats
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

import combined_deploy_21c3 as c3  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import humming_int3_probe_21c1 as c1  # noqa: E402
import reasoning_budget_eval as rb  # noqa: E402
import run_reasoning_budget_smoke as rbs  # noqa: E402

WORK = "/tmp/w2_rb_stage0"
REMOTE_ROOT = "reasoning_budget_w2"
FLAVOR = "rtx-pro-6000"
TIMEOUT_MINUTES = 13
CAP_DOLLARS = 0.64  # 13m * $2.75/h = $0.5958 worst <= $0.64 HF cap
SHUTDOWN_BUFFER_SECONDS = 60
CONCURRENCY = 32
N_PROMPTS = 50
ENFORCEMENT_SLACK_TOKENS = 12
HF_RTX_PRO_6000_USD_PER_HOUR = 2.75

CONCISE_SYSTEM_PROMPT = (
    "After completing your reasoning inside the thinking channel, write ONLY a brief final response "
    "(at most two short sentences) giving your final answer in \\boxed{}. Do not restate the full derivation."
)

STAGE0_CONDITIONS: tuple[dict[str, Any], ...] = (
    {"id": "b1024_concise_cutoff_a", "pair": "b1024_concise", "role": "cutoff_a", "total_budget": 1024, "reserve": 256, "concise": True},
    {"id": "b1024_concise_closure_b", "pair": "b1024_concise", "role": "closure_b", "total_budget": 1024, "reserve": 256, "concise": True},
    {"id": "b2048_cutoff_a", "pair": "b2048_r512", "role": "cutoff_a", "total_budget": 2048, "reserve": 512, "concise": False},
    {"id": "b2048_closure_b", "pair": "b2048_r512", "role": "closure_b", "total_budget": 2048, "reserve": 512, "concise": False},
    {"id": "b4096_cutoff_a", "pair": "b4096_r512", "role": "cutoff_a", "total_budget": 4096, "reserve": 512, "concise": False},
    {"id": "b4096_closure_b", "pair": "b4096_r512", "role": "closure_b", "total_budget": 4096, "reserve": 512, "concise": False},
)

STAGE0_PAIRS: tuple[dict[str, Any], ...] = (
    {"id": "b1024_concise", "cutoff": "b1024_concise_cutoff_a", "closure": "b1024_concise_closure_b", "total_budget": 1024, "reserve": 256, "concise": True},
    {"id": "b2048_r512", "cutoff": "b2048_cutoff_a", "closure": "b2048_closure_b", "total_budget": 2048, "reserve": 512, "concise": False},
    {"id": "b4096_r512", "cutoff": "b4096_cutoff_a", "closure": "b4096_closure_b", "total_budget": 4096, "reserve": 512, "concise": False},
)

DEFAULT_STAGE0_PROMPTS = REPO_ROOT / "artifacts" / "reasoning_budget_w2" / "stage0_50_dev_math_prompts.jsonl"


def build_stage0_messages(user_content: str, *, concise: bool) -> list[dict[str, str]]:
    if concise:
        return [
            {"role": "system", "content": CONCISE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
    return [{"role": "user", "content": user_content}]


def _run_one_prompt(row: Mapping[str, Any], spec: Mapping[str, Any], tokenizer: Any) -> dict[str, Any]:
    msgs = build_stage0_messages(str(row["user_content"]), concise=bool(spec["concise"]))
    payload = rb.build_matched_request_payload(
        condition=str(spec["role"]),
        model_name=rbs.SERVED_NAME,
        total_budget_tokens=int(spec["total_budget"]),
        seed=int(row["seed"]),
        answer_reserve_tokens=int(spec["reserve"]),
        endpoint="chat_completions",
        messages=msgs,
        **rbs.SAMPLING,
    )
    t0 = time.monotonic()
    status, resp = rbs._post_json("/v1/chat/completions", payload, timeout=360.0)
    dt = time.monotonic() - t0
    if status != 200 or "choices" not in resp:
        return {
            "id": str(row["id"]),
            "condition": str(spec["id"]),
            "http_status": status,
            "error": resp,
            "wall_seconds": round(dt, 3),
        }
    return rbs.parse_chat_choice(
        resp["choices"][0],
        resp.get("usage") or {},
        tokenizer,
        prompt_row=row,
        condition=str(spec["id"]),
        http_status=status,
        wall_seconds=dt,
    )


def run_job(args: argparse.Namespace) -> int:
    """Inside HF RTX PRO 6000 job: run all 6 matched Stage 0 conditions on 50 dev_math prompts."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    started = time.monotonic()
    work, out, io_dir = Path(WORK), Path(WORK) / "out", Path(bundles.IO_DIR)
    publish_dir = Path(args.publish_dir)
    out.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "stage": "wave2_reasoning_budget_stage0_50",
        "model_repo": rbs.H3_QAT_4_REPO,
        "expected_safetensors_sha256": rbs.H3_QAT_4_SHA256,
        "reasoning_parser": rb.GEMMA4_REASONING_PARSER,
        "vllm_use_v2_model_runner_env": os.environ.get("VLLM_USE_V2_MODEL_RUNNER"),
        "concurrency": CONCURRENCY,
        "sampling": rbs.SAMPLING,
        "concise_system_prompt": CONCISE_SYSTEM_PROMPT,
        "condition_specs": list(STAGE0_CONDITIONS),
        "conditions": {},
        "all_conditions_complete": False,
        "passed": False,
    }

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)

    proc = None
    model_dir = work / "h3_qat_4"
    try:
        prompts_file = io_dir / "stage0_50_dev_math_prompts.jsonl"
        c1.verify_sha256(prompts_file, args.prompts_sha256, "stage0_50_dev_math_prompts.jsonl")
        prompts = [json.loads(ln) for ln in prompts_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rbs.ensure_no_gold_fields(prompts)
        if len(prompts) != N_PROMPTS:
            raise RuntimeError(f"expected {N_PROMPTS} prompts, found {len(prompts)}")
        report["prompts_count"] = len(prompts)
        report["prompts_sha256"] = args.prompts_sha256

        t_dl = time.monotonic()
        snapshot_download(rbs.H3_QAT_4_REPO, local_dir=str(model_dir))
        report["download_seconds"] = round(time.monotonic() - t_dl, 2)
        got_sha = c1.file_sha256(model_dir / "model.safetensors")
        if got_sha != rbs.H3_QAT_4_SHA256:
            raise RuntimeError(f"H3-QAT-4 model.safetensors sha {got_sha} != {rbs.H3_QAT_4_SHA256}")

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        t_srv = time.monotonic()
        proc = rbs._start_reasoning_vllm_server(model_dir, out / "vllm_server.log")
        report["server_startup_seconds"] = round(time.monotonic() - t_srv, 2)
        publish()

        for spec in STAGE0_CONDITIONS:
            cid = str(spec["id"])
            if time.monotonic() - started > float(args.budget_seconds) - 45.0:
                raise RuntimeError(f"time budget margin reached before condition {cid}; refusing incomplete run")
            t_c = time.monotonic()
            with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
                futs = [pool.submit(_run_one_prompt, r, spec, tokenizer) for r in prompts]
                recs = [f.result() for f in futs]
            wall_s = round(time.monotonic() - t_c, 2)

            out_file = out / f"{cid}.jsonl"
            with open(out_file, "w", encoding="utf-8", newline="\n") as fh:
                for rec in recs:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

            ok_recs = [r for r in recs if r.get("http_status") == 200 and "error" not in r]
            th_list = [int(r["thought_tokens"]) for r in ok_recs]
            ans_list = [int(r["answer_tokens"]) for r in ok_recs]
            comp_list = [int(r["completion_tokens"]) for r in ok_recs]
            prompt_list = [int(r["prompt_tokens"]) for r in ok_recs]
            th_budget = int(spec["total_budget"]) - int(spec["reserve"])
            report["conditions"][cid] = {
                "pair": spec["pair"],
                "role": spec["role"],
                "total_budget": spec["total_budget"],
                "thinking_budget": th_budget if spec["role"] == "closure_b" else None,
                "reserve": spec["reserve"],
                "concise": spec["concise"],
                "wall_seconds": wall_s,
                "n_ok": len(ok_recs),
                "n_errors": len(recs) - len(ok_recs),
                "total_prompt_tokens": sum(prompt_list),
                "total_completion_tokens": sum(comp_list),
                "max_thought_tokens": max(th_list) if th_list else None,
                "median_thought_tokens": round(_stats.median(th_list), 1) if th_list else None,
                "mean_thought_tokens": round(sum(th_list) / len(th_list), 1) if th_list else None,
                "thought_exceeded_budget_plus_slack": (
                    sum(1 for x in th_list if x > th_budget + ENFORCEMENT_SLACK_TOKENS)
                    if spec["role"] == "closure_b"
                    else None
                ),
                "max_answer_tokens": max(ans_list) if ans_list else None,
                "mean_answer_tokens": round(sum(ans_list) / len(ans_list), 1) if ans_list else None,
                "max_completion_tokens": max(comp_list) if comp_list else None,
                "channel_closed_count": sum(1 for r in ok_recs if r["channel_closed"]),
                "truncated_count": sum(1 for r in ok_recs if r["truncated"]),
                "boxed_valid_count": sum(1 for r in ok_recs if r.get("boxed_in_answer") is not None),
                "leaked_channel_tags_count": sum(1 for r in ok_recs if r.get("leaked_channel_tags_in_content")),
                "file": out_file.name,
            }
            print(json.dumps({"condition": cid, **report["conditions"][cid]}), flush=True)
            publish()

        report["all_conditions_complete"] = all(
            report["conditions"].get(str(s["id"]), {}).get("n_ok") == N_PROMPTS for s in STAGE0_CONDITIONS
        )
        report["passed"] = report["all_conditions_complete"]
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        report["traceback"] = traceback.format_exc()[-2000:]
    finally:
        rbs._stop_vllm_server(proc)
        shutil.rmtree(model_dir, ignore_errors=True)
        publish()
    print(json.dumps({"passed": report["passed"], "error": report.get("error")}, indent=2), flush=True)
    return 0 if report["passed"] else 1


def _paired_bootstrap_ci(a_vals: Sequence[int], b_vals: Sequence[int], *, seed: int = 20261209, n_boot: int = 5000) -> list[float]:
    n = len(a_vals)
    diffs = [int(b) - int(a) for a, b in zip(a_vals, b_vals)]
    rng = random.Random(seed)
    samples = sorted(100.0 * sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(samples[int(0.025 * n_boot)], 2), round(samples[min(n_boot - 1, int(0.975 * n_boot))], 2)]


def score_stage0(
    results_dir: Path,
    dev_math_path: Path = rbs.DEFAULT_DEV_MATH_SUITE,
    baseline_completions_path: Path = rbs.DEFAULT_BASELINE_COMPLETIONS,
    out_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Strictly local grading of all 6 Stage 0 conditions + Stage 1 gate evaluation."""
    from evaluation.parsing import answers_match, extract_boxed_answer, parse_gemma4_thinking  # noqa: PLC0415

    report = json.loads((results_dir / "report.json").read_text(encoding="utf-8"))
    if not report.get("all_conditions_complete"):
        raise RuntimeError("Stage 0 run is incomplete; refusing to evaluate Stage 1 gate on partial conditions")

    golds = {
        str(r["id"]): str(r["answer"])
        for r in (json.loads(ln) for ln in dev_math_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }

    scored: dict[str, Any] = {}
    per_item_by_cond: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in STAGE0_CONDITIONS:
        cid = str(spec["id"])
        meta = report["conditions"][cid]
        rows = [json.loads(ln) for ln in (results_dir / f"{cid}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        n = len(rows)
        per_item: dict[str, dict[str, Any]] = {}
        strict_correct = 0
        boxed_valid = 0
        closed = 0
        truncated = 0
        leaked = 0
        within_total = 0
        within_th = 0
        th_budget = int(spec["total_budget"]) - int(spec["reserve"])

        for r in rows:
            pid = str(r["id"])
            gold = golds[pid]
            content = str(r.get("content_text") or "")
            ext = extract_boxed_answer(content) if content.strip() else None
            ok = bool(ext is not None and answers_match(ext, gold))
            if ext is not None:
                boxed_valid += 1
            if ok:
                strict_correct += 1
            if r.get("channel_closed"):
                closed += 1
            if r.get("truncated") or r.get("finish_reason") == "length":
                truncated += 1
            if r.get("leaked_channel_tags_in_content"):
                leaked += 1
            if int(r.get("completion_tokens") or 0) <= int(spec["total_budget"]):
                within_total += 1
            if int(r.get("thought_tokens") or 0) <= th_budget + ENFORCEMENT_SLACK_TOKENS:
                within_th += 1
            per_item[pid] = {
                "id": pid,
                "gold": gold,
                "extracted": ext,
                "correct": ok,
                "prompt_tokens": int(r.get("prompt_tokens") or 0),
                "thought_tokens": int(r.get("thought_tokens") or 0),
                "answer_tokens": int(r.get("answer_tokens") or 0),
                "completion_tokens": int(r.get("completion_tokens") or 0),
                "finish_reason": r.get("finish_reason"),
                "channel_closed": bool(r.get("channel_closed")),
            }

        th_vals = [x["thought_tokens"] for x in per_item.values()]
        ans_vals = [x["answer_tokens"] for x in per_item.values()]
        comp_vals = [x["completion_tokens"] for x in per_item.values()]
        wall_s = float(meta["wall_seconds"])
        gpu_usd = wall_s * HF_RTX_PRO_6000_USD_PER_HOUR / 3600.0
        scored[cid] = {
            "pair": spec["pair"],
            "role": spec["role"],
            "total_budget": spec["total_budget"],
            "thinking_budget": th_budget if spec["role"] == "closure_b" else None,
            "reserve": spec["reserve"],
            "concise": spec["concise"],
            "n": n,
            "strict_correct": strict_correct,
            "strict_accuracy": round(strict_correct / max(1, n), 4),
            "boxed_valid_count": boxed_valid,
            "boxed_valid_rate": round(boxed_valid / max(1, n), 4),
            "channel_closed_count": closed,
            "channel_closed_rate": round(closed / max(1, n), 4),
            "truncation_count": truncated,
            "truncation_rate": round(truncated / max(1, n), 4),
            "leaked_channel_tags_count": leaked,
            "within_total_limit_count": within_total,
            "within_thinking_budget_plus_slack_count": within_th,
            "thought_tokens_min_med_mean_max": [min(th_vals), round(_stats.median(th_vals), 1), round(sum(th_vals) / n, 1), max(th_vals)],
            "answer_tokens_min_med_mean_max": [min(ans_vals), round(_stats.median(ans_vals), 1), round(sum(ans_vals) / n, 1), max(ans_vals)],
            "completion_tokens_min_med_mean_max": [min(comp_vals), round(_stats.median(comp_vals), 1), round(sum(comp_vals) / n, 1), max(comp_vals)],
            "total_prompt_tokens": sum(x["prompt_tokens"] for x in per_item.values()),
            "total_completion_tokens": sum(comp_vals),
            "tokens_per_strict_correct": round(sum(comp_vals) / strict_correct, 1) if strict_correct else None,
            "wall_gpu_seconds": round(wall_s, 2),
            "gpu_seconds_per_correct": round(wall_s / strict_correct, 2) if strict_correct else None,
            "gpu_cost_usd": round(gpu_usd, 5),
            "cost_per_correct_usd": round(gpu_usd / strict_correct, 5) if strict_correct else None,
        }
        per_item_by_cond[cid] = per_item

    # Matched pairwise comparisons & Stage 1 gate evaluation
    ids = sorted(per_item_by_cond[STAGE0_CONDITIONS[0]["id"]].keys())
    pairs_summary: dict[str, Any] = {}
    any_pair_passed_gate = False
    for pair in STAGE0_PAIRS:
        pid_key = str(pair["id"])
        a_id, b_id = str(pair["cutoff"]), str(pair["closure"])
        a_map, b_map = per_item_by_cond[a_id], per_item_by_cond[b_id]
        a_vals = [1 if a_map[i]["correct"] else 0 for i in ids]
        b_vals = [1 if b_map[i]["correct"] else 0 for i in ids]
        rescues = [i for i in ids if (not a_map[i]["correct"]) and b_map[i]["correct"]]
        regressions = [i for i in ids if a_map[i]["correct"] and (not b_map[i]["correct"])]
        delta = len(rescues) - len(regressions)
        trunc_rate_b = scored[b_id]["truncation_rate"]
        gate_passed = (delta >= 3) and (trunc_rate_b <= 0.35)
        if gate_passed:
            any_pair_passed_gate = True
        pairs_summary[pid_key] = {
            "total_budget": pair["total_budget"],
            "reserve": pair["reserve"],
            "concise": pair["concise"],
            "cutoff_correct": sum(a_vals),
            "closure_correct": sum(b_vals),
            "delta_correct": delta,
            "delta_pp": round(100.0 * delta / len(ids), 2),
            "delta_pp_bootstrap_95ci": _paired_bootstrap_ci(a_vals, b_vals),
            "rescues": rescues,
            "regressions": regressions,
            "closure_truncation_rate": trunc_rate_b,
            "closure_boxed_valid_rate": scored[b_id]["boxed_valid_rate"],
            "gate_net_ge_plus3": delta >= 3,
            "gate_trunc_le_35pct": trunc_rate_b <= 0.35,
            "stage1_gate_passed": gate_passed,
        }

    # Strictly separated Retrospective A@1024/2048/4096 on the exact same 50 prompts
    base_by_id = {
        str(r["id"]): r
        for r in (json.loads(ln) for ln in baseline_completions_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    retro: dict[str, Any] = {"full_8192_correct": 0, "A1024": 0, "A2048": 0, "A4096": 0, "n": len(ids)}
    for i in ids:
        b = base_by_id[i]
        parsed = parse_gemma4_thinking(str(b["text"]))
        ans = parsed.answer_text or ""
        ext = extract_boxed_answer(ans) if ans else None
        ok = bool(ext is not None and answers_match(ext, golds[i]))
        if ok:
            retro["full_8192_correct"] += 1
            for cap in (1024, 2048, 4096):
                if int(b["num_tokens"]) <= cap:
                    retro[f"A{cap}"] += 1

    summary = {
        "stage": report.get("stage"),
        "elapsed_seconds": report.get("elapsed_seconds"),
        "all_conditions_complete": report.get("all_conditions_complete"),
        "stage1_gate_overall_passed": any_pair_passed_gate,
        "retrospective_unconstrained_8192_strictly_separated": retro,
        "conditions": scored,
        "matched_pairs": pairs_summary,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def job_bundle(run_tag: str, prompts_sha256: str) -> bundles.Bundle:
    if not run_tag.isidentifier():
        raise ValueError(f"--run-tag {run_tag!r} must be a plain identifier")
    mount = jobs.OUTPUT_MOUNT
    remote = f"{REMOTE_ROOT}/{run_tag}"
    budget = TIMEOUT_MINUTES * 60 - SHUTDOWN_BUFFER_SECONDS
    shell = (
        f"python3 -u scripts/edgethink/run_reasoning_budget_stage0.py run-job "
        f"--publish-dir {mount}/{remote} "
        f"--budget-seconds {budget} "
        f"--prompts-sha256 {prompts_sha256}"
    )
    return bundles.Bundle(
        name=f"edgethink-w2-rb-{run_tag}".replace("_", "-"),
        flavor=FLAVOR,
        image=jobs.VLLM_IMAGE,
        timeout_minutes=TIMEOUT_MINUTES,
        remote=remote,
        cap_dollars=CAP_DOLLARS,
        staged_bytes=int(15e6),
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
        secrets=("HF_TOKEN",),
        shell=shell,
    )


def submit_command(args: argparse.Namespace) -> int:
    prompts_path = rbs.prepare_smoke16_prompts(Path(args.requests), Path(args.prompts_out), limit=N_PROMPTS)
    prompts = [json.loads(ln) for ln in prompts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rbs.ensure_no_gold_fields(prompts)
    bundle = job_bundle(args.run_tag, rbs.sha256_file(prompts_path))
    results = ("report.json", *(f"{s['id']}.jsonl" for s in STAGE0_CONDITIONS))
    try:
        record = bundles.launch(
            bundle,
            args.bucket,
            {"stage0_50_dev_math_prompts.jsonl": prompts_path},
            submit=(args.command == "submit" and args.launch),
            wait=args.wait,
            spent_dollars=args.spent_dollars,
            results=results,
            out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"stopped: {exc}")
        return 2
    print(json.dumps(record, indent=2, default=str))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "submit"):
        p = sub.add_parser(name)
        p.add_argument("--bucket", default="johannn05/edgethink-runs")
        p.add_argument("--run-tag", default="stage0_run1")
        p.add_argument("--requests", default=str(rbs.DEFAULT_RETENTION_REQUESTS))
        p.add_argument("--prompts-out", default=str(DEFAULT_STAGE0_PROMPTS))
        p.add_argument("--spent-dollars", type=float, default=0.0)
        p.add_argument("--launch", action="store_true")
        p.add_argument("--wait", action="store_true")

    r = sub.add_parser("run-job")
    r.add_argument("--publish-dir", required=True)
    r.add_argument("--budget-seconds", type=float, required=True)
    r.add_argument("--prompts-sha256", required=True)

    s = sub.add_parser("score")
    s.add_argument("--results-dir", required=True)
    s.add_argument("--dev-math", default=str(rbs.DEFAULT_DEV_MATH_SUITE))
    s.add_argument("--baseline-completions", default=str(rbs.DEFAULT_BASELINE_COMPLETIONS))
    s.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    if args.command in ("plan", "submit"):
        return submit_command(args)
    if args.command == "run-job":
        return run_job(args)
    summary = score_stage0(
        Path(args.results_dir),
        Path(args.dev_math),
        Path(args.baseline_completions),
        Path(args.out) if args.out else None,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
