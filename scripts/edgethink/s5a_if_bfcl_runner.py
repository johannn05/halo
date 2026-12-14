"""S5a Official Unseen IFEval + BFCL v3 Runner & Offline Scorer (Standalone, Fast Core, Uniform K=3).

Standalone module (zero edits to frozen Final-300 files) with exact unique-token and batch-wall
compute accounting (zero summed-request-duration inflation, zero retry token double-counting).
Default CLI mode is `--dry-run` ($0.00 spent; zero GPU jobs launched).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import constrained_memory_eval as cme  # noqa: E402
import edgethink_live_runner as runner  # noqa: E402
import reproduce_eval as repro  # noqa: E402
import sealed_eval_runner as sealed  # noqa: E402
from evaluation.general_retention import (  # noqa: E402
    check_ifeval_instruction,
    parse_gemma4_tool_calls,
    score_bfcl,
    score_ifeval,
    split_thinking_response,
)

S5A_MODELS = ("h3_qat_4", "google_w4_qat", "stock_bf16")
S5A_SEEDS = (0, 1009, 2018)
REPAIR_SEED = 777
DEFAULT_MAX_TOKENS_IFEVAL_THINK = 3072
DEFAULT_MAX_TOKENS_NO_THINK = 1536
REPAIR_MAX_TOKENS = 2048


def check_blind_structural_validity(item: Mapping[str, Any], text: str) -> tuple[bool, list[str]]:
    """Prompt-visible structural validation for Fast Core (ZERO hidden gold access)."""
    dom = str(item["domain"])
    thinking = bool(item.get("thinking", False))
    mode = split_thinking_response(text, thinking=thinking)
    violations: list[str] = []
    if not mode.mode_compliant or not mode.response:
        violations.append("thinking_mode_non_compliant_or_empty")
        return False, violations

    if dom == "ifeval":
        for spec in (item.get("public_if_constraints") or []):
            if not check_ifeval_instruction(mode.response, spec):
                violations.append(f"failed_if:{spec.get('kind')}")
        return (len(violations) == 0), violations

    # BFCL prompt-visible syntax & declared-tool schema check ONLY (never inspects expected_calls!)
    parsed = parse_gemma4_tool_calls(mode.response)
    if parsed.malformed:
        violations.append("malformed_tool_call_syntax")
    if parsed.used_json_fallback and not parsed.native_format:
        violations.append("non_native_tool_call_fallback")
    declared = {
        str(t.get("function", {}).get("name") or "")
        for t in (item.get("tools") or [])
        if isinstance(t, Mapping)
    }
    declared_params = {
        str(t.get("function", {}).get("name") or ""): set(
            ((t.get("function", {}).get("parameters") or {}).get("properties") or {}).keys()
        )
        for t in (item.get("tools") or [])
        if isinstance(t, Mapping)
    }
    for call in parsed.calls:
        if declared and call.name not in declared:
            violations.append(f"undeclared_tool:{call.name}")
        elif call.name in declared_params and declared_params[call.name]:
            extra_args = sorted(set(call.arguments.keys()) - declared_params[call.name])
            if extra_args:
                violations.append(f"unknown_arg:{call.name}:{extra_args[0]}")
    return (len(violations) == 0), violations


def _build_repair_prompt(item: Mapping[str, Any], violations: Sequence[str], tokenizer: Optional[Any]) -> str:
    note = (
        "Your previous response had formatting/constraint issues: "
        + ", ".join(violations[:5])
        + ". Please carefully follow every instruction and schema constraint exactly."
    )
    msgs = list(item.get("messages") or [{"role": "user", "content": str(item["prompt"])}])
    msgs = [*msgs[:-1], {"role": msgs[-1]["role"], "content": str(msgs[-1]["content"]) + "\n\n" + note}]
    return _format_messages(msgs, tools=item.get("tools"), thinking=bool(item.get("thinking", False)), tokenizer=tokenizer)


def _format_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Optional[Sequence[Mapping[str, Any]]],
    thinking: bool,
    tokenizer: Optional[Any],
) -> str:
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": bool(thinking),
        }
        if tools:
            kwargs["tools"] = list(tools)
        return str(tokenizer.apply_chat_template(list(messages), **kwargs))
    return str(messages[-1]["content"])


def _select_k3_blind(item: Mapping[str, Any], cands: Sequence[Mapping[str, Any]]) -> tuple[int, str]:
    """Blind K=3 selection: prefer structurally valid responses, then majority (BFCL calls) / shortest valid."""
    valid_idxs = [i for i, c in enumerate(cands) if c["structurally_valid"]]
    pool_idxs = valid_idxs if valid_idxs else list(range(len(cands)))
    if str(item["domain"]) == "bfcl":
        keys = {}
        for i in pool_idxs:
            mode = split_thinking_response(cands[i]["text"], thinking=bool(item.get("thinking", False)))
            p = parse_gemma4_tool_calls(mode.response or "")
            sig = tuple((c.name, json.dumps(c.arguments, sort_keys=True)) for c in p.calls) if p.calls else ("NO_CALL",)
            keys[i] = sig
        cnt = Counter(keys.values())
        top_n = max(cnt.values())
        tied = [i for i in pool_idxs if cnt[keys[i]] == top_n]
        pick = min(tied, key=lambda i: (int(cands[i]["completion_tokens"]), i))
        return pick, "valid_bfcl_majority_shortest"
    # IFEval: pick shortest structurally valid response
    pick = min(pool_idxs, key=lambda i: (int(cands[i]["completion_tokens"]), i))
    return pick, "valid_ifeval_shortest"


def run_s5a_suite(
    *,
    arm_id: str,
    blind_items: Sequence[Mapping[str, Any]],
    backend: runner.CompletionBackend,
    tokenizer: Optional[Any] = None,
    concurrency: int = 32,
    out_dir: Path,
) -> dict[str, Any]:
    """Run Standalone (K=1), Fast Core (1-retry structural repair), and Uniform K=3 (reusing c0)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base_prompts = {
        str(it["id"]): _format_messages(
            it.get("messages") or [{"role": "user", "content": str(it["prompt"])}],
            tools=it.get("tools"),
            thinking=bool(it.get("thinking", False)),
            tokenizer=tokenizer,
        )
        for it in blind_items
    }

    def _max_tok_for(it: Mapping[str, Any]) -> int:
        return DEFAULT_MAX_TOKENS_IFEVAL_THINK if bool(it.get("thinking", False)) else DEFAULT_MAX_TOKENS_NO_THINK

    def _gen_one(it: Mapping[str, Any], seed: int, prompt_override: Optional[str] = None, max_tok_override: Optional[int] = None) -> dict[str, Any]:
        p = prompt_override if prompt_override is not None else base_prompts[str(it["id"])]
        mt = max_tok_override if max_tok_override is not None else _max_tok_for(it)
        rep = backend.complete(p, max_tokens=mt, seed=seed, logprobs=None)
        valid, viols = check_blind_structural_validity(it, rep.text)
        return {
            "seed": seed,
            "text": rep.text,
            "prompt_tokens": rep.prompt_tokens,
            "completion_tokens": rep.completion_tokens,
            "finish_reason": rep.finish_reason,
            "truncated": rep.finish_reason == "length",
            "request_wall_seconds": rep.wall_seconds,
            "structurally_valid": valid,
            "violations": viols,
        }

    # 1. Standalone K=1 (seed=0)
    t0 = time.monotonic()
    c0_by_id: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = {pool.submit(_gen_one, it, S5A_SEEDS[0]): str(it["id"]) for it in blind_items}
        for f in as_completed(futs):
            c0_by_id[futs[f]] = f.result()
    standalone_batch_wall = round(time.monotonic() - t0, 3)

    # 2. Fast Core: repair ONLY items failing blind structural check (max 1 retry, seed=777)
    t1 = time.monotonic()
    to_repair = [it for it in blind_items if not c0_by_id[str(it["id"])]["structurally_valid"]]
    repair_by_id: dict[str, dict[str, Any]] = {}
    if to_repair:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futs = {
                pool.submit(
                    _gen_one,
                    it,
                    REPAIR_SEED,
                    _build_repair_prompt(it, c0_by_id[str(it["id"])]["violations"], tokenizer),
                    REPAIR_MAX_TOKENS,
                ): str(it["id"])
                for it in to_repair
            }
            for f in as_completed(futs):
                repair_by_id[futs[f]] = f.result()
    fast_core_repair_wall = round(time.monotonic() - t1, 3)

    # 3. Uniform K=3: generate c1 (seed=1009) and c2 (seed=2018) reusing exact c0
    t2 = time.monotonic()
    extra_by_id: dict[str, list[dict[str, Any]]] = {str(it["id"]): [] for it in blind_items}
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = {}
        for it in blind_items:
            for sd in S5A_SEEDS[1:]:
                futs[pool.submit(_gen_one, it, sd)] = (str(it["id"]), sd)
        for f in as_completed(futs):
            iid, sd = futs[f]
            extra_by_id[iid].append(f.result())
    for iid in extra_by_id:
        extra_by_id[iid].sort(key=lambda c: S5A_SEEDS.index(c["seed"]))
    k3_extra_batch_wall = round(time.monotonic() - t2, 3)

    # Assemble mode records with EXACT unique-token accounting (ZERO double-counting!)
    mode_records: dict[str, list[dict[str, Any]]] = {"standalone": [], "fast_core": [], "uniform_k3": []}
    for it in blind_items:
        iid = str(it["id"])
        dom = str(it["domain"])
        c0 = c0_by_id[iid]
        mode_records["standalone"].append(
            {
                "id": iid,
                "domain": dom,
                "bfcl_category": it.get("bfcl_category"),
                "thinking": bool(it.get("thinking", False)),
                "chosen_text": c0["text"],
                "num_tokens": c0["completion_tokens"],
                "unique_generated_tokens": c0["completion_tokens"],
                "unique_prefill_tokens": c0["prompt_tokens"],
                "repair_triggered": False,
                "candidates": [c0],
            }
        )
        rep_c = repair_by_id.get(iid)
        if rep_c is not None:
            fc_cands = [c0, rep_c]
            chosen_fc = rep_c if (rep_c["structurally_valid"] or not c0["structurally_valid"]) else c0
            fc_uniq_gen = c0["completion_tokens"] + rep_c["completion_tokens"]
            fc_uniq_pre = c0["prompt_tokens"] + rep_c["prompt_tokens"]
        else:
            fc_cands = [c0]
            chosen_fc = c0
            fc_uniq_gen = c0["completion_tokens"]
            fc_uniq_pre = c0["prompt_tokens"]
        mode_records["fast_core"].append(
            {
                "id": iid,
                "domain": dom,
                "bfcl_category": it.get("bfcl_category"),
                "thinking": bool(it.get("thinking", False)),
                "chosen_text": chosen_fc["text"],
                "num_tokens": chosen_fc["completion_tokens"],
                "unique_generated_tokens": fc_uniq_gen,
                "unique_prefill_tokens": fc_uniq_pre,
                "repair_triggered": rep_c is not None,
                "candidates": fc_cands,
            }
        )
        k3_cands = [c0, *extra_by_id[iid]]
        pick_idx, sel_rule = _select_k3_blind(it, k3_cands)
        mode_records["uniform_k3"].append(
            {
                "id": iid,
                "domain": dom,
                "bfcl_category": it.get("bfcl_category"),
                "thinking": bool(it.get("thinking", False)),
                "chosen_text": k3_cands[pick_idx]["text"],
                "chosen_idx": pick_idx,
                "selection_rule": sel_rule,
                "num_tokens": k3_cands[pick_idx]["completion_tokens"],
                "unique_generated_tokens": sum(c["completion_tokens"] for c in k3_cands),
                "unique_prefill_tokens": sum(c["prompt_tokens"] for c in k3_cands),
                "repair_triggered": False,
                "candidates": k3_cands,
            }
        )

    mode_meta: dict[str, Any] = {}
    for mname, rows in mode_records.items():
        p = out_dir / f"s5a_{arm_id}_{mname}.jsonl"
        payload = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")
        p.write_bytes(payload)
        mode_meta[mname] = {
            "rows": len(rows),
            "unique_generated_tokens": sum(r["unique_generated_tokens"] for r in rows),
            "unique_prefill_tokens": sum(r["unique_prefill_tokens"] for r in rows),
            "repair_triggered_count": sum(1 for r in rows if r["repair_triggered"]),
            "summed_request_wall_seconds": round(
                sum(sum(c["request_wall_seconds"] for c in r["candidates"]) for r in rows), 3
            ),
            "file_sha256": hashlib.sha256(payload).hexdigest(),
        }

    summary = {
        "schema": "edgethink.s5a_if_bfcl_run.v1",
        "arm_id": arm_id,
        "measurement_mode": backend.backend_kind,
        "n_items": len(blind_items),
        "batch_wall_seconds": {
            "standalone_k1": standalone_batch_wall,
            "fast_core_incremental_repair": fast_core_repair_wall,
            "fast_core_combined_est": round(standalone_batch_wall + fast_core_repair_wall, 3),
            "uniform_k3_incremental_c1c2": k3_extra_batch_wall,
            "uniform_k3_combined_est": round(standalone_batch_wall + k3_extra_batch_wall, 3),
        },
        "modes": mode_meta,
        "blind_inference_only": True,
    }
    (out_dir / f"s5a_meta_{arm_id}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def score_s5a_outputs(
    *,
    owner_gold: Sequence[Mapping[str, Any]],
    mode_records: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Score S5a offline in owner environment via exact frozen official IFEval & BFCL graders."""
    if_gold = [g for g in owner_gold if g["domain"] == "ifeval"]
    bf_gold = [g for g in owner_gold if g["domain"] == "bfcl"]

    report: dict[str, Any] = {"schema": "edgethink.s5a_scored.v1", "n_ifeval": len(if_gold), "n_bfcl": len(bf_gold), "modes": {}}
    standalone_if_ok: dict[str, bool] = {}
    standalone_bf_ok: dict[str, bool] = {}

    for mname in ("standalone", "fast_core", "uniform_k3"):
        if mname not in mode_records:
            continue
        by_id = {str(r["id"]): r for r in mode_records[mname]}
        if_comps = [{"text": by_id[str(g["id"])]["chosen_text"], "num_tokens": by_id[str(g["id"])]["num_tokens"]} for g in if_gold]
        bf_comps = [{"text": by_id[str(g["id"])]["chosen_text"], "num_tokens": by_id[str(g["id"])]["num_tokens"]} for g in bf_gold]

        if_res = score_ifeval(if_gold, if_comps, enforce_size=False)
        bf_res = score_bfcl(bf_gold, bf_comps, enforce_size=False)

        # Compute instruction-level compliance for IFEval + rescues/regressions vs standalone
        inst_total = sum(len(g["instructions"]) for g in if_gold)
        inst_pass = 0
        for g, c in zip(if_gold, if_comps):
            mr = split_thinking_response(c["text"], thinking=bool(g.get("thinking", False)))
            if mr.mode_compliant and mr.response:
                inst_pass += sum(1 for sp in g["instructions"] if check_ifeval_instruction(mr.response, sp))

        if_ok_map = {str(x["id"]): bool(x["correct"]) for x in if_res["items"]}
        bf_ok_map = {str(x["id"]): bool(x["correct"]) for x in bf_res["items"]}
        if mname == "standalone":
            standalone_if_ok = if_ok_map
            standalone_bf_ok = bf_ok_map

        if_resc = sum(1 for k, ok in if_ok_map.items() if ok and not standalone_if_ok.get(k, False))
        if_regr = sum(1 for k, ok in if_ok_map.items() if (not ok) and standalone_if_ok.get(k, False))
        bf_resc = sum(1 for k, ok in bf_ok_map.items() if ok and not standalone_bf_ok.get(k, False))
        bf_regr = sum(1 for k, ok in bf_ok_map.items() if (not ok) and standalone_bf_ok.get(k, False))

        # BFCL per-category breakdown
        bf_by_cat: dict[str, dict[str, Any]] = {}
        cat_lookup = {str(g["id"]): str(g["bfcl_category"]) for g in bf_gold}
        for cat in ("simple", "multiple", "irrelevance"):
            c_rows = [x for x in bf_res["items"] if cat_lookup[str(x["id"])] == cat]
            if c_rows:
                bf_by_cat[cat] = {
                    "n": len(c_rows),
                    "accuracy": round(sum(1 for x in c_rows if x["correct"]) / len(c_rows), 4),
                    "native_format_rate": round(sum(1 for x in c_rows if x.get("native_format")) / len(c_rows), 4),
                }

        report["modes"][mname] = {
            "ifeval": {
                "prompt_strict_accuracy": round(float(if_res["ifeval_overall"]), 4),
                "thinking_on_accuracy": None if math.isnan(float(if_res["ifeval_thinking_on"])) else round(float(if_res["ifeval_thinking_on"]), 4),
                "thinking_off_accuracy": None if math.isnan(float(if_res["ifeval_thinking_off"])) else round(float(if_res["ifeval_thinking_off"]), 4),
                "instruction_level_accuracy": round(inst_pass / max(1, inst_total), 4),
                "instructions_passed": inst_pass,
                "instructions_total": inst_total,
                "rescued_vs_standalone": if_resc,
                "regressed_vs_standalone": if_regr,
                "net_rescued": if_resc - if_regr,
            },
            "bfcl_single_turn": {
                "overall_accuracy": round(float(bf_res["accuracy"]), 4),
                "call_accuracy": None if math.isnan(float(bf_res["call_accuracy"])) else round(float(bf_res["call_accuracy"]), 4),
                "irrelevance_accuracy": None if math.isnan(float(bf_res["irrelevance_accuracy"])) else round(float(bf_res["irrelevance_accuracy"]), 4),
                "native_format_rate": round(
                    sum(1 for x in bf_res["items"] if x.get("native_format")) / max(1, len(bf_res["items"])), 4
                ),
                "by_category": bf_by_cat,
                "rescued_vs_standalone": bf_resc,
                "regressed_vs_standalone": bf_regr,
                "net_rescued": bf_resc - bf_regr,
            },
            "unique_generated_tokens": sum(int(r["unique_generated_tokens"]) for r in mode_records[mname]),
            "repair_triggered_count": sum(1 for r in mode_records[mname] if r.get("repair_triggered")),
        }
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="S5a Official Unseen IFEval + BFCL v3 runner & scorer (default --dry-run).")
    sub = p.add_subparsers(dest="cmd", required=True)
    prun = sub.add_parser("run")
    prun.add_argument("--model", choices=S5A_MODELS, required=True)
    prun.add_argument("--blind-items", type=Path, required=True)
    prun.add_argument("--concurrency", type=int, default=32)
    prun.add_argument("--port", type=int, default=8000)
    prun.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "edgethink_s5a")
    prun.add_argument("--publish-dir", type=Path, default=None)
    prun.add_argument("--execute", action="store_true")

    pscore = sub.add_parser("score")
    pscore.add_argument("--owner-gold", type=Path, required=True)
    pscore.add_argument("--run-dir", type=Path, required=True)
    pscore.add_argument("--model", choices=S5A_MODELS, required=True)
    pscore.add_argument("--out-json", type=Path, required=True)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "score":
        gold = [json.loads(ln) for ln in args.owner_gold.read_text(encoding="utf-8").splitlines() if ln.strip()]
        mrecs = {}
        for mname in ("standalone", "fast_core", "uniform_k3"):
            p = args.run_dir / f"s5a_{args.model}_{mname}.jsonl"
            if p.is_file():
                mrecs[mname] = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rep = score_s5a_outputs(owner_gold=gold, mode_records=mrecs)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2), flush=True)
        return 0

    blind = [json.loads(ln) for ln in args.blind_items.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "dry_run_validated",
                    "model": args.model,
                    "n_items": len(blind),
                    "n_ifeval": sum(1 for x in blind if x["domain"] == "ifeval"),
                    "n_bfcl": sum(1 for x in blind if x["domain"] == "bfcl"),
                    "zero_gpu_launched": True,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    out_dir = repro.validate_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm = sealed.SEALED_MODEL_ARMS[args.model]
    snap = Path(snapshot_download(repo_id=arm.repo_id, revision=arm.revision))
    digest_info = sealed.verify_checkpoint_digest(snap, arm)
    vllm_log = out_dir / f"vllm_s5a_{args.model}.log"
    vram_mon = runner.PeakVramMonitor(interval_seconds=0.5)
    proc = None
    try:
        vram_mon.start()
        t_s0 = time.monotonic()
        proc = repro.start_local_vllm_server(
            str(snap),
            revision=None,
            port=args.port,
            served_model_name=args.model,
            max_model_len=16384,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=0.85,
            log_path=vllm_log,
            startup_timeout=600.0,
            reasoning_parser=None,
        )
        cold_startup_s = round(time.monotonic() - t_s0, 2)
        tok = AutoTokenizer.from_pretrained(str(snap))
        backend = runner.LiveVLLMCompletionBackend(base_url=f"http://127.0.0.1:{args.port}", served_model_name=args.model)
        summary = run_s5a_suite(arm_id=args.model, blind_items=blind, backend=backend, tokenizer=tok, concurrency=args.concurrency, out_dir=out_dir)
        summary["cold_startup_seconds"] = cold_startup_s
        summary["peak_vram_mib"] = vram_mon.peak_vram_mib
        summary["vllm_memory_telemetry"] = (
            cme.parse_vllm_memory_log(vllm_log.read_text(encoding="utf-8", errors="replace")) if vllm_log.is_file() else None
        )
        summary["digest_verification"] = digest_info
        (out_dir / f"s5a_meta_{args.model}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if args.publish_dir is not None:
            args.publish_dir.mkdir(parents=True, exist_ok=True)
            for src in out_dir.rglob("*"):
                if src.is_file() and src.suffix != ".safetensors":
                    dst = args.publish_dir / src.relative_to(out_dir)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        vram_mon.stop()
        repro.stop_local_vllm_server(proc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
