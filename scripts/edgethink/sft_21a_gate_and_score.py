"""Prompt 21A helpers: exact over-length check, bs=2 VRAM precheck, Step-175 16-prompt behavioral safety gate,
and local 1-seed / 3-seed scoring with paired problem-level bootstrap CIs.

    python scripts/edgethink/sft_21a_gate_and_score.py make-gate175-prompts --out artifacts/diagnostics_21a/gate175_prompts.jsonl
    python scripts/edgethink/sft_21a_gate_and_score.py vram-precheck --out /mnt/halo/train_eval/<id>/vram_precheck.json
    python scripts/edgethink/sft_21a_gate_and_score.py gate175 --checkpoint <ckpt> --prompts <jsonl> --out <json>
    python scripts/edgethink/sft_21a_gate_and_score.py score --arm-random <dir...> --arm-shortest <dir...> --out <json>
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import launcher_common as common  # noqa: E402
import train_sft  # noqa: E402

VOLUME_ROOT = "/mnt/halo"
B1_QUANTIZER = REPO_ROOT / "configs" / "edgethink" / "exploratory" / "pilot_b1_w4_attn_down_act.json"
RANDOM_RECIPE = REPO_ROOT / "configs" / "edgethink" / "recipes" / "sft_b1_21a_random_correct.yaml"
SHORTEST_RECIPE = REPO_ROOT / "configs" / "edgethink" / "recipes" / "sft_b1_21a_shortest_natural.yaml"
RANDOM_DATASET = f"{VOLUME_ROOT}/datasets/sft_efficiency_20a/random_correct_sft/dataset"
GATE175_COUNTS = {"dev_math": 8, "mmlu_pro_non_math": 4, "ifeval": 2, "bfcl_tool_use": 2}
OVER_LENGTH_LOW = 8192
OVER_LENGTH_HIGH = 9216
TARGET_BETWEEN_TOKENS = 8700
TARGET_OVER_TOKENS = 9700
MODEL_TURN_HEADER = "<|turn>model\n"
BATCH_VRAM_LIMIT_BYTES = 125 * 10**9  # 125 GB
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261205
STEM_SUBJECTS = ("engineering", "chemistry", "physics")


def build_exact_length_row(
    base_row: Mapping[str, Any],
    token_count_fn: Callable[[Mapping[str, Any]], int],
    *,
    low_exclusive: int,
    high_inclusive: int,
    target: int,
) -> tuple[dict[str, Any], int]:
    """Build a synthetic SFT row whose rendered token count lands strictly in ``(low_exclusive, high_inclusive]``.

    Binary-searches on word count of the repeated assistant thought, fixing Prompt #20a's coarse integer-repeat
    overshoot (9,243 tokens) so Halo's length filter is verified strictly between 8,192 and 9,216 tokens.
    """
    messages = json.loads(base_row["messages"])
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("base_row must end with an assistant message")
    unit = (messages[-1].get("reasoning_content") or messages[-1].get("content") or "step ").strip()
    words = unit.split()
    if not words:
        raise ValueError("base_row has empty assistant text")

    def make(n_words: int) -> dict[str, Any]:
        reps = (n_words // len(words)) + 1
        body = " ".join((words * reps)[:n_words])
        changed = copy.deepcopy(messages)
        if "reasoning_content" in changed[-1] and changed[-1]["reasoning_content"]:
            changed[-1]["reasoning_content"] = body
        else:
            changed[-1]["content"] = body
        return {**base_row, "messages": json.dumps(changed, ensure_ascii=False)}

    lo_w, hi_w = 1, max(256, len(words))
    while token_count_fn(make(hi_w)) <= target:
        hi_w *= 2
    best_row, best_tok = make(hi_w), token_count_fn(make(hi_w))
    while lo_w <= hi_w:
        mid = (lo_w + hi_w) // 2
        cand = make(mid)
        tok = token_count_fn(cand)
        if abs(tok - target) < abs(best_tok - target):
            best_row, best_tok = cand, tok
        if low_exclusive < tok <= high_inclusive and abs(tok - target) <= 64:
            return cand, tok
        if tok < target:
            lo_w = mid + 1
        else:
            hi_w = mid - 1
    if not (low_exclusive < best_tok <= high_inclusive):
        raise ValueError(f"could not hit ({low_exclusive}, {high_inclusive}]; closest was {best_tok}")
    return best_row, best_tok


def make_gate175_prompts(requests_jsonl: Path, out_jsonl: Path) -> dict[str, Any]:
    """Extract the deterministic 16-prompt behavioral safety probe (8 dev_math + 4 MMLU-Pro + 2 IFEval + 2 BFCL)
    from the frozen retention request file (never touching reference/)."""
    rows = [json.loads(ln) for ln in requests_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    picked: list[dict[str, Any]] = []
    counts = {cat: 0 for cat in GATE175_COUNTS}
    for row in rows:
        cat = row["id"].split("::", 1)[0]
        if cat in counts and counts[cat] < GATE175_COUNTS[cat]:
            picked.append(row)
            counts[cat] += 1
    if counts != GATE175_COUNTS:
        raise ValueError(f"expected {GATE175_COUNTS}, found {counts} in {requests_jsonl}")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8", newline="\n") as handle:
        for row in picked:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"out": str(out_jsonl), "count": len(picked), "by_category": counts}


def run_vram_precheck(out_json: Path, *, dataset_dir: str = RANDOM_DATASET) -> dict[str, Any]:
    """Inside the Halo H200 image: (1) over-length drop check strictly in (8192, 9216); (2) 1-step bs=2 VRAM guard
    on the two longest rows (~8,300 tok) of random_correct_sft (< 125 GB reserved)."""
    import datasets  # noqa: PLC0415
    import sft_smpo_smoke as smoke  # noqa: PLC0415
    from halo.data.pipeline.rejected_rows import is_valid_example  # noqa: PLC0415
    from halo.data.pipeline.text_rows import text_render_kwargs, tokenize_training_row  # noqa: PLC0415

    started = time.monotonic()
    scratch = Path("/tmp/edgethink_21a_precheck")
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"vram_limit_bytes": BATCH_VRAM_LIMIT_BYTES, "passed": False}
    try:
        setup = smoke.halo_setup("sft")
        ds = datasets.load_from_disk(dataset_dir)["train"]
        render = text_render_kwargs(setup.args)

        def tok_len(row: Mapping[str, Any]) -> int:
            return len(tokenize_training_row(dict(row), setup.tokenizer, setup.eos, **render)["input_ids"])

        # (1) Over-length filter strictly between 8,192 and 9,216 tokens.
        sample_math = next(row for row in ds if row.get("category") == "math")
        between_row, between_tok = build_exact_length_row(
            sample_math, tok_len, low_exclusive=OVER_LENGTH_LOW, high_inclusive=OVER_LENGTH_HIGH, target=TARGET_BETWEEN_TOKENS
        )
        over_row, over_tok = build_exact_length_row(
            sample_math, tok_len, low_exclusive=OVER_LENGTH_HIGH, high_inclusive=11000, target=TARGET_OVER_TOKENS
        )
        procs = {cap: smoke.sft_processor(setup, cap) for cap in (OVER_LENGTH_LOW, OVER_LENGTH_HIGH)}
        cases = []
        for name, row, tok, expected in (
            ("between_8192_9216", between_row, between_tok, {8192: False, 9216: True}),
            ("over_9216", over_row, over_tok, {8192: False, 9216: False}),
        ):
            kept = {cap: bool(is_valid_example(proc(dict(row)))) for cap, proc in procs.items()}
            cases.append({"case": name, "tokens": tok, "kept": kept, "expected": expected, "passed": kept == expected})
        report["over_length"] = {"cases": cases, "passed": all(c["passed"] for c in cases)}
        print(f"over_length check: {report['over_length']}", flush=True)

        # (2) Select the 4 longest train rows (~8,200–8,313 tok) with test_size=0.0 so bs=2 trains a genuine [2, ~8300]
        # micro-batch, verified via loss_observer.
        lengths = []
        for idx, row in enumerate(ds):
            if row.get("category") == "math":
                lengths.append((len(row["messages"]), idx))
        lengths.sort(reverse=True)
        top_candidates = [(tok_len(ds[idx]), idx) for _, idx in lengths[:24]]
        top_candidates.sort(reverse=True)
        top4 = top_candidates[:4]
        top4_path = scratch / "longest4.jsonl"
        cols = ("id", "category", "source", "messages", "tools")
        with open(top4_path, "w", encoding="utf-8", newline="\n") as handle:
            for _, idx in top4:
                row = ds[idx]
                handle.write(json.dumps({k: row.get(k) for k in cols}, ensure_ascii=False) + "\n")

        halo, edge = common.load_recipe(RANDOM_RECIPE)
        halo |= {
            "dataset": [str(top4_path)],
            "output_dir": str(scratch / "sft_bs2"),
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "max_steps": 1,
            "warmup_steps": 0,
            "eval_strategy": "no",
            "eval_on_start": False,
            "save_strategy": "steps",
            "save_steps": 1,
        }
        plan = train_sft.validate_sft_recipe(halo, edge)
        metrics_path = scratch / "vram_smoke.json"
        obs_record: dict[str, Any] = {}
        state = train_sft.run_halo_script(
            halo,
            plan,
            [],
            smoke_metrics=metrics_path,
            stop_at_step=1,
            observers=[smoke.loss_observer(obs_record, softcap=False)],
        )
        smoke_rec = json.loads(metrics_path.read_text(encoding="utf-8"))
        peak_reserved = max((s["peak_reserved"] for s in smoke_rec.get("steps", []) if s.get("peak_reserved")), default=0)
        peak_alloc = max((s["peak_allocated"] for s in smoke_rec.get("steps", []) if s.get("peak_allocated")), default=0)
        grads = smoke_rec.get("gradients", [{}])[0]
        batches = obs_record.get("batches", [])
        observed_bs = batches[0]["shapes"]["input_ids"][0] if batches else 0
        observed_seq = batches[0]["shapes"]["input_ids"][1] if batches else 0
        bs2_ok = (
            smoke_rec.get("error") is None
            and observed_bs == 2
            and observed_seq >= 8192
            and peak_reserved > 0
            and peak_reserved < BATCH_VRAM_LIMIT_BYTES
            and grads.get("finite") == 258
            and grads.get("nonzero") == 258
        )
        report["vram_bs2"] = {
            "top4_row_tokens": [tok for tok, _ in top4],
            "observed_microbatch_shape": batches[0]["shapes"]["input_ids"] if batches else None,
            "peak_allocated_bytes": peak_alloc,
            "peak_reserved_bytes": peak_reserved,
            "peak_reserved_gb": round(peak_reserved / 1e9, 2),
            "limit_gb": round(BATCH_VRAM_LIMIT_BYTES / 1e9, 2),
            "gradients": grads,
            "step_seconds": [s["seconds"] for s in smoke_rec.get("steps", [])],
            "recommended_batch_config": (
                {"per_device_train_batch_size": 2, "gradient_accumulation_steps": 4, "per_device_eval_batch_size": 2}
                if bs2_ok
                else {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 8, "per_device_eval_batch_size": 1}
            ),
            "bs2_fits_under_125gb": bs2_ok,
            "error": smoke_rec.get("error"),
            "start_snap_check": state.get("start_snap_check"),
        }
        report["passed"] = bool(report["over_length"]["passed"] and bs2_ok)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)
        report["seconds"] = round(time.monotonic() - started, 1)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def run_gate175(
    checkpoint: Path,
    prompts_jsonl: Path,
    out_json: Path,
    *,
    exploratory_config: Path = B1_QUANTIZER,
    max_new_tokens: int = 1024,
) -> dict[str, Any]:
    """Fast (~60 s) H200 behavioral safety gate on snapped checkpoint-175: 16 prompts, greedy transformers.generate.

    Snaps the 258 wrapped decoder linears to B1's exact fixed-clip grid in memory (verifying 258/258 on grid) so
    the probe reflects the served quantized weights, with zero bucket copies.
    """
    import grpo_pilot  # noqa: PLC0415
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    from evaluation.parsing import compute_degenerate_loop_rate, extract_boxed_answer  # noqa: PLC0415
    from integrations.halo.runtime_patch import gemma4_attn_implementation  # noqa: PLC0415
    from quantization import SnappedLinear, STEQuantizedLinear, wrap_decoder_linears  # noqa: PLC0415
    from quantization.fixed_clip import apply_exploratory_quantizer, load_exploratory_quantizer, wrapped_snap_sha256  # noqa: PLC0415

    started = time.monotonic()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    prompts = [json.loads(ln) for ln in prompts_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    config = transformers.AutoConfig.from_pretrained(checkpoint)
    tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0
    model = transformers.AutoModelForCausalLM.from_pretrained(
        checkpoint, attn_implementation=gemma4_attn_implementation(config, "sdpa"), dtype=torch.bfloat16
    )
    wrap_manifest = wrap_decoder_linears(model, bits=3, group_size=64, allowed_target_prefixes=("model.language_model",))
    if wrap_manifest["wrap"]["num_wrapped_modules"] != 258 or wrap_manifest["summary"]["violations"]:
        raise RuntimeError(f"gate175 wrap check failed: {wrap_manifest['wrap']}")
    spec = load_exploratory_quantizer(exploratory_config)
    apply_exploratory_quantizer(model, spec)
    model = model.to(device).eval()
    snap_sha = wrapped_snap_sha256(model, device)
    # Replace each STEQuantizedLinear with SnappedLinear for fast KV-cached generation bit-identical to served export.
    with torch.no_grad():
        for name, module in list(model.named_modules()):
            if isinstance(module, STEQuantizedLinear):
                parent_name, _, leaf = name.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                setattr(parent, leaf, SnappedLinear.from_ste_linear(module).to(device))

    eos_ids = [1, 106, 50]
    rendered = [p["prompt"] for p in prompts]
    enc = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    prompt_len = enc["input_ids"].shape[1]
    with torch.inference_mode():
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
    records = []
    token_id_lists = []
    for req, seq in zip(prompts, gen):
        comp_ids = seq[prompt_len:].tolist()
        while comp_ids and comp_ids[-1] == tokenizer.pad_token_id:
            comp_ids.pop()
        text = tokenizer.decode(comp_ids, skip_special_tokens=False)
        cat = req["id"].split("::", 1)[0]
        dup_headers = text.count(MODEL_TURN_HEADER)
        stutter = grpo_pilot.opens_thought_twice(text)
        collapsed = grpo_pilot.is_collapsed(text)
        boxed = extract_boxed_answer(text) if cat == "dev_math" else None
        token_id_lists.append(comp_ids)
        records.append({
            "id": req["id"],
            "category": cat,
            "num_tokens": len(comp_ids),
            "empty": not text.strip(),
            "duplicate_model_headers": dup_headers,
            "stutter": stutter,
            "collapsed": collapsed,
            "has_boxed": boxed is not None if cat == "dev_math" else None,
            "boxed": boxed,
            "text_head": text[:200],
            "text_tail": text[-250:],
        })
    loop = compute_degenerate_loop_rate(token_id_lists)
    empty_count = sum(r["empty"] for r in records)
    dup_count = sum(r["duplicate_model_headers"] for r in records)
    stutters = sum(r["stutter"] for r in records)
    collapsed_count = sum(r["collapsed"] for r in records)
    math_recs = [r for r in records if r["category"] == "dev_math"]
    boxed_count = sum(bool(r["has_boxed"]) for r in math_recs)
    healthy = empty_count == 0 and dup_count == 0 and stutters == 0 and collapsed_count == 0
    report = {
        "checkpoint": str(checkpoint),
        "snapped_decoder_linear_sha256": snap_sha,
        "wrapped_linears": 258,
        "max_new_tokens": max_new_tokens,
        "num_prompts": len(records),
        "empty_count": empty_count,
        "duplicate_model_header_total": dup_count,
        "stutters": stutters,
        "collapsed": collapsed_count,
        "degenerate_loop_rate": loop["degenerate_loop_rate"],
        "math_boxed_count": f"{boxed_count}/{len(math_recs)}",
        "healthy": healthy,
        "seconds": round(time.monotonic() - started, 1),
        "records": records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"gate175 healthy={healthy} empty={empty_count} dup_headers={dup_count} stutters={stutters} "
        f"math_boxed={boxed_count}/{len(math_recs)} sha={snap_sha[:16]} in {report['seconds']} s",
        flush=True,
    )
    return report


def score_sft_21a(
    arm_random_dirs: Sequence[Path],
    arm_shortest_dirs: Sequence[Path],
    out_json: Path,
    *,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Score Arm A (random-correct) and Arm B (shortest-natural) and compute paired 10,000-resample bootstrap CIs."""
    import run_retention_eval as ret  # noqa: PLC0415
    import w3_asym_confirm_21b1 as confirm  # noqa: PLC0415 - local scoring only (avoids modal import in container)
    from evaluation import require_locked_math_grader  # noqa: PLC0415
    from evaluation.generation import GenerationSettings, StoredBackend  # noqa: PLC0415

    require_locked_math_grader()
    suites = ret.load_suites(ret.DEFAULT_SUITES_DIR)

    def ensure_scored(dirs: Sequence[Path], prefix: str) -> list[dict[str, Any]]:
        out = []
        for idx, d in enumerate(dirs):
            if not (d / "reports.json").is_file():
                ret.run_retention_eval(
                    StoredBackend(d / "completions.jsonl"),
                    suites,
                    GenerationSettings(seed=idx * 100_000),
                    d,
                    label=f"{prefix}_seed{idx}",
                )
            out.append(confirm.score_single_seed_dir(d))
        return out

    rec_a = ensure_scored(arm_random_dirs, "sft_21a_random")
    rec_b = ensure_scored(arm_shortest_dirs, "sft_21a_shortest")
    b1_s0 = [confirm.score_single_seed_dir(REPO_ROOT / "artifacts/gate4_pilots/pilot_b1_step600")]
    b1_3s = [
        confirm.score_single_seed_dir(REPO_ROOT / "artifacts/gate4_pilots/pilot_b1_step600"),
        confirm.score_single_seed_dir(REPO_ROOT / "artifacts/gate4_pilots/pilot_b1_step600_seed1"),
        confirm.score_single_seed_dir(REPO_ROOT / "artifacts/gate4_pilots/pilot_b1_step600_seed2"),
    ]
    bf16_s0 = [confirm.score_single_seed_dir(REPO_ROOT / "artifacts/gate4_pilots/bf16_rtx_seed0")]

    b1_ref = b1_3s if (len(rec_a) == 3 or len(rec_b) == 3) else b1_s0
    contrasts = {
        "arm_a_minus_b1_seed0": confirm.paired_contrast(rec_a[:1], b1_s0, draws=draws),
        "arm_b_minus_b1_seed0": confirm.paired_contrast(rec_b[:1], b1_s0, draws=draws),
        "arm_b_minus_arm_a_seed0": confirm.paired_contrast(rec_b[:1], rec_a[:1], draws=draws),
        "arm_a_minus_b1_all_seeds": confirm.paired_contrast(rec_a, b1_ref, draws=draws),
        "arm_b_minus_b1_all_seeds": confirm.paired_contrast(rec_b, b1_ref, draws=draws),
        "arm_b_minus_arm_a_all_seeds": confirm.paired_contrast(rec_b, rec_a, draws=draws),
        "arm_a_minus_bf16_rtx_seed0": confirm.paired_contrast(rec_a, bf16_s0, draws=draws),
        "arm_b_minus_bf16_rtx_seed0": confirm.paired_contrast(rec_b, bf16_s0, draws=draws),
    }
    payload = {
        "bootstrap_draws": draws,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "arm_a_random_correct": confirm.aggregate_seeds(rec_a),
        "arm_b_shortest_natural": confirm.aggregate_seeds(rec_b),
        "anchors": {
            "b1_step600_seed0": confirm.aggregate_seeds(b1_s0),
            "b1_step600_3seed": confirm.aggregate_seeds(b1_3s),
            "bf16_rtx_seed0": confirm.aggregate_seeds(bf16_s0),
        },
        "contrasts": contrasts,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    mk = sub.add_parser("make-gate175-prompts")
    mk.add_argument("--requests", type=Path, default=REPO_ROOT / "artifacts/generation/retention/requests.jsonl")
    mk.add_argument("--out", type=Path, required=True)
    vp = sub.add_parser("vram-precheck")
    vp.add_argument("--dataset", default=RANDOM_DATASET)
    vp.add_argument("--out", type=Path, required=True)
    gt = sub.add_parser("gate175")
    gt.add_argument("--checkpoint", type=Path, required=True)
    gt.add_argument("--prompts", type=Path, required=True)
    gt.add_argument("--exploratory-quantizer", type=Path, default=B1_QUANTIZER)
    gt.add_argument("--max-new-tokens", type=int, default=1024)
    gt.add_argument("--out", type=Path, required=True)
    sc = sub.add_parser("score")
    sc.add_argument("--arm-random", type=Path, nargs="+", required=True)
    sc.add_argument("--arm-shortest", type=Path, nargs="+", required=True)
    sc.add_argument("--out", type=Path, required=True)
    sc.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "make-gate175-prompts":
        print(json.dumps(make_gate175_prompts(args.requests, args.out), indent=2))
        return 0
    if args.command == "vram-precheck":
        res = run_vram_precheck(args.out, dataset_dir=args.dataset)
        print(json.dumps(res, indent=2, default=str))
        return 0 if res.get("passed") else 1
    if args.command == "gate175":
        res = run_gate175(
            args.checkpoint,
            args.prompts,
            args.out,
            exploratory_config=args.exploratory_quantizer,
            max_new_tokens=args.max_new_tokens,
        )
        return 0 if res.get("healthy") else 1
    if args.command == "score":
        res = score_sft_21a(args.arm_random, args.arm_shortest, args.out, draws=args.draws)
        brief = {
            "arm_a_mean": res["arm_a_random_correct"]["mean"],
            "arm_b_mean": res["arm_b_shortest_natural"]["mean"],
            "arm_a_pooled_tpc": res["arm_a_random_correct"]["pooled_tokens_per_correct"],
            "arm_b_pooled_tpc": res["arm_b_shortest_natural"]["pooled_tokens_per_correct"],
        }
        print(json.dumps(brief, indent=2, default=str))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
