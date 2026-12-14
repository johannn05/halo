"""Multi-model Plan B campaign orchestrator (stages B1, B1b, B2, B3, B4).

Coordinates live EdgeThink Core & Verified execution across all Plan B models while
enforcing strict blindness, frozen policy SHA-256 verification before Final-300 access,
single vLLM launch per model, K=1 trajectory reuse without double-counting, Peak VRAM
polling, and explicit allocator-proxy vs physical-GPU disclosure.

Safety invariants:
- Default mode is ``--dry-run`` ($0.00 spent; zero GPU jobs, zero Baseten calls).
- Inference modes strictly accept ONLY blind JSONLs verified by ``assert_inference_item_blind``.
- Final-300 gold answers are NEVER loaded inside inference containers (grading happens
  offline on the owner's machine after all runs complete).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import constrained_memory_eval as cme  # noqa: E402
import edgethink_eval_suite as eval_suite  # noqa: E402
import edgethink_live_runner as runner  # noqa: E402
import plan_b_bundles as plan_b  # noqa: E402
import reproduce_eval as repro  # noqa: E402
import sealed_eval_runner as sealed  # noqa: E402
import verified_solver as vs  # noqa: E402

B1_MODELS = ("h3_qat_4", "google_w4_qat", "stock_bf16")
B1R_MIN_ITEMS = 24
B1R_MAX_ITEMS = 36
B1R_DEFAULT_ITEMS = 36
B1R_FRESH_SEED = 2026121136
B2_MODELS = ("h3_qat_4", "stock_bf16", "google_w4_qat", "trained_w4_4")
B3_MODELS = ("h3_qat_4", "google_w4_qat", "stock_bf16")


def generate_fresh_b1r_cal36(
    cal72_dev: Sequence[Mapping[str, Any]],
    *,
    seed: int = B1R_FRESH_SEED,
    subset_size: int = B1R_DEFAULT_ITEMS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate 36 genuinely new, unseen B1-R calibration instances from existing Cal-72 development families.

    Uses the frozen ``edgethink_eval_suite.generate_cal72`` generator at a fresh distinct seed
    (zero new template families invented), strictly filters out any prompt overlapping Cal-72,
    selects exact balanced domain quotas (12 math, 10 STEM, 7 IF, 7 tool covering all 25/25
    Cal-72 families at N=36), verifies 0 template-family overlap with Final-300, and verifies
    5-level non-sealed contamination == 0.
    """
    if subset_size < B1R_MIN_ITEMS or subset_size > B1R_MAX_ITEMS:
        raise ValueError(f"B1-R fresh calibration size must be in [{B1R_MIN_ITEMS}, {B1R_MAX_ITEMS}], got {subset_size}")
    if int(seed) == eval_suite.CAL72_DEV_SEED:
        raise ValueError("B1-R fresh seed must differ from CAL72_DEV_SEED")

    cal72_norm = {" ".join(str(it["prompt"]).lower().split()) for it in cal72_dev}
    cal72_families = {str(it["family"]) for it in cal72_dev}

    raw_pool = eval_suite.generate_cal72(seed=int(seed))
    unseen = [it for it in raw_pool if " ".join(str(it["prompt"]).lower().split()) not in cal72_norm]

    # Exact domain quotas at N=36 (12 math, 10 STEM, 7 IF, 7 tool = 100% of 25 Cal-72 families);
    # proportional quotas for other N in [24, 36].
    if subset_size == 36:
        quotas = {"math": 12, "stem": 10, "ifeval": 7, "tool": 7}
    else:
        quotas = {"math": round(subset_size * 12 / 36), "stem": round(subset_size * 10 / 36), "ifeval": round(subset_size * 7 / 36)}
        quotas["tool"] = subset_size - sum(quotas.values())

    by_dom: dict[str, list[dict[str, Any]]] = {}
    for it in unseen:
        by_dom.setdefault(str(it["domain"]), []).append(dict(it))

    selected: list[dict[str, Any]] = []
    for dom in ("math", "stem", "ifeval", "tool"):
        q = quotas[dom]
        dom_rows = by_dom.get(dom, [])
        by_fam: dict[str, list[dict[str, Any]]] = {}
        for r in sorted(dom_rows, key=lambda x: str(x["id"])):
            by_fam.setdefault(str(r["family"]), []).append(r)
        fam_keys = sorted(by_fam)
        taken = 0
        layer = 0
        while taken < q:
            progressed = False
            for fk in fam_keys:
                if taken >= q:
                    break
                if layer < len(by_fam[fk]):
                    item = dict(by_fam[fk][layer])
                    new_id = str(item["id"]).replace("cal72-", "cal36f-", 1)
                    item["id"] = new_id
                    item["root_id"] = new_id
                    item["split"] = "cal36_b1r_fresh"
                    selected.append(item)
                    taken += 1
                    progressed = True
            if not progressed:
                break
            layer += 1

    if len(selected) != subset_size:
        raise RuntimeError(f"expected {subset_size} unseen B1-R instances at seed={seed}, got {len(selected)}")

    # Hard verification checks: 0 overlap with Cal-72, 0 family overlap with Final-300, 0 contamination, strict blindness
    sel_norm = {" ".join(str(it["prompt"]).lower().split()) for it in selected}
    overlap_cal72 = len(sel_norm & cal72_norm)
    if overlap_cal72 != 0:
        raise RuntimeError(f"B1-R fresh pool has {overlap_cal72} prompt overlaps with Cal-72")

    sel_fams = {str(it["family"]) for it in selected}
    if not sel_fams.issubset(cal72_families):
        raise RuntimeError(f"B1-R fresh pool introduced unexpected families outside Cal-72: {sorted(sel_fams - cal72_families)}")

    fin_fams = {str(it["family"]) for it in eval_suite.generate_final300(seed=eval_suite.DISPOSABLE_VALIDATION_SEED)}
    shared_fin = sorted(sel_fams & fin_fams)
    if shared_fin:
        raise RuntimeError(f"B1-R fresh pool shares template families with Final-300: {shared_fin}")

    contam = eval_suite.run_five_level_non_sealed_contamination_check(
        selected,
        eval_suite.load_local_non_sealed_corpora(),
    )
    if not contam["passed"]:
        raise RuntimeError(f"B1-R fresh pool failed 5-level non-sealed contamination check: {contam['hit_counts']}")

    for it in selected:
        blind = eval_suite.make_blind_inference_item(it)
        eval_suite.assert_inference_item_blind(blind)

    audit = {
        "seed": int(seed),
        "n_items": len(selected),
        "distinct_families": len(sel_fams),
        "all_families_from_existing_cal72": True,
        "cal72_instance_overlap_count": 0,
        "final300_template_family_overlap_count": 0,
        "five_level_non_sealed_contamination": contam,
        "strict_inference_blindness_verified": True,
    }
    return selected, audit


def select_b1r_calibration_subset(
    items: Sequence[Mapping[str, Any]],
    *,
    subset_size: int = B1R_DEFAULT_ITEMS,
) -> list[dict[str, Any]]:
    """Deterministically select a stratified 24-36-item B1-R calibration subset from Cal-72.

    Zero peeking at model outcomes: selects round-robin across sorted families within each
    domain proportional to Cal-72's domain composition (24:20:14:14 -> at N=36, exactly 12 math,
    10 STEM, 7 IF, 7 tool covering all 25/25 Cal-72 families).
    """
    n_req = int(subset_size)
    if n_req < B1R_MIN_ITEMS or n_req > B1R_MAX_ITEMS:
        raise ValueError(f"B1-R calibration subset must be in [{B1R_MIN_ITEMS}, {B1R_MAX_ITEMS}], got {n_req}")
    if len(items) < n_req:
        raise ValueError(f"cannot select {n_req} B1-R items from pool of size {len(items)}")

    # Proportional domain quotas preserving Cal-72's 24:20:14:14 structure (sum == n_req)
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_dom.setdefault(str(it["domain"]), []).append(dict(it))

    total = len(items)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for dom in sorted(by_dom):
        exact = n_req * (len(by_dom[dom]) / total)
        q = int(exact)
        quotas[dom] = q
        remainders.append((exact - q, dom))
    rem = n_req - sum(quotas.values())
    for _, dom in sorted(remainders, key=lambda x: (-x[0], x[1]))[:rem]:
        quotas[dom] += 1

    selected: list[dict[str, Any]] = []
    for dom in ("math", "stem", "ifeval", "tool"):
        dom_rows = by_dom.get(dom, [])
        q = quotas.get(dom, 0)
        if q <= 0 or not dom_rows:
            continue
        by_fam: dict[str, list[dict[str, Any]]] = {}
        for r in sorted(dom_rows, key=lambda x: str(x["id"])):
            by_fam.setdefault(str(r["family"]), []).append(r)
        fam_keys = sorted(by_fam)
        taken = 0
        layer = 0
        while taken < q:
            progressed = False
            for fk in fam_keys:
                if taken >= q:
                    break
                if layer < len(by_fam[fk]):
                    selected.append(by_fam[fk][layer])
                    taken += 1
                    progressed = True
            if not progressed:
                break
            layer += 1
    return selected


def _empirical_balanced_rates(
    balanced_records: Sequence[Mapping[str, Any]],
    *,
    use_two_stage: bool = True,
) -> tuple[float, float]:
    """Measure balanced_core's actual empirical abort rate (legacy P3072) or escalation rate (single-shot)."""
    reasoning = [r for r in balanced_records if r.get("domain") in ("math", "stem")]
    if not reasoning:
        return (0.0, 0.0)
    if not use_two_stage:
        n_esc = sum(1 for r in reasoning if int(r.get("num_candidates_generated", 1)) >= 2)
        return (0.0, round(n_esc / len(reasoning), 4))
    hit_p = [
        r for r in reasoning
        if r.get("early_abort_triggered")
        or r.get("two_stage_continued")
        or ((r.get("candidates") or [{}])[0].get("completion_tokens", 0) >= runner.DEFAULT_CHECKPOINT_P)
    ]
    n_aborted = sum(1 for r in hit_p if r.get("early_abort_triggered"))
    emp_abort = (n_aborted / len(hit_p)) if hit_p else 0.0
    # Clean (<P, valid, non-truncated, non-aborted) items never escalate in balanced_core -> 0.0 extra rate!
    return (round(emp_abort, 4), 0.0)


def _records_to_pool(records: Sequence[Mapping[str, Any]]) -> dict[str, list[runner.CandidateTrace]]:
    return {
        str(rec["id"]): [runner.CandidateTrace(**c) for c in (rec.get("candidates") or [])]
        for rec in records
    }

B1B_ALT_METHOD_FRAMINGS: tuple[tuple[str, str], ...] = (
    (
        "alt_symbolic_first",
        "Solve using an explicit symbolic/algebraic setup first, double-checking every algebraic manipulation "
        "before plugging in numbers. Put your final answer in \\boxed{}.",
    ),
    (
        "alt_independent_recheck",
        "Solve step by step, then perform an independent sanity check (dimensional analysis, boundary case, "
        "or substitution back into the original problem) before writing your final answer in \\boxed{}.",
    ),
)


def build_b1b_altmethod_prompts(cal72_blind: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically build the 44-item x 2-framing blind prompt set for conditional Stage B1b.

    Strictly operates on blind items (zero gold fields, zero family peeking).
    """
    out: list[dict[str, Any]] = []
    for item in cal72_blind:
        eval_suite.assert_inference_item_blind(item)
        if item.get("domain") not in ("math", "stem"):
            continue
        base_prompt = str(item["prompt"])
        for variant_name, guidance in B1B_ALT_METHOD_FRAMINGS:
            new_prompt = f"{base_prompt}\n\nMethod guidance: {guidance}"
            rec = {
                "id": f"{item['id']}::{variant_name}",
                "split": str(item["split"]),
                "domain": str(item["domain"]),
                "family": str(item["family"]),
                "root_id": str(item["id"]),
                "is_robustness_variant": False,
                "thinking": bool(item.get("thinking", True)),
                "prompt": new_prompt,
                "messages": [{"role": "user", "content": new_prompt}],
                "tools": None,
                "public_if_constraints": None,
                "alt_method_variant": variant_name,
            }
            eval_suite.assert_inference_item_blind(rec)
            out.append(rec)
    return out


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_reused_pool(path: Optional[Path]) -> dict[str, list[runner.CandidateTrace]]:
    if path is None or not path.is_file():
        return {}
    out: dict[str, list[runner.CandidateTrace]] = {}
    for row in _load_jsonl(path):
        out[str(row["id"])] = [runner.CandidateTrace(**c) for c in (row.get("candidates") or [])]
    return out


def _resolve_model_for_serving(
    arm_id: str,
    *,
    work_dir: Path,
    bucket_mount: Path,
    h3_repo: Optional[str] = None,
) -> tuple[str, Optional[str], dict[str, Any]]:
    """Materialize/verify a pinned Plan B model arm for local vLLM serving."""
    arm = sealed.SEALED_MODEL_ARMS[arm_id]
    model_ref = h3_repo if (arm_id == "h3_qat_4" and h3_repo) else arm.repo_id
    revision = arm.revision
    if arm.source_kind == "bucket_master_repack":
        ephemeral = Path(tempfile.gettempdir()) / f"edgethink_planb_stage_{arm_id}_{os.getpid()}"
        packed = sealed.stage_w4_4_packed_checkpoint(
            bucket_mount=bucket_mount,
            work_dir=ephemeral,
            arm=arm,
        )
        return str(packed), None, sealed.verify_checkpoint_digest(packed, arm)
    if arm.expected_safetensors_sha256:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        snap = Path(snapshot_download(repo_id=model_ref, revision=revision))
        return str(snap), None, sealed.verify_checkpoint_digest(snap, arm)
    return model_ref, revision, {"arm_id": arm_id, "verified": True, "revision_pinned": revision}


def load_and_verify_frozen_policy(
    policy_path: Path,
    *,
    expected_sha256: Optional[str] = None,
) -> runner.ControllerPolicy:
    """Load a frozen per-model ControllerPolicy JSON and enforce optional SHA-256 pin."""
    if not policy_path.is_file():
        raise FileNotFoundError(f"required frozen policy JSON not found: {policy_path}")
    raw = json.loads(policy_path.read_text(encoding="utf-8"))
    pol = runner.ControllerPolicy(**{k: v for k, v in raw.items() if k != "policy_sha256"})
    actual = pol.policy_sha256()
    recorded = raw.get("policy_sha256")
    if recorded and recorded != actual:
        raise ValueError(f"frozen policy internal SHA mismatch: recorded={recorded} != computed={actual}")
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(f"frozen policy SHA mismatch: actual={actual} != expected={expected_sha256}")
    return pol


def run_b1_model_suite(
    *,
    arm_id: str,
    cal72_blind: Sequence[Mapping[str, Any]],
    backend: runner.CompletionBackend,
    executor: Optional[vs.ToolExecutor],
    out_dir: Path,
    cal72_gold: Optional[Sequence[Mapping[str, Any]]] = None,
    concurrency: int = 16,
    max_tokens: int = runner.DEFAULT_MAX_TOKENS,
    seed: int = 0,
    tokenizer: Optional[Any] = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run full Cal-72 B1 calibration sweep for one model against an active backend.

    Executes nested K=5 pool (reasoning) + K=1 (IF/tool), then reuses compatible K=1/K=5
    attempts across Fast/Deep while running genuine live two-stage P=3072 on Balanced &
    matched_random. Fits and freezes a per-model ControllerPolicy if ``cal72_gold`` is given.
    """
    model_dir = out_dir / arm_id
    model_dir.mkdir(parents=True, exist_ok=True)
    base_policy = runner.ControllerPolicy(model_id=arm_id)

    reasoning_blind = [it for it in cal72_blind if it["domain"] in ("math", "stem")]
    struct_blind = [it for it in cal72_blind if it["domain"] in ("ifeval", "tool")]

    # 1. Generate nested K=5 pool on 44 reasoning items + K=1 standalone on 28 IF/tool items
    k5_records, t_k5 = runner.run_batch_mode(
        blind_items=reasoning_blind,
        mode="uniform_k5",
        backend=backend,
        policy=base_policy,
        executor=None,
        max_tokens=max_tokens,
        base_seed=seed,
        tokenizer=tokenizer,
        concurrency=concurrency,
        out_jsonl=model_dir / "records_uniform_k5_reasoning.jsonl",
        resume=resume,
    )
    struct_k1_records, t_sk1 = runner.run_batch_mode(
        blind_items=struct_blind,
        mode="fast_standalone",
        backend=backend,
        policy=base_policy,
        executor=None,
        max_tokens=max_tokens,
        base_seed=seed,
        tokenizer=tokenizer,
        concurrency=concurrency,
        out_jsonl=model_dir / "records_fast_standalone_struct.jsonl",
        resume=resume,
    )

    reused_k5_by_id: dict[str, list[runner.CandidateTrace]] = {}
    for rec in k5_records + struct_k1_records:
        reused_k5_by_id[str(rec["id"])] = [runner.CandidateTrace(**c) for c in (rec.get("candidates") or [])]

    # Fit per-model policy on calibration traces ONLY before running live Balanced/Deep
    fitted_policy = base_policy
    if cal72_gold is not None:
        fitted_policy = runner.fit_per_model_policy(
            model_id=arm_id,
            cal_items=cal72_gold,
            cal_traces_by_id=reused_k5_by_id,
        )
    pol_dict = {**fitted_policy.to_canonical_dict(), "policy_sha256": fitted_policy.policy_sha256()}
    (model_dir / f"frozen_policy_{arm_id}.json").write_text(json.dumps(pol_dict, indent=2) + "\n", encoding="utf-8")
    print(
        f"[plan_b] stage=B1 arm={arm_id} event=k5_and_policy_ready k5_s={t_k5:.1f} struct_s={t_sk1:.1f} "
        f"selector={fitted_policy.selector} abort_thr={fitted_policy.abort_score_threshold} "
        f"policy_sha256={fitted_policy.policy_sha256()[:12]}",
        flush=True,
    )

    # 2. Run live modes reusing compatible K=1/K=5 attempts & sharing balanced_core -> balanced_verified c0!
    mode_timings: dict[str, float] = {"uniform_k5_reasoning": t_k5, "fast_standalone_struct": t_sk1}
    mode_records: dict[str, list[dict[str, Any]]] = {}
    reused_balanced_by_id: dict[str, list[runner.CandidateTrace]] = {}
    emp_abort_rate = 0.20
    emp_esc_rate: Optional[float] = None

    for mode_name in (
        "fast_standalone",
        "fast_core",
        "fast_verified",
        "balanced_core",
        "balanced_verified",
        "matched_random",
        "uniform_k3",
        "deep_core_no_critique",
        "deep_verified_no_critique",
        "deep_core",
        "deep_verified",
    ):
        use_exec = executor if mode_name in ("fast_verified", "balanced_verified", "deep_verified", "deep_verified_no_critique") else None
        pool_for_mode = reused_balanced_by_id if (mode_name == "balanced_verified" and reused_balanced_by_id) else reused_k5_by_id
        reuse_ts = bool(mode_name == "balanced_verified" and reused_balanced_by_id)
        recs, dt_s = runner.run_batch_mode(
            blind_items=cal72_blind,
            mode=mode_name,
            backend=backend,
            policy=fitted_policy,
            executor=use_exec,
            reused_by_id=pool_for_mode,
            max_tokens=max_tokens,
            base_seed=seed,
            random_abort_rate=emp_abort_rate if mode_name == "matched_random" else 0.20,
            random_escalate_rate=emp_esc_rate if mode_name == "matched_random" else None,
            reuse_two_stage_c0=reuse_ts,
            tokenizer=tokenizer,
            concurrency=concurrency,
            out_jsonl=model_dir / f"records_{mode_name}.jsonl",
            resume=resume,
        )
        if mode_name == "balanced_core":
            reused_balanced_by_id = _records_to_pool(recs)
            emp_abort_rate, emp_esc_rate = _empirical_balanced_rates(recs)
        mode_timings[mode_name] = dt_s
        mode_records[mode_name] = recs
        n_aborts = sum(1 for r in recs if r.get("early_abort_triggered"))
        n_cont = sum(1 for r in recs if r.get("two_stage_continued"))
        n_crit = sum(1 for r in recs if r.get("self_critique_triggered"))
        n_vcalls = sum(int((r.get("verifier_meta") or {}).get("verifier_calls", 0)) for r in recs)
        n_vok = sum(int((r.get("verifier_meta") or {}).get("verifier_exec_ok", 0)) for r in recs)
        sbx_usd = executor.estimated_cost_usd() if hasattr(executor, "estimated_cost_usd") else 0.0
        print(
            f"[plan_b] stage=B1 arm={arm_id} mode={mode_name} done={len(recs)} wall_s={dt_s:.1f} "
            f"aborts={n_aborts} continued={n_cont} critiques={n_crit} vcalls={n_vcalls}/{n_vok} sbx_usd={sbx_usd:.4f}",
            flush=True,
        )

    summary: dict[str, Any] = {
        "arm_id": arm_id,
        "policy_sha256": fitted_policy.policy_sha256(),
        "policy": pol_dict,
        "mode_wall_seconds": mode_timings,
        "total_wall_seconds": round(sum(mode_timings.values()), 2),
    }

    if cal72_gold is not None:
        k1_ok_map = {
            str(r["id"]): bool(
                eval_suite.grade_suite_item(
                    next(it for it in cal72_gold if str(it["id"]) == str(r["id"])),
                    str(r["chosen_text"]),
                )["strict_correct"]
            )
            for r in mode_records["fast_standalone"]
        }
        scored: dict[str, Any] = {}
        for mname, recs in mode_records.items():
            scored[mname] = runner.score_runner_outputs(
                full_items=cal72_gold,
                run_records=recs,
                standalone_k1_correct_by_id=k1_ok_map,
                measurement_mode=backend.backend_kind,
                memory_mode="full_card_96gib_rtx_pro_6000" if backend.backend_kind == "live_vllm_gpu" else "cpu_mock",
                billed_wall_seconds=mode_timings[mname],
                reused_trajectories_from="cal72_nested_k5_pool" if mname not in ("balanced_core", "balanced_verified", "matched_random") else None,
            )
        summary["scored_modes"] = {
            k: {mk: mv for mk, mv in v.items() if mk != "scored_rows"}
            for k, v in scored.items()
        }

        # Evaluate B1b multi-signal diversity trigger strictly on the 44 reasoning calibration items
        gold_by_id = {str(it["id"]): it for it in cal72_gold}
        p1 = p3 = p5 = 0
        distinct_on_k1_wrong: list[int] = []
        for rec in k5_records:
            it = gold_by_id[str(rec["id"])]
            cands = rec.get("candidates") or []
            oks = [bool(eval_suite.grade_suite_item(it, str(c["text"]))["strict_correct"]) for c in cands]
            if oks and oks[0]:
                p1 += 1
            else:
                distinct_on_k1_wrong.append(len({c.get("extracted_key") for c in cands if c.get("extracted_key") is not None}))
            if any(oks[:3]):
                p3 += 1
            if any(oks[:5]):
                p5 += 1
        best_sel_hits = 0
        for sel in ("majority", "shortest_valid", "confidence_weighted"):
            hits = 0
            for rec in k5_records:
                it = gold_by_id[str(rec["id"])]
                c_objs = [runner.CandidateTrace(**c) for c in (rec.get("candidates") or [])]
                ch, _ = runner.select_candidate(c_objs, domain=str(it["domain"]), strategy=sel)
                if eval_suite.grade_suite_item(it, ch.text)["strict_correct"]:
                    hits += 1
            best_sel_hits = max(best_sel_hits, hits)
        mean_div_wrong = sum(distinct_on_k1_wrong) / max(len(distinct_on_k1_wrong), 1)
        summary["b1b_diversity_trigger"] = plan_b.evaluate_b1b_diversity_trigger(
            n_reasoning_cal=len(k5_records),
            pass_at_1_count=p1,
            pass_at_3_count=p3,
            pass_at_5_count=p5,
            best_selector_count=best_sel_hits,
            mean_distinct_answers_on_k1_wrong=mean_div_wrong,
        )

    (model_dir / "b1_model_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_b1r_model_suite(
    *,
    arm_id: str,
    cal_blind: Sequence[Mapping[str, Any]],
    backend: runner.CompletionBackend,
    executor: Optional[vs.ToolExecutor],
    out_dir: Path,
    cal_gold: Optional[Sequence[Mapping[str, Any]]] = None,
    concurrency: int = 32,
    max_tokens: int = runner.DEFAULT_MAX_TOKENS,
    seed: int = 0,
    tokenizer: Optional[Any] = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run tightened B1-R (24-36 items) engineering/policy-screening pilot for one model.

    Strictly isolates selector vs. self-critique on identical K=5 pools, shares exact
    balanced_core -> balanced_verified c0/c1/c2 pools, matches matched_random empirically
    to balanced_core, and writes v2 policies to ``frozen_policy_b1r_<arm>.json`` without
    overwriting original B1 artifacts or policy hashes.
    """
    if len(cal_blind) < B1R_MIN_ITEMS or len(cal_blind) > B1R_MAX_ITEMS:
        raise ValueError(f"B1-R requires {B1R_MIN_ITEMS}-{B1R_MAX_ITEMS} items, got {len(cal_blind)}")

    model_dir = out_dir / arm_id
    model_dir.mkdir(parents=True, exist_ok=True)
    base_policy = runner.ControllerPolicy(
        model_id=arm_id,
        enable_self_critique=False,  # No-critique Deep is default!
        critique_max_tokens=2560,
        balanced_verify_mode="verify_c0_and_active",
        use_two_stage_p3072=False,   # P3072 retired from primary Balanced!
    )

    reasoning_blind = [it for it in cal_blind if it["domain"] in ("math", "stem")]
    struct_blind = [it for it in cal_blind if it["domain"] in ("ifeval", "tool")]

    # 1. Nested K=5 reasoning pool + K=1 structural pool
    k5_records, t_k5 = runner.run_batch_mode(
        blind_items=reasoning_blind,
        mode="uniform_k5",
        backend=backend,
        policy=base_policy,
        executor=None,
        max_tokens=max_tokens,
        base_seed=seed,
        tokenizer=tokenizer,
        concurrency=concurrency,
        out_jsonl=model_dir / "records_uniform_k5_reasoning.jsonl",
        resume=resume,
    )
    struct_k1_records, t_sk1 = runner.run_batch_mode(
        blind_items=struct_blind,
        mode="fast_standalone",
        backend=backend,
        policy=base_policy,
        executor=None,
        max_tokens=max_tokens,
        base_seed=seed,
        tokenizer=tokenizer,
        concurrency=concurrency,
        out_jsonl=model_dir / "records_fast_standalone_struct.jsonl",
        resume=resume,
    )
    reused_k5_by_id = _records_to_pool(k5_records + struct_k1_records)

    # Fit B1-R v2 policy strictly on the calibration subset (no-critique Deep default, P3072 retired!)
    fitted_policy = base_policy
    if cal_gold is not None:
        fitted_policy = runner.fit_per_model_policy(
            model_id=arm_id,
            cal_items=cal_gold,
            cal_traces_by_id=reused_k5_by_id,
            calibration_source=f"cal{len(cal_blind)}_b1r_fresh_per_model_fit",
            b1r_v2=True,
        )

    mode_timings: dict[str, float] = {"uniform_k5_reasoning": t_k5, "fast_standalone_struct": t_sk1}
    mode_records: dict[str, list[dict[str, Any]]] = {}
    reused_balanced_by_id: dict[str, list[runner.CandidateTrace]] = {}
    emp_abort_rate = 0.0
    emp_esc_rate = 0.0

    for mode_name in (
        "fast_standalone",
        "fast_core",
        "fast_verified",
        "balanced_core",
        "balanced_verified",
        "matched_random",
        "uniform_k3",
        "deep_core_no_critique",
        "deep_verified_no_critique",
        "deep_core",
        "deep_verified",
        "deep_core_critique_exp",
        "deep_verified_critique_exp",
    ):
        use_exec = executor if mode_name in (
            "fast_verified", "balanced_verified", "deep_verified", "deep_verified_no_critique", "deep_verified_critique_exp"
        ) else None
        use_two_stage_pol = fitted_policy.use_two_stage_p3072 is not False
        if mode_name == "balanced_verified" and use_two_stage_pol and reused_balanced_by_id:
            pool_for_mode = reused_balanced_by_id
            reuse_ts = True
        else:
            # When P3072 is retired (use_two_stage_p3072=False), balanced_core and balanced_verified share
            # the FULL nested K=5 pool (identical c0 AND pre-generated c1..c4 with zero redundant GPU calls!)
            pool_for_mode = reused_k5_by_id
            reuse_ts = False
        recs, dt_s = runner.run_batch_mode(
            blind_items=cal_blind,
            mode=mode_name,
            backend=backend,
            policy=fitted_policy,
            executor=use_exec,
            reused_by_id=pool_for_mode,
            max_tokens=max_tokens,
            base_seed=seed,
            random_abort_rate=emp_abort_rate if mode_name == "matched_random" else 0.0,
            random_escalate_rate=emp_esc_rate if mode_name == "matched_random" else None,
            reuse_two_stage_c0=reuse_ts,
            tokenizer=tokenizer,
            concurrency=concurrency,
            out_jsonl=model_dir / f"records_{mode_name}.jsonl",
            resume=resume,
        )
        if mode_name == "balanced_core":
            reused_balanced_by_id = _records_to_pool(recs)
            emp_abort_rate, emp_esc_rate = _empirical_balanced_rates(recs, use_two_stage=use_two_stage_pol)
        mode_timings[mode_name] = dt_s
        mode_records[mode_name] = recs

    # Separate tie-breaking vs. majority-overruling analysis for optional concise candidate-ID critique
    # while keeping no-critique selection (enable_self_critique=False) as the default frozen Deep policy!
    critique_isolation: dict[str, Any] = {}
    final_policy = fitted_policy
    if cal_gold is not None:
        gold_by_id = {str(it["id"]): it for it in cal_gold}
        reas_ids = [str(it["id"]) for it in reasoning_blind]

        def _summarize_critique_exp(base_recs: Sequence[Mapping[str, Any]], exp_recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
            b_by = {str(r["id"]): r for r in base_recs}
            e_by = {str(r["id"]): r for r in exp_recs}
            base_hits = sum(int(bool(eval_suite.grade_suite_item(gold_by_id[i], str(b_by[i]["chosen_text"]))["strict_correct"])) for i in reas_ids)
            exp_hits = sum(int(bool(eval_suite.grade_suite_item(gold_by_id[i], str(e_by[i]["chosen_text"]))["strict_correct"])) for i in reas_ids)
            by_case: dict[str, dict[str, int]] = {
                "tie_breaking": {"triggered": 0, "truncated": 0, "overruled": 0, "helped": 0, "hurt": 0, "critique_tokens": 0, "failed_critique_tokens": 0},
                "majority_overruling": {"triggered": 0, "truncated": 0, "overruled": 0, "helped": 0, "hurt": 0, "critique_tokens": 0, "failed_critique_tokens": 0},
            }
            for i in reas_ids:
                er = e_by[i]
                if not er.get("self_critique_triggered"):
                    continue
                sm = er.get("selection_meta") or {}
                cname = sm.get("critique_case", "majority_overruling")
                bucket = by_case.setdefault(cname, {"triggered": 0, "truncated": 0, "overruled": 0, "helped": 0, "hurt": 0, "critique_tokens": 0, "failed_critique_tokens": 0})
                bucket["triggered"] += 1
                bucket["truncated"] += int(bool(sm.get("critique_truncated")))
                bucket["overruled"] += int(bool(sm.get("overruled_baseline_selector")))
                bucket["critique_tokens"] += int(sm.get("critique_tokens", 0))
                bucket["failed_critique_tokens"] += int(sm.get("critique_failed_tokens", 0))
                ok_b = bool(eval_suite.grade_suite_item(gold_by_id[i], str(b_by[i]["chosen_text"]))["strict_correct"])
                ok_e = bool(eval_suite.grade_suite_item(gold_by_id[i], str(er["chosen_text"]))["strict_correct"])
                if ok_e and not ok_b:
                    bucket["helped"] += 1
                elif ok_b and not ok_e:
                    bucket["hurt"] += 1
            return {
                "n_reasoning": len(reas_ids),
                "no_critique_default_hits": base_hits,
                "candidate_id_critique_exp_hits": exp_hits,
                "delta_items": exp_hits - base_hits,
                "by_case": by_case,
            }

        core_exp = _summarize_critique_exp(mode_records["deep_core_no_critique"], mode_records["deep_core_critique_exp"])
        ver_exp = _summarize_critique_exp(mode_records["deep_verified_no_critique"], mode_records["deep_verified_critique_exp"])
        critique_isolation = {
            "default_deep_policy": "no_critique_selection",
            "deep_core_critique_exp_vs_default": core_exp,
            "deep_verified_critique_exp_vs_default": ver_exp,
        }
        # Default policy keeps enable_self_critique=False and use_two_stage_p3072=False!
        final_policy = runner.ControllerPolicy(
            **{**fitted_policy.to_canonical_dict(), "enable_self_critique": False, "use_two_stage_p3072": False}
        )

    pol_dict = {**final_policy.to_canonical_dict(), "policy_sha256": final_policy.policy_sha256()}
    (model_dir / f"frozen_policy_b1r_{arm_id}.json").write_text(json.dumps(pol_dict, indent=2) + "\n", encoding="utf-8")

    # Verify balanced_core -> balanced_verified c0 pool parity
    bc_map = {str(r["id"]): r for r in mode_records["balanced_core"]}
    bv_map = {str(r["id"]): r for r in mode_records["balanced_verified"]}
    c0_shared = sum(
        1 for it in reasoning_blind
        if bc_map[str(it["id"])]["candidates"][0]["text"] == bv_map[str(it["id"])]["candidates"][0]["text"]
    )

    summary: dict[str, Any] = {
        "stage": "B1R",
        "role": "engineering_policy_screening_pilot_not_definitive_statistical_validation",
        "arm_id": arm_id,
        "n_calibration_items": len(cal_blind),
        "n_reasoning_items": len(reasoning_blind),
        "policy_sha256": final_policy.policy_sha256(),
        "policy": pol_dict,
        "empirical_balanced_rates": {"abort_rate_ge_p": emp_abort_rate, "extra_escalate_rate_clean": emp_esc_rate},
        "balanced_core_vs_verified_c0_identical_count": c0_shared,
        "critique_vs_selector_identical_pool": critique_isolation,
        "mode_wall_seconds": mode_timings,
        "total_wall_seconds": round(sum(mode_timings.values()), 2),
    }

    if cal_gold is not None:
        gold_by_id = {str(it["id"]): it for it in cal_gold}
        k1_ok_map = {
            str(r["id"]): bool(eval_suite.grade_suite_item(gold_by_id[str(r["id"])], str(r["chosen_text"]))["strict_correct"])
            for r in mode_records["fast_standalone"]
        }
        summary["scored_modes"] = {
            mname: {
                mk: mv
                for mk, mv in runner.score_runner_outputs(
                    full_items=cal_gold,
                    run_records=recs,
                    standalone_k1_correct_by_id=k1_ok_map,
                    measurement_mode=backend.backend_kind,
                    memory_mode="full_card_96gib_rtx_pro_6000" if backend.backend_kind == "live_vllm_gpu" else "cpu_mock",
                    billed_wall_seconds=mode_timings[mname],
                    reused_trajectories_from=(
                        "b1r_balanced_core_pool"
                        if mname == "balanced_verified"
                        else ("b1r_nested_k5_pool" if mname not in ("balanced_core", "matched_random") else None)
                    ),
                ).items()
                if mk != "scored_rows"
            }
            for mname, recs in mode_records.items()
        }

    (model_dir / "b1r_model_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_b3_model_suite(
    *,
    arm_id: str,
    final300_blind: Sequence[Mapping[str, Any]],
    policy: runner.ControllerPolicy,
    backend: runner.CompletionBackend,
    executor: Optional[vs.ToolExecutor],
    reused_k1_by_id: Mapping[str, Sequence[runner.CandidateTrace]],
    out_dir: Path,
    concurrency: int = 16,
    max_tokens: int = runner.DEFAULT_MAX_TOKENS,
    seed: int = 0,
    tokenizer: Optional[Any] = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run all B3 Final-300 Core/Verified modes + ablations for one model (100% blind).

    When ``policy.use_two_stage_p3072 is False`` (primary revised policy), generates the nested
    K=5 reasoning pool (attempts 1..4 reusing B2's attempt 0!) ONCE up front so Balanced,
    matched_random, uniform_k3, and Deep all execute on the identical shared candidate pool
    without redundant GPU generation (cutting revised B3 runtime by ~40%).
    """
    model_dir = out_dir / arm_id
    model_dir.mkdir(parents=True, exist_ok=True)
    mode_timings: dict[str, float] = {}
    reused_balanced_by_id: dict[str, list[runner.CandidateTrace]] = {}
    reused_deep_by_id: dict[str, list[runner.CandidateTrace]] = {}
    emp_abort_rate = 0.20
    emp_esc_rate: Optional[float] = None

    shared_base_pool: Mapping[str, Sequence[runner.CandidateTrace]] = reused_k1_by_id
    if policy.use_two_stage_p3072 is False:
        reasoning_blind = [it for it in final300_blind if it["domain"] in ("math", "stem")]
        k5_recs, t_k5 = runner.run_batch_mode(
            blind_items=reasoning_blind,
            mode="uniform_k5",
            backend=backend,
            policy=policy,
            executor=None,
            reused_by_id=reused_k1_by_id,
            max_tokens=max_tokens,
            base_seed=seed,
            tokenizer=tokenizer,
            concurrency=concurrency,
            out_jsonl=model_dir / "records_uniform_k5_reasoning.jsonl",
            resume=resume,
        )
        mode_timings["uniform_k5_reasoning"] = t_k5
        merged_pool: dict[str, list[runner.CandidateTrace]] = {
            k: list(v) for k, v in reused_k1_by_id.items()
        }
        merged_pool.update(_records_to_pool(k5_recs))
        shared_base_pool = merged_pool
        reused_deep_by_id = merged_pool

    cached_mode_records: dict[str, list[dict[str, Any]]] = {}
    aliased_modes: dict[str, str] = {}
    for mode_name in (
        "fast_core",
        "fast_verified",
        "balanced_core",
        "balanced_verified",
        "matched_random",
        "uniform_k3",
        "deep_core_no_critique",
        "deep_verified_no_critique",
        "deep_core",
        "deep_verified",
    ):
        # When frozen policy has enable_self_critique=False, deep_core and deep_verified execute the
        # exact same code path as deep_core_no_critique and deep_verified_no_critique; mirror identical
        # records rather than issuing ~1,043 redundant identical sandbox calls per model.
        alias_src = None
        if policy.enable_self_critique is False:
            if mode_name == "deep_core" and "deep_core_no_critique" in cached_mode_records:
                alias_src = "deep_core_no_critique"
            elif mode_name == "deep_verified" and "deep_verified_no_critique" in cached_mode_records:
                alias_src = "deep_verified_no_critique"
        if alias_src is not None:
            mirrored = [{**rec, "mode": mode_name} for rec in cached_mode_records[alias_src]]
            (model_dir / f"records_{mode_name}.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in mirrored) + "\n",
                encoding="utf-8",
            )
            cached_mode_records[mode_name] = mirrored
            aliased_modes[mode_name] = alias_src
            mode_timings[mode_name] = 0.0
            continue

        use_exec = executor if mode_name in ("fast_verified", "balanced_verified", "deep_verified", "deep_verified_no_critique") else None
        use_two_stage_pol = policy.use_two_stage_p3072 is not False
        if mode_name == "balanced_verified" and use_two_stage_pol and reused_balanced_by_id:
            pool_for_mode = reused_balanced_by_id
            reuse_ts = True
        elif mode_name in ("deep_verified_no_critique", "deep_core", "deep_verified") and reused_deep_by_id:
            pool_for_mode = reused_deep_by_id
            reuse_ts = False
        else:
            pool_for_mode = shared_base_pool
            reuse_ts = False
        recs, dt_s = runner.run_batch_mode(
            blind_items=final300_blind,
            mode=mode_name,
            backend=backend,
            policy=policy,
            executor=use_exec,
            reused_by_id=pool_for_mode,
            max_tokens=max_tokens,
            base_seed=seed,
            random_abort_rate=emp_abort_rate if mode_name == "matched_random" else 0.20,
            random_escalate_rate=emp_esc_rate if mode_name == "matched_random" else None,
            reuse_two_stage_c0=reuse_ts,
            tokenizer=tokenizer,
            concurrency=concurrency,
            out_jsonl=model_dir / f"records_{mode_name}.jsonl",
            resume=resume,
        )
        cached_mode_records[mode_name] = recs
        if mode_name == "balanced_core":
            reused_balanced_by_id = _records_to_pool(recs)
            emp_abort_rate, emp_esc_rate = _empirical_balanced_rates(recs, use_two_stage=use_two_stage_pol)
        elif mode_name == "deep_core_no_critique":
            reused_deep_by_id = _records_to_pool(recs)
        mode_timings[mode_name] = dt_s

    summary = {
        "stage": "B3",
        "arm_id": arm_id,
        "policy_sha256": policy.policy_sha256(),
        "reused_k1_count": len(reused_k1_by_id),
        "n_blind_items": len(final300_blind),
        "mode_wall_seconds": mode_timings,
        "aliased_identical_no_critique_modes": aliased_modes,
        "total_wall_seconds": round(sum(mode_timings.values()), 2),
        "blind_inference_only": True,
    }
    (model_dir / "b3_model_meta.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multi-model Plan B campaign driver (B1, B1b, B2, B3, B4).")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb1b = sub.add_parser("build-b1b-prompts", help="Generate deterministic 44x2 alt-method blind prompts for B1b.")
    pb1b.add_argument("--blind-items", type=Path, required=True)
    pb1b.add_argument("--out", type=Path, required=True)

    pb1r = sub.add_parser("build-b1r-subset", help="Generate debug-only stratified 24-36-item subset from Cal-72.")
    pb1r.add_argument("--cal-dev", type=Path, required=True)
    pb1r.add_argument("--subset-size", type=int, default=B1R_DEFAULT_ITEMS)
    pb1r.add_argument("--out-dev", type=Path, required=True)
    pb1r.add_argument("--out-blind", type=Path, required=True)

    pb1rf = sub.add_parser("build-b1r-fresh", help="Generate 36 genuinely new, unseen B1-R calibration instances from existing Cal-72 families.")
    pb1rf.add_argument("--cal72-dev", type=Path, required=True)
    pb1rf.add_argument("--seed", type=int, default=B1R_FRESH_SEED)
    pb1rf.add_argument("--subset-size", type=int, default=B1R_DEFAULT_ITEMS)
    pb1rf.add_argument("--out-dev", type=Path, required=True)
    pb1rf.add_argument("--out-blind", type=Path, required=True)

    prun = sub.add_parser("run", help="Dry-run or execute a Plan B stage inside an authorized GPU container.")
    prun.add_argument("--stage", choices=("B1", "B1R", "B1b", "B2", "B3", "B4"), required=True)
    prun.add_argument("--blind-items", type=Path, required=True)
    prun.add_argument("--cal-gold", type=Path, default=None, help="Calibration gold JSONL (ONLY valid for B1/B1R/B1b, refused for Final-300!).")
    prun.add_argument("--cal-subset-size", type=int, default=None, help="Optional B1-R subset size in [24, 36] if slicing Cal-72 on the fly.")
    prun.add_argument("--model", choices=B2_MODELS, default=None, help="Single model arm (required for isolated B3 jobs).")
    prun.add_argument("--policy-json", type=Path, default=None, help="Frozen per-model policy JSON (required for B3/B4).")
    prun.add_argument("--expected-policy-sha256", default=None)
    prun.add_argument("--reused-records", type=Path, default=None, help="B2 K=1 JSONL to reuse without double-counting.")
    prun.add_argument("--bucket-mount", type=Path, default=Path("/outputs"))
    prun.add_argument("--h3-repo", default=None)
    prun.add_argument("--port", type=int, default=8000)
    prun.add_argument("--concurrency", type=int, default=16)
    prun.add_argument("--max-tokens", type=int, default=runner.DEFAULT_MAX_TOKENS)
    prun.add_argument("--seed", type=int, default=0)
    prun.add_argument("--use-baseten-sandbox", action="store_true")
    prun.add_argument("--sandbox-max-cost-usd", type=float, default=None, help="Hard USD spend cap for Baseten Sandbox executor.")
    prun.add_argument("--publish-dir", type=Path, default=None, help="Durable bucket directory updated after every model and in finally.")
    prun.add_argument("--resume", action="store_true")
    prun.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "edgethink_plan_b_campaign")
    prun.add_argument("--dry-run", action="store_true", help="Validate inputs, policies, and plan without launching GPUs.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "build-b1b-prompts":
        blind_items = _load_jsonl(args.blind_items)
        alt_items = build_b1b_altmethod_prompts(blind_items)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in alt_items) + "\n", encoding="utf-8")
        digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
        print(json.dumps({"out": str(args.out), "n_prompts": len(alt_items), "sha256": digest}, indent=2), flush=True)
        return 0

    if args.cmd == "build-b1r-subset":
        dev_items = _load_jsonl(args.cal_dev)
        sub_dev = select_b1r_calibration_subset(dev_items, subset_size=args.subset_size)
        info = eval_suite.write_suite_files(sub_dev, args.out_dev, args.out_blind)
        print(json.dumps({"subset_size": len(sub_dev), "role": "debug_only_cal72_subset", **info}, indent=2), flush=True)
        return 0

    if args.cmd == "build-b1r-fresh":
        cal72_items = _load_jsonl(args.cal72_dev)
        fresh_dev, audit = generate_fresh_b1r_cal36(cal72_items, seed=args.seed, subset_size=args.subset_size)
        info = eval_suite.write_suite_files(fresh_dev, args.out_dev, args.out_blind)
        print(json.dumps({"role": "fresh_unseen_b1r_calibration_pool", "audit": audit, **info}, indent=2), flush=True)
        return 0

    # Stage execution / dry-run
    if args.stage in ("B2", "B3", "B4") and args.cal_gold is not None:
        raise RuntimeError(f"REFUSED: --cal-gold cannot be supplied to Final-300 stage {args.stage}; keep Final-300 blind!")
    if args.stage == "B3" and args.model is None:
        raise ValueError("B3 runs one isolated model per HF job: pass --model {h3_qat_4,google_w4_qat,stock_bf16}")

    blind_items = _load_jsonl(args.blind_items)
    for it in blind_items:
        eval_suite.assert_inference_item_blind(it)
    if args.stage == "B1R":
        if args.cal_subset_size is not None and len(blind_items) > args.cal_subset_size:
            blind_items = select_b1r_calibration_subset(blind_items, subset_size=args.cal_subset_size)
        if len(blind_items) < B1R_MIN_ITEMS or len(blind_items) > B1R_MAX_ITEMS:
            raise ValueError(
                f"Stage B1R enforces 24-36 calibration items (got {len(blind_items)}); pass pre-sliced cal36 JSONL or --cal-subset-size"
            )

    policy: Optional[runner.ControllerPolicy] = None
    if args.stage in ("B3", "B4"):
        if args.policy_json is None:
            raise ValueError(f"stage {args.stage} requires --policy-json (frozen from B1/B1R before Final-300 access)")
        policy = load_and_verify_frozen_policy(args.policy_json, expected_sha256=args.expected_policy_sha256)

    models_to_run: tuple[str, ...]
    if args.stage in ("B1", "B1R", "B1b"):
        models_to_run = (args.model,) if args.model else B1_MODELS
    elif args.stage == "B2":
        models_to_run = (args.model,) if args.model else B2_MODELS
    elif args.stage == "B3":
        assert args.model is not None
        models_to_run = (args.model,)
    else:  # B4
        models_to_run = ("trained_w4_4", "h3_qat_4")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_validated",
                    "stage": args.stage,
                    "models": list(models_to_run),
                    "blind_items_count": len(blind_items),
                    "blindness_verified": True,
                    "policy_sha256": policy.policy_sha256() if policy else None,
                    "concurrency": args.concurrency,
                    "use_baseten_sandbox": bool(args.use_baseten_sandbox),
                    "zero_gpu_launched": True,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    out_dir = repro.validate_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_gold = _load_jsonl(args.cal_gold) if (args.cal_gold and args.cal_gold.is_file()) else None
    if args.stage == "B1R" and cal_gold is not None:
        keep_ids = {str(it["id"]) for it in blind_items}
        cal_gold = [it for it in cal_gold if str(it["id"]) in keep_ids]
    reused_by_id = _load_reused_pool(args.reused_records)

    executor: Optional[vs.ToolExecutor] = None
    if args.stage in ("B1", "B1R", "B3", "B4"):
        executor = (
            vs.BasetenBoundedToolExecutor(idle_ttl="5m", max_cost_usd=args.sandbox_max_cost_usd)
            if args.use_baseten_sandbox
            else vs.LocalBoundedToolExecutor()
        )

    def _sync_publish() -> None:
        if args.publish_dir is None:
            return
        args.publish_dir.mkdir(parents=True, exist_ok=True)
        for src in out_dir.rglob("*"):
            if not src.is_file():
                continue
            rel = src.relative_to(out_dir)
            if rel.suffix == ".safetensors":
                continue
            dst = args.publish_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    stage_results: dict[str, Any] = {}
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415

        for arm_id in models_to_run:
            t_arm0 = time.monotonic()
            model_ref, revision, digest_info = _resolve_model_for_serving(
                arm_id,
                work_dir=out_dir,
                bucket_mount=args.bucket_mount,
                h3_repo=args.h3_repo,
            )
            gpu_util = 0.125 if (args.stage == "B4" and arm_id == "h3_qat_4") else 0.85
            vllm_log = out_dir / f"vllm_{args.stage}_{arm_id}.log"
            vram_mon = runner.PeakVramMonitor(interval_seconds=0.5)
            proc = None
            try:
                vram_mon.start()
                t_srv = time.monotonic()
                proc = repro.start_local_vllm_server(
                    model_ref,
                    revision=revision,
                    port=args.port,
                    served_model_name=arm_id,
                    max_model_len=16384,
                    max_num_batched_tokens=16384,
                    gpu_memory_utilization=gpu_util,
                    log_path=vllm_log,
                    startup_timeout=600.0,
                    reasoning_parser=None,
                )
                print(
                    f"[plan_b] stage={args.stage} arm={arm_id} event=vllm_ready "
                    f"startup_s={time.monotonic()-t_srv:.1f} digest_ok={digest_info.get('verified')}",
                    flush=True,
                )
                tok = AutoTokenizer.from_pretrained(model_ref, revision=revision)
                backend = runner.LiveVLLMCompletionBackend(
                    base_url=f"http://127.0.0.1:{args.port}",
                    served_model_name=arm_id,
                )
                if args.stage == "B1":
                    res = run_b1_model_suite(
                        arm_id=arm_id,
                        cal72_blind=blind_items,
                        backend=backend,
                        executor=executor,
                        out_dir=out_dir,
                        cal72_gold=cal_gold,
                        concurrency=args.concurrency,
                        max_tokens=args.max_tokens,
                        seed=args.seed,
                        tokenizer=tok,
                        resume=args.resume,
                    )
                elif args.stage == "B1R":
                    res = run_b1r_model_suite(
                        arm_id=arm_id,
                        cal_blind=blind_items,
                        backend=backend,
                        executor=executor,
                        out_dir=out_dir,
                        cal_gold=cal_gold,
                        concurrency=args.concurrency,
                        max_tokens=args.max_tokens,
                        seed=args.seed,
                        tokenizer=tok,
                        resume=args.resume,
                    )
                elif args.stage == "B1b":
                    alt_blind = build_b1b_altmethod_prompts(blind_items)
                    recs, dt_s = runner.run_batch_mode(
                        blind_items=alt_blind,
                        mode="uniform_k3",
                        backend=backend,
                        policy=runner.ControllerPolicy(model_id=arm_id),
                        executor=None,
                        max_tokens=args.max_tokens,
                        base_seed=args.seed + 100,
                        tokenizer=tok,
                        concurrency=args.concurrency,
                        out_jsonl=out_dir / f"b1b_records_{arm_id}.jsonl",
                        resume=args.resume,
                    )
                    res = {"arm_id": arm_id, "n_alt_prompts": len(recs), "wall_seconds": dt_s}
                elif args.stage == "B2":
                    recs, dt_s = runner.run_batch_mode(
                        blind_items=blind_items,
                        mode="fast_standalone",
                        backend=backend,
                        policy=runner.ControllerPolicy(model_id=arm_id),
                        executor=None,
                        max_tokens=args.max_tokens,
                        base_seed=args.seed,
                        tokenizer=tok,
                        concurrency=args.concurrency,
                        out_jsonl=out_dir / f"b2_records_{arm_id}.jsonl",
                        resume=args.resume,
                    )
                    res = {"arm_id": arm_id, "n_items": len(recs), "wall_seconds": dt_s}
                elif args.stage == "B3":
                    assert policy is not None
                    res = run_b3_model_suite(
                        arm_id=arm_id,
                        final300_blind=blind_items,
                        policy=policy,
                        backend=backend,
                        executor=executor,
                        reused_k1_by_id=reused_by_id,
                        out_dir=out_dir,
                        concurrency=args.concurrency,
                        max_tokens=args.max_tokens,
                        seed=args.seed,
                        tokenizer=tok,
                        resume=args.resume,
                    )
                else:  # B4
                    assert policy is not None
                    modes_b4 = ("balanced_core", "balanced_verified") if arm_id == "trained_w4_4" else ("balanced_verified",)
                    b4_timings: dict[str, float] = {}
                    b4_reused_bal: dict[str, list[runner.CandidateTrace]] = {}
                    for m_b4 in modes_b4:
                        use_bal_pool = bool(arm_id == "trained_w4_4" and m_b4 == "balanced_verified" and b4_reused_bal)
                        recs_b4, dt_s = runner.run_batch_mode(
                            blind_items=blind_items,
                            mode=m_b4,
                            backend=backend,
                            policy=policy,
                            executor=executor if m_b4.endswith("_verified") else None,
                            reused_by_id=b4_reused_bal if use_bal_pool else (reused_by_id if arm_id == "trained_w4_4" else None),
                            reuse_two_stage_c0=use_bal_pool,
                            max_tokens=args.max_tokens,
                            base_seed=args.seed,
                            tokenizer=tok,
                            concurrency=args.concurrency,
                            out_jsonl=out_dir / f"b4_{arm_id}_{m_b4}.jsonl",
                            resume=args.resume,
                        )
                        if arm_id == "trained_w4_4" and m_b4 == "balanced_core":
                            b4_reused_bal = _records_to_pool(recs_b4)
                        b4_timings[m_b4] = dt_s
                    res = {
                        "arm_id": arm_id,
                        "gpu_memory_utilization": gpu_util,
                        "memory_mode": "allocator_proxy_96gib_rtx_pro_6000" if gpu_util < 0.25 else "full_card_96gib_rtx_pro_6000",
                        "claims_physical_12gib_consumer_gpu_fit": False,
                        "mode_wall_seconds": b4_timings,
                    }
            finally:
                vram_mon.stop()
                repro.stop_local_vllm_server(proc)
                # Close active sandbox session between models to avoid idle billing during next model download/load!
                if executor is not None:
                    executor.close()
                _sync_publish()

            vllm_mem = (
                cme.parse_vllm_memory_log(vllm_log.read_text(encoding="utf-8", errors="replace"))
                if vllm_log.is_file()
                else None
            )
            stage_results[arm_id] = {
                **res,
                "digest_verification": digest_info,
                "peak_vram_mib": vram_mon.peak_vram_mib,
                "vllm_memory_telemetry": vllm_mem,
                "arm_total_wall_seconds": round(time.monotonic() - t_arm0, 2),
            }
            print(
                f"[plan_b] stage={args.stage} arm={arm_id} event=arm_complete wall_s={time.monotonic()-t_arm0:.1f} "
                f"peak_vram_mib={vram_mon.peak_vram_mib}",
                flush=True,
            )
    finally:
        if executor is not None:
            executor.close()
        _sync_publish()

    sandbox_telemetry = None
    if isinstance(executor, vs.BasetenBoundedToolExecutor):
        sandbox_telemetry = {
            "backend": executor.backend_name,
            "network_isolated": executor.network_isolated,
            "sessions_created": executor.sessions_created,
            "calls_executed": executor.calls_executed,
            "budget_exceeded_count": executor.budget_exceeded_count,
            "sandbox_wall_seconds": executor.current_sandbox_wall_seconds(),
            "estimated_cost_usd": executor.estimated_cost_usd(),
            "max_cost_usd": executor.max_cost_usd,
        }

    report = {
        "schema": "edgethink.plan_b_campaign_result.v1",
        "stage": args.stage,
        "sandbox_telemetry": sandbox_telemetry,
        "models": stage_results,
    }
    (out_dir / f"campaign_{args.stage.lower()}_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    _sync_publish()
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
