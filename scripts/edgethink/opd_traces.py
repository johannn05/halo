"""Cached student-trajectory distillation for uniform W3 g=32 (Prompt 19): the student's own math traces, their
audit, and two mixes matched for a 500-step run.

    python scripts/edgethink/opd_traces.py requests --out artifacts/training_mix/opd_w3_g32/requests.jsonl
    # ... answered by Pilot A step 974 on a GPU: hf_jobs_vllm.py --bucket-model checkpoints/pilot_a_w3_g32_act_step974
    # ... answered by Pilot A step 974 on a GPU (hf_jobs_vllm.py --bucket-model checkpoints/pilot_a_w3_g32_act_step974)
    python scripts/edgethink/opd_traces.py mixes --traces artifacts/training_mix/opd_w3_g32/kept_traces.jsonl \
        --out artifacts/training_mix/opd_w3_g32

``requests`` draws problems from the verified math pool (``grpo_signal_pilot.problem_pool``: held-out problems and
``dev_math`` items left out; the pool was deduplicated against the sealed benchmarks when it was built), stratified
by the teacher's verdict so each verdict keeps its pool share. ``audit`` grades every trace as ``dev_math`` is
graded, keeps a trace only when it finished and its training row renders back to the sampled tokens under the
training template, and draws the kept traces half passed and half failed, the teacher-failed share kept, up to the
math token target. ``mixes`` writes the OPD mix (those traces plus a block of the teacher's general rows) and the
control (the same general block plus the teacher's own math rows up to the same supervised token count).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import correct_math_mix  # noqa: E402
import grpo_signal_pilot  # noqa: E402
import offline_generation  # noqa: E402
from evaluation.gemma4_tokenizer import (  # noqa: E402
    EDGETHINK_TRAIN_TEMPLATE,
    NO_THINK_SENTINEL,
    assistant_message_from_generated,
    generated_roundtrips,
    load_gemma4_tokenizer,
)

ARTIFACTS = REPO_ROOT / "artifacts"
SOURCE_MIX = ARTIFACTS / "training_mix" / "mix_55_22_13_10_correct"
SEED = 20261219
PROBLEMS = 1150
SAMPLES = 2
STEPS, ROWS_PER_STEP = 500, 8
MATH_SHARE = 0.55
VERDICTS = ("correct", "incorrect", "no_training_row")
TEACHER_FAILED = "incorrect"
STUDENT_SOURCE = "student:pilot_a_w3_g32_act step 974 (W3 g=32 act); prompt: agentica-org/DeepScaleR-Preview-Dataset"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stratified_problems(pool: Sequence[Mapping[str, Any]], count: int, seed: int = SEED) -> list[dict[str, Any]]:
    """``count`` problems with each teacher verdict at its pool share (largest remainders), each verdict's problems
    drawn by ``random.Random(f"{seed}:{verdict}").sample`` from the group-sorted pool; returned group-sorted."""
    by_verdict: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for problem in sorted(pool, key=lambda p: p["group"]):
        by_verdict[str(problem["teacher"])].append(problem)
    exact = {verdict: count * len(rows) / len(pool) for verdict, rows in by_verdict.items()}
    quota = {verdict: int(share) for verdict, share in exact.items()}
    for verdict in sorted(exact, key=lambda v: (quota[v] - exact[v], v))[: count - sum(quota.values())]:
        quota[verdict] += 1
    chosen = [
        problem for verdict, rows in by_verdict.items()
        for problem in random.Random(f"{seed}:{verdict}").sample(rows, quota[verdict])
    ]  # fmt: skip
    return sorted((dict(p) for p in chosen), key=lambda p: p["group"])


def build_requests(out: Path, *, count: int = PROBLEMS, samples: int = SAMPLES, seed: int = SEED) -> dict[str, Any]:
    retention = read_jsonl(grpo_signal_pilot.RETENTION_REQUESTS)
    pool, left_out = grpo_signal_pilot.problem_pool(
        [read_jsonl(path) for path in grpo_signal_pilot.POOL_REQUESTS],
        read_jsonl(grpo_signal_pilot.MIX_DIR / "mix_rows.jsonl"),
        [row["id"] for row in read_jsonl(grpo_signal_pilot.MIX_DIR / "heldout.jsonl")],
        [row for row in retention if row["id"].startswith("dev_math::")],
    )
    chosen = stratified_problems(pool, count, seed)
    rows = grpo_signal_pilot.rollout_requests(chosen, rollouts=samples, seed=seed)
    digest = write_jsonl(out, rows)
    selection = {
        "seed": seed, "problems": len(chosen), "samples_per_problem": samples, "requests": len(rows),
        "rule": "teacher verdicts at their pool shares (largest remainders); within each, "
        "random.Random(f'{seed}:{verdict}').sample of the group-sorted pool",
        "pool": len(pool), "left_out": left_out,
        "pool_verdicts": dict(Counter(p["teacher"] for p in pool)),
        "chosen_verdicts": dict(Counter(p["teacher"] for p in chosen)),
        "requests_sha256": digest,
        "sealed_benchmarks": "not read: the pool was deduplicated against MATH-500 and AIME when it was built "
        "(manifests/dedup_report.json)",
    }  # fmt: skip
    (out.parent / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return selection


def _block_stats(traces: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not traces:
        return {"traces": 0}
    tokens = [int(t["num_tokens"]) for t in traces]
    return {
        "traces": len(traces),
        "problems": len({t["group"] for t in traces}),
        "pass_rate": sum(t["correct"] for t in traces) / len(traces),
        "mean_tokens": statistics.fmean(tokens),
        "median_tokens": statistics.median(tokens),
        "tokens": sum(tokens),
        "teacher_verdicts": {v: sum(t["teacher"] == v for t in traces) / len(traces) for v in VERDICTS},
    }


def grade_traces(
    requests: Sequence[Mapping[str, Any]], completions: Sequence[Mapping[str, Any]], tokenizer: Any, template: str
) -> list[dict[str, Any]]:
    """Every trace with its grade, length and the reason it is dropped (``None`` when it is kept)."""
    by_id = {completion["id"]: completion for completion in completions}
    traces = []
    for request in requests:
        completion = by_id.get(request["id"]) or {}
        text = str(completion.get("text", ""))
        trace = {
            "id": request["id"], "group": request["group"], "teacher": request["teacher"],
            "num_tokens": int(completion.get("num_tokens") or 0), "truncated": bool(completion.get("truncated")),
            "correct": bool(text) and offline_generation.teacher_is_correct(text, request["answer"]),
        }  # fmt: skip
        message = assistant_message_from_generated(text) if text.strip() else {}
        if not completion or "error" in completion:
            reason = "no completion"
        elif trace["truncated"]:
            reason = "hit the token limit (an open thought)"
        elif not text.strip() or not (message.get("content") or message.get("reasoning_content")):
            reason = "empty turn"
        elif not generated_roundtrips(tokenizer, request["messages"], text, thinking=True,
                                      sampled_ids=completion.get("token_ids"), train_template=template):  # fmt: skip
            reason = "does not render back to the sampled tokens"
        else:
            reason = None
        trace["dropped"] = reason
        if reason is None:
            trace["messages"] = [*request["messages"], message]
        traces.append(trace)
    return traces


def stratified_draw(
    kept: Sequence[Mapping[str, Any]], token_target: int, seed: int = SEED
) -> list[dict[str, Any]]:
    """Kept traces in cells (passed or failed) x (teacher failed or not), taken in turn so passed and failed are
    about equal and the teacher-failed share of each half is its share among the kept traces, until the traces
    hold ``token_target`` tokens. Within a cell the order is ``random.Random(f"{seed}:{cell}")``."""
    cells: dict[tuple[bool, bool], list[Mapping[str, Any]]] = defaultdict(list)
    for trace in sorted(kept, key=lambda t: t["id"]):
        cells[(bool(trace["correct"]), trace["teacher"] == TEACHER_FAILED)].append(trace)
    for cell, rows in cells.items():
        random.Random(f"{seed}:{cell}").shuffle(rows)
    failed_share = sum(t["teacher"] == TEACHER_FAILED for t in kept) / len(kept)
    taken: dict[tuple[bool, bool], int] = Counter()
    drawn: list[dict[str, Any]] = []
    tokens = 0
    while tokens < token_target:
        best = None
        for correct in (True, False):
            half = sum(taken[(correct, failed)] for failed in (True, False))
            for failed in (True, False):
                want = failed_share if failed else 1 - failed_share
                if taken[(correct, failed)] < len(cells[(correct, failed)]):
                    deficit = (half + 1) * want - taken[(correct, failed)]
                    key = (half, -deficit)
                    if best is None or key < best[0]:
                        best = (key, (correct, failed))
        if best is None:
            raise ValueError(f"the kept traces hold {tokens} tokens, under the target {token_target}")
        cell = best[1]
        trace = cells[cell][taken[cell]]
        taken[cell] += 1
        drawn.append(dict(trace))
        tokens += int(trace["num_tokens"])
    return drawn


def audit(requests_path: Path, completions_path: Path, out: Path, token_target: int, seed: int = SEED) -> dict:
    template = EDGETHINK_TRAIN_TEMPLATE.read_bytes().decode("utf-8").replace("\r\n", "\n")
    traces = grade_traces(read_jsonl(requests_path), read_jsonl(completions_path), load_gemma4_tokenizer(), template)
    kept = [t for t in traces if t["dropped"] is None]
    drawn = stratified_draw(kept, token_target, seed)
    report = {
        "token_target": token_target,
        "before": _block_stats(traces),
        "dropped": dict(Counter(t["dropped"] for t in traces if t["dropped"])),
        "after_filter": _block_stats(kept),
        "drawn": _block_stats(drawn),
        "drawn_halves": {"passed": sum(t["correct"] for t in drawn), "failed": sum(not t["correct"] for t in drawn)},
        "drawn_cells": dict(Counter(
            f"{'passed' if t['correct'] else 'failed'}/teacher_{t['teacher']}" for t in drawn
        )),  # fmt: skip
        "structural_mismatches_kept": 0,
        "empty_turns_kept": 0,
    }
    report["kept_traces_sha256"] = write_jsonl(out / "kept_traces.jsonl", drawn)
    write_jsonl(out / "graded_traces.jsonl", [{k: v for k, v in t.items() if k != "messages"} for t in traces])
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def general_block(rows: Sequence[Mapping[str, Any]], tokens: Mapping[str, int], share: float, seed: int = SEED):
    """``share`` of each (category, thinking) cell's supervised tokens of the non-math rows, rows taken in the order
    ``random.Random(f"{seed}:{cell}")`` until the cell reaches its share; returned in the source's order."""
    cells: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["category"] != "math":
            cells[f"{row['category']}/{_thinking(row)}"].append(row)
    picked = set()
    for cell, members in cells.items():
        target = share * sum(tokens[row["id"]] for row in members)
        order = list(members)
        random.Random(f"{seed}:{cell}").shuffle(order)
        total = 0
        for row in order:
            if total >= target:
                break
            picked.add(row["id"])
            total += tokens[row["id"]]
    return [row for row in rows if row["id"] in picked]


def _thinking(row: Mapping[str, Any]) -> str:
    return "off" if NO_THINK_SENTINEL in str(row["messages"])[:200] else "on"


def teacher_math_block(rows: Sequence[Mapping[str, Any]], tokens: Mapping[str, int], target: int, seed: int = SEED):
    """The teacher's math rows in the order ``random.Random(f"{seed}:math")`` until they hold ``target`` tokens."""
    order = [row for row in rows if row["category"] == "math"]
    random.Random(f"{seed}:math").shuffle(order)
    taken, total = [], 0
    for row in order:
        if total >= target:
            break
        taken.append(row)
        total += tokens[row["id"]]
    if total < target:
        raise ValueError(f"the teacher's math rows hold {total} tokens, under {target}")
    return taken


def student_rows(traces: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"id": f"opd_w3/{t['id']}", "category": "math", "source": STUDENT_SOURCE,
         "messages": json.dumps(t["messages"], ensure_ascii=False), "tools": None}
        for t in traces
    ]  # fmt: skip


def exposure(block_rows: Mapping[str, Sequence[Mapping[str, Any]]], tokens: Mapping[str, int]) -> dict[str, Any]:
    out = {}
    for name, rows in block_rows.items():
        out[name] = {"rows": len(rows), "supervised_tokens": sum(tokens[row["id"]] for row in rows)}
    rows_total = sum(block["rows"] for block in out.values())
    tokens_total = sum(block["supervised_tokens"] for block in out.values())
    return {
        "blocks": out, "rows": rows_total, "supervised_tokens": tokens_total,
        "math_token_share": out["math"]["supervised_tokens"] / tokens_total,
        "row_draws_in_500_steps": STEPS * ROWS_PER_STEP, "epochs_in_500_steps": STEPS * ROWS_PER_STEP / rows_total,
    }  # fmt: skip


def build_mixes(traces_path: Path, out: Path, source: Path = SOURCE_MIX, seed: int = SEED) -> dict[str, Any]:
    """The OPD mix and the control, each a ``save_to_disk`` dataset with the source's 137 held-out rows as test."""
    mix = read_jsonl(source / "mix.jsonl")
    stats = {row["id"]: int(row["supervised_tokens"]) for row in read_jsonl(source / "row_stats.jsonl")}
    test = read_jsonl(source / "heldout.jsonl")
    traces = read_jsonl(traces_path)
    opd_math = student_rows(traces)
    tokens = {**stats, **{row["id"]: int(t["num_tokens"]) for row, t in zip(opd_math, traces)}}
    math_tokens = sum(tokens[row["id"]] for row in opd_math)
    general_tokens = sum(stats[row["id"]] for row in mix if row["category"] != "math")
    share = math_tokens * (1 - MATH_SHARE) / MATH_SHARE / general_tokens
    general = general_block(mix, stats, share, seed)
    control_math = teacher_math_block(mix, stats, math_tokens, seed)
    report: dict[str, Any] = {"seed": seed, "source_mix": source.name, "general_share_of_source": share, "arms": {}}
    arms = {name: {"general": list(general), "math": math}
            for name, math in (("opd_w3_g32_mix", opd_math), ("qad_w3_g32_control_mix", control_math))}  # fmt: skip
    for name, arm in arms.items():
        math = arm["math"]
        train = [*arm["general"], *math]
        random.Random(f"{seed}:{name}").shuffle(train)
        written = correct_math_mix.save_dataset(train, test, out / name / "dataset")
        report["arms"][name] = {
            "exposure": exposure({"general": general, "math": math}, tokens),
            "general_by_cell": dict(Counter(f"{row['category']}/{_thinking(row)}" for row in general)),
            "general_tokens_by_cell": {
                cell: sum(stats[row["id"]] for row in general if f"{row['category']}/{_thinking(row)}" == cell)
                for cell in sorted({f"{row['category']}/{_thinking(row)}" for row in general})
            },
            "dataset": written,
        }
    general_ids = [{row["id"] for row in arm["general"]} for arm in arms.values()]
    if general_ids[0] != general_ids[1]:
        raise ValueError("the two mixes hold different general rows")
    report["general_rows_identical"] = True
    report["math_token_gap_opd_minus_control"] = math_tokens - sum(stats[row["id"]] for row in control_math)
    report["test_rows"] = len(test)
    (out / "mixes_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("requests")
    make.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("audit")
    check.add_argument("--requests", type=Path, required=True)
    check.add_argument("--completions", type=Path, required=True)
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--token-target", type=int, default=None, help="default: 55% of 500 steps of the source mix")
    mixes = sub.add_parser("mixes")
    mixes.add_argument("--traces", type=Path, required=True)
    mixes.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "requests":
        result = build_requests(args.out)
    elif args.command == "audit":
        target = args.token_target or default_token_target()
        result = audit(args.requests, args.completions, args.out, target)
    else:
        result = build_mixes(args.traces, args.out)
    print(json.dumps(result, indent=2, default=str)[:6000])
    return 0


def default_token_target(source: Path = SOURCE_MIX) -> int:
    """55% of the supervised tokens a 500-step run of 8 rows a step reads from the source mix."""
    stats = read_jsonl(source / "row_stats.jsonl")
    per_row = sum(int(row["supervised_tokens"]) for row in stats) / len(stats)
    return round(MATH_SHARE * STEPS * ROWS_PER_STEP * per_row)


if __name__ == "__main__":
    sys.exit(main())
