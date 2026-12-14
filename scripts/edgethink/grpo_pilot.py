"""The stabilized offline-GRPO pilot of Prompt 18b: its 450-group slice, the 24-prompt behavioral probe and the
early-stop gate read at steps 50 and 100.

    python scripts/edgethink/grpo_pilot.py slice --source artifacts/grpo_round1_b1_step600_notrunc \
        --out artifacts/grpo_round1_b1_step600_pilot450
    python scripts/edgethink/grpo_pilot.py probe-requests --out artifacts/grpo_pilot18b/probe_requests.jsonl
    python scripts/edgethink/grpo_pilot.py score-probe --completions <completions.jsonl> --out <probe.json>
    python scripts/edgethink/grpo_pilot.py gate --telemetry <telemetry.csv> --step 50 --kl <probe_kl.json> \
        --probe <probe.json> --reference-probe <b1_probe.json> --out <gate.json>

The probe rows are rows of the frozen 710-prompt request file, unchanged (prompt, sampling seed, token limit), so a
probe completion is comparable with the evaluation's. No sealed benchmark is read here.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import grpo_signal_pilot  # noqa: E402
import grpo_telemetry  # noqa: E402
import run_retention_eval  # noqa: E402

ARTIFACTS = REPO_ROOT / "artifacts"
RETENTION_REQUESTS = ARTIFACTS / "generation" / "retention" / "requests.jsonl"
PILOT_SEED = 20261218
PILOT_GROUPS = 450
PROBE_MATH = 16
PROBE_STEM = 8
STEM_SUBJECTS = ("engineering", "chemistry", "physics")
THOUGHT_OPEN = "<|channel>thought\n"
# Symbol collapse: inside paired math spans, an empty or punctuation-only span or a command that needs an argument
# and has none; COLLAPSE_MIN_HITS of them within COLLAPSE_WINDOW characters. Calibrated on Prompt 18's collapsed
# control step 500 (96.8% of its unboxed, uncut dev_math completions flagged) against 3,510 healthy completions of
# nine earlier runs (one flagged).
COLLAPSE_WINDOW = 1000
COLLAPSE_MIN_HITS = 4
_MATH_SPAN = re.compile(r"\$\$(.+?)\$\$|\$([^$\n]+?)\$", re.S)
_NEEDS_ARGUMENT = (
    r"(?:frac|mathbf|textbf|mathrm|textrm|text|operatorname|underline|overline|hat|sqrt|boxed|xrightarrow|mbox)"
)
_ARGUMENTLESS = re.compile(r"\\" + _NEEDS_ARGUMENT + r"(?![A-Za-z])\s*(?:$|[.),;=$])")
_PUNCTUATION_ONLY = re.compile(r"[ \t.,;:]*")
GATE = {
    "window_steps": 20,
    "min_positive_logps_mean": -0.25,
    "max_positive_kl_mean": 0.05,
    "max_teacher_kl_snapped": 0.10,
    "max_boxed_format_drop": 0.20,
    "max_broken_completions": 1,
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pilot_group_ids(ids: Sequence[str], count: int = PILOT_GROUPS, seed: int = PILOT_SEED) -> list[str]:
    """``count`` of ``ids`` drawn by ``random.Random(seed).sample`` from their sorted list, returned sorted."""
    unique = sorted(set(ids))
    if len(unique) != len(ids):
        raise ValueError("the group ids repeat")
    if count > len(unique):
        raise ValueError(f"{count} groups asked of {len(unique)}")
    return sorted(random.Random(seed).sample(unique, count))


def dev_math_overlap(groups: Sequence[Mapping[str, Any]], dev_requests: Sequence[Mapping[str, Any]]) -> list[str]:
    """Groups whose problem text is a ``dev_math`` item's (the comparison ``grpo_signal_pilot.problem_pool`` makes)."""
    dev = {grpo_signal_pilot._problem_key(grpo_signal_pilot._user_text(str(row["prompt"]))) for row in dev_requests}
    return [
        str(group["id"]) for group in groups
        if grpo_signal_pilot._problem_key(grpo_signal_pilot._user_text(str(group["prompt"]))) in dev
    ]  # fmt: skip


def build_slice(
    source: Path, out: Path, *, count: int = PILOT_GROUPS, seed: int = PILOT_SEED,
    retention_requests: Path = RETENTION_REQUESTS,
) -> dict[str, Any]:
    """The pilot's groups and grades, lines copied byte for byte in the source's order, and a manifest."""
    lines = {name: (source / name).read_bytes().decode("utf-8").splitlines(keepends=True)
             for name in ("groups.jsonl", "grades.jsonl")}  # fmt: skip
    groups = [json.loads(line) for line in lines["groups.jsonl"]]
    picked = set(pilot_group_ids([str(group["id"]) for group in groups], count, seed))
    dev = [row for row in read_jsonl(retention_requests) if str(row["id"]).startswith("dev_math::")]
    overlap = dev_math_overlap([group for group in groups if str(group["id"]) in picked], dev)
    if overlap:
        raise ValueError(f"{len(overlap)} pilot groups share a dev_math problem: {overlap[:5]}")
    out.mkdir(parents=True, exist_ok=True)
    kept = {
        "groups.jsonl": [line for line, group in zip(lines["groups.jsonl"], groups) if str(group["id"]) in picked],
        "grades.jsonl": [line for line in lines["grades.jsonl"] if str(json.loads(line)["group"]) in picked],
    }
    for name, rows in kept.items():
        with open(out / name, "w", encoding="utf-8", newline="") as handle:
            handle.writelines(line if line.endswith("\n") else line + "\n" for line in rows)
    grades = [json.loads(line) for line in kept["grades.jsonl"]]
    if len(kept["groups.jsonl"]) != count or len(grades) != 8 * count:
        raise ValueError(f"the slice holds {len(kept['groups.jsonl'])} groups and {len(grades)} grades")
    manifest = {
        "name": out.name,
        "rule": f"random.Random({seed}).sample(sorted(group ids), {count}); lines kept in the source's order",
        "source": {name: sha256(source / name) for name in ("groups.jsonl", "grades.jsonl")},
        "groups": count,
        "rollouts": len(grades),
        "valid_format": sum(row["valid_format"] for row in grades) / len(grades),
        "pass_at_1_strict": sum(row["correct_strict"] for row in grades) / len(grades),
        "teacher_verdicts": dict(sorted(Counter(row["teacher"] for row in grades[::8]).items())),
        "dev_math_overlap": 0,
        "sealed_benchmarks": "not read: the pool was deduplicated against MATH-500 and AIME when it was built "
        "(manifests/dedup_report.json)",
        "files": {name: {"bytes": (out / name).stat().st_size, "sha256": sha256(out / name)} for name in kept},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def probe_ids(ids: Sequence[str], count: int, seed: int = PILOT_SEED) -> list[str]:
    """The ``count`` ids first in the order of ``sha256(f"{seed}:{id}")``."""
    return sorted(ids, key=lambda item: hashlib.sha256(f"{seed}:{item}".encode()).hexdigest())[:count]


def probe_requests(
    requests: Sequence[Mapping[str, Any]], suites: Mapping[str, Sequence[Mapping[str, Any]]], seed: int = PILOT_SEED
) -> list[dict[str, Any]]:
    """16 ``dev_math`` and 8 STEM ``mmlu_pro_non_math`` rows of the frozen request file, in its order."""
    math = probe_ids([str(item["id"]) for item in suites["dev_math"]], PROBE_MATH, seed)
    stem_items = [str(item["id"]) for item in suites["mmlu_pro_non_math"] if item["category"] in STEM_SUBJECTS]
    stem = probe_ids(stem_items, PROBE_STEM, seed)
    wanted = {f"dev_math::{item}" for item in math} | {f"mmlu_pro_non_math::{item}" for item in stem}
    rows = [dict(row) for row in requests if row["id"] in wanted]
    if len(rows) != PROBE_MATH + PROBE_STEM:
        raise ValueError(f"{len(rows)} of {len(wanted)} probe rows found in the request file")
    return rows


def collapse_hits(text: str) -> int:
    """The most symbol-collapse marks within any ``COLLAPSE_WINDOW`` characters of ``text``."""
    text = text.replace("\\$", "  ")
    marks: list[int] = []
    for match in _MATH_SPAN.finditer(text):
        group = 1 if match.group(1) is not None else 2
        body = match.group(group)
        if _PUNCTUATION_ONLY.fullmatch(body):
            marks.append(match.start())
        marks += [match.start(group) + hit.start() for hit in _ARGUMENTLESS.finditer(body)]
    marks.sort()
    best, first = 0, 0
    for last, position in enumerate(marks):
        while position - marks[first] > COLLAPSE_WINDOW:
            first += 1
        best = max(best, last - first + 1)
    return best


def is_collapsed(text: str) -> bool:
    return collapse_hits(text) >= COLLAPSE_MIN_HITS


def opens_thought_twice(text: str) -> bool:
    return text.startswith(THOUGHT_OPEN + THOUGHT_OPEN)


def score_probe(completions_path: Path, suites: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None) -> dict:
    """The probe's completions scored by the evaluation's own scorers, plus collapse and stutter counts."""
    from evaluation.general_retention import CATEGORY_SCORERS  # noqa: PLC0415
    from evaluation.generation import GenerationSettings, StoredBackend  # noqa: PLC0415

    suites = suites or run_retention_eval.load_suites(run_retention_eval.DEFAULT_SUITES_DIR)
    records = read_jsonl(completions_path)
    by_category: dict[str, list[str]] = {}
    for record in records:
        category, item = str(record["id"]).split("::", 1)
        by_category.setdefault(category, []).append(item)
    backend = StoredBackend(completions_path)
    report: dict[str, Any] = {"completions": len(records), "categories": {}}
    for category, ids in sorted(by_category.items()):
        items = [item for item in suites[category] if str(item["id"]) in set(ids)]
        generated = backend.with_prefix(f"{category}::").generate(
            run_retention_eval.build_requests(category, items), GenerationSettings()
        )
        scored = CATEGORY_SCORERS[category](
            run_retention_eval.scoring_items(category, items), generated, enforce_size=False
        )
        texts = [str(c["text"]) for c in generated]
        report["categories"][category] = {
            "n": len(items),
            "accuracy": scored.get("accuracy"),
            "valid_format_rate": scored.get("valid_format_rate"),
            "mean_tokens": statistics.fmean(int(c["num_tokens"]) for c in generated),
            "truncated": sum(bool(c.get("truncated")) for c in generated),
            "collapsed": sum(is_collapsed(text) for text in texts),
            "thought_opened_twice": sum(opens_thought_twice(text) for text in texts),
            "items": [
                {"id": item["id"], "correct": bool(row.get("correct")), "valid_format": bool(row.get("valid_format")),
                 "num_tokens": int(c["num_tokens"]), "collapse_hits": collapse_hits(str(c["text"])),
                 "thought_opened_twice": opens_thought_twice(str(c["text"]))}
                for item, row, c in zip(items, scored["items"], generated)
            ],
        }  # fmt: skip
    report["broken_completions"] = sum(
        row["collapse_hits"] >= COLLAPSE_MIN_HITS or row["thought_opened_twice"]
        for block in report["categories"].values() for row in block["items"]
    )  # fmt: skip
    return report


def step_metrics(log_text: str) -> list[dict[str, Any]]:
    """The per-step dictionaries Halo logs (``{'loss': ...}`` lines), in order, values as floats where they parse."""
    rows = []
    for line in log_text.replace("\r", "\n").splitlines():
        line = line.strip()
        if line.startswith("{'loss'"):
            values = ast.literal_eval(line)
            rows.append({key: _number(value) for key, value in values.items()})
    return rows


def _number(value: Any) -> Any:
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def evaluate_gate(
    steps: Sequence[Mapping[str, Any]], step: int, teacher_kl: float, probe: Mapping[str, Any],
    reference_probe: Mapping[str, Any], rules: Mapping[str, Any] = GATE,
) -> dict[str, Any]:
    """The early-stop gate at ``step``: the arm stops when any criterion triggers. ``steps`` are the run's logged
    steps, each with its ``step`` number (``grpo_telemetry.read_steps``); every step of the window must be there."""
    by_step = {int(row["step"]): row for row in steps}
    first = max(1, step - rules["window_steps"] + 1)
    missing = [number for number in range(first, step + 1) if number not in by_step]
    if missing:
        raise ValueError(f"the gate at step {step} reads steps {first} to {step}; {len(missing)} are not logged")
    window = [by_step[number] for number in range(first, step + 1)]
    positive_logps = statistics.fmean(float(row["positive/logps_mean"]) for row in window)
    positive_kl = statistics.fmean(float(row["positive/kl_mean"]) for row in window)
    boxed = probe["categories"]["dev_math"]["valid_format_rate"]
    reference_boxed = reference_probe["categories"]["dev_math"]["valid_format_rate"]
    broken = probe["broken_completions"]
    criteria = {
        "positive_logps_window_mean": (positive_logps, positive_logps < rules["min_positive_logps_mean"]),
        "positive_kl_window_mean": (positive_kl, positive_kl > rules["max_positive_kl_mean"]),
        "teacher_kl_snapped": (teacher_kl, teacher_kl > rules["max_teacher_kl_snapped"]),
        "boxed_format_drop": (reference_boxed - boxed, reference_boxed - boxed >= rules["max_boxed_format_drop"]),
        "broken_completions": (broken, broken > rules["max_broken_completions"]),
    }  # fmt: skip
    return {
        "step": step,
        "window": [first, step],
        "rules": dict(rules),
        "criteria": {name: {"value": value, "triggered": hit} for name, (value, hit) in criteria.items()},
        "stop": any(hit for _, hit in criteria.values()),
    }


def teacher_kl_snapped(report: Mapping[str, Any]) -> float:
    return float(report["students"]["snapped"]["all"]["mean_kl"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cut = sub.add_parser("slice")
    cut.add_argument("--source", type=Path, required=True)
    cut.add_argument("--out", type=Path, required=True)
    probe = sub.add_parser("probe-requests")
    probe.add_argument("--out", type=Path, required=True)
    score = sub.add_parser("score-probe")
    score.add_argument("--completions", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    gate = sub.add_parser("gate")
    gate.add_argument("--telemetry", type=Path, required=True, help="the run's telemetry CSV")
    gate.add_argument("--step", type=int, required=True)
    gate.add_argument("--kl", type=Path, required=True, help="probe_kl.json of the step's checkpoint")
    gate.add_argument("--probe", type=Path, required=True)
    gate.add_argument("--reference-probe", type=Path, required=True)
    gate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "slice":
        print(json.dumps(build_slice(args.source, args.out), indent=2))
        return 0
    if args.command == "probe-requests":
        rows = probe_requests(read_jsonl(RETENTION_REQUESTS),
                              run_retention_eval.load_suites(run_retention_eval.DEFAULT_SUITES_DIR))  # fmt: skip
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
            handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        print(json.dumps({"rows": len(rows), "ids": [row["id"] for row in rows], "sha256": sha256(args.out)}))
        return 0
    if args.command == "score-probe":
        result = score_probe(args.completions)
    else:
        result = evaluate_gate(
            grpo_telemetry.read_steps(args.telemetry), args.step,
            teacher_kl_snapped(json.loads(args.kl.read_text(encoding="utf-8"))),
            json.loads(args.probe.read_text(encoding="utf-8")),
            json.loads(args.reference_probe.read_text(encoding="utf-8")),
        )  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "categories"}, indent=2))
    return 1 if args.command == "gate" and result["stop"] else 0


if __name__ == "__main__":
    sys.exit(main())
