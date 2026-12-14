"""Requests and scores of the snapped-checkpoint sweep: MMLU-Pro non-math and dev_math, one row per checkpoint.

    python scripts/edgethink/snap_sweep_report.py requests --out artifacts/generation/snap_sweep/requests.jsonl
    python scripts/edgethink/snap_sweep_report.py score --sweep-dir artifacts/gate4_mixed_sweep \
        --reference bf16=artifacts/gate3_baselines/bf16 --out artifacts/gate4_mixed_sweep/report.json

``requests`` takes the 390 prompts of the two suites out of the frozen retention requests, unchanged
(``--suites ifeval bfcl_tool_use`` takes the 320 of the other two). ``score``
scores each variant's completions with the retention scorers (``reports.json`` in its directory), reads the same
two suites out of runs that were scored on all four (``--reference``), and writes one row per checkpoint with
the sizes of its bit assignment, what its snap gained from a clipped scale, and the informational relaxed reading
of dev_math. ``--pair-against`` adds each variant's paired difference to those references. Variants that answer
other suites are left to ``run_retention_eval.py``. Nothing here decides a gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import gate3_baseline_report as baseline_report  # noqa: E402
import gate4_health  # noqa: E402
import run_retention_eval  # noqa: E402
import unboxed_answer_audit  # noqa: E402
from evaluation import require_locked_math_grader  # noqa: E402
from evaluation.general_retention import CATEGORY_SCORERS  # noqa: E402
from evaluation.generation import GenerationSettings, StoredBackend  # noqa: E402
from quantization.mixed_precision import plan_mixed_precision  # noqa: E402

SUITES = ("mmlu_pro_non_math", "dev_math")
STEM_SUBJECTS = ("engineering", "chemistry", "physics")
DEFAULT_CONFIG = REPO_ROOT / "configs" / "edgethink" / "snap_sweep.json"
DEFAULT_MODULE_MANIFEST = REPO_ROOT / "manifests" / "gemma4_module_manifest.json"
DEFAULT_RETENTION_REQUESTS = REPO_ROOT / "artifacts" / "generation" / "retention" / "requests.jsonl"


def _suite_of(record_id: str) -> str:
    return record_id.split("::", 1)[0]


def select_requests(source: Path, out: Path, suites: Sequence[str] = SUITES) -> dict[str, int]:
    """Copy the rows of ``suites`` from the retention requests file, byte for byte and in its order.

    Raises ``ValueError`` on a suite the file holds no row of.
    """
    counts = {suite: 0 for suite in suites}
    kept = []
    with open(source, encoding="utf-8") as rows:
        for line in rows:
            if line.strip() and _suite_of(json.loads(line)["id"]) in counts:
                kept.append(line)
                counts[_suite_of(json.loads(line)["id"])] += 1
    empty = [suite for suite, count in counts.items() if not count]
    if empty:
        raise ValueError(f"{source} holds no request of {empty}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(kept)
    return counts


def score_variant(
    directory: Path, suites: Mapping[str, Sequence[Mapping[str, Any]]], *, enforce_size: bool = True
) -> dict[str, Any]:
    """Score ``completions.jsonl`` of one variant on the two suites and write ``reports.json`` beside it."""
    backend = StoredBackend(directory / "completions.jsonl")
    settings = GenerationSettings()
    reports = {}
    for suite in SUITES:
        requests = run_retention_eval.build_requests(suite, suites[suite])
        generated = backend.with_prefix(f"{suite}::").generate(requests, settings)
        items = run_retention_eval.scoring_items(suite, suites[suite])
        reports[suite] = CATEGORY_SCORERS[suite](items, generated, enforce_size=enforce_size)
    (directory / "reports.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    return reports


def checkpoint_row(reports: Mapping[str, Any], completions: Path, gold: Mapping[str, str]) -> dict[str, Any]:
    """The sweep's quantities for one scored checkpoint, from its reports and its raw completions.

    ``gold`` holds the dev_math answers, for the relaxed reading of completions without ``\\boxed{}``.
    """
    raw = baseline_report.load_generation(completions)
    relaxed = unboxed_answer_audit.audit(completions.parent, gold, sample_size=0)
    by_verdict = relaxed["lengths_by_correctness"]["strict"]
    mmlu, math = reports["mmlu_pro_non_math"], reports["dev_math"]
    by_subject: dict[str, list[bool]] = {}
    for item in mmlu["items"]:
        by_subject.setdefault(item["subject"], []).append(bool(item["correct"]))
    math_generation = baseline_report.generation_statistics(raw["dev_math"])
    stutters = gate4_health.double_open_thoughts(completions)
    return {
        "mmlu_pro_non_math": {
            "accuracy": mmlu["accuracy"],
            "correct": sum(bool(item["correct"]) for item in mmlu["items"]),
            "n": mmlu["n"],
            "valid_format_rate": mmlu["valid_format_rate"],
            "truncation_rate": baseline_report.generation_statistics(raw["mmlu_pro_non_math"])["truncation_rate"],
            "by_subject": {
                subject: {"correct": sum(by_subject[subject]), "n": len(by_subject[subject])}
                for subject in STEM_SUBJECTS
            },
        },
        "dev_math": {
            "accuracy": math["accuracy"],
            "correct": sum(bool(item["correct"]) for item in math["items"]),
            "n": math["n"],
            "accuracy_within_tokens": baseline_report.accuracy_within_budgets(math["items"]),
            "valid_format_rate": math["valid_format_rate"],
            "mean_tokens": math["mean_tokens"],
            "tokens_per_correct": math["tokens_per_correct"],
            "mean_tokens_correct": by_verdict["correct"].get("mean_tokens"),
            "mean_tokens_incorrect": by_verdict["incorrect"].get("mean_tokens"),
            "truncation_rate": math_generation["truncation_rate"],
            "relaxed_correct_informational": relaxed["relaxed_correct"],
            "relaxed_accuracy_informational": relaxed["relaxed_accuracy_informational"],
        },
        "thought_opened_twice_in_a_row": {suite: stutters[suite] for suite in SUITES},
    }


def variant_size(
    bits: Optional[Mapping[str, int]], config: Mapping[str, Any], modules: Sequence[Any],
    group_size: Optional[int] = None,
) -> dict[str, Any]:
    """Packed size of a variant's assignment against the configuration's uniform grid.

    A variant without bits is BF16 on every decoder linear; ``group_size`` defaults to the configuration's.
    """
    default = {"default_bits": config["default_bits"], "group_size": config["group_size"]}
    base = plan_mixed_precision(modules, {}, **default)["decoder_linear"]
    if bits is None:
        return {"bpw": 16.0, "added_bytes": base["params"] * 2 - base["bytes"]}
    plan = plan_mixed_precision(modules, bits, **{**default, "group_size": group_size or config["group_size"]})
    return {"bpw": plan["decoder_linear"]["bpw"], "added_bytes": plan["decoder_linear"]["bytes"] - base["bytes"]}


def snap_calibration(directory: Path) -> Optional[dict[str, Any]]:
    """What ``snap_report.json`` of a variant says about its scales, or ``None`` when it has no report.

    ``calibration`` is that of every kind the snap was given no other for. ``searched_kinds`` is ``None`` when all
    kinds share one calibration; otherwise it lists the kinds with a clipped scale, and the reduction and the
    factor are over those kinds only.
    """
    path = directory / "snap_report.json"
    if not path.exists():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    searched = report.get("calibration_search", {})
    search = searched.get("all")
    mixed = len(set(report.get("calibration_by_kind", {}).values())) > 1
    return {
        "group_size": report["group_size"],
        "calibration": report.get("calibration", "rtn"),
        "searched_kinds": list(searched.get("by_kind", {})) if mixed else None,
        "mse_reduction_percent_against_rtn": search["mse_reduction_percent_against_rtn"] if search else None,
        "mean_factor": search["mean_factor"] if search else None,
    }


def paired_differences(
    rows: Mapping[str, Mapping[str, Any]], arms: Sequence[str], baselines: Sequence[str]
) -> dict[str, Any]:
    """``arm minus baseline`` on both suites for every arm and baseline, items paired by id.

    Reads ``reports.json`` in each row's directory. Raises ``ValueError`` when two runs scored different items.
    """
    correct = {}
    for label in {*arms, *baselines}:
        reports = json.loads((Path(rows[label]["directory"]) / "reports.json").read_text(encoding="utf-8"))
        correct[label] = {suite: baseline_report.item_correct(reports, suite) for suite in SUITES}
    table: dict[str, Any] = {}
    for arm in arms:
        table[arm] = {}
        for baseline in baselines:
            if baseline == arm:
                continue
            table[arm][baseline] = {}
            for suite in SUITES:
                ours, theirs = correct[arm][suite], correct[baseline][suite]
                if set(ours) != set(theirs):
                    raise ValueError(f"{arm} and {baseline} did not score the same {suite} items")
                ids = sorted(ours)
                table[arm][baseline][suite] = baseline_report.paired_difference(
                    [theirs[item] for item in ids], [ours[item] for item in ids]
                )
    return table


def _percent(value: Optional[float]) -> str:
    return "" if value is None else f"{100 * value:.1f}%"


def markdown_table(rows: Mapping[str, Mapping[str, Any]]) -> str:
    """One column per checkpoint, in the order of ``rows``."""
    labels = list(rows)

    def line(name: str, cell) -> str:
        return f"| {name} | " + " | ".join(cell(rows[label]) for label in labels) + " |"

    def size(row: Mapping[str, Any], key: str) -> str:
        if row.get("size") is None:
            return ""
        return f"{row['size']['bpw']:.3f}" if key == "bpw" else f"{row['size']['added_bytes'] / 1e6:+,.1f}"

    def tokens(value: Optional[float]) -> str:
        return "inf" if value == float("inf") else f"{value:,.0f}"

    def clipped(row: Mapping[str, Any]) -> str:
        snap = row.get("snap") or {}
        if not snap.get("mse_reduction_percent_against_rtn"):
            return ""
        kinds = snap.get("searched_kinds")
        return f"-{snap['mse_reduction_percent_against_rtn']:.1f}%" + (f" on {', '.join(kinds)}" if kinds else "")

    lines = ["| | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
    lines.append(line("bits per weight, decoder linears", lambda row: size(row, "bpw")))
    lines.append(line("packed MB against W3 g=64", lambda row: size(row, "added")))
    lines.append(line("MMLU-Pro non-math", lambda row: _percent(row["mmlu_pro_non_math"]["accuracy"])))
    for subject in STEM_SUBJECTS:
        lines.append(line(
            f"MMLU-Pro {subject}",
            lambda row, subject=subject: "{correct} of {n}".format(**row["mmlu_pro_non_math"]["by_subject"][subject]),
        ))
    lines.append(line("dev_math accuracy", lambda row: _percent(row["dev_math"]["accuracy"])))
    for budget in ("1024", "2048"):
        lines.append(line(
            f"dev_math A({budget})",
            lambda row, budget=budget: _percent(row["dev_math"]["accuracy_within_tokens"][budget]),
        ))
    lines.append(line("dev_math valid format", lambda row: _percent(row["dev_math"]["valid_format_rate"])))
    lines.append(line("dev_math mean tokens", lambda row: tokens(row["dev_math"]["mean_tokens"])))
    lines.append(line("dev_math tokens per correct", lambda row: tokens(row["dev_math"]["tokens_per_correct"])))
    lines.append(line("dev_math truncated", lambda row: _percent(row["dev_math"]["truncation_rate"])))
    lines.append(line(
        "dev_math relaxed reading (informational)",
        lambda row: _percent(row["dev_math"]["relaxed_accuracy_informational"]),
    ))
    lines.append(line("squared error against absmax scales", clipped))
    lines.append(line(
        "Thought opened twice in a row, both suites",
        lambda row: str(sum(row["thought_opened_twice_in_a_row"].values())),
    ))
    return "\n".join(lines)


def build_report(
    sweep_dir: Path,
    references: Mapping[str, Path],
    config: Mapping[str, Any],
    modules: Sequence[Any],
    suites: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    reference_bits: Optional[Mapping[str, Optional[Mapping[str, int]]]] = None,
    enforce_size: bool = True,
) -> dict[str, Any]:
    """Rows of the reference runs, then of every variant of the sweep that has completions, in config order.

    A variant that answers other suites than the two is listed and not scored here.
    """
    gold = {str(item["id"]): str(item["answer"]) for item in suites["dev_math"]}
    rows: dict[str, Any] = {}
    for label, directory in references.items():
        reports = json.loads((directory / "reports.json").read_text(encoding="utf-8"))
        rows[label] = {"directory": str(directory), **checkpoint_row(reports, directory / "completions.jsonl", gold)}
        known = reference_bits is not None and label in reference_bits
        rows[label]["size"] = variant_size(reference_bits[label], config, modules) if known else None
    missing, elsewhere = [], []
    for name, variant in config["variants"].items():
        directory = sweep_dir / name
        if list(variant.get("suites", SUITES)) != list(SUITES):
            elsewhere.append(name)
            continue
        if not (directory / "completions.jsonl").exists():
            missing.append(name)
            continue
        reports = score_variant(directory, suites, enforce_size=enforce_size)
        rows[name] = {
            "directory": str(directory), "source": variant["source"], "bits": variant["bits"],
            **checkpoint_row(reports, directory / "completions.jsonl", gold),
            "size": variant_size(variant["bits"], config, modules, variant.get("group_size")),
            "snap": snap_calibration(directory),
        }  # fmt: skip
    return {
        "suites": list(SUITES), "rows": rows, "variants_without_completions": missing,
        "variants_of_other_suites": elsewhere,
    }  # fmt: skip


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    requests = commands.add_parser("requests", help="write the 390 prompts of the two suites")
    requests.add_argument("--source", type=Path, default=DEFAULT_RETENTION_REQUESTS)
    requests.add_argument("--suites", nargs="+", default=list(SUITES), help="suites of the retention requests")
    requests.add_argument("--out", type=Path, required=True)
    score = commands.add_parser("score", help="score the sweep's variants and tabulate them")
    score.add_argument("--sweep-dir", type=Path, required=True)
    score.add_argument("--reference", action="append", default=[], metavar="LABEL=DIR", help="a four-suite run")
    score.add_argument("--w3-reference", action="append", default=[], help="labels of references on the active grid")
    score.add_argument("--bf16-reference", action="append", default=[], help="labels of references in BF16")
    score.add_argument("--pair-against", nargs="*", default=[], metavar="LABEL", help="rows to pair each variant to")
    score.add_argument("--only", nargs="*", default=None, metavar="LABEL", help="rows of the printed table")
    score.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    score.add_argument("--module-manifest", type=Path, default=DEFAULT_MODULE_MANIFEST)
    score.add_argument("--suites-dir", type=Path, default=run_retention_eval.DEFAULT_SUITES_DIR)
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "requests":
        counts = select_requests(args.source, args.out, args.suites)
        print(f"wrote {sum(counts.values())} requests to {args.out}: {counts}")
        return 0
    require_locked_math_grader()
    references = dict(pair.split("=", 1) for pair in args.reference)
    bits: dict[str, Optional[dict[str, int]]] = {label: {} for label in args.w3_reference}
    bits |= {label: None for label in args.bf16_reference}
    report = build_report(
        args.sweep_dir, {label: Path(directory) for label, directory in references.items()},
        json.loads(args.config.read_text(encoding="utf-8")),
        json.loads(args.module_manifest.read_text(encoding="utf-8"))["modules"],
        run_retention_eval.load_suites(args.suites_dir), reference_bits=bits,
    )
    if args.pair_against:
        variants = [label for label in report["rows"] if label not in references]
        report["paired_differences"] = paired_differences(report["rows"], variants, args.pair_against)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    shown = report["rows"] if args.only is None else {label: report["rows"][label] for label in args.only}
    print(markdown_table(shown))
    if report["variants_without_completions"]:
        print(f"\nno completions for: {report['variants_without_completions']}")
    print(f"\nsaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
